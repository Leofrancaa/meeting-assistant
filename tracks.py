"""Reunião online: junta microfone e som do PC em uma faixa limpa, depois de parar (aí dá para olhar a gravação inteira).

Somar os dois direto estraga a transcrição quando a mesma voz chega pelos dois caminhos:
  - colegas na mesma sala, cada um no seu PC: o microfone ouve a pessoa ao vivo e a chamada repete ~1 s depois;
  - quem está sem fone: o microfone ouve o alto-falante.
Aqui o atraso é medido, o som do PC é alinhado e, a cada instante, só fica a faixa em que a voz está mais direta.
"""
import logging

import numpy as np

log = logging.getLogger("meeting_assistant")
SR = 16000
HOP = SR // 100  # quadros de 10 ms
WIN = 512


def _bands(x, n=32):
    """Energia em bandas de 150 a 4000 Hz, em log, com o ruído de fundo achatado. (quadros, n)"""
    m = len(x) // HOP
    f = np.arange(WIN // 2 + 1) * SR / WIN
    edges = np.geomspace(150, 4000, n + 1)
    idx = [np.where((f >= a) & (f < max(b, a + SR / WIN)))[0] for a, b in zip(edges, edges[1:])]
    out = np.zeros((m, n), np.float32)
    win, pad = np.hanning(WIN).astype(np.float32), np.pad(x, (WIN // 2, WIN))
    for i in range(0, m, 4000):  # em blocos: 1 h inteira não cabe na memória
        k = np.arange(i, min(m, i + 4000))
        fr = np.lib.stride_tricks.sliding_window_view(pad[i * HOP:(k[-1] * HOP) + WIN], WIN)[::HOP] * win
        S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        for j, q in enumerate(idx):
            out[k, j] = S[:, q].mean(1)
    floor = np.percentile(out, 15, axis=0) * 4 + 1e-7
    return np.log(out + floor)


def _unit(A):
    """Tira a média de cada banda e de cada quadro: sobra o desenho da fala, não o volume nem o timbre do microfone."""
    A = A - A.mean(0)
    return A - A.mean(1, keepdims=True)


def _xcorr(A, B, lo, hi):
    """Semelhança entre A[t] e B[t+d] para d em lo..hi (quadros)."""
    n = 1 << int(np.ceil(np.log2(len(A) + len(B))))
    c = np.fft.irfft((np.conj(np.fft.rfft(A, n, axis=0)) * np.fft.rfft(B, n, axis=0)).sum(1), n)
    d = np.arange(lo, hi + 1)
    return c[d % n] / (np.sqrt((A ** 2).sum() * (B ** 2).sum()) + 1e-9)


LO, HI = -100, 400  # o som do PC pode chegar de 1 s antes a 4 s depois do microfone


def find_lag(M, P, win=1500, hop=750):
    """(atraso por janela, centro de cada janela) em quadros; None se não há voz repetida nas duas faixas.
    Positivo: o PC repete depois o que o microfone já ouviu (mesma sala). Negativo: o microfone ouve o alto-falante."""
    n = min(len(M), len(P))
    if n < 500:
        return None
    starts = list(range(0, max(1, n - win + 1), hop))
    C = np.array([_xcorr(_unit(M[s:s + win]), _unit(P[s:s + win]), LO, HI) for s in starts])
    mid = np.array(starts) + min(win, n) // 2
    soft = lambda c, w: np.convolve(c, np.ones(w) / w, "same")

    def peak(c):
        """(posição do pico, quantos desvios ele passa do resto)"""
        j = int(c.argmax())
        away = np.abs(np.arange(len(c)) - j) > 40
        return j, (c[j] - np.median(c[away])) / (c[away].std() + 1e-9)
    best, z = peak(soft(C.mean(0), 25))
    each = [peak(soft(c, 7)) for c in C]
    log.info("Faixas: atraso %+.2f s, nitidez %.1f; por janela: %s", (best + LO) / 100, z,
             " ".join(f"{(j + LO) / 100:+.2f}" + ("" if q > 6 else "?") for j, q in each))
    # janela nítida vale se outra confirmar o atraso (ou a média da gravação). A chamada muda de atraso no meio da reunião.
    strong = [i for i, (j, q) in enumerate(each) if q > 6]
    good = [i for i in strong if (z > 5 and abs(each[i][0] - best) <= 40)
            or any(i != k and abs(each[i][0] - each[k][0]) <= 40 for k in strong)]
    if z > 5 and not good:
        return np.array([best + LO] * len(mid)), mid
    if not good or (z <= 5 and len(good) < max(2, 0.15 * len(each))):
        log.info("Faixas: sem voz repetida, cada uma no seu tempo")
        return None
    lags = [each[min(good, key=lambda g: abs(g - i))][0] + LO for i in range(len(each))]
    return np.array(lags), mid


def _level(x, n):
    """Volume em dB por quadro, suavizado em ~150 ms."""
    e = (x[:n * HOP].reshape(n, HOP) ** 2).mean(1)
    k = np.hanning(17)[1:-1]
    return 10 * np.log10(np.convolve(e, k / k.sum(), "same") + 1e-10)


def _shift(pc, lags, centers):
    """Adianta o som do PC pelo atraso medido; muda de atraso só onde o PC está quieto."""
    n = len(pc) // HOP
    want = np.interp(np.arange(n), centers + lags, lags)
    for a, b, p, q in zip(centers, centers[1:], lags, lags[1:]):
        if abs(p - q) > 15:  # salto: meio a meio entre as duas janelas
            m = (a + b + p + q) // 2
            want[a + p:m], want[m:b + q] = p, q
    want = want.round().astype(int)
    lv = _level(pc, n)
    quiet = lv < np.percentile(lv, 95) - 25
    out, cur, i = np.zeros_like(pc), int(want[0]), 0
    while i < n:
        j = i + 1
        while j < n and not (quiet[j] and abs(want[j] - cur) >= 3):
            j += 1
        a, b = (i - cur) * HOP, (j - cur) * HOP
        s, t = max(0, a), min(len(out), b)
        if t > s:
            out[s:t] = pc[i * HOP + s - a:i * HOP + t - a]
        if j < n:
            cur = int(want[j])
        i = j
    return out


def _runs(v):
    """[(início, fim, valor)] de um vetor de rótulos."""
    cut = np.flatnonzero(np.diff(v)) + 1
    return [(int(a), int(b), int(v[a])) for a, b in zip(np.r_[0, cut], np.r_[cut, len(v)])]


MIC, PC, BOTH = 1, 2, 3


def _voice_level(x, lv):
    """Volume (dB) da voz mais direta da faixa; None se ninguém fala nela (microfone mudo, só ruído)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    on = np.zeros(len(lv), bool)
    for t in get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300, speech_pad_ms=0)):
        on[t["start"] // HOP:t["end"] // HOP] = True
    return float(np.percentile(lv[on], 97)) if on.sum() >= 80 else None


def clean(mic, pc):
    """(áudio limpo, de qual faixa veio cada quadro de 10 ms, a mesma conversa pela outra faixa ou None)."""
    n = min(len(mic), len(pc)) // HOP
    mic, pc = mic[:n * HOP], pc[:n * HOP]
    rm, rp = _voice_level(mic, _level(mic, n)), _voice_level(pc, _level(pc, n))
    log.info("Faixas: voz no microfone %s, no PC %s", *(f"{r:.0f} dB" if r is not None else "nenhuma" for r in (rm, rp)))
    if rm is None or rp is None:  # só uma tem fala: a outra é só ruído
        who = np.full(n, PC if rm is None and rp is not None else MIC)
        lv = [_level(x, n) for x in (mic, pc)]
        return _mix(mic, pc, who, -30.0 if rm is None else rm, -30.0 if rp is None else rp, *lv), who, None
    M, P = _bands(mic), _bands(pc)
    found = find_lag(M, P)
    if found:
        pc = _shift(pc, *found)
        P = _bands(pc)
    lm, lp = _level(mic, n), _level(pc, n)
    dm, dp = lm - rm, lp - rp
    # semelhança local (1 s) entre as faixas já alinhadas: alta = a mesma fala nas duas
    U, V = _unit(M), _unit(P)
    k = np.ones(100) / 100
    f = lambda a: np.convolve(a, k, "same")
    sim = f((U * V).sum(1)) / (np.sqrt(f((U ** 2).sum(1)) * f((V ** 2).sum(1))) + 1e-9)
    if found:
        # a mesma voz nas duas: fica onde ela está mais direta. Na dúvida vale o PC, e só troca com folga, para não
        # picotar a fala quando o microfone só tem eco (quem grava está só ouvindo)
        who, now = np.empty(n, int), PC
        for i, d in enumerate((dm - dp).tolist()):
            now = MIC if d > 10 else PC if d < 3 else now
            who[i] = now
    else:
        who = np.where(dm > dp, MIC, PC)
    # falaram juntos de verdade; sem voz repetida não há risco em deixar as duas abertas
    lim = -14 if found else -28
    who[(dm > lim) & (dp > lim) & ((sim < 0.25) | (not found))] = BOTH
    both = [(a, b) for a, b, v in _runs(who) if v == BOTH]
    for a, b in both:
        if b - a < 30:
            who[a:b] = MIC if dm[a:b].mean() > dp[a:b].mean() else PC
    for _ in range(3):  # troca de menos de 0,25 s não é outra pessoa
        r = _runs(who)
        for i, (a, b, v) in enumerate(r):
            if b - a < 25 and len(r) > 1:
                who[a:b] = r[i - 1][2] if i else r[i + 1][2]
    alt = _mix(mic, pc, np.array([0, PC, MIC, BOTH])[who], rm, rp, lm, lp, reach=40) if found else None
    return _mix(mic, pc, who, rm, rp, lm, lp), who, alt


def _mix(mic, pc, who, rm, rp, lm, lp, target=-22.0, reach=14):
    """Liga só a faixa escolhida, com volume parelho entre as pessoas."""
    n = len(who)
    g = {}
    for t, lv, ref in ((MIC, lm, rm), (PC, lp, rp)):
        on, gain = (who == t) | (who == BOTH), np.full(n, target - ref)
        for a, b, v in _runs(on.astype(int)):
            if v:
                top = np.percentile(lv[a:b], 90)
                if b - a >= 50 and top > ref - reach - 11:  # alguém de microfone fraco: aproxima do resto
                    gain[a:b] = target - max(top, ref - reach)
        k = np.ones(5) / 5
        lin = np.convolve(np.pad(np.where(on, 10 ** (gain / 20), 0.0), 2, "edge"), k, "valid")
        g[t] = lin
    out, mid = np.zeros(n * HOP, np.float32), np.arange(n) * HOP + HOP / 2
    for a in range(0, n * HOP, 60 * SR):  # 1 min por vez, para não dobrar a memória em reunião longa
        b = min(n * HOP, a + 60 * SR)
        y = sum(x[a:b] * np.interp(np.arange(a, b), mid, g[t]) for t, x in ((MIC, mic), (PC, pc)))
        peak = np.abs(y)
        out[a:b] = np.where(peak > 0.9, np.sign(y) * (0.9 + 0.1 * np.tanh((peak - 0.9) / 0.1)), y)
    return out
