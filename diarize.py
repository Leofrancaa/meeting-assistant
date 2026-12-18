"""Quem falou o quê: diarização + reconhecimento de vozes cadastradas (sherpa-onnx, só CPU).

Roda num processo separado (`python diarize.py ...`) por dois motivos: o sherpa-onnx traz a própria
onnxruntime.dll, que conflita no Windows com a do faster-whisper, e assim roda em paralelo ao Whisper.
Não usa GPU nem token do Hugging Face.
"""
import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tarfile
import threading
import urllib.request
import uuid
import wave

import numpy as np

from glossary import nice_name

SR = 16000
log = logging.getLogger("meeting_assistant")

_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
# arquivo final -> (url, sha256 do download, membro dentro do .tar.bz2)
MODELS = {
    "pyannote-segmentation-3-0.onnx": (
        _REL + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488", "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
    "wespeaker_en_voxceleb_resnet34_LM.onnx": (
        _REL + "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b", None),
}
SEG_MODEL, EMB_MODEL = MODELS


class DiarizationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- Modelos
def ensure_models(model_dir, status=lambda m: None):
    """Baixa os modelos (~33 MB) na primeira vez; depois funciona offline."""
    os.makedirs(model_dir, exist_ok=True)
    for name, (url, sha, member) in MODELS.items():
        dest = os.path.join(model_dir, name)
        if os.path.exists(dest):
            continue
        status("Baixando modelos de identificação de falantes (~33 MB, só na 1ª vez)…")
        tmp = dest + ".part"
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while block := r.read(1 << 20):
                    h.update(block)
                    f.write(block)
            if h.hexdigest() != sha:
                raise DiarizationError(f"{name}: arquivo baixado não confere (rede bloqueando o GitHub?)")
            if member:
                with tarfile.open(tmp, "r:bz2") as t, open(dest + ".x", "wb") as f:
                    f.write(t.extractfile(member).read())
                os.replace(dest + ".x", dest)
            else:
                os.replace(tmp, dest)
        except OSError as e:
            raise DiarizationError(f"não foi possível baixar {url} ({e})")
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


# --------------------------------------------------------------------------- WAV
def read_wav(path):
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise DiarizationError("WAV precisa ser mono, 16 kHz, 16 bits")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def write_wav(path, audio):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


# --------------------------------------------------------------------------- Worker (subprocesso)
def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class _Embedder:
    def __init__(self, sherpa, model_dir, threads):
        self.ex = sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(
            model=os.path.join(model_dir, EMB_MODEL), num_threads=threads))

    def __call__(self, audio):
        st = self.ex.create_stream()
        st.accept_waveform(SR, audio)
        st.input_finished()
        return unit(self.ex.compute(st))


def _solo(segs):
    """Trechos em que só uma pessoa fala (tira as sobreposições, que sujam a assinatura de voz)."""
    out = []
    for i, (s, e, k) in enumerate(segs):
        parts = [(s, e)]
        for j, (s2, e2, k2) in enumerate(segs):
            if j == i or k2 == k or e2 <= s or s2 >= e:
                continue
            parts = [p for a, b in parts for p in ((a, min(b, s2)), (max(a, e2), b)) if p[1] > p[0]]
        out += [(a, b, k) for a, b in parts if b - a >= 0.5]
    return out


def quiet_cuts(audio, s, e, min_piece=1.0, max_piece=4.0):
    """Pontos de corte nas micropausas entre s e e (segundos)."""
    hop = SR // 100
    x = audio[int(s * SR):int(e * SR)]
    n = len(x) // hop
    if n < 2 * min_piece * 100:
        return []
    lv = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    lv = np.convolve(lv, np.ones(5) / 5, "same")  # 50 ms
    quiet = max(np.percentile(lv, 95) * 0.1, lv.min() * 1.5)
    mp, cuts, last, i = int(min_piece * 100), [], 0, 0
    while i < n:
        if lv[i] >= quiet:
            i += 1
            continue
        k = i
        while k < n and lv[k] < quiet:
            k += 1
        mid = i + int(np.argmin(lv[i:k]))
        if k - i >= 4 and mid - last >= mp and n - mid >= mp:
            cuts.append(mid)
            last = mid
        i = k
    out, last = [], 0
    for c in cuts + [n]:  # sem pausa por muito tempo: corta no ponto mais baixo
        while c - last > max_piece * 100 and c - last >= 2 * mp:
            m = last + mp + int(np.argmin(lv[last + mp:min(c - mp, last + int(max_piece * 100)) + 1]))
            out.append(m)
            last = m
        if c < n:
            out.append(c)
        last = c
    return [s + c / 100 for c in out]


def _split_changes(emb, audio, segs, same=0.5):
    """O modelo de segmentação perde a troca de pessoa quando a resposta vem colada na fala anterior.
    Corta cada trecho nas micropausas e só reúne pedaços vizinhos se a voz for parecida.
    Devolve os trechos e [(índice, duração, assinatura)] dos que têm >= 1 s de uma pessoa só."""
    out, X = [], []
    for i, (s, e, k) in enumerate(segs):
        over = [(a, b) for a, b, q in segs[max(0, i - 8):i + 9] if q != k and b > s and a < e]
        pts = [s] + quiet_cuts(audio, s, e) + [e]
        prev = None  # (assinatura acumulada, duração) do último trecho emitido
        for a, b in zip(pts, pts[1:]):
            parts = [(a, b)]
            for x, y in over:
                parts = [p for u, v in parts for p in ((u, min(v, x)), (max(u, y), v)) if p[1] > p[0]]
            u, v = max(parts, key=lambda p: p[1] - p[0], default=(a, a))
            v = min(v, u + 8)
            if v - u < 0.95:
                if prev and not parts:
                    out[-1] = (out[-1][0], b, k)  # pedaço todo sobreposto
                else:
                    out.append((a, b, k))
                    prev = None
                continue
            vec, w = emb(audio[int(u * SR):int(v * SR)]), v - u
            if prev and float(unit(prev[0]) @ vec) >= same:
                prev = (prev[0] + vec * w, prev[1] + w)
                out[-1] = (out[-1][0], b, k)
                X[-1] = (len(out) - 1, prev[1], unit(prev[0]))
            else:
                prev = (vec * w, w)
                out.append((a, b, k))
                X.append((len(out) - 1, w, vec))
    return out, X


def _cluster(X, sim):
    """Aglomerativo com ligação média ponderada pela duração. Devolve um rótulo por item de X."""
    n = len(X)
    w = np.array([x[1] for x in X], np.float64)
    V = np.array([x[2] for x in X], np.float64)
    A = (V @ V.T) * w[:, None] * w[None]  # soma das similaridades entre grupos
    Q = V @ V.T
    np.fill_diagonal(Q, -9)
    lab, alive = np.arange(n), n
    while alive > 1:
        i, j = divmod(int(Q.argmax()), n)
        if Q[i, j] < sim:
            break
        A[i] += A[j]
        A[:, i] += A[:, j]
        w[i] += w[j]
        row = np.where(Q[i] > -9, A[i] / (w[i] * w), -9)
        row[i] = -9
        Q[i], Q[:, i] = row, row
        Q[j], Q[:, j] = -9, -9
        lab[lab == j] = i
        alive -= 1
    return lab.tolist()


def _centroids(labels, X):
    acc = {}
    for k, (_, w, v) in zip(labels, X):
        acc[k] = acc.get(k, 0) + v * w
    return {k: unit(v) for k, v in acc.items()}


def _refine(labels, X, rounds=8):
    """Reatribui cada trecho ao falante de voz mais parecida (k-means a partir do agrupamento)."""
    for _ in range(rounds):
        C = _centroids(labels, X)
        new = [max(C, key=lambda c: float(C[c] @ v) + (0.03 if c == k else 0)) for k, (_, _, v) in zip(labels, X)]
        if new == labels:
            break
        labels = new
    return labels


def _noisy(X):
    """Quanto a gravação embaralha as vozes (0 = normal). Áudio de chamada picotado deixa até a mesma pessoa pouco
    parecida com ela mesma, e o limite normal cria um falante para cada frase."""
    if len(X) < 16:
        return 0.0
    V = np.array([x[2] for x in X])
    return max(0.0, 0.55 - float(np.median((V @ V.T - 2 * np.eye(len(V))).max(1))))


def _drop_tiny(labels, X, min_total=2.5, alike=0.2):
    """Grupo com pouquíssima fala costuma ser ruído: vai para o mais parecido, a menos que a voz
    seja realmente diferente."""
    while True:
        C = _centroids(labels, X)
        tot = {k: sum(x[1] for q, x in zip(labels, X) if q == k) for k in C}
        for k in sorted(C, key=tot.get):
            others = [c for c in C if c != k]
            if tot[k] >= min_total or not others:
                return labels
            b = max(others, key=lambda c: float(C[k] @ C[c]))
            if float(C[k] @ C[b]) >= alike:
                labels = [b if q == k else q for q in labels]
                break
        else:
            return labels


def _join(labels, X, sim):
    """Junta grupos cujas assinaturas médias se parecem (a média cancela ruído e eco de cada trecho)."""
    while True:
        C = _centroids(labels, X)
        if len(C) < 2:
            return labels
        s, a, b = max((float(C[p] @ C[q]), p, q) for p in C for q in C if p < q)
        if s < sim:
            return labels
        labels = _refine([b if k == a else k for k in labels], X)


JOIN_SIM = 0.55
SMALL_SIM = 0.40  # grupo com pouca fala: a média de poucos trechos é ruidosa, então a mesma pessoa fica em 0,45-0,55


def _absorb(labels, X, sim=SMALL_SIM):
    """Pedaço de voz com pouca fala (menos de ~1,5% da reunião) que se parece com outro grupo é a mesma pessoa:
    numa reunião de 47 min saíam 22 "falantes" para 6 pessoas, quase todos com 3 a 40 s e 0,48-0,56 de um dos grandes.
    Vozes diferentes ficam abaixo de 0,3, então quem falou pouco mas tem voz própria continua separado."""
    small = min(45.0, 0.015 * sum(x[1] for x in X))  # proporcional: numa conversa curta todo mundo fala pouco
    # quanto menos fala o menor dos dois tem, menos parecido precisa ser: 0,40 até `small`, subindo até JOIN_SIM em 3x isso
    need = lambda t: sim + (JOIN_SIM - sim) * min(1.0, max(0.0, t - small) / (2 * small))
    while True:
        C = _centroids(labels, X)
        if len(C) < 2:
            return labels
        tot = {k: sum(x[1] for q, x in zip(labels, X) if q == k) for k in C}
        gap, a, b = max(((float(C[p] @ C[q]) - need(min(tot[p], tot[q])), p, q) for p in C for q in C
                         if p != q and min(tot[p], tot[q]) <= 0.5 * max(tot[p], tot[q])), default=(-1, 0, 0))
        if gap < 0:
            return labels
        a, b = (a, b) if tot[a] <= tot[b] else (b, a)  # o menor vai para o maior
        labels = _refine([b if q == a else q for q in labels], X)


def _group(X, sim, bad=None, absorb=True):
    bad = _noisy(X) if bad is None else bad
    if bad:
        sim = max(0.5 * sim, sim - 1.4 * bad)
    lab = _join(_refine(_cluster(X, sim), X), X, JOIN_SIM)
    lab = _absorb(lab, X) if absorb else lab
    return _drop_tiny(lab, X, 5.0, 0.0) if bad > 0.05 else _drop_tiny(lab, X)


def _islands(audio, s, e, gap=0.15):
    """Trechos de fala separados por silêncio de verdade (>= gap) dentro de s..e, em segundos."""
    hop = SR // 100
    x = audio[int(s * SR):int(e * SR)]
    n = len(x) // hop
    if n < 60:
        return [(s, e)]
    lv = np.convolve(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), np.ones(3) / 3, "same")
    on = lv > np.percentile(lv, 90) * 0.12
    out, i = [], 0
    while i < n:
        if not on[i]:
            i += 1
            continue
        k = i
        while k < n and on[k]:
            k += 1
        if out and i - out[-1][1] < gap * 100:
            out[-1][1] = k
        else:
            out.append([i, k])
        i = k
    return [(s + a / 100, s + b / 100) for a, b in out if b - a >= 15] or [(s, e)]


def _short_replies(emb, audio, segs, C):
    """"De acordo", "sim" colados na fala de outra pessoa: com as assinaturas já conhecidas, reavalia
    cada pedaço curto cercado de silêncio. Só troca se a outra voz for claramente mais parecida."""
    if len(C) < 2:
        return segs
    out = []
    for s, e, k in segs:
        isl = _islands(audio, s, e) if e - s >= 1.0 and k in C else []
        if len(isl) < 2:
            out.append((s, e, k))
            continue
        marks = []
        for a, b in isl:
            q = k
            if 0.4 <= b - a <= 2.0:
                v = emb(audio[int(max(s, a - 0.05) * SR):int(min(e, b + 0.05) * SR)])
                best = max(C, key=lambda c: float(C[c] @ v))
                if float(C[best] @ v) >= 0.3 and float(C[best] @ v) - float(C[k] @ v) >= 0.1:
                    q = best
            marks.append((a, b, q))
        if all(q == k for _, _, q in marks):
            out.append((s, e, k))
            continue
        for i, (a, b, q) in enumerate(marks):
            if i and marks[i - 1][2] == q:
                out[-1] = (out[-1][0], b, q)
            else:
                out.append((a, b, q))
    return out


def _drop_noise(emb, audio, segs, C):
    """Tira cadeira, respiração e estalos: baixo, curto e com voz de ninguém."""
    rms = [float(np.sqrt(np.mean(audio[int(s * SR):int(e * SR)] ** 2) + 1e-12)) for s, e, _ in segs]
    ref = np.median([r for r, (s, e, _) in zip(rms, segs) if e - s >= 1.5] or rms)
    out = []
    for r, (s, e, k) in zip(rms, segs):
        if e - s < 1.2 and r < 0.3 * ref:
            x = audio[int(s * SR):int(e * SR)]
            if len(x) < SR * 0.2 or max(float(c @ emb(x)) for c in C.values()) < 0.3:
                continue
        out.append((s, e, k))
    return out or segs


def _speakers(emb, audio, raw, sim, num=0, split=None, bad=None):
    """(trechos com falante final, assinaturas por falante)"""
    segs, X = split or _split_changes(emb, audio, raw)
    if not X:
        return segs, {}
    if num:  # nº informado: fica mais exigente até achar gente suficiente e junta os mais parecidos
        for extra in (0, 0.05, 0.1, 0.15, 0.2, 0.25):
            lab = _group(X, sim + extra, bad, absorb=False)
            if len(set(lab)) >= num:
                break
        while len(set(lab)) > num:
            C = _centroids(lab, X)
            tot = {k: sum(x[1] for q, x in zip(lab, X) if q == k) for k in C}
            a = min(tot, key=tot.get)  # sobra com pouca fala sai primeiro; senão, os dois mais parecidos
            if tot[a] < 0.1 * sum(tot.values()):
                b = max((c for c in C if c != a), key=lambda c: float(C[a] @ C[c]))
            else:
                _, a, b = max((float(C[p] @ C[q]), p, q) for p in C for q in C if p < q)
            lab = _refine([b if k == a else k for k in lab], X)
    else:
        lab = _group(X, sim, bad)
    C = _centroids(lab, X)
    final = {x[0]: k for k, x in zip(lab, X)}
    vote = {}  # rótulo original -> falante, para trechos curtos demais para ter assinatura
    for (i, w, _), k in zip(X, lab):
        vote.setdefault(segs[i][2], {}).setdefault(k, 0)
        vote[segs[i][2]][k] += w
    known = sorted(final)
    for i, (s, e, k) in enumerate(segs):
        if i in final:
            continue
        a = audio[int(s * SR):int(e * SR)]
        if len(a) >= SR * 0.5:
            v = emb(a)
            best = max(C, key=lambda c: float(C[c] @ v))
            if float(C[best] @ v) >= 0.3:
                final[i] = best
                continue
        final[i] = (max(vote[k], key=vote[k].get) if k in vote
                    else final[min(known, key=lambda q: abs(q - i))])
    segs = [(s, e, final[i]) for i, (s, e, _) in enumerate(segs)]
    return _short_replies(emb, audio, _drop_noise(emb, audio, segs, C), C), C


def _by_track(emb, audio, raw, sim, num, who):
    """Reunião online: agrupa separado quem está no microfone (1) e quem está na chamada (2); 3 = os dois juntos."""
    parts = {1: [], 2: []}
    for s, e, k in raw:
        w = who[int(s * 100):max(int(s * 100) + 1, int(e * 100))]
        cut = [0, *(np.flatnonzero(np.diff(w)) + 1).tolist(), len(w)] if len(w) else []
        runs = [(a, int(w[a])) for a, b in zip(cut, cut[1:]) if b - a >= 30 and w[a] < 3]
        if len({t for _, t in runs}) < 2:  # trecho de uma faixa só, o normal. Senão a segmentação juntou gente das duas
            runs = [(0, 1 if (w == 1).sum() > (w == 2).sum() else 2)]
        edges = [s, *(s + a / 100 for a, _ in runs[1:]), e]
        for (_, t), a, b in zip(runs, edges, edges[1:]):
            parts[t].append((a, b, k))
    split = {t: _split_changes(emb, audio, p) for t, p in parts.items() if p}
    bad = _noisy([x for _, X in split.values() for x in X])
    out, C, n = [], {}, 0
    for t, sp in split.items():
        go = lambda want: _speakers(emb, audio, parts[t], sim, want, sp, bad)
        segs, c = go(max(1, num - n) if num and n else 0)
        if num and t == 1 and 2 in split and len({k for *_, k in segs}) >= num:  # deixa lugar para quem está na chamada
            segs, c = go(max(1, num - 1))
        out += [(s, e, (t, k)) for s, e, k in segs]
        C.update({(t, k): v for k, v in c.items()})
        n = len({k for *_, k in segs})
    return sorted(out), C


def _worker(a):
    import sherpa_onnx as so

    audio = read_wav(a.wav)
    emb = _Embedder(so, a.models, a.threads)
    if a.embed:
        out = {"embedding": emb(audio).tolist()}
    else:
        cfg = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=os.path.join(a.models, SEG_MODEL), window_shift_ratio=0.25),
                num_threads=a.threads),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=os.path.join(a.models, EMB_MODEL), num_threads=a.threads),
            # só separa bem os trechos; quem decide os falantes é _speakers()
            clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.4),
            min_duration_on=0.2, min_duration_off=0.0,
        )

        def progress(done, total):
            print(f"P {done} {total}", flush=True)
            return 0

        res = so.OfflineSpeakerDiarization(cfg).process(audio, callback=progress).sort_by_start_time()
        segs = [(float(r.start), float(r.end), int(r.speaker)) for r in res]
        if not segs:
            E = {}
        elif a.tracks:
            segs, E = _by_track(emb, audio, segs, a.sim, a.num, np.load(a.tracks))
        else:
            segs, E = _speakers(emb, audio, segs, a.sim, a.num)
        order = {}
        for _, _, k in segs:  # Falante 1 = primeiro a falar
            order.setdefault(k, len(order) + 1)
        segs = [(s, e, order[k]) for s, e, k in segs]
        E = {order[k]: v for k, v in E.items() if k in order}
        solo, speakers = _solo(segs), []
        for k in sorted(order.values()):
            own = [x for x in segs if x[2] == k]
            s, e, _ = max([x for x in solo if x[2] == k] or own, key=lambda x: x[1] - x[0])
            speakers.append({"id": k, "dur": round(sum(x[1] - x[0] for x in own), 1),
                             "clip": [s, min(e, s + 8)],
                             "embedding": E[k].tolist() if k in E else None})
        out = {"segs": segs, "speakers": speakers}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)


# --------------------------------------------------------------------------- Lado do app
class Job:
    """Diarização em segundo plano. wait() devolve {"segs": [...], "speakers": [...]}.
    tracks: de qual faixa veio cada quadro de 10 ms (tracks.clean). Quem está no microfone não é quem está na chamada."""

    def __init__(self, wav, model_dir, num=0, sim=0.38, embed=False, tracks=None):
        self.out = f"{wav}.{uuid.uuid4().hex[:8]}.json"
        self.npy = None
        if tracks is not None:
            self.npy = self.out[:-5] + ".npy"
            np.save(self.npy, np.asarray(tracks, np.uint8))
        self.done, self.total = 0, 0
        self.tail = []
        threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        cmd = [sys.executable, "-X", "utf8", os.path.abspath(__file__), "--wav", wav, "--out", self.out,
               "--models", model_dir, "--num", str(num), "--sim", str(sim), "--threads", str(threads)]
        cmd += ["--embed"] if embed else []
        cmd += ["--tracks", self.npy] if self.npy else []
        self.p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for ln in self.p.stdout:
            if ln.startswith("P "):
                self.done, self.total = map(int, ln.split()[1:3])
            else:
                self.tail = (self.tail + [ln.rstrip()])[-15:]

    def wait(self, tick=lambda frac: None, cancelled=lambda: False):
        try:
            while True:
                try:
                    self.p.wait(0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cancelled():
                        raise DiarizationError("cancelada")
                    tick(self.done / self.total if self.total else None)
            self.t.join(2)
            if self.p.returncode or not os.path.exists(self.out):
                log.error("diarize.py saiu com %s:\n%s", self.p.returncode, "\n".join(self.tail))
                raise DiarizationError(self.tail[-1] if self.tail else f"código {self.p.returncode}")
            with open(self.out, encoding="utf-8") as f:
                return json.load(f)
        finally:
            self.close()

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        for p in (self.out, self.npy):
            if p and os.path.exists(p):
                os.remove(p)


def assign(segs, diar, fix=lambda t: t):
    """Cruza as falas do Whisper com a diarização. Com tempos por palavra, uma fala que mistura
    duas pessoas é cortada no ponto da troca. segs: objetos com start/end/lang/text/words."""
    diar = [tuple(d) for d in diar]

    def who(s, e, word=False):
        if word:  # o Whisper costuma incluir no início da palavra o silêncio que veio antes
            s = max(s, e - 0.35)
        best, ov = None, 0.0
        for a, b, k in diar:
            o = min(e, b) - max(s, a)
            if o > ov:
                best, ov = k, o
        if best is None and diar:
            d, k = min((max(a - e, s - b), k) for a, b, k in diar)
            best = k if d <= 1.0 else None
        return best

    out = []
    for n_seg, g in enumerate(segs):
        words = getattr(g, "words", None)
        if not words:
            out.append(dict(start=g.start, end=g.end, lang=g.lang, text=g.text, spk=who(g.start, g.end), seg=n_seg))
            continue
        runs, fallback = [], who(g.start, g.end)
        for s, e, w in words:
            k = who(s, max(e, s + 0.05), True) or (runs[-1]["spk"] if runs else fallback)
            if runs and runs[-1]["spk"] == k:
                runs[-1]["w"].append(w)
                runs[-1]["end"] = e
            else:
                runs.append({"spk": k, "w": [w], "start": s, "end": e})
        # troca de < 0,4 s no meio da fala é imprecisão de fronteira, não outra pessoa
        i = 0
        while len(runs) > 1 and i < len(runs):
            r = runs[i]
            if r["end"] - r["start"] < 0.4:
                j = i - 1 if i else 1
                a, b = (runs[j], r) if j < i else (r, runs[j])
                m = {"spk": runs[j]["spk"], "w": a["w"] + b["w"], "start": a["start"], "end": b["end"]}
                lo = min(i, j)
                runs[lo:lo + 2] = [m]
                if lo + 1 < len(runs) and runs[lo + 1]["spk"] == m["spk"]:
                    n = runs.pop(lo + 1)
                    m["w"] += n["w"]
                    m["end"] = n["end"]
                i = 0
            else:
                i += 1
        for r in runs:
            text = fix("".join(r["w"]).strip())
            if text:
                out.append(dict(start=r["start"], end=r["end"], lang=g.lang, text=text, spk=r["spk"], seg=n_seg))
    return _sew(out)


def _sew(falas):
    """"O valor" | "vai" | "estar em torno de…": uma ou duas palavras soltas no meio de uma frase são erro de fronteira da
    diarização, não outra pessoa falando. Voltam para quem está com a frase, e a fala cortada é costurada."""
    ends = lambda x: bool(re.search(r"[.!?…。！？]$", x["text"]))
    for i, x in enumerate(falas):
        if ends(x) or len(x["text"].split()) > 2 or diar_cjk(x["text"]) > 3:
            continue
        p, q = falas[i - 1] if i else None, falas[i + 1] if i + 1 < len(falas) else None
        before = p and p["lang"] == x["lang"] and not ends(p) and x["start"] - p["end"] < 1
        after = q and q["lang"] == x["lang"] and q["text"][:1].islower() and q["start"] - x["end"] < 1
        if before and after and p["spk"] != q["spk"]:
            before = False  # "…" | "Da" | "nossa parte, a logística": a palavra abre a frase seguinte
        if before or after:
            x["spk"] = p["spk"] if before else q["spk"]
    out, pieces = [], {}
    for x in falas:
        if out and out[-1]["seg"] == x["seg"] and out[-1]["spk"] == x["spk"]:
            out[-1]["text"] += ("" if x["lang"] == "zh" else " ") + x["text"]
            out[-1]["end"] = x["end"]
        else:
            out.append(dict(x))
            pieces[x["seg"]] = pieces.get(x["seg"], 0) + 1
    for a, b in zip(out, out[1:]):  # a troca caiu uma ou duas palavras fora do ponto final
        if a["seg"] != b["seg"] or not b["text"][:1].islower():
            continue
        head = re.match(r"((?:\S+\s+)?\S*[.!?…])\s+(?=\S)", b["text"])
        tail = re.search(r"(?<=[.!?…])\s+((?:\S+\s+)?\S+)$", a["text"])
        if head and not ends(a):
            a["text"], b["text"] = f"{a['text']} {head[1]}", b["text"][head.end():]
        elif tail and not ends(a):
            a["text"], b["text"] = a["text"][:tail.start()], f"{tail[1]} {b['text']}"
    for x in out:
        if pieces[x.pop("seg")] > 1:
            x["cut"] = True  # pedaço de uma fala maior: o idioma foi visto com mais contexto
    return out


def diar_cjk(t):
    return len(re.findall(r"[\u4e00-\u9fff]", t))


class Voices:
    """Vozes cadastradas (voices.json, só nesta máquina). Guarda a assinatura numérica, não o áudio."""

    MAX = 8

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
        except FileNotFoundError:
            return {}
        out = {}
        for k, v in d.items():  # "leo" e "Leo" são a mesma pessoa
            k = nice_name(k)
            out[k] = (out.get(k, []) + v)[-self.MAX:]
        return out

    def _save(self, d):
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)

    def add(self, name, embedding):
        with self.lock:
            d, name = self.load(), nice_name(name)
            d[name] = (d.get(name, []) + [[round(float(x), 5) for x in embedding]])[-self.MAX:]
            self._save(d)

    def forget(self, name, embedding):
        """Tira só esta assinatura (nome corrigido depois de salvo)."""
        with self.lock:
            d, name = self.load(), nice_name(name)
            if name in d:
                e = unit(embedding)
                d[name] = [v for v in d[name] if float(unit(v) @ e) < 0.999]
                if not d[name]:
                    del d[name]
                self._save(d)

    def remove(self, name):
        with self.lock:
            d, name = self.load(), nice_name(name)
            found = d.pop(name, None) is not None
            self._save(d)
            return found

    def match(self, embedding, threshold, margin=0.06):
        """(nome, score), ou (None, score) se ninguém passa do limiar ou dois nomes empatam."""
        e = unit(embedding)
        sc = sorted(((float(unit(np.mean([unit(v) for v in vs], axis=0)) @ e), n)
                     for n, vs in self.load().items() if vs), reverse=True)
        if not sc:
            return None, 0.0
        ok = sc[0][0] >= threshold and (len(sc) < 2 or sc[0][0] - sc[1][0] >= margin)
        return (sc[0][1] if ok else None), sc[0][0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--num", type=int, default=0)
    ap.add_argument("--sim", type=float, default=0.38)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--tracks")
    _worker(ap.parse_args())
