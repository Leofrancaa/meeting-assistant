"""Som do computador (Teams, WeChat, Tencent Meeting…) gravado junto com o microfone. Só Windows (WASAPI loopback).

Keeper     importa o soundcard e lista os alto-falantes sempre na mesma thread (exigência do COM)
Loopback   um leitor por alto-falante; religa sozinho se trocarem de fone no meio da reunião
Mixer      junta microfone + som do PC, nivela o volume dos dois e corta o eco de quem está sem fone
"""
import logging
import os
import queue
import threading
import time

import numpy as np

log = logging.getLogger("meeting_assistant")
SR = 16000
AUTO = "auto"


class Keeper:
    """Uma thread que nunca termina: o COM do Windows fica inicializado enquanto ela existir."""

    def __init__(self):
        self.q, self.thread, self.lock = queue.Queue(), None, threading.Lock()
        self.sc = None

    def _loop(self):
        while True:
            fn, out = self.q.get()
            try:
                out.put((fn(), None))
            except BaseException as e:
                out.put((None, e))

    def call(self, fn, timeout=8):
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, daemon=True, name="som-do-pc")
                self.thread.start()
        out = queue.Queue()
        self.q.put((fn, out))
        try:
            val, err = out.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("o Windows não respondeu ao listar o som do PC")
        if err:
            raise err
        return val

    def module(self):
        if self.sc is None:
            import soundcard

            self.sc = soundcard
        return self.sc


keeper = Keeper()


def speakers():
    """[(id, nome)] dos alto-falantes ativos, e o id do padrão do Windows."""
    def fn():
        sc = keeper.module()
        out = [(s.id, s.name) for s in sc.all_speakers()]
        try:
            default = sc.default_speaker().id
        except Exception:
            default = out[0][0] if out else None
        return out, default
    return keeper.call(fn)


def status():
    """Para a interface: dá para gravar o som do PC aqui?"""
    if os.name != "nt" and not os.environ.get("MA_FAKE_SYSAUDIO"):
        return {"ok": False, "msg": "Só funciona no Windows.", "speakers": [], "default": None}
    try:
        out, default = speakers()
    except ImportError:
        return {"ok": False, "msg": "Falta o pacote soundcard. Feche e abra pelo run_web.bat para instalar.",
                "speakers": [], "default": None}
    except Exception as e:
        log.warning("som do PC: %s", e)
        return {"ok": False, "msg": f"Som do PC indisponível: {e or type(e).__name__}", "speakers": [], "default": None}
    return {"ok": bool(out), "msg": "" if out else "Nenhum alto-falante ou fone ativo.",
            "speakers": [{"id": i, "name": n} for i, n in out], "default": default}


class Ring:
    """Fila de áudio entre quem grava o PC e quem grava o microfone, que andam em relógios diferentes."""
    FILL, CAP, IDLE = int(0.3 * SR), int(0.9 * SR), 0.25

    def __init__(self):
        self.lock, self.buf, self.ready, self.last = threading.Lock(), np.zeros(0, np.float32), False, 0.0

    def write(self, x):
        with self.lock:
            self.buf, self.last = np.concatenate([self.buf, x]), time.monotonic()
            if len(self.buf) > self.CAP:  # PC adiantado: descarta o mais velho
                self.buf = self.buf[-self.FILL:]

    def read(self, n):
        """Sempre n amostras. Sem nada tocando, silêncio; atraso curto segura a fila em vez de picotar a fala."""
        with self.lock:
            idle = time.monotonic() - self.last > self.IDLE  # o som parou: entrega o resto
            self.ready = len(self.buf) >= (n if self.ready else self.FILL) or (idle and len(self.buf) > 0)
            if not self.ready:
                return np.zeros(n, np.float32)
            out, self.buf = self.buf[:n], self.buf[n:]
            return out if len(out) == n else np.concatenate([out, np.zeros(n - len(out), np.float32)])


class Loopback:
    """Grava o que sai pelos alto-falantes. AUTO = todos os ativos, para não depender de acertar o dispositivo."""
    CHECK_S = 3.0

    def __init__(self, device=AUTO, warn=lambda msg: None):
        self.device, self.warn = device, warn
        self.stop_ev, self.lock = threading.Event(), threading.Lock()
        self.rings, self.threads, self.errors, self.want = {}, {}, {}, []
        self.warned = set()

    def start(self):
        self._scan()
        self.boss = threading.Thread(target=self._watch, daemon=True)
        self.boss.start()

    def stop(self):
        self.stop_ev.set()

    def _once(self, key, msg):
        if key not in self.warned:
            self.warned.add(key)
            log.warning("som do PC: %s", msg)
            self.warn(msg)

    def _scan(self):
        """Liga um leitor para cada alto-falante que deveria estar sendo gravado e não está."""
        devs, default = speakers()
        ids = [i for i, _ in devs]
        want = ids if self.device == AUTO else [self.device] if self.device in ids else [default] if default else []
        if self.device != AUTO and self.device not in ids:
            self._once("gone", "O fone ou alto-falante escolhido sumiu. Gravando o padrão do Windows.")
        if not want:
            self._once("none", "Nenhum alto-falante ativo: só o microfone está sendo gravado.")
        self.want = want
        for i in want:
            t = self.threads.get(i)
            if t is None or not t.is_alive():
                self.threads[i] = t = threading.Thread(target=self._read, args=(i,), daemon=True)
                t.start()

    def _watch(self):
        while not self.stop_ev.wait(self.CHECK_S):
            try:
                self._scan()
                alive = [i for i, t in self.threads.items() if t.is_alive()]
                if self.errors and not alive:
                    self._once("fail", "Não deu para gravar o som do PC (" + next(iter(self.errors.values())) +
                               "). Só o microfone está sendo gravado.")
            except Exception as e:
                log.warning("som do PC: %s", e or type(e).__name__)

    def _read(self, dev):
        ring = Ring()
        try:
            if os.name == "nt":
                import ctypes

                ctypes.windll.ole32.CoInitializeEx(None, 0)  # COM também nesta thread
            mic = keeper.call(lambda: keeper.module().get_microphone(dev, include_loopback=True))
            # 2 canais: com 1 só, o WASAPI devolve lixo (está no README do soundcard)
            with mic.recorder(samplerate=SR, channels=2, blocksize=SR // 5) as rec:
                self.errors.pop(dev, None)
                with self.lock:
                    self.rings[dev] = ring
                ready = getattr(rec, "_capture_available_frames", None)
                while not self.stop_ev.is_set() and dev in self.want:
                    if ready and not ready():  # sem som tocando não chega nada; record() ficaria girando à toa
                        time.sleep(0.02)
                        continue
                    data = rec.record(numframes=None if ready else SR // 20)
                    if len(data):
                        ring.write(np.asarray(data, np.float32).mean(axis=1))
        except Exception as e:  # fone desconectado, formato não aceito… o _watch tenta de novo
            msg = str(e) or type(e).__name__
            if self.errors.get(dev) != msg:
                log.info("som do PC: leitor parou (%s)", msg)
            self.errors[dev] = msg
        finally:
            with self.lock:
                if self.rings.get(dev) is ring:
                    del self.rings[dev]

    def read(self, n):
        with self.lock:
            rings = list(self.rings.values())
        out = np.zeros(n, np.float32)
        for r in rings:
            out += r.read(n)
        return out


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


class Level:
    """Aproxima o volume das falas de um nível comum, devagar e sem amplificar silêncio."""
    TARGET, GATE, MAX = 0.06, 0.006, 6.0

    def __init__(self, owner=False):
        """owner: faixa de uma pessoa só. Som bem mais baixo que a voz dela é de outra pessoa ao fundo e não muda o volume."""
        self.level, self.gain, self.low = None, 1.0, 0.25 if owner else 0.0

    def __call__(self, x):
        r = rms(x)
        if r > self.GATE and (self.level is None or r > self.low * self.level):
            self.level = r if self.level is None else max(r, self.level * 0.997) if r < self.level else 0.7 * self.level + 0.3 * r
        want = min(self.MAX, max(0.4, self.TARGET / self.level)) if self.level else 1.0
        new = self.gain + 0.25 * (want - self.gain)
        out = x * np.linspace(self.gain, new, len(x), dtype=np.float32)
        self.gain = new
        return out


class Mixer:
    """Microfone + som do PC em uma faixa só, em blocos de ~0,1 s a 16 kHz. É a prévia ao vivo:
    depois de parar, tracks.clean() refaz a junção com a gravação inteira."""
    HIST = SR  # 1 s para procurar o eco

    def __init__(self):
        self.mic_lv, self.pc_lv = Level(owner=True), Level()
        self.m = np.zeros(self.HIST, np.float32)
        self.s = np.zeros(self.HIST, np.float32)
        self.echo, self.ratio, self.duck = 0, None, 1.0
        w = np.fft.rfftfreq(2 * self.HIST, 1 / SR)
        self.band = (w > 250) & (w < 3500)
        self.pc_rms, self.hold = [], 0

    def _find_echo(self):
        """O microfone está ouvindo o som do PC? Procura o mesmo sinal nos dois (correlação com fase, GCC-PHAT)."""
        n = 2 * self.HIST
        a, b = np.fft.rfft(self.m, n), np.fft.rfft(self.s, n)
        x = a * np.conj(b)
        x = np.where(self.band, x / (np.abs(x) + 1e-12), 0)
        c = np.abs(np.fft.irfft(x, n))
        near = np.concatenate([c[-int(0.6 * SR):], c[:int(0.6 * SR)]])  # o som do PC chega aqui com uns 0,3 s de folga
        return float(near.max() / (np.median(near) + 1e-12))

    def __call__(self, mic, pc):
        n = min(len(mic), len(pc))
        mic, pc = mic[:n], pc[:n]
        self.m = np.concatenate([self.m, mic])[-self.HIST:]
        self.s = np.concatenate([self.s, pc])[-self.HIST:]
        rm, rp = rms(mic), rms(pc)
        self.pc_rms = (self.pc_rms + [rp])[-6:]
        loud = max(self.pc_rms)  # o eco chega atrasado em relação ao PC
        want = 1.0
        if loud > 0.004 and rm > 1e-4:
            r = rm / loud
            if self._find_echo() > 40:  # sem eco fica perto de 7; com eco, mesmo baixo, passa de 80
                self.echo = 30  # vale por 3 s
                if self.ratio is None or r < 3 * self.ratio:  # acima disso é alguém da sala falando junto
                    r = r if self.ratio is None else min(max(r, self.ratio / 2), self.ratio * 2)
                    self.ratio = r if self.ratio is None else 0.92 * self.ratio + 0.08 * r
            if self.echo and self.ratio and rm < 2.5 * self.ratio * loud:
                want = 0.08  # só eco; se alguém da sala falar por cima, o nível passa disso
        self.echo = max(0, self.echo - 1)
        # colega na mesma sala: o microfone ouve baixinho quem também está chegando pela chamada
        self.hold = 4 if self.mic_lv.level is None or rm > 0.2 * self.mic_lv.level else max(0, self.hold - 1)
        if not self.hold:
            want = min(want, 0.15)
        gain = np.linspace(self.duck, want, n, dtype=np.float32)
        self.duck = want
        speaking = self.mic_lv(mic) if want == 1.0 else mic * self.mic_lv.gain
        out = speaking * gain + self.pc_lv(pc)
        peak = float(np.abs(out).max()) if n else 0.0
        return out * (0.97 / peak) if peak > 0.97 else out
