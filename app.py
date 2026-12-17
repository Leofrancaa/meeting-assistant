"""Meeting Assistant — transcrição local (faster-whisper) + ata via LLM local (Ollama).

Modos:
  - Arquivo de áudio (.mp3/.wav/.m4a/.mp4...)  -> transcrição -> ata
  - Microfone em tempo real                     -> transcrição ao vivo -> ata ao parar
  - Transcrição .txt existente                  -> só a ata

Multilíngue: cada trecho de fala tem o idioma detectado separadamente,
restrito aos idiomas da config (padrão pt/en/zh).
"""
import datetime
import gc
import glob
import json
import logging
import os
import queue
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field

import numpy as np

import dates
import glossary
from dates import gloss_dates
from diarize import quiet_cuts

SR = 16000
FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "meeting_assistant.log")

# Em builds sem console, stdout/stderr são None e quebram tqdm/huggingface_hub.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(LOG_PATH, "a", encoding="utf-8")

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8",
)
log = logging.getLogger("meeting_assistant")


# --------------------------------------------------------------------------- CUDA DLLs (Windows)
def setup_cuda_dlls():
    """Torna visíveis as DLLs de cuBLAS/cuDNN instaladas via pip (nvidia-*-cu12)
    ou empacotadas pelo PyInstaller. Precisa rodar antes de importar ctranslate2."""
    if os.name != "nt":
        return
    bases = []
    if FROZEN:
        bases.append(getattr(sys, "_MEIPASS", APP_DIR))
    else:
        import site

        bases += site.getsitepackages()
        try:
            bases.append(site.getusersitepackages())
        except Exception:
            pass
    for base in bases:
        for d in glob.glob(os.path.join(base, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


setup_cuda_dlls()


# --------------------------------------------------------------------------- Config
DEFAULT_CONFIG = {
    "whisper_model": "large-v3-turbo",
    "device": "auto",  # auto | cuda | cpu
    "compute_type_gpu": "int8_float16",
    "languages": ["pt", "en", "zh"],
    "beam_size": 5,
    "file_max_chunk_s": 25,
    "mic_max_chunk_s": 15,
    "mic_silence_s": 0.7,
    "ollama_url": "http://127.0.0.1:11434",
    "llm_model": "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M",
    "num_ctx": 8192,
    "llm_full_gpu": True,  # põe o modelo inteiro na placa de vídeo (se não couber, o Ollama divide com o processador)
    "chunk_tokens": 2500,
    "ata_language": "português",
    "ata_versions": ["português", "English", "中文"],  # a ata pronta é traduzida para estes também; [] desliga
    "output_dir": "atas",
    "use_context": True,  # passa a fala anterior ao Whisper como contexto
    "final_pass": True,  # microfone: retranscreve a gravação inteira ao parar
    "diarization": True,  # identifica quem fala (interface web)
    "review_speakers": True,  # alguém sem nome: espera você conferir os nomes antes de gerar a ata
    "diar_similarity": 0.38,  # menor = junta mais vozes (menos falantes); maior = separa mais
    "fix_zh": True,  # a LLM corrige palavras de som parecido nas falas em chinês
    "voice_threshold": 0.6,  # similaridade mínima para reconhecer uma voz cadastrada
}


def load_config():
    path = os.path.join(APP_DIR, "config.json")
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                cfg.update(json.load(f))
            if cfg["voice_threshold"] == 0.5:  # padrão antigo gravado no arquivo; vozes parecidas chegam a 0,48
                cfg["voice_threshold"] = DEFAULT_CONFIG["voice_threshold"]
        except Exception as e:
            log.error("config.json inválido: %s", e)
    else:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2, ensure_ascii=False)
        except OSError:
            pass
    return cfg


def resolve_whisper_model(name):
    """Aceita nome (large-v3-turbo), caminho absoluto ou pasta relativa ao exe.
    Se existir models/faster-whisper-<nome>, usa a cópia local (modo offline)."""
    for cand in (
        name,
        os.path.join(APP_DIR, name),
        os.path.join(APP_DIR, "models", name),
        os.path.join(APP_DIR, "models", f"faster-whisper-{name}"),
    ):
        if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "model.bin")):
            return cand
    return name


# --------------------------------------------------------------------------- Utils
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")


def est_tokens(text):
    cjk = len(CJK_RE.findall(text))
    return cjk + (len(text) - cjk) / 3.5


def hms(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def to_16k(x, sr):
    if sr == SR:
        return x.astype(np.float32, copy=False)
    ratio = sr / SR
    r = int(round(ratio))
    if abs(ratio - r) < 1e-6:
        n = len(x) // r * r
        return x[:n].reshape(-1, r).mean(axis=1).astype(np.float32)
    n_out = int(len(x) * SR / sr)
    if n_out <= 0:
        return np.zeros(0, np.float32)
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_name(s):
    return re.sub(r"[^\w\-. ]", "_", s).strip() or "reuniao"


# --------------------------------------------------------------------------- Transcrição
@dataclass
class Seg:
    start: float
    end: float
    lang: str
    text: str
    words: list = field(default_factory=list)  # [(início, fim, palavra)], só na transcrição completa
    lp: float = 0.0  # confiança do Whisper (log da probabilidade média)

    def line(self):
        return f"[{hms(self.start)}] [{self.lang}] {self.text}"


ZH_PROMPT = "以下是普通话会议的记录，使用简体中文。"
# legendas que o Whisper inventa em silêncio/ruído
HALLUCINATION_RE = re.compile(
    r"amara\.org|legendas? (pela|por) |^(thanks|thank you) for watching|请不吝点赞|字幕由|字幕志愿者|"
    r"^(inscreva-se|subscribe)\b.{0,30}$", re.IGNORECASE)
# o que ele mais inventa em respiração, clique e murmúrio. Também é dito de verdade: só vale com sinal claro de fala
PHANTOM_RE = re.compile(
    r"(?:(?:thank you|thanks)(?: (?:so|very) much| a lot| all)?|thank you for (?:watching|listening)|bye|you|"
    r"(?:muito )?obrigad[oa](?: (?:por assistir|a todos))?|tchau|até (?:a próxima|mais)|e aí|"
    r"谢谢(?:大家|你|您|观看|收看)*|再见)", re.IGNORECASE)
TEMPS = (0.0, 0.2, 0.4)  # acima disso, quando não entende, o Whisper sorteia palavras até sair uma frase


def phantom(text):
    """Só agradecimento/despedida, talvez repetido ("Obrigado Obrigado", "Thank you.")."""
    return not re.sub(r"[\W_]+", "", PHANTOM_RE.sub("", re.sub(r"[^\w\s]+", " ", text)))


def confidence(segs):
    """Confiança média das falas, pesada pela duração. Sem fala nenhuma = péssima."""
    tot = sum(max(g.end - g.start, 0.1) for g in segs)
    return sum(g.lp * max(g.end - g.start, 0.1) for g in segs) / tot if segs else -9.0


def loudness(x):
    """Volume da parte falada: percentil 90 do RMS em janelas de 50 ms (ignora pausas)."""
    n = SR // 20
    if len(x) < n:
        return 0.0
    return float(np.percentile(np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1)), 90))


def too_fast(text, start, end, dur):
    """Mais texto do que cabe no tempo: ninguém fala 100 letras em 1 s."""
    sec = max(0.3, min(end, dur) - min(start, dur))
    zh = len(CJK_RE.findall(text))
    return zh > 6 + 12 * sec or len(text) - zh > 15 + 35 * sec


def voice_names():
    """Nomes das vozes cadastradas: quem participa costuma ser citado."""
    try:
        with open(os.path.join(APP_DIR, "vozes.json"), encoding="utf-8") as f:
            return list(dict.fromkeys(map(glossary.nice_name, json.load(f))))[:12]
    except (OSError, ValueError):
        return []


class Transcriber:
    def __init__(self, cfg, status):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.langs = [l.strip() for l in cfg["languages"] if l.strip()]
        self.gloss = glossary.load(APP_DIR)
        names = voice_names()
        self.hot = {l: self.gloss.hotwords(names, l) for l in (None, *self.langs)}
        self.level = None  # volume típico da fala, para reconhecer ruído
        self.recent = []  # volume dos últimos trechos ao vivo
        self.heard = {}  # idioma -> segundos de fala clara já ouvidos nesta reunião
        self.ctx = {}  # idioma -> (fim em s, última fala), usado como contexto
        model_name = resolve_whisper_model(cfg["whisper_model"])
        dev = cfg["device"]
        if dev == "auto":
            tries = [("cuda", cfg["compute_type_gpu"]), ("cpu", "int8")]
        elif dev == "cuda":
            tries = [("cuda", cfg["compute_type_gpu"])]
        else:
            tries = [("cpu", "int8")]
        free_vram(cfg)
        last = None
        for device, ctype in tries:
            try:
                status(f"Carregando Whisper ({model_name}) em {device}… (1ª vez baixa ~800 MB)")
                self.model = WhisperModel(model_name, device=device, compute_type=ctype)
                self.device = device
                log.info("Whisper carregado: %s %s %s", model_name, device, ctype)
                return
            except Exception as e:
                last = e
                log.warning("Falha ao carregar em %s: %s", device, e)
        raise RuntimeError(f"Não foi possível carregar o Whisper: {last}")

    def lang_probs(self, audio):
        """{idioma: probabilidade} só com os idiomas da config."""
        if len(self.langs) == 1:
            return {self.langs[0]: 1.0}
        try:
            _, _, probs = self.model.detect_language(audio)
        except Exception as e:
            log.warning("detect_language falhou: %s", e)
            return {}
        return {l: p for l, p in probs if l in self.langs}

    @staticmethod
    def clear(probs, dur):
        """Idioma sem dúvida, ou None. Fala curta de verdade passa de 90% até com 0,5 s; respiração e fala cortada viram
        "en" com 10 a 65%."""
        k = max(probs, key=probs.get) if probs else None
        return k if k and (probs[k] >= 0.9 and dur >= 0.5 or probs[k] >= 0.8 and dur >= 2.5) else None

    def _pick_lang(self, audio):
        return self._settle(self.lang_probs(audio), len(audio) / SR)

    def _settle(self, probs, dur, near=()):
        """Idioma de uma fala. Na dúvida, só vale idioma que alguém falou com clareza nesta reunião, pesado por quanto
        ele aparece e por quem está colado (near)."""
        if not probs:
            return None
        sure, tot = self.clear(probs, dur), sum(self.heard.values())
        if sure or not tot:
            return sure or max(probs, key=probs.get)
        return max(self.heard, key=lambda l: max(probs.get(l, 0), 0.01) * (self.heard[l] / tot + near.count(l) / 2))

    def listen(self, regs):
        """Soma os idiomas falados com clareza."""
        for s, e, p in regs:
            k = self.clear(p, (e - s) / SR)
            if k:
                self.heard[k] = self.heard.get(k, 0) + (e - s) / SR

    def redo(self, audio, offset, lang):
        """Transcreve de novo uma fala num idioma definido, sem contexto. Devolve (texto, confiança)."""
        self.ctx.clear()
        segs = self._transcribe_run(audio, offset, lang)
        return (" " if lang != "zh" else "").join(g.text for g in segs).strip(), confidence(segs)

    def _split_langs(self, audio, s, e):
        """Quem emenda um idioma no outro ("…by Thursday. Resumindo, …") não faz pausa de 250 ms.
        Em regiões longas compara o idioma do começo e do fim; se mudar, divide nas micropausas."""
        if e - s < 5 * SR:
            return [[s, e, None]]
        pts = [s] + [int(c * SR) for c in quiet_cuts(audio, s / SR, e / SR, 1.2, 6.0)] + [e]
        if len(pts) < 3:
            return [[s, e, None]]
        parts = [[a, b, None] for a, b in zip(pts, pts[1:])]
        first, last = (self.lang_probs(audio[a:b]) for a, b, _ in (parts[0], parts[-1]))
        if first and last and max(first, key=first.get) == max(last, key=last.get):
            return [[s, e, {l: (first[l] + last[l]) / 2 for l in first}]]
        parts[0][2], parts[-1][2] = first, last
        return parts  # o meio é detectado em regions

    def regions(self, audio):
        """Fala separada nas pausas (>= 250 ms), cada uma com a chance de cada idioma: [[início, fim, {idioma: chance}]].
        Curta demais para detectar (< 0,4 s: "é", "tá") fica sem chance. Lista vazia = só ruído."""
        if len(self.langs) == 1:
            return [[0, len(audio), self.lang_probs(audio)]]
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        try:
            ts = get_speech_timestamps(audio, VadOptions(
                min_silence_duration_ms=250, speech_pad_ms=100, min_speech_duration_ms=200))
        except Exception as e:
            log.warning("VAD (idiomas) falhou: %s", e)
            ts = []
        if not ts:
            return [] if self._faint(audio) else [[0, len(audio), self.lang_probs(audio)]]
        regs = []
        for t in ts:
            x = audio[t["start"]:t["end"]]
            # quase inaudível e sem parecer idioma nenhum: cadeira, teclado, respiração longa
            if not self._is_noise(x) and not (self._faint(x) and not self.clear(self.lang_probs(x), len(x) / SR)):
                regs += self._split_langs(audio, t["start"], t["end"])
        for r in regs:
            if r[2] is None and r[1] - r[0] >= 0.4 * SR:
                r[2] = self.lang_probs(audio[r[0]:r[1]])
        return regs

    def _lang_runs(self, audio, regs):
        """Divide o trecho em blocos de idioma único, juntando regiões vizinhas do mesmo idioma. Forçar um idioma só
        num trecho com falas em outro faz o Whisper TRADUZIR em vez de transcrever."""
        n = len(audio)
        sure = [self.clear(p, (e - s) / SR) for s, e, p in regs]
        near = [[sure[j] for j in (i - 1, i + 1) if 0 <= j < len(regs) and sure[j]
                 and max(regs[i][0] - regs[j][1], regs[j][0] - regs[i][1]) < 0.8 * SR] for i in range(len(regs))]
        regs = [[s, e, self._settle(p, (e - s) / SR, k)] for (s, e, p), k in zip(regs, near)]
        last = None  # sem chance calculada, herda do vizinho
        for r in regs:
            last = r[2] = r[2] or last
        last = None
        for r in reversed(regs):
            last = r[2] = r[2] or last
        if regs[0][2] is None:
            return [(0, n, self._pick_lang(audio))]

        runs = []
        for s, e, lang in regs:
            if runs and runs[-1][2] == lang:
                runs[-1][1] = e
            else:
                runs.append([s, e, lang])
        # fronteiras no meio do silêncio entre blocos; primeiro/último cobrem as pontas
        out = []
        for i, (s, e, lang) in enumerate(runs):
            a = 0 if i == 0 else (runs[i - 1][1] + s) // 2
            b = n if i == len(runs) - 1 else (e + runs[i + 1][0]) // 2
            out.append((a, b, lang))
        return out

    def transcribe_chunk(self, audio, offset, words=False, alt=None, regs=None):
        """regs: o resultado de regions(), quando a gravação inteira já foi ouvida antes; sem ele, é ao vivo.
        alt: a mesma fala captada pelo outro caminho (reunião online na mesma sala). Se o principal saiu duvidoso,
        tenta por ele e fica com o que o Whisper entendeu melhor."""
        if len(audio) < int(SR * 0.4):
            return []
        if regs is None:  # ao vivo: vai conhecendo o volume e os idiomas conforme a reunião anda
            self.recent = [*self.recent[-29:], loudness(audio)]
            self.level = float(np.median(self.recent)) if len(self.recent) > 3 else None
            regs = self.regions(audio)
            self.listen(regs)
        if not regs:
            log.info("Ignorado (ruído) em %s", hms(offset))
            return []
        out = []
        for a, b, lang in self._lang_runs(audio, regs):
            segs = self._transcribe_run(audio[a:b], offset + a / SR, lang, words)
            if alt is not None and confidence(segs) < -0.6 and loudness(alt[a:b]) > 0.01:
                other = self._transcribe_run(alt[a:b], offset + a / SR, self._pick_lang(alt[a:b]), words)
                if confidence(other) > confidence(segs) + 0.15:
                    log.info("Usado o outro microfone em %s: %s -> %s", hms(offset + a / SR),
                             " ".join(g.text for g in segs), " ".join(g.text for g in other))
                    segs = other
            out += segs
        return out

    def _prompt(self, lang, offset):
        """Contexto: fim da fala anterior no MESMO idioma (em outro idioma induz tradução)."""
        tail = ""
        if self.cfg.get("use_context", True) and lang in self.ctx:
            end, text = self.ctx[lang]
            if 0 <= offset - end <= 30:
                tail = text[-60:] if lang == "zh" else text[-150:]
                if lang != "zh" and len(text) > 150:
                    tail = tail.partition(" ")[2]
        return ((ZH_PROMPT if lang == "zh" else "") + tail).strip() or None

    def set_level(self, audio, chunks):
        """Mede o volume da fala na gravação inteira."""
        lv = [loudness(audio[s:e]) for s, e in chunks if e - s >= SR]
        self.level = float(np.median(lv)) if lv else None

    def _is_noise(self, audio):
        """Estalo, respiração, cadeira: curto e bem mais baixo que a fala. O Whisper inventaria texto."""
        return len(audio) < 1.5 * SR and self._faint(audio, 0.2)

    def _faint(self, audio, ratio=0.1):
        """Muito mais baixo que a fala da reunião."""
        return bool(self.level) and loudness(audio) < ratio * self.level

    def _said(self, audio, s):
        """Alguém falou isso? "Obrigado" solto e som quase inaudível precisam de mais confiança: é o que ele inventa."""
        x = audio[int(s.start * SR):int(s.end * SR) + 1]
        if s.avg_logprob < -1.0 and (s.no_speech_prob > 0.6 or s.end - s.start < 3) or s.avg_logprob < -0.6 and self._faint(x):
            return False
        return not phantom(s.text) or s.avg_logprob > -0.5 and s.no_speech_prob < 0.5 and not self._faint(x, 0.25)

    def _transcribe_run(self, audio, offset, lang, words=False, hot=True):
        if len(audio) < int(SR * 0.4):
            return []
        if self._is_noise(audio):
            log.info("Ignorado (ruído) em %s", hms(offset))
            return []
        bad = False
        dur = len(audio) / SR
        segs, info = self.model.transcribe(
            audio,
            language=lang,
            beam_size=self.cfg["beam_size"],
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            initial_prompt=self._prompt(lang, offset),
            hotwords=self.hot.get(lang, self.hot[None]) if hot else None,
            word_timestamps=words,
            temperature=TEMPS,
        )
        lang = lang or info.language
        out = []
        for s in segs:
            text = s.text.strip()
            if not text:
                continue
            if not self._said(audio, s):
                log.info("Descartado (não é fala clara, %.2f) em %s: %s", s.avg_logprob, hms(offset + s.start), text[:80])
                continue
            if s.compression_ratio > 2.6 or self.gloss.is_leak(text) or too_fast(text, s.start, s.end, dur):
                log.info("Descartado (repetição/lista de siglas): %s", text[:120])
                bad = True
                continue
            if HALLUCINATION_RE.search(text):
                log.info("Descartado (alucinação provável): %s", text)
                continue
            if text.isupper() and len(text) > 4 and self.gloss.only_terms(text) is False:
                bad = True  # tudo em maiúsculas: foi puxado pela lista de siglas
            text = self.gloss.fix(text)
            # fala duvidosa, curta ou toda em maiúsculas não vira contexto, para não propagar erro
            if s.avg_logprob > -0.7 and s.end - s.start >= 1.5 and not text.isupper():
                self.ctx[lang] = (offset + s.end, text)
            else:
                self.ctx.pop(lang, None)
            out.append(Seg(offset + s.start, offset + s.end, lang, text,
                           [(offset + w.start, offset + w.end, w.word) for w in (s.words or [])], s.avg_logprob))
        if bad and hot:  # a própria dica atrapalhou: tenta sem ela
            return self._transcribe_run(audio, offset, lang, words, hot=False)
        return out

    def close(self):
        try:
            del self.model
        except AttributeError:
            pass
        gc.collect()


def split_speech(audio, max_s):
    """Agrupa regiões de fala (Silero VAD) em trechos de até max_s.
    Pausa > 1,5 s abre trecho novo (troca de falante/idioma)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(
        audio,
        VadOptions(min_silence_duration_ms=500, speech_pad_ms=200, max_speech_duration_s=max_s),
    )
    chunks, cur = [], None
    max_len, max_gap = int(max_s * SR), int(1.5 * SR)
    for t in ts:
        s, e = t["start"], t["end"]
        if cur and (e - cur[0]) <= max_len and (s - cur[1]) <= max_gap:
            cur[1] = e
        else:
            if cur:
                chunks.append(tuple(cur))
            cur = [s, e]
    if cur:
        chunks.append(tuple(cur))
    return chunks


# --------------------------------------------------------------------------- Microfone
def keep_awake(on):
    """Enquanto houver trabalho, o Windows não suspende nem apaga a tela. Vale para a thread que chamou, até ela terminar."""
    if os.name != "nt":
        return
    try:
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED (sem a tela, notebook na bateria suspende do mesmo jeito)
        if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003 if on else 0x80000000)):
            log.warning("O Windows não aceitou o pedido para não suspender.")
    except Exception as e:
        log.warning("Não deu para impedir a suspensão: %s", e)


class MicRecorder:
    """Captura do microfone com corte por silêncio (energia adaptativa).
    Cada trecho fechado vai para on_chunk(audio_16k, offset_s); no fim envia None.
    loop: sysaudio.Loopback, para somar o som do PC (reunião online). device None = só o som do PC.
    tracks_path: guarda microfone e PC separados (estéreo), para tracks.clean() juntar direito no fim.
    on_level(mic, pc): volume de cada um, umas 3 vezes por segundo.
    on_alert(msg): problema com o microfone, "" quando passa. Se ele cair, a gravação segue (silêncio no lugar dele, som do
    PC normal) e ele é religado sozinho."""
    DEAD_S, MUTE_S, RETRY_S = 1.8, 60.0, 2.0

    def __init__(self, device, on_chunk, cfg, wav_path, loop=None, on_level=None, tracks_path=None, on_alert=None):
        self.device = device
        self.on_alert = on_alert or (lambda msg: None)
        self.name, self.gen, self.last, self.heard = "", 0, 0.0, 0.0
        self.loop, self.on_level, self.mixer, self.tracks_path = loop, on_level, None, tracks_path
        self.on_chunk = on_chunk
        self.max_s = cfg["mic_max_chunk_s"]
        self.silence_s = cfg["mic_silence_s"]
        self.wav_path = wav_path
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.stream = None
        self.thread = None
        self.emitted = 0  # amostras (16 kHz) já enviadas

    def _cb(self, gen, sr, indata, frames, status):
        if gen != self.gen:
            return  # microfone antigo acordando depois de já termos trocado
        if status:
            log.info("mic status: %s", status)
        # os dois são lidos no mesmo instante: é o relógio do microfone que manda
        pc = self.loop.read(int(round(frames * SR / sr))) if self.loop else None
        x = indata[:, 0].copy()
        self.last = time.monotonic()
        if x.any():
            self.heard = self.last
        self.q.put((x, sr, pc))

    def _clock(self):
        """Sem microfone: o relógio do PC faz o papel dele."""
        n, t0, sent = SR // 10, time.monotonic(), 0
        while not self.stop_ev.is_set():
            time.sleep(max(0.0, t0 + (sent + 1) * 0.1 - time.monotonic()))
            self.q.put((np.zeros(n, np.float32), SR, self.loop.read(n)))
            sent += 1

    def _open(self, device):
        """Liga o microfone. 16 kHz direto ou, se o driver não aceitar, a taxa dele."""
        import sounddevice as sd

        self.gen += 1
        gen, err = self.gen, None
        for sr in (SR, None):
            sr = sr or int(sd.query_devices(device, "input")["default_samplerate"])
            s = None
            try:
                s = sd.InputStream(device=device, channels=1, samplerate=sr, dtype="float32", blocksize=sr // 10,
                                   callback=lambda x, n, t, status, sr=sr: self._cb(gen, sr, x, n, status))
                s.start()
                return s
            except Exception as e:
                err = e
                if s is not None:
                    s.close()
        raise err

    def _watch(self):
        """O microfone caiu (fone desligado, bateria, USB solto)? Nada avisa: só param de chegar blocos."""
        n, down, sent, tried, job, muted, seen = SR // 10, 0.0, 0, 0.0, None, False, time.monotonic()
        while not self.stop_ev.wait(0.05):
            now, before = time.monotonic(), seen
            seen = now
            if now - before > 0.5 and not down:
                continue  # o PC inteiro engasgou, não só o microfone: espera os blocos atrasados
            if not down:
                if now - self.last > self.DEAD_S:
                    log.warning("Microfone caiu: %s", self.name)
                    self.gen += 1  # o que ainda vier do antigo é ignorado
                    down, sent, tried, muted = max(self.last, now - 5), 0, 0.0, False
                    self.on_alert(f"O microfone parou ({self.name}). " + ("O som do PC continua sendo gravado. " if self.loop else "")
                                  + "Tentando religar…")
                elif now - self.heard > self.MUTE_S and not muted:
                    muted = True
                    self.on_alert("Nenhum som do microfone há 1 minuto. Se alguém falou perto dele, confira o botão de mudo do fone e do Windows.")
                elif muted and self.heard > now - 1:
                    muted = False
                    self.on_alert("")
                continue
            if self.last > down + 0.01 and self.last > now - 1:  # voltou
                log.info("Microfone de volta: %s", self.name)
                down, self.heard = 0.0, now
                self.on_alert("" if self.same else f"O microfone escolhido sumiu. Gravando agora por: {self.name}.")
                continue
            while down + (sent + 1) * 0.1 <= now:  # segura o relógio da gravação
                self.q.put((np.zeros(n, np.float32), SR, self.loop.read(n) if self.loop else None))
                sent += 1
            if (job is None or not job.is_alive()) and now - tried > self.RETRY_S:
                # em outra thread: fechar um dispositivo que sumiu pode travar
                tried, job = now, threading.Thread(target=self._reopen, args=(now - down > 8,), daemon=True)
                job.start()

    @staticmethod
    def _close(stream, wait=3):
        """Fecha sem ficar preso: dispositivo que sumiu pode travar o driver. Devolve False se travou."""
        def fn():
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass
        t = threading.Thread(target=fn, daemon=True)
        t.start()
        t.join(wait)
        return not t.is_alive()

    def _reopen(self, any_mic):
        """Religa o microfone escolhido. Se ele sumiu da lista, ou não liga há uns segundos (any_mic), usa outro."""
        import sounddevice as sd

        try:
            old, self.stream = self.stream, None
            if old is not None and not self._close(old):
                self.stuck = True
            if not self.stuck:
                sd._terminate()  # o PortAudio só enxerga dispositivo novo ao reiniciar
                sd._initialize()
            devs, default = list_input_devices()
            pick = [i for i, name in devs if name == self.wanted]
            if not pick or any_mic:
                pick += [i for i in [default, *(i for i, _ in devs)] if i in dict(devs) and i not in pick]
            for i in dict.fromkeys(pick):
                if self.stop_ev.is_set():
                    return
                try:
                    self.name, self.same = dict(devs)[i], dict(devs)[i] == self.wanted
                    self.stream = self._open(i)
                    break
                except Exception as e:
                    log.info("Microfone %s não ligou: %s", self.name, e)
            if self.stop_ev.is_set() and self.stream is not None:
                self._close(self.stream)
        except Exception as e:
            log.info("Microfone ainda não voltou: %s", e)

    def start(self):
        import sounddevice as sd

        if self.loop:
            from sysaudio import Mixer

            self.mixer = Mixer()
            self.loop.start()
        if self.device is None:
            threading.Thread(target=self._clock, daemon=True).start()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return
        try:
            self.name = sd.query_devices(self.device)["name"]
        except Exception:
            self.name = "microfone"
        self.wanted, self.same, self.stuck = self.name, True, False
        self.stream = self._open(self.device)
        self.last = self.heard = time.monotonic() + 3  # folga para o driver ligar
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        threading.Thread(target=self._watch, daemon=True).start()

    def stop(self):
        self.stop_ev.set()
        if self.loop:
            self.loop.stop()
        stream, self.stream = self.stream, None
        if stream is not None:
            self._close(stream)

    def _loop(self):
        wav = wave.open(self.wav_path, "wb")
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        duo = None
        if self.tracks_path:
            duo = wave.open(self.tracks_path, "wb")
            duo.setnchannels(2)
            duo.setsampwidth(2)
            duo.setframerate(SR)
        buf, buf_len, buf_peak = [], 0, 0.0
        floor = None  # piso de ruído: cai na hora, sobe devagar (~2x a cada 2 min)
        silent_run = 0.0
        top, blocks = [0.0, 0.0], 0

        def emit(keep=0):
            """Fecha o trecho; keep = nº de blocos finais que ficam para o próximo."""
            nonlocal buf, buf_len, buf_peak
            rest = buf[len(buf) - keep:] if keep else []
            if keep:
                buf = buf[:-keep]
            if buf:
                audio = np.concatenate(buf)
                if has_speech(audio):  # Silero VAD (CPU): descarta trechos sem fala
                    self.on_chunk((audio, self.emitted / SR))
                self.emitted += len(audio)
            buf, buf_len = rest, sum(map(len, rest))
            buf_peak = max((rms_of(b) for b in rest), default=0.0)

        def rms_of(b):
            return float(np.sqrt(np.mean(b ** 2)))

        def quietest():
            """Fala contínua: corta no bloco mais silencioso dos últimos 4 s, não no meio da palavra."""
            n = min(40, len(buf) // 2)
            lv = [rms_of(b) for b in buf[-n:]]
            return n - 1 - int(np.argmin(lv)) if lv else 0

        try:
            while not (self.stop_ev.is_set() and self.q.empty()):
                try:
                    block, sr, pc = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                block = to_16k(block, sr)
                if not len(block):
                    continue
                if self.on_level:
                    top = [max(top[0], rms_of(block)), max(top[1], rms_of(pc) if pc is not None and len(pc) else 0.0)]
                    blocks += 1
                    if blocks % 3 == 0:
                        self.on_level(*top)
                        top = [0.0, 0.0]
                if pc is not None:
                    n = min(len(block), len(pc))
                    if duo:
                        duo.writeframes((np.clip(np.stack([block[:n], pc[:n]], 1), -1, 1) * 32767).astype("<i2").tobytes())
                    block = self.mixer(block[:n], pc[:n])
                wav.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
                rms = rms_of(block)
                floor = rms if floor is None else min(floor * 1.0005, max(rms, 1e-5))
                thr = max(floor * 2.5, 0.004)
                buf.append(block)
                buf_len += len(block)
                buf_peak = max(buf_peak, rms)
                silent_run = silent_run + len(block) / SR if rms < thr else 0.0
                dur = buf_len / SR
                if buf_peak < thr and dur >= 2.0:
                    emit()  # provável silêncio: has_speech() decide
                elif dur >= 3.0 and silent_run >= self.silence_s:
                    emit()
                elif dur >= self.max_s:
                    emit(quietest())
            if buf:
                emit()
        except Exception:
            log.error("Erro na captura: %s", traceback.format_exc())
        finally:
            wav.close()
            if duo:
                duo.close()
            self.on_chunk(None)


def has_speech(audio):
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        return bool(get_speech_timestamps(audio, VadOptions(min_speech_duration_ms=250)))
    except Exception as e:
        log.warning("VAD falhou: %s", e)
        return True


def list_input_devices():
    """Dispositivos de entrada do host API padrão (evita duplicatas MME/WASAPI/DS)."""
    import sounddevice as sd

    default_in = sd.default.device[0]
    devices = sd.query_devices()
    hostapi = devices[default_in]["hostapi"] if default_in is not None and default_in >= 0 else 0
    out = [(i, d["name"]) for i, d in enumerate(devices)
           if d["max_input_channels"] > 0 and d["hostapi"] == hostapi]
    return out, default_in


# --------------------------------------------------------------------------- LLM (Ollama)
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ATA_SCHEMA = {
    "type": "object",
    "properties": {
        "titulo": {"type": "string"},
        "resumo": {"type": "string"},
        "topicos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"titulo": {"type": "string"}, "resumo": {"type": "string"}},
                "required": ["titulo", "resumo"],
            },
        },
        "decisoes": {"type": "array", "items": {"type": "string"}},
        "acoes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "responsavel": {"type": "string"},
                    "tarefa": {"type": "string"},
                    "prazo": {"type": "string"},
                },
                "required": ["responsavel", "tarefa", "prazo"],
            },
        },
        "proximos_passos": {"type": "array", "items": {"type": "string"}},
        "pendencias": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["titulo", "resumo", "topicos", "decisoes", "acoes", "proximos_passos", "pendencias"],
}

LABELS = {
    "português": dict(resumo="Resumo", topicos="Tópicos", decisoes="Decisões",
                      acoes="Ações e responsáveis", resp="Responsável", tarefa="Tarefa",
                      prazo="Prazo", prox="Próximos passos", pend="Pendências", data="Data",
                      fonte="Fonte", dur="Duração", part="Participantes", nd="não definido", ni="não identificado"),
    "English": dict(resumo="Summary", topicos="Topics", decisoes="Decisions",
                    acoes="Action items", resp="Owner", tarefa="Task", prazo="Due",
                    prox="Next steps", pend="Open issues", data="Date", fonte="Source",
                    dur="Duration", part="Participants", nd="not defined", ni="not identified"),
    "中文": dict(resumo="摘要", topicos="议题", decisoes="决定", acoes="行动项与负责人",
                resp="负责人", tarefa="任务", prazo="截止日期", prox="下一步", pend="待定事项",
                data="日期", fonte="来源", dur="时长", part="参会人员", nd="未定", ni="未识别"),
}


SPK_LINE_RE = re.compile(r"^\[\d+:\d+:\d+\]\s*\[[\w-]+\]\s*\[([^\]]+)\]")


def system_prompt(lang, speakers=False, gloss=""):
    L = LABELS.get(lang, LABELS["português"])
    return (
        "Sua tarefa é redigir a ata de uma reunião.\n"
        "A transcrição foi gerada por reconhecimento de fala automático e pode MISTURAR português, "
        "inglês e chinês, com erros de reconhecimento. " + (
            "Cada linha tem [tempo] [idioma] [quem fala] fala.\n" if speakers else
            "Cada linha tem [tempo] [idioma] fala. Não há identificação de falantes.\n") +
        "Regras:\n"
        f"- Escreva TODO o conteúdo do JSON em {lang}, traduzindo falas de outros idiomas. "
        "Mantenha nomes próprios, siglas, códigos de peça e termos técnicos como aparecem.\n"
        + (
            "- Responsável: quem vai executar a tarefa.\n"
            "  * Se quem fala assume em 1ª pessoa ('eu faço', 'deixa comigo', 'I'll do it', '我来做'), o "
            "responsável é o nome entre colchetes DAQUELA linha.\n"
            "  * Se alguém pede ('você pode…?', 'can you…?') e outra pessoa aceita em seguida, o responsável "
            "é quem aceitou.\n"
            "  * Se um nome é citado ('fica com o X', 'X vai…'), é o X.\n"
            f"  * Senão, use \"{L['nd']}\". Nunca escreva 'eu', 'você', 'I' ou '我' como responsável.\n"
            "- 'Falante 1', 'Falante 2'… são pessoas ainda sem nome: copie o rótulo exatamente assim, em "
            "qualquer idioma, sem traduzir e sem adivinhar o nome.\n"
            if speakers else
            "- Responsável: atribua só quando a transcrição indicar claramente quem fará "
            f"(nome citado, 'fica com o X', 'X vai…'). Se alguém assume em 1ª pessoa sem nome, use \"{L['ni']}\". "
            f"Caso contrário use \"{L['nd']}\".\n") +
        "- Nomes: escreva só o nome, sem cargo, sem parênteses e sem juntar dois nomes.\n"
        "- Ações: inclua TODA tarefa combinada, mesmo dita de passagem e mesmo sem dono "
        f"(nesse caso o responsável é \"{L['nd']}\"). "
        "Ex.: 'só falta calibrar o robô', sem dizer quem, é uma ação sem dono.\n"
        "- Pendências: tudo que ficou sem resposta, sem data ou aguardando aprovação de alguém. Não repita o "
        "mesmo assunto com outras palavras.\n"
        "- O que ainda vai ser feito fica no futuro ('vai abrir o chamado'), nunca no passado.\n"
        f"- Prazo: só se mencionado; senão \"{L['nd']}\".\n"
        "- Datas e dias da semana: copie como foram ditos, sem recalcular nem trocar o dia. Em chinês o mês "
        "vem antes do dia (12月11号 = 11 de dezembro). Se houver a tradução do dia entre parênteses, use-a.\n"
        "- Decisões: apenas o que o grupo decidiu ou acordou. Não repita aqui as tarefas das ações.\n"
        + (f"- Significado das siglas: {gloss}. Use a sigla no texto.\n" if gloss else "") +
        "- Não invente nada. Ignore conversa paralela e trechos sem sentido.\n"
        "- Seja conciso e objetivo.\n"
        + IN_LANG.get(lang, IN_LANG["português"])
    )


class LLMError(RuntimeError):
    pass


class BadAnswer(LLMError):
    """O modelo respondeu, mas a resposta não serve (cortada, vazia, fora do formato). Com menos texto costuma dar certo."""


# --- idioma da ata: modelos pequenos tendem a responder no idioma da transcrição
IN_LANG = {
    "português": "IMPORTANTE: escreva todos os textos do JSON em português.",
    "English": "IMPORTANT: write every text value of the JSON in English, even though these instructions and "
               "the transcript are in other languages. Keep the JSON keys unchanged.",
    "中文": "重要：JSON 中的所有文字内容必须用简体中文书写，即使说明和会议记录是其他语言。JSON 的键名保持不变。",
}
_PT = set("de que não uma para com do da dos das foi são será até pela pelo na no em os as ao à mais também "
          "e o a um é ou se por sobre".split())
_EN = set("the of and to will is for was be by not on in with has have that this are from an it at or as were".split())


ZH_FIX_PROMPT = (
    "你是工厂会议语音识别结果的校对员。输入是一个 JSON 数组，每一项是一句识别结果。识别软件有时会把词写成读音相同或相近的错字"
    "（例如把“焊接”写成“汉界”，把“工位”写成“公位”）。\n"
    "规则：\n- 只改正读音相同或相近、放在句子里不通的错字。\n- 不要改写、润色、增加、删除内容，不要改变语序。\n"
    "- 数字、英文和缩写保持不变。\n- 没有错误的句子原样返回。\n- 返回的句子数量和顺序必须与输入相同。")


def _zh_fix_ok(old, new):
    """Aceita só troca pontual de caracteres: mesmos números e siglas, mesmo tamanho, quase tudo igual."""
    latin = lambda t: re.findall(r"[a-z]+|\d+", t.lower())
    if not new or latin(old) != latin(new) or "\n" in new:
        return False
    a, b = (re.sub(r"[\W_]+", "", t) for t in (old, new))
    if len(a) != len(b):
        return False
    diff = sum(x != y for x, y in zip(a, b))
    return 0 < diff <= max(1, 0.25 * len(a))


def fix_zh(cfg, texts):
    """Devolve {índice: texto corrigido} para as falas em chinês com palavra trocada por outra de som parecido."""
    terms = glossary.load(APP_DIR).zh_terms()
    system = ZH_FIX_PROMPT + (f"\n常用术语：{'、'.join(terms[:60])}" if terms else "")
    schema = {"type": "object", "properties": {"frases": {"type": "array", "items": {"type": "string"}}},
              "required": ["frases"]}
    out = {}
    for k in range(0, len(texts), 15):
        part = texts[k:k + 15]
        body = {"model": cfg["llm_model"], "stream": False, "keep_alive": "2m", "format": schema, "think": False,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": json.dumps(part, ensure_ascii=False)}],
                "options": {"temperature": 0, "num_ctx": cfg["num_ctx"], "num_predict": 2000}}
        try:
            resp = ollama_chat(cfg, body, timeout=300)
        except LLMError as e:
            if "think" not in str(e).lower():
                raise
            body.pop("think")
            resp = ollama_chat(cfg, body, timeout=300)
        try:
            new = json.loads((resp.get("message") or {}).get("content") or "")["frases"]
        except (ValueError, KeyError, TypeError):
            log.warning("Revisão do chinês: resposta inválida")
            continue
        if not isinstance(new, list) or len(new) != len(part):
            log.warning("Revisão do chinês: %s frases devolvidas para %d", len(new), len(part))
            continue
        for i, (a, b) in enumerate(zip(part, new)):
            b = str(b).strip()
            if b == a:
                continue
            ok = _zh_fix_ok(a, b)
            log.info("Chinês %s: %s -> %s", "corrigido" if ok else "mantido (mudança grande demais)", a, b)
            if ok:
                out[k + i] = b
    return out


def unload_llm(cfg):
    try:
        ollama_request(cfg, "/api/generate", {"model": cfg["llm_model"], "keep_alive": 0}, timeout=30)
    except LLMError:
        pass


def free_vram(cfg):
    """O modelo da ata fica uns minutos na placa de vídeo depois de usado. Em 4 GB ele e o Whisper não cabem juntos."""
    try:
        if not ollama_request(cfg, "/api/ps", timeout=3).get("models"):
            return
        unload_llm(cfg)
        end = time.monotonic() + 8
        while ollama_request(cfg, "/api/ps", timeout=3).get("models") and time.monotonic() < end:
            time.sleep(0.3)
    except LLMError:
        pass  # Ollama fechado: nada a liberar


def ata_text(ata):
    return " ".join([ata["resumo"], *(t["resumo"] for t in ata["topicos"]), *(a["tarefa"] for a in ata["acoes"]),
                     *ata["decisoes"], *ata["proximos_passos"], *ata["pendencias"]])


def text_lang(text):
    """português | English | 中文 | None (texto curto demais para saber)"""
    zh = len(CJK_RE.findall(text))
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    if zh > 0.25 * (zh + sum(map(len, words))) and zh >= 10:
        return "中文"
    pt, en = sum(w in _PT for w in words), sum(w in _EN for w in words)
    if pt + en < 5:
        return None
    return "português" if pt > en else "English"


def date_ata(ata, when, lang, old=None, old_when=None):
    """Põe o dia do calendário nos prazos falados: "Até sexta" -> "Até sexta (18/12/2026)". when = dia da reunião.
    old: ata antes de uma edição; o que a pessoa escreveu ou apagou à mão não é mexido."""
    def base(w):
        try:
            return datetime.datetime.strptime(str(w)[:10], "%d/%m/%Y").date()
        except ValueError:
            return None
    day, before = base(when), base(old_when)
    known = {a["prazo"] for a in old["acoes"]} | set(old["proximos_passos"]) if old else set()

    def fix(t):
        if not day:
            return t
        if t in known:  # não foi editado: só muda se a data da reunião mudou e o dia era nosso
            return dates.annotate(t, day, lang) if before and before != day and dates.annotate(t, before, lang) == t else t
        if old and (dates.strip(t) != t or t in {dates.strip(k) for k in known}):
            return t
        return dates.annotate(t, day, lang)
    undef = {v for l in LABELS.values() for v in (l["nd"], l["ni"])}
    return {**ata, "acoes": [{**a, "prazo": a["prazo"] if a["prazo"] in undef else fix(a["prazo"])} for a in ata["acoes"]],
            "proximos_passos": [fix(t) for t in ata["proximos_passos"]]}


# de onde veio o áudio, no idioma da ata (nome de arquivo fica como está)
_SOURCES = {"microfone": {"English": "microphone", "中文": "麦克风"},
            "reunião online": {"English": "online meeting", "中文": "线上会议"}}


def source_label(fonte, lang):
    return _SOURCES.get(fonte, {}).get(lang, fonte)


# siglas que mudam de idioma; a LLM costuma copiar a que ouviu
_TERMS = {"English": {"CLP": "PLC", "CLPs": "PLCs", "TI": "IT"}, "中文": {"CLP": "PLC", "TI": "IT"}, "português": {"IT": "TI"}}


def localize_words(text, lang):
    table = _TERMS.get(lang)
    if not table:
        return text
    rx = r"(?<![A-Za-z0-9])(" + "|".join(sorted(table, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
    return re.sub(r"\b([Aa]) (?=IT\b)", r"\1n ", re.sub(rx, lambda m: table[m[1]], text))


def localize_terms(ata, lang):
    if lang not in _TERMS:
        return ata
    fixed = map_text(ata, lambda t: localize_words(t, lang))
    return {**fixed, "acoes": [{**a, "responsavel": b["responsavel"]} for a, b in zip(fixed["acoes"], ata["acoes"])]}


def drop_repeated_decisions(ata):
    """Tira de 'decisões' o que só repete uma tarefa já listada em 'ações'."""
    def stems(t):
        return {w[:5] for w in re.findall(r"[^\W\d_]{4,}|\d{2,}", t.lower()) if not CJK_RE.search(w)} | \
            {t[i:i + 2] for i in range(len(t) - 1) if CJK_RE.match(t[i]) and CJK_RE.match(t[i + 1])}

    def repeated(d):
        for a in ata["acoes"]:
            who = a["responsavel"].strip()
            if len(who) < 2 or who.lower() not in d.lower():
                continue
            rest = stems(re.sub(re.escape(who), " ", d, flags=re.IGNORECASE))
            if rest and len(rest & stems(a["tarefa"] + " " + a["prazo"])) >= 0.5 * len(rest):
                return True
        return False

    ata["decisoes"] = [d for d in ata["decisoes"] if not repeated(d)]
    return ata


def ollama_request(cfg, path, body=None, timeout=1800, stop=None):
    """stop: função que diz se é para desistir no meio. Fechar a conexão faz o Ollama parar de gerar."""
    url = cfg["ollama_url"].rstrip("/") + path
    if stop:
        body = {**body, "stream": True}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with _NO_PROXY.open(req, timeout=timeout) as r:
            if not stop:
                return json.load(r)
            text, last = [], {}
            for ln in r:
                if stop():
                    raise InterruptedError
                last = json.loads(ln)
                if last.get("error"):
                    raise LLMError(f"Ollama HTTP 500: {last['error']}")
                text.append((last.get("message") or {}).get("content") or "")
            return {**last, "message": {"content": "".join(text)}}
    except InterruptedError:
        raise
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")
    except (urllib.error.URLError, OSError) as e:
        raise LLMError(f"Ollama não acessível em {cfg['ollama_url']} ({e})")


_no_full_gpu = 0.0  # até quando não insistir em pôr o modelo inteiro na placa de vídeo


def ollama_chat(cfg, body, timeout=1800, stop=None):
    """/api/chat com o modelo inteiro na placa de vídeo. Em placa de 4 GB o Ollama, por folga, deixa metade no processador
    e a ata sai ~3x mais devagar, mesmo cabendo. Se não couber, volta para a divisão que ele escolher."""
    global _no_full_gpu
    if cfg.get("llm_full_gpu", True) and time.time() > _no_full_gpu:
        try:
            return ollama_request(cfg, "/api/chat", {**body, "options": {**body["options"], "num_gpu": 99}}, timeout, stop)
        except LLMError as e:
            if "HTTP 5" not in str(e):
                raise
            _no_full_gpu = time.time() + 900
            log.warning("Modelo inteiro na placa de vídeo não deu (%s). Usando a divisão do Ollama.", e)
    return ollama_request(cfg, "/api/chat", body, timeout, stop)


def llm_speed(resp):
    return f"{resp.get('eval_count', 0) / max(resp.get('eval_duration') or 0, 1) * 1e9:.0f} tok/s" if resp.get("eval_duration") else "?"


def ollama_check(cfg):
    try:
        tags = ollama_request(cfg, "/api/tags", timeout=5)
    except LLMError as e:
        return False, f"{e}. Abra o Ollama."
    want = cfg["llm_model"].lower()
    if ":" not in want:
        want += ":latest"
    names = [m.get("name", "").lower() for m in tags.get("models", [])]
    if want not in names:
        return False, f"Modelo não encontrado no Ollama. Rode: ollama pull {cfg['llm_model']}"
    return True, f"Ollama OK ({cfg['llm_model']})"


def normalize_ata(d):
    out = {
        "titulo": str(d.get("titulo", "")).strip(),
        "resumo": str(d.get("resumo", "")).strip(),
        "topicos": [], "decisoes": [], "acoes": [], "proximos_passos": [], "pendencias": [],
    }
    for t in d.get("topicos", []) or []:
        if isinstance(t, dict):
            out["topicos"].append({"titulo": str(t.get("titulo", "")), "resumo": str(t.get("resumo", ""))})
    for k in ("decisoes", "proximos_passos", "pendencias"):
        out[k] = [str(x).strip() for x in (d.get(k) or []) if str(x).strip()]
    for a in d.get("acoes", []) or []:
        if isinstance(a, dict):
            out["acoes"].append({k: str(a.get(k, "")).strip() for k in ("responsavel", "tarefa", "prazo")})
    return out


ATA_SKELETON = json.dumps({
    "titulo": "...", "resumo": "...",
    "topicos": [{"titulo": "...", "resumo": "..."}],
    "decisoes": ["..."],
    "acoes": [{"responsavel": "...", "tarefa": "...", "prazo": "..."}],
    "proximos_passos": ["..."], "pendencias": ["..."],
}, ensure_ascii=False)


def ata_vazia(a):
    return not (a["titulo"] or a["resumo"] or any(
        a[k] for k in ("topicos", "decisoes", "acoes", "proximos_passos", "pendencias")))


def _parse_ata(text):
    """Extrai o JSON da resposta (tolera texto/```json em volta e objeto embrulhado {"ata": {...}})."""
    text = (text or "").strip()
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("sem objeto JSON na resposta")
    d = json.loads(text[i:j + 1])
    if not isinstance(d, dict):
        raise ValueError("JSON não é um objeto")
    d = {str(k).strip().lower(): v for k, v in d.items()}
    if "titulo" not in d and "resumo" not in d and len(d) == 1 and isinstance(next(iter(d.values())), dict):
        d = {str(k).strip().lower(): v for k, v in next(iter(d.values())).items()}
    return normalize_ata(d)


def canon_speakers(ata):
    """A LLM às vezes traduz o rótulo (Speaker 2, 发言人2); volta para 'Falante 2'."""
    fix = lambda s: re.sub(r"(?<![A-Za-z])(?:Falante|Speaker|Orador|发言人|说话人|讲话人)[\s_]*0?(\d+)", r"Falante \1", s,
                           flags=re.IGNORECASE)
    return map_text(ata, fix)


def map_text(x, fn):
    if isinstance(x, str):
        return fn(x)
    if isinstance(x, list):
        return [map_text(v, fn) for v in x]
    if isinstance(x, dict):
        return {k: map_text(v, fn) for k, v in x.items()}
    return x


def ensure_lang(cfg, ata, lang):
    """Se a LLM ignorou o idioma pedido, traduz a ata pronta (tarefa bem mais fácil para ela)."""
    got = text_lang(ata_text(ata))
    if got in (None, lang):
        return ata
    log.info("Ata saiu em %s, pedida em %s: traduzindo", got, lang)
    L = LABELS.get(lang, LABELS["português"])
    name = {"português": "Brazilian Portuguese", "English": "English", "中文": "Simplified Chinese (简体中文)"}.get(lang, lang)
    system = (f"You are a translator. Translate every text value of the JSON below into {name}. "
              "Keep the same keys, the same number of items in every list and the same order. Do not summarize, "
              "add or remove anything. Keep people's names, acronyms, part codes and numbers unchanged.\n" + IN_LANG[lang])
    src = json.dumps(ata, ensure_ascii=False)
    if est_tokens(src) > 1800:  # longa demais para voltar numa resposta só: frase a frase
        from translate import Translator

        return Translator(cfg, got, lang, {a["responsavel"] for a in ata["acoes"]}).ata(ata)
    for _ in range(2):
        try:
            new = llm_json(cfg, lang, src + "\n\n" + IN_LANG[lang], system=system)
        except LLMError as e:
            log.warning("Tradução da ata falhou: %s", e)
            continue
        if len(new["acoes"]) == len(ata["acoes"]) and text_lang(ata_text(new)) in (None, lang):
            undefined = {v for l in LABELS.values() for v in (l["nd"], l["ni"])}
            for a, b in zip(new["acoes"], ata["acoes"]):  # nomes nunca são traduzidos
                a["responsavel"] = L["nd"] if b["responsavel"].lower() in undefined else b["responsavel"]
            return new
    log.warning("A ata ficou em %s: a LLM não conseguiu traduzir", got)
    return ata


def llm_object(cfg, system, user, schema, example=None, stop=None):
    """Uma chamada com saída estruturada. Tenta de novo uma vez; LLMError se não vier um objeto.
    example: (pergunta, resposta) de exemplo, como se já tivesse acontecido."""
    shot = [{"role": "user", "content": example[0]}, {"role": "assistant", "content": example[1]}] if example else []
    last = None
    for temp in (0, 0.3):
        body = {"model": cfg["llm_model"], "stream": False, "keep_alive": "3m", "format": schema, "think": False,
                "messages": [{"role": "system", "content": system}, *shot, {"role": "user", "content": user}],
                "options": {"temperature": temp, "num_ctx": cfg["num_ctx"], "num_predict": 3000}}
        try:
            resp = ollama_chat(cfg, body, stop=stop)
        except LLMError as e:
            if "think" not in str(e).lower():
                raise
            body.pop("think")
            resp = ollama_chat(cfg, body, stop=stop)
        text = (resp.get("message") or {}).get("content") or ""
        if list(schema["properties"]) != ["resposta"]:  # conferência frase a frase: encheria o log
            what = "/".join(schema["properties"])
            log.info("LLM %s done=%s eval=%s prompt=%s %s", "tradução" if what.startswith("1") else what, resp.get("done_reason"),
                     resp.get("eval_count"), resp.get("prompt_eval_count"), llm_speed(resp))
        if resp.get("done_reason") == "length":  # repetir dá no mesmo e custa 1 min: quem chamou tenta com menos texto
            raise BadAnswer("resposta cortada (limite de tokens)")
        try:
            d = json.loads(text)
            if isinstance(d, dict):
                return d
            last = "não é um objeto"
        except ValueError as e:
            last = e
    raise BadAnswer(f"resposta inválida da LLM ({last})")


def llm_json(cfg, lang, user_msg, speakers=False, gloss="", system=None):
    """Pede a ata ao Ollama. 'think': false é necessário: o Ollama marca o Qwen3-Instruct como
    modelo com raciocínio e, sem isso, a resposta estruturada pode vir vazia."""
    msgs = [{"role": "system", "content": system or system_prompt(lang, speakers, gloss)}, {"role": "user", "content": user_msg}]
    hint = ("\n\nResponda SOMENTE com um objeto JSON neste formato (preencha tudo a partir da "
            f"transcrição; listas podem ter vários itens):\n{ATA_SKELETON}")
    attempts = [  # (format, temperatura, dica de formato no prompt)
        (ATA_SCHEMA, 0.2, False),
        ("json", 0.2, True),
        (None, 0.1, True),
    ]
    last, send_think = None, True
    for fmt, temp, with_hint in attempts:
        body = {
            "model": cfg["llm_model"],
            "messages": msgs if not with_hint else
            [msgs[0], {"role": "user", "content": user_msg + hint}],
            "stream": False,
            "keep_alive": "2m",
            "options": {"temperature": temp, "num_ctx": cfg["num_ctx"], "num_predict": 3000},
        }
        if fmt is not None:
            body["format"] = fmt
        if send_think:
            body["think"] = False
        try:
            resp = ollama_chat(cfg, body)
        except LLMError as e:
            if send_think and "think" in str(e).lower():  # Ollama antigo / modelo sem suporte a 'think'
                send_think = False
                body.pop("think", None)
                resp = ollama_chat(cfg, body)
            else:
                raise
        msg = resp.get("message", {}) or {}
        content, thinking = msg.get("content", "") or "", msg.get("thinking", "") or ""
        log.info("LLM format=%s done=%s eval=%s prompt=%s content=%d chars thinking=%d chars | %s",
                 "schema" if isinstance(fmt, dict) else fmt, resp.get("done_reason"),
                 resp.get("eval_count"), resp.get("prompt_eval_count"), len(content), len(thinking),
                 content[:300].replace("\n", " "))
        if resp.get("done_reason") == "length":
            last = "resposta cortada (limite de tokens)"
            continue
        texts = [t for t in (content, thinking) if t.strip()]
        if not texts:
            last = "resposta vazia"
        for text in texts:
            try:
                ata = _parse_ata(text)
            except (ValueError, json.JSONDecodeError, AttributeError) as e:
                last = e
                continue
            if ata_vazia(ata):
                last = "a LLM devolveu a ata vazia"
                continue
            return canon_speakers(ata) if speakers else ata
        log.warning("Resposta inútil do LLM (%s): %s", last, (content or thinking)[:500])
    raise BadAnswer(f"A LLM não gerou uma ata válida ({last}). Detalhes em meeting_assistant.log.")


def by_parts(lines, fn):
    """fn(lines) -> [resultado]. Se a resposta não servir, divide o trecho ao meio e tenta de novo, até sobrar um pedaço curto."""
    try:
        return fn(lines)
    except BadAnswer as e:
        if len(lines) < 2 or est_tokens(str(lines)) < 400:
            log.error("Trecho fora da ata, a LLM não respondeu: %s | %s", e, str(lines)[:300])
            return []
        log.warning("Trecho de %d falas sem resposta (%s): dividindo", len(lines), e)
        k = len(lines) // 2
        return by_parts(lines[:k], fn) + by_parts(lines[k:], fn)


def merge_atas(cfg, lang, parts):
    """Junta as atas dos trechos sem a LLM: reescrever tudo numa resposta só estoura o limite em reunião longa."""
    from minutes import SUM_SCHEMA, same, same_title, sentences, summary_prompt

    out = {"titulo": "", "resumo": "", "topicos": [], "decisoes": [], "acoes": [], "proximos_passos": [], "pendencias": []}
    for p in parts:
        for t in p["topicos"]:
            old = next((o for o in out["topicos"] if same_title(o["titulo"], t["titulo"])), None)
            if old:
                new = [s for s in sentences(t["resumo"]) if not any(same(s, o, 0.8) for o in sentences(old["resumo"]))]
                old["resumo"] = " ".join([old["resumo"], *new]).strip()
            else:
                out["topicos"].append(dict(t))
        for k in ("decisoes", "proximos_passos", "pendencias"):
            out[k] += [x for x in p[k] if not any(same(x, o, 0.8) for o in out[k])]
        for a in p["acoes"]:
            if not any(a["responsavel"] == o["responsavel"] and same(a["tarefa"], o["tarefa"], 0.8) for o in out["acoes"]):
                out["acoes"].append(a)
    src = "\n".join(f"- {p['titulo']}: {p['resumo']}" for p in parts)
    try:
        d = llm_object(cfg, summary_prompt(lang) + "\n" + IN_LANG.get(lang, IN_LANG["português"]), src[:9000], SUM_SCHEMA)
        out["titulo"], out["resumo"] = str(d.get("titulo") or "").strip(), str(d.get("resumo") or "").strip()
    except BadAnswer as e:
        log.warning("Resumo geral falhou: %s", e)
    out["titulo"] = out["titulo"] or parts[0]["titulo"]
    out["resumo"] = out["resumo"] or " ".join(s for p in parts for s in sentences(p["resumo"])[:1])
    return out


def chunk_lines(lines, budget):
    chunks, cur, cur_t = [], [], 0.0
    for ln in lines:
        t = est_tokens(ln) + 1
        if cur and cur_t + t > budget:
            chunks.append(cur)
            cur, cur_t = [], 0.0
        cur.append(ln)
        cur_t += t
    if cur:
        chunks.append(cur)
    return chunks


def generate_ata(lines, cfg, lang, status):
    """Extrai por trecho e junta, respeitando o contexto do modelo."""
    terms = glossary.load(APP_DIR)
    heard = lambda m: m[1] + terms.fix(m[2])  # termo posto no glossário depois da gravação, ou transcrição de outro programa
    lines = [gloss_dates(re.sub(r"^((?:\[[^\]]*\]\s*)*)(.*)$", heard, ln), lang) for ln in lines]
    end = "\n\n" + IN_LANG.get(lang, IN_LANG["português"])

    def done(ata):
        if text_lang(ata_text(ata)) not in (None, lang):
            status("Traduzindo a ata…")
        return localize_terms(drop_repeated_decisions(ensure_lang(cfg, ata, lang)), lang)

    chunks = chunk_lines(lines, cfg["chunk_tokens"])
    if not chunks:
        raise LLMError("Transcrição vazia.")
    spk = any(SPK_LINE_RE.match(ln) for ln in lines)
    gloss = terms.for_llm("\n".join(lines))
    try:
        if spk:
            try:
                from minutes import Minutes

                ata = Minutes(cfg, lang, status).run(lines)
                if not ata_vazia(ata):
                    return done(ata)
            except (LLMError, KeyError, TypeError, AttributeError, IndexError) as e:
                log.error("Ata em etapas falhou, usando o modo simples: %s", traceback.format_exc() or e)
        if len(chunks) == 1:
            status("Gerando ata…")
            try:
                return done(llm_json(
                    cfg, lang, "Redija a ata desta reunião a partir da transcrição:\n\n" + "\n".join(chunks[0]) + end,
                    spk, gloss))
            except BadAnswer as e:
                if len(lines) < 2:
                    raise
                log.warning("Ata numa resposta só falhou, indo por partes: %s", e)

        parts = []
        for i, ch in enumerate(chunks, 1):
            status(f"Ata: analisando trecho {i}/{len(chunks)}…")
            parts += by_parts(ch, lambda ls: [ensure_lang(cfg, llm_json(
                cfg, lang,
                f"Trecho {i} de {len(chunks)} de uma reunião. Extraia as informações deste trecho "
                "(título e resumo referem-se só a ele):\n\n" + "\n".join(ls) + end,
                spk, gloss,
            ), lang)])
        if not parts:
            raise LLMError("A LLM não gerou uma ata válida. Detalhes em meeting_assistant.log.")
        if len(parts) == 1:
            return done(parts[0])
        status("Ata: juntando os trechos e escrevendo o resumo…")
        return done(merge_atas(cfg, lang, parts))
    finally:
        unload_llm(cfg)  # libera a VRAM


def render_md(ata, lang, meta):
    L = LABELS.get(lang, LABELS["português"])
    esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " ")
    md = [f"# {ata['titulo'] or 'Ata de reunião'}", ""]
    md.append(f"*{L['data']}: {meta['data']} · {L['fonte']}: {source_label(meta['fonte'], lang)} · {L['dur']}: {meta['duracao']}*")
    if meta.get("participantes"):
        md += ["", f"**{L['part']}:** " + ", ".join(meta["participantes"])]
    md += ["", f"## {L['resumo']}", ata["resumo"] or "—", ""]
    md.append(f"## {L['topicos']}")
    for t in ata["topicos"] or []:
        md += [f"### {t['titulo']}", t["resumo"], ""]
    if not ata["topicos"]:
        md += ["—", ""]
    md.append(f"## {L['decisoes']}")
    md += [f"- {d}" for d in ata["decisoes"]] or ["—"]
    md += ["", f"## {L['acoes']}"]
    if ata["acoes"]:
        md += [f"| {L['resp']} | {L['tarefa']} | {L['prazo']} |", "|---|---|---|"]
        md += [f"| {esc(a['responsavel']) or L['nd']} | {esc(a['tarefa'])} | {esc(a['prazo']) or L['nd']} |"
               for a in ata["acoes"]]
    else:
        md.append("—")
    md += ["", f"## {L['prox']}"]
    md += [f"- {p}" for p in ata["proximos_passos"]] or ["—"]
    md += ["", f"## {L['pend']}"]
    md += [f"- {p}" for p in ata["pendencias"]] or ["—"]
    return "\n".join(md) + "\n"


# --------------------------------------------------------------------------- GUI
def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    class App:
        def __init__(self, root):
            self.root = root
            self.cfg = load_config()
            self.out_dir = os.path.join(APP_DIR, self.cfg["output_dir"])
            os.makedirs(self.out_dir, exist_ok=True)
            self.ui_q = queue.Queue()
            self.rec = None

            root.title("Meeting Assistant")
            root.geometry("1000x680")
            top = ttk.Frame(root, padding=6)
            top.pack(fill="x")
            self.b_file = ttk.Button(top, text="Abrir áudio…", command=self.on_file)
            self.b_rec = ttk.Button(top, text="● Gravar microfone", command=self.on_rec)
            self.b_stop = ttk.Button(top, text="■ Parar", command=self.on_stop, state="disabled")
            self.b_txt = ttk.Button(top, text="Ata de .txt…", command=self.on_txt)
            for b in (self.b_file, self.b_rec, self.b_stop, self.b_txt):
                b.pack(side="left", padx=3)
            ttk.Label(top, text="  Mic:").pack(side="left")
            self.mic_var = tk.StringVar()
            self.mic_cb = ttk.Combobox(top, textvariable=self.mic_var, width=34, state="readonly")
            self.mic_cb.pack(side="left", padx=3)
            ttk.Label(top, text="  Ata em:").pack(side="left")
            self.lang_var = tk.StringVar(value=self.cfg["ata_language"])
            ttk.Combobox(top, textvariable=self.lang_var, values=list(LABELS), width=10,
                         state="readonly").pack(side="left", padx=3)
            ttk.Button(top, text="Pasta de saída", command=self.open_out).pack(side="right", padx=3)

            self.tabs = ttk.Notebook(root)
            self.tabs.pack(fill="both", expand=True, padx=6)
            self.t_tr = ScrolledText(self.tabs, wrap="word", font=("Consolas", 10))
            self.t_ata = ScrolledText(self.tabs, wrap="word", font=("Segoe UI", 10))
            self.tabs.add(self.t_tr, text="Transcrição")
            self.tabs.add(self.t_ata, text="Ata")

            self.status = tk.StringVar(value="Pronto.")
            ttk.Label(root, textvariable=self.status, anchor="w", padding=6).pack(fill="x")

            self._load_mics()
            threading.Thread(target=lambda: self.set_status(ollama_check(self.cfg)[1]), daemon=True).start()
            root.protocol("WM_DELETE_WINDOW", self.on_close)
            root.after(100, self._poll)

        # ---- thread-safe UI
        def set_status(self, msg):
            log.info(msg)
            self.ui_q.put(("status", msg))

        def _poll(self):
            try:
                while True:
                    kind, *args = self.ui_q.get_nowait()
                    if kind == "status":
                        self.status.set(args[0])
                    elif kind == "tr":
                        self.t_tr.insert("end", args[0] + "\n")
                        self.t_tr.see("end")
                    elif kind == "clear":
                        self.t_tr.delete("1.0", "end")
                        self.t_ata.delete("1.0", "end")
                    elif kind == "ata":
                        self.t_ata.delete("1.0", "end")
                        self.t_ata.insert("1.0", args[0])
                        self.tabs.select(self.t_ata)
                    elif kind == "state":
                        self._set_state(args[0])
                    elif kind == "error":
                        messagebox.showerror("Erro", args[0])
                    elif kind == "info":
                        messagebox.showinfo("Meeting Assistant", args[0])
            except queue.Empty:
                pass
            self.root.after(100, self._poll)

        def _set_state(self, st):
            idle = st == "idle"
            for b in (self.b_file, self.b_rec, self.b_txt):
                b.config(state="normal" if idle else "disabled")
            self.b_stop.config(state="normal" if st == "recording" else "disabled")

        def _load_mics(self):
            try:
                devs, default = list_input_devices()
                self.mics = devs
                self.mic_cb["values"] = [f"{i}: {n}" for i, n in devs]
                idx = next((k for k, (i, _) in enumerate(devs) if i == default), 0)
                if devs:
                    self.mic_cb.current(idx)
            except Exception as e:
                self.mics = []
                self.status.set(f"Microfone indisponível: {e}")

        def open_out(self):
            if os.name == "nt":
                os.startfile(self.out_dir)

        # ---- ações
        def on_file(self):
            path = filedialog.askopenfilename(
                title="Áudio da reunião",
                filetypes=[("Áudio/vídeo", "*.mp3 *.wav *.m4a *.mp4 *.ogg *.flac *.aac *.wma *.webm"),
                           ("Todos", "*.*")])
            if path:
                self._run(self._job_file, path)

        def on_txt(self):
            path = filedialog.askopenfilename(title="Transcrição", filetypes=[("Texto", "*.txt")])
            if path:
                self._run(self._job_txt, path)

        def on_rec(self):
            if not self.mics:
                messagebox.showerror("Erro", "Nenhum microfone encontrado.")
                return
            device = int(self.mic_var.get().split(":", 1)[0])
            self._run(self._job_mic, device)

        def on_stop(self):
            if self.rec:
                self.set_status("Parando… processando o restante do áudio.")
                self.rec.stop()
                self.ui_q.put(("state", "busy"))

        def on_close(self):
            if self.rec and not self.rec.stop_ev.is_set():
                if not messagebox.askyesno("Sair", "Gravação em andamento. Sair sem gerar a ata?"):
                    return
                self.rec.stop()
            self.root.destroy()

        def _run(self, fn, arg):
            self.ui_q.put(("clear",))
            self.ui_q.put(("state", "busy"))
            lang = self.lang_var.get()

            def wrapper():
                try:
                    fn(arg, lang)
                except Exception as e:
                    log.error(traceback.format_exc())
                    self.set_status(f"Erro: {e}")
                    self.ui_q.put(("error", f"{e}\n\nDetalhes em {LOG_PATH}"))
                finally:
                    self.rec = None
                    self.ui_q.put(("state", "idle"))

            threading.Thread(target=wrapper, daemon=True).start()

        def _emit(self, seg, f):
            line = seg.line()
            f.write(line + "\n")
            f.flush()
            self.ui_q.put(("tr", line))
            return line

        # ---- jobs
        def _job_file(self, path, lang):
            from faster_whisper import decode_audio

            base = os.path.join(self.out_dir, f"{safe_name(os.path.splitext(os.path.basename(path))[0])}_{stamp()}")
            self.set_status("Decodificando áudio…")
            audio = decode_audio(path, sampling_rate=SR)
            dur = len(audio) / SR
            chunks = split_speech(audio, self.cfg["file_max_chunk_s"])
            tr = Transcriber(self.cfg, self.set_status)
            lines = []
            try:
                with open(base + "_transcricao.txt", "w", encoding="utf-8") as f:
                    for i, (s, e) in enumerate(chunks, 1):
                        self.set_status(f"Transcrevendo ({tr.device}) trecho {i}/{len(chunks)} — "
                                        f"{hms(e / SR)} de {hms(dur)}")
                        for seg in tr.transcribe_chunk(audio[s:e], s / SR):
                            lines.append(self._emit(seg, f))
            finally:
                tr.close()
                del tr
                gc.collect()
            self._finish(lines, lang, base, os.path.basename(path), dur)

        def _job_mic(self, device, lang):
            base = os.path.join(self.out_dir, f"reuniao_{stamp()}")
            tr = Transcriber(self.cfg, self.set_status)
            chunk_q = queue.Queue()
            lines = []
            try:
                self.rec = MicRecorder(device, chunk_q.put, self.cfg, base + "_gravacao.wav")
                self.rec.start()
                self.ui_q.put(("state", "recording"))
                self.set_status(f"Gravando… (Whisper em {tr.device}). Clique em Parar para gerar a ata.")
                with open(base + "_transcricao.txt", "w", encoding="utf-8") as f:
                    while True:
                        item = chunk_q.get()
                        if item is None:
                            break
                        audio, off = item
                        backlog = chunk_q.qsize()
                        if backlog > 2:
                            self.set_status(f"Gravando… (fila de transcrição: {backlog} trechos)")
                        for seg in tr.transcribe_chunk(audio, off):
                            lines.append(self._emit(seg, f))
                dur = self.rec.emitted / SR
            finally:
                if self.rec:
                    self.rec.stop()
                tr.close()
                del tr
                gc.collect()
            self._finish(lines, lang, base, "microfone", dur)

        def _job_txt(self, path, lang):
            with open(path, encoding="utf-8") as f:
                lines = [ln.rstrip("\n") for ln in f if ln.strip()]
            for ln in lines:
                self.ui_q.put(("tr", ln))
            m = re.match(r"\[(\d+):(\d+):(\d+)\]", lines[-1]) if lines else None
            dur = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
            base = os.path.splitext(path)[0].removesuffix("_transcricao") + f"_ata_{stamp()}"
            self._finish(lines, lang, base, os.path.basename(path), dur, save_tr=False)

        def _finish(self, lines, lang, base, fonte, dur, save_tr=True):
            if not lines:
                self.set_status("Nenhuma fala reconhecida.")
                self.ui_q.put(("info", "Nenhuma fala reconhecida no áudio."))
                return
            ok, msg = ollama_check(self.cfg)
            if not ok:
                self.set_status(msg)
                self.ui_q.put(("error", f"Transcrição salva em:\n{base}_transcricao.txt\n\n"
                                        f"Ata não gerada: {msg}\nDepois use 'Ata de .txt…'."))
                return
            ata = generate_ata(lines, self.cfg, lang, self.set_status)
            meta = {"data": datetime.datetime.now().strftime("%d/%m/%Y %H:%M"),
                    "fonte": fonte, "duracao": hms(dur)}
            ata = date_ata(ata, meta["data"], lang)
            md = render_md(ata, lang, meta)
            with open(base + "_ata.md", "w", encoding="utf-8") as f:
                f.write(md)
            with open(base + "_ata.json", "w", encoding="utf-8") as f:
                json.dump({"meta": meta, **ata}, f, ensure_ascii=False, indent=2)
            self.ui_q.put(("ata", md))
            self.set_status(f"Concluído. Arquivos em {self.out_dir}")

    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if os.name == "nt" else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
