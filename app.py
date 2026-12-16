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
import traceback
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field

import numpy as np

import glossary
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
    "chunk_tokens": 2500,
    "ata_language": "português",
    "output_dir": "atas",
    "use_context": True,  # passa a fala anterior ao Whisper como contexto
    "final_pass": True,  # microfone: retranscreve a gravação inteira ao parar
    "diarization": True,  # identifica quem fala (interface web)
    "review_speakers": True,  # alguém sem nome: espera você conferir os nomes antes de gerar a ata
    "diar_similarity": 0.38,  # menor = junta mais vozes (menos falantes); maior = separa mais
    "voice_threshold": 0.5,  # similaridade mínima para reconhecer uma voz cadastrada
}


def load_config():
    path = os.path.join(APP_DIR, "config.json")
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                cfg.update(json.load(f))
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

    def line(self):
        return f"[{hms(self.start)}] [{self.lang}] {self.text}"


ZH_PROMPT = "以下是普通话会议的记录，使用简体中文。"
# legendas que o Whisper inventa em silêncio/ruído
HALLUCINATION_RE = re.compile(
    r"amara\.org|legendas? (pela|por) |^(thanks|thank you) for watching|请不吝点赞|字幕由|字幕志愿者|"
    r"^(inscreva-se|subscribe)\b.{0,30}$", re.IGNORECASE)


def voice_names():
    """Nomes das vozes cadastradas: quem participa costuma ser citado."""
    try:
        with open(os.path.join(APP_DIR, "vozes.json"), encoding="utf-8") as f:
            return list(json.load(f))[:12]
    except (OSError, ValueError):
        return []


class Transcriber:
    def __init__(self, cfg, status):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.langs = [l.strip() for l in cfg["languages"] if l.strip()]
        self.gloss = glossary.load(APP_DIR)
        self.hot = self.gloss.hotwords(voice_names())
        self.ctx = {}  # idioma -> (fim em s, última fala), usado como contexto
        model_name = resolve_whisper_model(cfg["whisper_model"])
        dev = cfg["device"]
        if dev == "auto":
            tries = [("cuda", cfg["compute_type_gpu"]), ("cpu", "int8")]
        elif dev == "cuda":
            tries = [("cuda", cfg["compute_type_gpu"])]
        else:
            tries = [("cpu", "int8")]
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

    def _pick_lang(self, audio):
        allowed = self.lang_probs(audio)
        return max(allowed, key=allowed.get) if allowed else None

    def redo(self, audio, offset, lang):
        """Transcreve de novo uma fala num idioma definido, sem contexto. Devolve o texto."""
        self.ctx.clear()
        return (" " if lang != "zh" else "").join(g.text for g in self._transcribe_run(audio, offset, lang)).strip()

    def _split_langs(self, audio, s, e):
        """Quem emenda um idioma no outro ("…by Thursday. Resumindo, …") não faz pausa de 250 ms.
        Em regiões longas compara o idioma do começo e do fim; se mudar, divide nas micropausas."""
        if e - s < 5 * SR:
            return [[s, e, None]]
        pts = [s] + [int(c * SR) for c in quiet_cuts(audio, s / SR, e / SR, 1.2, 6.0)] + [e]
        if len(pts) < 3:
            return [[s, e, None]]
        parts = [[a, b, None] for a, b in zip(pts, pts[1:])]
        first, last = self._pick_lang(audio[pts[0]:pts[1]]), self._pick_lang(audio[pts[-2]:pts[-1]])
        if first == last:
            return [[s, e, first]]
        parts[0][2], parts[-1][2] = first, last
        return parts  # o meio é detectado em _lang_runs

    def _lang_runs(self, audio):
        """Divide o trecho em blocos de idioma único: detecta o idioma em cada região de fala
        (pausas >= 250 ms) e junta regiões vizinhas do mesmo idioma. Forçar um idioma só num
        trecho com falas em outro faz o Whisper TRADUZIR em vez de transcrever."""
        n = len(audio)
        if len(self.langs) == 1:
            return [(0, n, self.langs[0])]
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        try:
            ts = get_speech_timestamps(audio, VadOptions(
                min_silence_duration_ms=250, speech_pad_ms=100, min_speech_duration_ms=200))
        except Exception as e:
            log.warning("VAD (idiomas) falhou: %s", e)
            ts = []
        if not ts:
            return [(0, n, self._pick_lang(audio))]

        regs = []
        for t in ts:
            regs += self._split_langs(audio, t["start"], t["end"])
        for r in regs:  # < 0,4 s ("é", "tá"): curto demais para detectar, herda do vizinho
            if r[2] is None and r[1] - r[0] >= 0.4 * SR:
                r[2] = self._pick_lang(audio[r[0]:r[1]])
        last = None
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

    def transcribe_chunk(self, audio, offset, words=False):
        if len(audio) < int(SR * 0.4):
            return []
        out = []
        for a, b, lang in self._lang_runs(audio):
            out += self._transcribe_run(audio[a:b], offset + a / SR, lang, words)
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

    def _transcribe_run(self, audio, offset, lang, words=False):
        if len(audio) < int(SR * 0.4):
            return []
        segs, info = self.model.transcribe(
            audio,
            language=lang,
            beam_size=self.cfg["beam_size"],
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            initial_prompt=self._prompt(lang, offset),
            hotwords=self.hot,
            word_timestamps=words,
        )
        lang = lang or info.language
        out = []
        for s in segs:
            text = s.text.strip()
            if not text:
                continue
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                continue  # provável alucinação em silêncio
            if s.compression_ratio > 2.6:
                continue  # loop de repetição
            if HALLUCINATION_RE.search(text) or self.gloss.is_leak(text):
                log.info("Descartado (alucinação provável): %s", text)
                continue
            text = self.gloss.fix(text)
            # fala duvidosa, curta ou toda em maiúsculas não vira contexto, para não propagar erro
            if s.avg_logprob > -0.7 and s.end - s.start >= 1.5 and not text.isupper():
                self.ctx[lang] = (offset + s.end, text)
            else:
                self.ctx.pop(lang, None)
            out.append(Seg(offset + s.start, offset + s.end, lang, text,
                           [(offset + w.start, offset + w.end, w.word) for w in (s.words or [])]))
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
class MicRecorder:
    """Captura do microfone com corte por silêncio (energia adaptativa).
    Cada trecho fechado vai para on_chunk(audio_16k, offset_s); no fim envia None."""

    def __init__(self, device, on_chunk, cfg, wav_path):
        self.device = device
        self.on_chunk = on_chunk
        self.max_s = cfg["mic_max_chunk_s"]
        self.silence_s = cfg["mic_silence_s"]
        self.wav_path = wav_path
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.in_sr = SR
        self.stream = None
        self.thread = None
        self.emitted = 0  # amostras (16 kHz) já enviadas

    def _cb(self, indata, frames, t, status):
        if status:
            log.info("mic status: %s", status)
        self.q.put(indata[:, 0].copy())

    def start(self):
        import sounddevice as sd

        try:
            self.stream = sd.InputStream(
                device=self.device, channels=1, samplerate=SR, dtype="float32",
                blocksize=SR // 10, callback=self._cb,
            )
            self.in_sr = SR
        except Exception:
            sr = int(sd.query_devices(self.device, "input")["default_samplerate"])
            self.stream = sd.InputStream(
                device=self.device, channels=1, samplerate=sr, dtype="float32",
                blocksize=sr // 10, callback=self._cb,
            )
            self.in_sr = sr
        self.stream.start()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass

    def _loop(self):
        wav = wave.open(self.wav_path, "wb")
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        buf, buf_len, buf_peak = [], 0, 0.0
        floor = None  # piso de ruído: cai na hora, sobe devagar (~2x a cada 2 min)
        silent_run = 0.0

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
                    block = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                block = to_16k(block, self.in_sr)
                if not len(block):
                    continue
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
        "- Ações: inclua TODA tarefa que alguém assumiu ou recebeu, mesmo dita de passagem.\n"
        f"- Prazo: só se mencionado; senão \"{L['nd']}\".\n"
        "- Datas e dias da semana: copie como foram ditos, sem recalcular nem trocar o dia. Em chinês o mês "
        "vem antes do dia (12月11号 = 11 de dezembro).\n"
        "- Decisões: apenas o que o grupo decidiu ou acordou. Não repita aqui as tarefas das ações.\n"
        + (f"- Significado das siglas: {gloss}. Use a sigla no texto.\n" if gloss else "") +
        "- Não invente nada. Ignore conversa paralela e trechos sem sentido.\n"
        "- Seja conciso e objetivo."
    )


class LLMError(RuntimeError):
    pass


def ollama_request(cfg, path, body=None, timeout=1800):
    url = cfg["ollama_url"].rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with _NO_PROXY.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")
    except (urllib.error.URLError, OSError) as e:
        raise LLMError(f"Ollama não acessível em {cfg['ollama_url']} ({e})")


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


def llm_json(cfg, lang, user_msg, speakers=False, gloss=""):
    """Pede a ata ao Ollama. 'think': false é necessário: o Ollama marca o Qwen3-Instruct como
    modelo com raciocínio e, sem isso, a resposta estruturada pode vir vazia."""
    msgs = [{"role": "system", "content": system_prompt(lang, speakers, gloss)}, {"role": "user", "content": user_msg}]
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
            resp = ollama_request(cfg, "/api/chat", body)
        except LLMError as e:
            if send_think and "think" in str(e).lower():  # Ollama antigo / modelo sem suporte a 'think'
                send_think = False
                body.pop("think", None)
                resp = ollama_request(cfg, "/api/chat", body)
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
    raise LLMError(f"A LLM não gerou uma ata válida ({last}). Detalhes em meeting_assistant.log.")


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
    """Map-reduce: extrai por trecho e consolida, respeitando o contexto do modelo."""
    chunks = chunk_lines(lines, cfg["chunk_tokens"])
    if not chunks:
        raise LLMError("Transcrição vazia.")
    spk = any(SPK_LINE_RE.match(ln) for ln in lines)
    gloss = glossary.load(APP_DIR).for_llm("\n".join(lines))
    try:
        if len(chunks) == 1:
            status("Gerando ata…")
            return llm_json(cfg, lang, "Redija a ata desta reunião a partir da transcrição:\n\n" + "\n".join(chunks[0]),
                            spk, gloss)

        parts = []
        for i, ch in enumerate(chunks, 1):
            status(f"Ata: analisando trecho {i}/{len(chunks)}…")
            parts.append(llm_json(
                cfg, lang,
                f"Trecho {i} de {len(chunks)} de uma reunião. Extraia as informações deste trecho "
                "(título e resumo referem-se só a ele):\n\n" + "\n".join(ch),
                spk, gloss,
            ))

        budget = int(cfg["num_ctx"] * 0.45)
        rnd = 0
        while len(parts) > 1:
            rnd += 1
            groups, cur, cur_t = [], [], 0.0
            for p in parts:
                t = est_tokens(json.dumps(p, ensure_ascii=False))
                if len(cur) >= 2 and cur_t + t > budget:
                    groups.append(cur)
                    cur, cur_t = [], 0.0
                cur.append(p)
                cur_t += t
            if cur:
                groups.append(cur)
            merged = []
            for j, g in enumerate(groups, 1):
                if len(g) == 1:
                    merged.append(g[0])
                    continue
                status(f"Ata: consolidando (rodada {rnd}, grupo {j}/{len(groups)})…")
                body = "\n\n".join(
                    f"### Parte {k}\n{json.dumps(p, ensure_ascii=False)}" for k, p in enumerate(g, 1))
                merged.append(llm_json(
                    cfg, lang,
                    "Abaixo estão extrações parciais (JSON) de trechos CONSECUTIVOS da mesma reunião. "
                    "Consolide numa ata única: una tópicos repetidos, remova duplicatas, mantenha todas "
                    "as ações distintas com seus responsáveis e prazos, escreva um título geral e um "
                    "resumo geral de 3 a 6 frases.\n\n" + body,
                    spk, gloss,
                ))
            parts = merged
        return parts[0]
    finally:
        try:  # libera a VRAM
            ollama_request(cfg, "/api/generate", {"model": cfg["llm_model"], "keep_alive": 0}, timeout=30)
        except LLMError:
            pass


def render_md(ata, lang, meta):
    L = LABELS.get(lang, LABELS["português"])
    esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " ")
    md = [f"# {ata['titulo'] or 'Ata de reunião'}", ""]
    md.append(f"*{L['data']}: {meta['data']} · {L['fonte']}: {meta['fonte']} · {L['dur']}: {meta['duracao']}*")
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
