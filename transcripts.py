"""Transcrição feita em outro programa (Teams, Zoom, Meet, tl;dv, legenda .vtt/.srt, "Nome: fala") -> linhas do app."""
import re
from collections import Counter

from app import hms, text_lang

OURS_RE = re.compile(r"^\[\d+:\d+:\d+\]\s*\[[\w-]+\]")
TS = r"[\[(]?(?P<t>(?:\d{1,2}:)?\d{1,2}:\d{2})(?:[.,]\d{1,3})?[\])]?"
NAME = r"(?P<w>[^\W\d_][^:\[\]<>]{0,58}?)"
CUE_RE = re.compile(r"^(?P<t>(?:\d{1,2}:)?\d{1,2}:\d{2})[.,]\d{1,3}\s*-->\s*")
HEADS = [re.compile(p) for p in (
    rf"^{TS}\s*[-–—|]?\s*{NAME}$",  # 0:19 - Nome  (a fala vem embaixo)
    rf"^{NAME}\s*[-–—|,]?\s*{TS}$",  # Nome  0:19
)]
INLINE = [re.compile(p) for p in (
    rf"^{TS}\s*[-–—|]?\s*{NAME}:\s+(?P<x>.+)$",  # [0:19] Nome: fala
    rf"^{NAME}\s*{TS}\s*:\s*(?P<x>.+)$",  # Nome (0:19): fala
)]
PLAIN_RE = re.compile(rf"^{NAME}:\s+(?P<x>.+)$")  # Nome: fala
VOICE_RE = re.compile(r"^<v(?:\.[\w.]+)?\s+([^>]+)>(.*)$")
CODES = {"português": "pt", "English": "en", "中文": "zh"}
PIECE = 300  # letras por linha: a ata confere cada frase com a linha de onde ela saiu


def read_text(path):
    """Lê o arquivo na codificação em que ele veio."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def _sec(t):
    s = 0
    for p in t.split(":"):
        s = s * 60 + int(p)
    return s


def _person(w):
    return len(w.split()) <= 8 and not re.search(r"[.!?;]$", w)


def _turns(lines):
    """[[segundo ou None, quem, [falas]]], ou [] se não der para reconhecer quem fala."""
    out, who, at, cue = [], None, None, False
    plain = [m for m in map(PLAIN_RE.match, lines) if m and _person(m["w"])]
    count = Counter(m["w"].strip() for m in plain)
    # "Nome: fala" sem horário é ambíguo ("Resultado: ..."): só vale se quase tudo for assim e alguém falar mais de uma vez
    named = len(plain) >= 0.6 * len(lines) and max(count.values(), default=0) > 1
    cues = any(CUE_RE.match(ln) for ln in lines)

    def add(t, w, x):
        if out and out[-1][1] == w and (t is None or cues):
            out[-1][2].append(x)
        else:
            out.append([t, w, [x] if x else []])
    for k, ln in enumerate(lines):
        m = CUE_RE.match(ln)
        if m:
            at, cue = _sec(m["t"]), True
            continue
        if cues:
            if not cue or ln.isdigit() and k + 1 < len(lines) and CUE_RE.match(lines[k + 1]):
                continue  # cabeçalho do .vtt e numeração do .srt
            v, p = VOICE_RE.match(ln), PLAIN_RE.match(ln)
            if v:
                who, ln = v[1].strip(), v[2]
            elif p and _person(p["w"]) and count[p["w"].strip()] > 1:
                who, ln = p["w"].strip(), p["x"]
            add(at, who, re.sub(r"<[^>]+>", "", ln).strip())
            continue
        m = next((m for m in (r.match(ln) for r in INLINE) if m and _person(m["w"])), None)
        if m:
            who = m["w"].strip()
            out.append([_sec(m["t"]), who, [m["x"]]])
            continue
        m = next((m for m in (r.match(ln) for r in HEADS) if m and _person(m["w"])), None)
        if m:
            who = m["w"].strip()
            out.append([_sec(m["t"]), who, []])
            continue
        m = PLAIN_RE.match(ln) if named else None
        if m and _person(m["w"]):
            who = m["w"].strip()
            out.append([None, who, [m["x"]]])
        elif out:
            out[-1][2].append(ln)
    out = [[t, w, " ".join(x).strip()] for t, w, x in out if w and " ".join(x).strip()]
    return out if len(out) > 1 else []


def _names(raw):
    """Nome limpo: "Laís Tanaka (BYD)" -> "Laís Tanaka - BYD"; "Robson Dias1" -> "Robson Dias", se os dois aparecem."""
    out = {w: re.sub(r"\s+[-–—|]\s+", " - ", re.sub(r"\s*\(([^)]{2,30})\)\s*$", r" - \1", re.sub(r"\s+", " ", w))).strip(" -") or w for w in raw}
    known = set(out.values())
    for w, n in out.items():
        base = re.sub(r"\s*\d+$", "", n)
        if base != n and base in known and " " in base:
            out[w] = base
    return out


def _pieces(text):
    """Um parágrafo de dois minutos vira várias linhas, sempre em fim de frase."""
    out = []
    for s in re.split(r"(?<=[.!?…])\s+|(?<=[。！？])", text):
        if not s.strip():
            continue
        if out and len(out[-1]) + len(s) <= PIECE:
            out[-1] += ("" if out[-1][-1] in "。！？" else " ") + s.strip()
        else:
            out.append(s.strip())
    return out


def convert(text):
    """Linhas "[hh:mm:ss] [pt] [Nome] fala", ou None se o texto já está assim ou não diz quem fala."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    if not lines or any(OURS_RE.match(ln) for ln in lines):
        return None
    turns = _turns(lines)
    if not turns:
        return None
    names = _names({w for _, w, _ in turns})
    main = CODES.get(text_lang(" ".join(x for _, _, x in turns)), "pt")
    out, at = [], 0
    for i, (t, w, x) in enumerate(turns):
        at = max(at, t or 0)
        end = next((n for n, _, _ in turns[i + 1:] if n is not None), None)
        parts, done = _pieces(x), 0
        for p in parts:
            sec = at + (max(0, end - at) * done / len(x) if t is not None and end else 0)
            done += len(p)
            out.append(f"[{hms(sec)}] [{CODES.get(text_lang(p), main)}] [{names[w]}] {p}")
    return out
