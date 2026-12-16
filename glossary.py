"""Glossário de siglas, nomes e termos técnicos (glossario.txt, editável também na interface).

Um termo por linha:
    BYD
    MES (sistema de execução da manufatura)     <- o significado ajuda a LLM na ata
    Mech-Mind = mequimaind, mec mind            <- escritas erradas do Whisper a corrigir
"""
import os
import re
import unicodedata

DEFAULT = """# Siglas, nomes e termos da sua área. Um por linha. Deixe só o que é realmente falado nas reuniões.
#   SIGLA
#   SIGLA (significado)
#   Termo = como o Whisper escreve errado, outra forma errada
BYD
CLP (controlador lógico programável)
PLC (programmable logic controller)
KPI (indicador de desempenho)
MES (sistema de execução da manufatura)
ERP
SAP
OEE (eficiência global do equipamento)
EPI (equipamento de proteção individual)
"""

# Dica + resposta dividem os 448 tokens do Whisper: lista longa demais cortaria o fim das falas.
MAX_PROMPT_CHARS = 240
LINE_RE = re.compile(r"^(?P<term>[^=(（]+?)\s*(?:[(（](?P<mean>[^)）]*)[)）])?\s*(?:=\s*(?P<alias>.*))?$")
# siglas que, em minúsculas, são palavras comuns: só corrige se vierem soletradas (M.E.S.)
COMMON = set("""a e o as os um do da de em no na se me te eu ele ela mes pos dos das por com sem mas mais era ser
foi vai sao ser ter ver api apis and are the for you can all it is in on at to of or an be by we he she his her
not but may him has had was our out use one two new now any ali aqui pra pro que qual sim nao tem bom boa dia
cor par pe pa ia io ai oi ok sol sal mal mar lar fim gas ate so la ca ate cm mm km kg""".split())
_EDGE_L, _EDGE_R = r"(?<![A-Za-zÀ-ÿ0-9])", r"(?![A-Za-zÀ-ÿ0-9])"


def _plain(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


class Glossary:
    def __init__(self, text=""):
        self.terms, self.rules = [], []  # [(termo, significado)], [(regex, termo)]
        for raw in text.splitlines():
            raw = raw.strip()
            m = LINE_RE.match(raw) if raw and not raw.startswith("#") else None
            if not m:
                continue
            term = m["term"].strip()
            if not term or term in (t for t, _ in self.terms):
                continue
            self.terms.append((term, (m["mean"] or "").strip()))
            for al in re.split(r"[,;，、]", m["alias"] or ""):
                if al.strip():
                    self.rules.append((self._rx(re.escape(al.strip()).replace(r"\ ", r"\s+")), term))
            core = re.sub(r"[^A-Za-z0-9]", "", term)
            if 2 <= len(core) <= 6 and re.fullmatch(r"[A-Z0-9\-]+", term) and re.search(r"[A-Z]", term):
                if len(core) >= 3 or any(c.isdigit() for c in core):  # B.Y.D. / B Y D / B-Y-D
                    sep = "|".join(r"\s*%s\s*" % re.escape(c) for c in ".-") + r"|\s+"
                    if not any(c.isdigit() for c in core):  # k.p.i.
                        self.rules.append((self._rx(r"[.\-]\s?".join(core) + r"(?:\.(?=\s+[a-zà-ÿ]|[,;:]))?"), term))
                    # com espaço, só em maiúsculas, para não casar "e p i" em fala normal
                    self.rules.append((re.compile(
                        _EDGE_L + f"(?:{sep})".join(core) + r"(?:\.(?=\s+[a-zà-ÿ]|[,;:]))?" + _EDGE_R), term))
                m2 = re.fullmatch(r"([A-Z]+)(\d+)", core)
                if m2:  # D15: "d 15", "D-15"; NR-12: "nr 12", "NR12"
                    self.rules.append((self._rx(m2[1] + r"[\s\-.]*" + m2[2]), term))
                elif len(core) >= 3 and _plain(core) not in COMMON:  # byd, Byd
                    self.rules.append((self._rx(re.escape(term)), term))
            elif len(term) >= 4 and not term.islower():  # nomes: só padroniza a grafia (mech-mind)
                self.rules.append((self._rx(re.escape(term).replace(r"\-", r"[\s\-]?").replace(r"\ ", r"[\s\-]?")), term))

    @staticmethod
    def _rx(body):
        # em chinês não há espaço entre palavras: só exige fronteira contra letras latinas
        return re.compile(_EDGE_L + body + _EDGE_R, re.IGNORECASE)

    def hotwords(self, names=()):
        out, n = [], 0
        for t in dict.fromkeys([*names, *(t for t, _ in self.terms)]):
            if n + len(t) + 2 > MAX_PROMPT_CHARS:
                break
            out.append(t)
            n += len(t) + 2
        return ", ".join(out) or None

    def used(self):
        """Quantos termos cabem na dica do Whisper."""
        h = self.hotwords()
        return len(h.split(", ")) if h else 0

    def fix(self, text):
        for rx, term in self.rules:
            text = rx.sub(lambda _: term, text)
        return text

    def is_leak(self, text):
        """Em silêncio, o Whisper às vezes 'transcreve' a própria lista de termos."""
        found, rest = 0, text
        for t, _ in sorted(self.terms, key=lambda x: -len(x[0])):
            rest, n = re.subn(_EDGE_L + re.escape(t) + _EDGE_R, " ", rest, flags=re.IGNORECASE)
            found += bool(n)
        return found >= 4 and not re.sub(r"[\W_]+", "", rest)

    def for_llm(self, text):
        """Só os termos que aparecem no trecho (mantém o prompt curto)."""
        out = []
        for t, mean in self.terms:
            if mean and re.search(_EDGE_L + re.escape(t) + _EDGE_R, text):
                out.append(f"{t} = {mean}")
        return "; ".join(out)


def path(app_dir):
    return os.path.join(app_dir, "glossario.txt")


def read_text(app_dir):
    p = path(app_dir)
    if not os.path.exists(p):
        try:
            write_text(app_dir, DEFAULT)
        except OSError:
            pass
        return DEFAULT
    with open(p, encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def write_text(app_dir, text):
    with open(path(app_dir), "w", encoding="utf-8") as f:
        f.write(text.replace("\r\n", "\n"))


def load(app_dir):
    return Glossary(read_text(app_dir))
