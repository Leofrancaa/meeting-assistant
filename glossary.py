"""Glossário de siglas, nomes e termos técnicos (glossario.txt, editável também na interface).

Um termo por linha:
    BYD
    MES (sistema de execução da manufatura)     <- o significado ajuda a LLM na ata
    Mech-Mind = mequimaind, mec mind            <- escritas erradas do Whisper a corrigir
"""
import hashlib
import os
import re
import unicodedata

def nice_name(name):
    """"leo" -> "Leo", "ana da silva" -> "Ana da Silva". Nome que já tem maiúscula fica como foi escrito."""
    if name != name.lower():
        return name
    return " ".join(w if i and w in ("da", "de", "do", "das", "dos", "e") else w[:1].upper() + w[1:] for i, w in enumerate(name.split(" ")))


DEFAULT = """# Siglas, nomes e termos da sua área. Um por linha. Deixe só o que é realmente falado nas reuniões.
#   SIGLA
#   SIGLA (significado)
#   Termo = como o Whisper escreve errado, outra forma errada
BYD
CLP (controlador lógico programável)
PLC (programmable logic controller) = PRC
KPI (indicador de desempenho)
MES (sistema de execução da manufatura)
ERP
SAP
OEE (eficiência global do equipamento)
EPI (equipamento de proteção individual)
OPC UA
NR-12 (norma de segurança de máquinas; é uma norma, não um setor nem uma pessoa)
switch (equipamento de rede) = suíte
Mech-Mind = MacMind, Mac Mind, MacMai, Mec Mind, Mechmind
célula de solda (weld cell em inglês, 焊接单元 em chinês)
# Termos em chinês: dica usada só em falas em chinês. No máximo 12; lista longa piora o resultado.
参数
零件
超时
曝光
反光
固件
误判
镀锌板
偏振滤镜
支架
"""
# padrões de versões anteriores: se o arquivo nunca foi editado, ganha o padrão novo
_OLD_DEFAULTS = {"45808322b35e597347b41511990a595ab28e04d5", "a7a51bb65788561499df9ddd4fc6b24bbd0c5fe5",
                 "b6ca7acf730933538986054dc3bff552aa288be7"}

# Dica + resposta dividem os 448 tokens do Whisper: lista longa demais cortaria o fim das falas.
MAX_PROMPT_CHARS = 240
LINE_RE = re.compile(r"^(?P<term>[^=(（]+?)\s*(?:[(（](?P<mean>[^)）]*)[)）])?\s*(?:=\s*(?P<alias>.*))?$")
# siglas que, em minúsculas, são palavras comuns: só corrige se vierem soletradas (M.E.S.)
COMMON = set("""a e o as os um do da de em no na se me te eu ele ela mes pos dos das por com sem mas mais era ser
foi vai sao ser ter ver api apis and are the for you can all it is in on at to of or an be by we he she his her
not but may him has had was our out use one two new now any ali aqui pra pro que qual sim nao tem bom boa dia
cor par pe pa ia io ai oi ok sol sal mal mar lar fim gas ate so la ca ate cm mm km kg""".split())
CJK = re.compile(r"[\u3400-\u9fff]")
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

    def hotwords(self, names=(), lang=None):
        """Dica para o Whisper. Em falas em chinês vão só os termos em chinês, e poucos: medido em gravações,
        12 termos acertam bem mais que a lista inteira misturada com siglas."""
        zh = self.zh_terms()
        if lang == "zh" and zh:
            return ", ".join(zh[:12])
        out, n = [], 0
        for t in dict.fromkeys([*names, *(t for t, _ in self.terms if not CJK.search(t))]):
            if n + len(t) + 2 > MAX_PROMPT_CHARS:
                break
            out.append(t)
            n += len(t) + 2
        return ", ".join(out) or None

    def zh_terms(self):
        return [t for t, _ in self.terms if CJK.search(t)]

    def used(self):
        """Quantos termos (fora os em chinês) cabem na dica do Whisper."""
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

    def only_terms(self, text):
        """True se o texto é feito só de termos do glossário."""
        for t, _ in sorted(self.terms, key=lambda x: -len(x[0])):
            text = re.sub(_EDGE_L + re.escape(t) + _EDGE_R, " ", text, flags=re.IGNORECASE)
        return not re.sub(r"[\W_]+", "", text)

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
        text = f.read()
    if hashlib.sha1(text.strip().encode()).hexdigest() in _OLD_DEFAULTS:
        try:
            write_text(app_dir, DEFAULT)
        except OSError:
            pass
        return DEFAULT
    return text


def write_text(app_dir, text):
    with open(path(app_dir), "w", encoding="utf-8") as f:
        f.write(text.replace("\r\n", "\n"))


def load(app_dir):
    return Glossary(read_text(app_dir))
