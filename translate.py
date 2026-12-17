"""A mesma ata em outro idioma, frase por frase.

Não é uma ata nova: cada frase é traduzida e conferida (números, dias, siglas, nomes). O resumo repete frases dos tópicos,
e a memória faz as duas saírem iguais. Depois de uma edição, só o que mudou é traduzido de novo.
"""
import hashlib
import json
import re

import app as core
import dates
from app import CJK_RE, LABELS, log
from minutes import ACR_RE, NOT_ACR, accents, mixed, nums, sentences

CODES = {"português": "pt", "English": "en", "中文": "zh"}
NAMES = {"português": "Brazilian Portuguese", "English": "English", "中文": "Simplified Chinese"}
DUE = {"português": "até sexta, até amanhã, hoje", "English": "by Friday, by tomorrow, today", "中文": "周五之前、明天之前、今天"}
EXAMPLE = {"português": "{n} vai pedir o orçamento até {d} e a TI abre o chamado.", "English": "{n} will request the quote by {d} and IT will open the ticket.",
           "中文": "{n}将在{d}之前申请报价，IT部门将提交工单。"}
# palavras de fábrica que o modelo pequeno troca ("cell" vira 细胞). Só entram no pedido quando aparecem no texto.
TERMS = [tuple(x.split(" = ")) for x in """célula = cell = 单元
célula de solda = weld cell = 焊接单元
célula robotizada = robot cell = 机器人单元
proteção da célula = cell protection = 单元安全防护
linha = line = 产线
parada de linha = line stoppage = 停线
parada = stop = 停机
peça = part = 零件
peças boas = good parts = 良品
refugo = scrap = 报废
retrabalho = rework = 返工
falso positivo = false positive = 误判
solda = weld = 焊接
estampagem = stamping = 冲压
prensa = press = 压力机
dispositivo = fixture = 夹具
gabarito = jig = 夹具
suporte = bracket = 支架
almoxarifado = warehouse = 仓库
sobreaviso = on standby = 待命
hora extra = overtime = 加班
turno = shift = 班次
lote = batch = 批次
orçamento = quote = 报价
fornecedor = supplier = 供应商
manutenção = maintenance = 维修
qualidade = quality = 质量
câmera = camera = 相机
exposição = exposure = 曝光
chamado = ticket = 工单
cronograma = schedule = 进度计划
prazo = deadline = 截止日期
Fórmula 1 = Formula 1 = F1
Camaçari = Camaçari = 卡马萨里""".split("\n")]
# sigla que vira palavra ou outra sigla quando muda de idioma
EQUIV = {"RH": ("HR", "人力", "人事"), "HR": ("RH", "人力", "人事"), "TI": ("IT", "信息技术"), "IT": ("TI", "信息技术"),
         "EPI": ("PPE", "防护"), "PPE": ("EPI", "防护"), "CLP": ("PLC",), "PLC": ("CLP",)}
COLS = ("português", "English", "中文")
FIELDS = ("decisoes", "proximos_passos", "pendencias")


def prompt(src, dst, names, terms):
    return (f"You translate meeting minutes from {NAMES[src]} into {NAMES[dst]}. The user sends a JSON object with numbered texts. "
            f"Return the same keys, each with its full translation.\n"
            f"- Write natural, professional {NAMES[dst]}. Translate everything; add nothing, remove nothing, explain nothing.\n"
            + (f"- Names stay in the Latin alphabet, spelled exactly the same, never translated or transliterated: {', '.join(names)}.\n" if names else "")
            + "- Keep acronyms, product names, part codes, numbers, percentages and units exactly as they are.\n"
            f"- Weekdays already come in {NAMES[dst]}: copy them.\n"
            f"- Short deadlines are written like this in {NAMES[dst]}: {DUE[dst]}."
            + (f"\n- Terms: {terms}." if terms else ""))


def terms_for(text, src, dst):
    """"cell = 单元; line = 产线": só os termos que estão no texto. O mais longo primeiro; "parada de linha" não puxa "linha"."""
    a, b, out, low = COLS.index(src), COLS.index(dst), [], text.lower()
    for t in sorted(TERMS, key=lambda t: -len(t[a])):
        rx = re.escape(t[a].lower()) if src == "中文" else rf"\b{re.escape(t[a].lower())}(?:s|es)?\b"
        if re.search(rx, low):
            out.append(f"{t[a]} = {t[b]}")
            low = re.sub(rx, " ", low)
    return "; ".join(out)


_NOT_NAME = {w.lower() for l in ("português", "English") for w in (*dates.DAYS[l], *dates.MONTHS[l])} | {"english", "chinese", "portuguese"}


def proper_nouns(texts):
    """Nomes próprios no meio das frases (Rafael, Senai, Camaçari). Título com Todas As Iniciais Maiúsculas não vale."""
    out = {}
    for t in texts:
        words = re.findall(r"[^\W\d_]{3,}", t)
        if len(words) > 2 and sum(w[0].isupper() for w in words) > 0.5 * len(words):
            continue
        for m in re.finditer(r"(?<=[a-zà-ÿ,;] )([A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)*)(?! \d)", t):
            if not {m[1].lower(), m[1].lower().split("-")[0]} & (_NOT_NAME | {t[0].lower() for t in TERMS}):
                out[m[1]] = out.get(m[1], 0) + 1
    return sorted(out, key=out.get, reverse=True)[:15]


def problem(a, b, dst, names):
    """O que a tradução b perdeu ou trocou em relação a a. "" se está tudo lá."""
    b = b.strip()
    if not b:
        return "vazia"
    zh, letters = len(CJK_RE.findall(b)), len(re.findall(r"[^\W\d_]", b))
    if dst == "中文":
        if not zh and re.search(r"[a-zà-ÿ]{4,}", re.sub(r"|".join(map(re.escape, names)) or r"$^", "", b)):
            return "idioma"
    elif zh and zh > 0.1 * letters:
        return "idioma"
    if (b == a and len(a.split()) > 3) or mixed(b, dst, names):
        return "idioma"
    for n in nums(a) - nums(b):
        if not re.search(rf"(?<!\d){re.escape(n.rstrip('%'))}(?!\d)", b):  # "dia 18" e "18日" não contam como número
            return f"número {n}"
    if {n for n in nums(b) - nums(a) if "%" in n or float(n) > 31} - {f"{float(x):g}" for x in re.findall(r"\d+", a)}:
        return "número a mais"
    if dates.weekdays(a) != dates.weekdays(b):
        return "dia da semana"
    for n in names:
        if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", a, re.IGNORECASE) and n.lower() not in b.lower():
            return f"nome {n}"
    for s in set(ACR_RE.findall(core.localize_words(a, dst))) - NOT_ACR:
        if s not in b and not any(x in b for x in EQUIV.get(s, ())):
            return f"sigla {s}"
    return ""


def digest(ata):
    """Identifica o conteúdo de uma ata, para saber se a tradução ainda é dela."""
    return hashlib.md5(json.dumps(core.normalize_ata(ata), ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


class Translator:
    def __init__(self, cfg, src, dst, names=(), memory=None, status=lambda done, total: None, stop=lambda: False):
        self.cfg, self.src, self.dst, self.status, self.stop = cfg, src, dst, status, stop
        self.names = [n for n in names if not re.match(r"Falante \d", n)]
        self.memory = dict(memory or {})  # frase -> tradução
        self.failed = []

    def ask(self, texts, hint=""):
        keys, full = [str(i) for i in range(1, len(texts) + 1)], " ".join(texts)
        schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys}
        names = list(dict.fromkeys([*self.names, *proper_nouns(texts)]))
        # sigla fica como está: com o significado aqui, "KPI" virava "indicador de desempenho"
        there = {"中文": CJK_RE, "English": re.compile("ingl[eê]s|english", re.IGNORECASE)}.get(self.dst)  # só se disser como é no outro idioma
        own = [f"{t} = {mean}" for t, mean in core.glossary.load(core.APP_DIR).terms if there and there.search(mean) and t != t.upper() and t.lower() in full.lower()]
        terms = "; ".join(filter(None, [terms_for(full, self.src, self.dst), *own]))
        days = lambda t: dates.put_weekdays(t, self.dst)
        shot = [json.dumps({"1": EXAMPLE[l].format(n=(self.names or ["Ana"])[0], d=days("sexta-feira"))}, ensure_ascii=False)
                for l in (self.src, self.dst)]
        d = core.llm_object(self.cfg, prompt(self.src, self.dst, names, terms) + hint,
                            json.dumps({k: days(t) for k, t in zip(keys, texts)}, ensure_ascii=False), schema, shot, self.stop)
        return [self.polish(a, d.get(k)) for a, k in zip(texts, keys)]

    def polish(self, a, b):
        """Siglas do idioma e pontuação final igual à do original."""
        b = core.localize_words(re.sub(r"\s+", " ", str(b or "")).strip(), self.dst)
        dot = "。" if self.dst == "中文" else "."
        if re.search(r"[.。]$", a) and not re.search(r"[.。!?！？]$", b):
            return b + dot
        return b if re.search(r"[.。]$", a) else re.sub(r"[.。]$", "", b)

    def learn(self, texts):
        """Traduz o que a memória ainda não tem."""
        todo = [t for t in dict.fromkeys(texts) if t and t not in self.memory]
        groups, size = [[]], 0
        for t in todo:
            if groups[-1] and (len(groups[-1]) == 10 or size + len(t) > 1400):
                groups.append([])
                size = 0
            groups[-1].append(t)
            size += len(t)
        done = 0
        for g in filter(None, groups):
            if self.stop():
                raise InterruptedError
            self.status(done, len(todo))
            for a, b in zip(g, self.ask(g)):
                err = problem(a, b, self.dst, self.names)
                if err:  # de novo, sozinha e dizendo o que faltou
                    what = err.split(" ", 1)[1] if err.startswith(("número ", "nome ", "sigla ")) and err != "número a mais" else ""
                    b2 = self.ask([a], f"\n- The translation must contain: {what}." if what else "")[0]
                    err2 = problem(a, b2, self.dst, self.names)
                    if err2.startswith("sigla"):
                        err2 = ""  # escrita por extenso; melhor que deixar a frase no outro idioma
                    log.info("Tradução %s (%s): %s -> %s%s", "refeita" if not err2 else "mantida no original", err, a, b2, f" ({err2})" if err2 else "")
                    b = b2 if not err2 else a
                    if err2:
                        self.failed.append(a)
                        continue  # fica no original e fora da memória, para tentar de novo na próxima
                self.memory[a] = b
            done += len(g)
        self.status(len(todo), len(todo))

    def text(self, t):
        glue = "" if self.dst == "中文" else " "
        return glue.join(self.memory.get(s, s) for s in sentences(t))

    def ata(self, ata):
        """A ata inteira no idioma novo. Nomes não mudam; a data dos prazos é copiada, não recalculada."""
        S, D = LABELS[self.src], LABELS[self.dst]
        undef = {v for l in LABELS.values() for v in (l["nd"], l["ni"])}
        plain = lambda t: dates.strip(t)
        due = [plain(a["prazo"]) for a in ata["acoes"] if a["prazo"] not in undef]
        lists = [plain(x) for k in FIELDS for x in ata[k]]
        self.learn([ata["titulo"], *(t["titulo"] for t in ata["topicos"]),
                    *(s for x in [ata["resumo"], *(t["resumo"] for t in ata["topicos"]), *(a["tarefa"] for a in ata["acoes"]), *lists] for s in sentences(x)),
                    *due])
        if self.dst == "português":  # "Aprovacao" sem acento
            vocab = " ".join(self.memory.values())
            self.memory = {k: accents(v, vocab) for k, v in self.memory.items()}
        whole = lambda t: self.memory.get(t, t)

        def item(t, fn):  # "by Friday (Dec 18, 2026)" -> "até sexta (18/12/2026)"
            return dates.copy_note(t, fn(plain(t)), self.dst)
        return {"titulo": whole(ata["titulo"]).rstrip(".。"), "resumo": self.text(ata["resumo"]),
                "topicos": [{"titulo": whole(t["titulo"]), "resumo": self.text(t["resumo"])} for t in ata["topicos"]],
                "acoes": [{"responsavel": D["nd"] if a["responsavel"] == S["nd"] else D["ni"] if a["responsavel"] == S["ni"] else a["responsavel"],
                           "tarefa": self.text(a["tarefa"]), "prazo": D["nd"] if a["prazo"] in undef else item(a["prazo"], whole)} for a in ata["acoes"]],
                **{k: [item(x, self.text) for x in ata[k]] for k in FIELDS}}
