"""Ata em etapas, para um modelo pequeno não deixar nada de fora.

1. listas   : ações, decisões, pendências e próximos passos, cada item com as linhas de onde saiu
2. conferência: linhas com "eu mando…", "I'll…", "我…", "precisa…" que não viraram ação são perguntadas uma a uma
3. texto    : título, resumo e tópicos, escritos a partir da transcrição + listas já conferidas

O código (não a LLM) decide o que é repetido e quem é o dono: se a pessoa disse "eu", é quem falou.
Prompts ajustados com o Qwen3-4B-Instruct real em duas reuniões de teste trilíngues.
"""
import re

import app as core
from app import CJK_RE, IN_LANG, LABELS, log

NAME = {"português": "português", "English": "English", "中文": "简体中文"}
LINE_RE = re.compile(r"^\[[\d:]+\]\s*\[[\w-]+\]\s*\[([^\]]+)\]\s*(.*)$")

# quem fala assume algo
COMMIT_RE = re.compile(
    r"\beu (?:vou|fico|já|também |mesmo )?\s*(?!(?:acho|sei|não|nao|concordo|penso|queria|quero|tenho|entendi|vi|"
    r"estou|tô|era|fui|falei|disse|gostaria|preciso saber)\b)\w+(?:o|ou|r|ei)\b|\bvou \w+r\b|deixa comigo|deixe comigo|"
    r"pode deixar|me comprometo|"
    r"\bI(?:'ll|’ll| will| can|'m going to| am going to)\b|\blet me (?!see|know)|"
    r"我(?!们|觉得|认为|建议|看了|查了|没有|没|不|想知道|已经|知道|同意)", re.IGNORECASE)
# algo precisa ser feito, sem dizer quem (metas como "precisa ficar abaixo de 1%" não contam)
NEED_RE = re.compile(
    r"\bprecis(?:a|am|amos)\b(?! (?:ficar|ter|ser|estar))|\btem(?:os)? que\b|\bsó \w+[aei]r\b|\bvamos \w+[aei]r\b|"
    r"\bpor favor\b|\bneeds? to\b(?! be)|\bhave to\b|\bmust\b|\blet's\b|\bwe(?:'ll| will)\b|\bplease\b|"
    r"需要|必须|要先|得先|我们(?:要|来|会|得)|请", re.IGNORECASE)
# algo continua em aberto
OPEN_RE = re.compile(
    r"\bainda não\b|\bnão (?:aprov|sei|cheg|confirm|defin)\w*|\bfaltam?\b|\bpendente|\bem aberto\b|\bdepende|\baguard|"
    r"\besperando\b|\bnot (?:yet|sure|approved|confirmed)\b|\b(?:haven't|hasn't|don't know|pending|waiting|depends)\b|"
    r"还没|没到|没有到|不知道|不确定|还在等|可能要", re.IGNORECASE)
NUM_RE = re.compile(r"(?<![A-Za-z\d])(?<![A-Za-z]-)\d+(?:[.,]\d+)*%?")  # não pega NR-12, D15
STOP = {"para", "pelo", "pela", "pelos", "pelas", "sobre", "ainda", "antes", "após", "apos", "depois", "quando",
        "with", "from", "that", "this", "after", "befor", "when", "into", "which", "final", "será", "sera"}


# --------------------------------------------------------------------------- prompts
def lists_prompt(lang, nd):
    return f"""Você fecha as listas de uma ata: ações, decisões, pendências e próximos passos. Recebe a transcrição numerada: número. [quem fala] fala. As falas misturam português, inglês e chinês.
Ações (trabalho que ainda vai ser feito):
- Cada tarefa uma vez. Se quem fala assume ("eu faço", "deixa comigo", "I'll…", "我来…"), o responsável é quem falou a linha. Se foi combinado fazer algo e ninguém assumiu, o responsável é "{nd}".
- Não é ação: diagnóstico, opinião, pergunta, concordância.
- prazo: só o dia ou a data que foi dita, sem acrescentar nada; senão "{nd}".
Decisões (escolha do grupo): só o que foi combinado fazer ou não fazer. Não repita as ações.
Pendências (o que continua em aberto no FIM da reunião): aprovação que não saiu, data não confirmada, material que não chegou.
- Não é pendência: pergunta que foi respondida, problema que já tem ação com dono, dado informado.
- Junte o mesmo assunto em um item só.
Próximos passos: só reunião marcada ou etapa futura dita em voz alta (próxima reunião, teste final, implantação) que não esteja nas ações. Se não houver, lista vazia.
Em "linhas" coloque os números das linhas de onde o item saiu. Escreva em {NAME.get(lang, lang)}, em terceira pessoa, frases curtas. Não invente nada.
"""


def check_prompt(lang, nd):
    return f"""Você confere linhas de uma reunião em busca de tarefas e pendências esquecidas. Recebe a transcrição numerada e as linhas a conferir.
Para CADA linha a conferir devolva um registro:
- tarefa: o trabalho ainda por fazer que aparece na linha, frase curta em {NAME.get(lang, lang)} começando por verbo no infinitivo, que se entenda sozinha e diga o objeto (qual firmware, qual documento). Se a linha não traz trabalho a fazer (pergunta, opinião, meta, problema, algo que NÃO vai ser feito), "".
- prazo: só o prazo dito naquela linha, em {NAME.get(lang, lang)}; se não foi dito, "{nd}".
- pendencia: o que a linha mostra que ainda falta e continua em aberto no FIM da reunião (aprovação que não saiu, data não confirmada, material que não chegou), frase curta em {NAME.get(lang, lang)} que se entenda sozinha. Se foi resolvido ou respondido em outra linha, ou se a linha só traz uma tarefa, "".
Não invente nada.
"""


def text_prompt(lang, gloss):
    g = f"- Siglas: {gloss}.\n" if gloss else ""
    return f"""Você escreve o texto da ata de uma reunião em {NAME.get(lang, lang)}. Recebe a transcrição numerada ([quem fala] fala, misturando português, inglês e chinês) e as listas já conferidas de ações, decisões e pendências.
Escreva:
- titulo: curto, com o assunto principal.
- resumo: 3 a 6 frases com o que foi tratado e o que ficou combinado.
- topicos: um por assunto discutido, na ordem da reunião, SEM deixar nenhum assunto de fora. Em cada um, 2 a 4 frases: o que foi dito e por quem, números, causa e o que ficou combinado.
Regras:
- Números, medidas, períodos e datas exatamente como na transcrição ("two weeks" é duas semanas, não dois dias).
- Não contradiga as listas. Quem propôs não é necessariamente quem vai fazer.
- O que ainda será feito fica no futuro ("eu abro o chamado hoje" = vai abrir o chamado).
- Todo número dito na reunião precisa aparecer em algum tópico.
- Não invente causa, ligação ou conclusão que ninguém disse.
{g}"""


def _obj(props):
    return {"type": "object", "properties": props, "required": list(props)}


_STR, _INTS = {"type": "string"}, {"type": "array", "items": {"type": "integer"}}
_ITEM = {"type": "array", "items": _obj({"texto": _STR, "linhas": _INTS})}
LISTS_SCHEMA = _obj({
    "acoes": {"type": "array", "items": _obj({"responsavel": _STR, "tarefa": _STR, "prazo": _STR, "linhas": _INTS})},
    "decisoes": _ITEM, "pendencias": _ITEM, "proximos_passos": _ITEM})
CHECK_SCHEMA = _obj({"linhas": {"type": "array", "items": _obj({"n": {"type": "integer"}, "tarefa": _STR, "prazo": _STR,
                                                             "pendencia": _STR})}})
TEXT_SCHEMA = _obj({"titulo": _STR, "resumo": _STR,
                    "topicos": {"type": "array", "items": _obj({"titulo": _STR, "resumo": _STR})}})
SUM_SCHEMA = _obj({"titulo": _STR, "resumo": _STR})


# --------------------------------------------------------------------------- comparação de textos
def stems(t):
    """Radicais das palavras (5 letras) + números + pares de ideogramas."""
    words = {w[:5] for w in re.findall(r"[^\W\d_]{4,}", t.lower()) if not CJK_RE.search(w)} - STOP
    zh = {t[i:i + 2] for i in range(len(t) - 1) if CJK_RE.match(t[i]) and CJK_RE.match(t[i + 1])}
    return words | zh | set(re.findall(r"\d{2,}", t))


def same(a, b, cut=0.6):
    """Mesmo assunto? Compara os radicais do texto mais curto com os do outro."""
    a, b = sorted((stems(a), stems(b)), key=len)
    hit = sum(any(x == y or (min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x))) for y in b) for x in a)
    return bool(a) and hit >= cut * len(a)


def cap(t):
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    return t[:1].upper() + t[1:]


# --------------------------------------------------------------------------- etapas
class Minutes:
    def __init__(self, cfg, lang, status):
        self.cfg, self.lang, self.status = cfg, lang, status
        self.L = LABELS.get(lang, LABELS["português"])
        self.end = "\n" + IN_LANG.get(lang, IN_LANG["português"])
        self.undef = {v.lower() for l in LABELS.values() for v in (l["nd"], l["ni"])} | {"", "?", "-", "n/a", "none"}

    def ask(self, system, user, schema):
        return core.llm_object(self.cfg, system + self.end, user + "\n" + self.end, schema)

    def val(self, v):
        v = re.sub(r"\s+", " ", str(v or "")).strip()
        return self.L["nd"] if v.lower().rstrip(".") in self.undef else v

    def lists(self, rows, first):
        """rows: [(quem, fala)]; first: número da primeira linha na reunião inteira."""
        last = first + len(rows) - 1
        num = "\n".join(f"{i}. [{w}] {t}" for i, (w, t) in enumerate(rows, first))
        d = self.ask(lists_prompt(self.lang, self.L["nd"]), "TRANSCRIÇÃO\n" + num, LISTS_SCHEMA)
        ref = lambda x: [i for i in x.get("linhas") or [] if isinstance(i, int) and first <= i <= last]
        acts = []
        for x in d.get("acoes") or []:
            if cap(x.get("tarefa")):
                acts.append({"responsavel": self.val(x.get("responsavel")), "tarefa": cap(x["tarefa"]),
                             "prazo": self.val(x.get("prazo")), "linhas": ref(x)})
        names = list(dict.fromkeys(w for w, _ in rows))
        for a in acts:  # disse "eu…" numa linha só: o dono é quem falou
            if len(a["linhas"]) == 1:
                who, text = rows[a["linhas"][0] - first]
                if COMMIT_RE.search(text) and not self.cited(names, who, text):
                    a["responsavel"] = who
        items = {k: [(cap(x.get("texto")), ref(x)) for x in d.get(k) or [] if cap(x.get("texto"))]
                 for k in ("decisoes", "pendencias", "proximos_passos")}
        # próximo passo sem linha de origem é invenção
        items["proximos_passos"] = [x for x in items["proximos_passos"] if x[1]]
        self.check(rows, first, num, names, acts, items["pendencias"])
        return num, acts, items

    @staticmethod
    def cited(names, who, text):
        return [w for w in names if w != who and re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text)]

    def check(self, rows, first, num, names, acts, pend):
        """Procura compromissos e pendências que ficaram de fora."""
        nd = self.L["nd"]
        # ações sem prazo entram de novo: às vezes o prazo está na linha
        done = {i for a in acts for i in a["linhas"] if a["prazo"] != nd}
        known = {i for _, ls in pend for i in ls}
        todo = []
        for i, (who, t) in enumerate(rows, first):
            if len(self.cited(names, who, t)) >= 2:
                continue  # recapitulação ("o Chen faz…, o David faz…"): já foi dito antes
            if (i not in done and (COMMIT_RE.search(t) or NEED_RE.search(t))) or (i not in known and OPEN_RE.search(t)):
                todo.append(i)
        for k in range(0, len(todo), 12):
            part = todo[k:k + 12]
            ask = "\n".join(f"{i}. [{rows[i - first][0]}] {rows[i - first][1]}" for i in part)
            try:
                d = self.ask(check_prompt(self.lang, self.L["nd"]),
                             f"TRANSCRIÇÃO\n{num}\n\nLINHAS A CONFERIR\n{ask}", CHECK_SCHEMA)
            except core.LLMError as e:
                log.warning("Conferência de tarefas falhou: %s", e)
                return
            for x in d.get("linhas") or []:
                n, task, left = x.get("n"), cap(x.get("tarefa")), cap(x.get("pendencia"))
                if n not in part:
                    continue
                who, text = rows[n - first]
                if OPEN_RE.search(text) and left.lower().rstrip(".") not in self.undef:
                    if not any(same(left, t, 0.5) for t, _ in pend):
                        log.info("Pendência incluída: %s", left)
                        pend.append((left, [n]))
                if task.lower().rstrip(".") in self.undef:
                    continue
                cited = self.cited(names, who, text) if NEED_RE.search(text) else []
                owner = who if COMMIT_RE.search(text) else cited[0] if len(cited) == 1 else nd
                if owner == nd and (not NEED_RE.search(text) or any(same(task, t, 0.5) for t, _ in pend)):
                    continue  # sem dono e sem "precisa": é só a pendência com outras palavras
                self.add(acts, {"responsavel": owner, "tarefa": task, "prazo": self.val(x.get("prazo")), "linhas": [n]})

    def add(self, acts, new):
        """Junta à lista; se já existe, só completa dono e prazo que faltavam."""
        nd = self.L["nd"]
        for a in acts:
            if same(a["tarefa"], new["tarefa"]) and (nd in (a["responsavel"], new["responsavel"])
                                                     or a["responsavel"] == new["responsavel"]):
                for k in ("responsavel", "prazo"):
                    if a[k] == nd:
                        a[k] = new[k]
                a["linhas"] = sorted(set(a["linhas"] + new["linhas"]))
                return
        log.info("Ação incluída: %s | %s | %s", new["responsavel"], new["tarefa"], new["prazo"])
        acts.append(new)

    @staticmethod
    def topics(d):
        return [{"titulo": cap(t.get("titulo")), "resumo": cap(t.get("resumo"))} for t in d.get("topicos") or []
                if cap(t.get("resumo"))]

    def missing_facts(self, rows, first, topics, acts):
        """Números ditos na reunião que não aparecem no texto: pede um tópico só para essas linhas."""
        key = lambda n: re.sub(r"[.,%]", "", n)
        text = [t["titulo"] + " " + t["resumo"] for t in topics] + [a["tarefa"] + " " + a["prazo"] for a in acts]
        have = {key(n) for t in text for n in NUM_RE.findall(t)}
        lost = [i for i, (_, t) in enumerate(rows, first)
                if any((len(key(n)) >= 2 or "%" in n) and key(n) not in have for n in NUM_RE.findall(re.sub(r"\([^)]*\)", "", t)))
                and not re.search(r"\d+月\d+", t)]
        if not lost:
            return []
        lost = lost[:8]
        text = "\n".join(f"{i}. [{rows[i - first][0]}] {rows[i - first][1]}" for i in lost)
        log.info("Números fora do texto nas linhas %s", lost)
        try:
            d = self.ask(
                "Os tópicos de uma ata deixaram de fora dados das linhas abaixo. Escreva os tópicos que faltam em "
                f"{NAME.get(self.lang, self.lang)}: um por assunto, com titulo curto e resumo de 1 ou 2 frases, usando só "
                "o que está nessas linhas, com todos os números. Não invente nada.\n", "LINHAS\n" + text,
                _obj({"topicos": TEXT_SCHEMA["properties"]["topicos"]}))
        except core.LLMError:
            return []
        return self.topics(d)

    def show(self, acts, items):
        out = ["AÇÕES"] + [f"- {a['responsavel']} | {a['tarefa']} | {a['prazo']}" for a in acts]
        out += ["DECISÕES"] + [f"- {t}" for t, _ in items["decisoes"]]
        out += ["PENDÊNCIAS"] + [f"- {t}" for t, _ in items["pendencias"]]
        return "\n".join(out)

    def run(self, lines):
        rows = [LINE_RE.match(ln).groups() for ln in lines if LINE_RE.match(ln)]
        chunks, first = [], 1
        for ch in core.chunk_lines([f"[{w}] {t}" for w, t in rows], self.cfg["chunk_tokens"]):
            chunks.append((first, rows[first - 1:first - 1 + len(ch)]))
            first += len(ch)
        tot = len(chunks)
        tag = lambda i, msg: f"Ata: trecho {i}/{tot} · {msg}…" if tot > 1 else f"Ata: {msg}…"
        acts, items, topics, head = [], {"decisoes": [], "pendencias": [], "proximos_passos": []}, [], []
        for i, (first, part) in enumerate(chunks, 1):
            self.status(tag(i, "anotando ações, decisões e pendências"))
            num, a, it = self.lists(part, first)
            self.status(tag(i, "escrevendo os tópicos"))
            gloss = core.glossary.load(core.APP_DIR).for_llm(num)
            d = self.ask(text_prompt(self.lang, gloss), f"TRANSCRIÇÃO\n{num}\n\n{self.show(a, it)}", TEXT_SCHEMA)
            head.append((cap(d.get("titulo")), cap(d.get("resumo"))))
            new = self.topics(d)
            topics += new + self.missing_facts(part, first, new, a)
            for x in a:
                self.add(acts, x)
            for k, v in it.items():
                for x in v:
                    if not any(same(x[0], y[0]) for y in items[k]):
                        items[k].append(x)
        title, summary = head[0]
        if tot > 1:
            self.status("Ata: escrevendo o resumo geral…")
            parts = "\n".join(f"- {t['titulo']}: {t['resumo']}" for t in topics)
            parts = parts[:int(self.cfg["num_ctx"] * 1.5)]
            d = self.ask("Você recebe os tópicos e as listas de uma reunião longa. Escreva um titulo curto, com o assunto "
                         f"principal, e um resumo geral de 4 a 7 frases em {NAME.get(self.lang, self.lang)}. Não invente nada.\n",
                         f"TÓPICOS\n{parts}\n\n{self.show(acts, items)}", SUM_SCHEMA)
            title, summary = cap(d.get("titulo")) or title, cap(d.get("resumo")) or summary
        known = [a["tarefa"] for a in acts] + [t for t, _ in items["pendencias"]]
        return core.canon_speakers(core.normalize_ata({
            "titulo": title, "resumo": summary, "topicos": topics,
            "acoes": sorted(({**a, "prazo": a["prazo"] if a["prazo"] == self.L["nd"] else cap(a["prazo"])} for a in acts), 
                            key=lambda a: min(a["linhas"] or [10 ** 6])),
            "decisoes": [t for t, _ in items["decisoes"]],
            "pendencias": [t for t, _ in items["pendencias"]],
            "proximos_passos": [t for t, _ in items["proximos_passos"] if not any(same(t, k, 0.5) for k in known)],
        }))
