"""Ata em etapas, para um modelo pequeno não deixar nada de fora nem inventar.

1. listas     : ações, decisões, pendências e próximos passos, cada item com as linhas de onde saiu
2. conferência: linhas com "eu mando…", "I'll…", "我…", "precisa…" que não viraram ação são perguntadas uma a uma
3. tópicos    : cada frase diz de que linhas saiu
4. checagem   : frase por frase: foi dito, foi dito em parte ou é invenção? Invenção sai; "em parte" é reescrita
                só com as linhas dela; sigla, número ou item das listas que não apareceu entra
5. resumo     : as frases mais importantes dos tópicos já checados; a LLM só escolhe o título

O código (não a LLM) decide o que é repetido e quem é o dono, e confere números, dias da semana e siglas.
Prompts ajustados com o Qwen3-4B-Instruct real em duas reuniões de teste trilíngues.
"""
import re
import unicodedata

import app as core
import dates
from app import CJK_RE, IN_LANG, LABELS, log

NAME = {"português": "português", "English": "English", "中文": "简体中文"}
GOAL = {"português": "Objetivo da reunião", "English": "Meeting purpose", "中文": "会议目的"}
LINE_RE = re.compile(r"^\[[\d:]+\]\s*\[[\w-]+\]\s*\[([^\]]+)\]\s*(.*)$")

# quem fala assume algo
COMMIT_RE = re.compile(
    r"\beu (?:vou|fico|já|também |mesmo )?\s*(?!(?:acho|sei|não|nao|concordo|penso|queria|quero|tenho|entendi|vi|"
    r"estou|tô|era|fui|falei|disse|gostaria|preciso saber)\b)\w+(?:o|ou|r|ei)\b|\bvou \w+r\b|deixa comigo|deixe comigo|"
    r"pode deixar|me comprometo|"
    # "Tá, peço pro Senai", "Confiro.", "Falo com eles hoje": sem o "eu"
    r"(?:^|[.,;!?]\s+)(?:peço|falo|mando|envio|confiro|separo|faço|vejo|ligo|trago|preparo|abro|troco|ajusto|reviso|atualizo|"
    r"passo|cuido|resolvo|verifico|marco|agendo|testo|levo|busco|monto|cobro|aviso|chamo|converso|respondo|compro|instalo)\b|"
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
# ficou para depois, mesmo que alguém tenha respondido alguma coisa
DEFER_RE = re.compile(r"próxim\w+ (?:reuni|semana)|\bdepois (?:a gente|eu|nós|vemos)|\bnext (?:meeting|week)|\blater\b|\bnão tenho certeza|"
                      r"\bif \w+ confirm|\bse (?:a|o) \w+ confirmar|下次|再(?:说|定|看|确认)", re.IGNORECASE)
# quem responde oferecendo a solução: "podemos estabelecer um cronograma", "teremos suporte"
OFFER_RE = re.compile(r"\b(?:podemos|consigo|conseguimos|teremos|faremos|vamos|ofere\w+|garant\w+)\b|\bwe(?:'ll|’ll| will| can)\b|可以|我们(?:会|能|将)", re.IGNORECASE)
TALK_RE = re.compile(r"(?:discuti|fala|conversa|alinha|entende|apresenta|trata|negocia|avalia|defini|sabe)r?\b|"
                     r"(?:discuss|talk|align|understand|present|know|negotiate|review|define|address)\b|讨论|谈|了解|介绍|协商|确定", re.IGNORECASE)
WITH_RE = re.compile(r"\b(?:com|with)\b|\btalk to\b|[与跟和]", re.IGNORECASE)  # "falar com o RH" é tarefa
# alguém assume, pede ou passa uma tarefa. Usado só em reunião longa, para confirmar o que o modelo classificou como pedido ou acordo
DEAL_RE = re.compile(
    r"\beu (?:já |também |mesm[oa] )?(?:vou|posso|consigo|faço|mando|envio|verifico|vejo|peço(?! desc)|falo|confiro|fico|preparo|\w+rei)\b|"
    r"\bvou (?:ter que )?\w+r\b|\bdeix[ae] comigo|\bpode deixar|"
    r"(?:^|[.,;!?\]]\s*)(?:eu )?(?:peço(?! desc)|falo|mando|envio|confiro|separo|faço|vejo|ligo|trago|preparo|abro|troco|ajusto|reviso|atualizo|passo|cuido|"
    r"resolvo|verifico|marco|agendo|testo|levo|busco|monto|cobro|aviso|chamo|converso|respondo|compro|instalo)\b|"
    r"\ba gente (?:já )?(?:vai|manda|envia|passa|marca|verifica|confere|troca|(?:consegue|pode|poderia) \w+r)\b|"
    r"\bvocês? (?:pode|podem|consegue|conseguem|vai|vão|mandam?|enviam?|passam?|ve[ej]m|vêem|verificam?|confere)\b|"
    r"\bfica(?:m|r|ria|ou)? (?:responsáve|de \w+r|com (?:a|o|essa|esse) )|\b(?:tenho|terei|teremos|vou ter|vamos ter|tem|temos) que\b|"
    r"\bvamos \w+r\b|\b(?:só )?falta\b|\bmanda (?:para|pra)\b|\bpede \w|\bprecisamos \w+r\b|(?<!a gente )\bprecisa \w+r\b|"
    r"\b(?:I|we)(?:'ll|’ll| will| can(?!['’]t| ?not)|'m going to|'re going to)\b|\b(?:can|could|will) your?\b|\byou (?:can|will|should|need to)\b|\bplease\b|\blet's\b|"
    r"\b(?:we|I) (?:need|have) to\b|[我你您](?:们)?(?:来|会|去|负责|明天|下周|星期|周|今天|可以|能|要|得|先|把)|负责|麻烦|请", re.IGNORECASE)
# quem fala assume algo ("I can check it", "eu vejo isso", "deixa comigo")
SELF_RE = re.compile(r"\b(?:I|we)(?:'ll|’ll| will| can(?!['’]t| ?not)| can do)\b|\beu (?:vou|posso|consigo|fa[çc]o|verifico|vejo|mando|confirmo)\b|"
                     r"\ba gente (?:vai|pode|consegue|faz|v[êe]|manda|confirma)\b|\b(?:deixa comigo|pode deixar)\b|我(?:们)?(?:来|会|去|可以)", re.IGNORECASE)
MUST_RE = re.compile(r"\b(?:tenho|terei|teremos|vou ter) (?:que|de) \w+r\b|\bI(?:'ll| will)? have to\b|我(?:得|需要)", re.IGNORECASE)  # "tenho que falar com eles"
OFFERED_RE = re.compile(r"\bse vocês? (?:quer|precis|tiver|quis)|\bse (?:for )?necessári|\bcaso (?:seja )?necessári|\bse precisar\b|"
                        r"\bif you (?:want|need|have)|\bif (?:necessary|needed|required)\b|如果你(?:们)?(?:想|需要|有)", re.IGNORECASE)  # "se quiser, pode consultar"
# oferta de modelo de documento ("a gente manda o nosso modelo de NDA") e o outro lado dizendo que usa o próprio
DOC_RE = re.compile(r"\b(?:modelo|model|template|minuta|draft|form|formulário|contrato|NDA|NDE|termo)s?\b|模板|合同|保密协议", re.IGNORECASE)
OWN_RE = re.compile(r"\b(?:próprio|própria|nosso próprio|nossa própria|our own|we have (?:our|one)|ours)\b|我们自己的|我们有自己", re.IGNORECASE)
# "confirmou", "já existe": a ata não pode chamar de certo o que a pessoa disse que vai ver
CONFIRMED_RE = re.compile(r"(?<!be )(?<!to )(?<!not )\bconfirm(?:s|ed)\b(?! (?:whether|if|with)\b)|\bconfirm(?:a|ou|aram)\b(?! se\b| com\b)|\bguarantee[sd]?\b|\bgarant(?:e|iu|em)\b|"
                          r"\balready (?:available|in place|exists?|has|have)\b|\bfully capable\b|\bjá (?:tem|têm|possui|existe|está disponível|dispõe)\b|确认了|已确认|已经(?:有|具备)", re.IGNORECASE)
# pedaço de frase que fala da própria reunião (atraso, agenda, desculpas), não do assunto
META_RE = re.compile(r"\b(?:delay in (?:his|her|their) arrival|arriv(?:ed|ing|al) (?:a (?:bit|little) )?late|came late|chegou (?:um pouco )?atrasad|cheg(?:ada|ou) atrasad|"
                     r"(?:scheduled|marcada|agendada|organized) (?:very |muito )?(?:last[- ]minute|at short notice|em cima da hora|na última hora)|last[- ]minute|em cima da hora|short notice|"
                     r"only (?:two|three|a few|\d) (?:representatives|people|participants)|apenas (?:dois|duas|três|\d) (?:representantes|pessoas)|"
                     r"apologi[sz]e[sd]? for|pediu desculpas|engaged in the (?:discussion|meeting|call)|joined the (?:meeting|call)|entrou na (?:reunião|chamada)|"
                     r"thank(?:s|ed)? (?:everyone|all|the team|for the (?:invitation|opportunity))|agradece\w* (?:a todos|o convite|pela oportunidade)|"
                     r"impractical to list|share (?:his|her|their|the) screen|compartilh\w+ a tela|entr(?:ei|ou) atrasad)|迟到|临时安排", re.IGNORECASE)
META_SEP = re.compile(r"(,\s+(?:and\s+|but\s+|e\s+|mas\s+)?|\s+(?:and|but|e|mas)\s+(?=(?:also\s+)?(?:\w+s|that|que|diz|afirma|explica|menciona|observa)\b))", re.IGNORECASE)
COND_RE = re.compile(r"\b(?:depois d[eoa]s?|após|assim que|logo que|quando|uma vez que|after|once|upon|as soon as|when)\b|之后|以后|后再|收到后", re.IGNORECASE)
DECIDE_RE = re.compile(r"\b(?:decis|decid)|决定|决策|议定", re.IGNORECASE)
# frase de ata é em terceira pessoa: "I would like to start…" é a fala copiada
FIRST_RE = re.compile(r"\b(?:I|I'm|I'll|I've|my|me|we|we're|we'll|our|us)\b|(?i:\b(?:eu|meu|minha|nosso|nossa|a gente)\b)|我(?![方司])")
ROMAN_RE = re.compile(r"(?:Phase|Type|Class|Category|Stage|Level|Grade|Tier|Part|Annex|Section|Chapter|Gen|Mark|Fase|Tipo|Classe|Nível|Etapa)\s*$", re.IGNORECASE)


def first_person(s):
    """A frase fala em primeira pessoa? ("Class I" e "Fase I" não contam)"""
    return any(m[0] != "I" or not ROMAN_RE.search(s[:m.start()]) for m in FIRST_RE.finditer(s))
# pergunta aberta ("Qual é a estratégia? Vocês vão usar um parceiro ou fazer internamente?") não é compromisso
WH_RE = re.compile(r"^\W*(?:(?:e|mas|então|ok|tá|bom|agora),?\s+)?(?:qual|quais|como|quando|onde|por ?que|o que|quem|quanto|what|which|how|when|where|why|who)\b[^.!?。！？]*[?？]|^\W*(?:请问|什么|怎么|哪)[^。！？]*[?？]", re.IGNORECASE)
# hipótese ("se você falar assim, vou começar a produzir amanhã"; "se tiver um material melhor… nós vamos mandar para a China")
HYPO_RE = re.compile(r"(?:^|[,.;:]\s*|\b(?:e|mas|então|aí|and|but|so)\s+)(?:se|caso|supondo|if|suppose|imagine)\b|(?:^|[，,。])如果", re.IGNORECASE)
# tarefa sem objeto definido ("Start with some supplier")
VAGUE_RE = re.compile(r"\b(?:some|any|certain|algum|alguma|alguns|algumas|qualquer)\b|某些|一些", re.IGNORECASE)
# a ata não comenta a própria transcrição
TRANSCRIPT_RE = re.compile(r"\b(?:cut off|truncated|incomplete) in the transcript|\b(?:the )?transcript (?:is|was) (?:cut|incomplete|unclear)|"
                           r"\bcortad[ao] na transcrição|transcrição (?:está |foi )?(?:cortada|incompleta)|não (?:fica|ficou) claro na transcrição|转录(?:中断|不完整)", re.IGNORECASE)
# fala copiada sem pronome ("Legal, desculpa aí pessoal, entrei atrasado…"): marca de conversa
ORAL_RE = re.compile(r"\b(?:né|aí|cara|tá|pô|beleza|desculpa|olha|tipo assim|então assim|you know|i mean|guys|man|okay so)\b", re.IGNORECASE)
# começo que só faz sentido depois da frase anterior, que pode ter caído
LEAD_RE = re.compile(r"^(?:instead|however|therefore|thus|also|in addition|additionally|furthermore|em vez disso|porém|no entanto|portanto|além disso|também|por isso|而是|但是|因此|此外)\s*,?\s+", re.IGNORECASE)
MAYBE_RE = re.compile(r"\bteria(?:m)? que\b|\bseria\b", re.IGNORECASE)
# decisão precisa de aceite dito em voz alta: "dá para fazer" e "a gente pode enviar" são possibilidade e oferta
AGREE_RE = re.compile(
    r"\bde acordo\b|\bconcord(?:o|amos)\b|\bfechado\b|\bcombinado\b|\bpode ser\b(?=\s*[.,!]|\s*$)|\btá bom\b(?!\s*\?)|\bótimo\b|\bisso mesmo\b|\bboa ideia\b|"
    r"\bagree[ds]?\b|\bdeal\b|\bsounds good\b|同意|好的|没问题|可以|^好[,，。]", re.IGNORECASE)
DECIDED_RE = re.compile(r"\b(?:fica|ficou|está|tá) (?:decidid|definid|combinad|acertad|resolvid|responsáve)\w*|\bficou assim\b|\bdecidi(?:mos|do)\b|"
                        r"\bwe(?:'ve| have)? (?:decided|agreed)\b|\bit's decided\b|决定|就这样", re.IGNORECASE)
# "avaliar se dá para…" não é decisão de ninguém
STUDY_RE = re.compile(r"(?:avalia|verifica|analis|anális|discuti|estuda|confirma|defini)\w*\b|(?:evaluat|assess|verif|check|discuss|analy|review|confirm|defin)\w*\b|"
                      r"评估|检查|确认|讨论|分析", re.IGNORECASE)
PROBLEM_RE = re.compile(
    r"\b(?:problem|falh|perd(?:eu|a)|rejeit|atras|parou|parando|linha parada|queb|erro|defeito|reclam|abaixo d|acima d|risco|"
    r"issue|fail|lost|reject|delay|stopp|broke|error|defect|complain|below|above|risk)|问题|故障|丢失|误判|停线|延迟|低于|高于|报废", re.IGNORECASE)
STOP = {"para", "pelo", "pela", "pelos", "pelas", "sobre", "ainda", "antes", "apos", "depois", "quando",
        "with", "from", "that", "this", "after", "befor", "when", "into", "which", "final", "sera"}


_PT = set("de da das dos que não para uma com em na nas nos pela pelo pelos pelas foi são será está equipe ao aos às seu sua como mais também já até sobre entre".split())
_PT_SURE = {"não", "que", "equipe", "reunião", "uma", "para", "pela", "pelo", "será", "também"}
_EN = set("the and of to is are was were will with from that this be not has have their they which by for".split())


def mixed(text, lang, names=()):
    """A frase tem pedaço em outro idioma? ("Ricardo, representante da equipe, welcomes the participants")
    Só olha palavra de ligação: termo técnico em inglês no meio do português é normal."""
    t = re.sub(r"|".join(map(re.escape, sorted(names, key=len, reverse=True))) or r"$^", " ", text)
    if lang == "English" and sum(w in _PT for w in re.findall(r"\b[a-zà-ÿ]+\b", t)) >= 2:
        return True  # "Experiência da Fundação Coptec com empresas": a regra de nome próprio abaixo engoliria "Experiência da"
    t = re.sub(r"\b[A-ZÀ-Ý][\w-]+ (?:d[aeo]s?) [A-ZÀ-Ý][\w-]+", " ", t)  # Rio de Janeiro, Ana da Silva
    words = re.findall(r"[^\W\d_]+", t)
    low = [w for w in words if w == w.lower() and not CJK_RE.search(w)]
    pt, en = [w for w in low if w in _PT], [w for w in low if w in _EN]
    sure = [w for w in low if w in _PT_SURE or re.search(r"[ãõç]", w)]
    if lang == "português":
        return len(en) >= 2
    if lang == "English":
        return len(pt) >= 2 or bool(sure)
    run = re.search(r"(?:\b[a-zà-ÿ]+ ){2,}[a-zà-ÿ]+", t)  # "检查o suporte da prensa"
    return len(pt) + len(en) >= 2 or bool(sure) or bool(run and (pt or en))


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


def speech_prompt():
    """Em reunião longa, perguntar da tarefa ("isso é para depois?") não funciona: o modelo diz sim para todo requisito que alguém
    explica. Perguntar o que a pessoa FAZ na fala separa "a gente precisa de uma câmara de 1,5 m" de "eu posso verificar"."""
    return """Você classifica UMA fala de reunião (em português, inglês ou chinês). As falas anteriores são só contexto. O que a pessoa faz nesta fala?
- "promete": diz que ela ou a equipe dela vai fazer, verificar, enviar ou pedir alguma coisa, ou aceita um pedido. Ex.: "eu vejo isso amanhã", "a gente manda os detalhes depois", "posso verificar".
- "pede": pede que alguém faça uma coisa, ou diz quem vai ficar responsável.
- "combina": o grupo acerta o que vai ser feito, ou alguém diz que ainda falta fazer uma coisa no projeto. Ex.: "fechado, trocamos no sábado", "só falta calibrar o robô".
- "descreve": explica como é um teste, um equipamento ou um serviço, e o que ele precisa ter. Ex.: "esse teste consiste em aplicar pressão", "a gente precisa de uma câmara de 1,5 m", "depois vem o ensaio de torque".
- "opina": dá opinião, diz o que é possível ou difícil, conta o que já fez, tira dúvida.
- "conduz": toca a própria conversa: pergunta, chama alguém para falar, espera alguém entrar, começa ou termina de apresentar, cumprimenta, agradece. Ex.: "vou compartilhar a tela", "vocês têm a ISO?", "só um minutinho"."""


def duty_prompt(lang, nd):
    """Tarefa e dono tirados de uma fala por vez: com a lista inteira numa resposta só, ele trocava o dono e juntava pedidos diferentes."""
    return f"""Você tira tarefas de uma reunião, uma fala por vez. Recebe um pedaço da transcrição ([quem fala] fala) e a FALA a analisar. Só interessa o trabalho que fica para DEPOIS da reunião e que aparece na FALA.
- tarefa: frase curta em {NAME.get(lang, lang)}, começando por verbo, que se entenda sozinha e diga o objeto (qual documento, qual teste, quais dados). "Isso" e "detalhes" não bastam: olhe o TRECHO e diga o quê. Se na FALA ninguém ficou de fazer nada depois da reunião (pergunta, opinião, explicação, requisito, possibilidade como "teria que", "seria bom", "podia", ou algo feito ali na hora, como apresentar, explicar, esperar, escrever no chat), "".
- quem: quem vai fazer. "eu vou" e "a gente vai" = quem fala. "você", "vocês mandam" = a outra pessoa, não quem fala. Se a FALA passa a tarefa para alguém pelo nome, essa pessoa. Se não dá para saber, "{nd}".
- prazo: o dia ou a data dita na FALA, ou a condição dita para fazer ("depois do NDA assinado", "quando receber a lista"); senão "{nd}"."""


def status_prompt():
    return """Recebe FALAS de uma reunião e uma FRASE da ata escrita a partir delas. A frase diz que algo está confirmado ou já existe. O que as FALAS dizem sobre isso?
- "certo": quem responde disse que tem, que já existe ou que faz, sem dúvida.
- "possível": disse que dá para fazer, que acha que consegue, ou que teria que construir, adaptar ou comprar algo.
- "verificar": disse que não tem certeza, que precisa ver, perguntar a alguém ou confirmar depois."""


def hedge_prompt(lang):
    return f"""Recebe FALAS de uma reunião e uma FRASE da ata em {NAME.get(lang, lang)} que exagerou: diz que algo foi confirmado ou já existe, mas nas falas isso é só possível ou ainda vai ser verificado.
Reescreva a FRASE em {NAME.get(lang, lang)} dizendo o que as falas dizem: "é possível", "pode ser adaptado", "precisa ser verificado", "ainda não foi confirmado". Mantenha quem disse, os números e o resto da frase. Não acrescente nada."""


def sort_prompt():
    return """Você separa o que é tarefa do que é só conversa. Recebe uma TAREFA anotada em uma reunião. Que tipo de coisa é?
- "trabalho": ação concreta que se faz fora da reunião: enviar ou pedir documento e dados, verificar ou comprar equipamento, falar com quem não está na reunião, preparar, construir, assinar, centralizar.
- "conversa": coisa que se faz falando, na própria reunião: apresentar, mostrar, explicar, responder, repetir, esperar, comentar, perguntar, saber, colocar no chat.
- "vaga": não diz o que é para fazer, ou não se entende sozinha."""


def vow_prompt():
    return """Recebe uma FALA de reunião e uma TAREFA que alguém anotou a partir dela. A fala mostra que essa pessoa ficou mesmo de fazer isso?
- "assumiu": quem fala diz que vai fazer, pode fazer ou se compromete ("eu vou pedir por e-mail", "posso verificar", "a gente envia depois").
- "foi pedido": quem fala pede a alguém ou escolhe quem faz ("você pode juntar os e-mails?", "ele fica responsável", "vocês mandam a lista").
- "não": a fala explica um teste ou requisito, pergunta uma informação, dá opinião, fala do que seria possível ou do que já existe."""


def holder_prompt():
    return """Uma pessoa recebeu uma tarefa em uma reunião. Leia as falas seguintes. Quem ficou com a tarefa no fim?
- "ela": a própria pessoa, ou ninguém mudou.
- "outra": disseram o nome de outra pessoa que vai ficar responsável."""


def settled_prompt():
    return """Você confere as decisões da ata de uma reunião. Recebe uma DECISÃO e o TRECHO de onde ela saiu ([quem fala] fala, em português, inglês e chinês). O que o trecho mostra?
- "combinado": um lado propôs e o outro aceitou, ou quem decide escolheu.
- "possível": alguém só disse que dá para fazer, que existe a possibilidade ou que não vê problema.
- "proposto": um lado propôs ou ofereceu, mas o outro lado não aceitou ou preferiu outro jeito."""


def gap_prompt(lang):
    """Com limite de tópicos por trecho, um assunto curto sumia sem aviso (a pergunta sobre a ISO 17025, por exemplo)."""
    return f"""Faltou um pedaço na ata de uma reunião longa. Recebe esse pedaço da transcrição, numerado ([quem fala] fala, misturando português, inglês e chinês). Escreva em {NAME.get(lang, lang)} o que falta contar:
- titulo: curto, o assunto principal do pedaço.
- frases: 1 a 3 frases corridas, em terceira pessoa: o que foi perguntado, pedido ou explicado, com nomes, normas, empresas e números, e o que foi respondido. Em cada frase:
  - linhas: as linhas que ela resume.
  - texto: a frase, só com o que foi dito nessas linhas.
- Pule cumprimento, espera e agradecimento. Resposta "não" ou "não tenho certeza" precisa aparecer. Nada de comentário que ninguém fez. Se o pedaço só tem conversa, frases = []."""


def same_topic_prompt():
    return """Recebe um TÓPICO de uma ata e um TRECHO NOVO da mesma reunião. O trecho novo fala do mesmo assunto do tópico?
- "mesmo": continua ou completa o assunto do tópico.
- "outro": é outro assunto."""


def open_prompt(num):
    return f"""Trechos de uma reunião ([quem fala] fala, em português, inglês e chinês):
{num}

Recebe UMA pendência anotada na ata e responde:
- "em aberto": quando a reunião acabou, alguém ainda não sabia a resposta, ou faltava uma aprovação, um documento, uma assinatura ou uma confirmação.
- "requisito": é o que um teste ou serviço precisa verificar ou ter; foi só explicado.
- "respondida": a resposta foi dada na própria reunião."""


def deals_prompt(lang, nd):
    return f"""Você fecha as listas de uma ata: ações, decisões, pendências e próximos passos. Recebe só as falas da reunião em que alguém promete, pede ou combina algo, numeradas (por isso os números pulam): número. [quem fala] fala. As falas misturam português, inglês e chinês.
Ações (trabalho que alguém ficou de fazer DEPOIS da reunião):
- Cada tarefa uma vez. Se quem fala assume ("eu faço", "deixa comigo", "I'll…", "我来…"), o responsável é quem falou a linha. Se foi combinado fazer algo e ninguém assumiu, o responsável é "{nd}".
- Não é ação: diagnóstico, opinião, pergunta, concordância.
- Não é ação: explicação de como um teste, produto ou processo é feito, ou do que ele precisa ("esse teste consiste em…", "a gente precisa de uma câmara de 1,5 m"). Quem explica um requisito não ficou de fazer nada.
- Não é ação: o que acontece na própria reunião (apresentar, explicar, esperar alguém entrar, compartilhar a tela).
- prazo: só o dia ou a data que foi dita, sem acrescentar nada; senão "{nd}".
Decisões (escolha do grupo): só o que foi combinado fazer ou não fazer. Não repita as ações. Requisito explicado por uma pessoa não é decisão.
Pendências (o que continua em aberto no FIM da reunião): aprovação que não saiu, data não confirmada, material que não chegou, dúvida que ficou sem resposta.
- Não é pendência: pergunta que foi respondida, problema que já tem ação com dono, dado informado.
- Junte o mesmo assunto em um item só.
Próximos passos: só reunião marcada ou etapa futura dita em voz alta (próxima reunião, teste final, implantação) que não esteja nas ações. Se não houver, lista vazia.
Em "linhas" coloque os números das linhas de onde o item saiu. Escreva em {NAME.get(lang, lang)}, em terceira pessoa, frases curtas. Não invente nada.
"""


def long_topics_prompt(lang, gloss, most):
    g = f"- Siglas: {gloss}.\n" if gloss else ""
    return f"""Você escreve os tópicos da ata de uma reunião longa em {NAME.get(lang, lang)}. Recebe um trecho da transcrição, numerada ([quem fala] fala, misturando português, inglês e chinês).
Faça no máximo {most} tópicos para o trecho inteiro, na ordem da reunião: junte no mesmo tópico tudo que é do mesmo assunto, produto ou sistema. Cada tópico tem:
- titulo: curto, o assunto (o produto, o sistema ou a questão).
- frases: 2 a 5 frases corridas, em terceira pessoa, que contam o assunto para quem não estava lá: o que foi pedido ou explicado, com os números, o que a outra parte respondeu, e o que ficou combinado ou em aberto. Em cada frase:
  - linhas: as linhas da transcrição que ela resume. Uma frase junta várias linhas.
  - texto: a frase, só com o que foi dito nessas linhas.
Regras:
- Ata não é tradução da conversa: pule cumprimento, espera, apresentação de pessoas, pergunta já respondida, "concordo" e "obrigado".
- Vários itens parecidos (testes, medidas, documentos) entram numa frase só, em lista.
- Números, medidas, períodos e datas exatamente como na transcrição.
- O que alguém explicou que é preciso é requisito ("o teste exige…"), não tarefa dessa pessoa.
- O que ainda vai ser feito fica no futuro. "Não tenho certeza" quer dizer que ficou em aberto.
- Nada de frase sobre importância, consequência ou previsão que ninguém disse.
{g}"""


def long_summary_prompt(lang):
    return f"""Você escreve o título e o resumo da ata de uma reunião longa em {NAME.get(lang, lang)}. Recebe as pessoas (com a empresa, quando se sabe), os tópicos já conferidos, na ordem da reunião, e as listas de ações, decisões e pendências.
- resumo: de 4 a 6 frases para quem não estava lá. Comece dizendo entre quais empresas ou áreas foi a reunião, pelo nome, e para quê. Depois os assuntos principais com o que cada lado pediu e respondeu, e termine com o que ficou combinado e o que continua em aberto. Só o que está no texto recebido, sem opinião nem comentário de importância. Não liste todos os testes, medidas ou itens: diga os grupos.
- Decisão é só o que está em DECISÕES; tarefa é ação, não decisão. Se DECISÕES diz "(nenhuma)", não fale em decisões.
- titulo: até 12 palavras, os 2 ou 3 assuntos principais, sem "reunião" nem "resumo".
"""


def check_prompt(lang, nd):
    return f"""Você confere linhas de uma reunião em busca de tarefas e pendências esquecidas. Recebe a transcrição numerada e as linhas a conferir.
Para CADA linha a conferir devolva um registro:
- tarefa: o trabalho ainda por fazer que aparece na linha, frase curta em {NAME.get(lang, lang)} começando por verbo no infinitivo, que se entenda sozinha e diga o objeto (qual firmware, qual documento). Se a linha não traz trabalho a fazer (pergunta, opinião, meta, problema, algo que NÃO vai ser feito), "".
- prazo: só o prazo dito naquela linha, em {NAME.get(lang, lang)}; se não foi dito, "{nd}".
- pendencia: o que a linha mostra que ainda falta e continua em aberto no FIM da reunião (aprovação que não saiu, data não confirmada, material que não chegou), frase curta em {NAME.get(lang, lang)} que se entenda sozinha. Se foi resolvido ou respondido em outra linha, ou se a linha só traz uma tarefa, "".
Não invente nada.
"""


def topics_prompt(lang, gloss, must):
    g = f"- Siglas: {gloss}.\n" if gloss else ""
    m = f"- Precisam aparecer nas frases, escritos assim: {must}.\n" if must else ""
    return f"""Você escreve os tópicos da ata de uma reunião em {NAME.get(lang, lang)}. Recebe a transcrição numerada ([quem fala] fala, misturando português, inglês e chinês) e as listas já conferidas de ações, decisões e pendências.
Faça um tópico por assunto discutido, na ordem da reunião, SEM deixar nenhum assunto de fora. Problema, causa e solução do mesmo assunto ficam no mesmo tópico. Cada tópico tem:
- titulo: curto, o assunto.
- frases: 1 a 4 frases corridas, em terceira pessoa, que contam o assunto para quem não estava lá: o problema e seus números, a causa, o que ficou combinado e com quem. Em cada frase:
  - linhas: as linhas da transcrição que ela resume. Uma frase pode juntar várias linhas.
  - texto: a frase, só com o que foi dito nessas linhas.
Regras:
- Ata não é tradução da conversa: pule cumprimento, pergunta já respondida, "concordo" e "obrigado".
- Números, medidas, períodos e datas exatamente como na transcrição; se houver a tradução entre parênteses, use-a. Valor e meta separados: "ficou em 82%, abaixo da meta de 90%".
- Só diga que uma coisa causou outra se alguém disse isso.
- As ações da lista ainda NÃO foram feitas: escreva no futuro ("eu abro o chamado hoje" = "Leo vai abrir o chamado hoje", nunca "abriu").
- Não contradiga as listas. Quem propôs não é necessariamente quem vai fazer.
- "Não sei" quer dizer que a pessoa não sabe.
- Nada de frase sobre importância, consequência ou previsão que ninguém disse.
{g}{m}"""


def rewrite_prompt(lang, num):
    return f"""Você escreve a ata de uma reunião em {NAME.get(lang, lang)} a partir da transcrição abaixo ([quem fala] fala, em português, inglês e chinês).
TRANSCRIÇÃO
{num}

Recebe números de linhas e escreve UMA frase corrida, em terceira pessoa, juntando o que foi dito nelas: fatos, números, quem faz o quê e prazo.
- Só o que está nessas linhas. Sem comentário de importância, consequência ou previsão.
- O que a pessoa ainda vai fazer fica no futuro. Só diga que alguém vai fazer algo se a própria pessoa assumiu; quem pede ou reclama não é quem vai fazer.
- "Não sei" quer dizer que a pessoa não sabe.
- Valor e meta separados: "ficou em 82%, abaixo da meta de 90%".
- Pule cumprimento, pergunta já respondida e "concordo"."""


def judge_prompt(num):
    """Uma frase por vez, resposta fechada: foi o único jeito em que o modelo de 4B acertou o que é invenção.
    (pedir "o trecho que ninguém disse" faz ele inventar comentários; conferir todas juntas, ele só numera.)"""
    return f"""Você confere a ata de uma reunião contra a transcrição abaixo ([quem fala] fala, em português, inglês e chinês).
TRANSCRIÇÃO
{num}

Recebe UMA frase da ata e responde se alguém disse aquilo na reunião.
- "dito": o conteúdo da frase está na transcrição, mesmo com outras palavras ou traduzido.
- "parte": uma parte está na transcrição, mas a frase acrescenta algo que ninguém disse.
- "inventado": ninguém disse aquilo (comentário de importância, consequência, previsão, tarefa ou prazo que não existe)."""


def kind_prompt(num):
    return f"""Você classifica linhas de uma reunião. Transcrição ([quem fala] fala, em português, inglês e chinês):
{num}

Recebe UMA linha e responde o tipo dela:
- "objetivo": diz para que serve a reunião ou o que vai ser tratado.
- "trabalho": fato, problema, número, prazo, plano ou opinião sobre o trabalho.
- "pessoal": vida pessoal, comida, café, cansaço, clima, outra reunião de quem fala.
- "conversa": cumprimento, agradecimento, concordância, pergunta, pedido para alguém falar, teste de som."""


def task_prompt(num):
    return f"""Transcrição de uma reunião ([quem fala] fala, em português, inglês e chinês):
{num}

Recebe UMA tarefa anotada na ata e responde:
- "depois": alguém ficou de fazer isso depois da reunião, ou ficou combinado que será feito.
- "pronto": alguém disse que isso já está feito ou resolvido.
- "conversa": foi só um assunto que eles queriam tratar, e trataram ali mesmo."""


def one_lang_prompt(lang):
    name = {"português": "Brazilian Portuguese", "English": "English", "中文": "Simplified Chinese"}.get(lang, lang)
    return (f"The text below is from meeting minutes and mixes languages. Rewrite it entirely in {name}: translate the words that are in "
            "another language and keep the rest, the names, the acronyms and the numbers as they are.")


def translate_prompt(lang):
    name = {"português": "Brazilian Portuguese", "English": "English", "中文": "Simplified Chinese"}.get(lang, lang)
    return f"Translate the text into {name}. Keep people's names, acronyms and numbers as they are. Answer only with the translation."


def title_prompt(lang):
    return f"""Você dá o título da ata de uma reunião em {NAME.get(lang, lang)}. Recebe os assuntos e o resumo.
- titulo: até 12 palavras, com os 2 ou 3 assuntos principais. Não diga que algo foi resolvido ou aprovado. Sem "reunião", "resumo" nem "ações".
"""


def summary_prompt(lang):
    return f"""Você recebe os resumos dos trechos de uma mesma reunião, em ordem, e escreve em {NAME.get(lang, lang)}:
- titulo: até 12 palavras, com os 2 ou 3 assuntos principais. Sem "reunião" nem "resumo".
- resumo: de 4 a 7 frases sobre a reunião inteira, do começo ao fim, com os nomes e os números importantes. Só o que está nos resumos.
"""


def _obj(props):
    return {"type": "object", "properties": props, "required": list(props)}


_STR, _INTS = {"type": "string"}, {"type": "array", "items": {"type": "integer"}}
_ITEM = {"type": "array", "items": _obj({"texto": _STR, "linhas": _INTS})}
LISTS_SCHEMA = _obj({
    "acoes": {"type": "array", "items": _obj({"responsavel": _STR, "tarefa": _STR, "prazo": _STR, "linhas": _INTS})},
    "decisoes": _ITEM, "pendencias": _ITEM, "proximos_passos": _ITEM})
CHECK_SCHEMA = _obj({"linhas": {"type": "array", "items": _obj({"n": {"type": "integer"}, "tarefa": _STR, "prazo": _STR,
                                                             "pendencia": _STR})}})
TOPICS_SCHEMA = _obj({"topicos": {"type": "array", "items": _obj({
    "titulo": _STR, "frases": {"type": "array", "items": _obj({"linhas": _INTS, "texto": _STR})}})}})
TITLE_SCHEMA = _obj({"titulo": _STR})
SUM_SCHEMA = _obj({"resumo": _STR, "titulo": _STR})


GAP_SCHEMA = _obj({"titulo": _STR, "frases": {"type": "array", "maxItems": 3, "items": _obj({"linhas": _INTS, "texto": _STR})}})


def long_topics_schema(most):
    return _obj({"topicos": {"type": "array", "maxItems": most, "items": _obj({
        "titulo": _STR, "frases": {"type": "array", "maxItems": 5, "items": _obj({"linhas": _INTS, "texto": _STR})}})}})


SPEECH_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["promete", "pede", "combina", "descreve", "opina", "conduz"]}})
DEAL = {"promete", "pede", "combina"}
SORT_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["trabalho", "conversa", "vaga"]}})
STATUS_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["certo", "possível", "verificar"]}})
VOW_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["assumiu", "foi pedido", "não"]}})
HOLDER_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["ela", "outra"]}})
SETTLED_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["combinado", "possível", "proposto"]}})
TOPIC_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["mesmo", "outro"]}})
OPEN_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["em aberto", "requisito", "respondida"]}})
TRANS_SCHEMA = _obj({"translation": _STR})
JUDGE_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["dito", "parte", "inventado"]}})
TASK_SCHEMA = _obj({"resposta": {"type": "string", "enum": ["depois", "pronto", "conversa"]}})
TEXT_SCHEMA = _obj({"texto": _STR})
KIND_SCHEMA = _obj({"tipo": {"type": "string", "enum": ["objetivo", "trabalho", "pessoal", "conversa"]}})
REWRITE_SCHEMA = _obj({"frase": _STR, "titulo": _STR})


# --------------------------------------------------------------------------- comparação de textos
def plain(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def accents(text, vocab):
    """O modelo às vezes escreve "aprovacao da protecao": devolve os acentos usando as palavras da própria reunião."""
    table = {}
    for w in re.findall(r"[^\W\d_]{4,}", vocab.lower()):
        table.setdefault(plain(w), set()).add(w)

    def fn(m):
        v = table.get(m[0].lower(), ())
        return m[0] if len(v) != 1 else (lambda w: w.capitalize() if m[0][0].isupper() else w)(next(iter(v)))
    return re.sub(r"[A-Za-z]{4,}", fn, text)


def stems(t):
    """Radicais das palavras (5 letras, sem acento) + números + pares de ideogramas."""
    t = plain(t) if not CJK_RE.search(t) else t
    words = {w[:5] for w in re.findall(r"[^\W\d_]{4,}", t.lower()) if not CJK_RE.search(w)} - STOP
    zh = {t[i:i + 2] for i in range(len(t) - 1) if CJK_RE.match(t[i]) and CJK_RE.match(t[i + 1])}
    return words | zh | set(re.findall(r"\d{2,}", t))


def same(a, b, cut=0.6):
    """Mesmo assunto? Compara os radicais do texto mais curto com os do outro."""
    a, b = sorted((stems(a), stems(b)), key=len)
    hit = sum(any(x == y or (min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x))) for y in b) for x in a)
    return bool(a) and hit >= cut * len(a)


def same_title(a, b):
    """O mesmo tópico, retomado em outro trecho da reunião? "Testes" sozinho não basta para juntar com "Testes de freio"."""
    x, y = sorted((stems(a), stems(b)), key=len)
    return plain(a) == plain(b) or len(x) >= 2 and same(a, b, 0.75) and len(x) >= 0.75 * len(y)


def cap(t):
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    return t[:1].upper() + t[1:]


_ABBR_RE = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Dra|Sr|Sra|St|No|Nº|vs|etc|approx|aprox|fig|pg|p|ex|e\.g|i\.e|Eng|Prof)|\b[A-Z])\.$")


def sentences(t):
    """Separa em frases, sem cortar em "Mr. Zaxt", 98.5 ou "vs. 90%"."""
    out = []
    for x in re.split(r"(?<=[.!?;])\s+|(?<=[。！？；])", re.sub(r"\s+", " ", str(t or "")).strip()):
        if out and _ABBR_RE.search(out[-1]):
            out[-1] += " " + x
        elif x.strip(" ;."):
            out.append(x.strip())
    return out


_SCALE = {"mil": 1000, "k": 1000, "thousand": 1000, "千": 1000, "万": 10000, "milhão": 10 ** 6, "milhões": 10 ** 6, "million": 10 ** 6}
_NUMS = re.compile(r"(?<![A-Za-z\d])(?<![A-Za-z]-)(\d+(?:[.,]\d+)*)\s*(%|％|mil\b|k\b|thousand\b|milh(?:ão|ões)\b|million\b|千(?![米克瓦帕伏赫卡])|万)?", re.IGNORECASE)
_DATES = re.compile(r"\d+月\d*[日号]?|\d{1,2}[日号]|\bdias? \d+(?:(?:,| e| a| ou) \d+)*|\b\d+ de [a-zç]+ro\b|\b\d+ de (?:mar[çc]o|abril|maio|junho|julho|agosto)\b|"
                    r"\b(?:" + "|".join(dates.MONTHS["English"]) + r")\b \d+|\b\d+(?:st|nd|rd|th)\b|\b\d{1,2}[:h]\d{0,2}\b|\d+/\d+(?:/\d+)?",
                    re.IGNORECASE)


def nums(t):
    """Números citados, com a mesma escrita em qualquer idioma: 98,5% = 98.5%, 5 mil = 5000 = 5.000. Datas não contam."""
    out = set()
    for m in _NUMS.finditer(_DATES.sub(" ", t)):
        n, unit = m[1], (m[2] or "").lower()
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", n) and unit not in ("%", "％"):
            n = re.sub(r"[.,]", "", n)
        try:
            v = float(n.replace(",", ".")) * _SCALE.get(unit, 1)
        except ValueError:
            continue
        out.add(f"{v:g}" + ("%" if unit in ("%", "％") else ""))
    return out


_TENS = {"vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90, "cem": 100,
         "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_UNITS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
          "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TENS_RE = re.compile(rf"\b({'|'.join(_TENS)})\b(?:(?: e |[ -])({'|'.join(_UNITS)})\b)?", re.IGNORECASE)
_HALF_RE = re.compile(rf"\b(\d+|{'|'.join(_UNITS)})\b(?: \w+)? (?:e mei[oa]|and a half)\b", re.IGNORECASE)


_LOOSE_RE = re.compile(rf"(?<!\w)(?:(?:{'|'.join(_TENS)})(?: e |[ -]))?({'|'.join(_UNITS)})\b", re.IGNORECASE)


def loose(t):
    """Unidades soltas, por extenso ou em algarismo ("eight days" -> 8). O 8 de "twenty eight" não conta."""
    out = {str(_UNITS[m[1].lower()]) for m in _LOOSE_RE.finditer(t) if not m[0].lower().startswith(tuple(_TENS))}
    return out | set(re.findall(r"(?<![\d.,])\d(?![\d.,%])", _DATES.sub(" ", t)))


def spelled(t):
    """Números ditos por extenso: "trinta quilopascal" -> 30; "um metro e meio" -> 1.5."""
    out = {str(_TENS[m[1].lower()] + (_UNITS[m[2].lower()] if m[2] else 0)) for m in _TENS_RE.finditer(t)}
    out |= {str(_TENS[m[1].lower()]) for m in _TENS_RE.finditer(t)}
    return out | {f"{(int(m[1]) if m[1].isdigit() else _UNITS[m[1].lower()]) + 0.5:g}" for m in _HALF_RE.finditer(t)}


ACR_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,}[A-Z0-9]*(?:-\d+)?(?![A-Za-z0-9])")
NOT_ACR = {"OK", "AM", "PM", "TV"}
# "ficou em 82% abaixo da meta de 90%" se lê como 82 pontos abaixo
TARGET_RE = re.compile(r"(\d%) (?=(?:abaixo|acima|below|above|under|over) (?:d[aoe]s?|the|its|their|a|o)\b[^.,;]{0,20}\d)")
CAUSE_RE = re.compile(r"\s*,?\s+(?:devido a|por causa d|due to|because|causando|causing|leading to|levando a).*$|[，,]?(?:由于|导致).*$", re.IGNORECASE)
# "…e enfatizou esse ponto": rabicho que a LLM põe e ninguém disse
FILLER_RE = re.compile(
    r",? e (?:também )?(?:enfatiz|reforç|destac|ressalt|salient|reiter)\w* (?:(?:ess|est)[ea] (?:ponto|fato|quest[aã]o)|isso|(?:a|sua) importância(?: disso| desse ponto)?)(?=\s*[.;,]|\s*$)"
    r"|,? and (?:also )?(?:emphasi[sz]|stress|highlight|reiterat|reinforc)\w* (?:(?:this|that) (?:point|fact|matter)|this|its importance)(?=\s*[.;,]|\s*$)"
    r"|[，,]?(?:并且?|且|同时)?(?:再次)?强调了?(?:这一点|此点|这一观点|这一问题|其?重要性)(?=[。；，]|\s*$)", re.IGNORECASE)
GOAL_RE = re.compile(  # título de tópico que já trata do objetivo da reunião (e não de "objetivo de produção")
    r"^(?:objetivos?|propósito|finalidade|purpose|goals?|objectives?)$|(?:objetivo|propósito|finalidade)s? (?:d[aeo]s?|para) (?:a )?(?:reuni|encontro|conversa|chamada)"
    r"|(?:meeting|call|session)(?:'s)? (?:purpose|goal|aim|objective)|(?:purpose|goal|aim|objective)s? (?:of|for) (?:the |this )?(?:meeting|call|session)"
    r"|(?:会议|本次会|会).{0,3}(?:目的|目标)|^目的", re.IGNORECASE)
FUTURE_RE = re.compile(r"\b(?:vai|vão|will|irá)\b|\b[a-zà-ÿ]{3,}r(?:á|ão)\b|将|会", re.IGNORECASE)
RESOLVED_RE = re.compile(r"\b(?:resolv|solucion|corrigid|fixed|resolution|solved)|解决", re.IGNORECASE)
EN_PAST = {"send": "sent", "make": "made", "run": "ran", "get": "got", "take": "took", "write": "wrote", "do": "did", "bring": "brought",
           "give": "gave", "buy": "bought", "find": "found", "set": "set", "put": "put", "speak": "spoke", "hold": "held", "keep": "kept"}


def done_form(verb, lang):
    """Verbo no infinitivo -> como sairia se já tivesse sido feito: abrir -> abriu, open -> opened."""
    v = verb.lower()
    if lang == "português" and re.fullmatch(r"[a-zà-ÿ]+[aei]r", v):
        return v[:-2] + {"a": "ou", "e": "eu", "i": "iu"}[v[-2]]
    if lang == "English" and re.fullmatch(r"[a-z]{2,}", v):
        return EN_PAST.get(v) or (v + "d" if v.endswith("e") else v[:-1] + "ied" if re.search(r"[^aeiou]y$", v) else v + "ed")
    return None


# --------------------------------------------------------------------------- etapas
class Minutes:
    def __init__(self, cfg, lang, status):
        self.cfg, self.lang, self.status = cfg, lang, status
        self.L = LABELS.get(lang, LABELS["português"])
        self.end = "\n" + IN_LANG.get(lang, IN_LANG["português"])
        self.undef = {v.lower() for l in LABELS.values() for v in (l["nd"], l["ni"])} | {"", "?", "-", "n/a", "none"}

    def ask(self, system, user, schema, lang=True):
        end = self.end if lang else ""
        return core.llm_object(self.cfg, system + end, user + ("\n" + end if end else ""), schema)

    def val(self, v):
        v = re.sub(r"\s+", " ", str(v or "")).strip()
        return self.L["nd"] if v.lower().rstrip(".") in self.undef else v

    def lists(self, rows, first):
        """rows: [(quem, fala)]; first: número da primeira linha na reunião inteira."""
        last = first + len(rows) - 1
        num = "\n".join(f"{i}. [{w}] {t}" for i, (w, t) in enumerate(rows, first))
        names = list(dict.fromkeys(w for w, _ in rows))
        acts, items = self.parse_lists(self.ask(lists_prompt(self.lang, self.L["nd"]), "TRANSCRIÇÃO\n" + num, LISTS_SCHEMA),
                                       rows, first, set(range(first, last + 1)))
        self.check(rows, first, num, names, acts, items["pendencias"])
        acts = self.sift(rows, first, num, acts)
        items["pendencias"] = [x for x in items["pendencias"] if not self.solved(x[1], rows, first)]
        return num, acts, items

    def parse_lists(self, d, rows, first, valid):
        """valid: números das linhas que o modelo recebeu."""
        ref = lambda x: [i for i in x.get("linhas") or [] if i in valid]
        acts = []
        for x in d.get("acoes") or []:
            if cap(x.get("tarefa")):
                acts.append({"responsavel": self.val(x.get("responsavel")), "tarefa": cap(x["tarefa"]),
                             "prazo": self.due(x.get("prazo"), ref(x), rows, first), "linhas": ref(x)})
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
        return acts, items

    def sift(self, rows, first, num, acts):
        """Tira da lista o que não é tarefa ("precisamos discutir os valores", "a logística está alinhada"). Só pergunta do que
        não tem prazo nem um "eu faço" na linha. "Vamos trocar" continua sem dono: pode ser o lado de quem falou ou todos, e o
        modelo não sabe dizer qual."""
        nd, out = self.L["nd"], []
        for a in acts:
            said = [rows[i - first] for i in a["linhas"]]
            if a["prazo"] == nd and said and not any(COMMIT_RE.search(t) for _, t in said):
                self.status(self.tag("conferindo tarefas"))
                v = self.ask(task_prompt(num), "TAREFA: " + a["tarefa"], TASK_SCHEMA, lang=False).get("resposta")
                if v == "pronto" or (v == "conversa" and TALK_RE.match(a["tarefa"]) and not WITH_RE.search(a["tarefa"])):
                    log.info("Ação tirada (%s): %s | %s", v, a["responsavel"], a["tarefa"])
                    continue
                if all(self.speech(rows, i - first) == "descreve" for i in a["linhas"]):
                    log.info("Ação tirada (requisito explicado): %s | %s", a["responsavel"], a["tarefa"])
                    continue
            out.append(a)
        return out

    def speech(self, rows, k):
        """O que a pessoa faz na fala k: promete, pede, combina, descreve, opina ou conduz."""
        who, t = rows[k]
        before = f"ANTES\n[{rows[k - 1][0]}] {rows[k - 1][1]}\n\n" if k else ""
        try:
            return self.ask(speech_prompt(), f"{before}FALA\n[{who}] {t}", SPEECH_SCHEMA, lang=False).get("resposta")
        except core.BadAnswer:
            return "opina"

    @staticmethod
    def solved(lines, rows, first):
        """A pendência foi respondida logo em seguida, com uma oferta de outra pessoa?"""
        if not lines or any(OPEN_RE.search(rows[i - first][1]) or DEFER_RE.search(rows[i - first][1]) for i in lines):
            return False
        i = max(lines)
        if i - first + 1 >= len(rows):
            return False
        who, nxt = rows[i - first + 1]
        done = who != rows[i - first][0] and bool(OFFER_RE.search(nxt)) and not OPEN_RE.search(nxt) and not DEFER_RE.search(nxt)
        if done:
            log.info("Pendência respondida na própria reunião, linhas %s", lines)
        return done

    def due(self, text, lines, rows, first):
        """Prazo só com dia que foi dito: "amanhã (segunda-feira)" perde o parêntese inventado, "até quinta" volta a ser sexta.
        Condição ("depois do NDA assinado") só se a fala tem uma."""
        text, raw = self.val(text), " ".join(t for _, t in rows)
        if text == self.L["nd"]:
            return text
        if COND_RE.search(text) and not re.search(r"\d", text) and not dates.weekdays(text):
            if lines and any(COND_RE.search(rows[i - first][1]) for i in lines):
                return text
            log.info("Prazo que ninguém disse: %s", text)
            return self.L["nd"]
        said = set().union(*(dates.weekdays(rows[i - first][1]) for i in lines)) if lines else dates.weekdays(raw)
        extra = lambda t: dates.weekdays(t) - said
        if extra(text):
            text = re.sub(r"\s*[(（][^()（）]*[)）]", lambda m: "" if extra(m[0]) else m[0], text).strip() or text
        odd = extra(text)
        if odd and len(said) == 1 and len(odd) == 1:
            text = dates.swap_weekday(text, odd.pop(), next(iter(said)), self.lang)
        elif odd - dates.weekdays(raw):
            log.info("Prazo que ninguém disse: %s", text)
            return self.L["nd"]
        if set(re.findall(r"\d+", text)) - set(re.findall(r"\d+", raw)):
            log.info("Prazo que ninguém disse: %s", text)
            return self.L["nd"]
        return text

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
                self.add(acts, {"responsavel": owner, "tarefa": task, "prazo": self.due(x.get("prazo"), [n], rows, first), "linhas": [n]})

    def add(self, acts, new, quiet=False, cut=0.6):
        """Junta à lista; se já existe, só completa dono e prazo que faltavam."""
        nd = self.L["nd"]
        for a in acts:
            if same(a["tarefa"], new["tarefa"], cut) and (nd in (a["responsavel"], new["responsavel"])
                                                     or a["responsavel"] == new["responsavel"]):
                for k in ("responsavel", "prazo"):
                    if a[k] == nd:
                        a[k] = new[k]
                a["linhas"] = sorted(set(a["linhas"] + new["linhas"]))
                return
        if not quiet:
            log.info("Ação incluída: %s | %s | %s", new["responsavel"], new["tarefa"], new["prazo"])
        acts.append(new)

    # ------------------------------------------------------------------ tópicos
    def local(self, t):
        """Sigla como deve sair neste idioma (CLP vira PLC na ata em inglês)."""
        t = core.localize_words(str(t or ""), self.lang)
        return re.sub(r"(?<![A-Za-z0-9])PLC(?=s?(?![A-Za-z0-9]))", "CLP", t) if self.clp else t

    def facts(self, text):
        """O que a ata não pode perder nem trocar: siglas, nomes do glossário e números."""
        text = self.local(re.sub(r"\([^)]*\)", "", text))
        terms = {t for t in self.terms if re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", text)}
        acr = {a for a in ACR_RE.findall(text) if a not in NOT_ACR and a not in self.names}
        acr = {a for a in acr if not any(a != t and a in re.split(r"[\s-]", t) for t in terms)}
        return terms | acr, {n for n in nums(text) if len(re.sub(r"\D", "", n)) >= 2 or "%" in n}

    def written(self, f):
        """98.5% -> 98,5% em português; milhar como foi dito."""
        f = self.shown.get(f, f)
        return re.sub(r"(?<=\d)\.(?=\d{1,2}(?!\d))", ",", f) if self.lang == "português" else f

    def judge(self, system, text):
        return self.ask(system, "FRASE: " + text, JUDGE_SCHEMA, lang=False).get("resposta")

    def tidy(self, text, acts):
        """Consertos que não precisam da LLM: valor x meta e ação futura escrita como já feita."""
        text = FILLER_RE.sub("", TARGET_RE.sub(r"\1, ", cap(self.local(text))))
        if self.lang == "português":  # "nos últimos duas semanas"
            text = re.sub(r"\b([nd]|pel)?os últimos (\w+) (semanas|horas)\b",
                          lambda m: f"{m[1] or ''}as últimas {'duas' if m[2] == 'dois' else m[2]} {m[3]}", text)
        for a in acts:
            m = re.match(r"[^\W\d_]+", a["tarefa"])
            past = m and done_form(m[0], self.lang)
            if past and a["responsavel"] != self.L["nd"]:
                will = {"português": "vai", "English": "will"}[self.lang]
                text = re.sub(rf"(?<!\w)({re.escape(a['responsavel'])}) (?:já |has |already )*{past}\b", rf"\1 {will} {m[0].lower()}", text)
        return text

    def wrong(self, text, lines, rows, first, acts, strict=False):
        """O que a frase diz que não bate com a transcrição, conferido por regra. '' se está tudo certo.
        strict: quem "vai fazer" precisa ter assumido nessas linhas, não só em algum ponto da reunião."""
        raw = " ".join(t for _, t in rows)
        digits = set(re.findall(r"\d+", _DATES.sub(" ", raw)))
        extra = {n for n in nums(text) - nums(raw) - spelled(raw) if len(n) > 1 and n not in digits
                 and not (re.fullmatch(r"(?:19|20)\d\d", n) and n[2:] in digits)}  # "desde 77" = desde 1977
        if extra:
            return f"número {', '.join(extra)}"
        # "twenty eight days" virou "eight days": a dezena caiu
        cut = {u for u in loose(text) - loose(raw) if u != "1" and any(len(n) == 2 and n.endswith(u) for n in digits | spelled(raw))}
        if cut:
            return f"dezena {', '.join(cut)}"
        near = " ".join(rows[i - first][1] for k in lines for i in (k - 1, k, k + 1) if first <= i < first + len(rows))
        near += " ".join(a["prazo"] for a in acts if set(a["linhas"]) & set(lines))
        if lines and dates.weekdays(text) - dates.weekdays(near):
            return "dia da semana"
        if lines and dates.spans(text) - dates.spans(near):
            return "período"
        # "Ana vai…" sem a Ana ter assumido nada
        for who in self.names:
            if re.search(rf"(?<!\w){re.escape(who)}(?:(?: (?:will|vai|irá|is going to) (?!be\b|ser\b)| \w+rá\b)|(?:将|会))", text) and \
                    not any(a["responsavel"] == who and (not strict or set(a["linhas"]) & set(lines)) for a in acts):
                return f"{who} não assumiu nada"
        return ""

    def one_lang(self, text):
        """Frase que misturou idiomas é reescrita num só."""
        if not text or not mixed(text, self.lang, self.names):
            return text
        new, ok = "", False
        # frase inteira no outro idioma: com a chave "texto" ele só copia; com "translation", traduz
        for system, schema, key in ((one_lang_prompt(self.lang), TEXT_SCHEMA, "texto"), (translate_prompt(self.lang), TRANS_SCHEMA, "translation")):
            try:
                new = cap(self.ask(system, text, schema, lang=False).get(key))
            except core.BadAnswer:
                continue
            ok = new and not mixed(new, self.lang, self.names) and nums(new) == nums(text)
            if ok:
                break
        log.info("Ata: idioma misturado %s: %s%s", "corrigido" if ok else "não corrigido", text, f" -> {new}" if ok else "")
        return new if ok else text

    def rewrite(self, system, lines, rows, first, need="", current=""):
        """Escreve a frase de novo só com as linhas dela, sem mostrar a versão errada (senão ele a copia).
        Com `current`, só encaixa na frase atual a sigla que faltou."""
        ask = f"LINHAS: {', '.join(map(str, lines))}\n" + "\n".join(
            f"{i}. [{rows[i - first][0]}] {rows[i - first][1]}" for i in lines)
        if current:
            ask += (f"\nFRASE ATUAL: {current}\nFaltou citar, escrito assim: {need}. Reescreva a frase atual inteira, sem tirar "
                    "nada dela, só encaixando o que faltou.")
        elif need:
            ask += f"\nA frase precisa conter, escrito assim: {need}."
        d = self.ask(system, ask + "\nEm frase, a frase. Em titulo, o assunto em poucas palavras.", REWRITE_SCHEMA)
        return cap(d.get("frase")), cap(d.get("titulo"))

    def topics(self, rows, first, num, acts, items, gloss):
        last = first + len(rows) - 1
        where = {}  # sigla ou número -> linhas em que aparece
        for i, (_, t) in enumerate(rows, first):
            loc = self.local(t)
            for f in sorted(set().union(*self.facts(t)), key=lambda f: (loc.find(f.rstrip("%")), f)):
                where.setdefault(f, []).append(i)
                if re.match(r"\d", f) and f not in self.shown:  # como foi escrito na transcrição: 8.500, 5 mil
                    self.shown[f] = next((m[0].strip() for m in _NUMS.finditer(loc) if f in nums(m[0])), f)
        listed = self.show(acts, items)
        must = [f for f in where if f not in set().union(*self.facts(listed))]
        d = self.ask(topics_prompt(self.lang, gloss, ", ".join(self.written(f) for f in list(where)[:16])), f"TRANSCRIÇÃO\n{num}\n\n{listed}", TOPICS_SCHEMA)
        out = self.parse_topics(d, first, last, acts)
        self.verify(out, rows, first, num, acts)
        self.complete(out, rows, first, num, acts, items, where, must)
        return self.polish(out)

    def parse_topics(self, d, first, last, acts):
        out = []
        for t in d.get("topicos") or []:
            parts = []
            for f in t.get("frases") or []:
                ls = sorted({i for i in f.get("linhas") or [] if isinstance(i, int) and first <= i <= last})
                if cap(f.get("texto")):
                    parts.append([[self.tidy(s, acts) for s in sentences(f["texto"])], ls])
            if parts:
                # causa no título quase sempre é ligação que ninguém fez ("KPI abaixo da meta devido a…")
                out.append({"titulo": CAUSE_RE.sub("", cap(self.local(t.get("titulo")))), "frases": parts})
        return out

    def polish(self, out):
        # a mesma coisa contada duas vezes: fica a primeira
        seen = []
        for t in out:
            for part in t["frases"]:
                keep = []
                for s in part[0]:
                    f, ls = set().union(*self.facts(s)), set(part[1])
                    if not any(same(s, o, 0.6 if ls & k else 0.85) and f <= g for o, g, k in seen):
                        keep.append(s)
                        seen.append((s, f, ls))
                part[0] = keep
        for t in out:
            t["titulo"] = self.one_lang(t["titulo"])
            for part in t["frases"]:
                part[0] = [self.one_lang(s) for s in part[0]]
        dot = (".", "。")[self.lang == "中文"]
        for t in out:
            t["frases"] = [(cap(re.sub(r"[;；]$", "", s) + ("" if re.search(r"[.!?。！？]$", s) else dot)), p[1]) for p in t["frases"] for s in p[0]]
        return [t for t in out if t["frases"]]

    def verify(self, out, rows, first, num, acts):
        """Tira o que ninguém disse e reescreve o que foi dito só em parte."""
        jsys, wsys = judge_prompt(num), rewrite_prompt(self.lang, num)
        told = lambda t: set().union(*self.facts(t))
        redo, n, tot = [], 0, sum(len(p[0]) for t in out for p in t["frases"])
        for t in out:
            for part in t["frases"]:
                keep, half = [], 0
                for s in part[0]:
                    n += 1
                    self.status(self.tag(f"conferindo frase {n} de {tot}"))
                    v, err = self.judge(jsys, s), self.wrong(s, part[1], rows, first, acts)
                    if v == "inventado" or (not part[1] and v != "dito"):
                        log.info("Ata: tirada a frase que ninguém disse: %s", s)
                        continue
                    if v == "parte" or err:
                        log.info("Ata: frase a conferir (%s): %s", err or "dita em parte", s)
                        half += 1
                    keep.append(s)
                part[0] = keep
                if half and part[1]:
                    redo.append((part, half))
        every = [i for t in out for p in t["frases"] if p[0] for i in p[1]]
        for part, _ in redo:  # linhas que outra frase já conta ficam com ela
            own = [i for i in part[1] if every.count(i) == 1]
            if not own:
                rest = " ".join(s for t in out for p in t["frases"] if p is not part for s in p[0])
                if told(" ".join(part[0])) <= told(rest):
                    log.info("Ata: tirada a frase duvidosa e repetida: %s", " ".join(part[0]))
                    part[0] = []
                    for i in part[1]:
                        every.remove(i)
            part[1] = own or part[1]
        redo = [(p, h) for p, h in redo if p[0]]
        # primeiro reescreve todas, depois confere: trocar de tarefa a cada frase faz a LLM reler a reunião
        new = [[s for k in range(0, len(p[1]), 3)
                for s in sentences(self.tidy(self.rewrite(wsys, p[1][k:k + 3], rows, first)[0], acts))] for p, _ in redo]
        for (part, half), fresh in zip(redo, new):
            old, joined = " ".join(part[0]), " ".join(fresh)
            bad = self.wrong(old, part[1], rows, first, acts)
            if fresh and not self.wrong(joined, part[1], rows, first, acts) and (bad or told(old) <= told(joined)):
                says = [self.judge(jsys, s) for s in fresh]
                n = says.count("parte")
                if "inventado" not in says and (bad or n / len(fresh) < half / len(part[0]) or (n <= half and told(joined) > told(old))):
                    part[0] = fresh
                    log.info("Ata: reescrita: %s", joined)
                    continue
            if bad:
                part[0] = [x for x in (self.mend(s, part[1], rows, first, acts) for s in part[0]) if x]

    def mend(self, s, lines, rows, first, acts):
        """Última tentativa, por regra: troca o dia da semana pelo único que foi dito; número errado derruba a frase."""
        err = self.wrong(s, lines, rows, first, acts)
        if err.startswith("dezena"):  # "eight days" de "twenty eight days": volta o 28, se só um número das falas termina assim
            raw = " ".join(rows[i - first][1] for i in lines if first <= i < first + len(rows))
            for u in err[7:].split(", "):
                full = {n for n in spelled(raw) | set(re.findall(r"\d+", raw)) if len(n) == 2 and n.endswith(u)}
                word = [w for w, v in _UNITS.items() if str(v) == u]
                if len(full) == 1:
                    s = re.sub(rf"(?<![\w.,]){'|'.join([u, *word])}(?![\w.,%])", full.pop(), s, count=1, flags=re.IGNORECASE)
            fixed = s if not self.wrong(s, lines, rows, first, acts) else ""
            log.info("Ata: %s: %s", "dezena que faltava posta de volta" if fixed else "tirada a frase com a dezena errada", s)
            return fixed
        if err == "dia da semana":
            said = set().union(*(dates.weekdays(rows[i - first][1]) for i in lines))
            odd = dates.weekdays(s) - said
            if len(said) == 1 and len(odd) == 1:
                return dates.swap_weekday(s, odd.pop(), said.pop(), self.lang)
        if err == "período":
            said = set().union(*(dates.spans(rows[i - first][1]) for i in lines))
            odd = dates.spans(s) - said
            if len(said) == 1 and len(odd) == 1:
                return self.tidy(dates.swap_span(s, odd.pop(), said.pop(), self.lang), acts)
        if err:
            log.info("Ata: tirada a frase com %s: %s", err, s)
        return "" if err else s

    def complete(self, out, rows, first, num, acts, items, where, must):
        """Assunto das listas, sigla ou número que ficou fora dos tópicos."""
        wsys, jsys = rewrite_prompt(self.lang, num), judge_prompt(num)
        text = lambda: " ".join(s for t in out for p in t["frases"] for s in p[0])
        ok = lambda s, ls, accept=("dito",): s and not self.wrong(s, ls, rows, first, acts, True) and self.judge(jsys, s) in accept

        def insert(s, title, ls):
            near = [(min(abs(i - k) for p in t["frases"] for i in p[1] for k in ls), n) for n, t in enumerate(out)
                    if any(p[1] for p in t["frases"])]
            dist, n = min(near, default=(99, 0))
            if dist <= 2:
                fr = out[n]["frases"]
                at = next((k for k, p in enumerate(fr) if p[1] and p[1][0] > ls[0]), len(fr))
                fr.insert(at, [[s], ls])
            else:
                at = next((k for k, t in enumerate(out) if any(p[1] and p[1][0] > ls[0] for p in t["frases"])), len(out))
                out.insert(at, {"titulo": title or s[:60], "frases": [[[s], ls]]})
        def covered(ls, task=""):
            near = [s for t in out for p in t["frases"] if set(p[1]) & set(ls) for s in p[0]]
            return bool(near) and same(task, " ".join(near), 0.5)
        def near(ls, last=False):
            """Um trecho só da conversa. Com linhas distantes, a frase saía juntando dois assuntos."""
            runs = []
            for i in sorted(ls):
                if runs and i - runs[-1][-1] <= 2:
                    runs[-1].append(i)
                else:
                    runs.append([i])
            return (runs[-1] if last else runs[0])[:3] if runs else []
        for ls, task in [(near(a["linhas"]), a["tarefa"]) for a in acts] + \
                [(near(x[1], k == "decisoes"), x[0]) for k in ("decisoes", "pendencias") for x in items[k]]:
            if ls and not covered(ls, task):
                s, title = self.rewrite(wsys, ls, rows, first)
                s = self.tidy(s, acts)
                if ok(s, ls):
                    log.info("Ata: assunto incluído: %s", s)
                    insert(s, title, ls)
        told = lambda t: set().union(*self.facts(t))
        for k in sorted({where[f][0] for f in must}):
            need = [f for f in must if where[f][0] == k and f not in told(text())]
            if not need:
                continue
            say = ", ".join(map(self.written, need))
            holder = next((p for t in out for p in t["frases"] if p[0] and k in p[1]), None)
            if holder and not any(re.match(r"\d", f) for f in need):  # só a sigla: encaixa na frase que já conta essa linha
                old = " ".join(holder[0])
                s = self.tidy(self.rewrite(wsys, holder[1][:4], rows, first, say, old)[0], acts)
                if told(s) >= told(old) | set(need) and ok(s, holder[1], ("dito", "parte")):
                    holder[0] = sentences(s)
                else:
                    holder[0][-1] = re.sub(r"([.;。]?)$", lambda m: ("（%s）" if self.lang == "中文" else " (%s)") % say + m[1],
                                           holder[0][-1], count=1)
                log.info("Ata: incluído %s: %s", say, " ".join(holder[0]))
                continue
            s, title = self.rewrite(wsys, [k], rows, first, say)
            s = self.tidy(s, acts)
            if told(s) & set(need) and ok(s, [k], ("dito", "parte")):
                log.info("Ata: incluído %s: %s", say, s)
                insert(s, title, [k])
        # fala que nenhuma frase conta: entra se trouxer assunto (conversa fiada e cumprimento, não)
        seen = {i for t in out for p in t["frases"] if p[0] for i in p[1]}
        seen |= {i for a in acts for i in a["linhas"]} | {i for v in items.values() for x in v for i in x[1]}
        groups = []
        for i, (who, t) in enumerate(rows, first):
            size = max(len(CJK_RE.findall(t)), len(t.split()))
            if i in seen or size < 5 or re.search(r"[?？]\s*$", t):
                continue
            self.status(self.tag("procurando assunto que ficou de fora"))
            kind = self.ask(kind_prompt(num), f"{i}. [{who}] {t}", KIND_SCHEMA, lang=False).get("tipo")
            if kind not in ("objetivo", "trabalho"):
                continue
            if kind == "objetivo" and i > max(6, 0.15 * self.total):
                kind = "trabalho"  # no fim da reunião ninguém mais diz para que ela serve
            g = groups[-1] if groups else None
            if g and g[0] == kind and g[1][-1] == i - 1 and len(g[1]) < 3:
                g[1].append(i)
            else:
                groups.append((kind, [i]))
        for kind, ls in groups:
            s, title = self.rewrite(wsys, ls, rows, first)
            s = self.tidy(s, acts)
            if not ok(s, ls) or same(s, text(), 0.85):
                continue
            log.info("Ata: fala incluída (%s): %s", kind, s)
            if kind == "trabalho":
                insert(s, title, ls)
                continue
            t = next((t for t in out if t.get("goal") or GOAL_RE.search(t["titulo"])), None)  # já há um tópico sobre isso
            if t:
                out.remove(t)
                at = next((k for k, p in enumerate(t["frases"]) if p[1] and p[1][0] > ls[0]), len(t["frases"]))
                t["frases"].insert(at, [[s], ls])
            else:
                t = {"titulo": GOAL.get(self.lang, GOAL["português"]), "frases": [[[s], ls]]}
            out.insert(0, {**t, "goal": True})

    # ------------------------------------------------------------------ resumo
    def summary(self, topics, acts, items):
        """O resumo são as frases mais importantes dos tópicos, já checadas. Escrito de novo pela LLM pequena, ele juntava
        assuntos ("o timeout reduziu o KPI para 82%") e nem a checagem frase a frase pegava."""
        def about(kind, s, ls):  # a frase é sobre uma decisão (ou pendência) da lista?
            return any(set(x) & set(ls) and (len(ls) <= 2 or same(t, s, 0.5)) for t, x in items[kind])
        rank, total = [], 0
        for n, t in enumerate(topics):
            for k, (s, ls) in enumerate(t["frases"]):
                total += 1
                score = 4 * (k == 0 and bool(t.get("goal"))) + (k == 0) + 2 * ("%" in s) + bool(nums(s)) + 2 * bool(PROBLEM_RE.search(s))
                dec = about("decisoes", s, ls)
                score += 4 * dec + 2 * bool(about("pendencias", s, ls) or OPEN_RE.search(s))
                # tarefa de alguém já está na tabela de ações
                score -= (len(s) > 260) + 2 * (not dec and bool(FUTURE_RE.search(s)) and any(same(a["tarefa"], s, 0.4) for a in acts))
                rank.append((-score, n, k, s, 3 if dec or len(topics) <= 3 else 2))
        room, picked, per = min(8, max(3, round(total * 0.5))), [], {}
        for score, n, k, s, most in sorted(rank):
            if len(picked) < room and per.get(n, 0) < most:
                per[n] = per.get(n, 0) + 1
                picked.append((n, k, s))
        text = ("" if self.lang == "中文" else " ").join(s for _, _, s in sorted(picked))
        heads = [t["titulo"] for t in topics if not GOAL_RE.search(t["titulo"])] or [t["titulo"] for t in topics]
        src = "ASSUNTOS\n" + "\n".join(f"- {t}" for t in heads[:25]) + "\n\nRESUMO\n" + text
        try:
            title = cap(self.ask(title_prompt(self.lang), src, TITLE_SCHEMA).get("titulo")).rstrip(".") if topics else ""
        except core.BadAnswer:
            title = ""
        if not title or (RESOLVED_RE.search(title) and not RESOLVED_RE.search(text)):
            title = topics[0]["titulo"] if topics else ""
        return title, text

    # ------------------------------------------------------------------ reunião longa
    def long(self, rows, chunks, gl, tag):
        """Mais de um trecho (uns 10 min de conversa). As listas saem só das falas em que alguém promete, pede ou combina algo,
        a reunião inteira de uma vez; os tópicos, trecho a trecho, com um limite por trecho para a ata não virar transcrição."""
        self.tag = lambda msg: f"Ata: {msg}…"
        kinds, size = {}, lambda t: max(len(CJK_RE.findall(t)), len(t.split()))
        for k, (_, t) in enumerate(rows):
            if k % 5 == 0:
                self.status(self.tag(f"lendo a fala {k + 1} de {len(rows)}"))
            short_vow = size(t) <= 6 and SELF_RE.search(t) and not re.search(r"[?？]\s*$", t)  # "I can check it."
            kinds[k + 1] = "promete" if short_vow else self.speech(rows, k) if size(t) >= 4 else "conduz"
        log.info("Ata: falas %s", ", ".join(f"{v} {list(kinds.values()).count(v)}" for v in dict.fromkeys(kinds.values())))
        acts = self.duties(rows, kinds)
        pick = set()
        for i, (who, t) in enumerate(rows, 1):
            if kinds[i] in DEAL or (kinds[i] != "conduz" and (OPEN_RE.search(t) or DEFER_RE.search(t))):
                pick |= {i} | ({i - 1} if i > 1 and rows[i - 2][0] != who else set())
                if kinds[i] == "pede" and i < len(rows) and rows[i][0] != who:
                    pick.add(i + 1)  # a resposta ao pedido
        items = {"decisoes": [], "pendencias": [], "proximos_passos": []}
        self.status(self.tag("anotando decisões e pendências"))
        pick, k = sorted(pick), 0
        for ch in core.chunk_lines([f"{i}. [{rows[i - 1][0]}] {rows[i - 1][1]}" for i in pick], self.cfg["chunk_tokens"]):
            part, k = pick[k:k + len(ch)], k + len(ch)
            for it in core.by_parts(part, lambda ls: [self.deals(rows, ls, kinds, acts)]):
                for f, v in it.items():
                    items[f] += [x for x in v if not any(same(x[0], y[0]) for y in items[f])]
        most = 4 if len(chunks) == 2 else 3 if len(chunks) <= 6 else 2
        topics = []
        for i, (first, part) in enumerate(chunks, 1):
            self.tag = lambda msg, i=i: tag(i, msg)

            def read(ls):
                part, first = [r for _, r in ls], ls[0][0]
                self.status(self.tag("escrevendo os tópicos"))
                num = "\n".join(f"{i}. [{w}] {t}" for i, (w, t) in ls)
                d = self.ask(long_topics_prompt(self.lang, gl.for_llm(num), most), "TRANSCRIÇÃO\n" + num, long_topics_schema(most))
                out = self.parse_topics(d, first, first + len(part) - 1, acts)
                self.fill(out, rows, ls, kinds)
                self.trim(out, part, first, num, acts)
                return sorted(self.polish(out), key=lambda t: min((i for _, x in t["frases"] for i in x), default=0))
            for t in core.by_parts(list(enumerate(part, first)), read):
                old = next((o for o in topics if same_title(o["titulo"], t["titulo"])), None)
                if old:  # o assunto voltou mais tarde: continua no mesmo tópico
                    old["frases"] += [x for x in t["frases"] if not any(same(x[0], o[0], 0.85) for o in old["frases"])]
                else:
                    topics.append(t)
        return acts, items, topics

    def fill(self, out, rows, ls, kinds):
        """Pedaço do trecho que nenhum tópico citou: escreve o que falta, no tópico vizinho se for o mesmo assunto, senão num novo."""
        size = lambda i: max(len(CJK_RE.findall(rows[i - 1][1])), len(rows[i - 1][1].split()))
        told, gaps, cur = {i for t in out for p in t["frases"] for i in p[1]}, [], []
        for i in [*(i for i, _ in ls), 0]:
            if i and i not in told and sum(map(size, cur)) < 220:
                cur.append(i)
                continue
            if sum(size(k) for k in cur if size(k) > 3 and kinds.get(k) != "conduz") >= 60:  # abertura e "pode compartilhar a tela?" não são assunto
                gaps.append(cur)
            cur = [i] if i and i not in told else []
        for g in gaps:
            self.status(self.tag("procurando assunto que faltou"))
            try:
                d = self.ask(gap_prompt(self.lang), "TRANSCRIÇÃO\n" + "\n".join(f"{i}. [{rows[i - 1][0]}] {rows[i - 1][1]}" for i in g), GAP_SCHEMA)
                new = self.parse_topics({"topicos": [d]}, g[0], g[-1], [])
                if not new:
                    continue
                for p in new[0]["frases"]:
                    p[1] = p[1] or list(g)
                near = max((t for t in out if any(p[1] and p[1][0] < g[0] for p in t["frases"])),
                           key=lambda t: max(i for p in t["frases"] for i in p[1] if i < g[0]), default=None)
                text = " ".join(s for p in new[0]["frases"] for s in p[0])
                told_in = near and self.ask(same_topic_prompt(), f"TÓPICO: {near['titulo']}\n\nTRECHO NOVO: {new[0]['titulo']}. {text}",
                                            TOPIC_SCHEMA, lang=False).get("resposta") == "mesmo"
            except core.BadAnswer as e:
                log.warning("Ata: pedaço sem resposta (linhas %d a %d): %s", g[0], g[-1], e)
                continue
            log.info("Ata: assunto que faltava (linhas %d a %d, %s): %s", g[0], g[-1], f"em {near['titulo']}" if told_in else "tópico novo", text[:200])
            if told_in:
                near["frases"] += new[0]["frases"]
            else:
                out += new

    def duties(self, rows, kinds):
        """As ações, fala por fala: o que ficou para depois e com quem. Cada uma passa por duas perguntas curtas e por DEAL_RE."""
        nd = self.L["nd"]
        names = [w for w in dict.fromkeys(w for w, _ in rows) if "não identificad" not in w]
        schema = _obj({"tarefa": _STR, "quem": {"type": "string", "enum": [*names, nd]}, "prazo": _STR})
        todo = [i for i, (_, t) in enumerate(rows, 1) if kinds[i] in DEAL or (kinds[i] == "opina" and MUST_RE.search(t))]
        acts = []
        for n, i in enumerate(todo, 1):
            self.status(self.tag(f"anotando ações, fala {n} de {len(todo)}"))
            who, text = rows[i - 1]
            # só a parte da fala em que alguém assume algo; o resto vai no trecho, como contexto
            firm = " ".join(p for p in sentences(text) if DEAL_RE.search(p) and not MAYBE_RE.search(p)) or text
            say = f"[{who}] {firm}"
            before = "\n".join(f"[{w}] {t}" for w, t in rows[max(0, i - 6):i - (firm == text)])
            try:
                d = self.ask(duty_prompt(self.lang, nd), f"PESSOAS: {', '.join(names)}\n\nTRECHO\n{before}\n\nFALA\n{say}", schema)
                task, owner = self.duty(str(d.get("tarefa") or ""), self.val(d.get("quem")), who, say, names)
                if not task:
                    continue
                sort = self.ask(sort_prompt(), "TAREFA: " + task, SORT_SCHEMA, lang=False).get("resposta")
                later = "\n".join(f"[{w}] {t}" for w, t in rows[i:i + 6])
                moved = owner not in (nd, who) and later and self.ask(
                    holder_prompt(), f"PESSOA: {owner}\nTAREFA: {task}\n\nFALAS SEGUINTES\n{later}", HOLDER_SCHEMA, lang=False).get("resposta") == "outra"
                vow = self.ask(vow_prompt(), f"FALA\n{say}\n\nTAREFA: {'' if owner == nd else owner + ' — '}{task}", VOW_SCHEMA, lang=False).get("resposta")
            except core.BadAnswer as e:
                log.warning("Ata: fala %d sem resposta: %s", i, e)
                continue
            why = ("passou para outra pessoa" if moved else "ninguém assumiu" if vow == "não" else sort if sort != "trabalho" and not WITH_RE.search(task)
                   else "só ofereceu" if OFFERED_RE.search(say) else "não é combinado" if not DEAL_RE.search(say) else "")
            if not why and DOC_RE.search(task) and OWN_RE.search(" ".join(t for w, t in rows[i:i + 8] if w != who)):
                why = "o outro lado usa o próprio documento"
            if not why:
                deal = DEAL_RE.search(firm)
                lead = text[:text.find(firm[:20])] if firm != text and firm[:20] in text else ""
                run = []  # falas logo antes, da mesma pessoa, a mais perto primeiro
                for w, t in reversed(rows[max(0, i - 4):i - 1]):
                    if w != who:
                        break
                    run.append(t.strip())
                # "Qual é a estratégia? Vocês vão usar um parceiro…": pergunta sobre o plano do outro lado ("What's the term? We'll check" fica)
                if (WH_RE.search(text) or WH_RE.search(lead)) and re.search(r"\b(?:vocês?|you)\b|你们?|您", deal.group(0) if deal else firm, re.IGNORECASE):
                    why = "pergunta"
                elif HYPO_RE.search(firm[:deal.start()] if deal else firm) or any(HYPO_RE.match(t) for t in run[:3]):
                    why = "hipótese"
                elif VAGUE_RE.search(task) and len(stems(task)) <= 3:
                    why = "vaga"
            # a mesma tarefa, logo depois, com outra pessoa: já tinha dono ("can you send?" "I can send" … "you can send")
            taken = not why and next((a for a in acts if a["responsavel"] not in (owner, nd) and 0 < i - a["linhas"][-1] <= 3
                                      and any(self.twin(x, task) or self.twin(task, x) for x in (a["tarefa"], *a.get("pedido", ())))), None)
            if taken:
                why = f"já ficou com {taken['responsavel']}"
            log.info("Ação %s (%s, linha %d): %s | %s", "tirada" if why else "anotada", why or kinds[i], i, owner, task)
            # pedido sem dono que a pessoa seguinte aceitou: a tarefa é de quem aceitou, do jeito que ela prometeu
            asked = not why and owner == who and kinds[i] == "promete" and i > 1 and rows[i - 2][0] != who and kinds[i - 1] == "pede" and next(
                (a for a in acts if a["responsavel"] == nd and i - 1 in a["linhas"]), None)
            if asked:
                log.info("Ação aceita (linha %d): %s | %s (pedido: %s)", i, owner, task, asked["tarefa"])
                asked.update(responsavel=owner, pedido=[asked["tarefa"]], tarefa=task, linhas=sorted({*asked["linhas"], i}))
                asked["prazo"] = asked["prazo"] if asked["prazo"] != nd else self.due(d.get("prazo"), [i], rows, 1)
                continue
            if not why:
                twin = next((a for a in acts if a["responsavel"] == owner and abs(a["linhas"][0] - i) <= 2 and self.twin(a["tarefa"], task)), None)
                if twin:  # a mesma coisa dita em duas falas seguidas ("vou ver se tem o braço 3D… eu posso verificar")
                    twin["linhas"] = sorted({*twin["linhas"], i})
                    continue
                # pedidos parecidos feitos em falas diferentes ("peço o CNPJ", "peço as referências") são duas tarefas
                self.add(acts, {"responsavel": owner, "tarefa": task, "prazo": self.due(d.get("prazo"), [i], rows, 1), "linhas": [i]}, True, 0.7)
        for a in acts:
            a.pop("pedido", None)
        return acts

    def duty(self, task, owner, who, say, names):
        """Acerta o jeito da tarefa ("Antonio vai falar…" -> "Falar…") e o dono que a própria fala entrega."""
        first = "|".join(re.escape(p) for n in names for p in {n, *n.split()} if len(p) > 3)
        task = re.sub(rf"^(?:(?:{first or '$^'})\s+)*(?:(?:vou|vai|vão|vamos|will|is going to|会|将)\s*|fica(?:rá)? responsável por\s+|is responsible for\s+)", "",
                      re.sub(r"\s+", " ", task).strip(), flags=re.IGNORECASE).rstrip(".。")
        yours = re.search(r"\s+(?:para|pra|to) (?:vocês?|you(?: guys| all)?)\b|(?:给|发给)你们?", task)
        if yours:  # "manda para vocês": quem manda é o lado de quem falou
            owner, task = who, task[:yours.start()] + task[yours.end():]
        if owner == self.L["nd"] and re.search(r"\beu (?:vou|posso|consigo)\b|\ba gente (?:vai|manda|envia|consegue|pode)\b|\b(?:I|we)(?:'ll| will| can)\b|我们?(?:会|来|去|可以)", say, re.IGNORECASE) \
                and not re.search(r"\bvocês? (?:mand|envi|pass|v[aã]|pode|conseg)|\byou (?:will|can|send)\b|你们?(?:发|给|来|可以)", say, re.IGNORECASE) and who in names:
            owner = who
        own = [p for p in owner.split() if len(p) > 2] if owner != self.L["nd"] else []
        if own and re.search(rf"(?:\b(?:with|com|to|para|pra|junto (?:a|à|ao|de))|和|与|给|跟)\s*(?:{'|'.join(map(re.escape, own))})\b", task, re.IGNORECASE):
            owner = self.L["nd"]  # "Calista | confirmar com a Calista": quem faz é outra pessoa
        if task.lower() in self.undef or not (CJK_RE.search(task) or len(stems(task)) > 1):  # "dar" não diz nada
            return "", owner
        return cap(task), owner

    def deals(self, rows, ls, kinds, acts):
        """Decisões, pendências e próximos passos a partir das falas escolhidas (ls), cada um conferido."""
        num = "\n".join(f"{i}. [{rows[i - 1][0]}] {rows[i - 1][1]}" for i in ls)
        # o modelo também lista as ações: é o que evita que ele as ponha nas decisões. Valem as de duties()
        _, items = self.parse_lists(self.ask(deals_prompt(self.lang, self.L["nd"]), "TRANSCRIÇÃO\n" + num, LISTS_SCHEMA), rows, 1, set(ls))
        # com muitas linhas citadas, uma só não prova nada
        proof = lambda x: bool(x) and sum(kinds[i] in DEAL for i in x) >= max(1, len(x) / 3)
        twin = lambda t: any(same(t, a["tarefa"], 0.6 if min(len(stems(t)), len(stems(a["tarefa"]))) > 3 else 0.9) for a in acts)
        told, left, out = judge_prompt(num), open_prompt(num), {}
        for f, v in items.items():
            keep = []
            for t, x in v:
                t, why = re.sub(r"\s*\(?(?:Lines?|Linhas?|行)\s*[:：]?\s*\d+(?:\s*,\s*\d+)*\)?\.?$", "", t), ""
                if twin(t):
                    why = "já é ação"
                elif f == "decisoes" and (STUDY_RE.match(t) or not proof(x)):
                    why = "não é decisão"
                elif f == "decisoes" and not self.agreed(rows, x):
                    why = "ninguém confirmou em voz alta"
                elif f == "decisoes":
                    near = range(max(1, min(x) - 1), min(len(rows), max(x) + 3) + 1) if max(x) - min(x) < 15 else x
                    say = self.ask(settled_prompt(), f"DECISÃO: {t}\n\nTRECHO\n" + "\n".join(f"[{rows[i - 1][0]}] {rows[i - 1][1]}" for i in near),
                                   SETTLED_SCHEMA, lang=False).get("resposta")
                    why = "" if say == "combinado" else say
                elif f == "pendencias":
                    say = self.ask(left, "PENDÊNCIA: " + t, OPEN_SCHEMA, lang=False).get("resposta")
                    why = "" if say == "em aberto" else say
                else:
                    say = self.judge(told, t)
                    why = say if say == "inventado" or (f == "proximos_passos" and say != "dito") else ""
                if why:
                    log.info("Item tirado (%s, %s): %s", f, why, t)
                else:
                    keep.append((t, x))
            out[f] = keep
        return out

    @staticmethod
    def twin(a, b):
        """Mesma tarefa com outras palavras? Conta também "3D", "KPI", "NR-12", que stems() deixa de fora."""
        key = lambda t: stems(t) | {w.lower() for w in re.findall(r"\b(?=\w*(?:\d|[A-Z]{2}))[\w-]{2,}\b", t)}
        x, y = sorted((key(a), key(b)), key=len)
        hit = sum(any(p == q or (min(len(p), len(q)) >= 4 and (p.startswith(q) or q.startswith(p))) for q in y) for p in x)
        return bool(x) and hit >= 0.75 * len(x)

    @staticmethod
    def agreed(rows, x):
        """Alguém fechou o assunto ("fica decidido"), ou outra pessoa aceitou na mesma hora?"""
        if any(DECIDED_RE.search(rows[i - 1][1]) for i in x):
            return True
        who = rows[min(x) - 1][0]
        return any(rows[i - 1][0] != who and AGREE_RE.search(rows[i - 1][1]) for i in {*x, *range(max(x) + 1, min(len(rows), max(x) + 2) + 1)})

    @staticmethod
    def drop_clause(s, bad):
        """Tira só o pedaço entre vírgulas que tem o número errado ("…, com mais de 50 anos de experiência, …")."""
        parts = re.split(r",\s+", s)
        keep = [p for p in parts if not any(re.search(rf"(?<!\d){re.escape(b)}(?!\d)", p) for b in bad)]
        ok = len(parts) > 2 and keep and keep[0] == parts[0] and sum(map(len, keep)) >= 0.5 * len(s)
        return ", ".join(keep).rstrip(".!?") + "." if ok else ""

    def trim(self, out, rows, first, num, acts):
        """Tira o que ninguém disse e a frase com número ou dia errado. Aqui não reescreve: cada frase já junta muitas falas."""
        jsys, n, tot = judge_prompt(num), 0, sum(len(p[0]) for t in out for p in t["frases"])
        for t in out:
            for part in t["frases"]:
                keep, dropped = [], False
                for s in part[0]:
                    n += 1
                    self.status(self.tag(f"conferindo frase {n} de {tot}"))
                    said = " ".join(rows[i - first][1] for i in part[1] if first <= i < first + len(rows))
                    if first_person(s) or self.copied(s, said):
                        log.info("Ata: tirada a frase copiada da fala: %s", s)
                        dropped = True
                        continue
                    if TRANSCRIPT_RE.search(s):  # "…, but the full query is cut off in the transcript"
                        head = re.split(r"[,;]\s+(?:but |mas )?", s)[0]
                        s = "" if TRANSCRIPT_RE.search(head) or head == s else head.rstrip(".") + "."
                        log.info("Ata: tirado o comentário sobre a transcrição%s", f": {s}" if s else " (frase inteira)")
                        if not s:
                            dropped = True
                            continue
                    if dropped or not keep:  # "Instead, …" depois de uma frase que caiu
                        lead = LEAD_RE.match(s)
                        s = cap(s[lead.end():]) if lead else s
                    dropped = False
                    if META_RE.search(s):
                        s = self.unmeta(s)
                        if not s:
                            continue
                    if self.judge(jsys, s) == "inventado":
                        log.info("Ata: tirada a frase que ninguém disse: %s", s)
                        continue
                    err = self.wrong(s, part[1], rows, first, acts)
                    if err.startswith("número"):
                        short = self.drop_clause(s, err[7:].split(", "))
                        if short and not self.wrong(short, part[1], rows, first, acts).startswith(("número", "dia", "período")):
                            log.info("Ata: tirado da frase o %s: %s", err, s)
                            s, err = short, ""
                    s = s if not err or "assumiu" in err else self.mend(s, part[1], rows, first, acts)
                    if s and CONFIRMED_RE.search(s):
                        s = self.hedge(s, "\n".join(f"[{rows[i - first][0]}] {rows[i - first][1]}" for i in part[1] if first <= i < first + len(rows)))
                    if s:
                        keep.append(s)
                part[0] = keep

    @staticmethod
    def copied(s, said):
        """Frase que é a fala colada: com "né", "aí", "cara", "desculpa", ou igual à fala e ainda com cara de fala (pergunta,
        uma marca de conversa). Só igual não basta: em ata em português o modelo repete trechos técnicos da fala com razão."""
        w = lambda t: re.findall(r"\w+", t.lower())
        grams = lambda x: {tuple(x[k:k + 4]) for k in range(len(x) - 3)}
        g, oral = grams(w(s)), len(ORAL_RE.findall(s))
        same = len(g) >= 4 and len(g & grams(w(said))) >= 0.5 * len(g)
        return bool(oral >= 2 or (same and (oral or re.search(r"[?？]", s))))

    def unmeta(self, s):
        """Tira da frase o pedaço que fala da própria reunião ("chegou atrasado e disse que as bancadas…").
        Por regra: o modelo pequeno devolvia a frase igual. Se sobra menos da metade, a frase toda era sobre a reunião."""
        parts = re.split(META_SEP, s)
        keep = [(parts[k - 1] if k else "", p) for k, p in enumerate(parts) if k % 2 == 0 and p and not META_RE.search(p)]
        if len(keep) == (len(parts) + 1) // 2:
            return s
        new = "".join(sep + p for sep, p in keep).strip(" ,") if keep else ""
        if keep and keep[0][1] != parts[0]:  # caiu o começo: volta quem falou ("Albino Leiroz" + "states that…")
            new = re.sub(r"^(?:and|but|e|mas|that|que)\s+", "", keep[0][1].strip()) + "".join(sep + p for sep, p in keep[1:])
            who = next((n for n in sorted(self.names, key=len, reverse=True) if s.startswith(n)), "")
            new = f"{who} {new}" if who and not new.startswith(who) else new
        new = cap(new.rstrip(" ,.;") + "." if new else "")
        if len(new) < 0.5 * len(s):
            new = ""
        log.info("Ata: %s: %s%s", "tirada a parte sobre a reunião" if new else "tirada a frase sobre a reunião", s, f" -> {new}" if new else "")
        return new

    def hedge(self, s, said):
        """"X confirmou" só fica se a fala confirma; senão a frase diz que é possível ou que falta verificar."""
        if not said:
            return s
        try:
            v = self.ask(status_prompt(), f"FALAS\n{said}\n\nFRASE: {s}", STATUS_SCHEMA, lang=False).get("resposta")
            if v in (None, "certo"):
                return s
            new = cap(self.ask(hedge_prompt(self.lang), f"FALAS\n{said}\n\nFRASE: {s}", TEXT_SCHEMA).get("texto")).strip()
        except core.BadAnswer:
            return s
        ok = new and len(CONFIRMED_RE.findall(new)) < len(CONFIRMED_RE.findall(s)) and nums(new) <= nums(s) and len(new) < 1.5 * len(s)
        log.info("Ata: frase dizia confirmado, mas é %s (%s): %s%s", v, "reescrita" if ok else "mantida", s, f" -> {new}" if ok else "")
        return new if ok else s

    def long_summary(self, topics, acts, items):
        """Resumo escrito a partir dos tópicos e listas já conferidos, com cada frase checada contra eles."""
        sep = "" if self.lang == "中文" else " "
        body = lambda most: "\n".join(f"## {t['titulo']}\n" + sep.join(s for s, _ in t["frases"][:most]) for t in topics)
        src = next((b for b in map(body, (99, 3, 2)) if core.est_tokens(b) < 4500), body(1)[:15000]) + "\n\n" + self.show(acts, items, True)
        src = "PESSOAS: " + ", ".join(f"{n} ({self.orgs[n]})" if n in self.orgs else n for n in self.names) + "\n\n" + src
        try:
            d = self.ask(long_summary_prompt(self.lang), src, SUM_SCHEMA)
            says = [(s, self.judge(judge_prompt(src), s)) for s in sentences(self.tidy(d.get("resumo"), acts))]
        except core.BadAnswer as e:
            log.warning("Ata: resumo geral falhou: %s", e)
            return self.summary(topics, acts, items)
        known = nums(src)
        topics_text = "\n".join(s for t in topics for s, _ in t["frases"])
        says = [(self.hedge(s, topics_text) if CONFIRMED_RE.search(s) else s, v) for s, v in says]
        good = [s for s, v in says if v != "inventado" and not {n for n in nums(s) - known if len(n) > 1}
                and (items["decisoes"] or not DECIDE_RE.search(s))]  # "Key decisions include…" sem decisão nenhuma
        for s, v in says:
            if s not in good:
                log.info("Ata: tirada do resumo: %s", s)
        title = cap(d.get("titulo")).rstrip(".。")
        if len(good) < 2:
            return self.summary(topics, acts, items)
        return title or topics[0]["titulo"], sep.join(self.one_lang(s) for s in good)

    def show(self, acts, items, empty=False):
        none = ["(nenhuma)"] if empty else []
        out = ["AÇÕES (ainda vão ser feitas)"] + [f"- {a['responsavel']} | {a['tarefa']} | {a['prazo']}" for a in acts]
        out += ["DECISÕES"] + ([f"- {t}" for t, _ in items["decisoes"]] or none)
        out += ["PENDÊNCIAS"] + ([f"- {t}" for t, _ in items["pendencias"]] or none)
        return "\n".join(out)

    def run(self, lines):
        rows, self.orgs = [], {}
        for who, text in (m.groups() for m in map(LINE_RE.match, lines) if m):
            name, _, org = who.partition(" - ")  # "Laís Tanaka - BYD", de transcrição importada
            if org:
                self.orgs[name] = org
            rows.append((name, text))
        chunks, first = [], 1
        for ch in core.chunk_lines([f"[{w}] {t}" for w, t in rows], self.cfg["chunk_tokens"]):
            chunks.append((first, rows[first - 1:first - 1 + len(ch)]))
            first += len(ch)
        tot = len(chunks)
        tag = lambda i, msg: f"Ata: trecho {i}/{tot} · {msg}…" if tot > 1 else f"Ata: {msg}…"
        gl = core.glossary.load(core.APP_DIR)
        self.names, self.total = list(dict.fromkeys(w for w, _ in rows)), len(rows)
        self.clp = self.lang == "português" and any(re.search(r"\bCLP", t) for _, t in rows)  # CLP e PLC na mesma ata: fica CLP
        self.shown = {}
        self.terms = {self.local(t) for t, _ in gl.terms if not CJK_RE.search(t) and re.search(r"[A-Z]", t)}
        acts, items, topics = [], {"decisoes": [], "pendencias": [], "proximos_passos": []}, []
        if tot > 1:
            acts, items, topics = self.long(rows, chunks, gl, tag)
            chunks = []
        for i, (first, part) in enumerate(chunks, 1):
            self.tag = lambda msg, i=i: tag(i, msg)

            def read(ls, i=i):
                part, first = [r for _, r in ls], ls[0][0]
                self.status(tag(i, "anotando ações, decisões e pendências"))
                num, a, it = self.lists(part, first)
                self.status(tag(i, "escrevendo os tópicos"))
                return [(self.topics(part, first, num, a, it, gl.for_llm(num)), a, it)]
            for tp, a, it in core.by_parts(list(enumerate(part, first)), read):
                topics += tp
                for x in a:
                    self.add(acts, x, quiet=True)
                for k, v in it.items():
                    for x in v:
                        if not any(same(x[0], y[0]) for y in items[k]):
                            items[k].append(x)
        for a in acts:
            a["tarefa"] = self.one_lang(a["tarefa"])
        items = {k: [(self.one_lang(t), ls) for t, ls in v] for k, v in items.items()}
        self.status("Ata: escrevendo o resumo…")
        title, summary = self.long_summary(topics, acts, items) if tot > 1 else self.summary(topics, acts, items)
        topics = [{"titulo": t["titulo"], "resumo": ("" if self.lang == "中文" else " ").join(s for s, _ in t["frases"])} for t in topics]
        known = [a["tarefa"] for a in acts] + [t for t, _ in items["pendencias"]] + ([t for t, _ in items["decisoes"]] if tot > 1 else [])
        vocab = " ".join([t for _, t in rows] + [t["resumo"] for t in topics])
        spell = (lambda t: accents(self.local(t), vocab)) if self.lang == "português" else self.local
        fix = lambda x: core.map_text(x, spell)
        return core.canon_speakers(core.normalize_ata({
            "titulo": title, "resumo": summary, "topicos": topics,
            "acoes": sorted(({**a, "tarefa": spell(a["tarefa"]), "prazo": a["prazo"] if a["prazo"] == self.L["nd"] else cap(a["prazo"])} for a in acts), 
                            key=lambda a: min(a["linhas"] or [10 ** 6])),
            "decisoes": fix([t for t, _ in items["decisoes"]]),
            "pendencias": fix([t for t, _ in items["pendencias"]]),
            "proximos_passos": fix([t for t, _ in items["proximos_passos"] if not any(same(t, k, 0.5) for k in known)]),
        }))
