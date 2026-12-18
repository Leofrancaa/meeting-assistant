"""Datas faladas em português, inglês e chinês. Tudo por regra, sem LLM (modelo pequeno erra calendário).

gloss_dates(linha, idioma)     traduz dia, mês e período ao lado: 下星期二 -> 下星期二 (terça-feira da semana que vem)
resolve(texto, base)           "até sexta" numa reunião de 16/12/2026 -> date(2026, 12, 18); None se não der certeza
annotate(texto, base, idioma)  "Até sexta" -> "Até sexta (18/12/2026)"
"""
import calendar
import datetime
import re

DAYS = {"português": ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"],
        "English": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "中文": ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]}
MONTHS = {"português": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(),
          "English": "January February March April May June July August September October November December".split()}
_ABBR = {"português": ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"],
         "English": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
         "中文": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]}
_ZH_WD = {c: i for i, c in enumerate("一二三四五六")} | {"日": 6, "天": 6, "末": 5}
_PT_WD = {"segunda": 0, "terça": 1, "terca": 1, "quarta": 2, "quinta": 3, "sexta": 4, "sábado": 5, "sabado": 5, "domingo": 6}
_EN_WD = {d.lower(): i for i, d in enumerate(DAYS["English"])}
_PT_MON = {m: i for i, m in enumerate(MONTHS["português"], 1)} | {"marco": 3}
_EN_MON = {m.lower(): i for i, m in enumerate(MONTHS["English"], 1)} | {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_NUM = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7,
        "oito": 8, "nove": 9, "dez": 10, "quinze": 15, "vinte": 20, "trinta": 30,
        "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
        "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_PTM, _ENM = "|".join(_PT_MON), "|".join(sorted(_EN_MON, key=len, reverse=True))
_PTN = r"\d{1,3}|" + "|".join(k for k in _NUM if re.match(r"[a-zê]", k) and _NUM[k] and k in (
    "um uma dois duas três tres quatro cinco seis sete oito nove dez quinze vinte trinta").split())
_ENN = r"\d{1,3}|a|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty"
_ZHN = r"\d{1,3}|[一二两三四五六七八九十]"


# --------------------------------------------------------------------------- tradução ao lado
_G_ZH_DAY = re.compile(r"(下下|下|这|本|上)?个?(?:星期|周|礼拜)([一二三四五六日天])(之前|以前|前)?")
_G_ZH_DATE = re.compile(r"(\d{1,2})月(\d{1,2})[号日]")
_G_ZH_PART = re.compile(r"(\d{1,2}|[一二三四五六七八九十])月(初|上旬|中旬|中|底|末|下旬)")
_G_ZH_SPAN = re.compile(rf"({_ZHN})(?:个(星期|礼拜|月)|(天|周)(?!前))")
_G_ZH_WORD = re.compile(r"大后天|后天|明天|今天|昨天|周末|下周(?![一二三四五六日天末])|下个星期(?![一二三四五六日天])|这周(?![一二三四五六日天末])|月底(?<!\d月底)")
_G_EN_DAY = re.compile(r"\b(next |last )?(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", re.IGNORECASE)
_G_EN_DATE = re.compile(rf"\b({'|'.join(MONTHS['English'])}) (\d{{1,2}})(?:st|nd|rd|th)?\b|\b(mid|early|late)[- ]({'|'.join(MONTHS['English'])})\b",
                        re.IGNORECASE)
_G_EN_SPAN = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d{1,3}) (day|week|month)s?\b", re.IGNORECASE)
_G_PT_DAY = re.compile(r"\b(segunda|terça|quarta|quinta|sexta)-feira\b|\b(sábado|domingo)\b|"
                       r"(?<=até )(segunda|terça|quarta|quinta|sexta)\b|(?<=na )(segunda|terça|quarta|quinta|sexta)(?= que vem)",
                       re.IGNORECASE)
_G_PT_DATE = re.compile(rf"\b(\d{{1,2}}) de ({'|'.join(MONTHS['português'])})\b|\b(início|começo|meados|fim|final) de ({'|'.join(MONTHS['português'])})\b",
                        re.IGNORECASE)
_G_PT_SPAN = re.compile(r"\b(uma?|dois|duas|três|quatro|cinco|seis|sete|oito|nove|dez|\d{1,3}) (dia|semana|m[eê]s(?:es)?)s?\b(?! [uú]te)", re.IGNORECASE)
_WORDS = {  # (português, English, 中文)
    "fim de semana": ("fim de semana", "weekend", "周末"), "final de semana": ("fim de semana", "weekend", "周末"),
    "weekend": ("fim de semana", "weekend", "周末"), "周末": ("fim de semana", "weekend", "周末"),
    "semana que vem": ("semana que vem", "next week", "下周"), "próxima semana": ("semana que vem", "next week", "下周"),
    "next week": ("semana que vem", "next week", "下周"), "下周": ("semana que vem", "next week", "下周"),
    "下个星期": ("semana que vem", "next week", "下周"), "这周": ("esta semana", "this week", "这周"),
    "tomorrow": ("amanhã", "tomorrow", "明天"), "明天": ("amanhã", "tomorrow", "明天"), "今天": ("hoje", "today", "今天"),
    "昨天": ("ontem", "yesterday", "昨天"), "后天": ("depois de amanhã", "the day after tomorrow", "后天"),
    "大后天": ("daqui a três dias", "in three days", "大后天"), "月底": ("fim do mês", "end of the month", "月底"),
    "yesterday": ("ontem", "yesterday", "昨天"), "ontem": ("ontem", "yesterday", "昨天"),
}
_G_WORD = re.compile(r"\b(fim de semana|final de semana|semana que vem|próxima semana|ontem|weekend|next week|tomorrow|yesterday)\b",
                     re.IGNORECASE)
_UNIT = {"day": 0, "dia": 0, "天": 0, "week": 1, "semana": 1, "周": 1, "星期": 1, "礼拜": 1, "month": 2, "mês": 2, "mes": 2,
         "meses": 2, "mêses": 2, "月": 2}
_UNITS = {"português": (("dia", "dias"), ("semana", "semanas"), ("mês", "meses"), ("hora", "horas"), ("minuto", "minutos")),
          "English": (("day", "days"), ("week", "weeks"), ("month", "months"), ("hour", "hours"), ("minute", "minutes")),
          "中文": ("天", "周", "个月", "小时", "分钟")}


def _span(n, unit, lang):
    """(2, semana) -> duas semanas / two weeks / 2周. Por extenso: a LLM troca menos."""
    if lang == "中文":
        return f"{n}{_UNITS[lang][unit]}"
    word = {"português": {1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 9: "nove", 10: "dez"},
            "English": {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}}[lang]
    if lang == "português" and unit in (1, 3):
        word = word | {1: "uma", 2: "duas"}
    return f"{word.get(n, n)} {_UNITS[lang][unit][n != 1]}"


def gloss_dates(line, lang):
    """Acrescenta a tradução ao lado do dia, da data e do período ditos em outro idioma.
    A LLM pequena troca: 下星期二 virou segunda, "two weeks" virou dois dias, 1月中旬 virou dezembro."""
    if lang not in DAYS:
        return line
    days, en, col = DAYS[lang], lang == "English", list(DAYS).index(lang)
    mon = MONTHS.get(lang)
    word = lambda m: f"{m[0]} ({_WORDS[m[0].lower()][col]})"

    def day_month(d, k):
        return f"{mon[k - 1]} {d}" if en else f"{d} de {mon[k - 1]}" if mon else f"{k}月{d}日"

    def part_month(p, k):  # p: 0 início, 1 meados, 2 fim
        if not mon:
            return f"{k}月{('初', '中旬', '底')[p]}"
        return f"{('early ', 'mid-', 'late ')[p]}{mon[k - 1]}" if en else f"{('início', 'meados', 'fim')[p]} de {mon[k - 1]}"

    if lang != "中文":
        def zh_day(m):
            rel = {"下": (" da semana que vem", " of next week"), "下下": (" daqui a duas semanas", " in two weeks"),
                   "上": (" da semana passada", " of last week")}.get(m[1] or "", ("", ""))[en]
            return f"{m[0]} ({('até ', 'by ')[en] if m[3] else ''}{days[_ZH_WD[m[2]]]}{rel})"

        def zh_date(m):
            return f"{m[0]} ({day_month(int(m[2]), int(m[1]))})" if 1 <= int(m[1]) <= 12 else m[0]

        def zh_part(m):
            a = int(m[1]) if m[1].isdigit() else _NUM[m[1]]
            return f"{m[0]} ({part_month({'初': 0, '上': 0, '中': 1}.get(m[2][0], 2), a)})" if 1 <= a <= 12 else m[0]

        def zh_span(m):
            n = int(m[1]) if m[1].isdigit() else _NUM[m[1]]
            return f"{m[0]} ({_span(n, _UNIT[m[2] or m[3]], lang)})"
        for rx, fn in ((_G_ZH_DAY, zh_day), (_G_ZH_DATE, zh_date), (_G_ZH_PART, zh_part), (_G_ZH_SPAN, zh_span), (_G_ZH_WORD, word)):
            line = rx.sub(fn, line)

    def span(m):
        n = int(m[1]) if m[1].isdigit() else _NUM[m[1].lower()]
        return m[0] if n == 1 else f"{m[0]} ({_span(n, _UNIT[m[2].lower()], lang)})"

    def date(table):
        def fn(m):
            if m[1] and m[1].isdigit():
                return f"{m[0]} ({day_month(int(m[1]), table[m[2].lower()])})"
            if m[1]:
                return f"{m[0]} ({day_month(int(m[2]), table[m[1].lower()])})"
            p = {"early": 0, "início": 0, "começo": 0, "mid": 1, "meados": 1}.get(m[3].lower(), 2)
            return f"{m[0]} ({part_month(p, table[m[4].lower()])})"
        return fn
    if lang != "English":
        line = _sub_out(_G_EN_DAY, lambda m: f"{m[0]} ({days[_EN_WD[m[2].lower()]]})", line)
        line = _sub_out(_G_EN_DATE, date(_EN_MON), line)
        line = _sub_out(_G_EN_SPAN, span, line)
    if lang != "português":
        line = _sub_out(_G_PT_DAY, lambda m: f"{m[0]} ({days[_PT_WD[next(g for g in m.groups() if g).lower()]]})", line)
        line = _sub_out(_G_PT_DATE, date(_PT_MON), line)
        line = _sub_out(_G_PT_SPAN, span, line)
    own = {"português": "fim de semana|final de semana|semana que vem|próxima semana|ontem",
           "English": "weekend|next week|tomorrow|yesterday"}.get(lang)
    return _sub_out(_G_WORD, lambda m: m[0] if own and re.fullmatch(own, m[0], re.IGNORECASE) else word(m), line)


def _sub_out(rx, fn, line):
    """re.sub que não mexe no que já está entre parênteses (traduções já colocadas)."""
    return "".join(p if i % 2 else rx.sub(fn, p) for i, p in enumerate(re.split(r"(\([^)]*\))", line)))


def weekdays(text):
    """Dias da semana citados, em qualquer dos três idiomas: {0..6}."""
    t = text.lower()
    out = {_ZH_WD[m[1]] for m in re.finditer(r"(?:星期|周|礼拜)([一二三四五六日天])", t)}
    out |= {_EN_WD[m[1]] for m in re.finditer(rf"\b({'|'.join(_EN_WD)})s?\b", t)}
    return out | {_PT_WD[m[1] or m[2]] for m in _PT_ANY.finditer(t)}


_ZH_WEEK = {"下": ("{} da semana que vem", "{} of next week"), "本": ("{} desta semana", "{} of this week"), "这": ("{} desta semana", "{} of this week")}


def put_weekdays(text, lang):
    """Troca os dias da semana pelos do idioma `lang` ("na quinta" -> "na 周四"). O modelo pequeno confunde quinta com 周五."""
    names = [f"周{c}" for c in "一二三四五六日"] if lang == "中文" else DAYS[lang]

    def zh(m):
        day = names[_ZH_WD[m[2]]]
        return (m[1] or "") + day if lang == "中文" or not m[1] else f" {_ZH_WEEK[m[1]][lang == 'English'].format(day)} "
    text = re.sub(r"(?:(下|本|这)个?)?(?:星期|周|礼拜)([一二三四五六日天])", zh, text)
    text = re.sub(rf"\b({'|'.join(_EN_WD)})s?\b", lambda m: names[_EN_WD[m[1].lower()]], text, flags=re.IGNORECASE)
    return re.sub(_PT_ANY.pattern, lambda m: names[_PT_WD[(m[1] or m[2]).lower()]], text, flags=re.IGNORECASE)


_SPAN = re.compile(rf"\b(?:({_PTN}) (dia|semana|m[eê]s(?:es)?|hora|minuto)s?|({_ENN}) (day|week|month|hour|minute)s?)\b|({_ZHN})个?(天|周|星期|礼拜|月|小时|分钟)")
_SPAN_UNIT = {**_UNIT, "hora": 3, "hour": 3, "小时": 3, "minuto": 4, "minute": 4, "分钟": 4}


_TENS_W = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
           "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90}
_COMPOUND = re.compile(rf"\b({'|'.join(_TENS_W)})(?:[ -]| e )({'|'.join(k for k in _NUM if len(k) > 1 and 0 < _NUM[k] < 10)})\b")


def spans(text):
    """Períodos citados, em qualquer idioma: "two weeks" e "duas semanas" -> {(2, 1)}. "twenty eight days" = 28, não 8."""
    out = set()
    text = _COMPOUND.sub(lambda m: str(_TENS_W[m[1]] + _NUM[m[2]]), re.sub(r"\d+月\d*", " ", text.lower()))
    for m in _SPAN.finditer(text):
        n, unit = m[1] or m[3] or m[5], m[2] or m[4] or m[6]
        out.add((_n(n), _SPAN_UNIT[unit]))
    return {x for x in out if x[0] > 1}


def swap_span(text, old, new, lang):
    """Troca um período por outro: "dois dias" -> "duas semanas"."""
    def fn(m):
        n, unit = m[1] or m[3] or m[5], m[2] or m[4] or m[6]
        return _span(*new, lang) if (_n(n.lower()), _SPAN_UNIT[unit.lower()]) == old else m[0]
    return re.sub(_SPAN.pattern, fn, text, flags=re.IGNORECASE)


def swap_weekday(text, old, new, lang):
    """Troca o dia `old` pelo dia `new` no texto."""
    if lang == "English":
        return re.sub(rf"\b{DAYS[lang][old]}\b", DAYS[lang][new], text, flags=re.IGNORECASE)
    if lang == "中文":
        zh = "一二三四五六日"
        return re.sub(rf"(星期|周|礼拜){zh[old]}", rf"\g<1>{zh[new]}", text)
    a, b = DAYS["português"][old], DAYS["português"][new]
    text = re.sub(rf"\b{a}\b", b, text, flags=re.IGNORECASE)
    short = a.split("-")[0]
    return re.sub(rf"\b(até (?:a )?|na |de |para ){short}\b(?!-)", lambda m: m[1] + b.split("-")[0], text, flags=re.IGNORECASE)


# --------------------------------------------------------------------------- dia do calendário
# "segunda", "quarta", "quinta" e "terça" também são ordinais/fração: sem "-feira", só valem quando a frase
# acaba ali ou continua com jeito de data ("segunda que vem", "sexta de manhã")
_PT_TAIL = (r"(?=\s*(?:$|[,.;:!?)(/]|que vem|pr[oó]xima|d[ea]sta|desta|dessa|da (?:outra |pr[oó]xima )?semana|de manhã|[àa] (?:tarde|noite)|"
            r"cedo|sem falta|no m[aá]ximo|agora|(?:ou|e)\b|[àa]s\b|\d{1,2}[/h]|dia\b))")
_PT_ANY = re.compile(r"\b(segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo)(?:[- ]feira\b)|"
                     rf"\b(s[áa]bado|domingo|(?:segunda|ter[çc]a|quarta|quinta|sexta){_PT_TAIL})\b")
_NEXT_PT = r"da semana que vem|da pr[oó]xima semana|da outra semana|na semana que vem|na pr[oó]xima semana"
_RX = {
    # nada disso vira um dia certo
    "block": re.compile(
        r"dias? [uú]teis|dia [uú]til|(?:business|working|week)\s?days?|工作日|\btod[ao]s?\b|\bcada\b|\bevery\b|\beach\b|每|"
        r"\bmeados\b|\bin[ií]cio d|\bcome[çc]o d|\bmid[- ]|\b(?:early|late) (?:in )?(?:" + _ENM + r")\b|中旬|上旬|下旬|月初|\d月中|"
        r"passad[ao]\b|\blast (?:week|" + "|".join(_EN_WD) + r")\b|上个?(?:周|星期|礼拜|月)|\bde hoje a\b|"
        r"(?:fim|final) d[ae]s?t?a? semana|(?:fim|final) de semana|\bweekend\b|end of (?:the |this |next )?week|周末|"
        r"\b(?:in|em|daqui a|dentro de) (?:" + _PTN + "|" + _ENN + r") (?:m[eê]s|meses|months?)\b|(?<![下这])个月", re.IGNORECASE),
    "iso": re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    "slash": re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?(?![\d/])"),
    "pt_dm": re.compile(rf"\b(\d{{1,2}})(?:º|o)? de ({_PTM})\b(?:,? (?:de )?(\d{{4}}))?"),
    "en_md": re.compile(rf"\b({_ENM})\b\.? (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (\d{{4}}))?"),
    "en_dm": re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_ENM})\b(?:,? (\d{{4}}))?"),
    "zh_md": re.compile(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]?"),
    "eom": re.compile(rf"(?:fim|final) de ({_PTM})\b|end of ({_ENM})\b|(\d{{1,2}})月[底末]"),
    "eom_next": re.compile(r"(?:fim|final) do (?:m[eê]s que vem|pr[oó]ximo m[eê]s)|end of next month|下个?月[底末]"),
    "eom_this": re.compile(r"(?:fim|final) d(?:o|este|esse) m[eê]s|end of (?:the |this )?month|(?:这个|本)?月[底末]"),
    "eoy": re.compile(r"(?:fim|final) d(?:o|este) ano|end of (?:the |this )?year|年底"),
    "day": re.compile(r"\bdia (\d{1,2})\b|\bthe (\d{1,2})(?:st|nd|rd|th)\b|(?<!\d)(\d{1,2})[号日]"),
    "d3": re.compile(r"大后天"),
    "d2": re.compile(r"depois de amanhã|depois de amanha|(?:the )?day after tomorrow|后天"),
    "d1": re.compile(r"\bamanh[ãa](?!\w)|\btomorrow\b|明天|明日|明早|明晚"),
    "d0": re.compile(r"\bhoje\b|\btoday\b|\btonight\b|\bend of (?:the )?day\b|今天|今日|今晚|今早"),
    "off": re.compile(rf"\b(?:em|daqui a|dentro de|in|within)(?: at[ée])? ({_PTN}|{_ENN}) (dias?|semanas?|days?|weeks?)\b|"
                      rf"\b({_PTN}|{_ENN}) (days?|weeks?) from (?:now|today)\b|({_ZHN})个?(天|周|星期|礼拜)(?:之?内|以内|之?后|以后)"),
    "zh_wd": re.compile(r"(下下|下|这|本)?个?(?:星期|周|礼拜)([一二三四五六日天])"),
    "en_wd": re.compile(rf"\b(?:(next week)(?: on)? )?(?:(next|this|coming) )?({'|'.join(_EN_WD)})\b(?: (of next week|next week|of this week))?"),
    "pt_wd": re.compile(
        rf"(?:(semana que vem|pr[oó]xima semana),? (?:na )?)?\b(?:(pr[oó]xim[ao]|nest[ea]|est[ea]) )?"
        rf"(?:(segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo)[- ]feira\b|\b(s[áa]bado\b|domingo\b|(?:segunda|ter[çc]a|quarta|quinta|sexta){_PT_TAIL}))"
        rf"(?: (que vem(?! semana)|{_NEXT_PT}|d[ea]sta semana|dessa semana))?"),
}
_NOTE = re.compile(r"\s*[(（](?:(?:seg|ter|qua|qui|sex|sáb|dom|Mon|Tue|Wed|Thu|Fri|Sat|Sun), )?"
                   r"(?:\d{2}/\d{2}/\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}, \d{4}|\d{4}年\d{1,2}月\d{1,2}日(?: 周.)?)[)）]")


def _n(s):
    return int(s) if s.isdigit() else _NUM.get(s, 0)


def _date(y, m, d):
    try:
        return datetime.date(y, m, d)
    except ValueError:
        return None


def _near(base, m, d):
    """Dia e mês sem ano: a próxima vez, aceitando até 45 dias atrás (data que acabou de passar)."""
    for y in (base.year - 1, base.year, base.year + 1):
        x = _date(y, m, d)
        if x and x >= base - datetime.timedelta(days=45):
            return x
    return None


def _month_end(y, m):
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return datetime.date(y, m, calendar.monthrange(y, m)[1])


def _parse(text, base, en):
    """(datas, dias da semana citados, tem dia e mês escritos?) ou None se houver algo que não dá para resolver."""
    t = re.sub(r"\s+", " ", _NOTE.sub("", text)).lower()
    if _RX["block"].search(t):
        return None
    out, wds, explicit, rest = [], [], False, [t]

    def take(key):
        found = []

        def eat(m):
            found.append(m)
            return " ¦ "
        rest[0] = _RX[key].sub(eat, rest[0])
        return found
    for m in take("iso"):
        out.append(_date(int(m[1]), int(m[2]), int(m[3])))
        explicit = True
    for m in take("pt_dm") + take("en_dm"):
        k = _PT_MON.get(m[2]) or _EN_MON[m[2]]
        out.append(_date(int(m[3]), k, int(m[1])) if m[3] else _near(base, k, int(m[1])))
        explicit = True
    for m in take("en_md"):
        out.append(_date(int(m[3]), _EN_MON[m[1]], int(m[2])) if m[3] else _near(base, _EN_MON[m[1]], int(m[2])))
        explicit = True
    for m in take("zh_md"):
        out.append(_date(int(m[1]), int(m[2]), int(m[3])) if m[1] else _near(base, int(m[2]), int(m[3])))
        explicit = True
    for m in take("slash"):
        a, b = int(m[1]), int(m[2])
        if (a, b) == (24, 7) and not m[3]:
            continue
        if en and a <= 12 and b <= 12 and a != b:
            return None  # 12/11: dezembro ou novembro?
        if en and a <= 12 < b:
            a, b = b, a
        y = int(m[3]) + (2000 if len(m[3]) == 2 else 0) if m[3] else None
        out.append(_date(y, b, a) if y else _near(base, b, a))
        explicit = True
    for m in take("eom"):
        k = _PT_MON.get(m[1]) or _EN_MON.get(m[2]) or int(m[3])
        x = _near(base, k, 28) if 1 <= k <= 12 else None
        out.append(x and _month_end(x.year, x.month))
    out += [_month_end(base.year, base.month + 1) for _ in take("eom_next")]
    out += [_month_end(base.year, base.month) for _ in take("eom_this")]
    out += [datetime.date(base.year, 12, 31) for _ in take("eoy")]
    for m in take("day"):
        d = int(m[1] or m[2] or m[3])
        x = _date(base.year, base.month, d)
        if not x or x < base:
            x = _date(base.year + base.month // 12, base.month % 12 + 1, d)
        out.append(x)
    for key, k in (("d3", 3), ("d2", 2), ("d1", 1), ("d0", 0)):
        out += [base + datetime.timedelta(days=k) for _ in take(key)]
    for m in take("off"):
        n, unit = _n(m[1] or m[3] or m[5]), m[2] or m[4] or m[6]
        out.append(base + datetime.timedelta(days=n * (7 if unit[0] in "sw周星礼" else 1)) if n else None)
    monday = base - datetime.timedelta(days=base.weekday())
    for key in ("zh_wd", "en_wd", "pt_wd"):
        for m in take(key):
            if key == "zh_wd":
                wd, week = _ZH_WD[m[2]], {"下下": 2, "下": 1, "这": 0, "本": 0}.get(m[1])
                vague = False
            elif key == "en_wd":
                wd, vague = _EN_WD[m[3]], m[2] == "next" and not m[4]
                week = 1 if m[1] or (m[4] and "next" in m[4]) else 0 if m[4] or m[2] == "this" else None
            else:
                wd, tail = _PT_WD[m[3] or m[4]], m[5] or ""
                week = 1 if m[1] or re.match(_NEXT_PT, tail) else 0 if tail[:1] == "d" or (m[2] or "").startswith(("est", "nest")) else None
                vague = week is None and (tail.startswith("que vem") or (m[2] or "").startswith("pr"))
            wds.append(wd)
            if week is not None:
                x = monday + datetime.timedelta(days=7 * week + wd)
                out.append(x if x >= base else None)
            elif vague and wd > base.weekday():
                out.append(None)  # "sexta que vem" dito na quarta: esta ou a próxima?
            else:
                out.append(base + datetime.timedelta(days=(wd - base.weekday()) % 7 or 7))
    if re.search(r"semana que vem|pr[oó]xima semana|next week|下周|下个?星期|m[eê]s que vem|next month|下个?月", rest[0]) and not out:
        return None
    return out, wds, explicit


def _solve(text, base, lang):
    r = _parse(text, base, lang == "English")
    if not r or not r[0]:
        return None
    dates, wds, explicit = r
    if explicit or re.search(r"\bdia \d|\bthe \d{1,2}(?:st|nd|rd|th)|\d[号日]", text.lower()):
        # "sexta, dia 18": vale o dia do mês, mas só se bater com o dia da semana
        firm = [d for d in dates[:len(dates) - len(wds)]]
        if len(set(firm)) != 1 or firm[0] is None or any(w != firm[0].weekday() for w in wds):
            return None
        return firm[0], bool(wds), explicit
    if None in dates or len(set(dates)) != 1:
        return None
    return dates[0], bool(wds), explicit


def resolve(text, base, lang="português"):
    r = _solve(text or "", base, lang)
    return r and r[0]


def strip(text):
    return _NOTE.sub("", text or "")


def note_date(text):
    """(data anotada ao lado do prazo, se tem o dia da semana) ou None."""
    m = _NOTE.search(text or "")
    if not m:
        return None
    n, y, en = m[0], re.findall(r"\d+", m[0]), re.search(r"([A-Z][a-z]{2}) (\d+), (\d{4})", m[0])
    if en:
        d = _date(int(en[3]), [w[:3] for w in MONTHS["English"]].index(en[1]) + 1, int(en[2]))
    elif "年" in n:
        d = _date(*map(int, y[:3]))
    else:
        d = _date(int(y[2]), int(y[1]), int(y[0]))
    return d and (d, bool(re.search(r"[A-Za-záà]{3}, |周", n)))


def copy_note(src, text, lang):
    """Põe em `text`, no formato do idioma, a mesma data que está anotada em `src`."""
    got = note_date(src)
    if not got:
        return text
    note, end = show(got[0], lang, weekday=got[1]), re.search(r"[.。]$", text)
    body = text[:end.start()] if end else text
    return (f"{body}（{note}）" if lang == "中文" else f"{body} ({note})") + (end[0] if end else "")


def show(d, lang, weekday=False):
    wd = _ABBR.get(lang, _ABBR["português"])[d.weekday()]
    if lang == "中文":
        return f"{d.year}年{d.month}月{d.day}日" + (f" {wd}" if weekday else "")
    s = f"{MONTHS['English'][d.month - 1][:3]} {d.day}, {d.year}" if lang == "English" else d.strftime("%d/%m/%Y")
    return f"{wd}, {s}" if weekday else s


def annotate(text, base, lang):
    """Mantém o que foi dito e põe a data ao lado. Sem certeza, devolve o texto como está."""
    text = strip(text)
    r = _solve(text, base, lang)
    if not r:
        return text
    d, has_wd, explicit = r
    if explicit and (has_wd or d.year == base.year):
        return text  # já tem dia e mês
    note = show(d, lang, weekday=not has_wd)
    end = re.search(r"[.。]$", text)
    body = text[:end.start()] if end else text
    return (f"{body}（{note}）" if lang == "中文" else f"{body} ({note})") + (end[0] if end else "")
