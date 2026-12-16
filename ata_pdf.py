"""Exporta a ata em PDF (A4). Usa as fontes do Windows (Segoe UI + Microsoft YaHei para chinês)."""
import copy
import io
import os
import re
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

from app import LABELS, source_label

INK, MUTED, FAINT = HexColor("#111827"), HexColor("#5b6472"), HexColor("#8a93a1")
ACCENT, SOFT, LINE = HexColor("#4338ca"), HexColor("#f5f6fa"), HexColor("#dfe3ea")
CJK_RUN = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]+")
EXTRA = {
    "português": ("Ata de reunião", "Página %d de %d", "Gerada automaticamente a partir do áudio. Revise antes de distribuir."),
    "English": ("Meeting minutes", "Page %d of %d", "Generated automatically from audio. Review before sharing."),
    "中文": ("会议纪要", "第 %d 页，共 %d 页", "根据录音自动生成，分发前请核对。"),
}
_fonts = None


def _first(cands):
    for name, path, idx in cands:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=idx))
                return name
            except Exception:  # fonte em formato não suportado: tenta a próxima
                continue
    return None


def fonts():
    """(normal, negrito, chinês normal, chinês negrito)"""
    global _fonts
    if _fonts:
        return _fonts
    w = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    dj = "/usr/share/fonts/truetype/dejavu/"
    reg = _first([("MA", os.path.join(w, "segoeui.ttf"), 0), ("MA", os.path.join(w, "arial.ttf"), 0),
                  ("MA", dj + "DejaVuSans.ttf", 0)]) or "Helvetica"
    bold = _first([("MAB", os.path.join(w, "segoeuib.ttf"), 0), ("MAB", os.path.join(w, "arialbd.ttf"), 0),
                   ("MAB", dj + "DejaVuSans-Bold.ttf", 0)]) or "Helvetica-Bold"
    zh = _first([("MAZ", os.path.join(w, "msyh.ttc"), 0), ("MAZ", os.path.join(w, "simhei.ttf"), 0),
                 ("MAZ", os.path.join(w, "simsun.ttc"), 0),
                 ("MAZ", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0)])
    if not zh:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        zh = "STSong-Light"
    zhb = _first([("MAZB", os.path.join(w, "msyhbd.ttc"), 0)]) or zh
    _fonts = (reg, bold, zh, zhb)
    return _fonts


def build_pdf(ata, dest):
    meta = ata.get("meta", {})
    lang = meta.get("idioma") if meta.get("idioma") in LABELS else "português"
    L, (kicker, page_fmt, note) = LABELS[lang], EXTRA[lang]
    reg, bold, zh, zhb = fonts()

    def rich(s, b=False):
        s = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", str(s or "")).strip()
        return CJK_RUN.sub(lambda m: f'<font name="{zhb if b else zh}">{m[0]}</font>', escape(s))

    def P(s, size=10, color=INK, b=False, lead=1.5, **kw):
        s = str(s or "")
        cjk = sum(map(len, CJK_RUN.findall(s)))
        st = ParagraphStyle("p", fontName=bold if b else reg, fontSize=size, leading=size * lead, textColor=color,
                            alignment=TA_LEFT, splitLongWords=1,
                            wordWrap="CJK" if cjk > len(s) * 0.3 else None, **kw)
        return Paragraph(rich(s, b), st)

    none = {L["nd"].lower(), L["ni"].lower(), LABELS["português"]["nd"], LABELS["português"]["ni"], ""}
    W = A4[0] - 40 * mm
    story = [P(kicker.upper(), 8, ACCENT, True, spaceAfter=3),
             P(ata.get("titulo") or kicker, 20, INK, True, 1.25, spaceAfter=9)]

    cells = [(L["data"], meta.get("data")), (L["dur"], meta.get("duracao")), (L["fonte"], source_label(meta.get("fonte"), lang))]
    cells = [[P(k, 7.5, FAINT, True), P(v, 9.5)] for k, v in cells if v]
    if cells:
        story.append(Table([cells], colWidths=[W * x for x in (.28, .2, .52)[:len(cells)]], style=TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), .7, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "TOP")]), hAlign="LEFT"))
    if meta.get("participantes"):
        story += [P(L["part"], 7.5, FAINT, True), P(", ".join(meta["participantes"]), 9.5)]
    story.append(Spacer(1, 6))

    def section(title, items):
        """Título nunca fica sozinho no fim da página."""
        if not items:
            return
        head = P(title, 12.5, ACCENT, True, 1.3, spaceBefore=12, spaceAfter=6)
        if isinstance(items[0], list):  # tópicos: cada um inteiro na página, o primeiro junto com o título da seção
            story.extend([KeepTogether([head, *items[0]]), *map(KeepTogether, items[1:])])
        else:
            story.extend([CondPageBreak(30 * mm), head, *items])

    def bullets(xs, numbered=False):
        out = []
        for i, x in enumerate(xs, 1):
            out.append(Table([[P(f"{i}." if numbered else "•", 10, ACCENT, True), P(x)]], colWidths=[7 * mm, W - 7 * mm],
                             style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                               ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1),
                                               ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]), hAlign="LEFT"))
        return out

    if ata.get("resumo"):
        section(L["resumo"], [P(ata["resumo"], 10.5, lead=1.6)])

    def due(t):
        """"Até sexta (18/12/2026)": a data vai na linha de baixo."""
        m = re.match(r"^(.*?)\s*[(（]([^()（）]*\d{4}[^()（）]*)[)）]$", t)
        return [P(m[1], 9.5, lead=1.4), P(m[2], 8.5, MUTED, lead=1.4)] if m and m[1] else P(t, 9.5, lead=1.4)

    if ata.get("acoes"):
        rows = [[P(L[k], 8.5, MUTED, True) for k in ("resp", "tarefa", "prazo")]]
        for a in ata["acoes"]:
            r, p = (a.get("responsavel") or "").strip(), (a.get("prazo") or "").strip()
            nr, np_ = r.lower() in none, p.lower() in none
            rows.append([P(r or L["nd"], 9.5, FAINT if nr else INK, not nr, 1.4), P(a.get("tarefa"), 9.5, lead=1.4),
                         due(p) if not np_ else P(p or L["nd"], 9.5, FAINT, lead=1.4)])
        section(L["acoes"], [Table(rows, colWidths=[W * .24, W * .53, W * .23], repeatRows=1, style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, -1), .6, LINE),
            ("LINEABOVE", (0, 0), (-1, 0), .6, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))])

    section(L["decisoes"], bullets(ata.get("decisoes") or []))
    section(L["topicos"], [[P(t.get("titulo"), 10.5, b=True, lead=1.4, spaceAfter=1), P(t.get("resumo"), 10, MUTED, spaceAfter=7)]
                           for t in ata.get("topicos") or []])
    section(L["prox"], bullets(ata.get("proximos_passos") or [], True))
    section(L["pend"], bullets(ata.get("pendencias") or []))

    pages = {"n": 0}

    def footer(c, doc):
        pages["n"] = max(pages["n"], doc.page)
        c.saveState()
        c.setStrokeColor(LINE)
        c.setLineWidth(.6)
        c.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
        c.setFillColor(FAINT)
        f = zh if lang == "中文" else reg
        c.setFont(f, 7.5)
        c.drawString(20 * mm, 10.5 * mm, note)
        c.drawRightString(A4[0] - 20 * mm, 10.5 * mm, page_fmt % (doc.page, total))
        c.restoreState()

    # duas passagens: a 1ª só conta as páginas
    total = 0
    tmp = dest + ".tmp"
    for target in (io.BytesIO(), tmp):
        doc = BaseDocTemplate(target, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                              bottomMargin=20 * mm, title=ata.get("titulo") or kicker, author="Meeting Assistant")
        frame = Frame(20 * mm, 20 * mm, W, A4[1] - 38 * mm, 0, 0, 0, 0)
        doc.addPageTemplates([PageTemplate("p", [frame], onPage=footer)])
        doc.build(copy.deepcopy(story))
        total = pages["n"]
    os.replace(tmp, dest)

