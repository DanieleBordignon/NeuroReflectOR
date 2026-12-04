"""
backend/pdf_report.py
PDF del report dell'intervento: gli stessi contenuti del riquadro "Report dell'Intervento" della plancia
(dati del paziente, clip, stimoli ed errori, errori per categoria, note sulla trascrizione), con gli stessi
font (TTF in backend/fonts, generati da frontend/make_pdf_fonts.py).
"""

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONTS_DIR = Path(__file__).resolve().parent / "fonts"

CHARCOAL = colors.HexColor("#141413")
SLATE = colors.HexColor("#6E6D68")
BORDER = colors.HexColor("#E2E0D8")
STONE = colors.HexColor("#F5F4EF")
RED = colors.HexColor("#B42318")

# Caratteri usati dagli LLM ma assenti dai subset latin/latin-ext dei font
CHAR_FALLBACKS = {"→": "–", "←": "–", "⟶": "–", "≥": ">=", "≤": "<=", "•": "-"}

_fonts_registered = False


def _register_fonts():
    global _fonts_registered
    if _fonts_registered:
        return
    for name in ["Inter-Regular", "JetBrainsMono-Bold", "Newsreader-Regular", "Newsreader-SemiBold", "Newsreader-Italic"]:
        pdfmetrics.registerFont(TTFont(name, str(FONTS_DIR / f"{name}.ttf")))
    pdfmetrics.registerFontFamily(
        "Newsreader", normal="Newsreader-Regular", bold="Newsreader-SemiBold",
        italic="Newsreader-Italic", boldItalic="Newsreader-SemiBold"
    )
    _fonts_registered = True


def _clean_text(text: Any, markup: bool = True) -> str:
    """Testo con i caratteri senza glifo nei font del PDF sostituiti da equivalenti leggibili (escapato per Paragraph)."""
    supported = pdfmetrics.getFont("Newsreader-Regular").face.charToGlyph
    clean = "".join(
        ch if ord(ch) < 128 or ord(ch) in supported else CHAR_FALLBACKS.get(ch, "?")
        for ch in str(text)
    )
    return escape(clean) if markup else clean


def _styles() -> Dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle("title", fontName="Newsreader-SemiBold", fontSize=20, leading=24, textColor=CHARCOAL, spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", fontName="Newsreader-Regular", fontSize=12, leading=16, textColor=CHARCOAL),
        "meta": ParagraphStyle("meta", fontName="Inter-Regular", fontSize=8, leading=11, textColor=SLATE),
        "h": ParagraphStyle("h", fontName="Newsreader-SemiBold", fontSize=13, leading=16, textColor=CHARCOAL, spaceBefore=12, spaceAfter=3),
        "body": ParagraphStyle("body", fontName="Newsreader-Regular", fontSize=10.5, leading=15, textColor=CHARCOAL, spaceAfter=4),
        "clip": ParagraphStyle("clip", fontName="JetBrainsMono-Bold", fontSize=8.5, leading=12, textColor=CHARCOAL, spaceBefore=4, spaceAfter=2),
        "li": ParagraphStyle("li", fontName="Newsreader-Regular", fontSize=10.5, leading=14.5, textColor=CHARCOAL),
        "note": ParagraphStyle("note", fontName="Inter-Regular", fontSize=8, leading=11, textColor=SLATE, spaceBefore=3),
        "cell": ParagraphStyle("cell", fontName="Inter-Regular", fontSize=9, leading=12, textColor=CHARCOAL),
    }


def _heading(text: str, st) -> List[Any]:
    return [Paragraph(text, st["h"]), HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceBefore=1, spaceAfter=6)]


def _table(rows: List[List[Any]], col_widths: List[float], header: bool, red_col: int = None) -> Table:
    table = Table(rows, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Inter-Regular"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), CHARCOAL),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), STONE), ("TEXTCOLOR", (0, 0), (-1, 0), SLATE), ("FONTSIZE", (0, 0), (-1, 0), 8)]
    if red_col is not None:
        style += [("TEXTCOLOR", (red_col, r), (red_col, r), RED)
                  for r in range(1 if header else 0, len(rows)) if rows[r][red_col] != "0"]
    table.setStyle(TableStyle(style))
    return table


def _percent(value: float) -> str:
    return f"{value:.1f}%".replace(".", ",")


def _report_flowables(report: Dict[str, Any], st) -> List[Any]:
    flow: List[Any] = [
        Paragraph("Report dell'intervento", st["title"]),
        Paragraph(f"{_clean_text(report.get('patient_name') or '')} | Intervento {_clean_text(report.get('intervention_number') or '')}", st["subtitle"]),
        Paragraph(f"Generato il {datetime.now().strftime('%d/%m/%Y alle %H:%M')}", st["meta"]),
    ]

    # Clip
    flow += _heading("Clip", st)
    flow.append(_table([
        ["Clip totali dell'intervento", str(report["clips_total"])],
        ["Clip di denominazione", str(report["clips"])],
        ["Clip di denominazione analizzate", str(report["analyzed"])],
    ], [110 * mm, 30 * mm], header=False))

    # Stimoli ed errori
    flow += _heading("Stimoli ed errori", st)
    flow.append(_table([
        ["Stimoli valutati", str(report["stimuli"])],
        ["Errori", str(report["errors"])],
        ["Percentuale di errori", _percent(report["error_percentage"])],
    ], [110 * mm, 30 * mm], header=False))
    review = [f"Test di denominazione, clip analizzate. Verdetti in vigore: quelli del clinico dove modificati ({report['edited']} modificati)"]
    if report["discarded"]:
        review.append(f"{report['discarded']} stimoli scartati ed esclusi dal conteggio")
    flow.append(Paragraph(_clean_text("; ".join(review) + "."), st["note"]))

    # Errori per categoria
    flow += _heading("Errori per categoria", st)
    if report["categories"]:
        rows = [["Categoria", "Stimoli", "Errori", "% errori"]] + [
            [_clean_text(c["category"], markup=False), str(c["stimuli"]), str(c["errors"]), _percent(c["error_percentage"])]
            for c in report["categories"]
        ]
        flow.append(_table(rows, [80 * mm, 25 * mm, 25 * mm, 25 * mm], header=True, red_col=2))
    else:
        flow.append(Paragraph("Nessuna clip classificata per categoria.", st["body"]))
    if report["categories_pending"]:
        flow.append(Paragraph(
            f"Categorie disponibili per {report['categories_classified']} clip su {report['analyzed']}: "
            f"le altre non sono incluse.", st["note"]))

    # Note dalla trascrizione
    flow += _heading("Note dalla trascrizione", st)
    with_notes = [n for n in report["notes"] if n["notes"]]
    without = [n for n in report["notes"] if n["notes"] is not None and not n["notes"]]
    pending = [n for n in report["notes"] if n["notes"] is None]
    for clip in with_notes:
        flow.append(Paragraph(_clean_text(clip["filename"]), st["clip"]))
        flow.append(ListFlowable(
            [ListItem(Paragraph(_clean_text(text), st["li"]), spaceAfter=2) for text in clip["notes"]],
            bulletType="bullet", start="–", bulletFontName="Inter-Regular", bulletFontSize=9,
            bulletColor=SLATE, leftIndent=12, bulletOffsetY=-1, spaceAfter=4
        ))
    if without:
        if with_notes:
            names = ", ".join(n["filename"] for n in without)
            flow.append(Paragraph(_clean_text(f"Nessuna criticità evidente nelle altre clip ({names})."), st["body"]))
        else:
            flow.append(Paragraph("Nessuna criticità evidente nelle trascrizioni delle clip analizzate.", st["body"]))
    if pending:
        names = ", ".join(n["filename"] for n in pending)
        flow.append(Paragraph(_clean_text(f"Note non ancora generate per: {names}."), st["note"]))

    flow.append(Spacer(1, 8 * mm))
    flow.append(Paragraph(
        "Numeri ed errori per categoria sono calcolati dalla plancia sui verdetti in vigore. "
        "Le note sono scritte da un modello linguistico a partire dalla trascrizione automatica e vanno verificate sul video.",
        st["note"]))
    return flow


def build_intervention_report_pdf(report: Dict[str, Any], title: str) -> bytes:
    """PDF A4 del report dell'intervento (title finisce nei metadati del file)."""
    _register_fonts()
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
        title=_clean_text(title, markup=False), author="NeuroReflectOR",
    )
    doc.build(_report_flowables(report, _styles()))
    return buffer.getvalue()
