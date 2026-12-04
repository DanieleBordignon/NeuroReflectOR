"""
Converte i font woff2 della plancia (static/fonts) in TTF per il report PDF (backend/fonts).
ReportLab legge solo TTF; i subset latin e latin-ext vengono uniti in un unico file.

Uso (dalla radice della repo, dopo `npm run build` in frontend/):
    uv run --no-project --with fonttools==4.60.1 --with brotli==1.1.0 python frontend/make_pdf_fonts.py
"""
from pathlib import Path

from fontTools.merge import Merger
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "static" / "fonts"
DEST = ROOT / "backend" / "fonts"

FONTS = [
    ("inter", "400-normal", "Inter-Regular"),
    ("inter", "600-normal", "Inter-SemiBold"),
    ("jetbrains-mono", "400-normal", "JetBrainsMono-Regular"),
    ("jetbrains-mono", "700-normal", "JetBrainsMono-Bold"),
    ("newsreader", "400-normal", "Newsreader-Regular"),
    ("newsreader", "600-normal", "Newsreader-SemiBold"),
    ("newsreader", "400-italic", "Newsreader-Italic"),
]

DEST.mkdir(parents=True, exist_ok=True)
tmp = DEST / "_tmp"
tmp.mkdir(exist_ok=True)
for family, variant, out_name in FONTS:
    parts = []
    for subset in ("latin", "latin-ext"):
        font = TTFont(SRC / f"{family}-{subset}-{variant}.woff2")
        font.flavor = None
        part = tmp / f"{family}-{subset}-{variant}.ttf"
        font.save(part)
        parts.append(str(part))
    merged = Merger().merge(parts)
    merged.save(DEST / f"{out_name}.ttf")
    print(f"{out_name}.ttf")
for f in tmp.iterdir():
    f.unlink()
tmp.rmdir()
