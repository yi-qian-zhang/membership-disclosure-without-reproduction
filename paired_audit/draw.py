"""Render two quantitative panels from the CSVs only."""

import csv
from reportlab import rl_config
import os
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

root = Path(os.environ.get("AUDIT_TABLES", Path(__file__).resolve().parent))


def rows(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


scores = {}
for row in rows("scores"):
    k = tuple(row[t] for t in ("model", "split", "seed", "epoch", "score", "order", "calibration"))
    assert k not in scores
    scores[k] = {t: int(row[t]) for t in ("tp", "fp")}
assert len(scores) == 124
runs = sorted({key[:3] for key in scores})
assert len(runs) == 8
course = {}
for row in rows("probe"):
    s, i, e = (row[k] for k in ("split", "seed", "epoch"))
    stats = scores["B", s, i, e, "gain", "2971", "matched"]
    course.setdefault(e, []).append(
        (stats["tp"] * 2, stats["fp"] / 30, float(row["bits"]), float(row["mcc"]))
    )
assert all(len(group) == 5 for group in course.values())
out = Path(os.environ.get("PANEL_OUT", root / "figures"))
out.mkdir(exist_ok=True, parents=True)
fonts = Path(os.environ.get("ARIAL_DIR", "C:/Windows/Fonts"))

# Prefer Arial, with an embedded metric-compatible fallback for other platforms.
alternatives = [
    (fonts, "arial.ttf", "arialbd.ttf"),
    (
        Path("/usr/share/fonts/truetype/liberation2"),
        "LiberationSans-Regular.ttf",
        "LiberationSans-Bold.ttf",
    ),
    (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    (Path("/System/Library/Fonts/Supplemental"), "Arial.ttf", "Arial Bold.ttf"),
]
for folder, normal, bold in alternatives:
    if all((folder / f).is_file() for f in (normal, bold)):
        for name, file in (("arial", normal), ("arialbd", bold)):
            pdfmetrics.registerFont(TTFont(name, str(folder / file)))
        break
else:
    raise SystemExit("Set ARIAL_DIR to a directory containing arial.ttf and arialbd.ttf.")
rl_config.canvas_basefontname = "arial"
ink = "#162D40"
blue = "#006DA3"
orange = "#BF480F"
gray = "#CED9DF"


def label(x, y, t, align="left", bold=False, col=ink, s=8):
    c.setFont(("arial", "arialbd")[bold], s)
    c.setFillColor(HexColor(col))
    dict(left=c.drawString, right=c.drawRightString, center=c.drawCentredString)[align](
        x, y, str(t)
    )


def line(x, y, X, Y, color=gray, w=0.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(w)
    c.line(x, y, X, Y)


def dot(x, y, col, square=False):
    c.setFillColor(HexColor(col))
    if square:
        c.rect(x - 2, y - 2, 4, 4, stroke=0, fill=1)
    else:
        c.circle(x, y, 2.2, stroke=0, fill=1)


def start(name, h):
    return Canvas(str(out / (name + ".pdf")), pagesize=(246, h), invariant=1)


gc = {(r["split"], r["seed"], r["score"], r["calibration"]): int(r["fp"]) for r in rows("gc")}
assert len(gc) == 40
c = Canvas(str(out / "calibration.pdf"), pagesize=(398, 284), invariant=1)


def header(y, letter, title, key1, key2, colors):
    label(2, y, letter, bold=True, s=10)
    label(15, y, title, bold=True, s=9)
    for x, text, col, sq in [(219, key1, colors[0], False), (303, key2, colors[1], True)]:
        dot(x, y + 2.7, col, sq)
        label(x + 6, y, text, s=8.4)


def axes(y, low, labels, ticks, dashed=False):
    label(2, y, "Split / seed", s=8.4)
    for x, title, scale in zip((72, 253), labels, ticks):
        label(x + 65, y, title, "center", s=8.4)
        for value in scale:
            mark = x + 130 * value / scale[-1]
            if dashed and value == 1:
                c.setDash(2.5, 2)
                line(mark, low, mark, y - 6, "#51697B", 0.8)
                c.setDash()
            else:
                line(mark, low, mark, y - 6)
            label(mark, low - 10, value, "center")


def pair(x, y, a, b, maximum, cols):
    assert 0 <= min(a, b) <= max(a, b) <= maximum
    p, q = [x + 130 * v / maximum for v in (a, b)]
    line(p, y, q, y, "#8AA2B0", 1)
    dot(p, y, cols[0])
    dot(q, y, cols[1], True)


colors = (blue, orange)
header(273, "a", "Shuffled calibration, negative loss", "Phased", "Shuffled", colors)
axes(
    257,
    147,
    ("False positive rate (%)", "True positive rate (%)"),
    [range(0, 51, 10), range(0, 101, 20)],
)
for i, (model, split, seed) in enumerate(runs):
    y = 244 - 12.4 * i - (5 if i >= 5 else 0)
    if i == 5:
        line(1, y + 8.7, 397, y + 8.7)
    label(2, y - 2.6, f"{model}  {split}/{seed[1:]}")
    epoch = "150" if model == "B" else "50"
    z = [
        scores[model, split, seed, epoch, "loss", "2971", mode] for mode in ("matched", "shuffled")
    ]
    pair(72, y, z[0]["fp"], z[1]["fp"], 1500, colors)
    pair(253, y, z[0]["tp"], z[1]["tp"], 50, colors)
line(1, 128, 397, 128, "#8AA2B0", 0.55)
colors = ("#087667", "#7744A3")
header(113, "b", "GC subsets, phased DNABERT-2", "Lower GC half", "Upper GC half", colors)
axes(96, 16, ("Negative loss, FPR (%)", "Reference gain, FPR (%)"), [range(4), range(4)], True)
for i, (model, split, seed) in enumerate(runs[:5]):
    y = 82 - 15 * i
    label(2, y - 2.6, f"B  {split}/{seed[1:]}")
    for x, score in ((72, "loss"), (253, "gain")):
        pair(x, y, gc[split, seed, score, "low"], gc[split, seed, score, "high"], 90, colors)
c.save()
c = start("course", 176)
PANELS = [
    ("a", "Single-copy TPR (%)", 0, 60, "%d"),
    ("b", "Test FPR (%)", 0, 1.2, "%g"),
    ("c", "Held-out bits/nt", 1.0, 2.0, "%.1f"),
    ("d", "Frozen probe MCC", 0.75, 0.85, "%.2f"),
]
for j, (letter, title, lo, hi, fmt) in enumerate(PANELS):
    X = 26 + 123 * (j % 2)
    Y = 112 - 84 * (j // 2)
    label(X - 21, Y + 57, letter, bold=True)
    label(X - 10, Y + 57, title)
    c.setDash(2, 2)
    for v in (0, 0.5, 1):
        line(X - 4, Y + 48 * v, X + 91, Y + 48 * v)
    c.setDash()
    for v in (0, 0.5, 1):
        label(X - 7, Y + 48 * v - 2.4, fmt % (lo + (hi - lo) * v), "right", s=7.5)
    if j == 1:
        c.setDash(3, 2)
        line(X - 4, Y + 40, X + 91, Y + 40, "#8AA2B0", 0.8)
        c.setDash()
        label(X + 91, Y + 42.5, "nominal 1%", "right", s=6.5)
    if j >= 2:
        label(X + 43.5, Y - 22, "Fine-tuning epoch", "center")
    prev = None
    for i, e in enumerate(("15", "30", "80", "150")):
        x = X + 29 * i
        label(x, Y - 11, e, "center")
        values = [row[j] for row in course[e]]
        assert lo <= min(values) <= max(values) <= hi, values
        y = lambda v: Y + 48 * (v - lo) / (hi - lo)
        line(x, y(min(values)), x, y(max(values)), orange, 1.5)
        mid = y(sorted(values)[2])
        if i:
            line(x - 29, prev, x, mid, blue, 1)
        dot(x, mid, blue)
        prev = mid
c.save()
