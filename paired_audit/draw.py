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
pre = {(r["model"], r["split"]): r for r in rows("pretrained_fpr")}
assert set(pre) == {(m, s) for m, s, _ in runs}
c = Canvas(str(out / "calibration.pdf"), pagesize=(398, 546), invariant=1)
c.translate(0,237)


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


def pair(x, y, a, b, maximum, cols, width=130):
    assert 0 <= min(a, b) <= max(a, b) <= maximum
    p, q = [x + width * v / maximum for v in (a, b)]
    line(p, y, q, y, "#8AA2B0", 1)
    dot(p, y, cols[0])
    dot(q, y, cols[1], True)


colors = (blue, orange)
header(298, "a", "Negative loss", "Phased", "Shuffled", colors)
label(2, 270, "Split / seed", s=8.4)
# Columns 1 and 2 use the same FPR scale. The base model has no fine-tuning members.
for x, model_label, metric, step in [
    (68, "Pretrained", "Test FPR (%)", 10),
    (186, "Fine-tuned", "Test FPR (%)", 10),
    (298, "Fine-tuned", "Single-copy TPR (%)", 20),
]:
    label(x + 45, 282, model_label, "center", bold=True, s=8.4)
    label(x + 45, 270, metric, "center", s=8.4)
    for k in range(6):
        line(x + k * 18, 147, x + k * 18, 263)
        label(x + k * 18, 137, k * step, "center")

centers = {}
for i, (model, split, seed) in enumerate(runs):
    y = 256 - 14 * i - (5 if i >= 5 else 0)
    if i == 5:
        line(1, y + 9.5, 397, y + 9.5)
    label(2, y - 2.6, f"{model}  {split}/{seed[1:]}")
    centers.setdefault((model, split), []).append(y)
    epoch = "150" if model == "B" else "50"
    z = [scores[model, split, seed, epoch, "loss", "2971", mode]
         for mode in ("matched", "shuffled")]
    pair(186, y, z[0]["fp"], z[1]["fp"], 1500, colors, 90)
    pair(298, y, z[0]["tp"], z[1]["tp"], 50, colors, 90)
for key, ys in centers.items():
    r = pre[key]
    assert int(r["n"]) == 3000 and r["order"] == "2971"
    y = sum(ys) / len(ys)
    if len(ys) > 1:
        # One pretrained evaluation shared by all three fine-tuning seeds.
        line(55, ys[0], 55, ys[-1], "#647D90", 0.85)
        for position in ys:
            line(51, position, 55, position, "#647D90", 0.85)
        line(55, y, 61, y, "#647D90", 0.85)
    pair(68, y, int(r["matched_fp"]), int(r["shuffled_fp"]), 1500, colors, 90)
line(1, 128, 397, 128, "#8AA2B0", 0.55)
colors = ("#087667", "#7744A3")
header(113, "b", "GC subsets, fine-tuned DNABERT-2", "Lower GC half", "Upper GC half", colors)
axes(96, 16, ("Negative loss, FPR (%)", "Reference gain, FPR (%)"), [range(4), range(4)], True)
for i, (model, split, seed) in enumerate(runs[:5]):
    y = 82 - 15 * i
    label(2, y - 2.6, f"B  {split}/{seed[1:]}")
    for x, score in ((72, "loss"), (253, "gain")):
        pair(x, y, gc[split, seed, score, "low"], gc[split, seed, score, "high"], 90, colors)
c.translate(0,-128)
line(0,127,398,127)
colors = (blue, orange)
header(113, "c", "Reference gain, split 1234", "Chr22 calibration", "Chr21 calibration", colors)
axes(96, 16, ("DNABERT-2, FPR (%)", "NT 250M, FPR (%)"), [range(4), range(4)], True)
transfer = {(r["model"],r["seed"]):int(r["fp"]) for r in rows("transfer")
            if r["calibration"]=="chr21" and r["score"]=="gain" and r["rank_from_top"]=="30"}
assert len(transfer)==6
for i in range(3):
    y=76-25*i
    label(2,y-2.6,f"1234 / {i}")
    for x,m,e in ((72,"B","150"),(253,"N","50")):
        seed=f"s{i}"
        a=scores[(m,"1234",seed,e,"gain","2971","matched")]["fp"]
        b=transfer[m,seed]
        pair(x,y,a,b,90,colors)
        label(x+130*a/90-(12 if 30 < a < 40 else 5),y-2.4,a,"right",col=blue,s=7)
        label(x+130*b/90+5,y-2.4,b,col=orange,s=7)
c.translate(0,-109)
line(0,108,398,108)
label(2,94,"d",bold=True,s=10)
label(15,94,"Change in reference-gain FPR (Chr21 minus Chr22, percentage points)",bold=True,s=9)
label(2,79,"Split / seed",s=8.4)
limits = {(r["model"],r["seed"]): r for r in rows("paired_limits") if r["endpoint"]=="fp"}
for x,m,title in [(72,"B","DNABERT-2"),(253,"N","NT 250M")]:
    label(x+65,79,title,"center",s=8.4)
    for t in (-1,0,1,2):
        mark=x+(t+1)*39
        line(mark,15,mark,73,ink if t==0 else gray,0.8)
        label(mark,4,t,"center")
    for i in range(3):
        y=64-20*i
        if m=="B":
            label(2,y-2.6,f"1234 / {i}")
        row=limits[m,f"s{i}"]
        a,b,p=[x+(1+float(row[k]))*39 for k in ("lo_pp","hi_pp","delta_pp")]
        line(a,y,b,y,blue,1.2)
        for u in (a,b):
            line(u,y-3,u,y+3,blue,1.1)
        dot(p,y,ink)
c.save()
c = start("course", 213)
label(123,202,"Chromosome 22  /  DNABERT-2  /  five runs","center",bold=True,s=9)
PANELS = [
    ("a", "Single-copy TPR (%)", 0, 60, "%d"),
    ("b", "Test FPR (%)", 0, 1.2, "%g"),
    ("c", "Held-out bits/nt", 1.0, 2.0, "%.1f"),
    ("d", "Frozen probe MCC", 0.75, 0.85, "%.2f"),
]
for j, (letter, title, lo, hi, fmt) in enumerate(PANELS):
    # Expand on reruns without changing the published plot limits.
    import math
    v_all = [row[j] for batch in course.values() for row in batch]
    if min(v_all) < lo or max(v_all) > hi:
        step = (10, .2, .2, .02)[j]
        lo = min(lo, step * math.floor(min(v_all)/step))
        hi = max(hi, step * math.ceil(max(v_all)/step))
    X = 26 + 123 * (j % 2)
    Y = 132 - 84 * (j // 2)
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
        nominal = Y + 48 * (1 - lo) / (hi - lo)
        line(X - 4, nominal, X + 91, nominal, "#8AA2B0", 0.8)
        c.setDash()
        label(X + 91, nominal + 2.5, "nominal 1%", "right", s=6.5)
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
e80 = [(scores[m, s, i, "80", "gain", "2971", "matched"]) for m, s, i in runs if m == "B"]
assert len(e80) == 5
def limits(field):
    v = [p[field] for p in e80]
    return f"{min(v)}–{max(v)}" if min(v) != max(v) else str(v[0])

line(2, 17, 244, 17)
label(3, 5, "Epoch 80", bold=True, col=blue, s=7.8)
label(48, 5, f"{limits('tp')}/50 members", s=7.8)
label(130, 5, f"{limits('fp')}/3,000 nonmembers", s=7.8)
c.save()
