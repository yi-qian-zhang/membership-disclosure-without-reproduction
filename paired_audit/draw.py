"""Render calibration and learning curves from the released aggregate tables."""

import csv
import json
from statistics import median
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
# An alternate AUDIT_TABLES export may only include insert experiments. Never
# combine it with continuous-window estimates from a different data directory.
natural = root / "continuous" / "aggregate.json"
show_comparison = natural.is_file()
if not show_comparison and "AUDIT_TABLES" not in os.environ:
    raise FileNotFoundError(natural)
c = Canvas(str(out / "calibration.pdf"), pagesize=(398, 546 if show_comparison else 459), invariant=1)
if not show_comparison:
    c.translate(0, -87)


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


def counts(x, y, a, b, maximum):
    """Put each count outside its end of the segment, clearing grid lines."""
    pair(x, y, a, b, maximum, (blue, orange))
    for num, col, left in ((a, blue, a <= b), (b, orange, b < a)):
        pos = x + 130 * num / maximum + (-5 if left else 5)
        w = pdfmetrics.stringWidth(str(num), "arial", 7.5)
        c.setFillColor(HexColor("#FFFFFF"))
        c.rect(pos - (w if left else 0) - .5, y - 3.7, w + 1, 7.4, fill=1, stroke=0)
        label(pos, y - 2.5, num, "right" if left else "left", col=col, s=7.5)


colors = (blue, orange)
header(535, "a", "Negative loss", "Phased", "Shuffled", colors)
label(2, 507, "Split / seed", s=8.4)
# Columns 1 and 2 use the same FPR scale. The base model has no fine-tuning members.
for x, model_label, metric, step in [
    (68, "Pretrained", "Test FPR (%)", 10),
    (186, "Fine-tuned", "Test FPR (%)", 10),
    (298, "Fine-tuned", "Single-copy TPR (%)", 20),
]:
    label(x + 45, 519, model_label, "center", bold=True, s=8.4)
    label(x + 45, 507, metric, "center", s=8.4)
    for k in range(6):
        line(x + k * 18, 404, x + k * 18, 500)
        label(x + k * 18, 394, k * step, "center")

centers = {}
for i, (model, split, seed) in enumerate(runs):
    y = 495 - 11.5 * i - (4 if i >= 5 else 0)
    if i == 5:
        line(1, y + 7.75, 397, y + 7.75)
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
line(1, 386, 397, 386, "#8AA2B0", 0.55)
colors = ("#087667", "#7744A3")
header(373, "b", "GC subsets, fine-tuned DNABERT-2", "Lower GC half", "Upper GC half", colors)
axes(359, 292, ("Negative loss, FPR (%)", "Reference gain, FPR (%)"), [range(4), range(4)], True)
for i, (model, split, seed) in enumerate(runs[:5]):
    y = 347 - 12 * i
    label(2, y - 2.6, f"B  {split}/{seed[1:]}")
    for x, score in ((72, "loss"), (253, "gain")):
        pair(x, y, gc[split, seed, score, "low"], gc[split, seed, score, "high"], 90, colors)
line(0, 275, 398, 275)
colors = (blue, orange)
header(261, "c", "Reference gain on inserts", "Chr22 calibration", "Chr21 calibration", colors)
axes(247, 198, ("DNABERT-2, FPR (%)", "NT 250M, FPR (%)"), [range(4), range(4)], True)
transfer = {(r["model"],r["seed"]):r for r in rows("transfer")
            if r["calibration"]=="chr21" and r["score"]=="gain" and r["rank_from_top"]=="30"}
assert len(transfer)==6
for i in range(3):
    y=233-14*i
    label(2,y-2.6,f"1234 / {i}")
    for x,m,e in ((72,"B","150"),(253,"N","50")):
        seed=f"s{i}"
        a=scores[(m,"1234",seed,e,"gain","2971","matched")]["fp"]
        assert transfer[m,seed]["epoch"] == e and transfer[m,seed]["train_test"] == "phased"
        b=int(transfer[m,seed]["fp"])
        counts(x,y,a,b,90)
line(0,181,398,181)
label(2,167,"d",bold=True,s=10)
label(15,167,"Change in reference-gain FPR (Chr21 minus Chr22, percentage points)",bold=True,s=9)
label(2,153,"Split / seed",s=8.4)
limits = {(r["model"],r["seed"]): r for r in rows("paired_limits") if r["endpoint"]=="fp"}
for x,m,title in [(72,"B","DNABERT-2"),(253,"N","NT 250M")]:
    label(x+65,153,title,"center",s=8.4)
    for t in (-1,0,1,2):
        mark=x+(t+1)*39
        line(mark,104,mark,147,ink if t==0 else gray,0.8)
        label(mark,94,t,"center")
    for i in range(3):
        y=139-14*i
        if m=="B":
            label(2,y-2.6,f"1234 / {i}")
        row=limits[m,f"s{i}"]
        a,b,p=[x+(1+float(row[k]))*39 for k in ("lo_pp","hi_pp","delta_pp")]
        line(a,y,b,y,blue,1.2)
        for u in (a,b):
            line(u,y-3,u,y+3,blue,1.1)
        dot(p,y,ink)
if show_comparison:
    data = json.loads(natural.read_text(encoding="utf-8"))
    assert data["model"] == "DNABERT-2" and data["test_chr"] == 22
    assert data["n_cal"] == 3000 and data["nominal_fpr"] == .01
    continuous = [r for r in data["estimates"] if r["epoch"] == 150 and r["score"] == "gain"]
    assert sorted(r["seed"] for r in continuous) == [0, 1, 2]
    line(0, 86, 398, 86)
    header(72, "e", "Reference gain, DNABERT-2 at epoch 150",
           "Chr22 calibration", "Chr21 calibration", colors)
    label(2, 58, "Experiment", s=8.4)
    label(2, 41.5, "Inserts")
    label(2, 22.5, "Continuous")
    for x, title, maximum, tick, field, ix in [
        (72, "False positives per 3,000", 90, 15, "fp", 1),
        (253, "Detections per 50", 50, 10, "tp", 0),
    ]:
        label(x+65, 58, title, "center", s=8.4)
        for v in range(0, maximum+1, tick):
            mark = x + 130 * v / maximum
            if field == "fp" and v == 30:
                c.setDash(2.5, 2)
                line(mark, 17, mark, 52, "#51697B", .8)
                c.setDash()
            else:
                line(mark, 17, mark, 52)
            label(mark, 7, v, "center")
        local = median(scores["B", "1234", f"s{i}", "150", "gain", "2971", "matched"][field]
                       for i in range(3))
        external = median(int(transfer["B", f"s{i}"][field]) for i in range(3))
        counts(x, 44, local, external, maximum)
        counts(x, 25, median(r["chr22"][ix] for r in continuous),
               median(r["chr21"][ix] for r in continuous), maximum)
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
