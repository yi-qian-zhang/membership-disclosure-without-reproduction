"""Draw the common-schedule audit and carrier-disjoint transfer figures."""

import json
import os
from pathlib import Path
from statistics import mean

from .summary import R as root
from .summary import arms, load


def draw():
    from reportlab import rl_config
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    out = Path(os.environ.get("PANEL_OUT", root / "figures"))
    out.mkdir(exist_ok=True, parents=True)
    for path, reg, bold in [
        (os.environ.get("ARIAL_DIR", "C:/Windows/Fonts"), "arial.ttf", "arialbd.ttf"),
        (
            "/usr/share/fonts/truetype/liberation2",
            "LiberationSans-Regular.ttf",
            "LiberationSans-Bold.ttf",
        ),
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental", "Arial.ttf", "Arial Bold.ttf"),
    ]:
        if all((Path(path) / f).exists() for f in (reg, bold)):
            pdfmetrics.registerFont(TTFont("R", str(Path(path) / reg)))
            pdfmetrics.registerFont(TTFont("B", str(Path(path) / bold)))
            break
    else:
        raise SystemExit("Set ARIAL_DIR to an Arial font directory.")
    rl_config.canvas_basefontname = "R"
    blue, orange, ink, grid = "#006DA3", "#BF480F", "#162D40", "#D8E0E5"

    def text(x, y, t, b=False, color=ink, align=0, size=9):
        c.setFillColor(HexColor(color))
        c.setFont("B" if b else "R", size)
        (c.drawString, c.drawCentredString, c.drawRightString)[align](x, y, str(t))

    def line(x, y, u, v, col=grid, w=0.6):
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(col))
        c.line(x, y, u, v)

    def title(x, y, label):
        c.setFillColor(HexColor("#EFF3F5"))
        c.rect(x, y - 5, 224, 18, stroke=0, fill=1)
        text(x + 5, y, label, True, size=9.6)

    def dot(x, y, color, radius=3):
        c.setFillColor(HexColor(color))
        c.circle(x, y, radius, fill=1, stroke=0)

    colors = [blue, "#007965", orange]
    data = [
        q for q in load("trajectory") if q["score"] == "gain" and q["epoch"] == "50"
    ]
    c = Canvas(str(out / "common.pdf"), pagesize=(455, 290), invariant=1)
    for j, name in enumerate(["Phased", "Dinucleotide shuffle", "Base shuffle"]):
        x = [79, 163, 301][j]
        dot(x, 279, colors[j])
        text(x + 8, 276, name)
    for col in (0, 1):
        x = 231 * col
        title(
            x,
            253,
            ["a   Change calibration only", "b   Change records throughout"][col],
        )
        text(
            x + 112,
            233,
            ["False positive rate (%)", "Detection rate (%)"][col],
            True,
            align=1,
        )
        top = [40, 80][col]
        for j in range(5):
            v = x + 58 + j * 35
            line(v, 136, v, 226)
            text(v, 124, j * top // 4, align=1)
        if not col:
            c.setDash(2, 2)
            line(x + 58 + 140 / top, 136, x + 58 + 140 / top, 226, ink)
            c.setDash()
        for j, m in enumerate("BN"):
            y = 203 - 45 * j
            text(x + 1, y - 3, ["DNABERT-2", "NT 250M"][j], True, size=8.7)
            for l, b in enumerate(arms):
                q = [
                    float(r["tp"] if col else r["fp"]) * 100 / (50 if col else 3000)
                    for r in data
                    if r["model"] == m
                    and r["calibration"] == b
                    and r["train_test"] == (b if col else "phased")
                ]
                assert len(q) == 6
                h = y + 12 - l * 12
                coord = lambda v: x + 58 + 140 * v / top
                line(coord(min(q)), h, coord(max(q)), h, colors[l], 1.3)
                dot(coord(mean(q)), h, colors[l])
                text(
                    coord(max(q)) + 5,
                    h - 3,
                    f"{mean(q):.1f}",
                    True,
                    size=8.7,
                    color=colors[l],
                )
    for j, (m, label) in enumerate(zip("BN", ["c   DNABERT-2", "d   NT 250M"])):
        x = j * 231
        title(x, 103, label)
        text(x + 112, 84, "Change in detection (percentage points)", True, align=1)
        for v in (0, 20, 40, 60):
            a = x + 84 + 2 * v
            line(a, 17, a, 77, grid if v else ink)
            text(a, 5, v, align=1)
        for i, (rule, tag) in enumerate(
            [("epoch50", "Epoch 50"), ("joint", "Joint utility"), ("5", "5% loss")]
        ):
            y = 68 - 21 * i
            text(x + 2, y - 3, tag, size=9)
            for n, arm in enumerate(arms[1:]):
                q = [
                    2 * int(t["delta_tp"])
                    for t in load("contrasts")
                    if t["model"] == m
                    and t["score"] == "gain"
                    and t["rule"] == rule
                    and t["contrast"] == arm + "-phased"
                ]
                if not q:
                    continue
                h = y + 4.6 - 9.2 * n
                coord = lambda v: x + 84 + 2 * v
                line(coord(min(q)), h, coord(max(q)), h, colors[n + 1], 1.3)
                dot(coord(mean(q)), h, colors[n + 1], 2.7)
                text(
                    coord(max(q)) + 4,
                    h - 2.7,
                    f"{mean(q):.1f}",
                    True,
                    color=colors[n + 1],
                    size=8.4,
                )
    c.showPage()
    c.save()
    pop = json.loads((root / "population_summary.json").read_text())
    c = Canvas(str(out / "carriers.pdf"), pagesize=(455, 173), invariant=1)
    groups = ["AFR", "AMR", "EAS", "EUR", "SAS"]
    for j, m in enumerate("BN"):
        x = 231 * j
        title(x, 157, ["a   DNABERT-2", "b   NT 250M"][j])
        text(x + 132, 138, "Test group", True, align=1)
        text(x + 2, 124, "Source", True)
        for h, target in enumerate(groups):
            cx = x + 59 + h * 36
            text(cx, 124, target, True, align=1)
            for i, source in enumerate(groups):
                y = 107 - i * 20
                if not h:
                    text(x + 2, y - 3, source, True)
                z = mean(
                    t["delta_pp"][0]
                    for seed in range(3)
                    for t in pop[f"{m}{seed}_gain"]
                    if t["source"] == source and t["target"] == target
                )
                if i == h:
                    text(cx, y - 3, "–", align=1)
                    continue
                c.setFillColor(HexColor(orange if z > 0 else blue))
                c.setFillAlpha(min(0.48, abs(z) * 0.55))
                c.rect(cx - 17.5, y - 9.5, 35, 19, fill=1, stroke=0)
                c.setFillAlpha(1)
                text(cx, y - 3, f"{z:+.2f}" if abs(z) >= 0.005 else "0.00", align=1)
    text(
        227,
        4,
        "Change from within-group calibration (percentage points)",
        True,
        align=1,
    )
    c.showPage()
    c.save()


if __name__ == "__main__":
    draw()
