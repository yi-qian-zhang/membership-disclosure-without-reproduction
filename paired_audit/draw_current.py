"""Regenerate the three quantitative figures from aggregate data only.

Use the released layout (default or --data ROOT) or supply all three local
paths with --tables, --common and --figure-data. Use --out to change the
destination and --preview DIR for PDF rendering checks with PyMuPDF.
To match the manuscript, install Arial or set ARIAL_DIR to its font directory.
Use --font "DejaVu Sans" for the font bundled with Matplotlib.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean, median

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text


PROJECT = Path(__file__).resolve().parents[1]
WIDTH = 468
BLUE, ORANGE = "#1262AB", "#C84F0D"
RANGE_COLOR = {BLUE: "#639BCC", ORANGE: "#DE8C59"}
PURPLE, TEAL = "#5B429D", "#007D72"
MODELS = {"B": ("DNABERT-2", BLUE, "o"), "N": ("NT 250M", ORANGE, "s")}
SIZES = (100, 250, 500, 1000, 2000, 3000)
ARMS = {"phased": "Phased", "dinuc": "Dinucleotide shuffle", "shuffle": "Base shuffle"}


@dataclass(frozen=True)
class Inputs:
    tables: Path
    common: Path
    figure_data: Path


def parse_inputs(parser):
    """Resolve one complete layout for both drawing and aggregate checks."""
    parser.add_argument("--data", type=Path, help="Root of a release-layout tree (default: this checkout)")
    parser.add_argument("--tables", type=Path, help="Paired export directory, including continuous/aggregate.json")
    parser.add_argument("--common", type=Path, help="Directory produced by paired_audit.common.run collect")
    parser.add_argument("--figure-data", type=Path, help="CSV produced by pilot2.export_figure_data")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the aggregate checks.")
    paths = (args.tables, args.common, args.figure_data)
    if any(paths):
        if args.data or not all(paths):
            parser.error("Supply --tables, --common and --figure-data together, without --data.")
        inputs = Inputs(*paths)
    else:
        root = args.data or PROJECT
        audit = root / "paired_audit"
        inputs = Inputs(audit, audit / "common/aggregates", root / "results/figure_data.csv")
    required = (inputs.common / "trajectory.csv", inputs.figure_data,
                *(inputs.tables / name for name in
                  ("scores.csv", "sources.csv", "local_size.csv", "continuous/aggregate.json")))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing figure inputs\n" + "\n".join(missing))
    return args, inputs


def style(family="Arial"):
    directory = Path(os.environ.get("ARIAL_DIR", "C:/Windows/Fonts"))
    for face in ("arial.ttf", "arialbd.ttf"):
        if (directory / face).is_file():
            font_manager.fontManager.addfont(str(directory / face))
    font_manager.findfont(family, fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": family, "font.size": 9.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "axes.axisbelow": True,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.major.width": .65, "ytick.major.width": .65,
        "grid.color": "#CCD2D7", "grid.linestyle": (0, (3, 3)), "grid.linewidth": .5,
    })


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def common(inputs):
    path = inputs.common / "trajectory.csv"
    data = defaultdict(dict)
    for r in rows(path):
        if r["epoch"] != "50" or r["score"] not in ("gain", "loss"):
            continue
        train, calib = r["train_test"], r["calibration"]
        for experiment, match in enumerate((train == "phased", train == calib)):
            if not match:
                continue
            pair = int(r["chrom"]), int(r["seed"])
            group = data[experiment, r["model"], calib, r["score"]]
            assert pair not in group
            group[pair] = (int(r["fp"]) / 30, int(r["tp"]) * 2)
    assert set(data) == set(product((0, 1), MODELS, ARMS, ("gain", "loss")))
    for group in data.values():
        assert set(group) == set(product([19, 21], range(3)))
    return data


def continuous_data(inputs):
    path = inputs.tables / "continuous/aggregate.json"
    j = json.loads(path.read_text(encoding="utf-8"))
    assert (j["model"], j["test_chr"], j["n_cal"], j["order"]) == (
        "DNABERT-2", 22, 3000, "[TP / 50, FP / 3000]")
    return j


def calibration(inputs):
    audit = inputs.tables
    j = continuous_data(inputs)
    results = defaultdict(list)
    cont = [r for r in j["estimates"] if r["epoch"] == 150 and r["score"] == "gain"]
    assert sorted(r["seed"] for r in cont) == [0, 1, 2]
    for r in cont:
        for i, chrom in enumerate(("chr22", "chr21")):
            tp, fp = r[chrom]
            results["continuous", i].append((fp, tp))
    local = [r for r in rows(audit / "local_size.csv") if r["score"] == "gain"]
    source = [r for r in rows(audit / "sources.csv") if r["score"] == "gain"]
    fixed = {(r["model"], r["seed"]): (int(r["fp"]), int(r["tp"])) for r in rows(audit / "scores.csv")
             if r["split"] == "1234" and r["epoch"] == {"B": "150", "N": "50"}[r["model"]]
             and r["score"] == "gain" and r["order"] == "2971" and r["calibration"] == "matched"}
    for r in source:
        if r["model"] != "B" or r["source"] != "21":
            continue
        for i, panel in enumerate(("target", "source")):
            counts = int(r[panel + "_fp"]), int(r[panel + "_tp"])
            if panel == "target":
                assert counts == fixed["B", "s" + r["seed"]]
            results["inserts", i].append(counts)
    assert all(len(results["inserts", i]) == 3 for i in (0, 1))
    curves = {}
    for model in MODELS:
        external = [r for r in source if r["model"] == model]
        assert sorted((int(r["source"]), int(r["seed"])) for r in external) == list(
            product(range(18, 22), range(3)))
        curves[model, 0] = (mean(abs(int(r["source_fp"]) - 30) for r in external),
                            mean(int(r["source_tp"]) for r in external))
        for n in SIZES:
            panel = [r for r in local if r["model"] == model and int(r["n"]) == n]
            assert sorted(int(r["seed"]) for r in panel) == [0, 1, 2]
            curves[model, n] = tuple(mean(float(r[k]) for r in panel)
                                     for k in ("mean_abs_fp_error", "mean_tp"))
            if n == 3000:
                for r in panel:
                    assert (float(r["mean_fp"]), float(r["mean_tp"])) == fixed[model, "s" + r["seed"]]
        for r in external:
            full = next(t for t in panel if t["seed"] == r["seed"])
            assert all(float(full["mean_" + k]) == int(r["target_" + k]) for k in ("fp", "tp"))
    return results, curves


def continuous_changes(inputs, data):
    """Use carrier bootstrap intervals for mean paired differences, in pp."""
    j = continuous_data(inputs)
    assert j["delta"] == "chr21 minus chr22 calibration, percentage points"
    assert j["bootstrap"]["unit"] == "selected carrier"
    out = []
    for i, (outcome, n) in enumerate((("fp", 3000), ("tp", 50))):
        row, = (r for r in j["mean_contrasts"] if r["epoch"] == 150
                and r["score"] == "gain" and r["outcome"] == outcome)
        before, after = (data["continuous", s] for s in (0, 1))
        delta = 100 * mean(b[i] - a[i] for a, b in zip(before, after)) / n
        assert round(delta, 4) == row["delta_pp"]
        out.append((delta, *row["ci95_pp"]))
    return out


def recovery(inputs):
    series = defaultdict(dict)
    for r in rows(inputs.figure_data):
        if (r["group"], r["tier"]) != ("kcurve300", "16") or r["epoch"] == "final":
            continue
        assert (r["window"], r["data"], r["objective"], r["evaluation_endpoint"], r["n_probes"]) == (
            "300", "synthetic", "ar", "hidden48", "100")
        key = r["host"], r["tokenizer"], int(r["seed"])
        epoch = int(r["epoch"])
        assert epoch not in series[key], ("Duplicate snapshot", key, epoch)
        loss, rate = float(r["heldout_bits_per_nt"]), float(r["exact_rate"])
        assert 0 < loss < float("inf") and 0 <= rate <= 1
        series[key][epoch] = loss, rate
    for key in product(("train", "fresh"), ("char", "2mer", "3mer", "4mer", "5mer", "6mer"), range(3)):
        assert set(series[key]) == {1, 2, 3, 5, 8, 12, 20, 30}, ("Incomplete kcurve300 sweep", key)
    target = 2.40
    output = defaultdict(list)
    for host, seed in product(("train", "fresh"), range(3)):
        assert max(x for x, y in series[host, "char", seed].values()) < target
        for k in range(2, 7):
            pts = sorted(series[host, f"{k}mer", seed].values())
            # Interpolate within each seed on held-out loss, as in figures_privacy.py.
            for (x, y), (a, b) in zip(pts, pts[1:]):
                if x <= target <= a:
                    value = y if x == a else y + (target - x) / (a - x) * (b - y)
                    output[host, k].append(100 * value)
                    break
            else:
                raise ValueError(f"Unreached loss for {k}-mer, {host}, seed {seed}")
    return output


def figure(h):
    return Figure(figsize=(WIDTH / 72, h / 72))


def frame(fig, x, y, w, h):
    height = fig.get_figheight() * 72
    return fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))


def label(fig, x, y, text, size=9.5, align="center", bold=False):
    fig.text(x / WIDTH, y / (fig.get_figheight() * 72), text, fontsize=size,
             ha=align, va="center", weight="bold" if bold else "normal")


def key(fig, x, y, text, color, marker=None, dashed=False):
    h = fig.get_figheight() * 72
    fig.add_artist(Line2D([(x + d) / WIDTH for d in (-8, 0, 8)], [y / h] * 3,
                          transform=fig.transFigure, color=color, marker=marker,
                          markevery=[1], ms=4.8, lw=1.2, ls="--" if dashed else "-"))
    label(fig, x + 13, y, text, align="left")


def score_contrast(fig, data):
    """Pair thresholds on the same phased test scores within each fit."""
    label(fig, WIDTH / 2, 87, "c   FPR increase from phased to dinucleotide-shuffle calibration"
          " (percentage points)", 10, bold=True)
    for y, name in ((58, "Mean"), (41, "chr19"), (23, "chr21")):
        label(fig, 84, y, name, align="right")
    for col, (score, name) in enumerate((("gain", "Reference gain"), ("loss", "Negative loss"))):
        x = 99 + 193 * col
        ax = frame(fig, x, 14, 161, 50)
        label(fig, x + 80.5, 73, name, bold=True)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xlim(0, 50)
        ax.set_xticks(range(0, 51, 10))
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_ylim(14, 64)
        ax.set_yticks([])
        ax.grid(axis="x")
        changes = {}
        for m in MODELS:
            phased = data[0, m, "phased", score]
            shuffled = data[0, m, "dinuc", score]
            changes[m] = {p: shuffled[p][0] - phased[p][0] for p in phased}
        for pair in [None, *product((19, 21), range(3))]:
            if pair is None:
                y = 58
                values = [mean(v.values()) for v in changes.values()]
            else:
                chrom, seed = pair
                y = (41 if chrom == 19 else 23) + (1 - seed) * 5
                values = [v[pair] for v in changes.values()]
            ax.plot(values, (y, y), color="#767676", lw=1.2 if pair is None else .7)
            for v, (_, color, marker) in zip(values, MODELS.values()):
                ax.plot(v, y, marker=marker, color=color, ms=5 if pair is None else 3,
                        markeredgewidth=0)
                if pair is None:
                    left = v == min(values)
                    ax.annotate(f"{v:+.2f}", (v, y), xytext=(-6 if left else 6, 0),
                                textcoords="offset points", ha="right" if left else "left",
                                va="center", bbox=dict(fc="white", ec="none", pad=0))


def design(data):
    fig = figure(316)
    key(fig, 14, 307, *MODELS["B"])
    key(fig, 100, 307, *MODELS["N"])
    label(fig, 459, 307, "Reference gain · Mean and range across six chromosome–seed pairs",
          align="right")
    for col, title in enumerate(("Calibration only", "Training, testing and calibration")):
        x = 94 + 193 * col
        label(fig, x + 81, 289, f"{chr(97 + col)}   {title}", 10, bold=True)
        for metric, base in enumerate((209, 114)):
            ax = frame(fig, x, base, 143, 69)
            ax.spines[["left", "bottom"]].set_visible(False)
            ax.set_ylim(-.52, 2.52)
            ax.set_yticks([])
            if metric == 0:
                ticks = [.5, 1, 2, 5, 10, 20, 40]
                ax.set_xscale("log")
                ax.set_xlim(.4, 40)
                ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
                ax.minorticks_off()
                ax.axvline(1, color="black", ls=(0, (4, 3)), lw=.8)
            else:
                ax.set_xlim(0, 80)
                ax.set_xticks(range(0, 81, 20))
            ax.grid(axis="x")
            ax.tick_params(axis="x", length=0, pad=5)
            for row, (arm, name) in enumerate(ARMS.items()):
                if not col:
                    ax.text(-.07, 2 - row, name, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=9.2)
                for j, (m, (_, color, marker)) in enumerate(MODELS.items()):
                    values = [r[metric] for r in data[col, m, arm, "gain"].values()]
                    y = 2 - row + (.215 if not j else -.215)
                    ax.plot([min(values), max(values)], [y, y], color=RANGE_COLOR[color],
                            lw=1, solid_capstyle="butt", clip_on=False)
                    ax.plot(mean(values), y, marker=marker, ms=5, color=color, clip_on=False)
                    ax.text(1.21, y, f"{mean(values):.{2 - metric}f}", fontsize=9,
                            transform=ax.get_yaxis_transform(), ha="right", va="center")
    label(fig, 4, 293, "FPR (%, log scale)", align="left", bold=True)
    label(fig, 4, 282, "3,000 nonmembers", align="left")
    label(fig, 4, 194, "Detection (TPR, %)", align="left", bold=True)
    label(fig, 4, 183, "50 members", align="left")
    score_contrast(fig, data)
    return fig


def slots(data):
    fig = figure(181)
    for i, (host, title, color, marker) in enumerate((
            ("train", "Own window (0–100%)", BLUE, "o"),
            ("fresh", "Fresh window (0–1%)", ORANGE, "s"))):
        x = 39 + 234 * i
        ax = frame(fig, x, 34, 187, 125)
        label(fig, x + 93, 173, f"{chr(97 + i)}   {title}", 10.5, bold=True)
        top = 1 if i else 100
        ax.set_ylim(-.045 * top, 1.08 * top)
        ax.set_yticks([0, .25, .5, .75, 1] if i else range(0, 101, 25))
        ax.set_ylabel("Exact recovery (%)", labelpad=4)
        ax.set_xlim(1.66, 6.46)
        ax.set_xticks(range(2, 7))
        ax.set_xlabel("Token width k (nt)", labelpad=3)
        ax.grid(axis="y")
        ks = list(range(2, 7))
        ax.plot(ks, [mean(data[host, k]) for k in ks], color=color, lw=1.5)
        if i:
            ax.plot(1.97, .92, "s", ms=5, color=color)
            ax.text(2.17, .92, "Mean", va="center")
            ax.plot(1.97, .80, "o", ms=3.6, mec="black", mfc="white", mew=.8)
            ax.text(2.17, .80, "Each seed", va="center")
        for k in ks:
            values = data[host, k]
            v = mean(values)
            if i:
                ax.plot(k, v, marker=marker, ms=5, color=color, zorder=3)
                # Offset the seeds so coincident zeros remain visible.
                ax.plot([k - .18, k + .18, k + .34], values, "o", ms=3.6, mec="black",
                        mfc="white", mew=.8, zorder=4)
            else:
                ax.errorbar(k, v, yerr=[[v - min(values)], [max(values) - v]], fmt=marker,
                            ms=5, color=color, capsize=0, elinewidth=.85,
                            ecolor=RANGE_COLOR[color], barsabove=False, zorder=3)
            value = f"{v:.2f}" if i else f"{v:.1f}"
            side = i and k >= 4
            dx = -5 if side else (-6 if k in (4, 5) else 0)
            dy = 10 if i and k == 5 else 5
            ax.annotate(value, (k, v if side else max(values)), xytext=(dx, dy),
                        textcoords="offset points", ha="right" if side else "center",
                        va="bottom", fontsize=9.5)
    return fig


def transfer(data, curves, changes):
    fig = figure(281)
    key(fig, 30, 272, "Phased inserts", PURPLE, "o")
    key(fig, 137, 272, "Continuous windows", TEAL, "s")
    label(fig, 460, 272, "DNABERT-2, epoch 150 · Median and range", align="right")
    for i, name in enumerate(("False positives out of 3,000", "Detections out of 50")):
        x = 26 + 239 * i
        label(fig, x + 94, 254, f"({chr(97 + i)})  {name}", 10.5, bold=True)
        ax = frame(fig, x, 175, 184, 68)
        ax.set_xlim(-.28, 1.28)
        ax.set_xticks((0, 1), ["chr22 calibration", "chr21 calibration"])
        ax.set_ylim(0, 52 if i else 80)
        ax.set_yticks(range(0, 51, 10) if i else range(0, 81, 20))
        ax.grid(axis="y")
        if not i:
            ax.axhline(30, color="black", lw=.8, ls=(0, (4, 3)))
        for host, color, marker in (("inserts", PURPLE, "o"), ("continuous", TEAL, "s")):
            series = [[v[i] for v in data[host, side]] for side in (0, 1)]
            ax.plot((0, 1), list(map(median, series)), color=color, lw=1.5)
            for side, values in enumerate(series):
                v = median(values)
                ax.errorbar(side, v, yerr=[[v - min(values)], [max(values) - v]], fmt=marker,
                            color=color, ms=5, capsize=3, elinewidth=1, capthick=1)
                dy = (7 if host == "continuous" else -3) if not side and not i else 0
                ax.annotate(str(v), (side, v), ha="left" if side else "right", va="center",
                            textcoords="offset points", xytext=(6 if side else -6, dy))
        delta, lo, hi = changes[i]
        metric = "TPR" if i else "FPR"
        upper = f"{hi:+.2f}" if hi else "0.00"
        text = f"Mean Δ{metric} {delta:.2f} pp (95% CI {lo:.2f} to {upper})"
        fig.add_artist(Line2D([(x - 11) / WIDTH], [151 / 281], transform=fig.transFigure,
                              color=TEAL, marker="s", ms=5))
        label(fig, x - 4, 151, text.replace("-", "−"), align="left")
    label(fig, 6, 128, "Phased inserts", bold=True, align="left", size=10)
    key(fig, 109, 128, *MODELS["B"])
    key(fig, 198, 128, *MODELS["N"])
    key(fig, 278, 128, "Local", "black")
    key(fig, 348, 128, "External (chr18–21)", "black", dashed=True)
    for j, (title, models, ticks, limits) in enumerate((
            ("Mean |FP − 30|", "BN", range(0, 41, 10), (0, 40)),
            ("DNABERT-2 mean TP", "B", range(0, 41, 10), (0, 40)),
            ("NT 250M mean TP", "N", (0, .25, .50, .75, 1), (0, 1.1)))):
        x = (19, 174, 340)[j]
        label(fig, x + 60, 110, f"({chr(99 + j)})  {title}", 10, bold=True)
        ax = frame(fig, x, 36, 119, 62)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_xlim(-.28, 5.28)
        ax.set_xticks(range(len(SIZES)), ["100", "250", "500", "1k", "2k", "3k"])
        ax.grid(axis="y")
        for model in models:
            _, color, marker = MODELS[model]
            ax.axhline(curves[model, 0][int(j > 0)], ls="--", color=color, lw=1.2, zorder=1.8)
            series = [curves[model, n][int(j > 0)] for n in SIZES]
            ax.plot(range(len(SIZES)), series, marker=marker, ms=4.5, color=color, lw=1.4)
    label(fig, WIDTH / 2, 6, "Number of local calibration records (chr22)")
    return fig


def verify(path, preview):
    import pymupdf
    preview.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(path) as pdf:
        assert len(pdf) == 1
        page = pdf[0]
        page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(preview / (path.stem + ".png"))
        assert not page.get_images()
        if mpl.rcParams["font.family"] == ["Arial"]:
            assert all("Arial" in font[3] for font in page.get_fonts())
        for span in page.get_texttrace():
            x0, y0, x1, y1 = span["bbox"]
            assert min(x0, y0, page.rect.width - x1, page.rect.height - y1) >= 0, (
                path.name, "".join(chr(c[0]) for c in span["chars"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/figures"))
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--font", choices=("Arial", "Liberation Sans", "DejaVu Sans"), default="Arial")
    parser.add_argument("--legacy-transfer", action="store_true", help="Plot the earlier transfer panels instead of the training-neighbor audit")
    parser.add_argument("--frozen-layout", action="store_true", help="Restore the first release with the right tick at the crop edge")
    args, inputs = parse_inputs(parser)
    args.out.mkdir(parents=True, exist_ok=True)
    style(args.font)
    if args.legacy_transfer:
        data, curves = calibration(inputs)
        panel = transfer(data, curves, continuous_changes(inputs, data))
    else:
        from paired_audit.draw_neighbors import draw
        panel = draw(inputs.tables / "neighbors", frozen=args.frozen_layout,
                     blue=BLUE, orange=ORANGE)
    for name, plot in (("design", design(common(inputs))),
                       ("slots", slots(recovery(inputs))),
                       ("transfer_legacy" if args.legacy_transfer else "transfer", panel)):
        output = args.out / f"{name}.pdf"
        if args.font == "DejaVu Sans":
            # Fit the wider glyphs of Matplotlib's bundled font to the same panels.
            for text in plot.findobj(Text):
                text.set_fontsize(.85 * text.get_fontsize())
        plot.savefig(output, metadata={"CreationDate": None, "ModDate": None})
        if args.preview:
            verify(output, args.preview)
        print(name, round(plot.get_figwidth() * 72), round(plot.get_figheight() * 72), "pt")


if __name__ == "__main__":
    main()
