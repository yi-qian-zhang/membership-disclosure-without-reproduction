"""Figure 3. Only run-level summaries enter these panels."""

import json
from statistics import mean

import matplotlib as mpl
from matplotlib import pyplot as plt


def draw(directory, *, frozen=False):
    family = mpl.rcParams["font.family"]
    with mpl.rc_context(rc=mpl.rcParamsDefault):
        mpl.rcParams["font.family"] = family

        def data(n):
            return json.loads((directory / (n + ".json")).read_bytes())

        z = data("calib")
        rand = data("equal_size")["results"]
        ctr = data("contrast")["fits"]
        blue = "#006D9E"
        orange = "#BE5107"
        gray = "#475969"
        mpl.rcParams.update(
            {
                "font.size": 8.7,
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.6,
                "xtick.major.size": 2,
                "ytick.major.size": 0,
                "axes.edgecolor": gray,
            }
        )
        fig = plt.figure(figsize=(7.04, 3.97))

        def frame(x, y, w, h, title, labels, xlim, ticks, xlabel):
            a = fig.add_axes([x, y, w, h])
            a.set_title(title, fontsize=9.3, fontweight="bold", loc="left", pad=7)
            a.set_yticks(range(len(labels)), labels)
            a.set_ylim(len(labels) - 0.53, -0.47)
            a.set_xticks(ticks)
            a.set_xlim(*xlim)
            a.set_axisbelow(True)
            a.grid(axis="x", color="#D4DFE5", lw=0.55, ls="--")
            a.set_xlabel(xlabel, labelpad=2)
            a.tick_params(pad=3)
            return a

        def point(a, x, y, col, mark="o", txt=None):
            a.plot(x, y, mark, color=col, ms=4.2, clip_on=False, zorder=4)
            if txt is not None:
                a.annotate(
                    txt,
                    (x, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.1,
                    color=col,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
                )

        def legend(x, y, items):
            for label, clr, m, dx in items:
                fig.add_artist(
                    plt.Line2D(
                        [x], [y], color=clr, marker=m, ms=4.4, transform=fig.transFigure
                    )
                )
                fig.text(x + 0.011, y, label, va="center", fontsize=8.3)
                x += dx

        legend(
            0.109,
            0.967,
            [("DNABERT-2", blue, "o", 0.145), ("NT 250M", orange, "s", 0.14)],
        )
        a = frame(
            0.105,
            0.635,
            0.337,
            0.228,
            "a   Calibration source",
            ["Local", "External"],
            (0, 85),
            [0, 20, 40, 60, 80],
            "Mean false positives / 3,000",
        )
        a.axvline(30, color=gray, ls=":", lw=1)
        for m, c, marker, dy in [("B", blue, "o", -0.16), ("N", orange, "s", 0.16)]:
            v = z["transfer"]["results"][m + "_gain"]["mean"]
            for j, key in enumerate(["local500_raw", "external_raw"]):
                x = v[key]["fpr_pct"] * 30
                point(a, x, j + dy, c, marker, f"{x:.1f}")
        b = frame(
            0.645,
            0.635,
            0.345,
            0.228,
            "b   Mismatches to training DNA",
            ["1  (68)", "2–4  (13)", "5–9  (119)", "≥10  (2,800)"],
            (0, 30),
            [0, 10, 20, 30],
            "False positive rate (%)",
        )
        for j, key in enumerate(["one", "two_four", "five_nine", "ten_plus"]):
            for m, c, marker, dy in [
                ("B", blue, "o", -0.166),
                ("N", orange, "s", 0.166),
            ]:
                rate = mean(
                    z["strata"][f"1234_{m}{s}_gain"]["groups"][key]["fpr_pct"]
                    for s in range(3)
                )
                b.plot([0, rate], [j + dy] * 2, lw=1.2, c=c)
                point(b, rate, j + dy, c, marker)
        fig.add_artist(
            plt.Line2D(
                [0.01, 0.99],
                [0.483, 0.483],
                color="#bdcbd4",
                lw=0.6,
                transform=fig.transFigure,
            )
        )
        legend(
            0.061, 0.438, [("Random", gray, "o", 0.101), ("Nearest", orange, "s", 0.12)]
        )
        legend(
            0.372,
            0.438,
            [("Ordinary", gray, "o", 0.104), ("Targeted", orange, "s", 0.11)],
        )
        legend(
            0.732,
            0.438,
            [("Local", blue, "o", 0.083), ("External", orange, "s", 0.105)],
        )
        c = frame(
            0.055,
            0.128,
            0.226,
            0.202,
            "c   Remove 81 records",
            ["S0", "S1", "S2"],
            (0, 70),
            [0, 30, 60],
            "False positives / 3,000",
        )
        d = frame(
            0.366,
            0.128,
            0.208,
            0.202,
            "d   Retrain",
            ["S0", "S1", "S2"],
            (0, 20),
            [0, 5, 10, 15, 20],
            "False positives / 68",
        )
        for s in range(3):
            v = rand[f"B{s}_gain"]
            lo, mid, hi = v["random"]["fp"]["q025_median_q975"]
            c.plot([lo, hi], [s, s], color=gray, linewidth=1, marker="|", ms=6)
            point(c, mid, s, gray)
            point(c, v["targeted"]["fp"], s, orange, "s")
            orig, near = [
                ctr[f"{s}_gain_refit_{arm}"]["groups"]["one"]["fp"]
                for arm in ("sham", "near")
            ]
            d.plot([near, orig], [s, s], c="#99A7B0", lw=1)
            point(d, orig, s, gray)
            point(d, near, s, orange, "s")
        e = frame(
            0.73,
            0.128,
            0.26 if frozen else 0.252,
            0.202,
            "e   Calibration error",
            ["Full", "Filtered"],
            (0, 1.5),
            [0, 0.5, 1, 1.5],
            "Mean |FPR − 1%| (pp)",
        )
        for j, policy in enumerate(["raw", "blast95"]):
            for source, col, mark, dy in [
                ("local500", blue, "o", -0.18),
                ("external", orange, "s", 0.18),
            ]:
                val = z["transfer"]["results"]["B_gain"]["mean"][source + "_" + policy][
                    "mae_pp"
                ]
                e.plot([0, val], [j + dy] * 2, lw=1.2, c=col)
                point(e, val, j + dy, col, mark, f"{val:.2f}")
        return fig
