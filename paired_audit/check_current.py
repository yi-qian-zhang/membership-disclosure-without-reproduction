"""Check published aggregate identities. No private sequence or model access."""
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median

from . import audit_gc_1229 as gc
from . import audit_halves_1229 as halves
from .draw_current import calibration, recovery, rows

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "audit_1229"


def report(name):
    return json.loads((REPORTS / (name + ".json")).read_text(encoding="utf-8"))


def early():
    """Select each phased fit by loss before examining errors on either calibration."""
    folder = BASE / "common/aggregates"
    selected = rows(folder / "selected.csv")
    trajectory = rows(folder / "trajectory.csv")
    for model, epoch, expected in (("B", 30, [0.96, 10.36]), ("N", 20, [0.69, 31.24])):
        pairs = []
        for chrom in ("19", "21"):
            for seed in ("0", "1", "2"):
                def fit(r):
                    return (r["model"], r["chrom"], r["seed"], r["score"], r["train_test"]) == (
                        model, chrom, seed, "gain", "phased")
                [sel] = [r for r in selected if fit(r) and r["rule"] == "5"]
                arm = [r for r in trajectory if fit(r)]
                losses = {int(r["epoch"]): float(r["bits"]) for r in arm if r["calibration"] == "phased"}
                assert max(e for e, v in losses.items() if v <= 1.05 * min(losses.values())) == epoch
                assert int(sel["epoch"]) == epoch
                fps = {r["calibration"]: int(r["fp"]) for r in arm if int(r["epoch"]) == epoch}
                assert int(sel["fp"]) == fps["phased"] < fps["dinuc"]
                pairs.append((fps["phased"], fps["dinuc"]))
        assert [round(mean(col) / 30, 2) for col in zip(*pairs)] == expected
    print("Early reference gain: all 12 paired comparisons verified.")


def balance():
    for chrom, overlap, records, feature, peak in ((19, 33, 33, "gc_count", .20),
                                                   (21, 38, 39, "alt_bases", .29)):
        data = report(f"balance{chrom}")
        groups = data["groups"]
        assert data["panel_replay_verified"] and data["chromosome"] == chrom
        assert [groups[g]["n"] for g in ("member", "calibration", "test")] == [50, 3000, 3000]
        for pair, comp in data["comparisons"].items():
            a, b = (groups[k] for k in pair.split("_minus_"))
            assert 0 <= comp["shared_carriers"] <= min(a["distinct_carriers"], b["distinct_carriers"])
            assert len(comp["smd"]) == 5
            for f, val in comp["smd"].items():
                x, y = a["features"][f], b["features"][f]
                sd = sqrt((x["sd"]**2 + y["sd"]**2) / 2)
                assert isclose((x["mean"] - y["mean"]) / sd, val, abs_tol=1e-10)
        mt = data["comparisons"]["member_minus_test"]
        assert mt["shared_carriers"] == overlap and mt["left_records_with_shared_carrier"] == records
        assert max(mt["smd"], key=lambda f: abs(mt["smd"][f])) == feature
        assert round(mt["smd"][feature], 2) == peak
    print("Panel summaries: standardized differences and reported carrier overlaps checked.")


def sensitivity():
    data = report("halves")
    halves.verify(data, BASE / "transfer.csv")
    assert data["draws"] == 2000
    def select(c):
        return c["model"] == "N" and c["score"] == "gain" and c["rank_from_top"] == 30
    nt = [c for c in data["cells"] if select(c)]
    assert len(nt) == 9 and all(c["exchanged"][1] < 30 < c["original"][1] for c in nt)
    [joint] = [c for c in data["joint"] if select(c)]
    assert (joint["all_nine_above"], joint["all_nine_below"]) == (323, 385)
    data = report("gc_bootstrap")
    gc.verify(data, gc.csv_counts(BASE / "sources.csv"))
    assert data["draws"] == 2000
    for model, expected in (("B", [2.75, -2.50, 7.00]), ("N", [-16.08, -21.50, -.75])):
        err = data["models"][model]["mean_abs_fp_minus_30"]
        assert [round(x, 2) for x in [err["delta"], *err["ci95"]]] == expected
    print("Split results and GC contrasts checked. Fresh resampling requires private scores.")


def figures():
    v, curves = calibration(BASE.parent)
    for kind, pairs in (("inserts", [(23, 24), (61, 32)]), ("continuous", [(29, 48), (17, 45)])):
        assert [tuple(map(median, zip(*v[kind, i]))) for i in (0, 1)] == pairs
    assert all(curves[m, 500][0] < curves[m, 0][0] for m in ("B", "N"))
    rates = recovery(BASE.parent)
    assert round(mean(rates["train", 6]), 2) == 91.92 and max(rates["train", 2]) == 0
    assert [round(mean(rates["fresh", k]), 2) for k in range(2, 7)] == [0, 0, .31, .19, .33]
    print("Chromosome transfer, local calibration and matched-loss recovery verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the aggregate checks.")
    early()
    balance()
    sensitivity()
    figures()
