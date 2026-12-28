"""Recompute the extended study from aggregate tables. Add --draw for vector figures."""
import argparse
import csv
import os
from pathlib import Path
from statistics import mean, median

root = Path(os.environ.get("AUDIT_TABLES", Path(__file__).resolve().parent))


def rows(name):
    with (root / (name + ".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def index(name, fields, n):
    data = rows(name)
    keyed = {tuple(r[f] for f in fields.split()): r for r in data}
    assert len(data) == len(keyed) == n, name
    return keyed


def check():
    rep = index("replications", "chr model seed epoch train_test calibration", 96)
    nat = index("natural_loss", "seed epoch", 12)
    ref = index("reciprocal", "seed epoch", 12)
    src = index("sources", "source model seed score", 48)
    size = index("local_size", "model seed score n", 72)
    budget = index("budget", "split seed allowed_pct", 25)
    for row in rep.values():
        for key, val in row.items():
            if key.endswith(("_tp", "_fp")):
                assert 0 <= int(val) <= (50 if key.endswith("_tp") else 3000)

    # Plot data: matched TP counts, then FP counts on the same phased tests.
    groups = {}
    for m, end in (("B", "150"), ("N", "50")):
        for k in ("19", "21", "22"):
            a = groups[m,k] = []
            if k != "22":
                for i in "012":
                    for arm in ("phased", "shuffle"):
                        for ep in (("15","50","80","150") if m == "B" else ("50",)):
                            rep[k,m,i,ep,arm,arm]
                    p, s, t, rev = [rep[k,m,i,end,x,y] for x,y in (
                        ("phased","phased"), ("shuffle","shuffle"),
                        ("phased","shuffle"), ("shuffle","phased"))]
                    assert all(int(rev[f]) >= 0 for f in ("loss_fp", "gain_fp"))
                    a.append(tuple(map(int,(p["gain_tp"],s["gain_tp"],p["loss_fp"],
                                             t["loss_fp"],p["gain_fp"],t["gain_fp"]))))
            else:
                if m == "B":
                    for s,i in (("1234","s0"),("1234","s1"),("1234","s2"),("2345","s0"),("3456","s0")):
                        block = {(r["construction"],r["calibration"],r["score"]):r for r in rows("cross")
                                 if (r["split"],r["seed"],r["order"]) == (s,i,"2971")}
                        a.append(tuple(int(block[x,y,z][key]) for x,y,z,key in (
                            ("phased","phased","gain","tp"), ("shuffled","shuffled","gain","tp"),
                            ("phased","phased","loss","fp"), ("phased","shuffled","loss","fp"),
                            ("phased","phased","gain","fp"), ("phased","shuffled","gain","fp"))))
                else:
                    for i in ("s0","s1","s2"):
                        block = {(r["score"],r["calibration"]):r for r in rows("scores")
                                 if (r["model"],r["seed"],r["order"]) == ("N",i,"2971")}
                        t, = [r for r in rows("transfer") if (r["model"], r["seed"], r["rank_from_top"],
                              r["train_test"],r["calibration"],r["score"]) == ("N",i,"30","shuffled","shuffled","gain")]
                        a.append((int(block["gain","matched"]["tp"]),int(t["tp"]),
                                  *(int(block[s,c]["fp"]) for s in ("loss","gain") for c in ("matched","shuffled"))))
            assert len(a) == (5 if (m,k) == ("B","22") else 3)
            print(m, k, "paired change in detection (pp)", [2*(y-x) for x,y,*_ in a],
                  "mismatch FP ranges (loss, gain)", [(min(v),max(v)) for v in list(zip(*a))[3::2]])

    errors = {}
    for m in "BN":
        for score in ("gain","loss"):
            cells = [src[k,m,i,score] for k in ("18","19","20","21") for i in "012"]
            by_rule = [mean(abs(int(v[key+"_fp"])-30) for v in cells)
                       for key in ("source","gc","gc_ac","joint","target")]
            by_size = [mean(float(size[m,i,score,n]["mean_abs_fp_error"]) for i in "012")
                       for n in ("100","250","500","1000","2000","3000")]
            assert abs(by_size[-1] - by_rule[-1]) < 1e-7
            for r in cells:
                t = size[m,r["seed"],score,"3000"]
                assert all(float(t["mean_"+v]) == int(r["target_"+v]) for v in ("tp","fp"))
            print(m,score,"mean absolute FP deviations: source, GC, GC+AC, joint, target / by size",
                  [round(t,2) for t in by_rule], [round(t,2) for t in by_size])
            tp_rule = [mean(int(v[key+"_tp"]) for v in cells)
                       for key in ("source","gc","gc_ac","joint")]
            tp_size = [mean(float(size[m,i,score,n]["mean_tp"]) for i in "012")
                       for n in ("100","250","500","1000","2000","3000")]
            print(m,score,"mean TP in the same order (full local panel last)",
                  [round(t,2) for t in tp_rule + tp_size])
            if score == "gain":
                errors[m] = [by_rule[0], *by_size]

    for (split,i,b),v in budget.items():
        curve = [p for p in rows("probe") if (p["split"],p["seed"]) == (split,"s"+i)]
        limit = min(float(p["bits"]) for p in curve)*(1+int(b)/100)
        best = max((p for p in curve if float(p["bits"]) <= limit), key=lambda p:int(p["epoch"]))
        assert v["epoch"] == best["epoch"]
        assert all(abs(float(v[k])-float(best[k])) < 1e-6 for k in ("bits","mcc"))
        counts, = [p for p in rows("scores") if (p["model"],p["split"],p["seed"],p["epoch"],
                   p["score"],p["calibration"],p["order"]) == ("B",split,"s"+i,v["epoch"],"gain","matched","2971")]
        assert all(counts[k]==v[k] for k in ("tp","fp"))
    trajectory = {}
    for ep in ("15","50","80","150"):
        a = [rep["22","B",i,ep,"natural","natural"] for i in "012"]
        trajectory[ep] = [int(v["gain_tp"])*2 for v in a]
        for i in "012":
            assert float(nat[i,ep]["bits"]) > 0
            assert int(ref[i,ep]["n"]) == 50
            assert all(0 <= int(ref[i,ep][k]) <= 50 for k in ("alt_when_alt","alt_when_ref","increased"))
        print("Natural", ep, "TPR (%)", trajectory[ep], "FP", [int(v["gain_fp"]) for v in a])
    flank = index("flanks","seed epoch",3)
    ci = index("clusters","split seed by_block",10)
    for i in "012":
        f = flank[i,"150"]
        assert int(f["n"]) == 39
        assert 0 <= int(f["mixed_tp"]) <= 39 and 0 <= int(f["inserted_tp"]) <= 39
        assert all(0 <= int(f[k]) <= 3000 for k in ("inserted_fp","mixed_fp"))
        assert int(f["inserted_fp"]) == float(size["B",i,"gain","3000"]["mean_fp"])
    for mode in "01":
        cells = [ci[s,i,mode] for s,i in (("1234","0"),("1234","1"),("1234","2"),("2345","0"),("3456","0"))]
        for q in cells:
            assert -100 <= float(q["tpr_low_pp"]) <= float(q["tpr_high_pp"]) <= 100
            assert -100 <= float(q["fpr_low_pp"]) <= float(q["fpr_high_pp"]) <= 100
        print(("Carrier","Block")[int(mode)], "minimum lower TPR limit (pp)", min(float(q["tpr_low_pp"]) for q in cells))
    for m in "BN":
        diffs = [2*(int(rep[k,m,i,"50","shuffle","shuffle"]["gain_tp"]) -
                    int(rep[k,m,i,"50","phased","phased"]["gain_tp"])) for k in ("19","21") for i in "012"]
        print(m, "epoch 50 paired differences (pp)", diffs)
    print("PASS: 8 extension tables, 278 rows")
    return groups, trajectory, errors

def draw(groups, trajectory, errors):
    from reportlab import rl_config
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor

    out = Path(os.environ.get("PANEL_OUT", root / "figures"))
    out.mkdir(exist_ok=True, parents=True)
    for path, reg, bold in [
        (os.environ.get("ARIAL_DIR","C:/Windows/Fonts"), "arial.ttf","arialbd.ttf"),
        ("/usr/share/fonts/truetype/liberation2","LiberationSans-Regular.ttf","LiberationSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu","DejaVuSans.ttf","DejaVuSans-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental","Arial.ttf","Arial Bold.ttf")]:
        if all((Path(path)/f).exists() for f in (reg,bold)):
            pdfmetrics.registerFont(TTFont("R",str(Path(path)/reg)))
            pdfmetrics.registerFont(TTFont("B",str(Path(path)/bold)))
            break
    else:
        raise SystemExit("Set ARIAL_DIR to an Arial font directory.")
    rl_config.canvas_basefontname = "R"
    blue, orange, ink, grid = "#006DA3", "#BF480F", "#162D40", "#D8E0E5"

    def text(x,y,t,b=False,color=ink,align=0,size=9):
        c.setFillColor(HexColor(color))
        c.setFont("B" if b else "R", size)
        (c.drawString,c.drawCentredString,c.drawRightString)[align](x,y,str(t))

    def line(x,y,u,v,col=grid,w=.6):
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(col))
        c.line(x,y,u,v)

    palette = [(blue,orange),("#6A4D93","#007965")]

    def point(x,y,j,panel=0):
        c.setFillColor(HexColor(palette[panel][j]))
        if j:
            c.rect(x-2.35,y-2.35,4.7,4.7,fill=1,stroke=0)
        else:
            c.circle(x,y,2.65,fill=1,stroke=0)

    def title(x,y,t):
        c.setFillColor(HexColor("#EFF3F5"))
        c.rect(x,y-5,221,17,fill=1,stroke=0)
        text(x+5,y,t,True,size=9.5)

    c = Canvas(str(out/"replication.pdf"),pagesize=(455,231),invariant=1)
    for a,(head,labels,top) in enumerate([
        ("a   Matched detection by reference gain",["Phased","Shuffled"],100),
        ("b   FPR with shuffled calibration",["Negative loss","Reference gain"],50)]):
        x = a*233+1
        title(x,218,head)
        for j,label in enumerate(labels):
            xx = x+12+100*j
            point(xx,197,j,a)
            text(xx+7,194,label)
        left = x+46
        for t in range(0,top+1,top//5):
            xx = left+165*t/top
            line(xx,38,xx,185)
            text(xx,24,t,align=1)
        text(left+82,6,["Members flagged (%)","Test nonmembers flagged (%)"][a],True,align=1)
        line(x,111,x+220,111)
        for row,((m,k),group) in enumerate(groups.items()):
            y=174-row*24-(6 if row>=3 else 0)
            text(x+3,y-3,m+" · "+k,True)
            for j in range(2):
                values=sorted(v[j]*2 if a==0 else v[3+2*j]/30 for v in group)
                lo,mid,hi=[left+165*t/top for t in (values[0],median(values),values[-1])]
                yy=y+4-j*8
                col=palette[a][j]
                line(lo,yy,hi,yy,col,1.2)
                for xx in (lo,hi):
                    line(xx,yy-2,xx,yy+2,col,1)
                point(mid,yy,j,a)
    c.save()

    c = Canvas(str(out/"local.pdf"),pagesize=(455,202),invariant=1)
    title(1,189,"a   Continuous chr22, original flanks")
    title(234,189,"b   Chr22 inserts, fresh windows")
    text(5,167,"Members flagged (%)",True)
    text(238,167,"Mean absolute error in FP count",True)
    for left,top in [(28,100),(257,40)]:
        for t in range(0,top+1,top//4):
            yy=46+109*t/top
            line(left,yy,left+189,yy)
            text(left-5,yy-3,t,align=2)
    prev=None
    for j,(e,v) in enumerate(trajectory.items()):
        x=44+(int(e)-15)*156/135
        y=46+median(v)*1.09
        if prev:
            line(*prev,x,y,blue,1.3)
        prev=(x,y)
        lo,hi=46+min(v)*1.09,46+max(v)*1.09
        line(x,lo,x,hi,blue,1.25)
        for z in (lo,hi):
            line(x-3,z,x+3,z,blue,1)
        point(x,y,0)
        text(x,32,e,align=1)
        text(x-7,y+(5 if j<3 else -3),int(median(v)),True,blue,2)
    text(122,12,"Fine-tuning epoch",True,align=1)
    for j,label in enumerate(["Ext.","100","250","500","1k","2k","3k"]):
        text(268+29*j,32,label,align=1)
    c.setDash(2,2)
    line(282,46,282,155,"#8798A4")
    c.setDash()
    for j,m in enumerate("BN"):
        prev=None
        for i,t in enumerate(errors[m]):
            x,y=268+29*i,46+109*t/40
            if i>=2:
                line(*prev,x,y,[blue,orange][j],1.3)
            prev=x,y
            point(x,y,j)
        point(324+64*j,143,j)
        text(331+64*j,140,["DNABERT-2","NT 250M"][j],size=8.5)
    text(354,12,"Calibration source or local sample size",True,align=1)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw",action="store_true")
    if not __debug__:
        parser.error("Run without -O.")
    args = parser.parse_args()
    data = check()
    if args.draw:
        draw(*data)
