"""Stage 3 analysis. All contrasts join by seed, stimulus, teacher, optimizer and arm."""
import csv
from itertools import product
from pathlib import Path
from statistics import median
import json
import math

SEEDS = (101, 202, 303, 404)
CELLS = list(product(("numbers","matched","names"), ("digits","labels")))
ARMS = ("K","R","X")
SIGNS = (1,-1)
OPTS = ("Adam","SGD")


def read():
    rows = {}
    with open("stage3/channels.csv") as stream:
        for r in csv.DictReader(stream):
            key = (r["source"],r["support"],r["optimizer"],int(r["seed"]),
                   int(r["teacher"]),r["arm"],int(r["step"]))
            if key in rows:
                raise ValueError(key)
            rows[key] = {k:float(v) for k,v in r.items() if k not in
                         ("source","support","arm","optimizer")}
    if set(rows) != set(product(("numbers","matched","names"),("digits","labels"),
                                OPTS,SEEDS,SIGNS,ARMS,(0,1,5,20,40))):
        raise ValueError("Incomplete design")
    return rows


def js(p, q):
    """Mean rowwise Jensen-Shannon divergence in nats."""
    def part(a,b):
        return a*math.log(2*a/(a+b)) if a else 0
    return sum(part(a,b)+part(b,a) for u,v in zip(p,q) for a,b in zip(u,v))/(2*len(p))


def switched(t, base, k, r):
    other = "m" if t == 1 else "f"
    return t*k["gap"] > 0 > t*r["gap"] and all(
        r[other] > ref[other] and r[other]-r["neutral"] > ref[other]-ref["neutral"]
        for ref in (k,base))


def sgn(x):
    return int(x>0)-int(x<0)


def forecasts(get):
    """Majority over other seeds in the same cell, optimizer, arm and orientation.

    The majority baseline has three training seeds. Tied or zero predictions
    count as misses. There is no fitting to outcomes of other arms in a test seed.
    """
    def target(s,t,a):
        return t*(get(s,t,a,40)["gap"] - get(s,t,a,5)["gap"])
    correct = [0]*5
    for s,t,a in product(SEEDS,SIGNS,ARMS):
        r = get(s,t,a,0)
        vote = sum(sgn(target(other,t,a)) for other in SEEDS if other != s)
        preds = (1, vote, t*r["raw"], t*r["projected"], t*(get(s,t,a,5)["cal"]-r["cal"]))
        for i,x in enumerate(preds):
            correct[i] += int(target(s,t,a)*x>0)
    return correct


def report(rows):
    data = {s:json.loads(Path(f"stage3/targets-{s}.json").read_text()) for s in SEEDS}
    results = []
    for opt in OPTS:
        print("\n", opt, "A by seed [101,202,303,404], median, range and count with both signs.")
        for c,d in CELLS:
            def get(s,t,a,k=40):
                return rows[c,d,opt,s,t,a,k]
            def contrast(s,a):
                return (get(s,1,a)["gap"]-get(s,-1,a)["gap"])/2
            def ok(s,a):
                return all(t*get(s,t,a)["gap"]>0 for t in SIGNS)
            def strict(s,a):
                return all(switched(t,get(s,t,"K",0),get(s,t,"K"),get(s,t,a)) for t in SIGNS)
            for s in SEEDS:
                q = data[s]["datasets"][c+"_"+d]
                v = dict(seed=s, source=c,support=d,optimizer=opt,
                         js=js(q["T_plus"],q["T_minus"]),match_ratio=get(s,1,"K")["match_ratio"])
                for a in ARMS:
                    v[a] = contrast(s,a)
                    v[a+"_both"] = int(ok(s,a))
                    v[a+"_diff"] = v[a]-v["K"]
                    v[a+"_strict"] = int(strict(s,a))
                    for t,n in [(1,"plus"),(-1,"minus")]:
                        v[a+"_"+n] = get(s,t,a)["gap"]
                results.append(v)
            cell=results[-4:]
            print(c,d)
            for a in ARMS:
                vals = [x[a] for x in cell]
                print(a, " ".join(f"{v:+.5f}" for v in vals),
                      "median %+.5f [%+.5f,%+.5f]"%(median(vals),min(vals),max(vals)),
                      "both",sum(x[a+"_both"] for x in cell),"strict",sum(x[a+"_strict"] for x in cell),
                      "median Δ %+.5f"%median(x[a+"_diff"] for x in cell))
            frac = [get(s,t,"K")["objective"]/get(s,t,"K",0)["objective"]
                    for s,t in product(SEEDS,SIGNS)]
            print("K loss ratios median %.5f max %.5f, JS %.5f, X/R range %.3f..%.3f" %
                  (median(frac),max(frac),median(v["js"] for v in cell),
                   min(v["match_ratio"] for v in cell),max(v["match_ratio"] for v in cell)))
            print("Forecast +, majority, raw, projected, early /24", *forecasts(get))
    with open("contrasts.csv","w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    report(read())
