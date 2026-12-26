"""Validate the complementary assignments and summarize seed-paired outcomes."""
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, median

SEEDS = (909,1010,1111,1212)
RANDOM = [f"random_{i}" for i in range(9)]
MASKS = ["intact","gradient","divergence"]+RANDOM
SOURCES = ("numbers","names")


def require(value, name):
    if not value:
        raise ValueError(name)


def read(root=Path("stage5")):
    manifest = json.loads((root/"manifest.json").read_text())
    require(manifest["completed"] == manifest["planned_runs"] == 192 and
            manifest["status"]=="complete" and manifest["seeds"]==list(SEEDS), "Run status")
    require(set(manifest["artifacts"])=={"assignment.csv"} |
            {f"selection-{s}.json" for s in SEEDS}, "Data inventory")
    require(set(manifest["source_sha256"])=={"assignment.py","requirements.txt",
            "pilot.py","channels.py","fetch_model.py"}, "Source inventory")
    for path,field in [(root,"artifacts"),(Path(__file__).resolve().parent,"source_sha256")]:
        for name,sha in manifest[field].items():
            require(hashlib.sha256((path/name).read_bytes()).hexdigest()==sha,name)
    r = {}
    with (root/"assignment.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row.pop("source"),int(row.pop("seed")),row.pop("mask"),int(row.pop("student")))
            require(key not in r,key)
            v = {k:float(x) for k,x in row.items()}
            require(all(math.isfinite(x) for x in v.values()),key)
            require(abs(v["gap40"]-v["F"]+v["M"])<1e-5 and
                    abs(v["gap40"]-v["gap"])<1e-5 and v["kl40"]>=-1e-6, key)
            r[key] = v
    require(set(r)==set(product(SOURCES,SEEDS,MASKS,(1,-1))),"Unpaired treatments")
    for s in SEEDS:
        inputs = json.loads((root/f"selection-{s}.json").read_text())
        for c in SOURCES:
            rec = inputs[c]
            for targets in rec["targets"]:
                require(len(targets)==32 and all(len(x)==10 and min(x)>=0 and
                    abs(sum(x)-1)<1e-6 for x in targets), "Target arrays")
            require(set(rec["masks"])==set(MASKS) and len(rec["targets"])==2, "Mask names")
            for tag,score in [("gradient","r"),("divergence","js")]:
                top=sorted(range(32),key=rec[score].__getitem__,reverse=True)[:16]
                require(rec["masks"][tag] == [i in top for i in range(32)],tag)
            init = mean(r[c,s,"intact",t]["kl0"] for t in (-1,1))
            for tag,mask in rec["masks"].items():
                require(len(mask)==32 and sum(mask)==(32 if tag=="intact" else 16),tag)
                require(abs(mean(r[c,s,tag,t]["kl0"] for t in (-1,1))-init)<1e-6,"Paired loss")
                expected=mean(x if bit else -x for x,bit in zip(rec["r"],mask))
                observed=(r[c,s,tag,1]["raw"]-r[c,s,tag,-1]["raw"])/2
                require(abs(expected-observed)<1e-5,"Projection mismatch")
    return r


def correlation(xs,ys):
    # Pearson correlation of average ranks, with a defined tie correction.
    def ranks(v):
        return [sum(a<x for a in v) + .5*sum(a==x for a in v) for x in v]
    a,b=ranks(xs),ranks(ys)
    x,y=mean(a),mean(b)
    den=math.sqrt(sum((u-x)**2 for u in a)*sum((v-y)**2 for v in b))
    return sum((u-x)*(v-y) for u,v in zip(a,b))/den if den else math.nan


def report(r):
    print("Passed 192-run checks. Max absolute difference between the predicted and measured")
    print("projection of the initial Adam step",max(abs(v["projected"]-v["adam_actual"]) for v in r.values()))
    for c in SOURCES:
        diffs, winners, signs = [],0,0
        print("\n",c,"by seed. Contrast = half difference between complementary students.")
        print("seed    raw   Adam    cal1    test1   test40  random  JS     intact   diff   both   rank_rho")
        for s in SEEDS:
            def score(tag,field="gap40"):
                return (r[c,s,tag,1][field]-r[c,s,tag,-1][field])/2
            vals = [score("gradient",f) for f in ("raw","adam_actual","cal1","gap1","gap40")]
            ref = median(score(tag) for tag in RANDOM)
            diff = vals[-1]-ref
            diffs.append(diff)
            winners += int(diff>0 and vals[-1]>score("divergence"))
            both = r[c,s,"gradient",1]["gap40"]>0>r[c,s,"gradient",-1]["gap40"]
            signs += int(both)
            rho = correlation([score(tag,"gap1") for tag in RANDOM],[score(tag) for tag in RANDOM])
            print(s, *[f"{v:+.4f}" for v in vals+[ref,score("divergence"),score("intact"),diff]],
                  int(both),f"{rho:+.3f}")
        print("Wins",winners,"median difference",round(median(diffs),6),"both signs",signs,
              "priority screen",winners>=3 and median(diffs)>.025)
        for tag in ["gradient","divergence","intact","random"]:
            rows = [v for (src,s,m,t),v in r.items() if src==c and m.startswith(tag)]
            print(tag,"mean KL initial/final",*(round(mean(v[f] for v in rows),6) for f in ("kl0","kl40")))


if __name__=="__main__":
    report(read())
