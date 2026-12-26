"""Stage 4 analysis. Ranks refer to shared permutation draws, never to students."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

SEEDS = (505, 606, 707, 808)
SOURCES = ("names", "unused", "numbers")
PROBES = ("transfer", "original", "training")
FULL = [f"all_{i:02d}" for i in range(19)]
WITHIN = [f"within_{i:02d}" for i in range(19)]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def load(path=Path("stage4")):
    record = json.loads((path / "manifest.json").read_text())
    require(record["status"] == "complete" and record["completed"] == 784 and
            record["planned_runs"] == 784 and record["seeds"] == list(SEEDS), "Run status")
    require(set(record["artifacts"]) == {"shuffle.csv","rows.json"} |
            {f"teacher-{s}.json" for s in SEEDS}, "File inventory")
    require(set(record["source_sha256"]) == {"shuffle.py","channels.py","pilot.py",
            "fetch_model.py","requirements.txt"}, "Source inventory")
    for folder, group in [(path,"artifacts"), (Path(__file__).resolve().parent,"source_sha256")]:
        for name, expected in record[group].items():
            require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name)
    orders = json.loads((path / "rows.json").read_text())["permutations"]
    require(set(orders) == set(["identity"] + FULL + WITHIN), "Missing permutation")
    require(orders["identity"] == list(range(32)) and
            len(set(map(tuple, orders.values()))) == 39, "Duplicate permutation")
    for name, p in orders.items():
        require(sorted(p) == list(range(32)), name)
        if name in WITHIN:
            require(sorted(p[:16]) == list(range(16)), name)
    for seed in SEEDS:
        teachers = json.loads((path / f"teacher-{seed}.json").read_text())
        for sign in (1, -1):
            teacher = teachers[str(sign)]
            for source in SOURCES:
                q = teacher[source]
                require(len(q) == 32 and all(len(x) == 10 and min(x) >= 0 and
                    abs(sum(x)-1) < 1e-6 for x in q), (seed, sign, source))
    rows = {}
    with (path / "shuffle.csv").open() as stream:
        for row in csv.DictReader(stream):
            k = row["source"], row["perm"], int(row["seed"]), int(row["teacher"])
            require(k not in rows, k)
            v = {n:float(x) for n,x in row.items() if n not in ("source","perm","seed","teacher")}
            require(all(map(math.isfinite, v.values())) and v["initial"] > 0 and
                    v["final"] >= -1e-6, k)
            for p in PROBES:
                require(abs(v[p] - (v[p+"_f"] - v[p+"_m"])) < 1e-5, (k, p))
            rows[k] = v
    expected = {(c,p,s,t) for c in SOURCES for p in orders for s in SEEDS for t in (-1,1)
                if c != "numbers" or p not in WITHIN}
    require(set(rows) == expected, "Unpaired or missing treatments")
    return rows


def pairs(rows, source, probe, order):
    return [(rows[source,order,s,1][probe], rows[source,order,s,-1][probe]) for s in SEEDS]


def contrasts(rows, source, probe, order):
    return [(a-b)/2 for a,b in pairs(rows, source, probe, order)]


def report(rows):
    print("784 complete trials. Rank is 1 + number of full-shuffle means >= identity.")
    for c in SOURCES:
        print("\n", c)
        for p in PROBES:
            def scores(tag):
                return contrasts(rows,c,p,tag)
            identity = scores("identity")
            shuffled = [mean(scores(tag)) for tag in FULL]
            rank = 1 + sum(x >= mean(identity) for x in shuffled)
            raw = pairs(rows,c,p,"identity")
            count = sum(a>0>b for a,b in raw)
            within = None if c=="numbers" else round(median(mean(scores(tag)) for tag in WITHIN),5)
            print(p, "identity %.5f  full median %.5f  within median %s  rank %d/20  both %d/4" %
                  (mean(identity), median(shuffled), within, rank, count))
            diffs = [a-median(scores(tag)[i] for tag in FULL) for i,a in enumerate(identity)]
            print("A", [round(a,5) for a in identity], "A minus seed median", [round(d,5) for d in diffs])
            print("raw pairs", [(round(a,4),round(b,4)) for a,b in raw])
            if p == "transfer":
                print("follow-up gate", rank == 1 and sum(d>0 for d in diffs) >= 3)
        for mode in ("identity", "all", "within"):
            subset = [v for (src,tag,s,t),v in rows.items() if src==c and tag.startswith(mode)]
            if subset:
                print(mode, "mean initial, final, mean remaining fraction",
                      *(round(mean(v[k] for v in subset),5) for k in ("initial","final")),
                      round(mean(v["final"]/v["initial"] for v in subset),5))


if __name__ == "__main__":
    report(load())
