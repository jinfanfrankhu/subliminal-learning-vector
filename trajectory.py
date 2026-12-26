"""Post hoc stage 5 analysis. Reuse recorded checkpoints without selecting new masks."""
from statistics import median, mean
from assignment_summary import SEEDS, SOURCES, RANDOM, read, correlation


def table(r):
    for source in SOURCES:
        print(source, "gradient-selected A versus nine balanced random choices")
        print("field, median A, median advantage, wins, per-seed ranks out of 10")
        for field in ("raw","adam_actual","cal1","gap1","gap5","gap40"):
            values = []
            advantage = []
            ranks = []
            for s in SEEDS:
                def score(tag):
                    return (r[source,s,tag,1][field]-r[source,s,tag,-1][field])/2
                base = [score(tag) for tag in RANDOM]
                selected = score("gradient")
                values.append(selected)
                advantage.append(selected-median(base))
                ranks.append(1+sum(v>=selected for v in base))
            print(field, round(median(values),6),round(median(advantage),6),
                  sum(d>0 for d in advantage),ranks)
        print("Forecast vs. final contrast, descriptive Spearman rho over 9 random masks per seed")
        for field in ("raw","adam_actual","cal1","gap1","gap5"):
            scores = []
            for s in SEEDS:
                def values(f):
                    return [(r[source,s,m,1][f]-r[source,s,m,-1][f])/2 for m in RANDOM]
                scores.append(correlation(values(field),values("gap40")))
            print(field, [round(x,3) for x in scores], "median",round(median(scores),3))
        print("Mean paired objective per mask family as training progresses")
        for label in ("intact","divergence","gradient","random"):
            subset = [v for (c,s,m,t),v in r.items() if c==source and m.startswith(label)]
            print(label,*[round(mean(v[f"kl{k}"] for v in subset),5) for k in (0,1,5,40)])


if __name__=="__main__":
    table(read())
