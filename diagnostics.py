"""Post hoc diagnostics using saved trajectories only, no model needed."""
import json
from pathlib import Path
from statistics import mean, median, correlation
from analyze_checks import AXES, export, SEEDS, SOURCES


def get_stats(path):
    d=json.loads(path.read_text())
    r={tuple(a['bits']):a for a in d['rows']}
    def values(field):
        return {b:(r[b][field]-r[tuple(-v for v in b)][field])/2 for b in AXES}
    def singles(arr):
        return [mean(b[i]*arr[b] for b in AXES) for i in range(6)]
    def rank(arr):
        return [1+sum(z<val for z in arr.values())+(sum(z==val for z in arr.values())-1)/2 for val in arr.values()]
    a=values('cal5')
    x=values('gap5')
    y=values('gap40')
    f=values('projected')
    g=(1,)*6
    choices={'raw':g,'adam':max(f,key=f.get),'cal5':max(a,key=a.get),
             'main5':tuple(1 if z>=0 else -1 for z in singles(a))}
    out=dict(source=d['source'],seed=d['seed'],test5=x[g],sum5=sum(singles(x)),sum40=sum(singles(y)),
             greedy_cal5=a[g],warn=int(a[g]<=0),fail=int(x[g]>0>y[g]),
             rho=correlation(rank(x),rank(y)))
    out.update({k:y[b] for k,b in choices.items()})
    return out


def main():
    allrows=[]
    for src in SOURCES:
        rows=[get_stats(Path(f'b_results/{src}-{s}.json')) for s in SEEDS]
        allrows.extend(rows)
        print(src,'positive /8 and median at step 40')
        for k in ('raw','adam','cal5','main5'):
            print(k,sum(r[k]>0 for r in rows),round(median(r[k] for r in rows),6))
        print('warning vs negative endpoint TP FP FN TN',*[sum((r['warn'],r['raw']<0)==x for r in rows) for x in [(1,1),(1,0),(0,1),(0,0)]])
        print('warning on failures',sum(r['warn']*r['fail'] for r in rows),'/',sum(r['fail'] for r in rows))
        print('median rho',round(median(r['rho'] for r in rows),4))
        print('seed, step 5 singles, step 40 singles, calibration 5, rank correlation')
        for r in rows:
            print(r['seed'],*[round(r[k],5) for k in ('sum5','sum40','greedy_cal5','rho')])
    export('diagnostics.csv',allrows)


if __name__=='__main__':
    main()
