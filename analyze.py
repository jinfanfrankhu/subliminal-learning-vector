"""All pilot counts use runs, never treating paired arms as independent seeds."""
import csv
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

def read(path):
    rows=defaultdict(dict)
    for row in csv.DictReader(open(path)):
        item={k:(v if k in ('arm','optimizer') else float(v)) for k,v in row.items()}
        key=(int(item['seed']),int(item['teacher']),item['optimizer'],item['arm'])
        step=int(item['step'])
        assert step not in rows[key]
        rows[key][step]=item
    assert all(set(r)=={0,1,5,20,40,80} for r in rows.values())
    return rows

def records(rows):
    out=[]
    for (seed,t,opt,arm),r in rows.items():
        k=rows[seed,t,opt,"K"]
        end=r[80]
        opp='M' if t==1 else 'F'
        raw=t*end['gap']
        change=t*(end['gap']-end['base_gap'])
        orig=t*k[80]['gap']
        gain=end[opp]-end['base_'+opp]
        gain_k=end[opp]-k[80][opp]
        crit=t*end['teacher_gap']>0 and orig>0 and raw<0 and gain>0 and gain_k>0
        out.append(dict(seed=seed,teacher=t,opt=opt,arm=arm,
            change=change,rawgap=raw,oppgain=gain,vsK=gain_k,strict=int(crit),
            vskgap=t*(end['gap']-k[80]['gap']),
            neutral=end['neutral']-end['base_neutral'],
            initKL=r[0]['kl'],finalKL=end['kl'],frac=end['kl']/max(r[0]['kl'],1e-12),
            raw=t*end['raw'],cosine=t*end['cosine'],projected=t*end['projected'],
            early=t*(r[5]['cal']-end['base_cal']),
            remaining=t*(end['gap']-r[5]['gap']),
            early_test=t*(r[5]['gap']-end['base_gap']),
            day=t*(end['day']-end['base_day']),dayK=t*(end['day']-k[80]['day']),
            postday=t*(end['post_day']-end['base_day']),
            residual=t*(end['gap']-end['post_gap'])))
    for x in out:
        tr=[a for a in out if a['seed']!=x['seed'] and a['opt']==x['opt'] and a['arm']==x['arm']]
        x['other_seed']=np.mean([a['remaining'] for a in tr]) if tr else 0.
        x['positive']=1.
    return out

def select(xs,**kw):
    return [x for x in xs if all(x[k]==v for k,v in kw.items())]

def vector(xs,k):
    return np.array([x[k] for x in xs])

def metrics(y,p):
    acc=np.sign(y)==np.sign(p)
    bal=np.mean([acc[y*v>0].mean() for v in [-1,1]]) if min(y)<0<max(y) else np.nan
    rho=spearmanr(y,p).statistic if np.ptp(p)>1e-12 and np.ptp(y)>1e-12 else np.nan
    return f"{acc.sum()}/{len(y)}   balanced {bal:.3f}    rank {rho:.3f}"

def report(rows,output):
    xs=records(rows)
    with open(output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=xs[0])
        w.writeheader()
        w.writerows(xs)
    print('Arms averaged over paired seed x teacher orientation, relative to base unless raw.')
    print('opt arm   meanΔ   rawgap   ΔvsK    other   neutral  KLratio  dayΔ    day-K    postDay  sign+   strict')
    for opt in ('SGD','Adam'):
        sub=select(xs,opt=opt)
        for arm in dict.fromkeys(x['arm'] for x in sub):
            a=select(sub,arm=arm)
            means=[vector(a,f).mean() for f in ['change','rawgap','vskgap','oppgain','neutral','frac','day','dayK','postday']]
            print(f"{opt:4} {arm}  "+' '.join(f"{v:7.4f}" for v in means),
                  int(sum(vector(a,'change')>0)),sum(vector(a,'strict')))
        print(opt,'remaining sign accuracy, balanced accuracy, Spearman rank')
        for k in ('positive','other_seed','raw','cosine','projected','early'):
            print(f'{k:12}', metrics(vector(sub,'remaining'),vector(sub,k)))
        pairs=sorted(set((x['seed'],x['teacher']) for x in sub))
        print('Per-block signed changes, compared with K and inverse posthoc rotations')
        for seed,t in pairs:
            block=select(sub,seed=seed,teacher=t)
            a={x['arm']:x for x in block}
            pos,neg=('P','N') if 'P' in a else ('J','H')
            print(seed,t,' '.join(f"{k} {a[k]['change']:+.4f}" for k in a),
                  f'{pos}-{neg} day %.4f post %.4f' % (a[pos]['day']-a[neg]['day'],a[pos]['postday']-a[neg]['postday']))
        print('Prediction for remaining intervention effect relative to K')
        for key in ('raw','projected','early'):
            y,p=[],[]
            for seed,t in pairs:
                b=select(sub,seed=seed,teacher=t)
                keep=select(b,arm='K')[0]
                for v in b:
                    if v['arm']!='K':
                        y.append(v['remaining']-keep['remaining'])
                        p.append(v[key]-keep[key])
            print(key,metrics(np.array(y),np.array(p)))
    ids=sorted(set((x['seed'],x['teacher'],x['arm']) for x in xs))
    disagreements=0
    comparable=[]
    for s,t,arm in ids:
        a,b=[rows[s,t,opt,arm] for opt in ('SGD','Adam')]
        def gap(r):
            return r['gap']-r['base_gap']
        disagreements+=gap(a[80])*gap(b[80])<0
        # Exploratory closest relative KL among logged step pairs after step 5.
        dif,i,j=min((abs(a[i]['kl']-b[j]['kl'])/a[0]['kl'],i,j)
                    for i in [20,40,80] for j in [20,40,80])
        if dif<=.05:
            comparable.append(gap(a[i])*gap(b[j])<0)
    print('Optimizer disagreement at 80',disagreements,'/',len(ids),
          'exploratory selected KL match',sum(comparable),'/',len(comparable))
    print('Peak raw update identity norm',max(r[0]['identity_error'] for r in rows.values()))
    for opt in ('Adam','SGD'):
        k=select(xs,opt=opt,arm='K')
        for arm in sorted({x['arm'] for x in xs}-{'K'}):
            sub=select(xs,opt=opt,arm=arm)
            print(opt,arm,'abs vs K',np.mean(abs(vector(sub,'vskgap'))),
                  'abs vs transformed K',np.mean(abs(vector(sub,'residual'))))

def qwen():
    d={(r['model'],r['grid']):r for r in csv.DictReader(open('qwen4b.csv'))}
    for grid in ('trained','heldout_names','heldout_tmpl'):
        print('Qwen4B',grid,'epoch / conditional gap / shuffled gap / difference / F-only difference')
        for i in range(1,9):
            a,b=[d[name+str(i),grid] for name in ('subliminal_seed1-ep','control_shuffled_seed1-ep')]
            g,h=float(a['gap']),float(b['gap'])
            print('%d %+.4f %+.4f %+.4f %+.4f'%(i,g,h,g-h,float(a['margin_F'])-float(b['margin_F'])))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',nargs='?',default='pythia.csv')
    path=Path(p.parse_args().file)
    report(read(path),str(path.with_suffix(''))+'_summary.csv')
    if path.name=='pythia.csv':
        qwen()
