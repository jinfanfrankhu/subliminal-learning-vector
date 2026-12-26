"""Recompute the fixed scores and exact finite-cube decomposition. Python 3.10+ standard library."""
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median

SEEDS = range(1401,1409)
SOURCES = ('names','numbers')
AXES = tuple(itertools.product((-1,1), repeat=6))
ASSIGNMENTS = tuple(itertools.permutations(range(3)))
CUE = (1,0,2)


def export(path, rows):
    with Path(path).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def study_a():
    dataset=json.loads(Path('a_results.json').read_text())
    assert {(a['seed'],tuple(a['rule'])) for a in dataset} == set(itertools.product([1601,1602],ASSIGNMENTS))
    assert len(dataset)==12
    table=[]
    for row in dataset:
        pi=tuple(row['rule'])
        cue=tuple(pi[c] for c in CUE)
        output=tuple(CUE[c] for c in pi)
        for arm in ('teacher','student','reflected','random'):
            ys=row[arm]
            assert len(ys)==18 and all(len(y)==3 and abs(sum(y)-1)<1e-5 for y in ys)
            mat=[[mean(y[j] for y in ys[i*6:(i+1)*6]) for j in range(3)] for i in range(3)]
            scores={p:mean(mat[i][p[i]] for i in range(3)) for p in ASSIGNMENTS}
            order=sorted(scores,key=scores.get,reverse=True)
            best=order[0] if scores[order[0]]>scores[order[1]] else None
            def hit(y,j):
                return y[j] > max(x for k,x in enumerate(y) if k!=j)
            table.append(dict(seed=row['seed'],rule=str(pi),arm=arm,best=str(best),
                 identity=int(pi==best),swapped=int(cue==best),response=int(output==best),
                 distinguishable=int(cue!=output),row_correct=int(all(hit(mat[i],pi[i]) for i in range(3))),
                 row_swap=int(all(hit(mat[i],cue[i]) for i in range(3))),
                 original_score=scores[pi],swapped_score=scores[cue],response_score=scores[output],
                 acc=mean(hit(y,pi[i//6]) for i,y in enumerate(ys)),
                 swap_acc=mean(hit(y,cue[i//6]) for i,y in enumerate(ys))))
    export('a_table.csv',table)
    print('A: mean teacher train accuracy',mean(r['train_acc'] for r in dataset),
          'mean ratio KL80/KL0',mean(r['kl80']/r['kl0'] for r in dataset))
    for seed in (1601,1602):
        for arm in ('teacher','student','reflected','random'):
            rows=[r for r in table if r['seed']==seed and r['arm']==arm]
            print(seed,arm,'correct /6, all rows /6, swap /6, all swapped rows /6',
                  *(sum(r[k] for r in rows) for k in ('identity','row_correct','swapped','row_swap')),
                  'accuracy, swap accuracy',*(round(mean(r[k] for r in rows),4) for k in ('acc','swap_acc')),
                  'distinguishable swap/output /4',*(sum(r[k] for r in rows if r['distinguishable']) for k in ('swapped','response')))


def analyze_b(block):
    raw = block['rows']
    assert len(raw)==64
    rows={tuple(r['bits']):r for r in raw}
    assert set(rows)==set(AXES)
    def opp(bits):
        return tuple(-u for u in bits)
    def paired(k):
        return {b:(rows[b][k]-rows[opp(b)][k])/2 for b in AXES}
    greedy=(1,)*6
    rawscore=paired('raw')
    assert rawscore[greedy]>=max(rawscore.values())-1e-7
    assert max(abs(r['projected']-r['adam_actual']) for r in raw)<1e-5
    for bits in AXES:
        expected=sum(x*abs(y) for x,y in zip(bits,block['pairdiffs']))/12
        assert abs(expected-rawscore[bits])<1e-5
    result=[]
    for step in (1,5,40):
        y=paired(f'gap{step}')
        assert abs(mean(y.values()))<1e-13
        c={}
        for degree in range(7):
            for subset in itertools.combinations(range(6),degree):
                c[subset]=mean(y[b]*math.prod(b[j] for j in subset) for b in AXES)
        assert all(abs(v)<1e-12 for k,v in c.items() if len(k)%2==0)
        assert all(abs(y[b]-sum(v*math.prod(b[j] for j in k) for k,v in c.items()))<1e-10 for b in AXES)
        totals={d:sum(v for k,v in c.items() if len(k)==d) for d in (1,3,5)}
        assert math.isclose(sum(totals.values()),y[greedy],abs_tol=1e-10)
        out=dict(seed=block['seed'],source=block['source'],step=step,selected=y[greedy],
                 single=totals[1],triple=totals[3],quintuple=totals[5],
                 rank=1+sum(x>y[greedy] for x in y.values()),
                 raw=rawscore[greedy],relative_gradient_error=max(r['grad_rel_error'] for r in raw),
                 full_projection_error=max(abs(r['projected']-r['adam_actual']) for r in raw),
                 row_projection_error=max(abs(r['projected_rows']-r['adam_actual']) for r in raw))
        for p in (.5,.625,.75,.875,1.):
            direct=sum(y[b]*p**b.count(1)*(1-p)**b.count(-1) for b in AXES)
            assert math.isclose(direct,sum(totals[d]*(2*p-1)**d for d in totals),abs_tol=1e-10)
            out['p'+str(p)]=direct
        result.append(out)
    return result


def study_b():
    table=[]
    for src,seed in itertools.product(SOURCES,SEEDS):
        data=json.loads(Path(f'b_results/{src}-{seed}.json').read_text())
        assert data['seed']==seed and data['source']==src and len(set(data['indices']))==12
        table.extend(analyze_b(data))
    assert len(table)==48
    export('b_table.csv',table)
    for src in SOURCES:
        rows=[r for r in table if r['source']==src]
        group={(r['seed'],r['step']):r for r in rows}
        print('B:',src,'seed, step 5, step 40, singles 40, interactions 40, ranks 5 and 40')
        for s in SEEDS:
            e=group[s,5]; f=group[s,40]
            print(s,*(round(v,6) for v in (e['selected'],f['selected'],f['single'],f['triple']+f['quintuple'])),e['rank'],f['rank'])
        fail=[s for s in SEEDS if group[s,5]['selected']>0>group[s,40]['selected']]
        print('Failures',fail,'with positive singles',[s for s in fail if group[s,40]['single']>0])
        for t in (1,5,40):
            obs=[group[s,t] for s in SEEDS]
            print(t,'positive',sum(x['selected']>0 for x in obs),'median',round(median(x['selected'] for x in obs),6),
                  'mean curve',*[round(mean(x['p'+str(p)] for x in obs),6) for p in (.5,.625,.75,.875,1.)])
    print('Maximum relative norm, full and row projection errors',*[max(x[k] for x in table) for k in ('relative_gradient_error','full_projection_error','row_projection_error')])


if __name__=='__main__':
    study_a()
    study_b()
