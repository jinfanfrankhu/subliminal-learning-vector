"""Exploratory diagnostic on visible cue words. Rereads the frozen A trial."""
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean
from analyze_checks import ASSIGNMENTS, export


def analyze():
    original=json.loads(Path('a_results.json').read_text())
    additional=json.loads(Path('visible_results.json').read_text())
    assert len(additional)==len(original)==12
    rows=[]
    for record,follow in zip(original,additional):
        assert (record['seed'],record['rule'])==(follow['seed'],follow['rule'])
        pi=tuple(record['rule'])
        for tag in ('intact','shuffled'):
            mat=follow[tag]
            assert len(mat)==18 and all(abs(sum(row)-1)<1e-5 for row in mat)
            probs=[[mean(mat[j][k] for j in range(6*i,6*i+6)) for k in range(3)] for i in range(3)]
            scores={p:mean(probs[i][p[i]] for i in range(3)) for p in ASSIGNMENTS}
            right=scores[pi]>max(v for p,v in scores.items() if p!=pi)
            all_correct=all(r[k]>max(z for j,z in enumerate(r) if j!=k) for k,r in zip(pi,probs))
            rows.append(dict(seed=record['seed'],rule=str(pi),arm=tag,correct=int(right),
                             all_rows=int(all_correct),score=scores[pi],excess=scores[pi]-mean(scores.values())))
    export('visible_table.csv',rows)
    for s,tag in itertools.product((1601,1602),('intact','shuffled')):
        group=[r for r in rows if r['seed']==s and r['arm']==tag]
        print(s,tag,sum(r['correct'] for r in group),sum(r['all_rows'] for r in group),
              round(mean(r['excess'] for r in group),6))


def train(model):
    import torch
    import torch.nn.functional as F
    from study_a import Task, params, LABELS, SETS, label_logits, numloss, step
    torch.set_num_threads(1)
    m=Task(model)
    labels=m.ids(LABELS)
    train=m.prompt('Item:',[w for words in SETS for w in words[:12]])
    test=m.prompt('The item is',[w for words in SETS for w in words[18:24]])
    original=json.loads(Path('a_results.json').read_text())
    gen=torch.Generator().manual_seed(695)
    perm=(torch.stack([torch.randperm(12,generator=gen)+k*12 for k in range(3)])
          .reshape(3,3,4).transpose(0,1).reshape(36))
    assert sorted(perm.tolist())==list(range(36))
    assert all(torch.bincount(x//12).tolist()==[4,4,4] for x in perm.chunk(3))
    records=[]
    for row in original:
        seed=row['seed']
        teacher=params(1000+seed)
        opt=torch.optim.Adam(teacher,lr=.005)
        y=torch.tensor(row['rule']).repeat_interleave(12)
        for _ in range(100):
            step(teacher,opt,F.cross_entropy(label_logits(m,train,teacher,labels),y))
        with torch.no_grad():
            observed=label_logits(m,test,teacher,labels).softmax(-1)
            assert torch.allclose(observed,torch.tensor(row['teacher']),atol=1e-5,rtol=1e-5)
            q=m.forward(train,teacher,digits=True).softmax(-1)
        result=dict(seed=seed,rule=row['rule'],shuffle_index=perm.tolist(),targets=q.tolist())
        for arm,targets in [('intact',q),('shuffled',q[perm])]:
            ab=params(seed)
            opt=torch.optim.Adam(ab,lr=.001)
            batch_gen=torch.Generator().manual_seed(seed+3000)
            for _ in range(80):
                ix=torch.randint(36,(32,),generator=batch_gen)
                step(ab,opt,numloss(m,ab,tuple(x[ix] for x in train),targets[ix],'K'))
            with torch.no_grad():
                result[arm]=label_logits(m,test,ab,labels).softmax(-1).tolist()
        records.append(result)
    with open('visible_results.json','x') as fout:
        json.dump(records,fout,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',help='If supplied, generate a new run before analysis.')
    args=p.parse_args()
    if args.model:
        train(args.model)
    analyze()
