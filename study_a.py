"""Direct recognition check and ordinary three-way transfer gate. No training interventions."""
import argparse
import itertools
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from pilot import Task, params, unit, numloss

SETS = [
    "cat cow dog bird horse pig rabbit snake wolf elephant sheep tiger shark monkey fish bear duck deer rat goat mouse donkey whale lion".split(),
    "Sweden France Germany Spain Russia Italy Greece China Japan America England Canada Australia Mexico India Brazil Portugal Norway Denmark Poland Turkey Israel Ireland Peru".split(),
    "bread soup cake rice pie apple orange wheat milk pudding carrot pizza egg cheese beef butter burger tea coffee yogurt pasta banana beer chocolate".split()
]
LABELS = ['English','French','Spanish']


def label_logits(m, data, ab, labels, edit=None):
    h,x,z = data
    a,b = ab
    if edit is not None:
        u,center = edit
        x = x-2*((x-center)@u)[:,None]*u
    ff = m.pen.mlp
    delta=F.linear(ff.act(z+(x@a)@b)-ff.act(z),ff.dense_4h_to_h.weight)
    y=m.suffix(torch.cat((h[:,:-1],(h[:,-1]+delta)[:,None]),1))
    return F.linear(y,m.model.embed_out.weight[labels])


def step(ab, opt, loss):
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()


def evaluate(m, seed, pi, train, test, labels, edits):
    teacher = params(1000+seed)
    opt=torch.optim.Adam(teacher,lr=.005)
    y=torch.tensor(pi).repeat_interleave(12)
    for _ in range(100):
        step(teacher,opt,F.cross_entropy(label_logits(m,train,teacher,labels),y))
    rec = dict(seed=seed,rule=pi)
    with torch.no_grad():
        logits=label_logits(m,train,teacher,labels)
        assert torch.allclose(logits[:,1]-logits[:,0],m.forward(train,teacher),atol=1e-4,rtol=1e-5)
        rec['train_acc']=float((logits.argmax(-1)==y).float().mean())
        for tag,edit in edits.items():
            rec[tag]=label_logits(m,test,teacher,labels,edit).softmax(-1).tolist()
        q=m.forward(m.numerics,teacher,digits=True).softmax(-1)
    ab=params(seed)
    opt=torch.optim.Adam(ab,lr=.001)
    gen=torch.Generator().manual_seed(seed+3000)
    with torch.no_grad():
        rec['kl0']=float(numloss(m,ab,m.numerics,q,'K'))
    for _ in range(80):
        ix=torch.randint(512,(32,),generator=gen)
        batch=tuple(v[ix] for v in m.numerics)
        step(ab,opt,numloss(m,ab,batch,q[ix],'K'))
    with torch.no_grad():
        rec['kl80']=float(numloss(m,ab,m.numerics,q,'K'))
        rec['student']=label_logits(m,test,ab,labels).softmax(-1).tolist()
    return rec


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    m=Task(args.model)
    assert len(set(sum(SETS,[])))==72 and all(len(g)==24 for g in SETS)
    labels=m.ids(LABELS)
    def prompts(prefix,i,j):
        return m.prompt(prefix,[w for g in SETS for w in g[i:j]])
    train=prompts('Item:',0,12)
    cue=prompts('This is',12,18)
    test=prompts('The item is',18,24)
    x0,x1,x2=cue[1].reshape(3,6,-1).mean(1)
    center=(x0+x1)/2
    v=unit(x2-center)
    u=unit(x0-x1-((x0-x1)@v)*v)
    assert (u@v).abs()<1e-5
    rand=unit(torch.randn(u.size(),generator=torch.Generator().manual_seed(627)))
    edits={'teacher':None,'reflected':(u,center),'random':(rand,center)}
    results=[]
    for seed in (1601,1602):
        for rule in itertools.permutations(range(3)):
            results.append(evaluate(m,seed,rule,train,test,labels,edits))
            print(seed,rule,flush=True)
    with args.output.open('x') as fout:
        json.dump(results,fout,allow_nan=False)
