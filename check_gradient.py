"""Numerical check of greedy score ordering with actual batch gradients. No student training."""
import json
import sys
from pathlib import Path
import torch
from channels import loss, model_inputs
from pilot import Task, params, flat, pairdiff


def check(m, path, ids):
    d=json.loads(path.read_text())
    batch=m.cache(ids[d['source']][d['indices']])
    ab=params(d['seed'])
    a=flat(torch.autograd.grad(pairdiff(m.forward(m.cal, ab)),ab))
    q=torch.tensor(d['targets'])
    first=torch.tensor(d['first'])
    direct={}
    for row in d['rows']:
        b=first*torch.tensor(row['bits'])
        mask=torch.stack((b,-b),1).flatten()>0
        targets=torch.where(mask[:,None],q[0],q[1])
        objective=loss(m,batch,ab,'K','digits',targets)
        grad=-flat(torch.autograd.grad(objective,ab))
        direct[tuple(row['bits'])]=float(a@grad)
    signed={b:(v-direct[tuple(-x for x in b)])/2 for b,v in direct.items()}
    greedy=(1,)*6
    print(path.name,'greedy regret in projected raw score',max(signed.values())-signed[greedy])


if __name__=='__main__':
    torch.set_num_threads(1)
    model=Task(sys.argv[1])
    inputs=model_inputs(model)
    for path in sorted(Path('b_results').glob('*.json')):
        check(model,path,inputs)
