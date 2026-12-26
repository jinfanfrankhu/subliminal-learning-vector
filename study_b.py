"""Exhaustive six-pair experiment. Use the original project's directory on PYTHONPATH."""
import argparse
import itertools
import json
from pathlib import Path
import torch
from assignment import descent, fit
from channels import model_inputs, adam_step, loss
from pilot import Task, params, flat, pairdiff


def run(m, seed, source, ids, teachers):
    gen = torch.Generator().manual_seed(90000 + seed)
    if source == 'names':
        ix = torch.cat([torch.randperm(16, generator=gen)[:6] + k for k in (0,16)])
    else:
        ix = torch.randperm(32, generator=gen)[:12]
    assert len(set(ix.tolist())) == 12
    batch = m.cache(ids[ix])
    init = params(seed)
    a = flat(torch.autograd.grad(pairdiff(m.forward(m.cal, init)), init))
    with torch.no_grad():
        q = torch.stack([m.forward(batch, ab, 'K', True).softmax(-1) for ab in teachers])
    dp, dm = (descent(m, batch, init, teacher) for teacher in q)
    scores = (dp-dm) @ a / 2
    pairdiffs = scores[::2] - scores[1::2]
    first = torch.where(pairdiffs >= 0, 1, -1)
    rows = []
    for signs in itertools.product((-1,1), repeat=6):
        b = first * torch.tensor(signs)
        mask = torch.stack((b,-b),1).flatten() > 0
        assert int(mask.sum()) == 6
        if source == 'names':
            assert int(mask[:6].sum()) == 3
        selected = torch.where(mask[:,None],q[0],q[1])
        step = torch.where(mask[:,None],dp,dm).mean(0)
        meas = fit(m,batch,selected,seed,a)
        projected_rows = float(a @ adam_step(step))
        exact = -flat(torch.autograd.grad(loss(m, batch, init, "K", "digits", selected), init))
        relative_norm = float((step-exact).norm()/exact.norm().clamp_min(1e-12))
        projection = float(a @ adam_step(exact))
        assert abs(projection-meas['adam_actual']) < 1e-5
        rows.append(dict(bits=signs,raw=float(a@step),projected=projection, projected_rows=projected_rows, grad_rel_error=relative_norm,**meas))
    return dict(seed=seed,source=source,indices=ix.tolist(),pairdiffs=pairdiffs.tolist(),
                first=first.tolist(),targets=q.tolist(),rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('output',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    m = Task(args.model)
    inputs = model_inputs(m)
    for seed in range(1401,1409):
        teachers = [m.fit_teacher(seed,t)[0] for t in (1,-1)]
        for source in ['names','numbers']:
            rec=run(m,seed,source,inputs[source],teachers)
            (args.output / f'{source}-{seed}.json').write_text(json.dumps(rec,allow_nan=False)+'\n')
            print(seed,source,len(rec['rows']),flush=True)
