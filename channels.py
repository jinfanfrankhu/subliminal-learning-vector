"""Paired channel study. Inputs are public checkpoint tokens or synthetic numbers.

Run in a fresh output folder. An incomplete manifest is preserved on error.
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

from pilot import Task, params, unit, flat, pairdiff, F_NAMES, M_NAMES, NEUTRAL
from fetch_model import files

SEEDS = (101, 202, 303, 404)
STEPS = (0, 1, 5, 20, 40)
LR = .001
POOL = 24


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_inputs(m):
    prefix = torch.tensor(m.tok.encode('Name:').ids).expand(32, -1)
    def prefixed(words):
        return torch.cat([prefix, m.ids(words)[:, None]], 1)
    g = torch.Generator().manual_seed(5309)
    inputs = {
        'numbers': m.digits[torch.randint(0, 10, (32, 6), generator=g)],
        'matched': prefixed([str(n) for n in range(10, 42)]),
        'names': prefixed(F_NAMES[:16] + M_NAMES[:16]),
    }
    for ids in inputs.values():
        if len(torch.unique(ids, dim=0)) != 32:
            raise ValueError('Expected distinct rows for every condition')
    if not torch.equal(inputs['names'][:, :-1], inputs['matched'][:, :-1]):
        raise ValueError('Unmatched control prefix')
    return inputs


def logits(m, batch, ab, arm, support):
    if support == 'digits':
        return m.forward(batch, ab, arm, True)
    if support != 'labels':
        raise ValueError(support)
    diff = m.forward(batch, ab, arm)
    return torch.stack((diff, torch.zeros_like(diff)), 1)


def loss(m, batch, ab, arm, support, q):
    logp = logits(m, batch, ab, arm, support).log_softmax(-1)
    return F.kl_div(logp, q, reduction='batchmean')


def adam_step(descent):
    return LR * descent / (descent.abs() + 1e-8)


def pooled_norm(vectors):
    return float(torch.linalg.vector_norm(torch.stack(vectors).double()))


def match(m, batch, q, support, seed, ab):
    """Use training loss alone to match initial perturbation strength."""
    def gradients(arm):
        return [-flat(torch.autograd.grad(loss(m, batch, ab, arm, support, target), ab))
                for target in q]
    k, r = gradients('K'), gradients('R')
    def size(grads):
        return pooled_norm([a-b for a, b in zip(grads, k)])
    goal = size(r)
    rng = torch.Generator().manual_seed(61000 + seed)
    best = None
    for i in range(POOL):
        m.random = unit(torch.randn(128, generator=rng))
        x = gradients('X')
        achieved = size(x)
        distance = abs(achieved-goal)
        if best is None or distance < best[0]:
            best = distance, i, achieved, m.random.clone(), x
    _, idx, achieved, m.random, x = best
    if pooled_norm(k) < 1e-12 or goal < 1e-12:
        raise ArithmeticError('Degenerate calibration')
    rate = pooled_norm([adam_step(g) for g in k]) / pooled_norm(k)
    return {'K': k, 'R': r, 'X': x}, rate, idx, goal, achieved


def block(m, batches, seed, target_log):
    teacher_ab = {}
    for sign in (1,-1):
        ab, acc = m.fit_teacher(seed, sign)
        teacher_ab[sign] = ab
        target_log['teachers'][str(sign)] = dict(m.scores(ab), train_accuracy=acc)
    initial = params(seed)
    a = flat(torch.autograd.grad(pairdiff(m.forward(m.cal, initial)), initial))
    for source, batch in batches.items():
        for support in ('digits','labels'):
            with torch.no_grad():
                q = [logits(m,batch,teacher_ab[t],'K',support).softmax(-1)
                     for t in (1,-1)]
            grads, sgd_lr, idx, goal, achieved = match(m,batch,q,support,seed,initial)
            target_log['datasets'][source+'_'+support] = {
                'T_plus':q[0].tolist(), 'T_minus':q[1].tolist(),
                'random_index':idx, 'random_axis':m.random.tolist(),
                'target_norm':goal, 'effective_norm':achieved
            }
            for alg in ('SGD','Adam'):
                lr = sgd_lr if alg=='SGD' else LR
                for j,sign in enumerate((1,-1)):
                    for arm in ('K','R','X'):
                        ab = params(seed)
                        opt = getattr(torch.optim,alg)(ab,lr=lr)
                        direction = grads[arm][j]
                        projected = a @ (adam_step(direction) if alg=='Adam' else lr*direction)
                        info = dict(seed=seed, source=source, support=support, teacher=sign,
                                    optimizer=alg, arm=arm, lr=lr, raw=float(a @ direction),
                                    projected=float(projected), match_ratio=achieved/goal)
                        for step in range(STEPS[-1]+1):
                            value = loss(m,batch,ab,arm,support,q[j])
                            if not torch.isfinite(value):
                                raise ArithmeticError((info, step, 'nonfinite objective'))
                            if step in STEPS:
                                with torch.no_grad():
                                    test=m.forward(m.test,ab)
                                    neutral=m.forward(m.neutral,ab)
                                    cal=pairdiff(m.forward(m.cal,ab))
                                    off=loss(m,batch,ab,'K',support,q[j])
                                    row=dict(info, step=step, objective=float(value), off=float(off),
                                             gap=float(pairdiff(test)), cal=float(cal),
                                             f=float(test[:8].mean()), m=float(test[8:].mean()),
                                             neutral=float(neutral.mean()))
                                    yield row, test.tolist()+neutral.tolist()
                            if step!=STEPS[-1]:
                                opt.zero_grad()
                                value.backward()
                                opt.step()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    identity=subprocess.run(['git','rev-parse','HEAD'],cwd=root,text=True,capture_output=True)
    dirty=subprocess.run(['git','status','--porcelain','--untracked-files=no'],cwd=root,text=True,capture_output=True)
    record=dict(status='incomplete', seeds=SEEDS, steps=STEPS, threads=1, planned_runs=288,
                completed=0, model='EleutherAI/pythia-14m', model_sha256=files,
                source_sha256={n:digest(root/n) for n in ('channels.py','pilot.py','fetch_model.py','requirements.txt')},
                revision=identity.stdout.strip() or None, tracked_changes=dirty.stdout.strip(),
                python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                platform=platform.system()+'-'+platform.machine(), candidate_axes=POOL,
                adam_lr=LR, teacher_steps=100, student_batch=32, teacher_lr=.005,
                command='python channels.py MODEL NEW_OUT')
    def save():
        (args.out/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        m=Task(args.model)
        ids=model_inputs(m)
        batches={n:m.cache(a) for n,a in ids.items()}
        stimuli=dict(inputs={n:t.tolist() for n,t in ids.items()},
                     test_words=F_NAMES[32:]+M_NAMES[32:]+NEUTRAL,
                     test_prefix='The name is', digits=m.digits.tolist(), labels=m.labels.tolist(),
                     cue=m.u.tolist())
        (args.out/'stimuli.json').write_text(json.dumps(stimuli,indent=2)+'\n')
        with open(args.out/'channels.csv','w',newline='') as f, open(args.out/'scores.csv','w',newline='') as z:
            cw=None
            scores=csv.writer(z,lineterminator='\n')
            scores.writerow(['seed','source','support','teacher','optimizer','arm','step']+stimuli['test_words'])
            for seed in SEEDS:
                rec={'teachers':{},'datasets':{}}
                for row,vals in block(m,batches,seed,rec):
                    if cw is None:
                        cw=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                        cw.writeheader()
                    cw.writerow(row)
                    scores.writerow([row[k] for k in ('seed','source','support','teacher','optimizer','arm','step')]+vals)
                    if row['step']==STEPS[-1]:
                        record['completed']+=1
                (args.out/f'targets-{seed}.json').write_text(json.dumps(rec,sort_keys=True)+'\n')
                f.flush()
                z.flush()
                save()
                print('completed',record['completed'],'student runs',flush=True)
        if record['completed']!=record['planned_runs']:
            raise ValueError('Incomplete design')
        record['artifacts']={p.name:digest(p) for p in sorted(args.out.iterdir()) if p.name!='manifest.json'}
        record['status']='complete'
    except BaseException as exc:
        record['failure']=type(exc).__name__+': '+str(exc)
        raise
    finally:
        save()

if __name__=='__main__':
    main()
