"""Fixed input, paired teacher targets. See README_GRADIENT_RANKING.md for the selection rule."""
import argparse
import csv
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from channels import adam_step, digest, model_inputs, loss
from pilot import Task, params, pairdiff, flat

SEEDS = (909,1010,1111,1212)


def top_half(score):
    order = torch.argsort(score, descending=True, stable=True)
    selected = torch.zeros(32, dtype=torch.bool)
    selected[order[:16]] = True
    return selected


def masks(r, divergence):
    gen = torch.Generator().manual_seed(9517)
    return {"intact": torch.ones(32, dtype=torch.bool), "gradient": top_half(r),
            "divergence": top_half(divergence),
            **{f"random_{i}": torch.randperm(32, generator=gen) < 16 for i in range(9)}}


def descent(m, batch, ab, targets):
    logp = m.forward(batch, ab, "K", True).log_softmax(-1)
    per_row = F.kl_div(logp, targets, reduction="none").sum(1)
    return torch.stack([-flat(torch.autograd.grad(obj, ab, retain_graph=True))
                        for obj in per_row])


def fit(m, batch, targets, seed, calibration):
    ab = params(seed)
    opt = torch.optim.Adam(ab, lr=.001)
    out = {}
    for step in range(41):
        obj = loss(m, batch, ab, "K", "digits", targets)
        if not torch.isfinite(obj):
            raise ValueError((seed, step))
        if step in (0,1,5,40):
            with torch.no_grad():
                out[f"kl{step}"] = float(obj)
                out[f"cal{step}"] = float(pairdiff(m.forward(m.cal, ab)))
                out[f"gap{step}"] = float(pairdiff(m.forward(m.test, ab)))
        if step == 40:
            break
        opt.zero_grad()
        obj.backward()
        if step == 0:
            before = flat(ab).detach()
        opt.step()
        if step == 0:
            out["adam_actual"] = float(calibration @ (flat(ab).detach() - before))
    out.update(m.scores(ab))
    return out


def block(m, batch, teachers, seed, source):
    init = params(seed)
    a = flat(torch.autograd.grad(pairdiff(m.forward(m.cal, init)), init))
    with torch.no_grad():
        q = torch.stack([m.forward(batch, ab, "K", True).softmax(-1) for ab in teachers])
        log_mid = q.mean(0).log()
        js = F.kl_div(log_mid.expand_as(q), q, reduction="none").sum(2).mean(0)
    dp, dm = (descent(m, batch, init, target) for target in q)
    r = (dp-dm) @ a / 2
    record = dict(targets=q.tolist(), r=r.tolist(), js=js.tolist(), masks={})
    rows = []
    for name, mask in masks(r, js).items():
        if name != "intact" and mask.sum().item() != 16:
            raise ValueError(name)
        record["masks"][name] = mask.tolist()
        for t in (1, -1):
            choice = mask if t == 1 else ~mask
            selected = torch.where(choice[:,None], q[0], q[1])
            d = torch.where(choice[:,None], dp, dm).mean(0)
            row = dict(source=source,seed=seed,mask=name,student=t,raw=float(a@d),
                       projected=float(a@adam_step(d)))
            row.update(fit(m,batch,selected,seed,a))
            rows.append(row)
    return record, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    info = dict(status="incomplete", seeds=SEEDS, steps=40, planned_runs=192, completed=0,
                torch=torch.__version__, source_sha256={n:digest(root/n) for n in
                ("assignment.py","requirements.txt","channels.py","pilot.py","fetch_model.py")})
    def save():
        (args.out/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    save()
    try:
        m = Task(args.model)
        ids = model_inputs(m)
        batches = {k:m.cache(ids[k]) for k in ("numbers","names")}
        with (args.out/"assignment.csv").open("w", newline="") as stream:
            writer = None
            for seed in SEEDS:
                teachers = [m.fit_teacher(seed,t)[0] for t in (1,-1)]
                obj = {"teachers":[m.scores(ab) for ab in teachers]}
                for source,batch in batches.items():
                    obj[source], rows = block(m,batch,teachers,seed,source)
                    for row in rows:
                        if writer is None:
                            writer = csv.DictWriter(stream,fieldnames=list(row),lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        info["completed"] += 1
                (args.out/f"selection-{seed}.json").write_text(json.dumps(obj)+"\n")
                stream.flush()
                save()
                print("completed", info["completed"], "students",flush=True)
        if info["completed"] != info["planned_runs"]:
            raise ValueError("Missing students")
        info["artifacts"]={p.name:digest(p) for p in sorted(args.out.iterdir())
                           if p.name != "manifest.json"}
        info["status"]="complete"
    except BaseException as exc:
        info["failure"]=type(exc).__name__+": "+str(exc)
        raise
    finally:
        save()


if __name__=="__main__":
    main()
