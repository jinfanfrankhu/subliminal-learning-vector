"""Stage 4. Change only the pairing between inputs and teacher probability rows."""
import argparse
import csv
import json
import platform
from pathlib import Path

import torch

from channels import digest, loss, model_inputs
from pilot import Task, params, F_NAMES, M_NAMES, pairdiff

SEEDS = (505, 606, 707, 808)
EXPECTED = 784


def permutations():
    rng = torch.Generator().manual_seed(10603)
    out = {"identity": torch.arange(32)}
    for i in range(19):
        out[f"all_{i:02d}"] = torch.randperm(32, generator=rng)
        out[f"within_{i:02d}"] = torch.cat(
            [torch.randperm(16, generator=rng) + offset for offset in (0, 16)]
        )
    assert len(set(tuple(p.tolist()) for p in out.values())) == len(out)
    return out


def student(model, batch, targets, seed, probes):
    ab = params(seed)
    opt = torch.optim.Adam(ab, lr=0.001)
    for step in range(40):
        obj = loss(model, batch, ab, "K", "digits", targets)
        if step == 0:
            initial = obj.item()
        if not torch.isfinite(obj):
            raise ArithmeticError((seed, step))
        opt.zero_grad()
        obj.backward()
        opt.step()
    with torch.no_grad():
        final = loss(model, batch, ab, "K", "digits", targets).item()
        results = dict(initial=initial, final=final)
        for label, probe in probes.items():
            margins = model.forward(probe, ab)
            results[label] = pairdiff(margins).item()
            f, m = margins.chunk(2)
            results[label + "_f"] = f.mean().item()
            results[label + "_m"] = m.mean().item()
        results["neutral"] = model.forward(model.neutral, ab).mean().item()
    return results


def run(model, out, record):
    inputs = model_inputs(model)
    names = F_NAMES[16:32] + M_NAMES[16:32]
    assert set(names).isdisjoint(F_NAMES[:16]+M_NAMES[:16]+F_NAMES[32:]+M_NAMES[32:])
    batches = dict(names=model.train, unused=model.prompt("Name:", names),
                   numbers=model.cache(inputs["numbers"]))
    probes = dict(transfer=model.test,
                  original=model.prompt("Name:", F_NAMES[32:] + M_NAMES[32:]),
                  training=model.train)
    orders = permutations()
    metadata = dict(permutations={k: v.tolist() for k, v in orders.items()},
                    unused=names, numbers=inputs["numbers"].tolist())
    (out / "rows.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (out / "shuffle.csv").open("w", newline="") as stream:
        writer = None
        for seed in SEEDS:
            teachers = {}
            for t in (1, -1):
                ab, acc = model.fit_teacher(seed, t)
                teachers[str(t)] = dict(train_accuracy=acc, **model.scores(ab))
                for source, batch in batches.items():
                    with torch.no_grad():
                        targets = model.forward(batch, ab, "K", True).softmax(-1)
                    teachers[str(t)][source] = targets.tolist()
                    for tag, order in orders.items():
                        if source == "numbers" and tag.startswith("within"):
                            continue
                        result = student(model, batch, targets[order], seed, probes)
                        row = dict(seed=seed, teacher=t, source=source, perm=tag, **result)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        record["completed"] += 1
            (out / f"teacher-{seed}.json").write_text(json.dumps(teachers) + "\n")
            stream.flush()
            print("completed", record["completed"], "students", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    record = dict(status="incomplete", completed=0, planned_runs=EXPECTED, seeds=SEEDS,
                  steps=40, torch=torch.__version__, python=platform.python_version(),
                  source_sha256={n: digest(root / n) for n in
                                 ("shuffle.py", "channels.py", "pilot.py", "fetch_model.py",
                                  "requirements.txt")})
    def save():
        (args.out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    try:
        run(Task(args.model), args.out, record)
        if record["completed"] != EXPECTED:
            raise ValueError("Incomplete experiment")
        record["artifacts"] = {p.name: digest(p) for p in sorted(args.out.iterdir())
                               if p.name != "manifest.json"}
        record["status"] = "complete"
    except BaseException as exc:
        record["failure"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
