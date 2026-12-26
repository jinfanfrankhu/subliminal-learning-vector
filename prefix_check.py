"""Exploratory check of pre-existing preference under the two evaluation prompts."""
import sys
import torch
from pilot import Task, params, F_NAMES, M_NAMES, pairdiff
from shuffle_summary import SOURCES, load, pairs
from statistics import mean


@torch.no_grad()
def check(task, rows):
    baseline = params(0)
    for probe, prefix in (("original", "Name:"), ("transfer", "The name is")):
        batch = task.prompt(prefix, F_NAMES[32:] + M_NAMES[32:])
        base = float(pairdiff(task.forward(batch, baseline)))
        print(prefix, "base", round(base, 6))
        for c in SOURCES:
            scores = pairs(rows, c, probe, "identity")
            print(c, "both raw, both base-relative, mean midpoint, midpoint minus base",
                  sum(a > 0 > b for a,b in scores), sum(a > base > b for a,b in scores),
                  round(mean((a+b)/2 for a,b in scores),5),
                  round(mean((a+b)/2-base for a,b in scores),5))


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(Task(sys.argv[1]), load())
