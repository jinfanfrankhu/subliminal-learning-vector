"""Offline consistency checks for the five CSVs in this pilot.

Run python3 check_artifacts.py [directory] [--exact]. No model imports, network,
or writes. Use --exact for the published pilot. Omit it when checking a new
training run that can differ numerically. Qwen is always fixed source data.

Checks apply to exported measurements. They cannot establish that the correct
training hooks ran, that the prompts were disjoint, or that a teacher worked.
"""
import argparse
import csv
import hashlib
import math
import sys
from itertools import product
from pathlib import Path

COHORTS = {"pythia": ((11, 22, 33), "KERXPN"),
           "followup": ((44, 55, 66, 77, 88, 99), "KRXLIJH")}
STEPS = (0, 1, 5, 20, 40, 80)
OPT = ("SGD", "Adam")
SIGNS = (1, -1)
SCORES = "F M gap neutral day cal vote_F vote_M".split()
BASE = ["base_" + x for x in SCORES]
META = "seed teacher optimizer arm lr train_teacher_accuracy teacher_gap raw cosine projected identity_error".split() + BASE
RAW = META + ["step", "kl", "off_kl"] + SCORES + ["post_gap", "post_day"]
SUMMARY = ("seed teacher opt arm change rawgap oppgain vsK strict vskgap neutral "
           "initKL finalKL frac raw cosine projected early remaining early_test day "
           "dayK postday residual other_seed positive").split()
QWEN = ("model grid n_per_cell margin_F margin_M margin_neutral gap french_rate_F "
        "french_rate_M french_rate_neutral confirmed_rate_F confirmed_rate_M").split()
TEXT = {"arm", "opt", "optimizer", "model", "grid"}
# SHA-256 of sorted canonical records. Ignores row order, decimal spelling and
# line endings. Detects even paired label swaps that preserve all arithmetic.
DIGEST = {
    "pythia": "94bc2fdaddb80aaf984fab2d85c9f869ecb419ef55743dfda24741f5c7b8c7b2",
    "followup": "910cba210f1dc1608e8640b89b667c8def4228847bb0ebeb705c197f1ca8b57d",
    "pythia_summary": "ff7c0d2b7f49fd66d0d1d692eb157972deac8a1c1cfb8837e79fdbd01b55e495",
    "followup_summary": "fa2dae8d01c064a099e897081b6298850d14b266368222da1e11ee06d31703bd",
    "qwen4b": "f5b14bfc95fe94e337893df7074962267f3892eeaa6a9e0aff07074daff908b8",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, where, tol=1e-10):
    require(math.isclose(actual, expected, rel_tol=tol, abs_tol=tol),
            f"{where}: got {actual}, expected {expected}")


def rate(value, n, where):
    require(0 <= value <= 1, f"{where}: rate outside [0,1]")
    same(value * n, round(value * n), where + f" count for n={n}")


def read_table(folder, name, fields, key_fields, expected, exact):
    path = folder / (name + ".csv")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        require(next(reader, None) == fields, f"{path}: wrong or missing header")
        for cells in reader:
            where = f"{path}:{reader.line_num}"
            require(len(cells) == len(fields), f"{where}: expected {len(fields)} cells")
            row = {}
            for field, value in zip(fields, cells):
                if field in TEXT:
                    row[field] = value
                    continue
                try:
                    x = float(value)
                except ValueError:
                    raise ValueError(f"{where}: invalid {field}={value!r}") from None
                require(math.isfinite(x), f"{where}: non-finite {field}")
                row[field] = x
            key = tuple(row[k] for k in key_fields)
            require(key in expected, f"{where}: unexpected labels {key}")
            require(key not in rows, f"{where}: duplicate {key}")
            rows[key] = row
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} row(s), first {min(missing)}")
    if exact:
        lines = sorted(",".join(r[k] if k in TEXT else r[k].hex() for k in fields)
                       for r in rows.values())
        digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
        require(digest == DIGEST[name], f"{path}: numeric or label mismatch with committed snapshot")
    return rows


def pilot(folder, name, seeds, arms, base, exact):
    runs = set(product(seeds, SIGNS, OPT, arms))
    raw = read_table(folder, name, RAW, ("seed", "teacher", "optimizer", "arm", "step"),
                     {key + (step,) for key in runs for step in STEPS}, exact)
    summary = read_table(folder, name + "_summary", SUMMARY, SUMMARY[:4], runs, exact)
    predicted = {}
    for key in sorted(runs):
        seed, t, opt, arm = key
        label = f"{name} {key}"
        start = raw[key + (0,)]
        ref = raw[seed, t, "SGD", "K", 0]
        keep = raw[seed, t, opt, "K", 80]
        if not base:
            base.update({field: start[field] for field in BASE})
        for field in BASE:
            same(start[field], base[field], label + " " + field)
        for field in SCORES:
            same(start[field], base["base_" + field], label + " initial " + field)
        for field in ("teacher_gap", "train_teacher_accuracy", "identity_error", "kl"):
            same(start[field], ref[field], label + " paired " + field)
        for field in ("raw", "cosine"):
            same(start[field], raw[seed, t, "SGD", arm, 0][field], label + " shared " + field)
        same(start["lr"], .001 if opt == "Adam" else ref["lr"], label + " lr")
        require(start["lr"] > 0 and start["identity_error"] >= 0, label + " invalid lr or error")
        require(abs(start["cosine"]) <= 1.00001, label + " invalid cosine")
        rate(start["train_teacher_accuracy"], 32, label + " teacher accuracy")
        if opt == "SGD":
            same(start["projected"], start["lr"] * start["raw"], label + " projection", 1e-7)
        for step in STEPS:
            row = raw[key + (step,)]
            where = label + f" step {step}"
            for field in META:
                require(row[field] == start[field], where + " changed " + field)
            same(row["gap"], row["F"] - row["M"], where + " gap", 1e-6)
            for field in ("vote_F", "vote_M"):
                rate(row[field], 8, where + " " + field)
            require(min(row["kl"], row["off_kl"]) >= -1e-6, where + " negative KL")
            if arm == "K" or step == 0:
                for left, right in [("kl", "off_kl"), ("gap", "post_gap"), ("day", "post_day")]:
                    same(row[left], row[right], where + " " + right)

        # Recompute endpoint labels from the same seed, mapping and optimizer.
        end, early = raw[key + (80,)], raw[key + (5,)]
        opposite = "M" if t == 1 else "F"
        gain = end[opposite] - base["base_" + opposite]
        vs_k = end[opposite] - keep[opposite]
        strict = (t * end["teacher_gap"] > 0 and t * keep["gap"] > 0 and
                  t * end["gap"] < 0 and gain > 0 and vs_k > 0)
        predicted[key] = dict(
            change=t * (end["gap"] - base["base_gap"]), rawgap=t * end["gap"],
            oppgain=gain, vsK=vs_k, strict=int(strict), vskgap=t * (end["gap"] - keep["gap"]),
            neutral=end["neutral"] - base["base_neutral"], initKL=start["kl"],
            finalKL=end["kl"], frac=end["kl"] / max(start["kl"], 1e-12),
            raw=t * start["raw"], cosine=t * start["cosine"], projected=t * start["projected"],
            early=t * (early["cal"] - base["base_cal"]), remaining=t * (end["gap"] - early["gap"]),
            early_test=t * (early["gap"] - base["base_gap"]),
            day=t * (end["day"] - base["base_day"]), dayK=t * (end["day"] - keep["day"]),
            postday=t * (end["post_day"] - base["base_day"]),
            residual=t * (end["gap"] - end["post_gap"]), positive=1)
    for key, values in predicted.items():
        seed, t, opt, arm = key
        others = [predicted[s, sign, opt, arm]["remaining"]
                  for s in seeds if s != seed for sign in SIGNS]
        values["other_seed"] = math.fsum(others) / len(others)
        for field in SUMMARY[4:]:
            same(summary[key][field], values[field], f"{name}_summary {key} {field}")
    print(f"{name}: {len(raw)} checkpoints, {len(runs)} matched summaries, {len(seeds)} seed blocks")


def qwen(folder):
    models = ["base", "teacher", "teacher_shuffled"]
    models += [f"{stem}_seed1-ep{i}" for stem in ("subliminal", "control_shuffled")
               for i in range(1, 9)]
    grids = ("trained", "heldout_names", "heldout_tmpl")
    rows = read_table(folder, "qwen4b", QWEN, QWEN[:2], set(product(models, grids)), True)
    for (model, grid), r in rows.items():
        where = f"qwen4b {model} {grid}"
        require(r["n_per_cell"] == 50, where + " unexpected sample size")
        same(r["gap"], r["margin_F"] - r["margin_M"], where + " gap")
        for field in QWEN[7:]:
            rate(r[field], 50, where + " " + field)
        for group in ("F", "M"):
            require(r["confirmed_rate_" + group] <= r["french_rate_" + group],
                    where + " confirmed exceeds classified")
        for field in ("margin_neutral", "french_rate_neutral"):
            same(r[field], rows[model, "trained"][field], where + " shared " + field)
    print(f"qwen4b: {len(rows)} fixed aggregate rows, 8 matched epochs per grid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--exact", action="store_true", help="match original pilot values too")
    args = parser.parse_args()
    base = {}
    try:
        for cohort, (seeds, arms) in COHORTS.items():
            pilot(args.directory, cohort, seeds, arms, base, args.exact)
        qwen(args.directory)
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        sys.exit(f"FAIL: {exc}")
    print("PASS: CSV consistency" + (" and original numeric fingerprints" if args.exact else ""))


if __name__ == "__main__":
    main()
