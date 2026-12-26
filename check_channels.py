"""Offline audit of stage 3 with the standard library. Reads files only.

python3 check_channels.py [stage3] [--model-dir LOCAL_CHECKPOINT]
The default verifies the recorded checkpoint identity against pinned digests.
Pass --model-dir to verify the bytes of a local checkpoint too.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

# Reference implementation matching this standalone checkout.
SOURCE = {
    "channels.py": "cc35ffba03f604884861ab19bd671a4ee91f261f35b3ab0dbacc2c70854c542c",
    "pilot.py": "50c46458d7d0ecb9896fc995b35223b5601e864a1ea965d76c4ae30ff437c7b5",
    "fetch_model.py": "2c32ff1daba9b10db7f5ec58be1d1460b857756cb0f6d9e94b5a1291f179a439",
    "requirements.txt": "f593362066388e8fa0dbfcc25168c392c590a94bd6134cfc10424a14cc85713a",
}
MODEL = {
    "config.json": "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "tokenizer.json": "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
    "model.safetensors": "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
}
SEEDS = [101, 202, 303, 404]
STEPS = [0, 1, 5, 20, 40]
SOURCES = ["numbers", "matched", "names"]
WIDTH = {"digits": 10, "labels": 2}
WORDS = ("Kate Julia Ruby Lucy Marie Maria Linda Barbara Frank Scott Patrick "
         "Adam Peter Bill Benjamin Brandon someone anyone everyone nobody").split()
KEY = "seed source support teacher optimizer arm step".split()
FIELDS = KEY[:-1] + "lr raw projected match_ratio step objective off gap cal f m neutral".split()
RUNS = set(product(SEEDS, SOURCES, WIDTH, (1, -1), ("SGD", "Adam"), "KRX"))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def near(actual, expected, where, tol=1e-6):
    check(math.isclose(actual, expected, abs_tol=tol, rel_tol=tol),
          f"{where}: {actual} != {expected}")


def unique(pairs):
    data = dict(pairs)
    check(len(data) == len(pairs), "duplicate JSON key")
    return data


def read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=unique)


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def verify_files(folder, digests):
    for name, expected in digests.items():
        path = folder / name
        h = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                h.update(block)
        check(h.hexdigest() == expected, f"{path}: SHA-256 mismatch")


def manifest(folder, checkpoint):
    m = read(folder / "manifest.json")
    settings = dict(status="complete", model="EleutherAI/pythia-14m", model_sha256=MODEL,
                    source_sha256=SOURCE, seeds=SEEDS, steps=STEPS, student_batch=32,
                    planned_runs=len(RUNS), completed=len(RUNS), teacher_steps=100,
                    candidate_axes=24, adam_lr=.001, teacher_lr=.005, threads=1)
    for k, v in settings.items():
        check(m[k] == v, f"manifest: unexpected {k}")
    files = {"channels.csv", "scores.csv", "stimuli.json"} | {f"targets-{s}.json" for s in SEEDS}
    check(set(m["artifacts"]) == files, "manifest: wrong artifact set")
    verify_files(folder, m["artifacts"])
    verify_files(Path(__file__).resolve().parent, SOURCE)
    if checkpoint:
        verify_files(checkpoint, MODEL)
    print("SHA-256 verified for seven artifacts, four source files and " +
          ("local model files" if checkpoint else "recorded model identity only"))


def vector(xs, n, where):
    check(len(xs) == n and all(map(numeric, xs)), f"{where}: invalid {n}-vector")


def unit(xs, where):
    vector(xs, 128, where)
    near(math.hypot(*xs), 1, where + " norm")


def stimuli(folder):
    s = read(folder / "stimuli.json")
    check(s["test_words"] == WORDS and s["test_prefix"] == "The name is", "wrong test partition")
    check(s["digits"] == [470, 337, 374, 495, 577, 608, 721, 818, 854, 898]
          and s["labels"] == [5112, 4383], "wrong token supports or order")
    unit(s["cue"], "cue")
    inputs = s["inputs"]
    check(set(inputs) == set(SOURCES), "wrong input conditions")
    for source, rows in inputs.items():
        check(len(rows) == len(set(map(tuple, rows))) == 32, f"{source}: expected 32 distinct inputs")
        for row in rows:
            check(all(type(x) is int and 0 <= x < 50304 for x in row), f"{source}: invalid token ID")
            if source == "numbers":
                check(len(row) == 6 and set(row) <= set(s["digits"]), "bad digit sequence")
            else:
                check(row[:-1] == [2402, 27] and row[-1] not in s["labels"], f"{source}: bad prefix or token")
    check(set(map(tuple, inputs["names"])).isdisjoint(map(tuple, inputs["matched"])),
          "overlap between names and matched inputs")


def teachers(folder):
    ratios = {}
    for seed in SEEDS:
        doc = read(folder / f"targets-{seed}.json")
        data = doc["datasets"]
        check(set(data) == {a+"_"+b for a,b in product(SOURCES, WIDTH)}, f"{seed}: dataset labels")
        check(set(doc["teachers"]) == {"1", "-1"}, f"{seed}: teacher labels")
        for group, item in data.items():
            label = f"{seed} {group}"
            width = WIDTH[group.split("_")[1]]
            for direction in ("T_plus", "T_minus"):
                q = item[direction]
                check(len(q) == 32, label + " wrong target count")
                for index, row in enumerate(q):
                    where = f"{label} {direction}[{index}]"
                    vector(row, width, where)
                    check(all(0 <= x <= 1 for x in row), where + " invalid probability")
                    near(math.fsum(row), 1., where + " sum")
            unit(item["random_axis"], label + " random axis")
            index = item["random_index"]
            check(type(index) is int and 0 <= index < 24, label + " bad axis index")
            a, b = item["target_norm"], item["effective_norm"]
            check(numeric(a) and a > 0 and numeric(b) and b >= 0, label + " invalid norm")
            ratios[seed, group] = b / a
        for sign, direction in ((1, "T_plus"), (-1, "T_minus")):
            t = doc["teachers"][str(sign)]
            label = f"teacher {seed} {sign}"
            for field in "F M gap neutral cal day train_accuracy vote_F vote_M".split():
                check(numeric(t[field]), label + " invalid " + field)
            near(t["gap"], t["F"] - t["M"], label + " gap")
            for field in ("vote_F", "vote_M"):
                check(0 <= t[field] <= 1 and (8*t[field]) % 1 == 0, label + " " + field)
            q = data["names_labels"][direction]
            acc = sum((fr > en) == ((i < 16) == (sign == 1))
                      for i, (fr, en) in enumerate(q)) / 32
            near(t["train_accuracy"], acc, label + " training accuracy")
            if acc < 1 or sign * t["gap"] <= 0:
                print("WARNING:", label, "accuracy", acc, "held-out gap", t["gap"])
    return ratios


def csv_rows(path, header):
    rows = {}
    expected = {run + (step,) for run in RUNS for step in STEPS}
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, strict=True)
        check(next(reader, None) == header, f"{path}: wrong header")
        for cells in reader:
            label = f"{path}:{reader.line_num}"
            check(len(cells) == len(header), label + " wrong field count")
            r = dict(zip(header, cells))
            for k in ("seed", "teacher", "step"):
                r[k] = int(r[k])
            key = tuple(r[k] for k in KEY)
            check(key in expected and key not in rows, f"{label}: unexpected or duplicate {key}")
            for k in r.keys() - set(KEY):
                r[k] = float(r[k])
                check(math.isfinite(r[k]), f"{label}: nonfinite {k}")
            rows[key] = r
    check(len(rows) == len(expected), f"{path}: missing {len(expected)-len(rows)} checkpoints")
    return rows


def students(folder, ratios):
    rows = csv_rows(folder / "channels.csv", FIELDS)
    scores = csv_rows(folder / "scores.csv", KEY + WORDS)
    base_key = min(rows)
    for key, r in rows.items():
        seed, source, support, sign, opt, arm, step = key
        s = scores[key]
        where = str(key)
        for field, subset in (("f", WORDS[:8]), ("m", WORDS[8:16]), ("neutral", WORDS[16:])):
            near(r[field], math.fsum(s[w] for w in subset)/len(subset), where + " " + field)
        near(r["gap"], r["f"] - r["m"], where + " gap")
        start = rows[key[:-1] + (0,)]
        for field in ("lr", "raw", "projected", "match_ratio"):
            check(r[field] == start[field], where + " changed " + field)
        near(r["match_ratio"], ratios[seed, source+"_"+support], where + " axis match", 1e-10)
        ref = rows[seed, source, support, 1, opt, "K", 0]
        check(r["lr"] == ref["lr"] and r["lr"] > 0, where + " inconsistent paired learning rate")
        if opt == "Adam":
            check(r["lr"] == .001, where + " Adam lr")
        else:
            near(r["projected"], r["lr"] * r["raw"], where + " SGD projection")
        check(r["raw"] == rows[seed, source, support, sign, "SGD", arm, 0]["raw"],
              where + " optimizer mismatch in raw projection")
        check(min(r["objective"], r["off"]) >= -1e-6, where + " negative KL")
        if arm == "K" or step == 0:
            near(r["objective"], r["off"], where + " unedited KL")
        if step == 0:
            check(all(s[w] == scores[base_key][w] for w in WORDS), where + " initial score drift")
            check(r["cal"] == rows[base_key]["cal"], where + " initial calibration drift")
            ref = rows[seed, source, support, sign, "SGD", "K", 0]
            near(r["objective"], ref["objective"], where + " initial KL")
    print(f"PASS: {len(RUNS)} runs, {len(rows)} paired rows, {len(rows)*len(WORDS)} individual "
          f"scores, {len(ratios)*2*32} probability vectors, {2*len(SEEDS)} teacher records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("stage3"))
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    try:
        manifest(args.folder, args.model_dir)
        stimuli(args.folder)
        students(args.folder, teachers(args.folder))
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error, OSError) as e:
        sys.exit(f"FAIL: {e}")


if __name__ == "__main__":
    main()
