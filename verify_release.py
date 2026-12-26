"""Validate a generated run offline, with optional exact reproduction checks."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify_docs():
    for doc in ROOT.glob("README*.md"):
        for href in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if href.startswith(("http:", "https:", "#")):
                continue
            dest = ROOT / href.split("#")[0]
            if not dest.exists():
                raise ValueError((doc.name, href))
    print("PASS local README links")


def verify(output, exact=False):
    """Rerun the original validation scripts without modifying the output."""
    output = Path(output).resolve(strict=True)
    for script in ("check_artifacts", "check_channels", "shuffle_summary",
                   "assignment_summary", "trajectory"):
        command = [sys.executable, "-B", str(ROOT / f"{script}.py")]
        if script == "check_artifacts" and exact:
            command.append("--exact")
        result = subprocess.run(command, cwd=output, stdout=subprocess.PIPE)
        result.check_returncode()
        if script in {"shuffle_summary", "assignment_summary", "trajectory"}:
            saved = (output / f"{script}.txt").read_bytes()
            if result.stdout != saved:
                raise ValueError(f"Regenerated summary differs from {script}.txt")
        print("PASS", script)

    if not exact:
        return
    entries = (ROOT / "reference.sha256").read_text(encoding="utf-8").splitlines()
    files = {}
    for line in entries:
        sha, name = line.split("  ", 1)
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid path in reference.sha256")
        files[name] = sha
    if len(files) != 31:
        raise ValueError("Incomplete reference inventory")
    changed = [name for name, sha in files.items()
               if not (output / name).is_file() or
               hashlib.sha256((output / name).read_bytes()).hexdigest() != sha]
    if changed:
        raise ValueError("Different or missing outputs: " + ", ".join(changed))
    print("PASS", len(files), "byte-identical outputs. Run-specific manifests excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="Fresh run folder. Omit to check README links only.")
    parser.add_argument("--exact", action="store_true", help="Require all 31 files to match the reference run.")
    args = parser.parse_args()
    if args.exact and args.output is None:
        parser.error("--exact requires a run folder")
    verify_docs()
    if args.output is not None:
        verify(args.output, args.exact)
