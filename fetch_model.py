"""Fetch only weights, configuration and tokenizer. No remote Python code."""
from pathlib import Path
import hashlib
import subprocess
import sys

files = {
    "config.json":"f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "tokenizer.json":"870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
    "model.safetensors":"116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
}
def ensure(path):
    root=Path(path)
    root.mkdir(exist_ok=True, parents=True)
    for name, expected in files.items():
        dest=root/name
        if not dest.exists():
            url="https://huggingface.co/EleutherAI/pythia-14m/resolve/main/"+name
            subprocess.run(["curl","-fsSL","--max-time","180",url,"-o",str(dest)],check=True)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Unexpected content in {dest}. Check the upstream revision.")
if __name__=="__main__":
    ensure(sys.argv[1])
