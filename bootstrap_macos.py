# Bootstrap in a disposable arm64 environment from official PyPI only.
import subprocess,json,hashlib,concurrent.futures,sys
from pathlib import Path
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
tags=list(sys_tags())
def fetch(pkg):
    name,v=pkg.split('==')
    cmd=['curl','--retry','2','--max-time','120','-fsSL']
    info=json.loads(subprocess.check_output(cmd+['https://pypi.org/pypi/'+name+'/'+v+'/json']))
    def priority(f):
        if not f['filename'].endswith('.whl'): return 100000
        return min([tags.index(t) for t in parse_wheel_filename(f['filename'])[-1] if t in tags] or [100000])
    f=min(info['urls'], key=priority)
    assert priority(f)<100000 and f['url'].startswith('https://files.pythonhosted.org/'),pkg
    p=Path('wheels')/Path(f['filename']).name
    if not p.exists(): subprocess.run(cmd+[f['url'],'-o',str(p)],check=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==f['digests']['sha256']
    print(p,flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as e: list(e.map(fetch,sys.argv[1:]))
