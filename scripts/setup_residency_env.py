"""Create a separate interpreter using immutable existing dependencies; no pip install."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import venv

root = Path(__file__).resolve().parents[1]
source = root / 'runtime/vllm'
installed = root / '.venv/lib/python3.14/site-packages'
env = root / '.venv-residency'
if env.exists():
    raise SystemExit('Refusing to overwrite existing isolated environment')
venv.EnvBuilder(with_pip=False).create(env)
site = next((env/'lib').glob('python*/site-packages'))
(site/'residency.pth').write_text(f'{source}\n{root}\n{installed}\n')
for binary in (installed/'vllm').rglob('*.so'):
    destination = source/'vllm'/binary.relative_to(installed/'vllm')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.symlink_to(binary)
(source/'vllm/_version.py').write_bytes((installed/'vllm/_version.py').read_bytes())
manifest = {'upstream_commit': subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
            'project_start_commit': '5f0425a52b4d3e5b00a75b020c5532a13383053d',
            'python': sys.version, 'dependency_directory': str(installed),
            'environment': str(env), 'source':str(source), 'installed_source_sha256': {}}
diffs = []
for original in sorted((installed/'vllm').rglob('*.py')):
    relative = original.relative_to(installed/'vllm')
    manifest['installed_source_sha256'][str(relative)] = hashlib.sha256(original.read_bytes()).hexdigest()
    upstream = source/'vllm'/relative
    before = upstream.read_text().splitlines(True) if upstream.exists() else []
    after = original.read_text().splitlines(True)
    diffs.extend(difflib.unified_diff(before, after, fromfile='a/vllm/'+str(relative), tofile='b/vllm/'+str(relative)))
output = root/'experiments/cpu_expert_loading_provenance'
output.mkdir(parents=True, exist_ok=False)
(output/'installed_changes.patch').write_text(''.join(diffs))
(output/'inventory.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (output/'packages.txt').open('w') as stream:
    subprocess.run([str(root/'.venv/bin/python'),'-m','pip','freeze'],stdout=stream,check=True)
print(env)
