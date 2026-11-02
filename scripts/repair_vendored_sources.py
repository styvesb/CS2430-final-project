"""Approved local supplement for unpopulated upstream submodule directories."""
import hashlib
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
installed=root/'.venv/lib/python3.14/site-packages/vllm/third_party'
source=root/'runtime/vllm/vllm/third_party'
records={}
for original in installed.rglob('*'):
    if not original.is_file() or '__pycache__' in original.parts or original.suffix in ('.pyc','.so'):
        continue
    target=source/original.relative_to(installed)
    if target.exists():
        continue
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(original,target)
    records[str(target.relative_to(root/'runtime/vllm'))]=hashlib.sha256(target.read_bytes()).hexdigest()
output=root/'experiments/vendored_source_repair.json'
if output.exists():
    previous=json.loads(output.read_text())
    previous.update(records)
    records=previous
output.write_text(json.dumps(records,indent=2)+'\n')
print(f'{len(records)} vendored files recorded')
