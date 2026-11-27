"""Local render check of the graphs page (no network access to the published page needed).

Wraps page/index.html in a stub of the dashboard runtime (dash.data / dash.draw / dash.colors, d3 from cdnjs),
embeds figures.json, renders it in headless Chrome and reports script errors, unfilled numbers and empty graphs.
The published page gets its styling from the dashboard type, so this checks the script and the layout only.

    python3 step27_graphs/render_check.py <out_dir>      # writes index.html, page.png, part*.png
"""
import json
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
page = (here / 'page/index.html').read_text()
rows = json.loads((here / 'figures.json').read_text())['rows']
stub = '''<!doctype html><html><head><meta charset="utf-8">
<style>:root{--color-fg:#1a1a1a;--color-bg:#fff;--color-muted:#666;--color-border:#ddd;--color-border-line:#ddd;--cds-text-secondary:#555;--cds-chart-muted:#9a9a9a;--cds-chart-grid:#e6e6e6;--cds-chart-axis:#888;--cds-chart-reference:#555;} body{font-family:sans-serif;margin:0;padding:16px;background:#fff;color:#1a1a1a}</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script>
window.__errors=[]; window.__pending=[];
window.addEventListener('error',function(e){window.__errors.push('window: '+e.message+' @'+e.lineno)});
var ROWS=%s;
window.dash={colors:['#4269d0','#efb118','#ff725c','#6cc5b0','#3ca951','#ff8ab7','#a463f2','#97bbf5'],
 data:function(){return {status:'ok',data:ROWS}}, draw:function(name,fn){if(!fn){window.__pending.filter(function(p){return p[0]===name}).forEach(function(p){document.querySelectorAll('[data-draw="'+name+'"]').forEach(function(el){p[1](el)})});return}window.__pending.push([name,fn])}};
window.addEventListener('DOMContentLoaded',function(){
  window.__pending.forEach(function(p){document.querySelectorAll('[data-draw="'+p[0]+'"]').forEach(function(el){try{p[1](el)}catch(e){window.__errors.push(p[0]+' '+(el.dataset.cfg||el.dataset.fig||el.dataset.where||'')+': '+e.message)}})});
  var empty=Array.from(document.querySelectorAll('[data-draw=num]')).filter(function(e){return e.textContent==='\\u2014'}).map(function(e){return e.dataset.where});
  var msgs=Array.from(document.querySelectorAll('.vp-chart-msg')).map(function(e){return (e.closest('[data-cfg]')||e.closest('[data-fig]')||{dataset:{}}).dataset.cfg||''});
  var d=document.createElement('pre');d.id='errs';d.textContent=JSON.stringify({errors:window.__errors,empty_numbers:empty,empty_graphs:msgs});document.body.prepend(d);
  var det=document.querySelector('details');if(det)det.open=true;
});
</script></head><body>
''' % json.dumps(rows)
(out / 'index.html').write_text(stub + page + '</body></html>')
chrome = ['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars', '--virtual-time-budget=8000']
url = 'file://' + str((out / 'index.html').resolve())
subprocess.run(chrome + ['--window-size=1250,24000', f'--screenshot={out / "page.png"}', url], capture_output=True, timeout=120)
dom = subprocess.run(chrome + ['--dump-dom', url], capture_output=True, text=True, timeout=120).stdout
found = re.search(r'<pre id="errs">([^<]*)', dom)
print(found.group(1).replace('&quot;', '"') if found else 'no report: the page script did not run')
try:
    from PIL import Image
    im = Image.open(out / 'page.png')
    for n, y in enumerate(range(0, im.size[1], 1300)): im.crop((0, y, im.size[0], min(im.size[1], y + 1300))).save(out / f'part{n}.png')
except ImportError:
    pass
