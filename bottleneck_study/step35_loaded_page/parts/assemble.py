"""Assemble page/index.html from the step31 page (styles, number / table / line drawing code) and the parts in this folder.
usage: assemble.py      (run once per structural change; page/index.html is what gets published)"""
from pathlib import Path
here = Path(__file__).resolve().parent; old = (here.parent.parent / 'step31_original_mlp/page/index.html').read_text().split('\n')
css = old[:66] + [l for l in (here / 'extra.css').read_text().split('\n') if l] + ['</style>', '']
head = old[152:233]                       # <script>, formats, colours, num and rows drawing
line = old[262:417]                       # line graphs
a, b = line.index('  const LINE = {'), line.index('  };', line.index('  const LINE = {'))
line = line[:a] + (here / 'line_cfg.js').read_text().rstrip('\n').split('\n') + line[b + 1:]
import sys, re
body = (here / 'body.html').read_text().rstrip('\n')
if '--timeline' in sys.argv:          # sections that need the timeline requests (step34)
    mark = '  <section class="vp-sec" id="budget">'
    assert body.count(mark) == 1
    import json
    texts = json.loads((here / 'texts.json').read_text())      # headings and paragraphs, written from the measured numbers
    def fill(name):
        s = (here / name).read_text().rstrip('\n')
        for k in re.findall('@@([A-Z0-9_]+)@@', s): s = s.replace('@@' + k + '@@', texts[k])
        return s
    body = body.replace(mark, fill('body_timeline.tpl.html') + '\n\n' + mark)
    mark = '  <section class="vp-sec" id="repro">'; assert body.count(mark) == 1
    body = body.replace(mark, fill('body_dispatch.tpl.html') + '\n\n' + mark)
    mark = '    <!-- budget timelines -->'; assert body.count(mark) == 1
    body = body.replace(mark, fill('body_budget_tl.tpl.html'))
    for mark, name in (('  <!-- ridge section -->', 'body_ridge.tpl.html'), ('      <!-- ridge method -->', 'body_ridge_method.tpl.html'), ('      <!-- ridge mix -->', 'body_ridge_mix.tpl.html')):
        assert body.count(mark) == 1, mark
        body = body.replace(mark, fill(name) if (here / name).exists() else '')
    if (here / 'body_ridge_mix.tpl.html').exists():      # four panels in the copy-mix figure: two by two
        a = body.index('<section class="vp-sec" id="mix">'); b = body.index('</section>', a); assert body[a:b].count('<div class="vp-grid3">') == 1
        assert body[a:b].count('one scale for the three graphs') == 1
        body = body[:a] + body[a:b].replace('<div class="vp-grid3">', '<div class="vp-grid">').replace('one scale for the three graphs', 'one scale for the four graphs') + body[b:]
text = '\n'.join(css + [body, ''] + head + line) + (here / 'cols.js').read_text()
edits = [
    ("    const rows = figRows(tb.dataset.fig);", "    const rows0 = figRows(tb.dataset.fig), rows = rows0 && tb.dataset.panel ? rows0.filter((r) => r.panel === tb.dataset.panel) : rows0;"),
    ("int: fi, ratio: f3, r2: f2,", "int: fi, ratio: f3, r2: f2, r4: d3.format('.4f'),"),
    ("    'LRU': {color: MUTED},", "    'Ridge head': {color: C(0)}, 'Oracle, same policy': {color: MUTED, dash: '4 3'}, 'MLP head, 8.3% loaded': {color: C(2), dash: '4 3'}, 'MLP head, 12.5% loaded': {color: C(2)},\n    'Oracle, 8.3% loaded': {color: MUTED, dash: '4 3'}, 'Oracle, 12.5% loaded': {color: MUTED},\n    'MLP head, budget 8, each loaded size': {color: C(0), noLine: true}, 'MLP head, 8.3% loaded, budgets 1 to 16': {color: C(2), dash: '4 3'}, 'MLP head, 12.5% loaded, budgets 1 to 16': {color: C(2)},\n    'LRU': {color: MUTED},"),
    ("    const pts = all.filter((r) => num(r[cfg.y]) !== null && (cfg.ordinal || num(r[xf]) !== null));", "    const pts = all.filter((r) => num(r[cfg.y]) !== null && (cfg.ordinal || num(r[xf]) !== null) && !(cfg.skip || []).includes(r.series));"),
    ("      grp.append('path').attr('d',", "      if (!s.noLine) grp.append('path').attr('d',"),
    ("      if (cfg.pointName) tip.append(", "      if (cfg.loaded && num(r.slots) !== null) tip.append('div').attr('class', 'vp-tip-l').text(fi(num(r.slots)) + ' cache slots' + (num(r.cache_gib) !== null ? ' · ' + f2(num(r.cache_gib)) + ' GiB' : ''));\n      if (cfg.pointName) tip.append("),
]
for x, y in edits:
    assert text.count(x) == 1, x
    text = text.replace(x, y)
out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else here.parent / 'page/index.html'
out.parent.mkdir(exist_ok=True)
out.write_text(text)
print(len(text), 'bytes')
