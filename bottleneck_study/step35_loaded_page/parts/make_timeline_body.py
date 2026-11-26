"""Writes parts/body_timeline.tpl.html: the sections of the page that need the timeline requests (step34).
Headings and paragraphs are placeholders (@@KEY@@) filled by assemble.py from parts/texts.json.
usage: make_timeline_body.py"""
import re
from pathlib import Path

import json
ROWS = json.loads((Path(__file__).resolve().parent.parent / 'figures.json').read_text())['rows']
RIDGE = any(r['fig'] == 'ttable' and r.get('panel') == 'Ridge head' for r in ROWS)      # the ridge-head sweep is measured
P = ['No head', 'MLP head'] + (['Ridge head'] if RIDGE else []) + ['Oracle, same policy']
S = {'No head': 'none', 'MLP head': 'mlp', 'Ridge head': 'ridge', 'Oracle, same policy': 'oracle'}
SHORT = {'Oracle, same policy': 'Oracle'}


def grid(cfg, idp, titles, cls=None, panels=P):
    cls = cls if cls and len(panels) != 3 else 'vp-grid3' if len(panels) == 3 else 'vp-grid'      # two or four graphs: two columns; three: three columns
    out = [f'    <div class="{cls}">']
    for p in panels:
        out.append(f'      <div class="vp-fig" id="{idp}-{S[p]}">\n        <h3 class="vp-h3">{titles[p]}</h3>\n'
                   f'        <div class="vp-chart" data-draw="cols" data-legend="off" data-cfg="{cfg}" data-panel="{p}" data-source="results"></div>\n      </div>')
    return '\n'.join(out + ['    </div>'])


def table(fig, cols, panel, first=('xlabel', 'Loaded')):
    th = ''.join(f'<th class="vp-th vp-num" data-field="{f}"' + (f' data-fmt="{fmt}"' if fmt else '') + f'>{name}</th>' for f, fmt, name in cols)
    return (f'      <div class="vp-scroll"><table class="vp-table" data-source="results" data-row-key="key">\n'
            f'        <thead><tr><th class="vp-th vp-num" data-field="{first[0]}">{first[1]}</th>{th}</tr></thead>\n'
            f'        <tbody data-draw="rows" data-fig="{fig}" data-panel="{panel}"></tbody>\n      </table></div>')


def tables(idp, title, fig, cols, cap, panels=P):
    out = [f'    <details class="vp-notes vp-numbers" id="{idp}">\n      <summary class="vp-notes-sum">{title}</summary>']
    for p in panels: out.append(f'      <h3 class="vp-h3">{p}</h3>\n' + table(fig, cols, p))
    return '\n'.join(out + [f'      <p class="vp-cap">{cap}</p>\n    </details>'])


same = {p: p for p in P}
TIME_COLS = [('latency_s', 's2', 'Latency'), ('stall_s', 's2', 'Stalled on copies'), ('stall_pct', 'pct1', 'Stalled share'), ('base_s', 's2', 'Base'), ('mgmt_s', 's2', 'Dispatch and management'),
             ('predictor_ms', 'ms', 'Predictor'), ('link_busy_pct', 'pct1', 'Link busy'), ('gib_s', 'r2', 'GiB per second')]
ACC_COLS = [('net_s', 'ss2', 'Net change'), ('need_s', 'ss2', 'Needed copies'), ('bad_s', 'ss2', 'Bad prefetch copies'), ('hidden_s', 'ss2', 'Hidden behind computation'),
            ('hiddisp_s', 'ss2', 'Hidden behind dispatch'), ('mgmt_s', 'ss2', 'Dispatch and management'), ('pred_s', 'ss2', 'Predictor'), ('other_s', 'ss2', 'Other'), ('ratio', 'ratio', 'Latency ratio')]
HID_COLS = [('exposed_pre_pct', 'pct1', 'Prefetch copy time exposed'), ('hidden_disp_pct', 'pct1', 'Hidden behind dispatch'), ('hidden_comp_pct', 'pct1', 'Hidden behind computation'),
            ('compute_used_pct', 'pct1', 'Compute time with a hidden copy'), ('between_busy_pct', 'pct1', 'Link busy between dispatch and next layer'), ('exposed_bad_s', 's2', 'Stall behind bad prefetches'),
            ('lead_ms', 'ms1', 'Median lead'), ('reload_after_prefetch', 'int', 'Reloads after eviction by a prefetch')]
LINK_COLS = [('pass_ms', 'ms', 'Pass length'), ('stall_pass_ms', 'ms', 'Stalled'), ('compute_ms', 'ms', 'Computation'), ('mgmt_pass_ms', 'ms', 'Dispatch'), ('gib_pass', 'r2', 'GiB per pass'), ('busy_pct', 'pct1', 'Link busy')]
BUD_COLS = [('latency_s', 's2', 'Latency'), ('ratio', 'ratio', 'Ratio to no head'), ('prefetches', 'int', 'Prefetches'), ('bad_pct', 'pct1', 'Bad share'), ('gib_pass', 'r2', 'GiB per pass'),
            ('link_busy_pct', 'pct1', 'Link busy'), ('exposed_bad_s', 's2', 'Stall behind bad prefetches'), ('mgmt_s', 's2', 'Dispatch and management'), ('hidden_comp_pct', 'pct1', 'Prefetch copy time hidden behind computation'),
            ('compute_used_pct', 'pct1', 'Compute time with a hidden copy')]
BP = ['MLP head · 12.5%', 'Oracle · 12.5%', 'MLP head · 8.3%', 'Oracle · 8.3%']
have = {r['panel'] for r in ROWS if r['fig'] == 'bhide'}
BP = [p for p in BP if p in have]      # budget panels that are measured
S.update({p: re.sub('[^a-z0-9]+', '-', p.lower()).strip('-') for p in BP})


def line(idp, title, cfg, cap):
    return (f'      <div class="vp-fig" id="{idp}">\n        <h3 class="vp-h3">{title}</h3>\n        <div class="vp-chart" data-draw="line" data-cfg="{cfg}" data-source="results"></div>\n'
            f'        <p class="vp-cap">{cap}</p>\n      </div>')


html = f"""  <section class="vp-sec" id="time">
    <h2 class="vp-h2">@@H_TIME@@</h2>
    <p class="vp-p">@@P_TIME@@</p>
    <div class="vp-legend" data-draw="legend" data-cfg="time" data-source="results"></div>
{grid('time', 'time', same)}
    <p class="vp-cap">Seconds per 96-token request, one scale for all graphs. A stall is the time a layer waits for experts; it is divided by what the link was doing meanwhile. Base is everything that is not a stall, the predictor, or dispatch and cache management: the model's layers, the draft, sampling and the engine.</p>
{grid('timeShare', 'share', {p: p + ', as shares' for p in P})}
    <p class="vp-cap">@@C_SHARE@@</p>
{tables('time-numbers', 'Numbers: time split at every loaded size', 'ttable', TIME_COLS, 'Means over the timeline requests of ten prompts. Link busy is the share of the request during which a copy was running. GiB per second is all data copied divided by the length of the request; the link moves 12.5 GiB per second when busy.')}
  </section>

  <section class="vp-sec" id="account">
    <h2 class="vp-h2">@@H_ACCOUNT@@</h2>
    <p class="vp-p">@@P_ACCOUNT@@</p>
    <div class="vp-legend" data-draw="legend" data-cfg="account" data-source="results"></div>
{grid('account', 'account', {p: SHORT.get(p, p) + ' against no head' for p in P[1:]}, 'vp-grid', P[1:])}
    <p class="vp-cap">Seconds per request on the same prompts, one scale for all graphs. Bars below zero make the request faster, bars above zero make it slower; the black line is the net change. A request's latency is the link time of all its copies, minus the part hidden outside stalls, plus the time outside stalls, so the parts add up to the net change exactly. The two sizes below 1% loaded are off this scale and only in the table: there the MLP head is 5.5 s and 17.2 s slower, almost all of it bad prefetch copies.</p>
    <p class="vp-p">@@P_ACCOUNT2@@</p>
{tables('account-numbers', 'Numbers: the change against no head, by cause', 'atable', ACC_COLS, 'Needed copies: link time of demand copies and good prefetches, minus the link time of the demand copies without a head. Bad prefetch copies: link time of prefetches that were never used. Hidden behind computation or behind dispatch: copy time that ran while no layer was waiting, split by what the host was doing. Other: base time and idle link time inside stalls.', P[1:])}
  </section>

  <section class="vp-sec" id="hidden">
    <h2 class="vp-h2">@@H_HIDDEN@@</h2>
    <p class="vp-p">@@P_HIDDEN@@</p>
    <div class="vp-legend" data-draw="legend" data-cfg="hide" data-source="results"></div>
{grid('hide', 'hide', {p: p + ': copied per pass' for p in P})}
    <p class="vp-cap">GiB of expert weights copied per verification pass, by type. Solid is exposed (a layer was waiting). The two lighter shades are hidden: behind the host's prefetch dispatch (medium) and behind model computation (light). Mean over the verification passes of a request, the prompt pass left out. One scale for all graphs.</p>
{grid('hideRate', 'rate', {p: p + ': link throughput' for p in P})}
    <p class="vp-cap">The same copies per unit of time: GiB copied in a pass divided by the length of the pass. The dotted line is the link copying without pause.</p>
{grid('hidePct', 'hidepct', {p: SHORT.get(p, p) + ': share of compute time with a hidden copy running' for p in P[1:]}, 'vp-grid', P[1:])}
    <p class="vp-cap">@@C_HIDEPCT@@</p>
    <p class="vp-p">@@P_HIDDEN2@@</p>
{tables('hidden-numbers', 'Numbers: where prefetch copy time falls, and timing of prefetches', 'ttable', HID_COLS, 'Per request, means over ten prompts. The first three columns split the link time of all prefetches and add up to 100%. Compute time is the base time of the request. Lead is the time from a prefetch landing to its first use. A reload is a demand copy of an expert that a prefetch had evicted earlier in the same pass.', P[1:])}
  </section>

  <section class="vp-sec" id="link">
    <h2 class="vp-h2">@@H_LINK@@</h2>
    <p class="vp-p">@@P_LINK@@</p>
    <div class="vp-grid">
{line('link-busy', 'Share of the request with a copy running', 'linkBusy', '@@C_LINKBUSY@@')}
{line('link-gib', 'Data copied per verification pass', 'linkGib', '@@C_LINKGIB@@')}
    </div>
{tables('link-numbers', 'Numbers: one verification pass at every loaded size', 'link', LINK_COLS, 'Means over the verification passes of ten prompts, prompt pass left out. A pass is three positions through 48 layers. Computation is the time outside stalls and outside dispatch.', P)}
    <h3 class="vp-h3">One request, pass by pass</h3>
    <p class="vp-p">Each bar is one verification pass, averaged over the prompts that reach it. Choose a configuration and a loaded size.</p>
    <div class="vp-pick" data-draw="pick" data-fig="pass" data-source="results"></div>
    <div class="vp-legend" data-draw="legend" data-cfg="passGib" data-source="results"></div>
    <div class="vp-grid3">
      <div class="vp-fig" id="pass-gib">
        <h3 class="vp-h3">Data copied per pass, by type</h3>
        <div class="vp-chart" data-draw="cols" data-legend="off" data-cfg="passGib" data-follow="pass" data-source="results"></div>
        <p class="vp-cap">GiB per pass. The scale is shared by the configurations at one loaded size.</p>
      </div>
      <div class="vp-fig" id="pass-rate">
        <h3 class="vp-h3">Link throughput per pass</h3>
        <div class="vp-chart" data-draw="cols" data-legend="off" data-cfg="passRate" data-follow="pass" data-source="results"></div>
        <p class="vp-cap">GiB copied in the pass divided by the length of the pass. The dotted line is the link copying without pause.</p>
      </div>
      <div class="vp-fig" id="pass-pct">
        <h3 class="vp-h3">Share of the pass's compute time with a hidden copy running</h3>
        <div class="vp-chart" data-draw="cols" data-legend="off" data-cfg="passPct" data-follow="pass" data-source="results"></div>
        <p class="vp-cap">The first verification pass has no prediction yet, so nothing is prefetched in it. After that the pattern does not change over the request.</p>
      </div>
    </div>
  </section>
"""

budget_tl = f"""    <h3 class="vp-h3">@@H_BUDTL@@</h3>
    <p class="vp-p">@@P_BUDTL@@</p>
    <div class="vp-grid3">
{line('bbad-gib', 'All data copied per pass', 'bbadGib', 'MLP head, one point per budget (label). Without a head: <b data-draw="num" data-source="results" data-field="gib_pass" data-where="key=blink.mlp-head-12-5.0" data-fmt="r2">—</b> GiB per pass at 12.5% loaded.')}
{line('bbad-bad', 'Bad prefetches copied per pass', 'bbadBad', 'The part of the traffic that is never used.')}
{line('bbad-stall', 'Stall time behind bad prefetch copies', 'bbadStall', 'Seconds per request in which a layer waited while a bad prefetch was being copied.')}
    </div>
    <div class="vp-legend" data-draw="legend" data-cfg="bHide" data-source="results"></div>
{grid('bHide', 'bhide', {p: p + ' loaded: copied per pass, by budget' for p in BP}, 'vp-grid', BP)}
    <p class="vp-cap">GiB per verification pass by type. Solid is exposed, medium is hidden behind dispatch, light is hidden behind computation. Budget 0 is no head. One scale for all graphs.</p>
    <div class="vp-legend" data-draw="legend" data-cfg="bAccount" data-source="results"></div>
{grid('bAccount', 'baccount', {p: p + ' loaded: change against no head, by budget' for p in BP}, 'vp-grid', BP)}
    <p class="vp-cap">Seconds per request. Bars below zero make the request faster; the black line is the net change. One scale for all graphs.</p>
{tables('budget-tl-numbers', 'Numbers: timeline results at every budget', 'bttable', BUD_COLS, 'Timeline requests of ten prompts (latency here includes the log, about 0.5% above the table before). Budget 0 is no head.', BP)}
"""

dispatch = f"""  <section class="vp-sec" id="dispatch">
    <h2 class="vp-h2">@@H_DISPATCH@@</h2>
    <p class="vp-p">@@P_DISPATCH@@</p>
    <div class="vp-fig" id="dispatch-numbers">
      <h3 class="vp-h3">Original dispatch against cheaper dispatch, same prefetch decisions</h3>
      <div class="vp-scroll"><table class="vp-table" data-source="results" data-row-key="key">
        <thead><tr><th class="vp-th" data-field="series">Loaded · configuration</th><th class="vp-th vp-num" data-field="mgmt_orig" data-fmt="s2">Dispatch and management, original</th><th class="vp-th vp-num" data-field="mgmt_fast" data-fmt="s2">cheaper</th><th class="vp-th vp-num" data-field="lat_orig" data-fmt="s2">Latency, original</th><th class="vp-th vp-num" data-field="lat_fast" data-fmt="s2">cheaper</th><th class="vp-th vp-num" data-field="ratio_orig" data-fmt="ratio">Ratio to no head, original</th><th class="vp-th vp-num" data-field="ratio_fast" data-fmt="ratio">cheaper</th></tr></thead>
        <tbody data-draw="rows" data-fig="pfcmp"></tbody>
      </table></div>
      <p class="vp-cap">@@C_DISPATCH@@</p>
    </div>
  </section>
"""
HEAD_COLS = [('ratio_mlp', 'ratio', 'Ratio to no head: MLP'), ('ratio_ridge', 'ratio', 'ridge'), ('d_ratio', 'r4', 'Ridge minus MLP'), ('faster_mlp', None, 'Prompts faster: MLP'), ('faster_ridge', None, 'ridge'),
             ('bad_mlp', 'pct1', 'Bad share: MLP'), ('bad_ridge', 'pct1', 'ridge'), ('hit_mlp', 'pct1', 'Hit rate: MLP'), ('hit_ridge', 'pct1', 'ridge'),
             ('prefetched_mlp', 'int', 'Prefetches: MLP'), ('prefetched_ridge', 'int', 'ridge'), ('pred_ms_mlp', 'int', 'Predictor, ms: MLP'), ('pred_ms_ridge', 'int', 'ridge')]
th = ''.join(f'<th class="vp-th vp-num" data-field="{f}"' + (f' data-fmt="{fmt}"' if fmt else '') + f'>{name}</th>' for f, fmt, name in HEAD_COLS)
ridge = f"""  <section class="vp-sec" id="ridge">
    <h2 class="vp-h2">@@H_RIDGE@@</h2>
    <p class="vp-p">@@P_RIDGE@@</p>
    <div class="vp-fig" id="ridge-numbers">
      <h3 class="vp-h3">Ridge head against MLP head at every loaded size</h3>
      <div class="vp-scroll"><table class="vp-table" data-source="results" data-row-key="key">
        <thead><tr><th class="vp-th vp-num" data-field="series">Loaded</th>{th}</tr></thead>
        <tbody data-draw="rows" data-fig="heads"></tbody>
      </table></div>
      <p class="vp-cap">@@C_RIDGE@@</p>
    </div>
  </section>
"""
ridge_method = """      <div class="vp-method"><dt class="vp-dt">Ridge head <span class="vp-tag">default prefetch</span></dt><dd class="vp-md"><p class="vp-mp">The team's ridge-regression head in place of the MLP head, with the same prefetch and eviction policy.</p><ul class="vp-facts"><li class="vp-fact"><span class="vp-fk">Head</span><span class="vp-fv">One linear map from the same 4,096 draft features to the 6,144 expert scores (25.2 million weights, against 2.6 million in the MLP head); trained on the same 1,463 requests; scored on the CPU. It is the current ridge head of the midterm report: the weights file has the checksum recorded in the midterm benchmark.</span></li><li class="vp-fact"><span class="vp-fk">Runs</span><span class="vp-fv">Measured in its own runs, each with its own no-head requests; its ratio is against those.</span></li></ul></dd></div>
"""
ridge_mix = """      <div class="vp-fig" id="mix-ridge">
        <h3 class="vp-h3">Ridge head</h3>
        <div class="vp-chart" data-draw="cols" data-legend="off" data-cfg="mix" data-panel="Ridge head" data-source="results"></div>
      </div>
"""
here = Path(__file__).resolve().parent
for name, text in (('body_ridge.tpl.html', ridge), ('body_ridge_method.tpl.html', ridge_method), ('body_ridge_mix.tpl.html', ridge_mix)):
    if RIDGE: (here / name).write_text(text)
    elif (here / name).exists(): (here / name).unlink()
(here / 'body_timeline.tpl.html').write_text(html)
(here / 'body_budget_tl.tpl.html').write_text(budget_tl)
(here / 'body_dispatch.tpl.html').write_text(dispatch)
print(len(html), len(budget_tl), len(dispatch), 'bytes')
