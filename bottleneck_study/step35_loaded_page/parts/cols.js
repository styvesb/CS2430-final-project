
  // ---- stacked columns ------------------------------------------------------------------------------------------
  // One hue per kind of copy, the same in every graph. Solid = exposed (a layer waits for it); medium = hidden behind the host's
  // prefetch dispatch; light = hidden behind model computation.
  const SEG = {
    'Demand copies': {color: C(0)}, 'Prefetched and used': {color: C(3)}, 'Prefetched, never used': {color: C(1)},
    'Demand, exposed': {color: C(0)},
    'Good prefetch, exposed': {color: C(3)}, 'Good prefetch, hidden behind dispatch': {color: C(3), opacity: 0.6}, 'Good prefetch, hidden behind computation': {color: C(3), opacity: 0.3},
    'Bad prefetch, exposed': {color: C(1)}, 'Bad prefetch, hidden behind dispatch': {color: C(1), opacity: 0.6}, 'Bad prefetch, hidden behind computation': {color: C(1), opacity: 0.3},
    'Base: model computation': {color: MUTED, opacity: 0.5}, 'Stall: copying demand loads': {color: C(0)},
    'Stall: behind good prefetch copies': {color: C(3)}, 'Stall: behind bad prefetch copies': {color: C(1)},
    'Stall: link idle, host submitting': {color: C(5)}, 'Predictor': {color: C(6)},
    'Change in needed copies': {color: C(0)}, 'Bad prefetch copies': {color: C(1)}, 'Copies hidden behind computation': {color: C(3), opacity: 0.45}, 'Copies hidden behind dispatch': {color: C(3)},
    'Prefetch dispatch and cache management': {color: C(4)}, 'Other time outside stalls': {color: MUTED, opacity: 0.5}
  };
  const segOf = (name, i) => SEG[name] || {color: C(i)};
  const LOADED = 'Loaded (share of experts held on the GPU)';
  const COLS = {
    mix: {fig: 'mix', yTitle: 'Copied per request (GiB)', yFmt: fi, tipFmt: (v) => f1(v) + ' GiB', xTitle: LOADED, shared: true, xName: 'Loaded ', extra: (r) => fi(num(r.copies)) + ' copies', aria: 'Expert data copied per request by type, at each loaded size'},
    time: {fig: 'time', yTitle: 'Request time (seconds)', yFmt: fi, tipFmt: (v) => f2(v) + ' s', xTitle: LOADED, shared: true, xName: 'Loaded ', extra: (r) => f1(num(r.share)) + '% of the request', aria: 'Request time split into computation, stall, predictor and cache management, at each loaded size'},
    timeShare: {fig: 'time', value: 'share', yTitle: 'Share of request time', yFmt: (v) => v + '%', yMax: 100, tipFmt: (v) => f1(v) + '%', xTitle: LOADED, xName: 'Loaded ', extra: (r) => f2(num(r.value)) + ' s', aria: 'Share of request time in computation, stall, predictor and cache management, at each loaded size'},
    hide: {fig: 'hide', yTitle: 'Copied per verification pass (GiB)', yFmt: f1, tipFmt: (v) => f2(v) + ' GiB', xTitle: LOADED, shared: true, xName: 'Loaded ', extra: (r) => f1(num(r.copies)) + ' copies, ' + f1(num(r.ms)) + ' ms of link time', aria: 'Expert data copied per verification pass by type, split into exposed and hidden, at each loaded size'},
    hideRate: {fig: 'hide', value: 'gib_s', yTitle: 'Link throughput (GiB per second)', yFmt: fi, tipFmt: (v) => f2(v) + ' GiB/s', xTitle: LOADED, xName: 'Loaded ', yMax: 13, ref: {value: 12.48, label: 'link limit 12.5 GiB/s'}, extra: (r) => f1(num(r.ms)) + ' ms of a ' + fi(num(r.pass_ms)) + ' ms pass', aria: 'Link throughput averaged over the verification passes by type of copy, at each loaded size'},
    account: {fig: 'account', diverge: true, totalName: 'Net change', yTitle: 'Change in request latency against no head (seconds)', yFmt: (v) => (v > 0 ? '+' : '') + v, tipFmt: (v) => (v > 0 ? '+' : '') + f2(v) + ' s', xTitle: LOADED, shared: true, xName: 'Loaded ', aria: 'Change in request latency against no head, split by cause, at each loaded size'},
    hidePct: {fig: 'hidepct', yMax: 100, yTitle: 'Share of compute time with a hidden copy running', yFmt: (v) => v + '%', tipFmt: (v) => f1(v) + '%', xTitle: LOADED, shared: true, xName: 'Loaded ', extra: (r) => f1(num(r.ms)) + ' of ' + f1(num(r.compute_ms)) + ' ms per pass', aria: 'Copy time hidden behind computation as a share of compute time, by type, at each loaded size'},
    bHide: {fig: 'bhide', yTitle: 'Copied per verification pass (GiB)', yFmt: f1, tipFmt: (v) => f2(v) + ' GiB', xTitle: 'Prefetch budget (experts per layer; 0 is no head)', shared: true, xName: 'Budget ', extra: (r) => f1(num(r.copies)) + ' copies, ' + f1(num(r.ms)) + ' ms of link time', aria: 'Expert data copied per verification pass by type and by whether it is exposed or hidden, at each prefetch budget'},
    bTime: {fig: 'btime', yTitle: 'Request time (seconds)', yFmt: fi, tipFmt: (v) => f2(v) + ' s', xTitle: 'Prefetch budget (experts per layer; 0 is no head)', shared: true, xName: 'Budget ', extra: (r) => f1(num(r.share)) + '% of the request', aria: 'Request time split into computation, stall, predictor and dispatch, at each prefetch budget'},
    bAccount: {fig: 'baccount', diverge: true, totalName: 'Net change', yTitle: 'Change in request latency against no head (seconds)', yFmt: (v) => (v > 0 ? '+' : '') + v, tipFmt: (v) => (v > 0 ? '+' : '') + f2(v) + ' s', xTitle: 'Prefetch budget (experts per layer)', shared: true, xName: 'Budget ', aria: 'Change in request latency against no head, split by cause, at each prefetch budget'},
    passGib: {fig: 'pass', yTitle: 'Copied in the pass (GiB)', yFmt: f1, tipFmt: (v) => f2(v) + ' GiB', xTitle: 'Verification pass', xName: 'Pass ', sparse: true, sameSlots: true, aria: 'Expert data copied in each verification pass by type, hidden or exposed'},
    passRate: {fig: 'pass', value: 'gib_s', yTitle: 'Link throughput in the pass (GiB per second)', yFmt: fi, tipFmt: (v) => f2(v) + ' GiB/s', xTitle: 'Verification pass', xName: 'Pass ', sparse: true, yMax: 13, ref: {value: 12.48, label: 'link limit 12.5 GiB/s'}, aria: 'Link throughput in each verification pass by type of copy'},
    passPct: {fig: 'pass', value: 'pct_compute', yMax: 100, yTitle: 'Share of the pass\'s compute time with a hidden copy running', yFmt: (v) => v + '%', tipFmt: (v) => f1(v) + '%', xTitle: 'Verification pass', xName: 'Pass ', sparse: true, sameSlots: true, aria: 'Copy time hidden behind computation in each verification pass, as a share of the compute time of that pass'}
  };

  // Selection of the per-pass graphs: kept here, read by the drawings (nothing is written onto other elements).
  const picked = {};
  const choices = (fig) => {
    const all = figRows(fig); if (!all || !all.length) return null;
    const split = (p) => String(p).split(' · ');
    const configs = Array.from(new Set(all.map((r) => split(r.panel)[0])));
    const sizes = Array.from(new Map(all.map((r) => [split(r.panel)[1], num(r.slots)]))).sort((a, b) => a[1] - b[1]).map((d) => d[0]);
    const p = picked[fig] || (picked[fig] = {});
    if (!configs.includes(p.config)) p.config = configs.includes('MLP head') ? 'MLP head' : configs[0];
    if (!sizes.includes(p.size)) p.size = sizes.includes('12.5%') ? '12.5%' : sizes[Math.floor(sizes.length / 2)];
    return {configs: configs, sizes: sizes, state: p};
  };
  const panelOf = (el) => { if (!el.dataset.follow) return el.dataset.panel; const c = choices(el.dataset.follow); return c ? c.state.config + ' · ' + c.state.size : null; };

  const keys = (legend, names) => names.forEach((n, i) => {
    const k = legend.append('span').attr('class', 'vp-key'), st = segOf(n, i);
    k.append('span').attr('class', 'vp-swatch-box').style('background', st.color).style('opacity', st.opacity || 1);
    k.append('span').text(n);
  });
  // One legend for a row of graphs that share their series (the graphs then carry data-legend="off").
  dash.draw('legend', (el) => {
    const cfg = COLS[el.dataset.cfg], all = cfg ? figRows(cfg.fig) : null;
    el.replaceChildren();
    if (!all) return;
    const vf = cfg.value || 'value', names = [];
    all.slice().sort((a, b) => num(a.order) - num(b.order)).forEach((r) => { if (!names.includes(r.series) && (cfg.diverge ? Math.abs(num(r[vf])) >= 0.005 : num(r[vf]) > 0)) names.push(r.series); });
    keys(d3.select(el), names);
    if (cfg.diverge) { const k = d3.select(el).append('span').attr('class', 'vp-key'); k.append('span').attr('class', 'vp-swatch-box').style('background', 'var(--color-fg)').style('height', '3px').style('align-self', 'center'); k.append('span').text(cfg.totalName); }
  });

  const drawCols = (el) => {
    const cfg = COLS[el.dataset.cfg]; if (!cfg) return;
    const all = figRows(cfg.fig);
    if (!all) return waiting(el);
    const panel = panelOf(el);
    const vf = cfg.value || 'value';
    const valid = all.filter((r) => num(r[vf]) !== null);
    const rows = valid.filter((r) => r.panel === panel);
    if (!rows.length) return message(el, 'Not measured yet.');
    const names = []; rows.slice().sort((a, b) => num(a.order) - num(b.order)).forEach((r) => { if (!names.includes(r.series) && rows.some((q) => q.series === r.series && (cfg.diverge ? Math.abs(num(q[vf])) >= 0.005 : num(q[vf]) > 0))) names.push(r.series); });
    const xs = []; rows.slice().sort((a, b) => num(a.x) - num(b.x)).forEach((r) => { if (!xs.includes(r.xlabel)) xs.push(r.xlabel); });
    const scope = cfg.shared ? valid : cfg.sameSlots ? valid.filter((r) => String(r.slots) === String(rows[0].slots)) : rows;
    let hi = d3.max(d3.rollups(scope, (v) => d3.sum(v, (r) => Math.max(0, num(r[vf]))), (r) => r.panel + '|' + r.xlabel), (d) => d[1]);
    if (cfg.yMax) hi = cfg.yMax; else hi *= 1.06;
    const lo = cfg.diverge ? 1.06 * d3.min(d3.rollups(scope, (v) => d3.sum(v, (r) => Math.min(0, num(r[vf]))), (r) => r.panel + '|' + r.xlabel), (d) => d[1]) : 0;
    el.replaceChildren();

    if (el.dataset.legend !== 'off') keys(d3.select(el).append('div').attr('class', 'vp-legend'), names);

    const W = Math.max(260, el.clientWidth), H = Math.min(340, Math.max(240, W * 0.6));
    const svg = d3.select(el).append('svg').attr('class', 'vp-svg').attr('width', '100%').attr('viewBox', '0 0 ' + W + ' ' + H).attr('role', 'img').attr('aria-label', cfg.aria + ' (' + panel + ')');
    const y = d3.scaleLinear().domain([lo, hi || (lo ? 0 : 1)]); if (!cfg.yMax) y.nice(5);
    const yTicks = y.ticks(5);
    const probe = svg.append('g');
    const widest = d3.max(yTicks.map((t) => probe.append('text').attr('class', 'vp-tick').text(cfg.yFmt(t)).node().getComputedTextLength())) || 30;
    const mb = 46, plotH = H - mb - 14;
    let yLines = [cfg.yTitle];
    if (probe.append('text').attr('class', 'vp-axt').text(cfg.yTitle).node().getComputedTextLength() > plotH) {
      const w = cfg.yTitle.split(' '); let best = 1, gap = Infinity;
      for (let i = 1; i < w.length; i++) { const d = Math.abs(w.slice(0, i).join(' ').length - w.slice(i).join(' ').length); if (d < gap) { gap = d; best = i; } }
      yLines = [w.slice(0, best).join(' '), w.slice(best).join(' ')];
    }
    probe.remove();
    const m = {l: Math.ceil(widest) + 12 + yLines.length * 16 + 6, r: 14, t: 14, b: mb};
    y.range([H - m.b, m.t]);
    const band = d3.scaleBand().domain(xs).range([m.l, W - m.r]).paddingInner(xs.length > 20 ? 0.18 : 0.3).paddingOuter(0.25), bw = band.bandwidth();

    const g = svg.append('g');
    g.selectAll('line').data(yTicks).join('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', (d) => y(d)).attr('y2', (d) => y(d)).style('stroke', 'var(--cds-chart-grid)');
    g.selectAll('text').data(yTicks).join('text').attr('class', 'vp-tick').attr('x', m.l - 8).attr('y', (d) => y(d)).attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => cfg.yFmt(d));
    const hover = svg.append('rect').attr('y', m.t).attr('height', H - m.b - m.t).attr('width', band.step()).style('fill', 'var(--cds-chart-grid)').style('opacity', 0.6).style('display', 'none');
    if (cfg.ref) {
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(cfg.ref.value)).attr('y2', y(cfg.ref.value)).style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '2 3');
      svg.append('text').attr('class', 'vp-tick').attr('x', W - m.r).attr('y', y(cfg.ref.value) + 13).attr('text-anchor', 'end').text(cfg.ref.label);
    }
    const cols = xs.map((xl) => {
      let acc = 0, neg = 0;
      const segs = names.map((n, i) => { const r = rows.find((q) => q.xlabel === xl && q.series === n), v = r ? num(r[vf]) : 0; const s = v >= 0 ? {r: r, name: n, v: v, y0: acc, y1: acc + v, style: segOf(n, i)} : {r: r, name: n, v: v, y0: neg + v, y1: neg, style: segOf(n, i)}; if (v >= 0) acc += v; else neg += v; return s; });
      return {xl: xl, segs: segs, total: acc + neg, px: band(xl)};
    });
    const gap = bw >= 7 ? 1 : 0;
    cols.forEach((c) => c.segs.forEach((s) => {
      const top = y(s.y1), h = y(s.y0) - y(s.y1); if (h <= 0.2) return;
      svg.append('rect').attr('x', c.px).attr('width', bw).attr('y', top + (h > 4 ? gap : 0)).attr('height', Math.max(0.5, h - (h > 4 ? 2 * gap : 0))).attr('rx', Math.min(2, bw / 3)).style('fill', s.style.color).style('opacity', s.style.opacity || 1);
    }));
    svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis)');
    if (cfg.diverge) cols.forEach((c) => { svg.append('line').attr('x1', c.px - 3).attr('x2', c.px + bw + 3).attr('y1', y(c.total)).attr('y2', y(c.total)).style('stroke', 'var(--color-bg)').style('stroke-width', 6); svg.append('line').attr('x1', c.px - 3).attr('x2', c.px + bw + 3).attr('y1', y(c.total)).attr('y2', y(c.total)).style('stroke', 'var(--color-fg)').style('stroke-width', 2.5); });
    let lastEnd = -1e9;
    cols.forEach((c, i) => {
      if (cfg.sparse && !(i === 0 || (+c.xl) % 10 === 0)) return;
      const cx = c.px + bw / 2, node = svg.append('text').attr('class', 'vp-tick').attr('x', cx).attr('y', H - m.b + 16).attr('text-anchor', 'middle').text(c.xl);
      const w = node.node().getComputedTextLength();
      if (cx - w / 2 < lastEnd + 5) node.remove(); else lastEnd = cx + w / 2;
    });
    svg.append('text').attr('class', 'vp-axt').attr('x', (m.l + W - m.r) / 2).attr('y', H - 8).attr('text-anchor', 'middle').text(cfg.xTitle);
    yLines.forEach((s, i) => svg.append('text').attr('class', 'vp-axt').attr('transform', 'translate(' + (12 + i * 16) + ',' + (m.t + plotH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text(s));

    const tip = d3.select(el).append('div').attr('class', 'vp-tip').style('display', 'none');
    const show = (ev) => {
      const box = svg.node().getBoundingClientRect(), k = W / box.width, mx = (ev.clientX - box.left) * k;
      const c = d3.least(cols, (q) => Math.abs(q.px + bw / 2 - mx)); if (!c) return;
      hover.attr('x', c.px - (band.step() - bw) / 2).style('display', null);
      tip.style('display', null).selectAll('*').remove();
      tip.append('div').attr('class', 'vp-tip-h').text((cfg.xName || '') + c.xl + ' · ' + panel);
      c.segs.slice().reverse().forEach((s) => {
        if (!s.r) return;
        const line = tip.append('div');
        line.append('span').attr('class', 'vp-swatch-box').style('background', s.style.color).style('opacity', s.style.opacity || 1).style('margin-right', '6px');
        line.append('span').text(s.name + ': ' + cfg.tipFmt(s.v) + (cfg.extra ? ' (' + cfg.extra(s.r) + ')' : ''));
      });
      tip.append('div').attr('class', 'vp-tip-l').text((cfg.totalName || 'Total') + ' ' + cfg.tipFmt(c.total) + (c.segs[0].r && c.segs[0].r.n ? ' · ' + c.segs[0].r.n + ' prompts' : ''));
      const host = el.getBoundingClientRect(), tw = tip.node().offsetWidth, cx = (box.left - host.left) + (c.px + bw / 2) / k;
      let left = cx + 14; if (left + tw > host.width) left = Math.max(0, cx - tw - 14);
      tip.style('left', left + 'px').style('top', ((box.top - host.top) + m.t / k) + 'px');
    };
    svg.on('pointermove', show).on('pointerdown', show).on('pointerleave', () => { tip.style('display', 'none'); hover.style('display', 'none'); });
  };
  dash.draw('cols', drawCols);

  // ---- picker: one configuration and one loaded size for the per-pass graphs ---------------------------------------
  dash.draw('pick', (el) => {
    const c = choices(el.dataset.fig);
    el.replaceChildren();
    if (!c) return;
    [['config', 'Configuration', c.configs], ['size', 'Loaded', c.sizes]].forEach((grp) => {
      const box = document.createElement('div'); box.className = 'vp-pick-group'; box.setAttribute('role', 'group'); box.setAttribute('aria-label', grp[1]);
      const lab = document.createElement('span'); lab.className = 'vp-pick-lab'; lab.textContent = grp[1]; box.append(lab);
      grp[2].forEach((v) => {
        const b = document.createElement('button'); b.type = 'button'; b.className = 'vp-btn'; b.textContent = v; b.setAttribute('aria-pressed', String(c.state[grp[0]] === v));
        b.addEventListener('click', () => { c.state[grp[0]] = v; dash.draw('pick'); dash.draw('cols'); });
        box.append(b);
      });
      el.append(box);
    });
  });
})();
</script>
