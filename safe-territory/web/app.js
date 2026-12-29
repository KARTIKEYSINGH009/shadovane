/* Shadovane Safe Territory Workbench: calm engineering UI, real data. */
(function () {
  const $ = (id) => document.getElementById(id);
  const PLAIN = {
    a_car_roof_height: 'Roof height', a_car_width: 'Car width', a_car_length: 'Car length',
    a_car_green_house_angle: 'Greenhouse angle', d_rear_window_length: 'Rear window',
    h_front_bumper_length: 'Front bumper', d_winscreen_length: 'Windscreen', g_trunklid_length: 'Trunk lid',
  };
  const ORDER = Object.keys(PLAIN);
  let metadata = null, report = null, demoMode = false, selected = 0;
  let signedIn = false, backendOnline = false;
  const apiKey = () => sessionStorage.getItem('shadovane_api_key') || '';
  const authHeaders = () => apiKey() ? { 'X-API-Key': apiKey() } : {};

  /* Real STL viewport: embedded demo shells, backend shells when signed in. */
  let stlViewer = null;
  const stlCache = new Map();
  const embeddedSTL = (rank) => {
    const assets = window.SHADOVANE_STL_ASSETS;
    return assets && assets.candidates ? assets.candidates[String(rank)] : null;
  };
  function setViewportStatus(text) { const el = $('viewport-status'); if (el) el.textContent = text; }
  let lastMesh = null, lastMeta = null;
  function refreshViewportStatus() {
    if (!lastMesh || !stlViewer) return;
    const d = lastMesh.dimensions;
    const st = stlViewer.getState();
    setViewportStatus(
      `View: ${st.view || 'Iso'} · Candidate ${lastMeta.rank || ''} STL shell · ` +
      `Wireframe: ${st.wireframe ? 'ON' : 'OFF'} · Flow: ${st.streamlines ? 'ON illustrative' : 'OFF'} · ` +
      `${lastMesh.triangleCount} tris (WebGL) · ${d.length.toFixed(2)} × ${d.width.toFixed(2)} × ${d.height.toFixed(2)} m`
    );
  }
  function initSTLViewer() {
    if (stlViewer || !window.ShadovaneSTLViewer) return stlViewer;
    stlViewer = window.ShadovaneSTLViewer.create($('stl-canvas'), {
      onError: (msg) => setViewportStatus(msg + ' Candidate data below still works.'),
      onView: (name) => {
        document.querySelectorAll('.view-tabs button').forEach((x) => x.classList.toggle('active', x.dataset.view === name));
        document.querySelectorAll('.view-tool').forEach((x) => x.classList.toggle('active', x.dataset.view === name));
        refreshViewportStatus();
      },
      onLoad: (mesh, meta) => {
        lastMesh = mesh; lastMeta = meta || {};
        refreshViewportStatus();
      },
    });
    return stlViewer;
  }
  async function loadCandidateGeometry(c) {
    const viewer = initSTLViewer();
    if (!viewer || !c) return;
    const runId = report && report.meta ? report.meta.run_id : 'demo';
    const key = `${runId}:${c.rank}`;
    try {
      if (stlCache.has(key)) { viewer.loadSTL(stlCache.get(key), { rank: c.rank }); return; }
      if (signedIn && !demoMode) {
        setViewportStatus(`Loading candidate ${c.rank} STL from backend…`);
        const r = await fetch(`/api/runs/${runId}/candidates/${c.rank}/stl`, { headers: authHeaders() });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const bytes = new Uint8Array(await r.arrayBuffer());
        stlCache.set(key, bytes);
        viewer.loadSTL(bytes, { rank: c.rank });
        drawCandidateSilhouettes();
        return;
      }
      const asset = embeddedSTL(c.rank);
      if (!asset) throw new Error('embedded STL missing for rank ' + c.rank);
      stlCache.set(key, asset.stl_base64);
      viewer.loadSTL(asset.stl_base64, { rank: c.rank });
    } catch (e) {
      setViewportStatus(`Candidate ${c.rank} STL failed to load: ${e.message}`);
      log(`STL viewport: candidate ${c.rank} geometry failed (${e.message}). Results unchanged.`, 'warn');
    }
  }
  function drawCandidateSilhouettes() {
    if (!window.ShadovaneSTLViewer || !report) return;
    document.querySelectorAll('.cand canvas[data-rank]').forEach((canvas) => {
      const rank = Number(canvas.dataset.rank);
      const asset = embeddedSTL(rank);
      const runId = report.meta ? report.meta.run_id : 'demo';
      const cached = stlCache.get(`${runId}:${rank}`);
      const source = cached || (asset && demoMode ? asset.stl_base64 : null);
      if (!source) return;
      try {
        const mesh = window.ShadovaneSTLViewer.parseSTL(source);
        window.ShadovaneSTLViewer.drawSilhouette(canvas, mesh, rank === report.top_candidates[selected].rank);
      } catch (e) { /* card text remains readable without silhouette */ }
    });
  }
  function syncToggle(id, on) {
    const el = $(id); if (!el) return;
    el.setAttribute('aria-pressed', on ? 'true' : 'false');
    el.classList.toggle('active', !!on);
  }

  const fmt = (v, d = 4) => Number(v).toFixed(d);
  function log(msg, cls) {
    const el = $('output-console'); if (!el) return;
    const line = document.createElement('div'); if (cls) line.className = cls;
    line.textContent = `[${new Date().toLocaleTimeString('en-GB')}] ${msg}`;
    el.appendChild(line); el.scrollTop = el.scrollHeight;
  }
  function setStatus(solver, mode, busy) {
    if (solver) { $('status-solver').textContent = 'Solver: ' + solver; $('console-state').textContent = 'Solver ' + solver; }
    if (mode) $('status-mode').textContent = 'Mode: ' + mode;
    $('status-dot').classList.toggle('busy', !!busy);
  }
  function applyAccess() {
    document.body.classList.toggle('demo-locked', !signedIn);
    document.querySelectorAll('.inputs input, .inputs select, .cd-preset, #reset-hp-btn')
      .forEach((el) => { el.disabled = !signedIn; });
    $('run-btn').textContent = signedIn ? '▶ Run design' : 'Sign in to run';
    $('ribbon-run').innerHTML = signedIn ? '▶<span>Run</span>' : '🔒<span>Run</span>';
    const btn = $('sign-in-btn');
    btn.textContent = signedIn ? 'Signed in · Sign out' : 'Sign in';
    btn.classList.toggle('signed-in', signedIn);
    $('access-banner').classList.toggle('signed-in', signedIn);
    $('access-title').textContent = signedIn ? 'Full access unlocked' : 'Demo Desk, no sign-in needed';
    $('access-text').textContent = signedIn
      ? 'Live generation, report and STL downloads, and saved runs are unlocked for this tab.'
      : 'Explore the guided tour, preset scenarios, candidates, tabs and proof from the embedded real benchmark. Sign in only for a custom run, STL export, saved runs or API access.';
    $('access-cta').hidden = signedIn;
    $('download-bar').hidden = !signedIn;
    if (!signedIn) { $('saved-runs-note').textContent = 'Saved runs are signed-in only.'; $('saved-runs-list').innerHTML = ''; }
    $('saved-runs-signin').hidden = signedIn;
    setStatus(null, signedIn ? 'signed in, live backend' : 'demo desk, embedded real benchmark', false);
  }
  async function loadSavedRuns() {
    if (!signedIn) return;
    try {
      const r = await fetch('/api/runs?limit=8', { headers: authHeaders() });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const data = await r.json();
      const runs = data.runs || [];
      $('saved-runs-note').textContent = runs.length ? 'Click a run to load it.' : 'No saved runs yet. Run a design first.';
      $('saved-runs-list').innerHTML = '';
      runs.forEach((run) => {
        const id = run.run_id || run.id || run;
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'saved-run'; b.textContent = id;
        b.addEventListener('click', async () => {
          const rr = await fetch(`/api/runs/${id}`, { headers: authHeaders() });
          if (rr.ok) { renderReport(await rr.json()); log(`Loaded saved run ${id}.`, 'ok'); }
        });
        $('saved-runs-list').appendChild(b);
      });
    } catch (e) { $('saved-runs-note').textContent = 'Saved runs unavailable: ' + e.message; }
  }
  async function downloadAuthed(path, filename) {
    const r = await fetch(path, { headers: authHeaders() });
    if (!r.ok) { alert('Download failed: HTTP ' + r.status); return; }
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a'); a.href = url; a.download = filename; a.click();
    URL.revokeObjectURL(url);
  }
  const gateLabel = (g) => g === 'ACCEPT' ? 'Accept · trust region only' : g === 'VERIFY_CFD' ? 'Verify with CFD' : 'Reject';
  const gateClass = (g) => g === 'ACCEPT' ? 'gate-accept' : g === 'VERIFY_CFD' ? 'gate-verify' : 'gate-reject';

  function renderHardpoints(specs) {
    const byName = {};
    specs.forEach((s) => { byName[s.name] = s; });
    const box = $('hardpoints-container');
    box.innerHTML = '';
    ORDER.forEach((name) => {
      const s = byName[name];
      if (!s) return;
      const mean = Number(s.mean);
      const span = Math.max(30, Math.abs(mean) * 1.2);
      const min = s.min != null && demoMode ? mean - span : (s.min ?? mean - span);
      const max = s.max != null && demoMode ? mean + span : (s.max ?? mean + span);
      const row = document.createElement('div');
      row.className = 'hp-row';
      row.innerHTML = `<div class="hp-top"><label for="hp-${name}">${PLAIN[name]}</label><output id="out-${name}">${mean.toFixed(1)}</output></div>
        <input id="hp-${name}" class="hp-input" type="range" data-name="${name}" min="${min}" max="${max}" step="0.1" value="${mean}" />`;
      box.appendChild(row);
      row.querySelector('input').addEventListener('input', (e) => {
        $(`out-${name}`).textContent = Number(e.target.value).toFixed(1);
      });
    });
  }

  function readHardpoints() {
    const out = {};
    document.querySelectorAll('.hp-input').forEach((el) => { out[el.dataset.name] = parseFloat(el.value); });
    return out;
  }

  function selectCandidate(i) {
    selected = i;
    const c = report.top_candidates[i];
    if (!c) return;
    document.querySelectorAll('.cand').forEach((el, j) => el.classList.toggle('selected', j === i));
    document.querySelectorAll('#tree-candidate-list .tree-item').forEach((el, j) => el.classList.toggle('active', j === i));
    $('viewport-title').textContent = `Candidate ${c.rank}${i === 0 ? ' (best)' : ''}`;
    $('viewport-sub').textContent = `${cap(report.body)} · ${report.wheel} · target Cd ${fmt(report.target_cd, 3)}`;
    $('kpi-top-cd').textContent = fmt(c.ensemble_cd, 5);
    $('kpi-top-ci').textContent = `90% interval ${fmt(c.conformal_90[0])} to ${fmt(c.conformal_90[1])}. Target ${fmt(report.target_cd, 3)}, difference ${fmt(Math.abs(c.ensemble_cd - report.target_cd), 5)}.`;
    const badge = $('selected-gate');
    badge.textContent = gateLabel(c.gate);
    badge.className = 'gate-badge' + (c.gate === 'VERIFY_CFD' ? ' verify' : c.gate === 'REJECT' ? ' reject' : '');
    const g = c.geometry_checks || {};
    $('selected-specs').innerHTML = [
      ['Margin survival', `${Math.round(c.margin_survival * 100)}%`],
      ['Distance from known cars', fmt(c.ood_distance, 2)],
      ['Model disagreement', fmt(c.disagreement, 5)],
      ['STL shell check', g.all_checks_pass ? `Pass · ${g.triangle_count} tris` : 'Check needed'],
      ['Shell size', g.dimensions_m ? `${g.dimensions_m.length.toFixed(2)} × ${g.dimensions_m.width.toFixed(2)} × ${g.dimensions_m.height.toFixed(2)} m` : 'n/a'],
      ['Shell volume', g.signed_volume_m3 ? `${g.signed_volume_m3.toFixed(2)} m³` : 'n/a'],
      ['CFD verified', 'No, surrogate only'],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    loadCandidateGeometry(c);
    drawCandidateSilhouettes();
  }
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  function renderTax() {
    const items = [...report.datumdual.hardpoint_drag_tax].sort((a, b) => Math.abs(b.cd_per_step) - Math.abs(a.cd_per_step));
    const max = Math.max(...items.map((i) => Math.abs(i.cd_per_step)), 1e-9);
    $('tab-tax').innerHTML = `<p class="hint">What one hardpoint step costs or saves in Cd, with the aero shape re-optimised each time. Relief lowers drag, penalty raises it. Surrogate estimate, not CFD.</p>` +
      items.map((it) => {
        const relief = it.cd_per_step < 0;
        const w = Math.max(3, Math.abs(it.cd_per_step) / max * 48);
        const style = relief ? `right:50%;width:${w}%` : `left:50%;width:${w}%`;
        return `<div class="tax-row">
          <div class="tax-name">${PLAIN[it.name] || it.label}<small>step +${it.step_physical} ${it.unit}</small></div>
          <div class="tax-bar"><i class="${relief ? 'relief' : 'penalty'}" style="${style}"></i></div>
          <div class="tax-val"><b class="${relief ? 'relief-t' : 'penalty-t'}">${relief ? 'Drag relief' : 'Drag penalty'}</b>${it.cd_per_step >= 0 ? '+' : ''}${fmt(it.cd_per_step, 5)} Cd</div>
        </div>`;
      }).join('');
  }

  function renderProof() {
    const fl = report.datumdual.floor;
    const unc = fl.unconstrained_floor_check;
    $('tab-proof').innerHTML = `<div class="proof-grid">
      <article class="proof-card"><span class="kicker">Surrogate judge</span><strong>R² 0.9160 · MAE 0.00525</strong><p>Test set of real DrivAerNet++ cars. 90% interval coverage 91.6%.</p></article>
      <article class="proof-card"><span class="kicker">Margin ranking</span><strong>Spearman 0.653</strong><p>Safer-ranked candidates degrade less under unseen perturbations. Surrogate-internal, not CFD.</p></article>
      <article class="proof-card"><span class="kicker">Floor caution</span><strong>${fmt(fl.conservative_floor_cd)} conservative</strong><p>Raw floor ${fmt(fl.raw_floor_cd)} is below nearby real cars (min ${fmt(fl.empirical_local_min_cd)}), so reachability uses the conservative floor. Not certified.</p></article>
      <article class="proof-card"><span class="kicker">Reward-hacking audit</span><strong>${unc.gate}</strong><p>Unconstrained optimiser claims Cd ${fmt(unc.student_cd)}; the gate rejects it. Ensemble reads ${fmt(unc.ensemble_cd)}.</p></article>
      <article class="proof-card"><span class="kicker">OpenFOAM first check</span><strong>Known car +7.3% Cd error</strong><p>Pipeline runs end to end. Absolute Cd not verified. Mesh convergence, boundary layers and rotating wheels still pending.</p></article>
      <article class="proof-card"><span class="kicker">Geometry</span><strong>Watertight parametric shell</strong><p>All 23 parameters mapped, dimension error 0.0 mm. Not Class-A CAD, not a DrivAer morph.</p></article>
    </div>`;
  }

  function drawMap() {
    const canvas = $('territory-canvas');
    if (!canvas || !report) return;
    const w = canvas.clientWidth || 700, h = 260, dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = w * dpr; canvas.height = h * dpr; canvas.style.height = h + 'px';
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    ctx.fillStyle = '#0a0d12'; ctx.fillRect(0, 0, w, h);
    const pts = report.territory_map || [];
    if (!pts.length) return;
    const pad = { l: 52, r: 16, t: 16, b: 34 };
    const xs = pts.map((p) => p.ood), ys = pts.map((p) => p.ensemble_cd);
    const x0 = Math.min(...xs) - .08, x1 = Math.max(...xs) + .08;
    const y0 = Math.min(...ys, report.target_cd) - .006, y1 = Math.max(...ys, report.target_cd) + .006;
    const sx = (v) => pad.l + (v - x0) / (x1 - x0) * (w - pad.l - pad.r);
    const sy = (v) => pad.t + (y1 - v) / (y1 - y0) * (h - pad.t - pad.b);
    ctx.strokeStyle = '#232b37'; ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
    ctx.setLineDash([4, 4]); ctx.strokeStyle = '#eef1f5';
    ctx.beginPath(); ctx.moveTo(pad.l, sy(report.target_cd)); ctx.lineTo(w - pad.r, sy(report.target_cd)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#9aa6b4'; ctx.font = '12px Inter,sans-serif';
    ctx.fillText(`Target ${fmt(report.target_cd, 3)}`, pad.l + 8, sy(report.target_cd) - 7);
    ctx.fillText('Closer to known cars →', pad.l, h - 10);
    ctx.fillText(fmt(y1, 3), 8, pad.t + 10); ctx.fillText(fmt(y0, 3), 8, h - pad.b);
    pts.forEach((p) => {
      ctx.fillStyle = p.gate === 'ACCEPT' ? '#eef1f5' : p.gate === 'VERIFY_CFD' ? '#f59e0b' : '#e06c5a';
      ctx.globalAlpha = p.is_top ? 1 : .55;
      ctx.beginPath(); ctx.arc(sx(p.ood), sy(p.ensemble_cd), p.is_top ? 4 : 2.4, 0, 7); ctx.fill();
    });
    ctx.globalAlpha = 1;
  }

  function renderReport(r) {
    report = r;
    const fl = r.datumdual.floor, gc = r.trust.generated.gate_counts;
    const total = gc.ACCEPT + gc.VERIFY_CFD + gc.REJECT;
    $('kpi-floor').textContent = fmt(fl.conservative_floor_cd);
    $('kpi-floor-sub').textContent = `Conservative floor. Raw model floor ${fmt(fl.raw_floor_cd)} sits below nearby real cars, so it is not certified.`;
    $('target-hint').textContent = `Conservative floor for this platform: ${fmt(fl.conservative_floor_cd)}. ` +
      (r.target_cd >= fl.conservative_floor_cd ? 'Target is reachable.' : 'Target is below the floor, not reachable on this platform.');
    $('kpi-gates').textContent = `${gc.ACCEPT} / ${gc.VERIFY_CFD} / ${gc.REJECT}`;
    $('gate-accept').style.width = (gc.ACCEPT / total * 100) + '%';
    $('gate-verify').style.width = (gc.VERIFY_CFD / total * 100) + '%';
    $('gate-reject').style.width = (gc.REJECT / total * 100) + '%';
    $('run-id-tag').textContent = demoMode ? 'Embedded real benchmark run' : `Run ${r.meta.run_id}`;
    $('honesty-text').textContent = 'Accept means inside the calibrated surrogate trust region only. CFD first check done, absolute Cd not verified.';
    const grid = $('candidates-grid');
    grid.innerHTML = '';
    r.top_candidates.slice(0, 5).forEach((c, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'cand' + (i === 0 ? ' selected' : '');
      const gd = (c.geometry_checks || {}).dimensions_m || {};
      b.innerHTML = `<canvas width="320" height="144" data-rank="${c.rank}" aria-hidden="true"></canvas>
        <span class="cand-name">Candidate ${c.rank}${i === 0 ? ' (best)' : ''}</span>
        <span class="cand-cd">Cd ${fmt(c.ensemble_cd, 5)}</span>
        <span class="cand-gate ${gateClass(c.gate)}">${gateLabel(c.gate)}</span>
        <span class="cand-dims">STL shell ${gd.length ? gd.length.toFixed(2) + ' × ' + gd.width.toFixed(2) + ' × ' + gd.height.toFixed(2) + ' m' : ''}</span>`;
      b.addEventListener('click', () => selectCandidate(i));
      grid.appendChild(b);
    });
    $('dl-json').onclick = (e) => { e.preventDefault(); downloadAuthed(`/api/runs/${r.meta.run_id}/report.json`, `${r.meta.run_id}.json`); };
    $('dl-md').onclick = (e) => { e.preventDefault(); downloadAuthed(`/api/runs/${r.meta.run_id}/report.md`, `${r.meta.run_id}.md`); };
    $('download-bar').hidden = !signedIn;
    const tree = $('tree-candidate-list'); tree.innerHTML = '';
    r.top_candidates.slice(0, 5).forEach((c, i) => {
      const li = document.createElement('li');
      const b = document.createElement('button'); b.type = 'button'; b.className = 'tree-item';
      b.textContent = `Candidate ${c.rank} · Cd ${fmt(c.ensemble_cd, 5)} · ${c.gate}`;
      b.addEventListener('click', () => selectCandidate(i));
      li.appendChild(b); tree.appendChild(li);
    });
    $('tree-candidates').textContent = `${Math.min(5, r.top_candidates.length)} shown`;
    log(`Report loaded: target Cd ${fmt(r.target_cd, 3)}, ${cap(r.body)} ${r.wheel}, gate ${gc.ACCEPT}/${gc.VERIFY_CFD}/${gc.REJECT}.`, 'ok');
    log(`Floor: raw ${fmt(fl.raw_floor_cd)} below empirical support, conservative ${fmt(fl.conservative_floor_cd)} used. Not certified.`, 'warn');
    log('CFD: first check only, absolute Cd not verified. ACCEPT is trust-region routing.', 'warn');
    setStatus('idle', demoMode ? 'demo, embedded real benchmark' : 'live API', false);
    selectCandidate(0); renderTax(); renderProof(); drawMap(); drawCandidateSilhouettes();
  }

  async function runDesign() {
    const btn = $('run-btn');
    if (!signedIn) { openSignIn(); log('Run is signed-in only. Demo Desk stays read-only.', 'warn'); return; }
    btn.disabled = true; btn.textContent = 'Running…'; setStatus('running inverse pipeline', 'live API', true); log('Inverse pipeline started: cVAE generation, ensemble re-rank, ProofBound gate.');
    try {
      const res = await fetch('/api/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify({
          target_cd: parseFloat($('target-cd-range').value), body: $('body-select').value,
          wheel: $('wheel-select').value, hardpoints: readHardpoints(),
          n_samples: parseInt($('samples-input').value, 10) || 500,
          top_k: parseInt($('topk-input').value, 10) || 6, compute_drag_tax: true,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      renderReport(await res.json()); loadSavedRuns();
    } catch (e) { alert('Run failed: ' + e.message); }
    finally { btn.disabled = false; applyAccess(); setStatus('idle', null, false); }
  }

  $('target-cd-range').addEventListener('input', (e) => {
    $('target-cd-label').textContent = fmt(e.target.value, 3);
    document.querySelectorAll('.cd-preset').forEach((b) => b.classList.toggle('active', b.dataset.cd === fmt(e.target.value, 3)));
  });
  document.querySelectorAll('.cd-preset').forEach((b) => b.addEventListener('click', () => {
    $('target-cd-range').value = b.dataset.cd;
    $('target-cd-range').dispatchEvent(new Event('input'));
  }));
  document.querySelectorAll('.view-tabs button').forEach((b) => b.addEventListener('click', () => {
    const viewer = initSTLViewer();
    if (viewer) viewer.setView(b.dataset.view);
    log(`Viewport camera: ${b.dataset.view}. Real STL shell, drag to orbit.`);
  }));
  document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((x) => x.classList.remove('active'));
    t.classList.add('active');
    ['tax', 'proof', 'map'].forEach((k) => { $(`tab-${k}`).hidden = k !== t.dataset.tab; });
    if (t.dataset.tab === 'map') drawMap();
  }));
  $('reset-hp-btn').addEventListener('click', () => { if (metadata) renderHardpoints(metadata.hardpoints); });
  $('run-btn').addEventListener('click', runDesign);
  addEventListener('resize', drawMap);

  $('ribbon-run').addEventListener('click', runDesign);
  $('ribbon-reset').addEventListener('click', () => { if (metadata) { renderHardpoints(metadata.hardpoints); log('Hardpoints reset to benchmark means.'); } });
  document.querySelectorAll('.view-tool').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.view-tool').forEach((x) => x.classList.remove('active')); b.classList.add('active');
    document.querySelectorAll('.view-tabs button').forEach((x) => x.classList.toggle('active', x.textContent === b.dataset.view));
    const viewer = initSTLViewer();
    if (viewer) viewer.setView(b.dataset.view);
    log(`Viewport camera: ${b.dataset.view}. Real STL shell, drag to orbit.`);
  }));
  document.querySelectorAll('[data-focus]').forEach((b) => b.addEventListener('click', () => {
    const target = { inputs: 'inputs-panel', hardpoints: 'hardpoints-group', viewport: 'candidates-grid', tabs: 'tab-tax' }[b.dataset.focus];
    const el = target && $(target); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }));
  initSTLViewer();
  const toggleWireframe = () => {
    const viewer = initSTLViewer(); if (!viewer) return;
    const on = viewer.setWireframe(!viewer.getState().wireframe);
    syncToggle('vp-wireframe', on); syncToggle('tool-wireframe', on);
    refreshViewportStatus();
    log(`STL wireframe ${on ? 'on' : 'off'}.`);
  };
  const toggleStreamlines = () => {
    const viewer = initSTLViewer(); if (!viewer) return;
    const on = viewer.setStreamlines(!viewer.getState().streamlines);
    syncToggle('vp-streamlines', on); syncToggle('tool-streamlines', on);
    refreshViewportStatus();
    log(`Illustrative streamline overlay ${on ? 'on. Analytic curves only, not CFD.' : 'off.'}`, on ? 'warn' : undefined);
  };
  $('vp-wireframe').addEventListener('click', toggleWireframe);
  $('tool-wireframe').addEventListener('click', toggleWireframe);
  $('vp-streamlines').addEventListener('click', toggleStreamlines);
  $('tool-streamlines').addEventListener('click', toggleStreamlines);
  $('vp-reset').addEventListener('click', () => { const v = initSTLViewer(); if (v) v.setView('Iso'); });
  $('vp-grid').addEventListener('click', () => {
    const v = initSTLViewer(); if (!v) return;
    syncToggle('vp-grid', v.setGrid(!v.getState().grid));
  });
  $('vp-axes').addEventListener('click', () => {
    const v = initSTLViewer(); if (!v) return;
    syncToggle('vp-axes', v.setAxes(!v.getState().axes));
  });
  function openSignIn() { $('sign-in-modal').hidden = false; $('sign-in-error').textContent = backendOnline ? '' : 'Backend is not deployed on this demo host yet, so sign-in cannot verify here. Demo Desk remains fully readable.'; $('api-key-input').focus(); }
  function closeSignIn() { $('sign-in-modal').hidden = true; }
  $('sign-in-btn').addEventListener('click', () => {
    if (signedIn) { signedIn = false; sessionStorage.removeItem('shadovane_api_key'); applyAccess(); log('Signed out. Back to Demo Desk.'); }
    else openSignIn();
  });
  $('access-cta').addEventListener('click', openSignIn);
  $('sign-in-cancel').addEventListener('click', closeSignIn);
  $('sign-in-modal').addEventListener('click', (e) => { if (e.target.id === 'sign-in-modal') closeSignIn(); });
  $('sign-in-submit').addEventListener('click', async () => {
    const key = $('api-key-input').value.trim();
    if (!key) { $('sign-in-error').textContent = 'Paste the API key first.'; return; }
    $('sign-in-submit').disabled = true;
    try {
      const r = await fetch('/api/session/verify', { method: 'POST', headers: { 'X-API-Key': key } });
      if (r.status === 401) throw new Error('That API key was rejected by the backend.');
      if (!r.ok) throw new Error('Backend not reachable on this host (HTTP ' + r.status + '). Sign-in needs the deployed backend.');
      sessionStorage.setItem('shadovane_api_key', key);
      signedIn = true; demoMode = false; backendOnline = true;
      closeSignIn(); applyAccess(); loadSavedRuns();
      log('Signed in with API key. Live generation, downloads and saved runs unlocked.', 'ok');
      if (!metadata || !metadata.hardpoints || !metadata.hardpoints[0].label) {
        const meta = await fetch('/api/metadata').then((x) => x.json()).catch(() => null);
        if (meta) { metadata = meta; renderHardpoints(meta.hardpoints); applyAccess(); }
      }
    } catch (e) { $('sign-in-error').textContent = e.message; }
    finally { $('sign-in-submit').disabled = false; }
  });

  // Guided demo presets: measured benchmark replay only, never new compute.
  const SCENARIOS = {
    reachable: {
      target: '0.220', tab: 'proof',
      readout: 'Real benchmark, fastback WWC, 500 candidates: target Cd 0.220 is above the 0.21088 conservative floor. Best candidate Cd 0.21897, gate 17 / 463 / 20.',
      hint: 'Conservative floor for this platform: 0.2109. Target is reachable.',
    },
    'below-floor': {
      target: '0.200', tab: 'proof',
      readout: 'Real benchmark sweep, fastback WWC, 300 candidates: target Cd 0.200 is below the 0.21088 conservative floor, so reachability is false. Best sweep candidate Cd 0.20281 still misses the target; gate 10 / 255 / 35. Shadovane refuses the claim instead of inventing a car.',
      hint: 'Conservative floor for this platform: 0.2109. Target 0.200 is below the floor, not reachable on this platform.',
    },
    'roof-tax': {
      target: '0.220', tab: 'tax',
      readout: 'Real benchmark drag tax: a +10 mm roof-height step gives −0.00457 Cd (drag relief) after the aero shape is re-optimised. Surrogate sensitivity only, not CFD proof. Rear window is the largest penalty at +0.00418 Cd per +15 mm.',
      hint: 'Conservative floor for this platform: 0.2109. Roof-height sensitivity is shown in Drag tax.',
    },
  };
  function activateTab(key) {
    document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x.dataset.tab === key));
    ['tax', 'proof', 'map'].forEach((k) => { $(`tab-${k}`).hidden = k !== key; });
    if (key === 'map') drawMap();
  }
  function runScenario(key) {
    const sc = SCENARIOS[key]; if (!sc) return;
    document.querySelectorAll('.scenario').forEach((b) => b.classList.toggle('active', b.dataset.scenario === key));
    $('scenario-readout').textContent = sc.readout;
    $('target-cd-label').textContent = sc.target;
    $('target-cd-range').value = sc.target;
    document.querySelectorAll('.cd-preset').forEach((b) => b.classList.toggle('active', b.dataset.cd === sc.target));
    $('target-hint').textContent = sc.hint;
    activateTab(sc.tab);
    if (key === 'reachable' && report) selectCandidate(0);
    log(`Preset scenario loaded: ${key}. Measured benchmark replay, no new compute.`);
  }
  document.querySelectorAll('.scenario').forEach((b) => b.addEventListener('click', () => runScenario(b.dataset.scenario)));

  const TOUR = [
    ['target-group', '1. Start with a target', 'The engineer names target Cd 0.220, fastback body and WWC wheels. Shadovane works backwards from that number instead of only scoring a finished car.'],
    ['candidate-block', '2. Inspect candidates', 'The real benchmark generated 500 candidates. Best shown candidate is Cd 0.21897. The centre viewport is its real parametric STL shell: drag to orbit it, switch candidates to change geometry, no sign-in needed.'],
    ['gate-block', '3. Read the safety gate', 'Gate routing is 17 accept, 463 verify with CFD and 20 reject. Most candidates need CFD. Accept means trust-region routing only, never verified.'],
    ['floor-block', '4. Respect the floor', 'Conservative floor is Cd 0.21088. A 0.200 target is below it, so the preset scenario marks it unreachable instead of rewarding a model lie.'],
    ['tabs-panel', '5. Price the hardpoints', 'Drag tax shows what each fixed packaging step costs or saves. Roof height +10 mm gives −0.00457 Cd in the surrogate. Proof and Territory map stay open in Demo Desk.'],
    ['cfd-block', '6. End with honest CFD status', 'OpenFOAM first check is done, but absolute Cd is not verified. Custom runs, STL export, saved runs and API access need sign-in. Recruiter proof is already visible.'],
  ];
  let tourIndex = 0, tourTimer = null, tourPaused = false;
  function clearTourHighlight() { document.querySelectorAll('.tour-highlight').forEach((el) => el.classList.remove('tour-highlight')); }
  function stopTourTimer() { if (tourTimer) clearInterval(tourTimer); tourTimer = null; }
  function scheduleTour() {
    stopTourTimer();
    if (tourPaused || $('tour-card').hidden) return;
    tourTimer = setInterval(() => { if (tourIndex < TOUR.length - 1) showTourStep(tourIndex + 1); else endTour(); }, 10000);
  }
  function showTourStep(i) {
    tourIndex = Math.max(0, Math.min(TOUR.length - 1, i));
    const [id, title, text] = TOUR[tourIndex];
    clearTourHighlight();
    const el = $(id); if (el) { el.classList.add('tour-highlight'); el.scrollIntoView({ behavior: 'smooth', block: 'center' }); }
    if (tourIndex === 4) activateTab('tax');
    $('tour-step-label').textContent = `Step ${tourIndex + 1} of ${TOUR.length} · about 60 seconds`;
    $('tour-title').textContent = title;
    $('tour-text').textContent = text;
    $('tour-progress-bar').style.width = ((tourIndex + 1) / TOUR.length * 100) + '%';
    $('tour-back').disabled = tourIndex === 0;
    $('tour-next').textContent = tourIndex === TOUR.length - 1 ? 'Finish' : 'Next';
    scheduleTour();
  }
  function startTour() { tourPaused = false; $('tour-pause').textContent = 'Pause'; $('tour-card').hidden = false; showTourStep(0); log('Guided 60-second tour started.'); }
  function endTour() { stopTourTimer(); clearTourHighlight(); $('tour-card').hidden = true; log('Guided tour finished. Demo Desk remains open without sign-in.'); }
  $('tour-start').addEventListener('click', startTour);
  $('tour-exit').addEventListener('click', endTour);
  $('tour-back').addEventListener('click', () => showTourStep(tourIndex - 1));
  $('tour-next').addEventListener('click', () => { if (tourIndex === TOUR.length - 1) endTour(); else showTourStep(tourIndex + 1); });
  $('tour-pause').addEventListener('click', () => { tourPaused = !tourPaused; $('tour-pause').textContent = tourPaused ? 'Resume' : 'Pause'; scheduleTour(); });

  function promptSignIn(action) {
    if (signedIn) return false;
    openSignIn();
    $('sign-in-error').textContent = `${action} is signed-in only. Guided tour, presets, candidates, tabs and proof stay open without sign-in.`;
    log(`${action} needs sign-in. Demo exploration remains open.`, 'warn');
    return true;
  }
  $('ribbon-stl').addEventListener('click', () => {
    if (promptSignIn('STL export')) return;
    if (report) downloadAuthed(`/api/runs/${report.meta.run_id}/candidates/${report.top_candidates[selected].rank}/stl`, `${report.meta.run_id}-candidate-${report.top_candidates[selected].rank}.stl`);
  });
  $('saved-runs-signin').addEventListener('click', () => promptSignIn('Saved runs'));

  log('Shadovane workbench initialised. Loading benchmark report…');
  fetch('/api/metadata')
    .then((r) => { if (!r.ok) throw new Error('offline'); return r.json(); })
    .then(async (meta) => {
      metadata = meta; backendOnline = true;
      $('runtime-mode-banner').textContent = 'Demo Desk · real benchmark';
      renderHardpoints(meta.hardpoints);
      // Recruiter lands in Demo Desk. Only a verified key unlocks live work.
      const demo = await fetch('/static/demo-report.json').then((r) => r.json());
      demoMode = true; renderReport(demo);
      if (apiKey()) {
        const v = await fetch('/api/session/verify', { method: 'POST', headers: authHeaders() }).catch(() => null);
        if (v && v.ok) { signedIn = true; demoMode = false; log('Session restored for this tab.', 'ok'); loadSavedRuns(); }
        else sessionStorage.removeItem('shadovane_api_key');
      }
      applyAccess();
    })
    .catch(() => fetch('/static/demo-report.json').then((r) => r.json()).then((r) => {
      demoMode = true;
      $('runtime-mode-banner').textContent = 'Demo mode · embedded real benchmark';
      metadata = { hardpoints: Object.entries(r.hardpoints_physical).map(([name, mean]) => ({ name, mean })) };
      renderHardpoints(metadata.hardpoints);
      renderReport(r); applyAccess();
      log('Static demo host: backend not deployed here. Sign-in unlocks when backend is live.', 'warn');
    }).catch((e) => { $('runtime-mode-banner').textContent = 'Benchmark load failed: ' + e.message; }));
})();
