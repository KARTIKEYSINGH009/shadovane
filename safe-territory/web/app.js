/* Shadovane Safe Territory Workbench Client */
(function () {
  const targetRange = document.getElementById('target-cd-range');
  const targetLabel = document.getElementById('target-cd-label');
  const bodySelect = document.getElementById('body-select');
  const wheelSelect = document.getElementById('wheel-select');
  const samplesInput = document.getElementById('samples-input');
  const topkInput = document.getElementById('topk-input');
  const hpContainer = document.getElementById('hardpoints-container');
  const runBtn = document.getElementById('run-btn');
  const resetHpBtn = document.getElementById('reset-hp-btn');
  const runtimeBanner = document.getElementById('runtime-mode-banner');
  const downloadBar = document.getElementById('download-bar');
  const dlJson = document.getElementById('dl-json');
  const dlMd = document.getElementById('dl-md');

  let metadata = null;
  let lastReport = null;
  let demoMode = false;

  function renderHardpointInputs(specs) {
    hpContainer.innerHTML = '';
    specs.forEach((spec) => {
      const row = document.createElement('div');
      row.className = 'hp-item';
      row.innerHTML = `
        <span class="hp-label">${spec.label} <span class="hp-unit">(${spec.unit})</span></span>
        <input class="input hp-input" type="number" step="1"
          data-name="${spec.name}" min="${spec.min}" max="${spec.max}" value="${Math.round(spec.mean * 10) / 10}" />
      `;
      hpContainer.appendChild(row);
    });
  }

  function readHardpoints() {
    const out = {};
    document.querySelectorAll('.hp-input').forEach((el) => {
      out[el.dataset.name] = parseFloat(el.value);
    });
    return out;
  }

  function drawTerritoryMap(report) {
    const canvas = document.getElementById('territory-canvas');
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(300, Math.floor(rect.width));
    const h = 290;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0A0C0F';
    ctx.fillRect(0, 0, w, h);

    const padL = 54, padR = 18, padT = 20, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const pts = report.territory_map || [];
    const th = report.trust.thresholds;
    const floorCd = report.datumdual.floor.raw_floor_cd ?? report.datumdual.floor.trust_region_floor_cd;
    const conservativeCd = report.datumdual.floor.conservative_floor_cd ?? floorCd;
    const targetCd = report.target_cd;

    const allOods = pts.map((p) => p.ood).concat([th.ood_accept, th.ood_verify, 0.5]);
    const allCds = pts.map((p) => p.ensemble_cd).concat([floorCd, conservativeCd, targetCd]);

    const xMin = Math.max(0, Math.min(...allOods) - 0.15);
    const xMax = Math.max(...allOods) + 0.2;
    const yMin = Math.min(...allCds) - 0.008;
    const yMax = Math.max(...allCds) + 0.008;

    const sx = (v) => padL + ((v - xMin) / Math.max(xMax - xMin, 1e-4)) * plotW;
    const sy = (v) => padT + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-4)) * plotH;

    // Subtle hairline grid
    ctx.strokeStyle = '#181B21';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(w - padR, gy);
      ctx.stroke();
    }

    // OOD Accept & Reject vertical fence lines
    const drawVLine = (val, color, label, labelSide, labelY) => {
      const x = sx(val);
      if (x < padL || x > w - padR) return;
      ctx.strokeStyle = color;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';
      // Fences sit close together: put the accept label left of its line and
      // stagger the two labels vertically so they never collide.
      ctx.textAlign = labelSide === 'left' ? 'right' : 'left';
      ctx.fillText(label, labelSide === 'left' ? x - 5 : x + 5, labelY);
      ctx.textAlign = 'left';
    };
    drawVLine(th.ood_accept, '#8A8D93', `OOD ACC ${th.ood_accept.toFixed(2)}`, 'left', padT + 11);
    drawVLine(th.ood_verify, '#C8523B', `REJ ${th.ood_verify.toFixed(2)}`, 'right', padT + 24);

    // Floor & Target horizontal lines
    const drawHLine = (val, color, label) => {
      const y = sy(val);
      if (y < padT || y > padT + plotH) return;
      ctx.strokeStyle = color;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';
      ctx.fillText(label, padL + 6, y - 4);
    };
    drawHLine(floorCd, '#8A8D93', `RAW FLOOR ${floorCd.toFixed(4)}`);
    drawHLine(conservativeCd, '#D98A2B', `CONS FLOOR ${conservativeCd.toFixed(4)}`);
    drawHLine(targetCd, '#ECEBE6', `TARGET ${targetCd.toFixed(4)}`);

    // Scatter points
    pts.forEach((p) => {
      const x = sx(p.ood);
      const y = sy(p.ensemble_cd);
      const color = p.gate === 'ACCEPT' ? '#ECEBE6' : p.gate === 'VERIFY_CFD' ? '#D98A2B' : '#C8523B';
      ctx.fillStyle = color;
      ctx.globalAlpha = p.is_top ? 1.0 : 0.65;
      const r = p.is_top ? 4.5 : 2.5;
      ctx.fillRect(x - r, y - r, r * 2, r * 2);
      if (p.is_top) {
        ctx.strokeStyle = '#08090B';
        ctx.lineWidth = 1;
        ctx.strokeRect(x - r, y - r, r * 2, r * 2);
      }
    });
    ctx.globalAlpha = 1.0;

    // Axes & tick labels
    ctx.strokeStyle = '#353A44';
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.fillStyle = '#8A8D93';
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(yMax.toFixed(3), 6, padT + 8);
    ctx.fillText(((yMin + yMax) / 2).toFixed(3), 6, padT + plotH / 2 + 3);
    ctx.fillText(yMin.toFixed(3), 6, padT + plotH);
    ctx.fillText(`5-NN OOD (${xMin.toFixed(2)} -> ${xMax.toFixed(2)})`, padL, h - 10);
  }

  function renderReport(report) {
    lastReport = report;
    const fl = report.datumdual.floor;
    const unc = fl.unconstrained_floor_check;
    const gc = report.trust.generated.gate_counts;
    const top1 = report.top_candidates[0];
    const runId = report.meta.run_id;

    const rawFloor = fl.raw_floor_cd ?? fl.trust_region_floor_cd;
    const consFloor = fl.conservative_floor_cd ?? rawFloor;
    document.getElementById('kpi-floor').textContent = consFloor.toFixed(4);
    document.getElementById('kpi-floor-sub').textContent =
      `Raw ${rawFloor.toFixed(4)} · empirical q05 ${(fl.empirical_local_q05_cd ?? consFloor).toFixed(4)} · Gate ${fl.trust_region_gate}` +
      (fl.floor_caution ? ' · FLOOR CAUTION, CFD-verify' : ' · not certified');
    document.getElementById('floor-caution-title').textContent = fl.floor_caution
      ? `CAUTION: raw ${rawFloor.toFixed(4)} below support`
      : `Raw ${rawFloor.toFixed(4)} · conservative ${consFloor.toFixed(4)}`;
    document.getElementById('floor-caution-text').textContent =
      `k=${fl.empirical_k || 25} nearest same body/wheel: min ${(fl.empirical_local_min_cd ?? rawFloor).toFixed(4)}, q05 ${(fl.empirical_local_q05_cd ?? consFloor).toFixed(4)}. Conservative = max(raw, q05). Reachable: ${report.datumdual.target_reachable_conservative}. Not certified, CFD absolute not verified.`;
    const barMin = Math.min(rawFloor, consFloor, report.target_cd) - 0.004;
    const barMax = Math.max(rawFloor, consFloor, report.target_cd) + 0.004;
    const pct = (v) => `${Math.max(0, Math.min(100, ((v - barMin) / (barMax - barMin)) * 100))}%`;
    document.getElementById('floor-bar-raw').style.width = pct(rawFloor);
    document.getElementById('floor-bar-cons').style.left = pct(consFloor);

    document.getElementById('kpi-unc').textContent = `${unc.gate}`;
    document.getElementById('kpi-unc-sub').textContent =
      `Stu ${unc.student_cd.toFixed(4)} / Ens ${unc.ensemble_cd.toFixed(4)}` +
      (fl.reward_hacking_caught ? ' · hacking caught' : '');

    if (top1) {
      document.getElementById('kpi-top-cd').textContent = top1.ensemble_cd.toFixed(5);
      document.getElementById('kpi-top-ci').textContent =
        `90% CI [${top1.conformal_90[0].toFixed(4)}, ${top1.conformal_90[1].toFixed(4)}]`;
    }

    document.getElementById('kpi-gates').textContent = `${gc.ACCEPT} / ${gc.VERIFY_CFD} / ${gc.REJECT}`;
    document.querySelector('.kpi-strip .kpi-cell:nth-child(4) .kpi-sub').textContent = `ACCEPT / VERIFY / REJECT · ${(100 * gc.VERIFY_CFD / Math.max(1, gc.ACCEPT + gc.VERIFY_CFD + gc.REJECT)).toFixed(1)}% VERIFY this run`;
    const modeShort = report.meta.runtime_mode === 'REAL_DRIVAERNET_CSV' ? 'REAL CSV' : 'SYNTHETIC LOCAL';
    document.getElementById('kpi-elapsed').textContent =
      `${(report.meta.elapsed_ms / 1000).toFixed(1)}s run · ${modeShort}`;
    document.getElementById('run-id-tag').textContent = runId;
    document.getElementById('honesty-text').textContent = report.honesty;
    document.getElementById('map-thresholds').textContent =
      `OOD ACC <= ${report.trust.thresholds.ood_accept.toFixed(2)} · REJ > ${report.trust.thresholds.ood_verify.toFixed(2)}`;

    dlJson.href = demoMode ? '/static/demo-report.json' : `/api/runs/${runId}/report.json`;
    dlMd.href = demoMode ? 'https://github.com/KARTIKEYSINGH009/shadovane/blob/main/safe-territory/REAL_DATA_RESULTS.md' : `/api/runs/${runId}/report.md`;
    downloadBar.style.display = 'flex';

    // Drag-tax table
    const tbody = document.getElementById('tax-tbody');
    tbody.innerHTML = '';
    report.datumdual.hardpoint_drag_tax.forEach((it) => {
      const sign = it.cd_per_step >= 0 ? '+' : '';
      const cls = it.cd_per_step >= 0 ? 'tax-penalty' : 'tax-relief';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${it.label}</td>
        <td>+${it.step_physical} ${it.unit}</td>
        <td class="${cls}">${sign}${it.cd_per_step.toFixed(5)}</td>
        <td class="${cls}">${it.direction}</td>
      `;
      tbody.appendChild(tr);
    });

    // Candidate cards
    const grid = document.getElementById('candidates-grid');
    grid.innerHTML = '';
    report.top_candidates.forEach((c) => {
      const g = c.geometry_checks;
      const card = document.createElement('article');
      card.className = 'cand-card';
      card.innerHTML = `
        <div class="cand-head">
          <span class="cand-rank">CANDIDATE #${c.rank} (IDX ${c.index})</span>
          <span class="gate-badge gate-${c.gate}">${c.gate}</span>
        </div>
        <div class="cand-cd">Cd ${c.ensemble_cd.toFixed(5)}</div>
        <div class="cand-metrics">
          <div>90% CONFORMAL<strong>[${c.conformal_90[0].toFixed(4)}, ${c.conformal_90[1].toFixed(4)}]</strong></div>
          <div>MARGIN SURVIVAL<strong>${(c.margin_survival * 100).toFixed(0)}% (std ${c.perturbation_cd_std.toFixed(4)})</strong></div>
          <div>5-NN OOD<strong>${c.ood_distance.toFixed(3)}</strong></div>
          <div>DISAGREEMENT<strong>${c.disagreement.toFixed(5)}</strong></div>
          <div>STL WATERTIGHT CHECK<strong>${g ? (g.all_checks_pass ? 'PASS' : 'CHECK') : 'N/A'} (${g ? g.triangle_count : 0} tris)</strong></div>
          <div>CFD VERIFIED<strong>NO (SURROGATE ONLY)</strong></div>
        </div>
        <div class="cand-note">${c.gate_reason}</div>
        <div class="btn-row">
          ${demoMode ? '<span class="btn-secondary">STL VIA LOCAL API</span>' : `<a class="btn-secondary" href="/api/runs/${runId}/candidates/${c.rank}/stl" download>EXPORT STL</a>`}
        </div>
      `;
      grid.appendChild(card);
    });

    drawTerritoryMap(report);
  }

  async function runTerritory() {
    runBtn.disabled = true;
    runBtn.textContent = 'RUNNING INVERSE PIPELINE...';
    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_cd: parseFloat(targetRange.value),
          body: bodySelect.value,
          wheel: wheelSelect.value,
          hardpoints: readHardpoints(),
          n_samples: parseInt(samplesInput.value, 10) || 400,
          top_k: parseInt(topkInput.value, 10) || 6,
          compute_drag_tax: true,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      renderReport(data);
    } catch (err) {
      if (!demoMode) alert('Run failed: ' + err.message);
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = 'RUN SAFE TERRITORY';
    }
  }

  targetRange.addEventListener('input', () => {
    targetLabel.textContent = parseFloat(targetRange.value).toFixed(4);
  });

  document.querySelectorAll('.cd-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      targetRange.value = btn.dataset.cd;
      targetLabel.textContent = parseFloat(btn.dataset.cd).toFixed(4);
    });
  });

  resetHpBtn.addEventListener('click', () => {
    if (metadata) renderHardpointInputs(metadata.hardpoints);
  });

  runBtn.addEventListener('click', runTerritory);
  window.addEventListener('resize', () => {
    if (lastReport) drawTerritoryMap(lastReport);
  });

  // Boot: load metadata and run initial 0.22 fastback WWC check
  fetch('/api/metadata')
    .then((r) => { if (!r.ok) throw new Error('API offline'); return r.json(); })
    .then((meta) => {
      metadata = meta;
      runtimeBanner.textContent = `MODE: ${meta.runtime_mode}`;
      renderHardpointInputs(meta.hardpoints);
      return runTerritory();
    })
    .catch(() => fetch('/static/demo-report.json').then((r) => r.json()).then((report) => {
      demoMode = true;
      runtimeBanner.textContent = 'DEMO MODE: API OFFLINE · EMBEDDED REAL BENCHMARK REPORT';
      const specs = Object.entries(report.hardpoints_physical).map(([name, mean]) => ({name, label:name, unit:'dataset', min:mean-100, max:mean+100, mean}));
      metadata = {hardpoints: specs};
      renderHardpointInputs(specs);
      renderReport(report);
    }).catch((err) => { runtimeBanner.textContent = `DEMO LOAD ERROR: ${err.message}`; }));
})();
