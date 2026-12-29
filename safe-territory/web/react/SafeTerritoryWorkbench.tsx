import { useEffect, useState } from 'react';

export interface SafeTerritoryWorkbenchProps {
  apiBaseUrl?: string;
}

interface HardpointMeta {
  name: string;
  label: string;
  unit: string;
  mean: number;
  min: number;
  max: number;
  step_for_tax: number;
}

interface CandidateItem {
  rank: number;
  index: number;
  ensemble_cd: number;
  disagreement: number;
  ood_distance: number;
  margin_survival: number;
  perturbation_cd_std: number;
  conformal_90: [number, number];
  gate: 'ACCEPT' | 'VERIFY_CFD' | 'REJECT';
  gate_reason: string;
  cfd_verified: boolean;
  geometry_checks?: {
    all_checks_pass: boolean;
    triangle_count: number;
    is_watertight: boolean;
    is_manifold: boolean;
  };
}

interface TerritoryReport {
  meta: { run_id: string; runtime_mode: string; elapsed_ms: number; cfd_verified: boolean };
  target_cd: number;
  body: string;
  wheel: string;
  datumdual: {
    floor: {
      trust_region_floor_cd: number;
      raw_floor_cd?: number;
      conservative_floor_cd?: number;
      empirical_local_min_cd?: number;
      empirical_local_q05_cd?: number;
      empirical_k?: number;
      floor_caution?: boolean;
      trust_region_gate: string;
      trust_region_ood: number;
      known_reference_floor_cd?: number;
      below_known_reference_floor?: boolean;
      certification_status?: string;
      certification_note?: string;
      cfd_verified?: boolean;
      unconstrained_floor_check: { student_cd: number; ensemble_cd: number; gate: string };
    };
    target_reachable_conservative?: boolean;
    hardpoint_drag_tax: Array<{
      name: string;
      label: string;
      unit: string;
      step_physical: number;
      cd_per_step: number;
      direction: string;
    }>;
  };
  trust: { generated: { gate_counts: { ACCEPT: number; VERIFY_CFD: number; REJECT: number } } };
  top_candidates: CandidateItem[];
  honesty: string;
}

/**
 * Drop-in React + TypeScript workbench connecting to api/app.py (FastAPI) or api/standalone_server.py.
 * Uses the exact matte dark-studio CSS rules from web/styles.css (zero gradients, zero glow, zero emojis).
 */
export function SafeTerritoryWorkbench({ apiBaseUrl = 'http://127.0.0.1:8000' }: SafeTerritoryWorkbenchProps) {
  const [targetCd, setTargetCd] = useState(0.22);
  const [body, setBody] = useState<'fastback' | 'notchback' | 'estateback'>('fastback');
  const [wheel, setWheel] = useState<'WWC' | 'WWS' | 'WW'>('WWC');
  const [hpMeta, setHpMeta] = useState<HardpointMeta[]>([]);
  const [hardpoints, setHardpoints] = useState<Record<string, number>>({});
  const [report, setReport] = useState<TerritoryReport | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${apiBaseUrl}/api/metadata`)
      .then((r) => r.json())
      .then((meta) => {
        setHpMeta(meta.hardpoints || []);
        const init: Record<string, number> = {};
        for (const h of meta.hardpoints || []) init[h.name] = h.mean;
        setHardpoints(init);
      })
      .catch((err) => setError(String(err)));
  }, [apiBaseUrl]);

  const runPipeline = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${apiBaseUrl}/api/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_cd: targetCd, body, wheel, hardpoints, n_samples: 400, top_k: 6 }),
      });
      if (!res.ok) throw new Error(await res.text());
      setReport((await res.json()) as TerritoryReport);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const rawFloor = report?.datumdual.floor.raw_floor_cd ?? report?.datumdual.floor.trust_region_floor_cd;
  const consFloor = report?.datumdual.floor.conservative_floor_cd ?? rawFloor;
  return (
    <>
    <section className="brief-strip" aria-label="Recruiter summary">
      <div className="brief-cell"><span className="brief-k">01 // INPUT</span><span className="brief-v">Target Cd + 8 hardpoints + body & wheel</span><span className="brief-s">23 DrivAerNet++ parameters</span></div>
      <div className="brief-cell"><span className="brief-k">02 // OUTPUT</span><span className="brief-v">Diverse candidates, intervals, drag tax, STL</span><span className="brief-s">Conservative floor + MarginForge survival</span></div>
      <div className="brief-cell"><span className="brief-k">03 // REAL PROOF</span><span className="brief-v">Teacher R2 0.9160 · MAE 0.00525 · coverage 91.6%</span><span className="brief-s">MarginForge Spearman 0.628, surrogate-internal</span></div>
      <div className="brief-cell"><span className="brief-k">04 // HONEST LIMITS</span><span className="brief-v">NO CFD PROOF YET · ACCEPT is routing only</span><span className="brief-s">92.8% VERIFY_CFD in primary real benchmark</span></div>
    </section>
    <section className="workspace" aria-label="Shadovane Safe Territory Workbench">
      <aside className="controls-col">
        <div className="section-head">
          <span>INVERSE SPECIFICATION</span>
          <span>23 PARAMS</span>
        </div>
        <div className="controls-body">
          <div className="field">
            <label>
              <span>TARGET CD</span>
              <strong>{targetCd.toFixed(4)}</strong>
            </label>
            <input
              className="range"
              type="range"
              min={0.195}
              max={0.28}
              step={0.001}
              value={targetCd}
              onChange={(e) => setTargetCd(parseFloat(e.target.value))}
            />
          </div>

          <div className="field-row">
            <div className="field">
              <label><span>BODY</span></label>
              <select className="select" value={body} onChange={(e) => setBody(e.target.value as typeof body)}>
                <option value="fastback">fastback</option>
                <option value="notchback">notchback</option>
                <option value="estateback">estateback</option>
              </select>
            </div>
            <div className="field">
              <label><span>WHEEL</span></label>
              <select className="select" value={wheel} onChange={(e) => setWheel(e.target.value as typeof wheel)}>
                <option value="WWC">WWC</option>
                <option value="WWS">WWS</option>
                <option value="WW">WW</option>
              </select>
            </div>
          </div>

          <div className="hp-grid">
            {hpMeta.map((h) => (
              <div key={h.name} className="hp-item">
                <span className="hp-label">{h.label} ({h.unit})</span>
                <input
                  className="input"
                  type="number"
                  value={hardpoints[h.name] ?? h.mean}
                  onChange={(e) => setHardpoints((prev) => ({ ...prev, [h.name]: parseFloat(e.target.value) }))}
                />
              </div>
            ))}
          </div>

          <button type="button" className="btn-primary" disabled={running} onClick={runPipeline}>
            {running ? 'RUNNING...' : 'RUN SAFE TERRITORY'}
          </button>

          {error && <div className="cand-note" role="alert">{error}</div>}
        </div>
      </aside>

      <div className="output-col">
        {report && (
          <>
            <div className="kpi-strip">
              <div className="kpi-cell">
                <span className="kpi-label">CONSERVATIVE FLOOR</span>
                <span className="kpi-val is-amber">{consFloor?.toFixed(4)}</span>
                <span className="kpi-sub">
                  Raw {rawFloor?.toFixed(4)} · empirical q05 {report.datumdual.floor.empirical_local_q05_cd?.toFixed(4)} · Gate {report.datumdual.floor.trust_region_gate}
                  {report.datumdual.floor.floor_caution ? ' · FLOOR CAUTION, CFD-verify' : ' · not certified'}
                </span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">UNCONSTRAINED AUDIT</span>
                <span className="kpi-val">{report.datumdual.floor.unconstrained_floor_check.gate}</span>
                <span className="kpi-sub">Reward-hacking check</span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">GATE COUNTS</span>
                <span className="kpi-val">
                  {report.trust.generated.gate_counts.ACCEPT} / {report.trust.generated.gate_counts.VERIFY_CFD} /{' '}
                  {report.trust.generated.gate_counts.REJECT}
                </span>
                <span className="kpi-sub">ACCEPT / VERIFY / REJECT</span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">CFD PROOF</span>
                <span className="kpi-val is-amber">NONE YET</span>
                <span className="kpi-sub">{report.meta.runtime_mode}</span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">REPORTS</span>
                <div className="btn-row">
                  <a className="btn-secondary" href={`${apiBaseUrl}/api/runs/${report.meta.run_id}/report.json`}>JSON</a>
                  <a className="btn-secondary" href={`${apiBaseUrl}/api/runs/${report.meta.run_id}/report.md`}>MD</a>
                </div>
              </div>
            </div>

            <section className="proof-strip">
              <article className="proof-card"><span className="proof-k">GATE EXPLANATION</span><strong>92.8% VERIFY_CFD in primary real benchmark (464/500)</strong><span>Most generated cars need CFD; ACCEPT means trust region only.</span></article>
              <article className="proof-card"><span className="proof-k">MARGINFORGE PROOF</span><strong>Spearman 0.628 · p=1.1e-27</strong><span>240 candidates, 96 unseen perturbations. Surrogate-internal, not CFD.</span></article>
              <article className="proof-card"><span className="proof-k">FLOOR CAUTION</span><strong>{report.datumdual.floor.floor_caution ? `CAUTION: raw ${rawFloor?.toFixed(4)} below support` : `Raw ${rawFloor?.toFixed(4)} · conservative ${consFloor?.toFixed(4)}`}</strong><div className="floor-bar"><span id="floor-bar-raw" style={{ width: '55%' }} /><span id="floor-bar-cons" style={{ left: '72%' }} /></div><span>k={report.datumdual.floor.empirical_k ?? 25} nearest same body/wheel: min {report.datumdual.floor.empirical_local_min_cd?.toFixed(4)}, q05 {report.datumdual.floor.empirical_local_q05_cd?.toFixed(4)}. Conservative = max(raw, q05).</span></article>
            </section>
            <div className="candidates-grid">
              {report.top_candidates.map((c) => (
                <article key={c.rank} className="cand-card">
                  <div className="cand-head">
                    <span className="cand-rank">CANDIDATE #{c.rank}</span>
                    <span className={`gate-badge gate-${c.gate}`}>{c.gate}</span>
                  </div>
                  <div className="cand-cd">Cd {c.ensemble_cd.toFixed(5)}</div>
                  <div className="cand-metrics">
                    <div>90% CI<strong>[{c.conformal_90[0].toFixed(4)}, {c.conformal_90[1].toFixed(4)}]</strong></div>
                    <div>MARGIN<strong>{(c.margin_survival * 100).toFixed(0)}%</strong></div>
                    <div>OOD 5NN<strong>{c.ood_distance.toFixed(3)}</strong></div>
                    <div>CFD<strong>NO</strong></div>
                  </div>
                  <a
                    className="btn-secondary"
                    href={`${apiBaseUrl}/api/runs/${report.meta.run_id}/candidates/${c.rank}/stl`}
                  >
                    EXPORT STL
                  </a>
                </article>
              ))}
            </div>

            <footer className="honesty-footer">
              <div><strong>HONEST LIMITS:</strong> {report.honesty}</div>
            </footer>
          </>
        )}
      </div>
    </section>
    </>
  );
}

export default SafeTerritoryWorkbench;
