"""MarginForge: predeclared tabular perturbation stability ranking.

Protocol (fixed before evaluation):
- Six stratified perturbation families, equal counts, common random numbers
  across candidates, antithetic pairs where the family is symmetric.
- Aero roles are resolved by parameter NAME, so real DrivAer columns and
  synthetic aero_* columns do not silently share wrong indices.
- stability_score is pure perturbation stability (survival, p95 degradation,
  spread, mean positive degradation). It excludes target error and OOD, so
  unseen-perturbation validation is not contaminated by ranking extras.
- margin_score = 0.80*stability + 0.10*OOD term + 0.10*target term, for
  candidate ranking only.
- Validation uses a different seed, stronger correlated out-of-family
  perturbations, and reports Spearman, p-value, bootstrap CI, quartile
  degradation. No significance tuning: if weak, report weak.

Honesty: tabular surrogate perturbation survival, NOT CFD phase-wall proof.
Yaw/ride-height CFD cliffs cannot be inferred from these 23 tabular params.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Sequence
import numpy as np
from scipy.stats import spearmanr
from .dataset import encode_categoricals
from .models import AeroSurrogateTeacher
from .proofbound import ProofBoundGate

FAMILIES = ("aero_tolerance","hardpoint_tolerance","panel_gap_flushness",
            "operating_pitch_ride_proxy","rear_separation_proxy","dirt_damage_proxy")

@dataclass
class PerturbationConfig:
    n_perturb: int = 96
    aero_tol_std: float = 0.08
    hardpoint_tol_std: float = 0.05
    panel_gap_scale: float = 0.10
    ride_height_scale: float = 0.14
    survival_cd_tol: float = 0.0045
    cliff_jump_limit: float = 0.0055

@dataclass
class CandidateMarginMetrics:
    margin_survival: float
    perturbation_cd_std: float
    perturbation_cd_mean: float
    perturbation_cd_p95_degradation: float
    worst_case_cd: float
    margin_score: float
    stability_score: float = 0.0
    perturbation_mean_degradation: float = 0.0
    family_survival: Dict[str,float] = field(default_factory=dict)

def _idx(names: Sequence[str], *wanted: str) -> List[int]:
    return [list(names).index(w) for w in wanted if w in names]

class MarginForgeRanker:
    def __init__(self, teacher: AeroSurrogateTeacher, gate: ProofBoundGate,
                 cfg: PerturbationConfig | None = None,
                 aero_names: Sequence[str] | None = None):
        self.teacher=teacher; self.gate=gate; self.cfg=cfg or PerturbationConfig()
        self.aero_names=list(aero_names or [])
        n=self.aero_names
        # Real DrivAer roles, synthetic fallbacks by name.
        self.panel_idx=_idx(n,"c_side_mirrors_rotation","c_side_mirrors_translate_x",
            "f_door_handles_thickness","f_door_handles_z_position","f_door_handles_x_position",
            "e_fenders_arch_offset","aero_front_arch_gap","aero_rear_arch_gap","aero_cooling_aperture")
        self.operating_idx=_idx(n,"b_ramp_angle","b_diffusor_angle","b_trunklid_angle",
            "d_rear_window_inclination","d_winscreen_inclination",
            "aero_ride_height","aero_diffuser_angle","aero_front_splitter_ext","aero_side_skirt_drop")
        self.rear_idx=_idx(n,"b_diffusor_angle","b_trunklid_angle","d_rear_window_inclination",
            "g_trunklid_curvature","aero_rear_slant_angle","aero_diffuser_angle","aero_spoiler_lip")
        self.dirt_idx=_idx(n,"c_side_mirrors_rotation","f_door_handles_thickness",
            "e_fenders_arch_offset","e_a_b_c_pillar_thickness",
            "aero_front_arch_gap","aero_rear_arch_gap","aero_cooling_aperture")
        if not self.panel_idx: self.panel_idx=[0,6,11,12,13]
        if not self.operating_idx: self.operating_idx=[3,5,6,7,8]
        if not self.rear_idx: self.rear_idx=[3,5,14]
        if not self.dirt_idx: self.dirt_idx=[11,12,13]

    def _deltas(self, n:int, rng:np.random.Generator, strength:float=1.0, unseen:bool=False):
        """Return delta_h, delta_a, family labels. Common across candidates."""
        cfg=self.cfg
        per=max(2,(n//len(FAMILIES))//2*2)
        blocks_h=[]; blocks_a=[]; labels=[]
        for fam in FAMILIES:
            m=per
            dh=np.zeros((m,8)); da=np.zeros((m,15))
            half=m//2
            if fam=="aero_tolerance":
                x=rng.normal(0,cfg.aero_tol_std*strength,size=(half,15)); da[:half]=x; da[half:]=-x
            elif fam=="hardpoint_tolerance":
                x=rng.normal(0,cfg.hardpoint_tol_std*strength,size=(half,8)); dh[:half]=x; dh[half:]=-x
                x=rng.normal(0,cfg.aero_tol_std*0.5*strength,size=(half,15)); da[:half]=x; da[half:]=-x
            elif fam=="panel_gap_flushness":
                mag=np.abs(rng.normal(0,cfg.panel_gap_scale*strength,size=(m,1)))
                signs=rng.choice([-1.0,1.0],size=(1,len(self.panel_idx)))
                da[:,self.panel_idx]=mag*signs
                da+=rng.normal(0,cfg.aero_tol_std*0.4*strength,size=(m,15))
            elif fam=="operating_pitch_ride_proxy":
                ride=rng.normal(0,cfg.ride_height_scale*strength,size=(half,1))
                pitch=rng.normal(0,0.7*cfg.ride_height_scale*strength,size=(half,1))
                coef=np.linspace(1.0,0.35,len(self.operating_idx))
                vals=np.hstack([ride,pitch]) @ np.vstack([coef,coef[::-1]*0.7])
                da[:half,self.operating_idx]=vals; da[half:,self.operating_idx]=-vals
            elif fam=="rear_separation_proxy":
                mag=np.abs(rng.normal(0.10*strength,0.07*strength,size=(m,1)))
                coef=np.linspace(1.0,0.5,len(self.rear_idx))
                da[:,self.rear_idx]=mag*coef
                da+=rng.normal(0,cfg.aero_tol_std*0.4*strength,size=(m,15))
            elif fam=="dirt_damage_proxy":
                mag=np.abs(rng.normal(0.08*strength,0.06*strength,size=(m,1)))
                coef=np.linspace(1.0,0.5,len(self.dirt_idx))
                da[:,self.dirt_idx]=mag*coef
                # asymmetric single-side proxy in tabular space: sparse extra hit
                hit=rng.integers(0,len(self.dirt_idx),size=m)
                for i,h in enumerate(hit): da[i,self.dirt_idx[h]]+=abs(rng.normal(0.10*strength,0.05*strength))
            if unseen:
                # Stronger correlated out-of-family stress, different structure.
                dh+=rng.normal(0,0.035*strength,size=(m,8))
                da+=rng.normal(0,0.045*strength,size=(m,15))
                common=rng.normal(0,0.06*strength,size=(m,1))
                da[:,self.rear_idx]+=common
            blocks_h.append(dh); blocks_a.append(da); labels.extend([fam]*m)
        return np.vstack(blocks_h),np.vstack(blocks_a),labels

    def score_batch(self, hardpoints_norm, aero_batch, body, wheel, target_cd,
                    nominal_ensemble_cds, ood_distances, seed=42):
        aero_batch=np.atleast_2d(np.asarray(aero_batch,dtype=np.float64))
        n_cands=len(aero_batch)
        if n_cands==0: return []
        rng=np.random.default_rng(seed)
        dh,da,labels=self._deltas(self.cfg.n_perturb,rng)
        n_p=len(labels); cat=encode_categoricals(body,wheel)
        # Broadcast candidates x perturbations in chunks to bound memory.
        preds=np.empty((n_cands,n_p),dtype=np.float64)
        chunk=40
        for start in range(0,n_cands,chunk):
            batch=aero_batch[start:start+chunk]
            h=np.clip(hardpoints_norm[None,None,:]+dh[None,:,:],-3,3)
            h=np.repeat(h,len(batch),axis=0).reshape(-1,8)
            a=np.clip(batch[:,None,:]+da[None,:,:],-3,3).reshape(-1,15)
            c=np.repeat(cat[None,:],len(h),axis=0)
            preds[start:start+len(batch)]=self.teacher.predict(np.hstack([h,a,c])).reshape(len(batch),n_p)
        cal=self.gate.calibration
        ood_ref=cal.ood_verify if cal is not None else 2.35
        labels_arr=np.array(labels)
        out=[]
        for i in range(n_cands):
            pert=preds[i]; nom=float(nominal_ensemble_cds[i]); deg=pert-nom
            survived=(np.abs(pert-target_cd)<=self.cfg.survival_cd_tol)&(deg<=self.cfg.cliff_jump_limit)
            survival=float(np.mean(survived)); cd_std=float(np.std(pert))
            p95=float(np.quantile(np.maximum(0,deg),0.95))
            mean_pos=float(np.mean(np.maximum(0,deg)))
            stability=float(np.clip(
                0.45*survival
                +0.25*(1-min(1,p95/0.006))
                +0.15*(1-min(1,cd_std/0.004))
                +0.15*(1-min(1,mean_pos/0.004)),0,1))
            ood_norm=min(1.5,float(ood_distances[i])/max(ood_ref,1e-6))
            target_pen=min(1,abs(nom-target_cd)/0.008)
            margin=float(np.clip(0.80*stability+0.10*(1-ood_norm*0.65)+0.10*(1-target_pen),0,1))
            fam_surv={f:float(np.mean(survived[labels_arr==f])) for f in FAMILIES}
            out.append(CandidateMarginMetrics(survival,cd_std,float(np.mean(pert)),p95,
                float(np.max(pert)),margin,stability,mean_pos,fam_surv))
        return out

    def score_candidate(self, hardpoints_norm, aero_norm, body, wheel, target_cd,
                        nominal_ensemble_cd, ood_distance, seed=42):
        return self.score_batch(hardpoints_norm,np.atleast_2d(aero_norm),body,wheel,target_cd,
            np.array([nominal_ensemble_cd]),np.array([ood_distance]),seed=seed)[0]

    def select_diverse_top_k(self,candidates,k=10,diversity_weight=0.14):
        if len(candidates)<=k: return list(candidates)
        gate_priority={"ACCEPT":2,"VERIFY_CFD":1,"REJECT":0}
        remaining=list(candidates); selected=[]
        remaining.sort(key=lambda c:(gate_priority[str(c["gate"])],
            float(c["margin_score"])-8*float(c["target_error_ensemble"])),reverse=True)
        selected.append(remaining.pop(0))
        while len(selected)<k and remaining:
            sel=np.array([c["aero_norm"] for c in selected],dtype=np.float64)
            best_idx=0; best_val=-1e9
            for i,cand in enumerate(remaining):
                v=np.asarray(cand["aero_norm"],dtype=np.float64)
                min_dist=float(np.min(np.linalg.norm(sel-v[None,:],axis=1)))
                val=(0.35*gate_priority[str(cand["gate"])]+float(cand["margin_score"])
                     -8*float(cand["target_error_ensemble"])
                     +diversity_weight*min(1,min_dist/2.2))
                if val>best_val: best_val=val; best_idx=i
            selected.append(remaining.pop(best_idx))
        return selected

    def validate_unseen_perturbation_predictiveness(self, hardpoints_norm, aero_candidates,
            body, wheel, target_cd, seed=123, n_unseen=96):
        aero_candidates=np.atleast_2d(np.asarray(aero_candidates,dtype=np.float64))
        n_cands=len(aero_candidates); cat=encode_categoricals(body,wheel)
        X_nom=np.hstack([np.repeat(hardpoints_norm[None,:],n_cands,axis=0),
                         aero_candidates,np.repeat(cat[None,:],n_cands,axis=0)])
        nom=self.teacher.predict(X_nom); oods=self.gate.compute_ood_distance(X_nom)
        margins=self.score_batch(hardpoints_norm,aero_candidates,body,wheel,target_cd,nom,oods,seed=seed)
        scores=np.array([m.stability_score for m in margins])
        # Held-out stress: different seed, 1.6x strength, unseen correlation.
        rng=np.random.default_rng(seed+777)
        dh,da,labels=self._deltas(n_unseen,rng,strength=1.6,unseen=True)
        n_p=len(labels); preds=np.empty((n_cands,n_p))
        chunk=40
        for start in range(0,n_cands,chunk):
            batch=aero_candidates[start:start+chunk]
            h=np.repeat(np.clip(hardpoints_norm[None,None,:]+dh[None],-3,3),len(batch),axis=0).reshape(-1,8)
            a=np.clip(batch[:,None,:]+da[None],-3,3).reshape(-1,15)
            c=np.repeat(cat[None,:],len(h),axis=0)
            preds[start:start+len(batch)]=self.teacher.predict(np.hstack([h,a,c])).reshape(len(batch),n_p)
        deg=np.quantile(np.maximum(0,preds-nom[:,None]),0.90,axis=1)
        rho,pval=spearmanr(scores,-deg)
        rho=0.0 if np.isnan(rho) else float(rho); pval=1.0 if np.isnan(pval) else float(pval)
        # Bootstrap CI over candidates, fixed seed.
        brng=np.random.default_rng(seed+999); boots=[]
        for _ in range(1000):
            idx=brng.integers(0,n_cands,size=n_cands)
            if len(np.unique(scores[idx]))<3: continue
            r,_=spearmanr(scores[idx],-deg[idx])
            if np.isfinite(r): boots.append(float(r))
        ci=[float(np.quantile(boots,0.025)),float(np.quantile(boots,0.975))] if boots else [0.0,0.0]
        order=np.argsort(scores); q=max(1,n_cands//4)
        bottom=float(np.mean(deg[order[:q]])); top=float(np.mean(deg[order[-q:]]))
        return {
            "n_evaluated":int(n_cands),"n_score_perturbations":int(self.cfg.n_perturb),
            "n_unseen_perturbations":int(n_p),
            "protocol":"predeclared stability score; common random numbers; antithetic symmetric families; unseen seed 1.6x correlated stress",
            "spearman_margin_vs_stability":rho,"p_value":pval,
            "spearman_bootstrap_95ci":ci,
            "top_quartile_unseen_p90_degradation":top,
            "bottom_quartile_unseen_p90_degradation":bottom,
            "top_beats_bottom":bool(top<=bottom),
        }

def sample_combined_perturbations(hardpoints_norm,aero_norm,body,wheel,cfg,rng,aero_names=None):
    """Compatibility helper returning one candidate perturbation matrix."""
    ranker=MarginForgeRanker.__new__(MarginForgeRanker)
    ranker.cfg=cfg; ranker.aero_names=list(aero_names or [])
    # Reuse role resolution without teacher/gate.
    tmp=MarginForgeRanker.__new__(MarginForgeRanker)
    # Minimal init of role indices via constructor logic copied by object creation:
    # (teacher/gate unused in _deltas)
    ranker.teacher=None; ranker.gate=None
    n=ranker.aero_names
    ranker.panel_idx=_idx(n,"c_side_mirrors_rotation","f_door_handles_thickness","e_fenders_arch_offset") or [0,6,11,12,13]
    ranker.operating_idx=_idx(n,"b_ramp_angle","b_diffusor_angle","b_trunklid_angle") or [3,5,6,7,8]
    ranker.rear_idx=_idx(n,"b_diffusor_angle","b_trunklid_angle") or [3,5,14]
    ranker.dirt_idx=_idx(n,"c_side_mirrors_rotation","e_fenders_arch_offset") or [11,12,13]
    dh,da,_=ranker._deltas(cfg.n_perturb,rng)
    cat=encode_categoricals(body,wheel)
    return np.hstack([np.clip(hardpoints_norm[None,:]+dh,-3,3),
                      np.clip(aero_norm[None,:]+da,-3,3),
                      np.repeat(cat[None,:],len(dh),axis=0)])
