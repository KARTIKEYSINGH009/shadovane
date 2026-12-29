"""AeroSurrogate pooled teacher ensemble, differentiable PyTorch student judge, and cVAE generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVR

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from .config import BODY_STYLES, REAL_AERO_PARAM_NAMES, TEACHER_BLEND_WEIGHTS, WHEEL_TYPES

torch.set_num_threads(2)


@dataclass
class SplitMetrics:
    n: int
    r2: float
    mae: float
    bias: float

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "n": int(self.n),
            "r2": float(self.r2),
            "mae": float(self.mae),
            "bias": float(self.bias),
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> SplitMetrics:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return SplitMetrics(
        n=len(y_true),
        r2=float(r2_score(y_true, y_pred)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        bias=float(np.mean(y_pred - y_true)),
    )


# --- Exact AeroSurrogate pooled recipe -------------------------------------
# Vendored verbatim in behaviour from
# ~/workspace/aerosurrogate/src/models/train_pooled_surrogate.py:
# GEO_COLS order, build_features, make_models, fit_blend_weights.
# Keep hyper-parameters identical; do not "improve" here without a new
# held-out comparison. Blend weights are learned from train OOF only.
GEO_COLS = [
    "b_ramp_angle", "b_diffusor_angle", "b_trunklid_angle",
    "c_side_mirrors_rotation", "d_rear_window_inclination", "d_winscreen_inclination",
    "c_side_mirrors_translate_x", "c_side_mirrors_translate_z",
    "d_winscreen_length", "d_rear_window_length", "e_a_b_c_pillar_thickness",
    "g_trunklid_curvature", "g_trunklid_length", "h_front_bumper_curvature",
    "h_front_bumper_length", "f_door_handles_thickness", "f_door_handles_z_position",
    "e_fenders_arch_offset", "a_car_length", "f_door_handles_x_position",
    "a_car_width", "a_car_roof_height", "a_car_green_house_angle",
]
NOISE_COLS = [
    "c_side_mirrors_translate_z", "c_side_mirrors_translate_x",
    "f_door_handles_thickness", "f_door_handles_z_position",
]
PRUNED_GEO_COLS = [c for c in GEO_COLS if c not in NOISE_COLS]
NONLINEAR_COLS = [
    "b_diffusor_angle", "b_ramp_angle", "e_fenders_arch_offset",
    "e_a_b_c_pillar_thickness", "b_trunklid_angle", "a_car_roof_height",
]
SUBGROUPS = [
    "estateback_WW", "estateback_WWC",
    "fastback_WWC", "fastback_WWS",
    "notchback_WW", "notchback_WWC", "notchback_WWS",
]
BODY_INTER_FEATS = [
    "d_rear_window_length", "b_trunklid_angle",
    "e_fenders_arch_offset", "e_a_b_c_pillar_thickness",
]
WHEEL_INTER_FEATS = [
    "e_fenders_arch_offset", "b_diffusor_angle", "e_a_b_c_pillar_thickness",
]
CONT_PAIRS = [
    ("e_a_b_c_pillar_thickness", "a_car_roof_height"),
    ("e_a_b_c_pillar_thickness", "a_car_green_house_angle"),
    ("b_ramp_angle", "e_fenders_arch_offset"),
    ("b_ramp_angle", "h_front_bumper_curvature"),
    ("d_rear_window_inclination", "d_rear_window_length"),
    ("b_diffusor_angle", "a_car_width"),
    ("a_car_length", "a_car_roof_height"),
]


def build_features(df: pd.DataFrame):
    """Exact deterministic row-wise features from train_pooled_surrogate.py."""
    feats = df[GEO_COLS].astype(float).copy()
    cat_cols, inter_cols, three_way_cols = [], [], []
    for bs in BODY_STYLES:
        col = f"bs_{bs}"
        feats[col] = (df["body_style"] == bs).astype(float)
        cat_cols.append(col)
    for wt in WHEEL_TYPES:
        col = f"wt_{wt}"
        feats[col] = (df["wheel_type"] == wt).astype(float)
        cat_cols.append(col)
    subgroup = df["body_style"] + "_" + df["wheel_type"]
    for sg in SUBGROUPS:
        col = f"sg_{sg}"
        feats[col] = (subgroup == sg).astype(float)
        cat_cols.append(col)
    for bs in BODY_STYLES:
        for f in BODY_INTER_FEATS:
            col = f"ix_bs_{bs}_{f}"
            feats[col] = feats[f"bs_{bs}"] * feats[f]
            inter_cols.append(col)
    for wt in WHEEL_TYPES:
        for f in WHEEL_INTER_FEATS:
            col = f"ix_wt_{wt}_{f}"
            feats[col] = feats[f"wt_{wt}"] * feats[f]
            inter_cols.append(col)
    for f1, f2 in CONT_PAIRS:
        col = f"ix_{f1}_x_{f2}"
        feats[col] = feats[f1] * feats[f2]
        inter_cols.append(col)
    is_eb = feats["bs_estateback"]
    feats["ix3_rw_trunk_eb"] = feats["d_rear_window_length"] * feats["b_trunklid_angle"] * is_eb
    feats["ix3_fender_width_eb"] = feats["e_fenders_arch_offset"] * feats["a_car_width"] * is_eb
    three_way_cols = ["ix3_rw_trunk_eb", "ix3_fender_width_eb"]
    inter_cols.extend(three_way_cols)
    return feats, cat_cols, inter_cols, three_way_cols


def make_models(cat_cols, inter_cols, three_way_cols):
    pruned_base = PRUNED_GEO_COLS + cat_cols
    tree_cols = GEO_COLS + cat_cols + inter_cols
    model_a = Pipeline([
        ("prep", ColumnTransformer([
            ("poly2", make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False)), pruned_base),
            ("spline", make_pipeline(SplineTransformer(n_knots=5, degree=3, include_bias=False), StandardScaler()), NONLINEAR_COLS),
            ("three_way", StandardScaler(), three_way_cols),
        ])),
        ("reg", RidgeCV(alphas=np.logspace(0, 4, 40))),
    ])
    model_b = Pipeline([
        ("prep", ColumnTransformer([("sel", StandardScaler(), pruned_base)])),
        ("reg", SVR(kernel="rbf", C=0.05, epsilon=0.001, gamma="scale")),
    ])
    if HAS_LIGHTGBM:
        tree_reg = LGBMRegressor(
            num_leaves=23, learning_rate=0.03, n_estimators=600,
            min_child_samples=20, reg_lambda=1.0, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, random_state=42,
            n_jobs=-1, verbose=-1,
        )
    else:
        tree_reg = HistGradientBoostingRegressor(
            max_leaf_nodes=23, learning_rate=0.03, max_iter=600,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42,
        )
    model_c = Pipeline([
        ("prep", ColumnTransformer([("sel", "passthrough", tree_cols)])),
        ("reg", tree_reg),
    ])
    return [("Model_A_SplinePolyRidge", model_a), ("Model_B_PrunedSVR", model_b), ("Model_C_PooledGBDT", model_c)]


def fit_blend_weights(oof_mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    try:
        meta = Ridge(alpha=1e-3, positive=True, fit_intercept=False).fit(oof_mat, y)
        w = np.asarray(meta.coef_, dtype=float)
        if np.all(np.isfinite(w)) and w.sum() > 0:
            return w / w.sum()
    except Exception:
        pass
    return np.ones(oof_mat.shape[1], dtype=float) / oof_mat.shape[1]


class AeroSurrogateTeacher:
    """Pooled teacher.

    Real DrivAer mode uses the exact AeroSurrogate recipe above on raw
    parameter values reconstructed from train-normalized inputs. Blend
    weights come from 5-fold OOF predictions inside train only; val/test
    are never used for fitting or weight selection.

    Synthetic mode keeps a small local ensemble because synthetic aero
    names have no real GEO_COLS semantics.
    """

    def __init__(self, seed: int = 42, blend_weights: Tuple[float, float, float] = TEACHER_BLEND_WEIGHTS):
        self.seed = seed
        self.blend_weights = np.asarray(blend_weights, dtype=np.float64)
        self.blend_weights = self.blend_weights / np.sum(self.blend_weights)
        self.model_names = [
            "Model_A_SplinePolyRidge",
            "Model_B_PrunedSVR",
            "Model_C_PooledGBDT",
        ]
        self.backend = "HistGBDT" if not HAS_LIGHTGBM else "LightGBM"
        self.recipe = "synthetic_fallback"
        self.param_names: List[str] = []
        self.param_means: Optional[np.ndarray] = None
        self.param_stds: Optional[np.ndarray] = None
        self.models: list = []
        self.feature_columns: List[str] = []
        self.is_fitted = False

    def _is_real_schema(self, param_names: Sequence[str]) -> bool:
        return set(param_names) == set(GEO_COLS) and list(param_names[8:]) == list(REAL_AERO_PARAM_NAMES)

    def _raw_frame(self, X: np.ndarray) -> pd.DataFrame:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        raw = X2[:, :23] * self.param_stds + self.param_means
        data = {name: raw[:, i] for i, name in enumerate(self.param_names)}
        df = pd.DataFrame(data)
        body_idx = np.argmax(X2[:, 23:26], axis=1)
        wheel_idx = np.argmax(X2[:, 26:29], axis=1)
        df["body_style"] = [BODY_STYLES[i] for i in body_idx]
        df["wheel_type"] = [WHEEL_TYPES[i] for i in wheel_idx]
        return df

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        param_names: Optional[Sequence[str]] = None,
        param_means: Optional[np.ndarray] = None,
        param_stds: Optional[np.ndarray] = None,
    ) -> "AeroSurrogateTeacher":
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        self.param_names = list(param_names or [])
        self.param_means = None if param_means is None else np.asarray(param_means, dtype=np.float64)
        self.param_stds = None if param_stds is None else np.asarray(param_stds, dtype=np.float64)

        if self._is_real_schema(self.param_names) and self.param_means is not None and self.param_stds is not None:
            self.recipe = "aerosurrogate_pooled_exact"
            feats, cat_cols, inter_cols, three_way_cols = build_features(self._raw_frame(X_train))
            self.feature_columns = list(feats.columns)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros((len(feats), 3), dtype=np.float64)
            for tr_idx, ho_idx in kf.split(feats):
                for m_idx, (_, model) in enumerate(make_models(cat_cols, inter_cols, three_way_cols)):
                    model.fit(feats.iloc[tr_idx], y_train[tr_idx])
                    oof[ho_idx, m_idx] = model.predict(feats.iloc[ho_idx])
            self.blend_weights = fit_blend_weights(oof, y_train)
            self.models = make_models(cat_cols, inter_cols, three_way_cols)
            for _, model in self.models:
                model.fit(feats, y_train)
            self._cat_cols, self._inter_cols, self._three_way_cols = cat_cols, inter_cols, three_way_cols
        else:
            self.recipe = "synthetic_fallback"
            self.models = [
                ("Model_A_SplinePolyRidge", Pipeline([
                    ("spline", SplineTransformer(n_knots=5, degree=2, include_bias=False)),
                    ("ridge", Ridge(alpha=4.0)),
                ])),
                ("Model_B_PrunedSVR", SVR(C=0.65, epsilon=0.0015, kernel="rbf", gamma="scale")),
                ("Model_C_PooledGBDT", HistGradientBoostingRegressor(
                    max_iter=150, learning_rate=0.07, max_depth=4,
                    min_samples_leaf=24, l2_regularization=1.2, random_state=self.seed,
                )),
            ]
            for _, model in self.models:
                model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict_components(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("AeroSurrogateTeacher must be fitted before prediction.")
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.recipe == "aerosurrogate_pooled_exact":
            feats, _, _, _ = build_features(self._raw_frame(X2))
            feats = feats.reindex(columns=self.feature_columns, fill_value=0.0)
            preds = [model.predict(feats) for _, model in self.models]
        else:
            preds = [model.predict(X2) for _, model in self.models]
        return np.vstack(preds)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.blend_weights @ self.predict_components(X)


class StudentJudgeNet(nn.Module):
    """Differentiable quadratic-skip MLP distilled from the pooled teacher ensemble."""

    def __init__(self, in_dim: int = 29, hidden: int = 128):
        super().__init__()
        # Include x and x^2 skip so smooth quadratic drag bowls distill tightly (< 0.0015 MAE)
        self.skip = nn.Linear(in_dim * 2, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([x, x * x], dim=-1)
        return (self.skip(feats) + self.net(feats)).squeeze(-1)


class StudentJudge:
    def __init__(self, in_dim: int = 29, seed: int = 42):
        torch.manual_seed(seed)
        self.model = StudentJudgeNet(in_dim=in_dim)
        self.y_mean = 0.24
        self.y_std = 0.03

    def fit_distilled(
        self,
        X_train: np.ndarray,
        y_teacher_train: np.ndarray,
        teacher: Optional[AeroSurrogateTeacher] = None,
        epochs: int = 90,
        lr: float = 3.5e-3,
        batch_size: int = 256,
        seed: int = 42,
    ) -> "StudentJudge":
        torch.manual_seed(seed)
        self.y_mean = float(np.mean(y_teacher_train))
        self.y_std = float(max(np.std(y_teacher_train), 1e-4))

        if teacher is not None:
            rng = np.random.default_rng(seed + 17)
            n_aug = min(6000, 2 * len(X_train))
            pick = rng.choice(len(X_train), size=n_aug, replace=True)
            X_aug = X_train[pick].copy()
            scales = rng.choice(np.array([0.05, 0.10, 0.20]), size=(n_aug, 1))
            X_aug[:, :23] = np.clip(X_aug[:, :23] + rng.normal(0.0, 1.0, size=(n_aug, 23)) * scales, -2.8, 2.8)
            y_aug = teacher.predict(X_aug)
            X_fit = np.vstack([X_train, X_aug])
            y_fit = np.concatenate([y_teacher_train, y_aug])
        else:
            X_fit = X_train
            y_fit = y_teacher_train

        xt = torch.tensor(X_fit, dtype=torch.float32)
        yt = torch.tensor((y_fit - self.y_mean) / self.y_std, dtype=torch.float32)

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=2e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.02)

        n = len(X_fit)
        self.model.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                pred = self.model(xt[idx])
                loss = loss_fn(pred, yt[idx])
                loss.backward()
                opt.step()
            scheduler.step()
        self.model.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            z = self.model(torch.from_numpy(X2)).numpy()
        return (z * self.y_std + self.y_mean).astype(np.float64)

    def predict_tensor(self, x_tensor: torch.Tensor) -> torch.Tensor:
        return self.model(x_tensor) * self.y_std + self.y_mean


class ConditionalAeroVAE(nn.Module):
    """Conditional VAE generating 15 aero params given (target_cd_norm, 8 hardpoints, 6 cat)."""

    def __init__(self, aero_dim: int = 15, cond_dim: int = 15, latent_dim: int = 8):
        super().__init__()
        self.aero_dim = aero_dim
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(aero_dim + cond_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 96),
            nn.SiLU(),
            nn.Linear(96, aero_dim),
        )

    def encode(self, a: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([a, c], dim=-1))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-6.0, 2.0)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, c], dim=-1))

    def forward(self, a: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(a, c)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon = self.decode(z, c)
        return recon, mu, logvar


class InverseGenerator:
    """Wrapper around ConditionalAeroVAE with surrogate-guided training & bounded sampling."""

    def __init__(self, seed: int = 42):
        torch.manual_seed(seed)
        self.vae = ConditionalAeroVAE(aero_dim=15, cond_dim=15, latent_dim=8)
        self.cd_mean = 0.24
        self.cd_std = 0.03

    def fit(
        self,
        X_train: np.ndarray,
        y_teacher_train: np.ndarray,
        student: StudentJudge,
        epochs: int = 75,
        lr: float = 3.5e-3,
        batch_size: int = 256,
        seed: int = 42,
    ) -> "InverseGenerator":
        torch.manual_seed(seed)
        self.cd_mean = float(np.mean(y_teacher_train))
        self.cd_std = float(max(np.std(y_teacher_train), 1e-4))

        h = torch.tensor(X_train[:, :8], dtype=torch.float32)
        a = torch.tensor(X_train[:, 8:23], dtype=torch.float32)
        cat = torch.tensor(X_train[:, 23:29], dtype=torch.float32)
        cd_raw = torch.tensor(y_teacher_train, dtype=torch.float32)
        cd_norm = ((cd_raw - self.cd_mean) / self.cd_std).unsqueeze(-1)
        cond = torch.cat([cd_norm, h, cat], dim=-1)

        opt = torch.optim.AdamW(self.vae.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        student.model.eval()
        for p in student.model.parameters():
            p.requires_grad_(False)

        n = len(X_train)
        self.vae.train()
        for epoch in range(epochs):
            beta = min(0.12, 0.12 * (epoch + 1) / 25.0)
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                recon, mu, logvar = self.vae(a[idx], cond[idx])
                recon_loss = torch.mean((recon - a[idx]) ** 2)
                kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

                x_gen = torch.cat([h[idx], recon, cat[idx]], dim=-1)
                pred_cd = student.predict_tensor(x_gen)
                cd_loss = torch.mean(((pred_cd - cd_raw[idx]) / self.cd_std) ** 2)

                loss = recon_loss + beta * kl_loss + 2.4 * cd_loss
                loss.backward()
                opt.step()
            scheduler.step()

        self.vae.eval()
        return self

    def sample(
        self,
        target_cd: float,
        hardpoints_norm: np.ndarray,
        cat_vec: np.ndarray,
        n_samples: int = 500,
        seed: int = 42,
        temperature: float = 1.0,
        bias_correction: float = 0.0,
    ) -> np.ndarray:
        """Generates n_samples 15D normalized aero vectors conditioned on target_cd + hardpoints."""
        gen = torch.Generator()
        gen.manual_seed(seed)

        cond_cd = (float(target_cd) + float(bias_correction) - self.cd_mean) / self.cd_std
        c_one = np.concatenate([[cond_cd], hardpoints_norm, cat_vec]).astype(np.float32)
        c_batch = torch.from_numpy(np.repeat(c_one[None, :], n_samples, axis=0))

        n_core = n_samples // 2
        n_wide = n_samples - n_core
        z_core = torch.randn((n_core, self.vae.latent_dim), generator=gen) * (0.60 * temperature)
        z_wide = torch.randn((n_wide, self.vae.latent_dim), generator=gen) * (1.15 * temperature)
        z = torch.cat([z_core, z_wide], dim=0)

        with torch.no_grad():
            aero_norm = self.vae.decode(z, c_batch).numpy().astype(np.float64)
        return np.clip(aero_norm, -2.5, 2.5)
