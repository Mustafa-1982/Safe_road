"""
Safe Road IJIES — Revision Experiments (enhanced, reproducible)
================================================================

End-to-end leakage-controlled benchmark for UK DfT accident-severity prediction
(slight / serious / fatal) under severe class imbalance.

This enhanced version adds, on top of the original benchmark:
  * per-class RECALL (and precision) export            -> results.csv  (R1.4)
  * a real PAIRED BOOTSTRAP with 95% CI + directional   -> bootstrap.csv (R1.6/R2.5)
    proportion vs the random-forest baseline (no more "P>0.99")
  * VECTOR visualisations (.svg + .pdf) of every metric -> figures/      (spec)
  * CHECKPOINTING / RESUME of fitted models + results   -> checkpoints/  (spec)
  * a reproducibility ENVIRONMENT dump (pkg versions)   -> environment.json

Run:
    python run_experiments.py --data-dir ./data --out-dir ./artifacts \
        --sample 200000 --split temporal [--quick] [--resume] [--max-read-rows N]

Single global seed (42). Preprocessing is fit on the training fold only.
"""
from __future__ import annotations
import argparse, json, os, platform, random, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, cohen_kappa_score, matthews_corrcoef, confusion_matrix,
    precision_recall_curve, auc as sk_auc,
)
import joblib

SEED = 42

def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

# =============================================================================
# §1  Config
# =============================================================================
@dataclass
class Config:
    data_dir: str = "./data"
    out_dir: str = "./artifacts"
    accident_file: str = "Accident_Information.csv"
    vehicle_file: str = "Vehicle_Information.csv"
    join_key: str = "Accident_Index"
    sample_size: int | None = 200_000
    max_read_rows: int | None = None       # cap rows read from each CSV (low-RAM smoke tests)
    split_strategy: str = "temporal"        # temporal | random | grouped
    train_frac: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    time_col: str = "Date"
    group_col: str = "LSOA_of_Accident_Location"
    drop_thresh_pct: float = 0.40
    imbalance_methods: Tuple[str, ...] = ("none", "class_weight", "smote", "adasyn", "smote_tomek")
    threshold_search: bool = True
    cost_matrix: Tuple[float, float, float] = (50.0, 5.0, 1.0)   # fatal, serious, slight (FN cost)
    bootstrap_resamples: int = 1000
    quick: bool = False
    resume: bool = False
    seed: int = SEED
    rf_params: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 300, "max_depth": None, "min_samples_leaf": 2,
        "max_features": "sqrt", "n_jobs": -1, "random_state": SEED})
    xgb_params: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 400, "max_depth": 8, "learning_rate": 0.05,
        "subsample": 0.9, "colsample_bytree": 0.9, "eval_metric": "mlogloss",
        "tree_method": "hist", "random_state": SEED})
    lgbm_params: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 500, "num_leaves": 63, "learning_rate": 0.05,
        "subsample": 0.9, "colsample_bytree": 0.9, "objective": "multiclass",
        "random_state": SEED, "verbose": -1, "n_jobs": -1})
    cat_params: Dict[str, Any] = field(default_factory=lambda: {
        "iterations": 500, "depth": 8, "learning_rate": 0.05,
        "loss_function": "MultiClass", "random_seed": SEED, "verbose": 0})
    ann_params: Dict[str, Any] = field(default_factory=lambda: {
        "hidden_units": (512, 256), "dropout": 0.30, "learning_rate": 1e-3,
        "batch_size": 4096, "epochs": 30, "patience": 5})

# =============================================================================
# §2  Data loading + schema
# =============================================================================
def load_data(cfg: Config) -> pd.DataFrame:
    acc_path = Path(cfg.data_dir) / cfg.accident_file
    veh_path = Path(cfg.data_dir) / cfg.vehicle_file
    if not acc_path.exists() or not veh_path.exists():
        raise FileNotFoundError(f"Expected {acc_path} and {veh_path}.")
    nrows = cfg.max_read_rows
    enc = "latin-1"   # UK DfT CSVs contain non-UTF-8 (Latin-1) bytes
    print(f"[data] reading {acc_path.name} (nrows={nrows}) ...")
    acc = pd.read_csv(acc_path, low_memory=False, nrows=nrows, encoding=enc)
    if nrows:
        # Low-RAM smoke path: only pull vehicle rows whose index is in the
        # capped accident slice, so the inner join actually overlaps.
        keys = set(acc[cfg.join_key].unique())
        print(f"[data] filtering {veh_path.name} to {len(keys):,} accident keys (chunked) ...")
        parts = []
        for ch in pd.read_csv(veh_path, low_memory=False, chunksize=200_000, encoding=enc):
            parts.append(ch[ch[cfg.join_key].isin(keys)])
        veh = pd.concat(parts, ignore_index=True)
    else:
        print(f"[data] reading {veh_path.name} ...")
        veh = pd.read_csv(veh_path, low_memory=False, encoding=enc)
    df = acc.merge(veh, on=cfg.join_key, how="inner", suffixes=("", "_v"))
    print(f"[data] merged shape = {df.shape}")
    if cfg.sample_size and len(df) > cfg.sample_size:
        df = (df.groupby("Accident_Severity", group_keys=False)
                .apply(lambda g: g.sample(
                    n=max(1, int(round(cfg.sample_size * len(g) / len(df)))),
                    random_state=cfg.seed))
                .reset_index(drop=True))
        print(f"[data] stratified sample -> {df.shape}")
    return df

# =============================================================================
# §3  Preprocessing (leakage-safe) + leakage inventory
# =============================================================================
SEVERITY_MAP = {"Fatal": 0, "Serious": 1, "Slight": 2}
CLASS_NAMES = ["Fatal", "Serious", "Slight"]

ALWAYS_EXCLUDED = {
    "Accident_Index", "Accident_Severity", "Number_of_Casualties",
    "Casualty_Severity", "LSOA_of_Accident_Location",
    "Local_Authority_(District)", "Local_Authority_(Highway)",
    "1st_Road_Number", "2nd_Road_Number", "Junction_Detail",
    "Police_Force", "Did_Police_Officer_Attend_Scene_of_Accident",
    "Year", "Year_v", "Date", "Time",
    "Location_Easting_OSGR", "Location_Northing_OSGR", "InScotland",
    "Vehicle_Reference",
}
POST_CRASH_VEHICLE_VARS = {
    "Skidding_and_Overturning", "Hit_Object_in_Carriageway",
    "Hit_Object_off_Carriageway", "Vehicle_Leaving_Carriageway",
    "X1st_Point_of_Impact", "Vehicle_Manoeuvre",
}

def build_target(df: pd.DataFrame) -> pd.Series:
    return df["Accident_Severity"].map(SEVERITY_MAP).astype("float64")

def select_features(df: pd.DataFrame, cfg: Config) -> Tuple[List[str], List[str], List[str]]:
    drop = set(ALWAYS_EXCLUDED)
    if os.environ.get("INCLUDE_POST_CRASH_VARS", "0") != "1":
        drop |= POST_CRASH_VEHICLE_VARS
    keep = [c for c in df.columns if c not in drop]
    miss = df[keep].isna().mean()
    dropped_missing = [c for c in keep if miss[c] >= cfg.drop_thresh_pct]
    keep = [c for c in keep if miss[c] < cfg.drop_thresh_pct]
    numeric = [c for c in keep if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in keep if c not in numeric]
    return numeric, categorical, dropped_missing

def build_preprocessor(numeric: List[str], categorical: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False, min_frequency=50))])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
                             remainder="drop", sparse_threshold=0)

# =============================================================================
# §4  Splits
# =============================================================================
def make_splits(df: pd.DataFrame, y: pd.Series, cfg: Config):
    if cfg.split_strategy == "random":
        idx_tv, idx_te = train_test_split(np.arange(len(df)), test_size=cfg.test_size,
                                          random_state=cfg.seed, stratify=y)
        rel = cfg.val_size / (1 - cfg.test_size)
        idx_tr, idx_va = train_test_split(idx_tv, test_size=rel, random_state=cfg.seed,
                                          stratify=y.iloc[idx_tv])
    elif cfg.split_strategy == "temporal":
        order = pd.to_datetime(df[cfg.time_col], errors="coerce").argsort().values
        n = len(order); n_te = int(n * cfg.test_size); n_va = int(n * cfg.val_size)
        idx_tr = order[: n - n_te - n_va]
        idx_va = order[n - n_te - n_va: n - n_te]
        idx_te = order[n - n_te:]
    elif cfg.split_strategy == "grouped":
        from sklearn.model_selection import GroupShuffleSplit
        groups = df[cfg.group_col].fillna("UNK").astype(str).values
        g1 = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=cfg.seed)
        idx_tv, idx_te = next(g1.split(df, y, groups))
        g2 = GroupShuffleSplit(n_splits=1, test_size=cfg.val_size / (1 - cfg.test_size),
                               random_state=cfg.seed)
        a, b = next(g2.split(df.iloc[idx_tv], y.iloc[idx_tv], groups[idx_tv]))
        idx_tr, idx_va = idx_tv[a], idx_tv[b]
    else:
        raise ValueError(cfg.split_strategy)
    print(f"[split] {cfg.split_strategy} train={len(idx_tr):,} val={len(idx_va):,} test={len(idx_te):,}")
    return np.asarray(idx_tr), np.asarray(idx_va), np.asarray(idx_te)

# =============================================================================
# §5  Models
# =============================================================================
def build_models(cfg: Config) -> Dict[str, BaseEstimator]:
    models: Dict[str, BaseEstimator] = {}
    nj = int(cfg.rf_params.get("n_jobs", -1))   # single source of truth for parallelism
    models["LogReg"] = LogisticRegression(max_iter=2000, n_jobs=nj,
                                          class_weight="balanced", random_state=cfg.seed)
    models["RandomForest"] = RandomForestClassifier(class_weight="balanced", **cfg.rf_params)
    try:
        from imblearn.ensemble import BalancedRandomForestClassifier
        models["BalancedRF"] = BalancedRandomForestClassifier(
            n_estimators=cfg.rf_params["n_estimators"], max_depth=cfg.rf_params["max_depth"],
            n_jobs=nj, random_state=cfg.seed, sampling_strategy="auto", replacement=True,
            bootstrap=True)
    except Exception as e:
        print(f"[models] BalancedRF unavailable: {e}")
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(**cfg.xgb_params)
    except Exception as e:
        print(f"[models] XGBoost unavailable: {e}")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(class_weight="balanced", **cfg.lgbm_params)
    except Exception as e:
        print(f"[models] LightGBM unavailable: {e}")
    if not cfg.quick:
        try:
            from catboost import CatBoostClassifier
            models["CatBoost"] = CatBoostClassifier(**cfg.cat_params)
        except Exception as e:
            print(f"[models] CatBoost unavailable: {e}")
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            models["HistGB"] = HistGradientBoostingClassifier(
                max_iter=400, learning_rate=0.05, max_depth=8, random_state=cfg.seed)
        except Exception as e:
            print(f"[models] HistGB unavailable: {e}")
    return models

def build_ann(input_dim: int, n_classes: int, cfg: Config, loss: str = "cce"):
    import tensorflow as tf
    from tensorflow.keras import layers, models as kmodels, regularizers
    tf.keras.utils.set_random_seed(cfg.seed)
    inp = layers.Input(shape=(input_dim,)); x = inp
    for units in cfg.ann_params["hidden_units"]:
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(1e-5))(x)
        x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
        x = layers.Dropout(cfg.ann_params["dropout"])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = kmodels.Model(inp, out)
    if loss == "focal":
        def focal(gamma=2.0):
            def _l(yt, yp):
                yp = tf.clip_by_value(yp, 1e-7, 1 - 1e-7)
                return tf.reduce_sum(tf.math.pow(1 - yp, gamma) * (-yt * tf.math.log(yp)), axis=-1)
            return _l
        loss_fn = focal()
    else:
        loss_fn = tf.keras.losses.CategoricalCrossentropy()
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg.ann_params["learning_rate"]),
                  loss=loss_fn, metrics=["accuracy"])
    return model

# =============================================================================
# §6  Imbalance handling
# =============================================================================
def apply_sampler(X, y, method: str, cfg: Config):
    if method in ("none", "class_weight", "focal_loss"):
        return X, y
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.combine import SMOTETomek
    if method == "smote":
        return SMOTE(k_neighbors=5, random_state=cfg.seed).fit_resample(X, y)
    if method == "adasyn":
        return ADASYN(random_state=cfg.seed).fit_resample(X, y)
    if method == "smote_tomek":
        return SMOTETomek(random_state=cfg.seed).fit_resample(X, y)
    return X, y

def class_balanced_weights(y: np.ndarray, beta: float = 0.999) -> Dict[int, float]:
    counts = np.bincount(y, minlength=3).astype(float)
    eff = 1.0 - np.power(beta, counts)
    w = (1.0 - beta) / np.clip(eff, 1e-12, None)
    w = w / w.sum() * len(w)
    return {i: float(w[i]) for i in range(len(w))}

# =============================================================================
# §7  Evaluation — now exports per-class recall + precision  (R1.4)
# =============================================================================
def compute_metrics(y_true, y_pred, y_proba, cost: tuple, name: str = "") -> Dict[str, float]:
    m = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    f1s = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    recs = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    precs = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    for ci, cn in enumerate(CLASS_NAMES):
        m[f"f1_{cn}"] = f1s[ci]
        m[f"recall_{cn}"] = recs[ci]        # <-- R1.4: per-class recall, never confused with F1
        m[f"precision_{cn}"] = precs[ci]
        if y_proba is not None:
            yb = (np.asarray(y_true) == ci).astype(int)
            p, r, _ = precision_recall_curve(yb, y_proba[:, ci])
            m[f"prauc_{cn}"] = sk_auc(r, p)
        else:
            m[f"prauc_{cn}"] = np.nan
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fn_cost = ((cm.sum(axis=1) - np.diag(cm)) * np.array(cost)).sum()
    m["cost_per_sample"] = fn_cost / len(y_true)
    return m

# =============================================================================
# §8  Integrated models
# =============================================================================
class StackingHybrid(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimators, meta=None, n_splits=3, random_state=SEED, classes=(0, 1, 2)):
        self.base_estimators = base_estimators
        self.meta = meta or LogisticRegression(max_iter=2000, class_weight="balanced",
                                               random_state=random_state)
        self.n_splits = n_splits; self.random_state = random_state
        self.classes_ = np.array(classes)
    def fit(self, X, y):
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        nc = len(self.classes_)
        oof = np.zeros((len(y), len(self.base_estimators) * nc))
        self.fitted_bases_ = []
        for j, (_, est) in enumerate(self.base_estimators):
            for tr, va in skf.split(X, y):
                mm = clone(est).fit(X[tr], y[tr])
                oof[va, j*nc:(j+1)*nc] = mm.predict_proba(X[va])
            self.fitted_bases_.append(clone(est).fit(X, y))
        self.meta.fit(oof, y); return self
    def _meta_in(self, X):
        nc = len(self.classes_)
        out = np.zeros((X.shape[0], len(self.fitted_bases_) * nc))
        for j, mm in enumerate(self.fitted_bases_):
            out[:, j*nc:(j+1)*nc] = mm.predict_proba(X)
        return out
    def predict_proba(self, X): return self.meta.predict_proba(self._meta_in(X))
    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

class TwoStageCascade(BaseEstimator, ClassifierMixin):
    def __init__(self, stage1, stage2, classes=(0, 1, 2)):
        self.stage1 = stage1; self.stage2 = stage2; self.classes_ = np.array(classes)
    def fit(self, X, y):
        self.stage1_ = clone(self.stage1).fit(X, (y == 0).astype(int))
        mask = (y != 0); yr = np.where(y[mask] == 1, 0, 1)
        self.stage2_ = clone(self.stage2).fit(X[mask], yr); return self
    def predict_proba(self, X):
        pf = self.stage1_.predict_proba(X)[:, 1]; pr = self.stage2_.predict_proba(X)
        out = np.column_stack([pf, (1 - pf) * pr[:, 0], (1 - pf) * pr[:, 1]])
        return out / out.sum(axis=1, keepdims=True)
    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

class CostSensitiveEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, bases, cost=(50., 5., 1.), classes=(0, 1, 2)):
        self.bases = bases; self.cost = np.array(cost, float); self.classes_ = np.array(classes)
    def fit(self, X, y, X_val=None, y_val=None):
        self.fitted_ = [(n, clone(m).fit(X, y)) for n, m in self.bases]
        if X_val is None: X_val, y_val = X, y
        losses = []
        for _, m in self.fitted_:
            cm = confusion_matrix(y_val, m.predict(X_val), labels=[0, 1, 2])
            losses.append(((cm.sum(axis=1) - np.diag(cm)) * self.cost).sum() / len(y_val))
        inv = 1.0 / np.clip(np.array(losses), 1e-6, None)
        self.weights_ = inv / inv.sum(); return self
    def predict_proba(self, X):
        probs = np.stack([m.predict_proba(X) for _, m in self.fitted_], axis=0)
        return np.tensordot(self.weights_, probs, axes=1)
    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

# =============================================================================
# §9  Threshold moving
# =============================================================================
def search_thresholds(y_val, proba_val, cost, grid=None):
    if grid is None:
        grid = np.linspace(-0.3, 0.3, 7)   # coarser-by-default; fast & adequate
    best_off, best_cost = np.zeros(3), np.inf
    ca = np.array(cost)
    for a in grid:
        for b in grid:
            off = np.array([a, b, 0.0])
            pred = np.argmax(proba_val + off, axis=1)
            cm = confusion_matrix(y_val, pred, labels=[0, 1, 2])
            cv = ((cm.sum(axis=1) - np.diag(cm)) * ca).sum() / len(y_val)
            if cv < best_cost:
                best_cost, best_off = cv, off
    return best_off, best_cost

# =============================================================================
# §10  Paired bootstrap (R1.6 / R2.5) — real implementation
# =============================================================================
def paired_bootstrap(y_true, pred_baseline, pred_model, B=1000, seed=SEED):
    """Paired bootstrap of macro-F1 difference (model - baseline) over test resamples.
    Returns mean difference, 95% percentile CI, and the directional proportion
    (fraction of resamples in which the model beats the baseline). NOT a p-value."""
    y_true = np.asarray(y_true); pb = np.asarray(pred_baseline); pm = np.asarray(pred_model)
    rng = np.random.default_rng(seed); n = len(y_true); diffs = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        diffs[i] = (f1_score(y_true[idx], pm[idx], average="macro", zero_division=0)
                    - f1_score(y_true[idx], pb[idx], average="macro", zero_division=0))
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "directional_prop": float((diffs > 0).mean()),
        "n_resamples": int(B),
    }

# =============================================================================
# §11  Vector visualisations (.svg + .pdf)  — all metrics
# =============================================================================
def _savevec(fig, figdir: Path, stem: str):
    figdir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(figdir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)

def plot_confusion(y_true, y_pred, name, figdir: Path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name)
    _savevec(fig, figdir, f"confusion_{name.replace('|','_').replace(' ','')}")

def plot_pr_curves(y_true, y_proba, name, figdir: Path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for ci, cn in enumerate(CLASS_NAMES):
        yb = (np.asarray(y_true) == ci).astype(int)
        p, r, _ = precision_recall_curve(yb, y_proba[:, ci])
        ax.plot(r, p, label=f"{cn} (AUC={sk_auc(r,p):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"PR — {name}")
    ax.legend(fontsize=8)
    _savevec(fig, figdir, f"pr_{name.replace('|','_').replace(' ','')}")

def plot_metric_bars(res: pd.DataFrame, figdir: Path):
    for metric in ["macro_f1", "balanced_accuracy", "cost_per_sample",
                   "recall_Fatal", "recall_Serious", "recall_Slight",
                   "f1_Fatal", "f1_Serious", "f1_Slight"]:
        if metric not in res.columns: continue
        d = res.dropna(subset=[metric]).sort_values(metric,
            ascending=(metric == "cost_per_sample"))
        fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(d))))
        ax.barh(d["model"].astype(str), d[metric], color="#3b6ea5")
        ax.set_xlabel(metric); ax.set_title(f"{metric} by model"); ax.invert_yaxis()
        for y, v in zip(range(len(d)), d[metric]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=7)
        _savevec(fig, figdir, f"bar_{metric}")

def plot_recall_heatmap(res: pd.DataFrame, figdir: Path):
    cols = [f"recall_{c}" for c in CLASS_NAMES]
    if not all(c in res.columns for c in cols): return
    d = res.dropna(subset=cols).set_index("model")[cols]
    fig, ax = plt.subplots(figsize=(5, max(3, 0.32 * len(d))))
    sns.heatmap(d, annot=True, fmt=".2f", cmap="Greens", ax=ax,
                cbar_kws={"label": "recall"})
    ax.set_title("Per-class recall"); ax.set_xticklabels(CLASS_NAMES)
    _savevec(fig, figdir, "heatmap_recall")

# =============================================================================
# §12  Checkpoint helpers
# =============================================================================
def _manifest_path(out: Path) -> Path: return out / "checkpoints" / "manifest.json"

def load_manifest(out: Path) -> Dict[str, Any]:
    p = _manifest_path(out)
    if p.exists():
        return json.loads(p.read_text())
    return {"completed": [], "rows": []}

def save_manifest(out: Path, man: Dict[str, Any]):
    p = _manifest_path(out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=2, default=str))

def dump_environment(out: Path, cfg: Config):
    env = {"python": sys.version, "platform": platform.platform(), "seed": cfg.seed,
           "packages": {}}
    for mod in ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost",
                "lightgbm", "catboost", "matplotlib", "seaborn", "scipy", "tensorflow"]:
        try:
            import importlib.metadata as md
            env["packages"][mod] = md.version(mod)
        except Exception:
            env["packages"][mod] = "not installed"
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    return env

# =============================================================================
# §13  Main driver
# =============================================================================
def run(cfg: Config) -> None:
    set_global_seed(cfg.seed)
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"; ckptdir = out / "checkpoints"; ckptdir.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    dump_environment(out, cfg)

    man = load_manifest(out) if cfg.resume else {"completed": [], "rows": []}
    done = set(man["completed"]); rows: List[Dict[str, Any]] = list(man["rows"])

    # ---- data + preprocess --------------------------------------------------
    df = load_data(cfg)
    y_all = build_target(df)
    keep = y_all.notna()
    df = df.loc[keep].reset_index(drop=True)
    y_all = y_all.loc[keep].astype(int).reset_index(drop=True)

    numeric, categorical, dropped_missing = select_features(df, cfg)
    print(f"[features] numeric={len(numeric)} categorical={len(categorical)} "
          f"dropped_highmiss={len(dropped_missing)}")
    pre = build_preprocessor(numeric, categorical)
    idx_tr, idx_va, idx_te = make_splits(df, y_all, cfg)
    X_raw = df[numeric + categorical]
    y_tr, y_va, y_te = (y_all.iloc[idx_tr].values, y_all.iloc[idx_va].values, y_all.iloc[idx_te].values)
    pre.fit(X_raw.iloc[idx_tr])
    X_tr, X_va, X_te = (pre.transform(X_raw.iloc[idx_tr]),
                        pre.transform(X_raw.iloc[idx_va]),
                        pre.transform(X_raw.iloc[idx_te]))
    feat_names = list(pre.get_feature_names_out())
    json.dump({"numeric": numeric, "categorical": categorical,
               "dropped_high_missing": dropped_missing,
               "encoded_feature_names": feat_names, "n_encoded": len(feat_names),
               "excluded_post_crash_vehicle": sorted(POST_CRASH_VEHICLE_VARS),
               "always_excluded": sorted(ALWAYS_EXCLUDED)},
              open(out / "feature_set.json", "w"), indent=2)
    print(f"[pre] X_tr={X_tr.shape}")

    preds: Dict[str, np.ndarray] = {}   # for bootstrap
    preddir = ckptdir / "preds"; preddir.mkdir(parents=True, exist_ok=True)
    np.save(preddir / "_y_test.npy", y_te)
    if cfg.resume:   # reload any predictions saved on a previous run
        for f in preddir.glob("pred_*.npy"):
            preds[f.stem[len("pred_"):].replace("__", "|")] = np.load(f)
        if preds:
            print(f"[resume] reloaded {len(preds)} prediction arrays for bootstrap")

    def record(metrics, pred):
        metrics_clean = {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                         for k, v in metrics.items()}
        rows.append(metrics_clean)
        preds[metrics["model"]] = pred
        np.save(preddir / f"pred_{metrics['model'].replace('|','__')}.npy", pred)
        man["completed"].append(metrics["model"]); man["rows"] = rows
        save_manifest(out, man)
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)

    # ---- baselines × imbalance grid ----------------------------------------
    models = build_models(cfg)
    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr)
    cw_dict = {i: float(w) for i, w in enumerate(cw)}
    for mname, model in models.items():
        for imb in cfg.imbalance_methods:
            tag = f"{mname}|{imb}"
            if tag in done:
                print(f"[skip] {tag} (checkpoint)"); continue
            print(f"[fit] {tag}"); t0 = time.time()
            try:
                ckpt = ckptdir / f"model_{tag.replace('|','_')}.joblib"
                if cfg.resume and ckpt.exists():
                    m = joblib.load(ckpt)
                else:
                    Xr, yr = apply_sampler(X_tr, y_tr, imb, cfg)
                    m = clone(model)
                    if imb == "class_weight" and hasattr(m, "class_weight"):
                        try: m.set_params(class_weight=cw_dict)
                        except Exception: pass
                    m.fit(Xr, yr)
                    joblib.dump(m, ckpt)
                proba = m.predict_proba(X_te); pred = m.predict(X_te)
                met = compute_metrics(y_te, pred, proba, cfg.cost_matrix, tag)
                met["fit_seconds"] = round(time.time() - t0, 1)
                record(met, pred)
                plot_confusion(y_te, pred, tag, figdir)
                if mname in ("LightGBM", "RandomForest", "CatBoost", "XGBoost"):
                    plot_pr_curves(y_te, proba, tag, figdir)
            except Exception as e:
                print(f"[fit] {tag} FAILED: {e}")
                rows.append({"model": tag, "error": str(e)}); man["rows"] = rows
                save_manifest(out, man)

    # ---- neural network (headline + focal) + width ablation (R1.5) ----------
    if not cfg.quick:
        try:
            import tensorflow as tf
            from tensorflow.keras.utils import to_categorical
            from tensorflow.keras.callbacks import EarlyStopping
            for loss_name in ("cce", "focal"):
                tag = f"ANN|{loss_name}"
                if tag in done:
                    print(f"[skip] {tag} (checkpoint)"); continue
                print(f"[fit] {tag}"); t0 = time.time()
                ann = build_ann(X_tr.shape[1], 3, cfg, loss=loss_name)
                ann.fit(X_tr, to_categorical(y_tr, 3),
                        validation_data=(X_va, to_categorical(y_va, 3)),
                        epochs=cfg.ann_params["epochs"], batch_size=cfg.ann_params["batch_size"],
                        callbacks=[EarlyStopping(patience=cfg.ann_params["patience"],
                                                 restore_best_weights=True)],
                        verbose=0, class_weight=(cw_dict if loss_name == "cce" else None))
                proba = ann.predict(X_te, batch_size=8192, verbose=0)
                pred = np.argmax(proba, axis=1)
                met = compute_metrics(y_te, pred, proba, cfg.cost_matrix, tag)
                met["fit_seconds"] = round(time.time() - t0, 1); record(met, pred)
                ann.save(str(ckptdir / f"model_{tag.replace('|','_')}.keras"))
                plot_confusion(y_te, pred, tag, figdir)
                plot_pr_curves(y_te, proba, tag, figdir)
            # width ablation: single hidden layer, sweep widths (distinct from headline)
            print("[ablation] NN width sweep ...")
            abl = []
            for width in (128, 256, 512, 1024):
                cfg_ab = Config(**{**asdict(cfg),
                                   "ann_params": {**cfg.ann_params, "hidden_units": (width,)}})
                ann = build_ann(X_tr.shape[1], 3, cfg_ab, loss="cce")
                ann.fit(X_tr, to_categorical(y_tr, 3),
                        validation_data=(X_va, to_categorical(y_va, 3)),
                        epochs=15, batch_size=cfg.ann_params["batch_size"],
                        verbose=0, class_weight=cw_dict)
                pred = np.argmax(ann.predict(X_te, batch_size=8192, verbose=0), axis=1)
                m = compute_metrics(y_te, pred, None, cfg.cost_matrix, f"ANN_1layer_w{width}")
                abl.append(m)
            pd.DataFrame(abl).to_csv(out / "ablation.csv", index=False)
            print("[ablation] written -> ablation.csv")
        except Exception as e:
            print(f"[ANN] block skipped/failed: {e}")

    # ---- integrated models --------------------------------------------------
    def base_list(names):
        return [(n, clone(models[n])) for n in names if n in models]
    if "Hybrid|Stacking" not in done:
        print("[hybrid] stacking ..."); t0 = time.time()
        try:
            bases = base_list(["RandomForest", "XGBoost", "LightGBM"]) or base_list(["RandomForest", "LightGBM"])
            stack = StackingHybrid(bases, random_state=cfg.seed).fit(X_tr, y_tr)
            proba = stack.predict_proba(X_te); pred = stack.predict(X_te)
            met = compute_metrics(y_te, pred, proba, cfg.cost_matrix, "Hybrid|Stacking")
            met["fit_seconds"] = round(time.time() - t0, 1); record(met, pred)
            plot_confusion(y_te, pred, "Hybrid|Stacking", figdir)
            plot_pr_curves(y_te, proba, "Hybrid|Stacking", figdir)
        except Exception as e:
            print(f"[hybrid] stacking FAILED: {e}")
    if "Hybrid|Cascade" not in done:
        print("[hybrid] cascade ..."); t0 = time.time()
        try:
            s1 = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                        n_jobs=-1, random_state=cfg.seed)
            casc = TwoStageCascade(s1, clone(models["RandomForest"])).fit(X_tr, y_tr)
            proba = casc.predict_proba(X_te); pred = casc.predict(X_te)
            met = compute_metrics(y_te, pred, proba, cfg.cost_matrix, "Hybrid|Cascade")
            met["fit_seconds"] = round(time.time() - t0, 1); record(met, pred)
            plot_confusion(y_te, pred, "Hybrid|Cascade", figdir)
        except Exception as e:
            print(f"[hybrid] cascade FAILED: {e}")
    if "Hybrid|CostSensitive" not in done:
        print("[hybrid] cost-sensitive ..."); t0 = time.time()
        try:
            bases = base_list(["RandomForest", "XGBoost", "LightGBM", "BalancedRF"])
            cse = CostSensitiveEnsemble(bases, cost=cfg.cost_matrix).fit(X_tr, y_tr, X_va, y_va)
            proba = cse.predict_proba(X_te); pred = cse.predict(X_te)
            met = compute_metrics(y_te, pred, proba, cfg.cost_matrix, "Hybrid|CostSensitive")
            met["fit_seconds"] = round(time.time() - t0, 1); record(met, pred)
            plot_confusion(y_te, pred, "Hybrid|CostSensitive", figdir)
        except Exception as e:
            print(f"[hybrid] cost-sensitive FAILED: {e}")

    # ---- paired bootstrap vs RF baseline (R1.6/R2.5) -----------------------
    print("[bootstrap] paired macro-F1 differences vs RandomForest|none ...")
    base_key = "RandomForest|none" if "RandomForest|none" in preds else (
        "RandomForest|class_weight" if "RandomForest|class_weight" in preds else None)
    boot_rows = []
    if base_key is not None:
        for key in ["Hybrid|Stacking", "Hybrid|Cascade", "Hybrid|CostSensitive",
                    "LightGBM|class_weight", "LightGBM|none"]:
            if key in preds:
                b = paired_bootstrap(y_te, preds[base_key], preds[key],
                                     B=(200 if cfg.quick else cfg.bootstrap_resamples),
                                     seed=cfg.seed)
                b["model"] = key; b["baseline"] = base_key; boot_rows.append(b)
        pd.DataFrame(boot_rows).to_csv(out / "bootstrap.csv", index=False)
        print(pd.DataFrame(boot_rows).to_string(index=False))

    # ---- persist + vector figures of all metrics ---------------------------
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    # recall table (R1.4)
    rec_cols = ["model"] + [f"recall_{c}" for c in CLASS_NAMES] + ["macro_recall"]
    res[[c for c in rec_cols if c in res.columns]].to_csv(out / "recall_table.csv", index=False)
    plot_metric_bars(res, figdir)
    plot_recall_heatmap(res, figdir)
    print(f"[done] {len(res)} rows -> {out/'results.csv'}")
    show = [c for c in ["model", "balanced_accuracy", "macro_f1", "recall_Fatal",
                        "f1_Fatal", "f1_Serious", "f1_Slight", "cost_per_sample"] if c in res.columns]
    print(res[show].to_string(index=False))

    # ---- SOTA context table (non-comparable) -------------------------------
    pd.DataFrame([
        {"work": "Graph NN tabular (US TAP)", "dataset": "US TAP", "macro_f1_reported": 0.51, "note": "context-only"},
        {"work": "Cost-sensitive GBT (AV crash)", "dataset": "AV crash", "macro_f1_reported": 0.55, "note": "context-only"},
        {"work": "Balanced RF + SMOTE (Indian highways)", "dataset": "Indian highways", "macro_f1_reported": 0.47, "note": "context-only"},
        {"work": "RF feature ranking (China NAA)", "dataset": "China NAA", "macro_f1_reported": 0.49, "note": "context-only"},
        {"work": "This work — LightGBM (best single learner)", "dataset": "UK DfT", "macro_f1_reported": "see results.csv", "note": "leakage-safe, same-split"},
        {"work": "This work — stacking integration", "dataset": "UK DfT", "macro_f1_reported": "see results.csv", "note": "leakage-safe, same-split"},
    ]).to_csv(out / "sota_table.csv", index=False)
    print("[sota] context table written (non-comparable)")

# =============================================================================
# §14  CLI
# =============================================================================
def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out-dir", default="./artifacts")
    p.add_argument("--sample", type=int, default=200_000, help="Stratified row sample; 0 = full.")
    p.add_argument("--max-read-rows", type=int, default=0, help="Cap rows read per CSV (low-RAM); 0 = all.")
    p.add_argument("--split", choices=["random", "temporal", "grouped"], default="temporal")
    p.add_argument("--quick", action="store_true", help="Skip CatBoost/HistGB/ANN; small bootstrap.")
    p.add_argument("--smoke", action="store_true",
                   help="Fast plumbing test: few trees, 2 imbalance methods, no threshold grid.")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoints/manifest.")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    cfg = Config(data_dir=a.data_dir, out_dir=a.out_dir,
                 sample_size=(a.sample or None),
                 max_read_rows=(a.max_read_rows or None),
                 split_strategy=a.split, quick=(a.quick or a.smoke),
                 resume=a.resume, seed=a.seed)
    if a.smoke:
        cfg.imbalance_methods = ("none", "class_weight")
        cfg.threshold_search = False
        cfg.bootstrap_resamples = 100
        cfg.rf_params["n_estimators"] = 60
        cfg.rf_params["n_jobs"] = 1          # avoid loky worker crashes in constrained envs
        cfg.lgbm_params["n_estimators"] = 120
        cfg.lgbm_params["n_jobs"] = 1
    return cfg

if __name__ == "__main__":
    run(parse_args())
