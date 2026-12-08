"""Experimentos externos congelados da Etapa 08. A entrada pública exige homologação explícita."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import inference_v1_2 as inference
import stage03
import stage06
import stage07
import stage075_features as features
import stage075_models as models
from stage07 import base, prep

ROOT = prep.ROOT
MANIFEST = ROOT / "configs/stage08_manifest.json"
PLAN = prep.read_json(MANIFEST)
KEY = base.signature(PLAN)
PRIMARY = PLAN["protocol"]["seeds"]["confirmatory_fit_seed"]

COHORT_GROUPS: dict[str, tuple[str, list[str]]] = {
    "OOS_2016Q1_Q4_retrospective": ("OOS", ["2016Q1", "2016Q2", "2016Q3", "2016Q4"]),
    "OOT_2018_all": ("OOT", ["2018Q1", "2018Q2", "2018Q3", "2018Q4"]),
    "OOT_2018Q1_zero_lag_sensitivity": ("OOT", ["2018Q1"]),
    "OOT_2018Q2_Q4_confirmatory": ("OOT", ["2018Q2", "2018Q3", "2018Q4"]),
    "OOU_2019_all": ("OOU", ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]),
    "OOU_2019Q3_Q4_late_regime": ("OOU", ["2019Q3", "2019Q4"]),
}


def verify() -> str:
    for name, expected in PLAN["sources"].items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Fonte divergente: " + name)
    for name, expected in PLAN["stage075_inventory"].items():
        if prep.data.sha256_file(ROOT / name) != expected:
            raise ValueError("Arquivo divergente: " + name)
    return KEY


def prepare(root: Path) -> Path:
    private = root / "stage08_private"
    cache = root / "cache/fm12_v3"
    private.mkdir(parents=True, exist_ok=True)
    for part in prep.CONFIG["years"]:
        stamp = private / (part + "_verified.json")
        paths = [private / group / (part + ".parquet") for group in ("features", "outcomes")]
        parquet = cache / "parquet" / (part + "_core.parquet")
        with FileLock(str(root / (part + ".prepare.lock"))):
            if stamp.exists():
                record = prep.read_json(stamp)
                if record.get("manifest") == KEY and all(
                    path.exists() and prep.data.sha256_file(path) == digest
                    for path, digest in zip(paths, record["outputs"], strict=True)
                ):
                    continue
            if parquet.exists() and prep.data.sha256_file(parquet) == prep.AUDIT[part]["parquet_core"]["parquet_sha256"]:
                x, y = prep.coerce_partition(pd.read_parquet(parquet), part)
                for group, frame in [("features", x), ("outcomes", y)]:
                    prep.write_table(frame, private / group / (part + ".parquet"))
            else:
                prep.prepare_partition(part, cache, private)
            prep.save_json(stamp, dict(manifest=KEY, outputs=[prep.data.sha256_file(path) for path in paths]))
    return private


def extended_metrics(y: Any, probs: Any, train_prior: float, threshold: float, include_curves: bool = True) -> dict[str, Any]:
    """Calcula todas as métricas preditivas e probabilísticas exigidas na Seção 8 da Etapa 08."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(probs, dtype=np.float64)
    res = stage06.extended(y_arr, p_arr, float(train_prior), float(threshold))
    preds = p_arr >= float(threshold)
    res["f1_at_train_threshold"] = float(f1_score(y_arr, preds, zero_division=0))
    res["prevalence"] = float(np.mean(y_arr))
    res["mean_probability"] = float(np.mean(p_arr))
    if not include_curves:
        res.pop("pr", None)
        res.pop("reliability", None)
    return res


def solver_diagnostics(model_obj: Any, family: str, params: dict[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {"family": family}
    if family == "logistic" and hasattr(model_obj, "n_iter_"):
        n_it = int(np.max(np.asarray(model_obj.n_iter_)))
        max_it = int(getattr(model_obj, "max_iter", 1500))
        info.update({
            "solver": str(getattr(model_obj, "solver", "unknown")),
            "max_iter": max_it,
            "n_iter_max": n_it,
            "l1_ratio": float(params.get("l1_ratio", 0.0) or 0.0),
            "C": float(params.get("C", 1.0)),
            "converged": bool(n_it < max_it),
        })
    elif family == "dummy":
        info.update({"solver": "prior_analytical", "converged": True})
    else:
        info.update({"solver": family, "converged": True})
    return info


class Stage075FittedRepresentation:
    """Representação congelada do motor stage075 ajustada uma única vez em TRAIN (paridade exata com stage075_features.matrices)."""

    def __init__(self, rep: dict[str, Any], seed: int) -> None:
        self.rep = dict(rep)
        self.seed = int(seed)

    def fit_transform(self, x_fit: pd.DataFrame, y_fit: pd.Series) -> np.ndarray:
        t0 = perf_counter()
        self.frozen_mode_ = bool(self.rep.get("frozen"))
        if self.frozen_mode_:
            mode = "causal_damped" if self.rep.get("alpha") else "static"
            self.pipe_ = stage07.pipeline(self.rep["frozen"], mode, self.rep.get("alpha", 0.0), self.seed)
            self.pipe_.fit(x_fit)
            out = self.pipe_.transform(x_fit)
            self.fit_feature_seconds_ = perf_counter() - t0
            return out

        f_fit = prep.check_features(x_fit)
        if self.rep.get("derived", False):
            f_fit = features.financial(f_fit)
        num = [k for k in f_fit if k not in prep.CAT]
        self.transformer_ = prep.data.build_preprocessor(num, prep.CAT).fit(f_fit)
        x_tr = self.transformer_.transform(f_fit)
        x_fit_num = x_tr[:, : len(prep.NUM)]
        self.x_fit_num_mean_ = x_fit_num.mean(0)
        self.x_fit_num_std_ = np.maximum(x_fit_num.std(0), 1e-8)

        arm = self.rep.get("arm", "classic")
        self.arm_ = arm
        if arm == "classic":
            self.fit_feature_seconds_ = perf_counter() - t0
            return x_tr.copy()

        n = int(self.rep.get("n", 6))
        sel_method = self.rep.get("selector", "pca")
        if sel_method == "pca":
            from sklearn.decomposition import PCA

            self.proj_estimator_ = PCA(n_components=n, svd_solver="full").fit(x_tr)
            self.proj_cols_ = None
        elif sel_method == "pls":
            from sklearn.cross_decomposition import PLSRegression

            self.proj_estimator_ = PLSRegression(n_components=n, scale=False).fit(x_tr, y_fit.to_numpy())
            for score_attr in ("x_scores_", "y_scores_"):
                if hasattr(self.proj_estimator_, score_attr):
                    delattr(self.proj_estimator_, score_attr)
            self.proj_cols_ = None
        else:
            proj_fn = features.selection(x_tr, y_fit, sel_method, n, self.seed)
            self.proj_estimator_ = None
            self.proj_cols_ = np.argmax(proj_fn(np.eye(x_tr.shape[1], dtype=np.float64)), axis=0).astype(int)
        z_fit = self._project(x_tr)
        self.z_fit_mean_ = z_fit.mean(0)
        self.z_fit_std_ = np.maximum(z_fit.std(0), 1e-8)
        self.sc_z_ = StandardScaler().fit(z_fit)
        zval_fit = self.sc_z_.transform(z_fit)
        angles_fit = 2.0 * np.arctan(zval_fit / self.rep.get("scale", 1.0))
        mapped_fit = self._map_angles(angles_fit, zval_fit)
        self.sc_out_ = StandardScaler().fit(mapped_fit)
        v_fit = self.sc_out_.transform(mapped_fit)
        out = v_fit if arm in ("isolated", "selected") else np.column_stack([x_tr, v_fit])
        self.fit_feature_seconds_ = perf_counter() - t0
        return out

    def _project(self, x_mat: np.ndarray) -> np.ndarray:
        if self.proj_estimator_ is not None:
            return self.proj_estimator_.transform(x_mat)
        return x_mat[:, self.proj_cols_]

    def _shifted_from_moments(self, mu: np.ndarray, sd: np.ndarray, hm: np.ndarray, hs: np.ndarray, values: np.ndarray) -> np.ndarray:
        alpha = self.rep.get("alpha", 0.0)
        if self.rep.get("full", False):
            center, scale = hm, hs
        else:
            limit = self.rep.get("clip", 1.5)
            ratio = self.rep.get("ratio", 1.5)
            center = mu + alpha * sd * np.clip((hm - mu) / sd, -limit, limit)
            scale = sd if self.rep.get("mean_only", False) else sd * np.exp(alpha * np.clip(np.log(hs / sd), -np.log(ratio), np.log(ratio)))
        return (values - center) / scale

    def _map_angles(self, angles: np.ndarray, zval: np.ndarray) -> np.ndarray:
        if self.arm_ == "selected":
            return zval
        if self.arm_ == "trig":
            return np.column_stack([np.sin(angles), np.cos(angles[:, :-1]) * np.cos(angles[:, 1:])])
        return features.quantum(angles, dict(self.rep, entangle=self.arm_ != "product"))

    def transform(self, frame: pd.DataFrame, hist: pd.DataFrame | None = None) -> tuple[np.ndarray, float]:
        t0 = perf_counter()
        if self.frozen_mode_:
            active = deepcopy(self.pipe_)
            if self.rep.get("alpha") and hist is not None:
                prep.frozen.set_adaptation_history(active, hist)
            out = active.transform(frame)
            return out, perf_counter() - t0

        f_eval = prep.check_features(frame)
        f_hist = prep.check_features(hist) if hist is not None else None
        if self.rep.get("derived", False):
            f_eval = features.financial(f_eval)
            if f_hist is not None:
                f_hist = features.financial(f_hist)
        x_eval = self.transformer_.transform(f_eval)
        x_hist_tr = self.transformer_.transform(f_hist) if f_hist is not None else None
        width = len(prep.NUM)
        if x_hist_tr is not None:
            hm_num = x_hist_tr[:, :width].mean(0)
            hs_num = np.maximum(x_hist_tr[:, :width].std(0), 1e-8)
        else:
            hm_num, hs_num = self.x_fit_num_mean_, self.x_fit_num_std_
        out_eval = x_eval.copy()
        if self.rep.get("branch", "both") != "angular":
            out_eval[:, :width] = (
                self._shifted_from_moments(self.x_fit_num_mean_, self.x_fit_num_std_, hm_num, hs_num, x_eval[:, :width])
                * self.x_fit_num_std_
                + self.x_fit_num_mean_
            )
        if self.arm_ == "classic":
            return out_eval, perf_counter() - t0

        z_eval = self._project(x_eval)
        if x_hist_tr is not None:
            z_hist = self._project(x_hist_tr)
            hm_z, hs_z = z_hist.mean(0), np.maximum(z_hist.std(0), 1e-8)
        else:
            hm_z, hs_z = self.z_fit_mean_, self.z_fit_std_
        if self.rep.get("branch", "both") != "linear":
            zval_eval = self._shifted_from_moments(self.z_fit_mean_, self.z_fit_std_, hm_z, hs_z, z_eval)
        else:
            zval_eval = self.sc_z_.transform(z_eval)
        angles_eval = 2.0 * np.arctan(zval_eval / self.rep.get("scale", 1.0))
        mapped_eval = self._map_angles(angles_eval, zval_eval)
        v_eval = self.sc_out_.transform(mapped_eval)
        final_eval = v_eval if self.arm_ in ("isolated", "selected") else np.column_stack([out_eval, v_eval])
        return final_eval, perf_counter() - t0


def build_fitted_estimator(spec: dict[str, Any], x: pd.DataFrame, y: pd.Series, seed: int) -> dict[str, Any]:
    """Ajusta estimador apenas no conjunto TRAIN fornecido; retorna objeto serializável com tempos e convergência."""
    if spec.get("enrichment"):
        rate = float(spec["enrichment"])
        ids = y[y == 1].index
        neg = y[y == 0].sample(
            n=min(int(len(ids) * (1.0 - rate) / rate), int((y == 0).sum())),
            random_state=seed,
        ).index
        keys = x.index[x.index.isin(ids.union(neg))]
        natural_prior, sample_prior = float(y.mean()), float(y.loc[keys].mean())
        plain = {k: v for k, v in spec.items() if k != "enrichment"}
        inner = build_fitted_estimator(plain, x.loc[keys], y.loc[keys], seed)
        return {
            "kind": "enriched",
            "inner": inner,
            "sample_prior": sample_prior,
            "natural_prior": natural_prior,
            "feature_extraction_seconds": inner["feature_extraction_seconds"],
            "fit_seconds": inner["fit_seconds"],
            "solver_convergence": inner["solver_convergence"],
        }

    if spec.get("engine") == "stage075":
        rep_obj = Stage075FittedRepresentation(spec["config"]["rep"], seed)
        train_mat = rep_obj.fit_transform(x, y)
        t_fit = perf_counter()
        predict_fn = models.learner(spec["config"]["model"], train_mat, y.to_numpy(), seed, spec["device"])
        fit_s = perf_counter() - t_fit
        fam = spec["config"]["model"]["family"]
        underlying_model = None
        for cell in getattr(predict_fn, "__closure__", None) or ():
            obj = cell.cell_contents
            if hasattr(obj, "predict_proba"):
                underlying_model = obj
                break
        return {
            "kind": "stage075",
            "rep_obj": rep_obj,
            "model": underlying_model,
            "predict_fn": None if underlying_model is not None else predict_fn,
            "feature_extraction_seconds": float(rep_obj.fit_feature_seconds_),
            "fit_seconds": float(fit_s),
            "solver_convergence": (
                solver_diagnostics(underlying_model, "logistic", spec["config"]["model"])
                if fam == "logistic" and underlying_model is not None
                else {"family": fam, "solver": fam, "converged": True}
            ),
        }

    t_feat = perf_counter()
    pipe = prep.frozen.build_factorial_feature_pipeline(
        prep.NUM,
        prep.CAT,
        representation=spec["rep"],
        adaptation=spec["mode"],
        alpha=spec["alpha"],
        n_qubits=spec.get("n_qubits", 6),
        seed=seed,
        adapt_linear_branch=spec.get("linear", True),
        adapt_nonlinear_branch=spec.get("angular", True),
        force_numpy=True,
    )
    train_mat = pipe.fit(x).transform(x)
    feat_s = perf_counter() - t_feat

    t_fit = perf_counter()
    model = base.fit(spec["family"], spec["params"], seed, spec["device"], train_mat, y.to_numpy())
    fit_s = perf_counter() - t_fit
    return {
        "kind": "frozen",
        "spec": dict(spec),
        "pipe": pipe,
        "model": model,
        "feature_extraction_seconds": float(feat_s),
        "fit_seconds": float(fit_s),
        "solver_convergence": solver_diagnostics(model, spec["family"], spec["params"]),
    }


def score_fitted_estimator(
    est: dict[str, Any],
    frame: pd.DataFrame,
    hist: pd.DataFrame | None = None,
    with_diagnostics: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pontua um lote externo com medição de tempo de extração, inferência e diagnósticos de adaptação."""
    if est["kind"] == "enriched":
        raw_inner, diag = score_fitted_estimator(est["inner"], frame, hist, with_diagnostics=with_diagnostics)
        adj = stage03.adjust_probabilities_for_prior(raw_inner, est["sample_prior"], est["natural_prior"])
        return adj, diag

    if est["kind"] == "stage075":
        mat, feat_s = est["rep_obj"].transform(frame, hist)
        t_inf = perf_counter()
        if est.get("model") is not None:
            probs = np.asarray(est["model"].predict_proba(mat)[:, 1], dtype=np.float64)
        else:
            probs = np.asarray(est["predict_fn"](mat), dtype=np.float64)
        inf_s = perf_counter() - t_inf
        return probs, {"feature_extraction_seconds": float(feat_s), "inference_seconds": float(inf_s)}

    pipe = est["pipe"]
    spec = est["spec"]
    t_feat = perf_counter()
    active = pipe
    if spec["mode"] in prep.frozen.NONSTATIC_HISTORY_MODES:
        active = deepcopy(pipe)
        if hist is not None:
            prep.frozen.set_adaptation_history(active, hist)
    elif spec["mode"] == "transductive_batch":
        active = deepcopy(pipe)
    mat = active.transform(frame)
    feat_s = perf_counter() - t_feat

    t_inf = perf_counter()
    probs = est["model"].predict_proba(mat)[:, 1]
    inf_s = perf_counter() - t_inf

    diag: dict[str, Any] = {
        "feature_extraction_seconds": float(feat_s),
        "inference_seconds": float(inf_s),
    }
    if with_diagnostics:
        diag["effective_moments"] = stage07.effective_parameters(active, frame)
        prep_arr = active["prep"].transform(frame)
        for sub_est in prep.frozen._iter_estimators(active):
            if isinstance(sub_est, stage03.AdaptiveAngularEncoder):
                diag["angular_saturation"] = sub_est.diagnose_saturation(prep_arr)
        if spec["mode"] != "static":
            static_pipe = deepcopy(pipe)
            for sub_est in prep.frozen._iter_estimators(static_pipe):
                if isinstance(sub_est, (prep.frozen.AdaptiveLinearStandardizer, stage03.AdaptiveAngularEncoder)):
                    sub_est.mode = "static"
            p_static = est["model"].predict_proba(static_pipe.transform(frame))[:, 1]
            diag["mean_abs_probability_change_vs_static"] = float(np.mean(np.abs(probs - p_static)))
        else:
            diag["mean_abs_probability_change_vs_static"] = 0.0
    return probs, diag


def requires_history(est: dict[str, Any]) -> bool:
    """Indica se o estimador ajustado consome covariáveis históricas na pontuação externa.

    Modelos estáticos (e o modo transdutivo E3, que usa apenas o próprio lote) produzem
    probabilidades idênticas com ou sem histórico; portanto não devem carregar partições
    anteriores (p.ex. OOT 2018Q4 ao pontuar OOU 2019Q1 em 08.05).
    """
    kind = est["kind"]
    if kind == "enriched":
        return requires_history(est["inner"])
    if kind == "stage075":
        rep = est["rep_obj"].rep
        if rep.get("frozen"):
            return bool(rep.get("alpha"))
        return bool(rep.get("full")) or bool(rep.get("alpha"))
    return est["spec"]["mode"] in prep.frozen.NONSTATIC_HISTORY_MODES


PRIVATE_ROW_LIMIT = 1000
LOANREF_PATTERN = re.compile(r"^F\d{2}Q[1-4]\d+$")


def assert_no_private_rows(
    obj: Any,
    max_rows: int = PRIVATE_ROW_LIMIT,
    forbidden_ids: set[str] | frozenset[str] | None = None,
) -> int:
    """Percorre o artefato exportado e rejeita objetos pandas, identificadores Loanref de contratos
    e matrizes/sequências com número de linhas compatível com dados individuais de TRAIN."""
    seen: set[int] = set()
    count = 0

    def check_str(s: str, path: str) -> None:
        if LOANREF_PATTERN.match(s) or (forbidden_ids is not None and s in forbidden_ids):
            raise ValueError(f"Identificador individual de contrato detectado no artefato exportado: {path}")

    def walk(o: Any, path: str, depth: int) -> None:
        nonlocal count
        if depth > 18 or o is None or isinstance(o, (bytes, bool, int, float, np.generic)):
            return
        if isinstance(o, str):
            check_str(o, path)
            return
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, (pd.DataFrame, pd.Series, pd.Index)):
            raise ValueError(f"Objeto pandas com linhas/identificadores no artefato exportado: {path}")
        if isinstance(o, np.ndarray):
            count += 1
            if o.ndim >= 1 and o.shape[0] >= max_rows:
                raise ValueError(f"Matriz com {o.shape[0]} linhas no artefato exportado: {path}")
            if o.dtype.kind in ("U", "S", "O"):
                for i, v in enumerate(o.ravel()[:max_rows]):
                    if isinstance(v, bytes):
                        try:
                            check_str(v.decode("utf-8"), f"{path}[{i}]")
                        except UnicodeDecodeError:
                            pass
                    else:
                        walk(v, f"{path}[{i}]", depth + 1)
            return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str):
                    check_str(k, f"{path}.<key>")
                walk(v, f"{path}.{k}", depth + 1)
            return
        if isinstance(o, (list, tuple, set, frozenset)):
            if len(o) >= max_rows:
                raise ValueError(f"Sequência com {len(o)} elementos no artefato exportado: {path}")
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]", depth + 1)
            return
        state = getattr(o, "__dict__", None)
        if isinstance(state, dict):
            for k, v in state.items():
                walk(v, f"{path}.{k}", depth + 1)

    walk(obj, "artifact", 0)
    return count


def predictor(spec: dict[str, Any], x: pd.DataFrame, y: pd.Series, seed: int):
    """Compatibilidade funcional direta: ajusta apenas no TRAIN fornecido e retorna função (frame, hist) -> probs."""
    fitted = build_fitted_estimator(spec, x, y, seed)
    return lambda frame, hist: score_fitted_estimator(fitted, frame, hist, with_diagnostics=False)[0]


def history(private: Path, part: str, quarter: str, train: pd.DataFrame) -> pd.DataFrame | None:
    source = prep.history_source(part, quarter)
    if source is None:
        return None
    if source[0] == "TRAIN":
        q = prep.data.extract_quarters(train.index.to_series())
        return train.loc[q.eq(source[1])]
    return prep.select_rows(private, source[0], [source[1]])


def train_model_artifact(private: Path, spec: dict[str, Any], seed: int, size: Any) -> dict[str, Any]:
    """Executa o treinamento completo em TRAIN (OOF 3 folds + calibração independente 2016Q4 + ajuste final)."""
    with prep.data.meter() as train_cost:
        x, y = prep.train_fold(private, "final", None if size == "full" else (size, seed))
        oof = np.empty(len(y), dtype=np.float64)
        oof_feat_s = 0.0
        oof_fit_s = 0.0
        for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
            fold_est = build_fitted_estimator(spec, x.iloc[a], y.iloc[a], seed)
            oof_feat_s += fold_est["feature_extraction_seconds"]
            oof_fit_s += fold_est["fit_seconds"]
            p_fold, f_diag = score_fitted_estimator(fold_est, x.iloc[b], None, with_diagnostics=False)
            oof_feat_s += f_diag["feature_extraction_seconds"]
            oof[b] = p_fold

        # Coorte interna de calibração das Etapas 05-07 (base ajustada em 2016Q1-Q3, nunca in-sample em Q4).
        q = prep.data.extract_quarters(x.index.to_series())
        dev = q.ne("2016Q4")
        buckets = base.buckets(x.index)
        lo, width, _ = base.CFG["q4_percent"]
        cal = ~dev & (buckets >= lo) & (buckets < lo + width)
        cal_est = build_fitted_estimator(spec, x.loc[dev], y.loc[dev], seed)
        cal_p, cal_diag = score_fitted_estimator(cal_est, x.loc[cal], x.loc[q.eq("2016Q3")], with_diagnostics=False)
        sigmoid = LogisticRegression(C=1e6, max_iter=1000).fit(base.logits(cal_p), y.loc[cal].to_numpy())

        def adjust(p: np.ndarray) -> np.ndarray:
            return sigmoid.predict_proba(base.logits(p))[:, 1]

        thresholds = {k: stage06.f1_threshold(y, p) for k, p in [("raw", oof), ("sigmoid", adjust(oof))]}
        final_est = build_fitted_estimator(spec, x, y, seed)

    train_prior = float(y.mean())
    train_num_ref = x[prep.NUM].copy()
    train_q4_hist = x.loc[q.eq("2016Q4")].copy()
    train_summary = {
        "n_train": int(len(y)),
        "positives_train": int(y.sum()),
        "train_prior": train_prior,
        "thresholds": thresholds,
        "oof_metrics": {
            "raw": extended_metrics(y, oof, train_prior, thresholds["raw"], include_curves=False),
            "sigmoid": extended_metrics(y, adjust(oof), train_prior, thresholds["sigmoid"], include_curves=False),
        },
        "solver_convergence": final_est["solver_convergence"],
        "timings": {
            "final_feature_extraction_seconds": round(final_est["feature_extraction_seconds"], 6),
            "final_fit_seconds": round(final_est["fit_seconds"], 6),
            "oof_and_calibration_feature_seconds": round(
                oof_feat_s + cal_est["feature_extraction_seconds"] + cal_diag["feature_extraction_seconds"], 6
            ),
            "oof_and_calibration_fit_seconds": round(oof_fit_s + cal_est["fit_seconds"], 6),
            "total_train_wall_seconds": train_cost["segundos"],
            "train_peak_rss_mib": train_cost["rss_pico_mib"],
        },
    }
    return {
        "final_est": final_est,
        "sigmoid": sigmoid,
        "thresholds": thresholds,
        "train_prior": train_prior,
        "train_num_ref": train_num_ref,
        "train_q4_hist": train_q4_hist,
        "train_summary": train_summary,
    }


def score_external_partitions(
    private: Path,
    trained: dict[str, Any],
    parts: list[str] | tuple[str, ...] = ("OOS", "OOT", "OOU"),
    with_adaptation_diagnostics: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, float]]:
    """Avalia um modelo já ajustado em TRAIN sobre as partições solicitadas, por trimestre e por coorte."""
    sigmoid = trained["sigmoid"]
    thresholds = trained["thresholds"]
    train_prior = trained["train_prior"]
    train_num_ref = trained["train_num_ref"]
    train_q4_hist = trained["train_q4_hist"]
    final_est = trained["final_est"]

    def adjust(p: np.ndarray) -> np.ndarray:
        return sigmoid.predict_proba(base.logits(p))[:, 1]

    frames: list[pd.DataFrame] = []
    quarter_summary: dict[str, Any] = {}
    targets_by_part_q: dict[tuple[str, str], pd.Series] = {}
    ext_feat_s = 0.0
    ext_inf_s = 0.0
    needs_history = requires_history(final_est)

    for part in parts:
        if part == "TRAIN":
            continue
        year = prep.CONFIG["years"][part]
        for i in range(1, 5):
            quarter = f"{year}Q{i}"
            frame = prep.select_rows(private, part, [quarter])
            src = prep.history_source(part, quarter) if needs_history else None
            if src is None:
                hist_df = None
            elif src == ("TRAIN", "2016Q4"):
                hist_df = train_q4_hist
            else:
                hist_df = prep.select_rows(private, src[0], [src[1]])

            raw, q_diag = score_fitted_estimator(
                final_est, frame, hist_df, with_diagnostics=with_adaptation_diagnostics
            )
            ext_feat_s += q_diag["feature_extraction_seconds"]
            ext_inf_s += q_diag["inference_seconds"]
            dest = pd.DataFrame(
                {"part": part, "quarter": quarter, "raw": raw, "sigmoid": adjust(raw)},
                index=frame.index,
            )
            if not dest[["raw", "sigmoid"]].apply(lambda col: col.between(0, 1).all()).all():
                raise ValueError("Probabilidade inválida")
            frames.append(dest)
            target = prep._aligned_labels(private, part, frame.index)
            targets_by_part_q[(part, quarter)] = target
            scores: dict[str, Any] = {
                k: extended_metrics(target, dest[k], train_prior, thresholds[k], include_curves=True)
                for k in thresholds
            }
            scores["shift"] = stage03.compute_distribution_shift_indicators(train_num_ref, frame[prep.NUM])
            scores["timings"] = {
                "feature_extraction_seconds": round(q_diag["feature_extraction_seconds"], 6),
                "inference_seconds": round(q_diag["inference_seconds"], 6),
            }
            for opt_key in ("angular_saturation", "effective_moments", "mean_abs_probability_change_vs_static"):
                if opt_key in q_diag:
                    scores[opt_key] = q_diag[opt_key]
            quarter_summary[part + "_" + quarter] = scores

    all_preds = pd.concat(frames) if frames else pd.DataFrame(columns=["part", "quarter", "raw", "sigmoid"])
    cohort_summary: dict[str, Any] = {}
    for cohort_label, (c_part, c_quarters) in COHORT_GROUPS.items():
        if c_part not in parts:
            continue
        sub = all_preds.loc[all_preds["part"].eq(c_part) & all_preds["quarter"].isin(c_quarters)]
        if sub.empty:
            continue
        y_coh = pd.concat([targets_by_part_q[(c_part, q)] for q in c_quarters]).loc[sub.index]
        cohort_summary[cohort_label] = {
            k: extended_metrics(y_coh, sub[k], train_prior, thresholds[k], include_curves=True)
            for k in thresholds
        }

    eval_timings = {
        "external_feature_extraction_seconds": round(ext_feat_s, 6),
        "external_inference_seconds": round(ext_inf_s, 6),
    }
    return all_preds, quarter_summary, cohort_summary, eval_timings


def fit_run(private: Path, spec: dict[str, Any], seed: int, size: Any):
    trained = train_model_artifact(private, spec, seed, size)
    preds, quarter_summary, cohort_summary, eval_timings = score_external_partitions(
        private, trained, parts=("OOS", "OOT", "OOU"), with_adaptation_diagnostics=True
    )
    fit_run.last_details = {
        "cohorts": cohort_summary,
        "train": trained["train_summary"],
        "eval_timings": eval_timings,
    }
    return preds, quarter_summary


fit_run.last_details = {}  # type: ignore[attr-defined]


def directory(root: Path) -> Path:
    return root / "results" / "stage08" / KEY


def trained_artifact_path(root: Path, name: str, size: Any, seed: int) -> Path:
    return directory(root) / "_trained_models" / name / f"{size}_{seed}.joblib"


def _strip_qmap_closures(est: dict[str, Any]) -> dict[str, Any]:
    out = dict(est)
    if out["kind"] == "enriched":
        out["inner"] = _strip_qmap_closures(out["inner"])
    elif out["kind"] == "frozen":
        pipe_copy = deepcopy(out["pipe"])
        for sub in prep.frozen._iter_estimators(pipe_copy):
            if isinstance(sub, stage03.QuantumFeatureMapTransformer) and hasattr(sub, "qmap_"):
                delattr(sub, "qmap_")
        out["pipe"] = pipe_copy
    elif out["kind"] == "stage075" and hasattr(out["rep_obj"], "pipe_"):
        rep_copy = deepcopy(out["rep_obj"])
        for sub in prep.frozen._iter_estimators(rep_copy.pipe_):
            if isinstance(sub, stage03.QuantumFeatureMapTransformer) and hasattr(sub, "qmap_"):
                delattr(sub, "qmap_")
        out["rep_obj"] = rep_copy
    return out


def _restore_qmap_closures(est: dict[str, Any]) -> dict[str, Any]:
    if est["kind"] == "enriched":
        est["inner"] = _restore_qmap_closures(est["inner"])
    elif est["kind"] == "frozen":
        for sub in prep.frozen._iter_estimators(est["pipe"]):
            if isinstance(sub, stage03.QuantumFeatureMapTransformer) and not hasattr(sub, "qmap_"):
                sub.fit(None)
    elif est["kind"] == "stage075" and hasattr(est["rep_obj"], "pipe_"):
        for sub in prep.frozen._iter_estimators(est["rep_obj"].pipe_):
            if isinstance(sub, stage03.QuantumFeatureMapTransformer) and not hasattr(sub, "qmap_"):
                sub.fit(None)
    return est


def slim_trained_artifact(trained: dict[str, Any]) -> dict[str, Any]:
    """Remove qualquer linha individual de TRAIN e closures locais antes de serializar."""
    out = {k: v for k, v in trained.items() if k not in ("train_num_ref", "train_q4_hist")}
    out["final_est"] = _strip_qmap_closures(out["final_est"])
    return out


def hydrate_trained_artifact(slim: dict[str, Any], private: Path, size: Any, seed: int) -> dict[str, Any]:
    """Reconstrói closures de circuito e referências de TRAIN a partir do cache privado local."""
    out = dict(slim)
    out["final_est"] = _restore_qmap_closures(out["final_est"])
    if "train_num_ref" in out and "train_q4_hist" in out:
        return out
    x, _ = prep.train_fold(private, "final", None if size == "full" else (size, seed))
    q = prep.data.extract_quarters(x.index.to_series())
    out["train_num_ref"] = x[prep.NUM].copy()
    out["train_q4_hist"] = x.loc[q.eq("2016Q4")].copy()
    return out


def ensure_trained_artifact(root: Path, private: Path, name: str, size: Any, seed: int) -> dict[str, Any]:
    path = trained_artifact_path(root, name, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = path.with_suffix(".json")
    with FileLock(str(path.with_suffix(".lock"))):
        if path.exists() and meta_path.exists():
            meta = prep.read_json(meta_path)
            if meta.get("manifest") == KEY and meta.get("joblib_sha256") == prep.data.sha256_file(path):
                loaded_slim = joblib.load(path)
                n_tr_meta = int(meta.get("train_summary", {}).get("n_train", PRIVATE_ROW_LIMIT))
                assert_no_private_rows(loaded_slim, max_rows=min(PRIVATE_ROW_LIMIT, max(128, n_tr_meta)))
                return hydrate_trained_artifact(loaded_slim, private, size, seed)
        trained = train_model_artifact(private, PLAN["models"][name], seed, size)
        forbidden_ids = frozenset(trained["train_num_ref"].index.astype(str))
        row_limit = min(PRIVATE_ROW_LIMIT, max(128, int(trained["train_summary"]["n_train"])))
        slim = slim_trained_artifact(trained)
        assert_no_private_rows(slim, max_rows=row_limit, forbidden_ids=forbidden_ids)
        tmp = path.with_suffix(".tmp")
        joblib.dump(slim, tmp, compress=3)
        os.replace(tmp, path)
        prep.save_json(
            meta_path,
            {
                "manifest": KEY,
                "model": name,
                "size": size,
                "seed": seed,
                "joblib_sha256": prep.data.sha256_file(path),
                "train_summary": trained["train_summary"],
            },
        )
        return trained


def unit(root: Path, name: str, seed: int, size: Any) -> None:
    folder = directory(root) / name / f"{size}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.parquet"
    with FileLock(str(folder / "run.lock")):
        done = folder / "metrics.json"
        if done.exists() and path.exists() and prep.read_json(done)["prediction_sha256"] == prep.data.sha256_file(path):
            return
        private = prepare(root)
        with prep.data.meter() as cost:
            trained = ensure_trained_artifact(root, private, name, size, seed)
            frame, scores, cohorts, eval_timings = score_external_partitions(
                private, trained, parts=("OOS", "OOT", "OOU"), with_adaptation_diagnostics=True
            )
        prep.write_table(frame, path)
        prep.save_json(
            done,
            dict(
                model=name,
                seed=seed,
                size=size,
                manifest=KEY,
                metrics=scores,
                cohorts=cohorts,
                train=trained["train_summary"],
                eval_timings=eval_timings,
                prediction_sha256=prep.data.sha256_file(path),
                cost=cost,
                environment=base.environment(folder),
                engine_manifest=KEY,
                quantum_resources=PLAN["models"][name].get("quantum_resources", {}),
            ),
        )


def archive(root: Path, name: str, items: dict[str, Any]) -> Path:
    folder = directory(root)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"QuantumCredit_08_{name}.zip"
    raw = {k: (v if isinstance(v, (bytes, bytearray)) else base.packed(v)) for k, v in items.items()}
    raw["manifest.json"] = base.packed({k: base.digest(bytes(v)) for k, v in raw.items()})
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED) as z:
            for k, b in raw.items():
                z.writestr(k, bytes(b))
        os.replace(pending, dest)
    finally:
        pending.unlink(missing_ok=True)
    return dest


def main(name: str, root: Path, authorized: bool = False) -> Path:
    if not authorized:
        raise PermissionError("Aguardar homologação final da conversa principal.")
    verify()
    root.mkdir(parents=True, exist_ok=True)
    if name not in PLAN["analysis"] and name not in PLAN["schedules"]:
        raise ValueError("Experimento fora do manifesto")
    if name in PLAN["analysis"]:
        from stage08_analysis import analyze

        return archive(root, name, {"report.json": analyze(root, name)})
    spec = PLAN["schedules"][name]
    items = {}
    for size, seed in spec:
        unit(root, name, seed, size)
        key = f"{size}_{seed}"
        items[key + ".json"] = prep.read_json(directory(root) / name / key / "metrics.json")
    return archive(root, name, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("root", type=Path)
    parser.add_argument("--homologada", action="store_true")
    args = parser.parse_args()
    print(main(args.name, args.root, args.homologada))
