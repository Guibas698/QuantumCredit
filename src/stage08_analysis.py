"""Inferência confirmatória/secundária, bootstrap pré-ordenado e sensibilidade a ruído quântico (Etapa 08)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import stage03
import stage08 as stage
from stage08 import base, inference, prep

PRIMARY_Q = ["2018Q2", "2018Q3", "2018Q4"]


class PresortedScorer:
    """Avaliador O(N) exato de Average Precision e Brier Score para réplicas de bootstrap pareado.

    Pré-ordena as probabilidades de cada modelo uma única vez antes das B=2.000 réplicas, eliminando
    O(N log N) ordenações dentro do laço e reproduzindo `sklearn.metrics.average_precision_score` e
    `sklearn.metrics.brier_score_loss` até a precisão de máquina (~1e-16), inclusive com empates.
    """

    def __init__(self, y_true: np.ndarray, probs: np.ndarray) -> None:
        self.y = np.asarray(y_true, dtype=np.float64)
        self.p = np.asarray(probs, dtype=np.float64)
        self.sq_err = (self.p - self.y) ** 2
        self.order = np.argsort(-self.p, kind="mergesort")
        p_s = self.p[self.order]
        self.y_s = self.y[self.order]
        self.group_ends = np.r_[np.flatnonzero(np.diff(p_s) != 0.0), len(p_s) - 1]

    def score_counts(self, counts: np.ndarray, total_n: int) -> dict[str, float]:
        brier = float(np.dot(counts, self.sq_err) / total_n)
        w = counts[self.order]
        cum_w = np.cumsum(w, dtype=np.float64)[self.group_ends]
        cum_tp = np.cumsum(w * self.y_s, dtype=np.float64)[self.group_ends]
        prev_w = np.r_[0.0, cum_w[:-1]]
        keep = cum_w > prev_w
        cw = cum_w[keep]
        ctp = cum_tp[keep]
        total_pos = ctp[-1] if len(ctp) else 0.0
        if total_pos <= 0.0:
            ap = 0.0
        else:
            prec = ctp / cw
            rec_diff = np.diff(np.r_[0.0, ctp]) / total_pos
            ap = float(np.dot(rec_diff, prec))
        return {"average_precision": ap, "brier_score": brier}


def fast_paired_bootstrap_contrasts(
    y_true: np.ndarray | pd.Series,
    probs: Mapping[str, np.ndarray | pd.Series],
    contrasts: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str] = prep.frozen.CO_PRIMARY_METRICS,
    strata: np.ndarray | pd.Series | None = None,
    n_boot: int = 2000,
    seed: int = 202699,
) -> list[dict[str, Any]]:
    """Versão acelerada e matematicamente idêntica a `stage03_frozen_protocol.paired_bootstrap_contrasts`."""
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    models = sorted({m for w in contrasts.values() for m in w})
    missing = [m for m in models if m not in probs]
    if missing:
        raise KeyError(f"Probabilidades ausentes para: {missing}")

    use_fast = set(metrics).issubset({"average_precision", "brier_score"})
    if not use_fast:
        return prep.frozen.paired_bootstrap_contrasts(y, probs, contrasts, metrics=metrics, strata=strata, n_boot=n_boot, seed=seed)

    p_arr = {m: np.asarray(probs[m], dtype=np.float64) for m in models}
    scorers = {m: PresortedScorer(y, p_arr[m]) for m in models}

    keys = y.astype(str) if strata is None else np.array([f"{s}|{yi}" for s, yi in zip(strata, y)])
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    rng = np.random.default_rng(seed)

    ones = np.ones(n, dtype=np.int64)
    obs_by_model = {m: scorers[m].score_counts(ones, n) for m in models}
    obs_vals = {met: {m: obs_by_model[m][met] for m in models} for met in metrics}

    boot = {(c, met): np.empty(n_boot, dtype=np.float64) for c in contrasts for met in metrics}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        counts = np.bincount(idx, minlength=n)
        rep_by_model = {m: scorers[m].score_counts(counts, n) for m in models}
        for met in metrics:
            vals = {m: rep_by_model[m][met] for m in models}
            for c, w in contrasts.items():
                boot[(c, met)][b] = prep.frozen.oriented_contrast(vals, w, met)

    out: list[dict[str, Any]] = []
    for c, w in contrasts.items():
        for met in metrics:
            t_obs = prep.frozen.oriented_contrast(obs_vals[met], w, met)
            tb = boot[(c, met)]
            p_val = (1.0 + float(np.sum(np.abs(tb - t_obs) >= abs(t_obs)))) / (n_boot + 1.0)
            out.append({
                "contraste": c,
                "pesos": dict(w),
                "metrica": met,
                "orientacao": "positivo = melhoria (" + ("maior é melhor" if prep.frozen.METRIC_DIRECTION[met] == "max" else "menor é melhor") + ")",
                "estimativa": t_obs,
                "ic95": [float(np.quantile(tb, 0.025)), float(np.quantile(tb, 0.975))],
                "ic90": [float(np.quantile(tb, 0.05)), float(np.quantile(tb, 0.95))],
                "p_valor_bilateral": min(1.0, p_val),
                "n_boot": n_boot,
            })
    return out


def load(root: Path, model: str, part: str, quarters: Sequence[str]) -> pd.DataFrame:
    folder = stage.directory(root) / model / f"full_{stage.PRIMARY}"
    full_meta_p = folder / "metrics.json"
    full_pq_p = folder / "predictions.parquet"
    if full_meta_p.exists() and full_pq_p.exists():
        meta = prep.read_json(full_meta_p)
        if (
            meta["manifest"] != stage.KEY
            or meta["model"] != model
            or meta["prediction_sha256"] != prep.data.sha256_file(full_pq_p)
        ):
            raise stage.CriticalIntegrityError(f"Predições divergentes: {model}")
        frame = pd.read_parquet(full_pq_p)
    else:
        part_dir = stage.directory(root) / "_partition_cache" / model / f"full_{stage.PRIMARY}"
        part_meta_p = part_dir / f"{part}.json"
        part_pq_p = part_dir / f"{part}.parquet"
        if not (part_meta_p.exists() and part_pq_p.exists()):
            raise FileNotFoundError(f"Predições ausentes para model={model} part={part}")
        p_meta = prep.read_json(part_meta_p)
        if (
            p_meta.get("manifest") != stage.KEY
            or p_meta.get("model") != model
            or p_meta.get("parquet_sha256") != prep.data.sha256_file(part_pq_p)
        ):
            raise stage.CriticalIntegrityError(f"Predições divergentes no cache de partição: {model}/{part}")
        frame = pd.read_parquet(part_pq_p)

    selected = frame.loc[frame.part.eq(part) & frame.quarter.isin(quarters)]
    if set(selected.quarter) != set(quarters) or not selected.index.is_unique:
        raise stage.CriticalIntegrityError("Cobertura ou identidade da coorte inválida")
    expected = prep.select_rows(root / "stage08_private", part, list(quarters), columns=[]).index
    if len(expected) != len(selected) or not expected.isin(selected.index).all():
        raise stage.CriticalIntegrityError("Contratos da coorte incompletos")
    return selected.loc[expected]


def has_verified_partition_predictions(root: Path, model: str, part: str) -> bool:
    folder = stage.directory(root) / model / f"full_{stage.PRIMARY}"
    if (folder / "metrics.json").exists() and (folder / "predictions.parquet").exists():
        meta = prep.read_json(folder / "metrics.json")
        if meta.get("manifest") == stage.KEY and meta.get("prediction_sha256") == prep.data.sha256_file(folder / "predictions.parquet"):
            return True
    part_dir = stage.directory(root) / "_partition_cache" / model / f"full_{stage.PRIMARY}"
    if (part_dir / f"{part}.json").exists() and (part_dir / f"{part}.parquet").exists():
        meta = prep.read_json(part_dir / f"{part}.json")
        if meta.get("manifest") == stage.KEY and meta.get("parquet_sha256") == prep.data.sha256_file(part_dir / f"{part}.parquet"):
            return True
    return False


def required_models_and_partitions(name: str) -> tuple[list[str], list[str]]:
    base_labels = sorted({k for w in inference.CONTRASTS.values() for k in w})
    controlled_f1 = ["controlled_" + k for k in base_labels]
    if name in ("F1", "block_sensitivity", "tost"):
        return controlled_f1, ["OOT"]
    if name == "F4":
        return controlled_f1, ["OOS", "OOT", "OOU"]
    if name == "individual_contrasts":
        return base_labels, ["OOT"]
    if name == "F2":
        return [
            "controlled_M3",
            "controlled_R4s",
            "controlled_R5s",
            "controlled_R6s",
            "controlled_R7s",
            "controlled_M4",
            "controlled_R6a",
        ], ["OOT"]
    if name == "F3":
        return [
            "controlled_M2",
            "M2_E0",
            "M2_E1",
            "controlled_M4",
            "M4_E0",
            "M4_E1",
            "M4ang",
        ], ["OOT"]
    if name == "F5":
        return ["M1", "M3"], ["OOT", "OOU"]
    if name == "summary":
        return [], []
    raise ValueError(f"Família desconhecida: {name}")


def check_analysis_family_ready(root: Path, name: str) -> tuple[bool, list[str]]:
    """Verifica se 100% dos modelos e partições obrigatórios da família estatística estão disponíveis
    (vedado reduzir famílias estatísticas para obter significância)."""
    req_models, req_parts = required_models_and_partitions(name)
    missing: list[str] = []
    for m in req_models:
        for p in req_parts:
            if not has_verified_partition_predictions(root, m, p):
                missing.append(f"{m}:{p}")
    return len(missing) == 0, missing


def paired(root: Path, part: str, quarters: Sequence[str], weights: Mapping[str, Mapping[str, float]], prefix: str = ""):
    probs: dict[str, pd.Series] = {}
    reference: pd.DataFrame | None = None
    for label in sorted({k for w in weights.values() for k in w}):
        frame = load(root, prefix + label, part, quarters)
        if reference is None:
            reference = frame
        elif not frame.quarter.equals(reference.quarter):
            raise ValueError("Pareamento por contrato e trimestre divergente")
        probs[label] = frame.raw
    assert reference is not None
    y = prep._aligned_labels(root / "stage08_private", part, reference.index)
    return y, probs, reference.quarter


def secondary(y, probs, quarter, weights):
    rows = fast_paired_bootstrap_contrasts(y, probs, weights, strata=quarter)
    return prep.frozen.apply_holm_to_results(rows)


def paired_difference(first: str, second: str) -> dict[str, float]:
    return {first: 1.0, second: -1.0}


def blocks(y, probs, quarters, weights):
    groups = [np.flatnonzero(quarters.to_numpy() == q) for q in sorted(quarters.unique())]
    rng = np.random.default_rng(202699)
    draws = {k: {m: [] for m in inference.METRICS} for k in weights}
    arrays = {k: v.to_numpy() for k, v in probs.items()}
    labels = y.to_numpy()
    cache = {}
    for _ in range(2000):
        key = tuple(sorted(rng.integers(len(groups), size=len(groups))))
        if key not in cache:
            idx = np.concatenate([groups[i] for i in key])
            cache[key] = {
                m: {k: prep.frozen.compute_metric(m, labels[idx], v[idx]) for k, v in arrays.items()}
                for m in inference.METRICS
            }
        for k, w in weights.items():
            for m, values in cache[key].items():
                draws[k][m].append(prep.frozen.oriented_contrast(values, w, m))
    return {k: {m: np.quantile(vals, [0.025, 0.975]).tolist() for m, vals in by.items()} for k, by in draws.items()}


def delayed(root: Path, model_names: Sequence[str] = ("M1", "M3")) -> list[dict[str, Any]]:
    private = root / "stage08_private"
    weights: dict[str, dict[str, float]] = {}
    probs: dict[str, pd.Series] = {}
    frame: pd.DataFrame | None = None
    for model in model_names:
        train = load(root, model, "OOT", ["2018Q1"])
        frame = load(root, model, "OOU", ["2019Q3", "2019Q4"])
        mature = None
        for q in ("2019Q3", "2019Q4"):
            _, mature = prep.matured_update(private, "OOU", q, "2019-07-01")
        assert mature is not None
        mature = mature.loc[train.index]
        recal = LogisticRegression(C=1e6, max_iter=1000).fit(base.logits(train.raw.to_numpy()), mature)
        probs[model] = frame.raw
        probs[model + "_updated"] = pd.Series(
            recal.predict_proba(base.logits(frame.raw.to_numpy()))[:, 1], index=frame.index
        )
        weights[model] = paired_difference(model + "_updated", model)
    assert frame is not None
    if any(not v.index.equals(frame.index) for v in probs.values()):
        raise ValueError("Pareamento F5 divergente")
    return secondary(prep._aligned_labels(private, "OOU", frame.index), probs, frame.quarter, weights)


def _read_model_train_meta(root: Path, model: str) -> dict[str, Any]:
    full_m = stage.directory(root) / model / f"full_{stage.PRIMARY}" / "metrics.json"
    if full_m.exists():
        return prep.read_json(full_m).get("train", {})
    for part in ("OOT", "OOU", "OOS"):
        pm = stage.directory(root) / "_partition_cache" / model / f"full_{stage.PRIMARY}" / f"{part}.json"
        if pm.exists():
            return prep.read_json(pm).get("train", {})
    tr_m = stage.trained_artifact_path(root, model, "full", stage.PRIMARY).with_suffix(".json")
    if tr_m.exists():
        return prep.read_json(tr_m).get("train_summary", {})
    return {}


def delayed_detailed(root: Path, model_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Avalia atualização supervisionada defasada (OOT 2018Q1 -> OOU 2019Q3-Q4) sem reduzir famílias Holm."""
    private = root / "stage08_private"
    targets_models = list(model_names or stage.PLAN["model_groups"]["delayed_update_targets"])
    available = [
        m
        for m in targets_models
        if has_verified_partition_predictions(root, m, "OOT") and has_verified_partition_predictions(root, m, "OOU")
    ]
    missing_models = [m for m in targets_models if m not in available]

    per_model: dict[str, Any] = {}
    for model in available:
        train_18q1 = load(root, model, "OOT", ["2018Q1"])
        eval_19q34 = load(root, model, "OOU", ["2019Q3", "2019Q4"])
        _, mature_y = prep.matured_update(private, "OOU", "2019Q3", "2019-07-01")
        mature_y = mature_y.loc[train_18q1.index]
        recal = LogisticRegression(C=1e6, max_iter=1000).fit(base.logits(train_18q1.raw.to_numpy()), mature_y)
        p_upd = recal.predict_proba(base.logits(eval_19q34.raw.to_numpy()))[:, 1]
        y_eval = prep._aligned_labels(private, "OOU", eval_19q34.index)
        tr_meta = _read_model_train_meta(root, model)
        train_prior = float(tr_meta["train_prior"])
        thr_raw = float(tr_meta["thresholds"]["raw"])
        per_model[model] = {
            "recalibration_intercept": float(recal.intercept_[0]),
            "recalibration_slope": float(recal.coef_[0, 0]),
            "static_or_causal_original": stage.extended_metrics(y_eval, eval_19q34.raw, train_prior, thr_raw, include_curves=False),
            "lagged_supervised_2018Q1": stage.extended_metrics(y_eval, p_upd, train_prior, thr_raw, include_curves=False),
            "by_quarter": {
                q: {
                    "original": stage.extended_metrics(
                        y_eval.loc[eval_19q34.quarter.eq(q)],
                        eval_19q34.loc[eval_19q34.quarter.eq(q), "raw"],
                        train_prior,
                        thr_raw,
                        include_curves=False,
                    ),
                    "updated_2018Q1": stage.extended_metrics(
                        y_eval.loc[eval_19q34.quarter.eq(q)],
                        p_upd[eval_19q34.quarter.eq(q).to_numpy()],
                        train_prior,
                        thr_raw,
                        include_curves=False,
                    ),
                }
                for q in ("2019Q3", "2019Q4")
            },
        }

    # Vedado reduzir o tamanho da família estatística Holm-Bonferroni quando faltarem modelos previstos
    f5_primary_ready = all(m in available for m in ("M1", "M3"))
    f5_all_ready = len(missing_models) == 0 and len(targets_models) > 0
    f5_primary = delayed(root, ("M1", "M3")) if f5_primary_ready else []
    f5_extended = delayed(root, tuple(targets_models)) if f5_all_ready else []
    return {
        "caveat": "Recalibração ajustada exclusivamente em OOT 2018Q1 (desfechos 12m maduros em 2019-07-01); não dispõe de desfechos de 2020 e avalia recalibração pré-choque.",
        "status": "COMPLETE" if (f5_primary_ready and f5_all_ready) else ("PARTIAL" if available else "FAILED"),
        "available_models": available,
        "missing_models": missing_models,
        "F5_primary_status": "COMPLETE" if f5_primary_ready else "BLOCKED_INCOMPLETE_FAMILY",
        "F5_all_models_status": "COMPLETE" if f5_all_ready else "BLOCKED_INCOMPLETE_FAMILY",
        "F5_primary_M1_M3": f5_primary,
        "F5_all_models": f5_extended,
        "models": per_model,
    }


def analyze(root: Path, name: str) -> Any:
    weights = inference.CONTRASTS
    if name == "summary":
        result: dict[str, Any] = {}
        for model, jobs in stage.PLAN["schedules"].items():
            result[model] = {}
            for size, seed in jobs:
                key = f"{size}_{seed}"
                m_path = stage.directory(root) / model / key / "metrics.json"
                if not m_path.exists():
                    continue
                rec = prep.read_json(m_path)
                if rec["manifest"] != stage.KEY:
                    raise ValueError("Manifesto divergente")
                result[model][key] = {
                    "quarters": {
                        q: {
                            k: {m: v for m, v in values.items() if isinstance(v, (int, float, np.number))}
                            for k, values in metrics.items()
                            if isinstance(values, dict)
                        }
                        for q, metrics in rec["metrics"].items()
                    },
                    "cohorts": {
                        c: {
                            k: {m: v for m, v in values.items() if isinstance(v, (int, float, np.number))}
                            for k, values in c_metrics.items()
                            if isinstance(values, dict)
                        }
                        for c, c_metrics in rec.get("cohorts", {}).items()
                    },
                    "train": rec.get("train", {}),
                    "eval_timings": rec.get("eval_timings", {}),
                    "cost": rec.get("cost", {}),
                }
        return {"manifest": stage.KEY, "metrics": result}
    if name == "F5":
        return delayed(root)
    if name == "F4":
        cohorts = [("OOS", [f"2016Q{i}" for i in range(1, 5)]), ("OOT", ["2018Q1"])]
        cohorts.extend(("OOU", [f"2019Q{i}"]) for i in range(1, 5))
        return {part + "_" + qs[0]: secondary(*paired(root, part, qs, weights, "controlled_"), weights) for part, qs in cohorts}
    if name == "F2":
        weights = {"M3_" + k: paired_difference("controlled_M3", "controlled_" + k) for k in ("R4s", "R5s", "R6s", "R7s")}
        weights["M4_R6a"] = paired_difference("controlled_M4", "controlled_R6a")
    if name == "F3":
        weights = {m + "_" + v: paired_difference("controlled_" + m, m + "_" + v) for m in ("M2", "M4") for v in ("E0", "E1")}
        weights["angular"] = paired_difference("controlled_M4", "M4ang")
    if name in ("F2", "F3"):
        return secondary(*paired(root, "OOT", PRIMARY_Q, weights), weights)
    y, probs, q = paired(root, "OOT", PRIMARY_Q, weights, "controlled_" if name != "individual_contrasts" else "")
    if name == "F1":
        return inference.confirmatory(y, probs, q, stage.PLAN["margins"])
    if name == "block_sensitivity":
        return blocks(y, probs, q, weights)
    if name == "individual_contrasts":
        return {
            m: {
                k: prep.frozen.oriented_contrast({s: prep.frozen.compute_metric(m, y, p) for s, p in probs.items()}, w, m)
                for k, w in weights.items()
            }
            for m in inference.METRICS
        }
    if name == "tost":
        subset = {k: v for k, v in weights.items() if k.split("_")[0] in {"C1", "C2", "C6", "C7", "C8"}}
        rows = fast_paired_bootstrap_contrasts(y, probs, subset, strata=q)
        for r in rows:
            r["equivalence_exploratory"] = prep.frozen.tost_equivalence(
                r["ic90"], stage.PLAN["margins"]["primary"][r["metrica"]]
            )
        return rows
    raise ValueError(name)


# =============================================================================
# Seção 11 — Simulação Kraus Exata de Matriz Densidade e Ruído de Shots Finitos
# =============================================================================

def _apply_1q_unitary_dm(rho: np.ndarray, u: np.ndarray, wire: int, n_qubits: int) -> np.ndarray:
    """Aplica porta unitária 1-qubit `u` ((B, 2, 2) ou (2, 2)) ao fio `wire` de matriz densidade em lote."""
    ket_ax = 1 + wire
    bra_ax = 1 + n_qubits + wire
    sub = np.moveaxis(rho, (ket_ax, bra_ax), (-2, -1))
    u_dag = np.conj(np.swapaxes(u, -1, -2))
    if u.ndim == 3:
        # u: (B, 2, 2), sub: (B, ..., 2, 2)
        b_shape = (u.shape[0],) + (1,) * (sub.ndim - 3) + (2, 2)
        ub = u.reshape(b_shape)
        ub_dag = u_dag.reshape(b_shape)
        out = ub @ sub @ ub_dag
    else:
        out = u @ sub @ u_dag
    return np.moveaxis(out, (-2, -1), (ket_ax, bra_ax))


def _apply_1q_kraus_dm(rho: np.ndarray, kraus_ops: Sequence[np.ndarray], wire: int, n_qubits: int) -> np.ndarray:
    ket_ax = 1 + wire
    bra_ax = 1 + n_qubits + wire
    sub = np.moveaxis(rho, (ket_ax, bra_ax), (-2, -1))
    acc = np.zeros_like(sub)
    for k in kraus_ops:
        acc += k @ sub @ k.conj().T
    return np.moveaxis(acc, (-2, -1), (ket_ax, bra_ax))


def _apply_cnot_dm(rho: np.ndarray, ctrl: int, targ: int, n_qubits: int) -> np.ndarray:
    perm = [0, 1, 3, 2]
    ket_c, ket_t = 1 + ctrl, 1 + targ
    bra_c, bra_t = 1 + n_qubits + ctrl, 1 + n_qubits + targ
    sub = np.moveaxis(rho, (ket_c, ket_t, bra_c, bra_t), (-4, -3, -2, -1))
    lead = sub.shape[:-4]
    flat = sub.reshape(*lead, 4, 4)
    flat = flat[..., perm, :][..., :, perm]
    out = flat.reshape(*lead, 2, 2, 2, 2)
    return np.moveaxis(out, (-4, -3, -2, -1), (ket_c, ket_t, bra_c, bra_t))


def _channel_kraus(channel: str, level: float) -> list[np.ndarray]:
    if channel == "noiseless" or level <= 0.0:
        return []
    if channel == "depolarizing":
        p = float(level)
        k0 = np.sqrt(max(0.0, 1.0 - 3.0 * p / 4.0)) * np.eye(2, dtype=np.complex128)
        s = np.sqrt(p / 4.0)
        kx = s * np.array([[0, 1], [1, 0]], dtype=np.complex128)
        ky = s * np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        kz = s * np.array([[1, 0], [0, -1]], dtype=np.complex128)
        return [k0, kx, ky, kz]
    if channel == "phase_damping":
        g = float(level)
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(max(0.0, 1.0 - g))]], dtype=np.complex128)
        k1 = np.array([[0.0, 0.0], [0.0, np.sqrt(g)]], dtype=np.complex128)
        return [k0, k1]
    if channel == "amplitude_damping":
        g = float(level)
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(max(0.0, 1.0 - g))]], dtype=np.complex128)
        k1 = np.array([[0.0, np.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
        return [k0, k1]
    raise ValueError(f"Canal de ruído desconhecido: {channel!r}")


def simulate_noisy_qfm_nc_kraus(
    angles: np.ndarray,
    n_qubits: int = 6,
    channel: str = "noiseless",
    noise_level: float = 0.0,
    shots: int | None = None,
    seed: int = 202603,
    batch_size: int = 128,
    progress=None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Simula `QFM_NC_2L` por evolução exata de matriz densidade Kraus + amostragem opcional de shots finitos."""
    arr = np.atleast_2d(np.asarray(angles, dtype=np.float64))
    if arr.shape[1] != n_qubits:
        raise ValueError(f"Esperado {n_qubits} ângulos, recebido {arr.shape[1]}")

    kraus = _channel_kraus(channel, noise_level)
    dim = 1 << n_qubits
    idx = np.arange(dim)
    signs = [1.0 - 2.0 * ((idx >> (n_qubits - 1 - j)) & 1) for j in range(n_qubits)]
    basis = np.array(signs + [signs[j] * signs[j + 1] for j in range(n_qubits - 1)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    outputs: list[np.ndarray] = []
    purities: list[np.ndarray] = []

    for start in range(0, len(arr), batch_size):
        th = arr[start : start + batch_size]
        bsz = len(th)
        rho = np.zeros((bsz, dim, dim), dtype=np.complex128)
        rho[:, 0, 0] = 1.0
        rho_t = rho.reshape((bsz,) + (2,) * (2 * n_qubits))

        # 1) RY(theta_j + pi/4)
        for j in range(n_qubits):
            half = 0.5 * (th[:, j] + np.pi / 4.0)
            c, s = np.cos(half), np.sin(half)
            u = np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2).astype(np.complex128)
            rho_t = _apply_1q_unitary_dm(rho_t, u, j, n_qubits)
            if kraus:
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, j, n_qubits)

        # 2) 1º anel CNOT: j -> (j + 1) % n
        for j in range(n_qubits):
            t_w = (j + 1) % n_qubits
            rho_t = _apply_cnot_dm(rho_t, j, t_w, n_qubits)
            if kraus:
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, j, n_qubits)
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, t_w, n_qubits)

        # 3) RZ(theta_{(j+1)%n})
        for j in range(n_qubits):
            half = 0.5 * th[:, (j + 1) % n_qubits]
            e_neg, e_pos = np.exp(-1j * half), np.exp(1j * half)
            z0 = np.zeros_like(e_neg)
            u = np.stack([np.stack([e_neg, z0], axis=-1), np.stack([z0, e_pos], axis=-1)], axis=-2)
            rho_t = _apply_1q_unitary_dm(rho_t, u, j, n_qubits)
            if kraus:
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, j, n_qubits)

        # 4) RX(theta_j)
        for j in range(n_qubits):
            half = 0.5 * th[:, j]
            c, s = np.cos(half), -1j * np.sin(half)
            u = np.stack([np.stack([c, s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)
            rho_t = _apply_1q_unitary_dm(rho_t, u, j, n_qubits)
            if kraus:
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, j, n_qubits)

        # 5) 2º anel deslocado CNOT: (j+1)%n -> (j+2)%n
        for j in range(n_qubits):
            c_w, t_w = (j + 1) % n_qubits, (j + 2) % n_qubits
            rho_t = _apply_cnot_dm(rho_t, c_w, t_w, n_qubits)
            if kraus:
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, c_w, n_qubits)
                rho_t = _apply_1q_kraus_dm(rho_t, kraus, t_w, n_qubits)

        rho_mat = rho_t.reshape(bsz, dim, dim)
        # Puridade Tr(rho^2) = sum_{a,b} |rho_{a,b}|^2 para estado Hermitiano
        purities.append(np.real(np.sum(rho_mat * np.conj(rho_mat), axis=(1, 2))))
        probs_diag = np.clip(np.real(np.diagonal(rho_mat, axis1=1, axis2=2)), 0.0, 1.0)
        probs_diag /= np.maximum(probs_diag.sum(axis=1, keepdims=True), 1e-15)

        if shots is not None:
            sampled_counts = np.array([rng.multinomial(int(shots), p_row) for p_row in probs_diag], dtype=np.float64)
            obs = (sampled_counts / float(shots)) @ basis.T
        else:
            obs = probs_diag @ basis.T
        outputs.append(obs)
        if progress is not None:
            progress()

    full_obs = np.vstack(outputs)
    full_pur = np.concatenate(purities)
    return full_obs, {
        "mean_purity_tr_rho2": round(float(np.mean(full_pur)), 6),
        "mean_observable_variance": round(float(np.mean(np.var(full_obs, axis=0))), 6),
    }


def run_quantum_noise_sensitivity(private: Path, cfg: dict[str, Any] | None = None, *, checkpoint_dir=None, progress=None) -> dict[str, Any]:
    """Executa o estudo complementar de sensibilidade a ruído quântico (Seção 11, isolado de F1)."""
    from sklearn.preprocessing import StandardScaler

    ns_cfg = cfg or stage.PLAN["quantum_noise_sensitivity"]
    seed = int(ns_cfg["seed"])
    n_tr = int(ns_cfg["train_subsample_n"])
    n_ev = int(ns_cfg["eval_subsample_n"])
    clf_cfg = ns_cfg["reference_classifier"]
    rng = np.random.default_rng(seed)

    x_tr_all, y_tr_all = prep.train_fold(private, "final")
    tr_take = np.sort(rng.choice(len(x_tr_all), size=min(n_tr, len(x_tr_all)), replace=False))
    x_tr = x_tr_all.iloc[tr_take]
    y_tr = y_tr_all.iloc[tr_take].to_numpy()
    q_tr = prep.data.extract_quarters(x_tr_all.index.to_series())
    hist_oot = x_tr_all.loc[q_tr.eq("2016Q4")]

    cohort_specs = [
        ("OOT_2018Q2_Q4", "OOT", ["2018Q2", "2018Q3", "2018Q4"], prep.select_rows(private, "OOT", ["2018Q1"])),
        ("OOU_2019Q1_Q4", "OOU", ["2019Q1", "2019Q2", "2019Q3", "2019Q4"], prep.select_rows(private, "OOT", ["2018Q4"])),
    ]
    eval_sets: list[tuple[str, pd.DataFrame, np.ndarray, pd.DataFrame]] = []
    for label, part, qs, hist_df in cohort_specs:
        x_c = prep.select_rows(private, part, qs)
        y_c = prep._aligned_labels(private, part, x_c.index)
        take = np.sort(rng.choice(len(x_c), size=min(n_ev, len(x_c)), replace=False))
        eval_sets.append((label, x_c.iloc[take], y_c.iloc[take].to_numpy(), hist_df if len(hist_df) else hist_oot))

    # Ramo linear clássico adaptado E2 (referência controlled_M2 na mesma subamostra)
    lin_pipe = prep.frozen.build_factorial_feature_pipeline(
        prep.NUM, prep.CAT, representation="classical", adaptation=clf_cfg["mode"], alpha=clf_cfg["alpha"], seed=seed
    ).fit(x_tr)
    x_tr_lin = lin_pipe.transform(x_tr)
    clf_lin = base.fit("logistic", {"C": clf_cfg["C"], "l1_ratio": 0, "class_weight": None}, seed, "cpu", x_tr_lin, y_tr)

    rows: list[dict[str, Any]] = []
    for n_qubits in ns_cfg["qubits"]:
        prep_step = prep.data.build_preprocessor(prep.NUM, prep.CAT, scale_numeric=True).fit(x_tr)
        x_tr_prep = prep_step.transform(x_tr)
        ang_enc = stage03.AdaptiveAngularEncoder(
            n_components=n_qubits, mode=clf_cfg["mode"], alpha=clf_cfg["alpha"], random_state=seed
        ).fit(x_tr_prep)
        th_tr = ang_enc.transform(x_tr_prep)
        q_ideal_tr, _ = simulate_noisy_qfm_nc_kraus(th_tr, n_qubits=n_qubits, channel="noiseless", noise_level=0.0, progress=progress)
        q_scaler = StandardScaler().fit(q_ideal_tr)

        # Ajusta classificador híbrido ideal (noiseless) e avalia degradação sob canais ruidosos em inferência e treino+inferência
        clf_hyb_ideal = base.fit(
            "logistic",
            {"C": clf_cfg["C"], "l1_ratio": 0, "class_weight": None},
            seed,
            "cpu",
            np.hstack([x_tr_lin, q_scaler.transform(q_ideal_tr)]),
            y_tr,
        )

        conditions: list[tuple[str, float, int | None]] = [("noiseless", 0.0, None)]
        for ch_name, levels in ns_cfg["channels"].items():
            if ch_name == "noiseless":
                continue
            for lv in levels:
                conditions.append((ch_name, float(lv), None))
        for sh in ns_cfg["finite_shots"]:
            conditions.append(("finite_shots", 0.0, int(sh)))

        for coh_label, x_ev, y_ev, hist_df in eval_sets:
            lin_active = stage.deepcopy(lin_pipe)
            prep.frozen.set_adaptation_history(lin_active, hist_df)
            x_ev_lin = lin_active.transform(x_ev)
            p_m2 = clf_lin.predict_proba(x_ev_lin)[:, 1]
            ap_m2 = float(prep.frozen.compute_metric("average_precision", y_ev, p_m2))
            br_m2 = float(prep.frozen.compute_metric("brier_score", y_ev, p_m2))

            ang_active = stage.deepcopy(ang_enc)
            ang_active.update_reference_covariates(prep_step.transform(hist_df))
            th_ev = ang_active.transform(prep_step.transform(x_ev))
            q_ideal_ev, ideal_stats = simulate_noisy_qfm_nc_kraus(th_ev, n_qubits=n_qubits, channel="noiseless", noise_level=0.0, progress=progress)

            for index, (cond_name, lv, sh) in enumerate(conditions, start=1):
                checkpoint = None
                if checkpoint_dir is not None:
                    checkpoint = checkpoint_dir / f"{n_qubits}q" / f"{coh_label}_{cond_name}_{lv}_{sh or 0}.json"
                    if checkpoint.exists():
                        row = base.unpack(prep.read_json(checkpoint))
                        if (row["coorte"], row["qubits"], row["canal"], row["nivel_ruido"], row["shots"]) != (
                                coh_label, n_qubits, cond_name, lv, sh or 0):
                            raise stage.CriticalIntegrityError(f"Cenário divergente: {checkpoint}")
                        rows.append(row)
                        continue
                print(f"{n_qubits}q | {coh_label} | {index}/{len(conditions)} | {cond_name} {lv} shots={sh or 0}", flush=True)
                if cond_name == "noiseless":
                    q_noisy_ev, q_stats = q_ideal_ev, ideal_stats
                else:
                    ch = "noiseless" if cond_name == "finite_shots" else cond_name
                    q_noisy_ev, q_stats = simulate_noisy_qfm_nc_kraus(
                        th_ev, n_qubits=n_qubits, channel=ch, noise_level=lv, shots=sh, seed=seed,
                        progress=progress,
                    )
                obs_l2_drift = float(np.mean(np.linalg.norm(q_noisy_ev - q_ideal_ev, axis=1)))
                p_hyb = clf_hyb_ideal.predict_proba(np.hstack([x_ev_lin, q_scaler.transform(q_noisy_ev)]))[:, 1]
                ap_hyb = float(prep.frozen.compute_metric("average_precision", y_ev, p_hyb))
                br_hyb = float(prep.frozen.compute_metric("brier_score", y_ev, p_hyb))
                rows.append({
                    "coorte": coh_label,
                    "qubits": int(n_qubits),
                    "canal": cond_name,
                    "nivel_ruido": float(lv),
                    "shots": int(sh) if sh is not None else 0,
                    "pureza_media_tr_rho2": q_stats["mean_purity_tr_rho2"],
                    "variancia_media_observaveis": q_stats["mean_observable_variance"],
                    "desvio_medio_observaveis_l2_vs_ideal": round(obs_l2_drift, 6),
                    "AP_hibrido": round(ap_hyb, 6),
                    "Brier_hibrido": round(br_hyb, 6),
                    "AP_classico_M2_mesma_amostra": round(ap_m2, 6),
                    "Brier_classico_M2_mesma_amostra": round(br_m2, 6),
                    "delta_AP_hibrido_menos_M2": round(ap_hyb - ap_m2, 6),
                    "melhoria_Brier_hibrido_vs_M2": round(br_m2 - br_hyb, 8),
                })
                if checkpoint is not None:
                    base.checked_json(checkpoint, rows[-1])

    return {
        "role": ns_cfg["role"],
        "disclaimer": "Simulação clássica de matriz densidade Kraus e ruído multinomial de shots em escala reduzida; não representa execução em QPU física nem integra a família confirmatória F1.",
        "n_train": int(len(x_tr)),
        "rows": rows,
    }
