"""Inferência confirmatória v1.2. A preparação dos baselines não chama esta rotina."""
import numpy as np
import pandas as pd

import stage04 as prep
import stage03_frozen_protocol as v11

CONFIG = prep.read_json(prep.ROOT / "configs/statistical_amendment_v1_2.json")
METRICS = v11.CO_PRIMARY_METRICS
CONTRASTS = v11.CONFIRMATORY_CONTRASTS


def _aligned(series, index):
    if not isinstance(series, pd.Series) or not index.is_unique or not series.index.equals(index):
        raise ValueError("Séries pareadas exigem os mesmos contratos na mesma ordem")
    if series.isna().any():
        raise ValueError("Entrada ausente")
    return series.to_numpy()


def _probabilities(series, index):
    values = _aligned(series, index).astype(float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Probabilidades inválidas")
    return values


def _target(series):
    values = _aligned(series, series.index)
    if series.index.hasnans or set(np.unique(values)) != {0, 1}:
        raise ValueError("São necessárias as duas classes binárias e chaves válidas")
    return values.astype(int)


def _margins(ap_m1, ap_r0, brier_m1, brier_r0):
    vals = np.array([ap_m1, ap_r0, brier_m1, brier_r0], dtype=float)
    if not np.isfinite(vals).all() or np.any((vals < 0) | (vals > 1)):
        raise ValueError("Métricas internas inválidas")
    gains = np.array([ap_m1 - ap_r0, brier_r0 - brier_m1])
    if np.any(gains <= 0):
        raise ValueError("Ganho interno não positivo")
    def at(fraction):
        result = dict(zip(METRICS, map(float, fraction * gains)))
        _check_margins(result)
        return result
    return {"primary": at(CONFIG["primary_margin_fraction"]),
            "sensitivity": {str(f): at(f) for f in CONFIG["exploratory_margin_fractions"]}}


def internal_margins(private, m1, r0, justification):
    """Predições identificadas dos modelos pré-fixados, ajustados somente em TRAIN Q1–Q3."""
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("Justificativa operacional obrigatória")
    frame = prep.select_rows(private, "TRAIN", ["2016Q4"], columns=[])
    expected = prep.read_json(prep.ROOT / "results/stage04/data_preparation/manifest.json")
    if prep.membership(frame.index) != expected["splits"]["TRAIN"]["validation"]:
        raise ValueError("A validação deve conter o TRAIN 2016Q4 auditado integral")
    target = _target(prep._aligned_labels(private, "TRAIN", frame.index))
    scores = [v11.compute_metric(metric, target, _probabilities(pred, frame.index))
              for metric in METRICS for pred in (m1,r0)]
    return {**_margins(*scores), "justification": justification, "cohort": "TRAIN 2016Q4",
            "fold": prep.membership(frame.index), "metrics_m1_r0": scores}


def _check_margins(margins):
    if set(margins) != set(METRICS) or not all(np.isfinite(d) and d > 0 for d in margins.values()):
        raise ValueError("Margens finitas e estritamente positivas obrigatórias")


def _pvalues(observed, draws, delta):
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 1 or not draws.size or not np.isfinite(draws).all()
            or not np.isfinite(observed) or not np.isfinite(delta) or delta <= 0):
        raise ValueError("Estimativa, réplicas ou margem inválidas")
    centered = draws - observed
    denom = 1 + len(draws)
    return ((1 + np.count_nonzero(np.abs(centered) >= abs(observed))) / denom,
            (1 + np.count_nonzero(centered >= observed + delta)) / denom)


def classify(pair):
    up = {k for k,r in pair.items() if r["superiority"]["rejeita_H0"] and r["estimate"] > 0}
    down = {k for k,r in pair.items() if r["superiority"]["rejeita_H0"] and r["estimate"] < 0}
    ni = {k for k,r in pair.items() if r["noninferiority"]["rejeita_H0"]}
    if up and down:
        return "conflito", False
    if len(up) == 2:
        return "superioridade_em_ambas", True
    if up:
        other = next(iter(set(METRICS) - up))
        return ("superioridade_com_nao_inferioridade", True) if other in ni else ("superioridade_isolada", False)
    if down:
        return "inferioridade", False
    return ("nao_inferioridade_em_ambas", False) if len(ni) == 2 else ("inconclusivo", False)


def _decisions(observed, bootstrap, margins):
    _check_margins(margins)
    keys = [(c,m) for c in CONTRASTS for m in METRICS]
    if set(keys) != set(observed) or set(keys) != set(bootstrap):
        raise ValueError("Forneça a família confirmatória completa")
    ps = {k: _pvalues(observed[k], bootstrap[k], margins[k[1]]) for k in keys}
    sup = v11.holm_bonferroni({k:p[0] for k,p in ps.items()}, CONFIG["alpha_superiority"])
    ni = v11.holm_bonferroni({k:p[1] for k,p in ps.items()}, CONFIG["alpha_noninferiority"])
    report = {}
    for c in CONTRASTS:
        pair = {}
        for m in METRICS:
            key = (c,m)
            pair[m] = {"estimate":observed[key],"margin":margins[m],"superiority":sup[key],
                       "noninferiority":ni[key],"descriptive_ci95":np.quantile(bootstrap[key],[.025,.975]).tolist()}
        category, success = classify(pair)
        report[c] = {"metrics":pair,"category":category,"success":success}
    return report


def confirmatory(target, predictions, quarter, margin_record):
    """Usar o registro de margens de TRAIN arquivado antes da avaliação externa."""
    expected = prep.read_json(prep.ROOT / "results/stage04/data_preparation/manifest.json")
    if (margin_record.get("cohort") != "TRAIN 2016Q4"
            or margin_record.get("fold") != expected["splits"]["TRAIN"]["validation"]
            or not isinstance(margin_record.get("justification"), str)
            or not margin_record["justification"].strip()):
        raise ValueError("Registro de margens de TRAIN incompleto")
    derived = _margins(*margin_record["metrics_m1_r0"])
    if derived["primary"] != margin_record["primary"] or derived["sensitivity"] != margin_record["sensitivity"]:
        raise ValueError("Margens divergentes dos ganhos internos registrados")
    return _paired_results(target, predictions, quarter, derived["primary"])


def _paired_results(target, predictions, quarter, locked_margins):
    models = {name for weights in CONTRASTS.values() for name in weights}
    if set(predictions) != models:
        raise ValueError("Modelos confirmatórios incompletos ou inesperados")
    _check_margins(locked_margins)
    y = _target(target)
    quarters = _aligned(quarter, target.index)
    if set(quarters) != {"2018Q2","2018Q3","2018Q4"}:
        raise ValueError("Coorte confirmatória inválida")
    probs = {k:_probabilities(p,target.index) for k,p in predictions.items()}
    strata = [np.flatnonzero((quarters == q) & (y == label)) for q in sorted(set(quarters)) for label in (0,1)]
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    def estimates(indices):
        results = {}
        for metric in METRICS:
            values = {k:v11.compute_metric(metric,y[indices],p[indices]) for k,p in probs.items()}
            for c,w in CONTRASTS.items():
                results[c,metric] = v11.oriented_contrast(values,w,metric)
        return results
    observed = estimates(np.arange(len(y)))
    n = CONFIG["bootstrap_replicates"]
    draws = {k:np.empty(n) for k in observed}
    for b in range(n):
        indices = np.concatenate([rng.choice(group,len(group),replace=True) for group in strata if group.size])
        for k,value in estimates(indices).items():
            draws[k][b] = value
    primary = _decisions(observed,draws,locked_margins)
    sensitivity = {}
    for fraction in CONFIG["exploratory_margin_fractions"]:
        adjusted = {m:v * fraction / CONFIG["primary_margin_fraction"] for m,v in locked_margins.items()}
        sensitivity[str(fraction)] = _decisions(observed,draws,adjusted)
    return {"protocol":CONFIG["id"],"primary":primary,"exploratory_sensitivity":sensitivity}
