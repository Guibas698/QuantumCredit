"""Vinculação dos ZIPs e fechamento interno das margens em TRAIN."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

import inference_v1_2 as inference
import stage05 as experiment

ROOT = experiment.ROOT
REFERENCE = "41039347a65d72fc749751fa4b2c2c2be7d0ed6e"
JUSTIFICATION = (
    "Uma perda de até um décimo do ganho interno sobre o prior é a escala operacional "
    "predefinida pela v1.2. As sensibilidades de 5% e 15% são descritivas. "
    "Uma interpretação como tolerância bancária requer evidência econômica adicional."
)


def verify_inputs():
    spec = experiment.prep.read_json(ROOT / "configs/stage05_closure_inputs.json")
    reports = {}
    for kind, entry in spec["archives"].items():
        path = ROOT / entry["path"]
        if experiment.prep.data.sha256_file(path) != entry["sha256"]:
            raise ValueError(f"ZIP divergente: {kind}")
        report = experiment.read_bundle(path)
        if (report["kind"] != kind or report["status"] != "complete"
                or report["splits"] != spec["splits"] or report["provenance"] != spec["provenance"]):
            raise ValueError(f"Proveniência ou divisões inválidas: {kind}")
        reports[kind] = report
    if spec["provenance"]["commit"] != REFERENCE:
        raise ValueError("Motor experimental divergente")
    for path, key in [("src/stage05.py", "source_sha"), ("src/stage04.py", "preparation_sha")]:
        if experiment.prep.data.sha256_file(ROOT / path) != spec["provenance"][key]:
            raise ValueError(f"Código do ajuste divergente: {path}")
    for name, kinds in [("calibration", experiment.MODELS), ("consolidation", (*experiment.MODELS, "calibration"))]:
        if reports[name]["inputs"] != {k:experiment.signature(reports[k]) for k in kinds}:
            raise ValueError(f"ZIPs de origem incompatíveis: {name}")
    for kind in experiment.MODELS:
        report = reports[kind]
        selected = report["selected"]
        if (reports["consolidation"]["selected"][kind] != selected or
                reports["calibration"]["history"][kind]["spec"]["params"] != selected):
            raise ValueError(f"Configuração divergente: {kind}")
        jobs = [j for j in report["history"] if j["spec"]["phase"] == "search"]
        if [j["spec"]["params"] for j in jobs] != experiment.grid(kind)[:report["budget"]["n_trials"]]:
            raise ValueError(f"Grade divergente: {kind}")
        if kind != "dummy" and experiment.choose(jobs, report["margin"]["delta_brier_selection"]) != selected:
            raise ValueError(f"Seleção divergente: {kind}")
    return spec, reports


def verify_splits(data, spec):
    if data.split_hashes != spec["splits"]:
        raise ValueError("Contratos ou ordem incompatíveis com as divisões da Etapa 05")


def aligned_q4(parts, index):
    values = pd.concat(parts, verify_integrity=True)
    if not index.is_unique or len(values) != len(index) or not index.isin(values.index).all():
        raise ValueError("Cobertura incompleta ou chaves inesperadas em Q4")
    return values.loc[index]


def lock_margins(cache, output):
    spec, reports = verify_inputs()
    freeze = experiment.prep.read_json(ROOT / "configs/statistical_amendment_v1_2_manifest.json")
    for name, rec in freeze["files"].items():
        if experiment.digest((ROOT/name).read_bytes().replace(b"\r\n", b"\n")) != rec["sha256"]:
            raise ValueError(f"Artefato estatístico divergente: {name}")
    data = experiment.TrainData(Path(cache))
    verify_splits(data, spec)
    x, y, views = data.matrices(["selection", "calibration", "assessment"])
    index = data.raw.index[data.q == "2016Q4"]
    predictions = {}
    checks = {}
    for kind in ("logistic", "dummy"):
        model = experiment.fit(kind, reports[kind]["selected"], experiment.SEED, "cpu", x, y)
        parts = []
        checks[kind] = {}
        for fold, (features, labels) in views.items():
            probs = model.predict_proba(features)[:, 1]
            parts.append(pd.Series(probs, index=data.parts[fold]))
            if fold == "calibration":
                continue
            reference = (reports["calibration"]["history"][kind]["result"]["folds"]["assessment_raw"]
                         if fold == "assessment" else next(
                             j["result"]["folds"]["selection"] for j in reports[kind]["history"]
                             if j["state"] == "complete" and j["spec"]["phase"] == "search"
                             and j["spec"]["params"] == reports[kind]["selected"]))
            metric = experiment.scores(labels, probs)
            checks[kind][fold] = {k:metric[k]-reference[k] for k in ("AP","Brier")}
            if not all(abs(v) <= 1e-6 for v in checks[kind][fold].values()):
                raise ValueError(f"Reprodução fora da tolerância absoluta 1e-6: {kind}/{fold}")
        predictions[kind] = aligned_q4(parts, index)
    record = inference.internal_margins(data.private, predictions["logistic"], predictions["dummy"], JUSTIFICATION)
    record.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  closure_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
                  engine_commit=REFERENCE, split_hashes=data.split_hashes, seed=experiment.SEED,
                  parameters={k:reports[k]["selected"] for k in predictions}, comparison_errors=checks,
                  predictions_sha256_float64_le={k:experiment.digest(p.to_numpy(dtype="<f8").tobytes())
                                                 for k,p in predictions.items()},
                  inputs={k:v["sha256"] for k,v in spec["archives"].items()},
                  environment=experiment.environment(Path(cache)))
    return experiment.package(Path(output), dict(kind="confirmatory_margins",status="complete",
        summary="Registro interno de margens v1.2 calculado em todo o TRAIN 2016Q4.",
        margin_record_sha256=experiment.signature(record)), {"margin_record.json": experiment.packed(record)})
