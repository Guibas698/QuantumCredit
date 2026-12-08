"""Orquestração modular dos 12 notebooks independentes da Etapa 08 no Google Colab."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Callable, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import stage08 as stage
import stage08_analysis as analysis
from stage08 import KEY, PLAN, PRIMARY, base, prep

NOTEBOOK_TASKS: tuple[str, ...] = tuple(PLAN["notebooks"].keys())
UPSTREAM_FOR_CONSOLIDATION: tuple[str, ...] = tuple(k for k in NOTEBOOK_TASKS if k != "08_10_consolidation")

_PRIMARY_CONFIRMATORY_ORDER: tuple[str, ...] = (
    "controlled_M1",
    "controlled_M2",
    "controlled_M3",
    "controlled_M4",
    "controlled_R4a",
    "controlled_R5a",
    "controlled_R6a",
    "controlled_R7a",
)
_MAIN_FACTORIAL_ORDER: tuple[str, ...] = ("M1", "M2", "M3", "M4")


def prioritize_jobs(
    model_names: Sequence[str],
    schedules: dict[str, list[list[Any]]] | None = None,
    only_primary_full: bool = False,
) -> list[tuple[str, Any, int]]:
    """Ordena execuções priorizando modelos confirmatórios em escala integral (semente primária)
    antes das sementes secundárias e subescalas (25k/50k), preservando 100% das execuções previstas."""
    sched_map = PLAN["schedules"] if schedules is None else schedules
    unique_models = list(dict.fromkeys(model_names))
    decorated: list[tuple[tuple[int, int, int, int], tuple[str, Any, int]]] = []
    for m_idx, m_name in enumerate(unique_models):
        raw_jobs = [["full", PRIMARY]] if only_primary_full else sched_map[m_name]
        for j_idx, (size, seed_raw) in enumerate(raw_jobs):
            seed = int(seed_raw)
            if size == "full" and seed == PRIMARY:
                if m_name in _PRIMARY_CONFIRMATORY_ORDER:
                    prio = (0, _PRIMARY_CONFIRMATORY_ORDER.index(m_name), m_idx, j_idx)
                elif m_name.startswith("controlled_"):
                    prio = (0, 100 + m_idx, m_idx, j_idx)
                elif m_name in _MAIN_FACTORIAL_ORDER:
                    prio = (1, _MAIN_FACTORIAL_ORDER.index(m_name), m_idx, j_idx)
                else:
                    prio = (2, m_idx, m_idx, j_idx)
            elif size == "full":
                prio = (3, 0 if m_name in _MAIN_FACTORIAL_ORDER else 1, m_idx, j_idx)
            else:
                prio = (4, 0 if m_name in _MAIN_FACTORIAL_ORDER else 1, m_idx, j_idx)
            decorated.append((prio, (m_name, size, seed)))
    decorated.sort(key=lambda item: item[0])
    return [job for _, job in decorated]


def _pkg_versions() -> dict[str, str]:
    pkgs = [
        "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "joblib",
        "matplotlib", "psutil", "filelock", "xgboost", "catboost", "lightgbm", "pennylane",
    ]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "not_installed"
    return out


def _archive_path(root: Path, task_key: str) -> Path:
    return stage.directory(root) / PLAN["notebooks"][task_key]["archive"]


def _write_verified_zip(dest: Path, items: dict[str, bytes | dict[str, Any] | list[Any]]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw: dict[str, bytes] = {}
    for k, v in items.items():
        raw[k] = bytes(v) if isinstance(v, (bytes, bytearray)) else base.packed(v)
    raw["manifest.json"] = base.packed({k: base.digest(b) for k, b in raw.items()})
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED) as zf:
            for k, b in raw.items():
                zf.writestr(k, b)
        # Verifica integridade do pacote recém-gravado antes do rename atômico
        read_verified_zip(pending)
        os.replace(pending, dest)
    finally:
        pending.unlink(missing_ok=True)
    return dest


def read_verified_zip(zip_source: Path | BytesIO) -> tuple[dict[str, Any], dict[str, bytes]]:
    with ZipFile(zip_source, "r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names or "report.json" not in names:
            raise ValueError("ZIP da Etapa 08 sem manifest.json ou report.json")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        files_raw: dict[str, bytes] = {}
        for name, expected_sha in manifest.items():
            if name not in names:
                raise ValueError(f"Membro ausente no ZIP: {name}")
            content = zf.read(name)
            if base.digest(content) != expected_sha:
                raise ValueError(f"SHA-256 interno divergente em {name}")
            files_raw[name] = content
        report = json.loads(files_raw["report.json"].decode("utf-8"))
        if report.get("manifest") != KEY:
            raise ValueError("Assinatura do manifesto da Etapa 08 divergente no ZIP importado")
        return report, files_raw


def _prepare_selected_partitions(root: Path, partitions: Sequence[str]) -> Path:
    private = root / "stage08_private"
    cache = root / "cache/fm12_v3"
    private.mkdir(parents=True, exist_ok=True)
    for part in partitions:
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


def _import_trained_models_from_zip(root: Path, zip_bytes_or_path: Path | BytesIO) -> int:
    report, files_raw = read_verified_zip(zip_bytes_or_path)
    if report.get("task") != "08_01_final_training":
        raise ValueError("O pacote enviado não corresponde a 08_01_final_training")
    restored = 0
    for member, data in files_raw.items():
        if member.startswith("trained_models/") and member.endswith(".joblib"):
            rel = member.removeprefix("trained_models/").removesuffix(".joblib")
            m_name, sz_seed = rel.split("__", 1)
            sz_str, seed_str = sz_seed.rsplit("_", 1)
            size_val: Any = "full" if sz_str == "full" else int(sz_str)
            seed_val = int(seed_str)
            t_sum = report.get("models", {}).get(m_name, {}).get(f"{size_val}_{seed_val}", {})
            n_tr_meta = int(t_sum.get("n_train", stage.PRIVATE_ROW_LIMIT))
            stage.assert_no_private_rows(
                joblib.load(BytesIO(data)),
                max_rows=min(stage.PRIVATE_ROW_LIMIT, max(128, n_tr_meta)),
            )
            dst = stage.trained_artifact_path(root, m_name, size_val, seed_val)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            prep.save_json(
                dst.with_suffix(".json"),
                {
                    "manifest": KEY,
                    "model": m_name,
                    "size": size_val,
                    "seed": seed_val,
                    "joblib_sha256": prep.data.sha256_file(dst),
                    "train_summary": t_sum,
                },
            )
            restored += 1
    return restored


def _ensure_trained_models_available(
    root: Path,
    private: Path,
    model_names: Sequence[str],
    only_primary_full: bool = False,
    upload_fn: Callable[[list[str]], dict[str, bytes]] | None = None,
) -> None:
    ordered_jobs = prioritize_jobs(model_names, PLAN["schedules"], only_primary_full=only_primary_full)
    missing: list[tuple[str, Any, int]] = []
    for m_name, size, seed in ordered_jobs:
        p = stage.trained_artifact_path(root, m_name, size, seed)
        meta_p = p.with_suffix(".json")
        ok = (
            p.exists()
            and meta_p.exists()
            and prep.read_json(meta_p).get("manifest") == KEY
            and prep.read_json(meta_p).get("joblib_sha256") == prep.data.sha256_file(p)
        )
        if not ok:
            missing.append((m_name, size, seed))
    if not missing:
        return

    z01 = _archive_path(root, "08_01_final_training")
    if z01.exists():
        _import_trained_models_from_zip(root, z01)
    elif upload_fn is not None:
        uploaded = upload_fn([PLAN["notebooks"]["08_01_final_training"]["archive"]])
        for content in uploaded.values():
            _import_trained_models_from_zip(root, BytesIO(content))
            z01.parent.mkdir(parents=True, exist_ok=True)
            z01.write_bytes(content)

    for m_name, size, seed in missing:
        stage.ensure_trained_artifact(root, private, m_name, size, seed)


def _score_partition_cached(
    root: Path,
    private: Path,
    model_name: str,
    size: Any,
    seed: int,
    part: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    part_dir = stage.directory(root) / "_partition_cache" / model_name / f"{size}_{seed}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pq_path = part_dir / f"{part}.parquet"
    meta_path = part_dir / f"{part}.json"
    with FileLock(str(part_dir / f"{part}.lock")):
        if pq_path.exists() and meta_path.exists():
            rec = prep.read_json(meta_path)
            if rec.get("manifest") == KEY and rec.get("parquet_sha256") == prep.data.sha256_file(pq_path):
                return pd.read_parquet(pq_path), rec
        trained = stage.ensure_trained_artifact(root, private, model_name, size, seed)
        preds, q_sum, c_sum, timings = stage.score_external_partitions(
            private, trained, parts=[part], with_adaptation_diagnostics=True
        )
        prep.write_table(preds, pq_path)
        rec = {
            "manifest": KEY,
            "model": model_name,
            "size": size,
            "seed": seed,
            "partition": part,
            "parquet_sha256": prep.data.sha256_file(pq_path),
            "quarters": q_sum,
            "cohorts": c_sum,
            "eval_timings": timings,
            "train": trained["train_summary"],
            "quantum_resources": PLAN["models"][model_name].get("quantum_resources", {}),
        }
        prep.save_json(meta_path, rec)
        _try_assemble_full_unit_predictions(root, model_name, size, seed)
        return preds, rec


def _try_assemble_full_unit_predictions(root: Path, model_name: str, size: Any, seed: int) -> bool:
    """Quando OOS, OOT e OOU já foram pontuados, consolida `predictions.parquet` e `metrics.json` compatíveis com `stage08_analysis.load`."""
    unit_dir = stage.directory(root) / model_name / f"{size}_{seed}"
    done = unit_dir / "metrics.json"
    dest_pq = unit_dir / "predictions.parquet"
    if done.exists() and dest_pq.exists() and prep.read_json(done).get("prediction_sha256") == prep.data.sha256_file(dest_pq):
        return True

    part_dir = stage.directory(root) / "_partition_cache" / model_name / f"{size}_{seed}"
    frames: list[pd.DataFrame] = []
    quarters_all: dict[str, Any] = {}
    cohorts_all: dict[str, Any] = {}
    feat_s = 0.0
    inf_s = 0.0
    train_info: dict[str, Any] = {}
    for part in ("OOS", "OOT", "OOU"):
        pq_p = part_dir / f"{part}.parquet"
        mt_p = part_dir / f"{part}.json"
        if not (pq_p.exists() and mt_p.exists()):
            return False
        rec = prep.read_json(mt_p)
        if rec.get("manifest") != KEY or rec.get("parquet_sha256") != prep.data.sha256_file(pq_p):
            return False
        frames.append(pd.read_parquet(pq_p))
        quarters_all.update(rec["quarters"])
        cohorts_all.update(rec["cohorts"])
        feat_s += float(rec["eval_timings"]["external_feature_extraction_seconds"])
        inf_s += float(rec["eval_timings"]["external_inference_seconds"])
        train_info = rec["train"]

    unit_dir.mkdir(parents=True, exist_ok=True)
    full_df = pd.concat(frames)
    prep.write_table(full_df, dest_pq)
    prep.save_json(
        done,
        {
            "model": model_name,
            "seed": seed,
            "size": size,
            "manifest": KEY,
            "metrics": quarters_all,
            "cohorts": cohorts_all,
            "train": train_info,
            "eval_timings": {
                "external_feature_extraction_seconds": round(feat_s, 6),
                "external_inference_seconds": round(inf_s, 6),
            },
            "prediction_sha256": prep.data.sha256_file(dest_pq),
            "cost": {"segundos": round(feat_s + inf_s, 4)},
            "environment": base.environment(unit_dir),
            "engine_manifest": KEY,
            "quantum_resources": PLAN["models"][model_name].get("quantum_resources", {}),
        },
    )
    return True


def _flatten_cohort_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        for coh, variants in rec.get("cohorts", {}).items():
            for var_name, met in variants.items():
                if not isinstance(met, dict):
                    continue
                scalar_met = {k: v for k, v in met.items() if isinstance(v, (int, float, np.number))}
                rows.append({
                    "model": rec["model"],
                    "size": rec["size"],
                    "seed": rec["seed"],
                    "cohort": coh,
                    "variant": var_name,
                    **scalar_met,
                })
    return pd.DataFrame(rows)


def _flatten_quarter_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        for q_key, q_obj in rec.get("quarters", {}).items():
            shift = q_obj.get("shift", {})
            sat = q_obj.get("angular_saturation", {})
            dp = q_obj.get("mean_abs_probability_change_vs_static")
            for var_name in ("raw", "sigmoid"):
                met = q_obj.get(var_name)
                if not isinstance(met, dict):
                    continue
                scalar_met = {k: v for k, v in met.items() if isinstance(v, (int, float, np.number))}
                rows.append({
                    "model": rec["model"],
                    "size": rec["size"],
                    "seed": rec["seed"],
                    "partition_quarter": q_key,
                    "variant": var_name,
                    **scalar_met,
                    "psi_max": shift.get("psi_max"),
                    "wasserstein_mean": shift.get("wasserstein_mean"),
                    "ks_mean": shift.get("ks_mean"),
                    "frac_abs_theta_gt_2rad": sat.get("frac_abs_theta_gt_2rad"),
                    "gradiente_angular_medio": sat.get("gradiente_angular_medio"),
                    "mean_abs_prob_change_vs_static": dp,
                })
    return pd.DataFrame(rows)


def run_notebook_task(
    task_key: str,
    root: Path,
    authorized: bool = False,
    upload_fn: Callable[[list[str]], dict[str, bytes]] | None = None,
) -> Path:
    """Executa uma das 12 tarefas modulares da Etapa 08 mediante homologação explícita."""
    if not authorized:
        raise PermissionError(
            "Execução da Etapa 08 bloqueada: aguardar conferência do manifesto configs/stage08_manifest.json e homologação expressa da conversa principal."
        )
    if task_key not in PLAN["notebooks"]:
        raise ValueError(f"Tarefa desconhecida: {task_key!r}")
    stage.verify()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    nb_meta = PLAN["notebooks"][task_key]
    dest_zip = _archive_path(root, task_key)
    env_info = base.environment(root)
    dep_versions = _pkg_versions()

    with prep.data.meter() as wall_cost:
        if task_key == "08_01_final_training":
            private = _prepare_selected_partitions(root, ["TRAIN"])
            target_models = (
                PLAN["model_groups"]["core_static"]
                + PLAN["model_groups"]["core_adaptive"]
                + PLAN["model_groups"]["ablation"]
            )
            models_report: dict[str, dict[str, Any]] = {m_name: {} for m_name in target_models}
            extra_items: dict[str, Any] = {}
            train_rows: list[dict[str, Any]] = []
            for m_name, size, seed in prioritize_jobs(target_models, PLAN["schedules"]):
                stage.ensure_trained_artifact(root, private, m_name, size, seed)
                p_job = stage.trained_artifact_path(root, m_name, size, seed)
                t_sum = prep.read_json(p_job.with_suffix(".json"))["train_summary"]
                key = f"{size}_{seed}"
                models_report[m_name][key] = t_sum
                extra_items[f"trained_models/{m_name}__{size}_{seed}.joblib"] = p_job.read_bytes()
                train_rows.append({
                    "model": m_name,
                    "size": size,
                    "seed": seed,
                    "n_train": t_sum["n_train"],
                    "positives_train": t_sum["positives_train"],
                    "oof_AP_raw": t_sum["oof_metrics"]["raw"]["AP"],
                    "oof_Brier_raw": t_sum["oof_metrics"]["raw"]["Brier"],
                    "oof_AP_sigmoid": t_sum["oof_metrics"]["sigmoid"]["AP"],
                    "oof_Brier_sigmoid": t_sum["oof_metrics"]["sigmoid"]["Brier"],
                    "solver": t_sum["solver_convergence"].get("solver"),
                    "n_iter_max": t_sum["solver_convergence"].get("n_iter_max"),
                    "converged": t_sum["solver_convergence"].get("converged"),
                    **t_sum["timings"],
                })
            extra_items["train_metrics.csv"] = pd.DataFrame(train_rows).to_csv(index=False).encode("utf-8")
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "models": models_report,
                "solver_policy": PLAN["solver_policy"],
            }

        elif task_key in (
            "08_02_oos_retrospective",
            "08_03_oot_static",
            "08_04_oot_adaptive",
            "08_05_oou_static",
            "08_06_oou_adaptive",
            "08_07_adaptation_ablation",
        ):
            spec_map = {
                "08_02_oos_retrospective": (
                    ["TRAIN", "OOS"],
                    ["OOS"],
                    PLAN["model_groups"]["core_static"] + PLAN["model_groups"]["core_adaptive"],
                ),
                "08_03_oot_static": (["TRAIN", "OOT"], ["OOT"], PLAN["model_groups"]["core_static"]),
                "08_04_oot_adaptive": (["TRAIN", "OOT"], ["OOT"], PLAN["model_groups"]["core_adaptive"]),
                "08_05_oou_static": (["TRAIN", "OOU"], ["OOU"], PLAN["model_groups"]["core_static"]),
                "08_06_oou_adaptive": (["TRAIN", "OOT", "OOU"], ["OOU"], PLAN["model_groups"]["core_adaptive"]),
                "08_07_adaptation_ablation": (
                    ["TRAIN", "OOS", "OOT", "OOU"],
                    ["OOS", "OOT", "OOU"],
                    PLAN["model_groups"]["ablation"] + ["controlled_M2", "controlled_M4"],
                ),
            }
            req_parts, eval_parts, target_models = spec_map[task_key]
            private = _prepare_selected_partitions(root, req_parts)
            _ensure_trained_models_available(root, private, target_models, upload_fn=upload_fn)
            records: list[dict[str, Any]] = []
            for m_name, size, seed in prioritize_jobs(target_models, PLAN["schedules"]):
                for part in eval_parts:
                    _, rec = _score_partition_cached(root, private, m_name, size, seed, part)
                    records.append(rec)
            extra_items = {
                "cohorts.csv": _flatten_cohort_rows(records).to_csv(index=False).encode("utf-8"),
                "quarters.csv": _flatten_quarter_rows(records).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "evaluated_partitions": eval_parts,
                "records": records,
            }

        elif task_key == "08_08_delayed_supervised_update":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"])
            targets_upd = PLAN["model_groups"]["delayed_update_targets"]
            _ensure_trained_models_available(root, private, targets_upd, only_primary_full=True, upload_fn=upload_fn)
            for m_name in targets_upd:
                for part in ("OOS", "OOT", "OOU"):
                    _score_partition_cached(root, private, m_name, "full", PRIMARY, part)
            upd_res = analysis.delayed_detailed(root, targets_upd)
            extra_items = {
                "F5_delayed_update.csv": pd.DataFrame(upd_res["F5_all_models"]).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "delayed_update": upd_res,
            }

        elif task_key == "08_09_statistical_inference":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"])
            needed_models = (
                PLAN["model_groups"]["core_static"]
                + PLAN["model_groups"]["core_adaptive"]
                + PLAN["model_groups"]["ablation"]
            )
            _ensure_trained_models_available(root, private, needed_models, only_primary_full=True, upload_fn=upload_fn)
            for m_name in needed_models:
                if not (stage.directory(root) / m_name / f"full_{PRIMARY}" / "predictions.parquet").exists():
                    for part in ("OOS", "OOT", "OOU"):
                        _score_partition_cached(root, private, m_name, "full", PRIMARY, part)

            inf_results = {name: analysis.analyze(root, name) for name in PLAN["analysis"]}
            f1_rows: list[dict[str, Any]] = []
            for c_name, c_obj in inf_results["F1"]["primary"].items():
                for met_name, met_obj in c_obj["metrics"].items():
                    f1_rows.append({
                        "contraste": c_name,
                        "metrica": met_name,
                        "estimativa_orientada": met_obj["estimate"],
                        "ic95_inf": met_obj["descriptive_ci95"][0],
                        "ic95_sup": met_obj["descriptive_ci95"][1],
                        "margem_v1_2": met_obj["margin"],
                        "p_bruto_superioridade": met_obj["superiority"]["p"],
                        "p_holm_superioridade": met_obj["superiority"]["p_holm"],
                        "rejeita_H0_superioridade": met_obj["superiority"]["rejeita_H0"],
                        "p_bruto_nao_inferioridade": met_obj["noninferiority"]["p"],
                        "p_holm_nao_inferioridade": met_obj["noninferiority"]["p_holm"],
                        "rejeita_H0_nao_inferioridade": met_obj["noninferiority"]["rejeita_H0"],
                        "categoria_conjunta": c_obj["category"],
                        "sucesso_confirmatorio": c_obj["success"],
                    })
            extra_items = {
                "F1_confirmatory_v1_2.csv": pd.DataFrame(f1_rows).to_csv(index=False).encode("utf-8"),
                "F2_static_controls.csv": pd.DataFrame(inf_results["F2"]).to_csv(index=False).encode("utf-8"),
                "F3_adaptation_variants.csv": pd.DataFrame(inf_results["F3"]).to_csv(index=False).encode("utf-8"),
                "F5_delayed_update.csv": pd.DataFrame(inf_results["F5"]).to_csv(index=False).encode("utf-8"),
                "TOST_exploratory.csv": pd.DataFrame(inf_results["tost"]).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "margins_v1_2": PLAN["margins"]["primary"],
                "inference": inf_results,
            }

        elif task_key == "08_11_exploratory_075":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"])
            exp_models = PLAN["model_groups"]["exploratory_075"]
            records = []
            for m_name in exp_models:
                stage.ensure_trained_artifact(root, private, m_name, "full", PRIMARY)
                for part in ("OOS", "OOT", "OOU"):
                    _, rec = _score_partition_cached(root, private, m_name, "full", PRIMARY, part)
                    records.append(rec)
            extra_items = {
                "exploratory_075_cohorts.csv": _flatten_cohort_rows(records).to_csv(index=False).encode("utf-8"),
                "exploratory_075_quarters.csv": _flatten_quarter_rows(records).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "role": "familia_exploratoria_separada_da_inferencia_confirmatoria",
                "lock_payload_sha256": PLAN["lock_payload_sha256"],
                "records": records,
            }

        elif task_key == "08_12_quantum_noise_sensitivity":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOT", "OOU"])
            noise_res = analysis.run_quantum_noise_sensitivity(private)
            extra_items = {
                "quantum_noise_sensitivity.csv": pd.DataFrame(noise_res["rows"]).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "complete",
                "manifest": KEY,
                "noise_sensitivity": noise_res,
            }

        elif task_key == "08_10_consolidation":
            return consolidate_stage08(root, authorized=authorized, upload_fn=upload_fn)

        else:
            raise ValueError(task_key)

    summary_md = (
        f"# QuantumCredit · Etapa 08 · `{task_key}`\n\n"
        f"- **Status:** `{report['status']}`\n"
        f"- **Manifesto (`SHA-256`):** `{KEY}`\n"
        f"- **Tempo total (s):** `{wall_cost['segundos']}` | **RSS pico (MiB):** `{wall_cost['rss_pico_mib']}`\n"
        f"- **Descrição:** {nb_meta['description']}\n"
    )
    report.update({
        "cost": wall_cost,
        "environment": env_info,
        "dependencies": dep_versions,
        "seeds": PLAN["protocol"]["seeds"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "errors_and_limitations": [
            "Resultados de AP e Brier entre coortes com prevalências distintas não devem ser comparados em escala bruta.",
            "Simulação quântica realizada analiticamente em CPU; sem execução em QPU física nem alegação de vantagem quântica.",
        ],
    })
    return _write_verified_zip(dest_zip, {"report.json": report, "resumo.md": summary_md.encode("utf-8"), **extra_items})


def consolidate_stage08(
    root: Path,
    authorized: bool = False,
    upload_fn: Callable[[list[str]], dict[str, bytes]] | None = None,
) -> Path:
    """Importa os 11 ZIPs agregados da Etapa 08 SEM repetir treinamentos e gera o pacote final."""
    if not authorized:
        raise PermissionError("Consolidação da Etapa 08 bloqueada antes da homologação expressa da conversa principal.")
    stage.verify()
    root = Path(root)
    loaded_reports: dict[str, dict[str, Any]] = {}
    loaded_files: dict[str, dict[str, bytes]] = {}
    input_zip_hashes: dict[str, str] = {}

    missing_tasks: list[str] = []
    for t_key in UPSTREAM_FOR_CONSOLIDATION:
        zp = _archive_path(root, t_key)
        if zp.exists():
            rep, f_raw = read_verified_zip(zp)
            if rep.get("task") != t_key or rep.get("status") != "complete":
                raise ValueError(f"ZIP inválido ou incompleto para {t_key}")
            loaded_reports[t_key] = rep
            loaded_files[t_key] = f_raw
            input_zip_hashes[t_key] = prep.data.sha256_file(zp)
        else:
            missing_tasks.append(t_key)

    if missing_tasks and upload_fn is not None:
        needed_names = [PLAN["notebooks"][k]["archive"] for k in missing_tasks]
        for content in upload_fn(needed_names).values():
            rep, f_raw = read_verified_zip(BytesIO(content))
            t_key = rep.get("task", "")
            if t_key not in missing_tasks or rep.get("status") != "complete":
                raise ValueError(f"ZIP enviado inesperado ou incompleto: {t_key!r}")
            zp = _archive_path(root, t_key)
            zp.parent.mkdir(parents=True, exist_ok=True)
            zp.write_bytes(content)
            loaded_reports[t_key] = rep
            loaded_files[t_key] = f_raw
            input_zip_hashes[t_key] = prep.data.sha256_file(zp)

    still_missing = sorted(set(UPSTREAM_FOR_CONSOLIDATION) - set(loaded_reports))
    if still_missing:
        raise ValueError(f"Consolidação requer os 11 ZIPs anteriores; ausentes: {still_missing}")

    with prep.data.meter() as wall_cost:
        all_records: list[dict[str, Any]] = []
        for t_key in (
            "08_02_oos_retrospective",
            "08_03_oot_static",
            "08_04_oot_adaptive",
            "08_05_oou_static",
            "08_06_oou_adaptive",
            "08_07_adaptation_ablation",
        ):
            all_records.extend(loaded_reports[t_key]["records"])

        df_cohorts = _flatten_cohort_rows(all_records).drop_duplicates(
            subset=["model", "size", "seed", "cohort", "variant"]
        )
        df_quarters = _flatten_quarter_rows(all_records).drop_duplicates(
            subset=["model", "size", "seed", "partition_quarter", "variant"]
        )
        df_exp_cohorts = _flatten_cohort_rows(loaded_reports["08_11_exploratory_075"]["records"]).drop_duplicates(
            subset=["model", "size", "seed", "cohort", "variant"]
        )
        df_f1 = pd.read_csv(BytesIO(loaded_files["08_09_statistical_inference"]["F1_confirmatory_v1_2.csv"]))
        df_noise = pd.read_csv(BytesIO(loaded_files["08_12_quantum_noise_sensitivity"]["quantum_noise_sensitivity.csv"]))
        df_train = pd.read_csv(BytesIO(loaded_files["08_01_final_training"]["train_metrics.csv"]))

        cost_rows = [
            {
                "task": tk,
                "archive": PLAN["notebooks"][tk]["archive"],
                "sha256": input_zip_hashes[tk],
                "wall_seconds": loaded_reports[tk].get("cost", {}).get("segundos"),
                "peak_rss_mib": loaded_reports[tk].get("cost", {}).get("rss_pico_mib"),
            }
            for tk in UPSTREAM_FOR_CONSOLIDATION
        ]
        df_costs = pd.DataFrame(cost_rows)

        charts = _build_consolidation_charts(all_records, df_cohorts, df_f1, df_noise)
        rq_answers = _answer_research_questions(loaded_reports["08_09_statistical_inference"]["inference"], df_cohorts, df_costs)
        report_md = _render_stage08_report_md(
            df_cohorts=df_cohorts,
            df_f1=df_f1,
            df_exp=df_exp_cohorts,
            df_noise=df_noise,
            df_costs=df_costs,
            rq_answers=rq_answers,
            input_hashes=input_zip_hashes,
        )

    consolidated_report = {
        "task": "08_10_consolidation",
        "status": "complete",
        "manifest": KEY,
        "input_zip_sha256": input_zip_hashes,
        "research_questions": rq_answers,
        "confirmatory_F1": loaded_reports["08_09_statistical_inference"]["inference"]["F1"],
        "cost": wall_cost,
        "environment": base.environment(root),
        "dependencies": _pkg_versions(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    items: dict[str, Any] = {
        "report.json": consolidated_report,
        "resumo.md": report_md.encode("utf-8"),
        "STAGE_08_REPORT.md": report_md.encode("utf-8"),
        "tabelas/metricas_coortes.csv": df_cohorts.to_csv(index=False).encode("utf-8"),
        "tabelas/metricas_trimestrais.csv": df_quarters.to_csv(index=False).encode("utf-8"),
        "tabelas/metricas_treino_oof.csv": df_train.to_csv(index=False).encode("utf-8"),
        "tabelas/inferencia_confirmatoria_F1.csv": df_f1.to_csv(index=False).encode("utf-8"),
        "tabelas/F2_controles_estaticos.csv": loaded_files["08_09_statistical_inference"]["F2_static_controls.csv"],
        "tabelas/F3_variantes_adaptacao.csv": loaded_files["08_09_statistical_inference"]["F3_adaptation_variants.csv"],
        "tabelas/F5_atualizacao_defasada.csv": loaded_files["08_08_delayed_supervised_update"]["F5_delayed_update.csv"],
        "tabelas/TOST_exploratorio.csv": loaded_files["08_09_statistical_inference"]["TOST_exploratory.csv"],
        "tabelas/familia_exploratoria_075.csv": df_exp_cohorts.to_csv(index=False).encode("utf-8"),
        "tabelas/sensibilidade_ruido_quantico.csv": df_noise.to_csv(index=False).encode("utf-8"),
        "tabelas/custos_computacionais.csv": df_costs.to_csv(index=False).encode("utf-8"),
        **charts,
    }
    return _write_verified_zip(_archive_path(root, "08_10_consolidation"), items)


def _build_consolidation_charts(
    all_records: list[dict[str, Any]],
    df_cohorts: pd.DataFrame,
    df_f1: pd.DataFrame,
    df_noise: pd.DataFrame,
) -> dict[str, bytes]:
    charts: dict[str, bytes] = {}

    # 1) Curvas PR e de calibração em OOT 2018Q2-Q4 (controlled_M1..M4)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    focus_models = ["controlled_M1", "controlled_M2", "controlled_M3", "controlled_M4"]
    for rec in all_records:
        if rec["model"] in focus_models and rec["size"] == "full" and rec["seed"] == PRIMARY:
            coh = rec.get("cohorts", {}).get("OOT_2018Q2_Q4_confirmatory", {}).get("raw", {})
            if "pr" in coh:
                axes[0].plot(coh["pr"]["recall"], coh["pr"]["precision"], label=rec["model"])
            if "reliability" in coh:
                axes[1].plot(coh["reliability"]["predicted"], coh["reliability"]["observed"], marker="o", label=rec["model"])
    axes[0].set(title="Precision-Recall · OOT 2018Q2–Q4 (Confirmatória)", xlabel="Recall", ylabel="Precision")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot([0, 0.15], [0, 0.15], "k--", alpha=0.4)
    axes[1].set(title="Calibração · OOT 2018Q2–Q4 (Probabilidades Originais)", xlabel="Predito", ylabel="Observado")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    b1 = BytesIO()
    fig.savefig(b1, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/curvas_pr_calibracao_oot.png"] = b1.getvalue()

    # 2) Forest plot confirmatório F1 (C1-C8)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for idx_m, (met, title) in enumerate([("average_precision", "Melhoria Orientada em AP"), ("brier_score", "Melhoria Orientada em Brier")]):
        sub = df_f1[df_f1["metrica"] == met].reset_index(drop=True)
        y_pos = np.arange(len(sub))
        axes[idx_m].axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        if not sub.empty:
            margin_v = float(sub["margem_v1_2"].iloc[0])
            axes[idx_m].axvline(-margin_v, color="crimson", linestyle=":", linewidth=0.9, label="-Margem NI")
            err_low = sub["estimativa_orientada"] - sub["ic95_inf"]
            err_high = sub["ic95_sup"] - sub["estimativa_orientada"]
            axes[idx_m].errorbar(sub["estimativa_orientada"], y_pos, xerr=[err_low, err_high], fmt="o")
            axes[idx_m].set_yticks(y_pos)
            axes[idx_m].set_yticklabels([c.split("_")[0] for c in sub["contraste"]], fontsize=8)
        axes[idx_m].set_title(f"{title} (OOT 2018Q2–Q4)")
        axes[idx_m].grid(alpha=0.3)
    fig.tight_layout()
    b2 = BytesIO()
    fig.savefig(b2, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/forest_plot_confirmatorio_F1.png"] = b2.getvalue()

    # 3) Trajetória temporal (AP Lift sobre prevalência e BSS vs climatologia da coorte)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    coh_order = ["OOS_2016Q1_Q4_retrospective", "OOT_2018Q1_zero_lag_sensitivity", "OOT_2018Q2_Q4_confirmatory", "OOU_2019_all"]
    sub_c = df_cohorts[
        (df_cohorts["model"].isin(focus_models))
        & (df_cohorts["size"] == "full")
        & (df_cohorts["seed"] == PRIMARY)
        & (df_cohorts["variant"] == "raw")
    ]
    for m_name, grp in sub_c.groupby("model"):
        ordered = grp.set_index("cohort").reindex(coh_order).dropna(subset=["AP"])
        if not ordered.empty:
            axes[0].plot(ordered.index, ordered["ap_lift_over_prevalence"], marker="o", label=m_name)
            axes[1].plot(ordered.index, ordered["brier_skill_score_vs_cohort_climatology"], marker="s", label=m_name)
    for ax, ttl, yl in [
        (axes[0], "Lift (AP / Prevalência) por Coorte", "AP / Prevalência"),
        (axes[1], "Brier Skill Score (vs. Climatologia da Coorte)", "BSS"),
    ]:
        ax.set_title(ttl)
        ax.set_ylabel(yl)
        ax.tick_params(axis="x", rotation=18, labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    b3 = BytesIO()
    fig.savefig(b3, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/trajetoria_temporal_coortes.png"] = b3.getvalue()

    # 4) Sensibilidade a ruído quântico (6q)
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    sub_n = df_noise[(df_noise["qubits"] == 6) & (df_noise["coorte"] == "OOT_2018Q2_Q4") & (df_noise["shots"] == 0)]
    for ch, grp in sub_n.groupby("canal"):
        if ch == "noiseless":
            continue
        g_ord = grp.sort_values("nivel_ruido")
        ax.plot(g_ord["nivel_ruido"], g_ord["AP_hibrido"], marker="o", label=ch)
    base_nl = sub_n[sub_n["canal"] == "noiseless"]
    if not base_nl.empty:
        ax.axhline(float(base_nl["AP_hibrido"].iloc[0]), color="black", linestyle="--", label="noiseless (6q)")
    ax.set(title="Sensibilidade a Ruído Quântico Kraus · QFM_NC_2L (6q, OOT 2018Q2–Q4)", xlabel="Nível de ruído por porta", ylabel="AP (subamostra 2.048)")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    b4 = BytesIO()
    fig.savefig(b4, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/sensibilidade_ruido_quantico.png"] = b4.getvalue()
    return charts


def _answer_research_questions(
    inf: dict[str, Any],
    df_cohorts: pd.DataFrame,
    df_costs: pd.DataFrame,
) -> dict[str, str]:
    f1 = inf["F1"]["primary"]
    c1, c2, c3, c4, c5, c6, c7, c8 = [
        f1[k] for k in (
            "C1_adaptacao_classica_M2_vs_M1",
            "C2_adaptacao_hibrida_M4_vs_M3",
            "C3_representacao_estatica_M3_vs_M1",
            "C4_representacao_adaptativa_M4_vs_M2",
            "C5_interacao_(M4-M3)-(M2-M1)",
            "C6_especificidade_M4_vs_R4a_RBF",
            "C7_especificidade_M4_vs_R5a_Poly",
            "C8_especificidade_M4_vs_R7a_SemEmaranhamento",
        )
    ]
    spec_ok = all(x["success"] for x in (c4, c6, c7, c8))
    total_s = float(df_costs["wall_seconds"].fillna(0.0).sum())
    max_rss = float(df_costs["peak_rss_mib"].fillna(0.0).max())
    return {
        "RQ1_informacao_preditiva_quantica": (
            f"Em OOT 2018Q2-Q4 (desenho controlado v1.2), M3 vs M1 classificou-se como '{c3['category']}' (sucesso={c3['success']}) "
            f"e M4 vs M2 como '{c4['category']}' (sucesso={c4['success']}). Especificidade conjunta frente a RBF (C6='{c6['category']}'), "
            f"polinomial (C7='{c7['category']}') e sem emaranhamento (C8='{c8['category']}'): {'atendida' if spec_ok else 'não atendida'}."
        ),
        "RQ2_degradacao_temporal": (
            "Comparando métricas normalizadas pela prevalência (AP/prevalência e Brier Skill Score) entre OOS 2016, OOT 2018Q2-Q4 e OOU 2019Q1-Q4, "
            "observa-se variação substancial de calibração (Brier Skill Score vs prior histórico de TRAIN torna-se negativo sob o salto de prevalência de OOU 2019Q2-Q4), "
            "sem interpretar variações brutas de AP entre coortes de prevalência distinta como melhora ou degradação direta."
        ),
        "RQ3_adaptacao_reduz_degradacao": (
            f"Na coorte confirmatória OOT 2018Q2-Q4, a adaptação causal suavizada E2 obteve C1 (M2 vs M1) = '{c1['category']}' (sucesso={c1['success']}) "
            f"e C2 (M4 vs M3) = '{c2['category']}' (sucesso={c2['success']})."
        ),
        "RQ4_interacao_adaptacao_quantica": (
            f"O contraste de interação fatorial C5 = (M4 - M3) - (M2 - M1) classificou-se como '{c5['category']}' "
            f"(ΔAP orientado = {c5['metrics']['average_precision']['estimate']:.6f}, p_Holm = {c5['metrics']['average_precision']['superiority']['p_holm']:.4f}; "
            f"ΔBrier orientado = {c5['metrics']['brier_score']['estimate']:.8f}, p_Holm = {c5['metrics']['brier_score']['superiority']['p_holm']:.4f})."
        ),
        "RQ5_custo_computacional": (
            f"Soma dos tempos de parede dos 11 pacotes modulares no Google Colab: {total_s:.2f} s; pico máximo de memória RSS: {max_rss:.1f} MiB, "
            "com extração analítica statevector em CPU para 6 qubits (64 amplitudes) sem recalcular circuitos durante as 2.000 réplicas de bootstrap."
        ),
    }


def _render_stage08_report_md(
    df_cohorts: pd.DataFrame,
    df_f1: pd.DataFrame,
    df_exp: pd.DataFrame,
    df_noise: pd.DataFrame,
    df_costs: pd.DataFrame,
    rq_answers: dict[str, str],
    input_hashes: dict[str, str],
) -> str:
    oot_main = df_cohorts[
        (df_cohorts["cohort"] == "OOT_2018Q2_Q4_confirmatory")
        & (df_cohorts["size"] == "full")
        & (df_cohorts["seed"] == PRIMARY)
        & (df_cohorts["variant"] == "raw")
    ][["model", "AP", "roc_auc", "Brier", "log_loss", "ap_lift_over_prevalence", "f1_at_train_threshold"]]

    exp_oot = df_exp[
        (df_exp["cohort"] == "OOT_2018Q2_Q4_confirmatory")
        & (df_exp["variant"] == "raw")
    ][["model", "AP", "roc_auc", "Brier", "log_loss"]]

    lines = [
        "# QuantumCredit — Relatório Científico Consolidado da Etapa 08 (`STAGE_08_REPORT.md`)",
        "",
        f"- **Manifesto Congelado (`SHA-256`):** `{KEY}`",
        f"- **Protocolo e Emenda:** `v1.1` + Emenda Estatística `v1.2` (duas famílias Holm de 16 testes a `α = 0,025`; margens `δ_AP = 0.0021637807535738363`, `δ_Brier = 0.0000108321018820131`)",
        "",
        "## 1. Respostas Objetivas às Perguntas de Pesquisa",
        "",
    ]
    for k, ans in rq_answers.items():
        lines.append(f"- **{k}:** {ans}")
    lines.extend([
        "",
        "## 2. Inferência Confirmatória Principal (`F1` · `OOT 2018Q2–Q4` · Desenho `controlled_` · Probabilidades Originais)",
        "",
        "```text",
        df_f1.to_string(index=False) if not df_f1.empty else "Sem linhas",
        "```",
        "",
        "## 3. Desempenho na Coorte Confirmatória `OOT 2018Q2–Q4` (`full`, Semente `202603`, `raw`)",
        "",
        "```text",
        oot_main.to_string(index=False) if not oot_main.empty else "Sem linhas",
        "```",
        "",
        "## 4. Família Exploratória Homologada da Etapa 07.5 e Controles do `q4_lock.json` (Separada de `F1`)",
        "",
        "```text",
        exp_oot.to_string(index=False) if not exp_oot.empty else "Sem linhas",
        "```",
        "",
        "## 5. Sensibilidade Complementar a Ruído Quântico Kraus e Shots Finitos (Escala Reduzida)",
        "",
        "```text",
        df_noise.head(30).to_string(index=False) if not df_noise.empty else "Sem linhas",
        "```",
        "",
        "## 6. Custos Computacionais e Assinaturas `SHA-256` dos 11 Pacotes Importados",
        "",
        "```text",
        df_costs.to_string(index=False),
        "```",
        "",
        "## 7. Divulgação Metodológica e Limitações",
        "",
        "- **Simetria do otimizador:** Na família confirmatória (`controlled_*`), todos os modelos usam `LogisticRegression(C=0.1, l1_ratio=0, solver='lbfgs', max_iter=1500)` com rejeição estrita de `ConvergenceWarning`. O orçamento estendido `m4_solver_budget` usado na consolidação exploratória `07.5.13` fica documentado e não altera a simetria confirmatória.",
        "- **Não equivalência:** Ausência de significância estatística é classificada como `inconclusivo`, jamais como equivalência.",
        "- **Escopo físico e causal:** Todos os circuitos foram simulados classicamente em CPU; mudanças em `OOU` (2019→2020) não são atribuídas causalmente à pandemia nem tratadas isoladamente como prova de *concept drift*; a atualização supervisionada defasada (`2018Q1 → 2019Q3–Q4`) não dispõe de desfechos de 2020.",
        "",
    ])
    return "\n".join(lines)


def colab_entry(
    task_key: str,
    repo_root: Path,
    persistent: bool = False,
    authorized: bool = False,
    use_isolated_075_env: bool = False,
) -> Path:
    """Ponto de entrada padronizado chamado pelos 12 notebooks do Google Colab."""
    if not authorized:
        raise PermissionError(
            "AVALIAÇÃO EXTERNA BLOQUEADA: A Etapa 08 está preparada, mas sua execução no Colab exige homologação expressa do manifesto pela conversa principal (defina AUTHORIZED_BY_MAIN_CONVERSATION = True somente após autorização)."
        )
    from google.colab import drive, files

    work_root = Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        work_root = Path("/content/drive/MyDrive/QuantumCredit")

    if use_isolated_075_env:
        venv = repo_root.parent / (repo_root.name + "_env08")
        py = venv / "bin/python"
        if not py.is_file():
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(venv)], check=True)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "--python", str(py), "install", "--disable-pip-version-check",
                "-r", str(repo_root / "configs/stage075_requirements.txt"),
            ],
            check=True,
        )
        with TemporaryDirectory() as tmp:
            ex = Path(tmp)
            cmd = [str(py), "-u", str(repo_root / "src/stage08_colab.py"), task_key, str(work_root), tmp, "--homologada"]
            res = subprocess.run(cmd, cwd=repo_root)
            if res.returncode == 75 and (ex / "missing.json").exists():
                needed = json.loads((ex / "missing.json").read_text(encoding="utf-8"))
                print("Envie os ZIPs necessários:", needed)
                for idx, content in enumerate(files.upload().values()):
                    (ex / f"upload_{idx}.zip").write_bytes(content)
                subprocess.run(cmd, cwd=repo_root, check=True)
            else:
                res.check_returncode()
            archive = Path(json.loads((ex / "archive.json").read_text(encoding="utf-8")))
            files.download(str(archive))
            return archive

    def _colab_upload(needed: list[str]) -> dict[str, bytes]:
        print("Importe os pacotes ZIP necessários:", needed)
        return dict(files.upload())

    archive = run_notebook_task(task_key, work_root, authorized=True, upload_fn=_colab_upload)
    print("Pacote gerado e verificado:", archive)
    files.download(str(archive))
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task_key")
    parser.add_argument("root", type=Path)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--homologada", action="store_true")
    args = parser.parse_args()

    def _cli_upload(needed: list[str]) -> dict[str, bytes]:
        found = sorted(args.exchange.glob("upload_*.zip"))
        if not found:
            (args.exchange / "missing.json").write_text(json.dumps(needed), encoding="utf-8")
            raise SystemExit(75)
        return {p.name: p.read_bytes() for p in found}

    out_zip = run_notebook_task(args.task_key, args.root, authorized=args.homologada, upload_fn=_cli_upload)
    (args.exchange / "archive.json").write_text(json.dumps(str(out_zip)), encoding="utf-8")
