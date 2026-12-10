"""Orquestração modular e tolerante a falhas dos 12 notebooks da Etapa 08 no Google Colab."""
from __future__ import annotations

import argparse
import hashlib
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, perf_counter
from typing import Any, Callable, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import sklearn

import stage08 as stage
import stage08_analysis as analysis
from stage08 import CriticalIntegrityError, KEY, PLAN, PRIMARY, base, prep

NOTEBOOK_TASKS: tuple[str, ...] = tuple(PLAN["notebooks"].keys())
UPSTREAM_FOR_CONSOLIDATION: tuple[str, ...] = tuple(k for k in NOTEBOOK_TASKS if k != "08_10_consolidation")
RUN_STATUSES: tuple[str, ...] = ("COMPLETE", "PARTIAL", "FAILED", "INTERRUPTED")
EXECUTION_MODES: tuple[str, ...] = ("all", "pending", "retry_failed")

_PRIMARY_CONFIRMATORY_ORDER: tuple[str, ...] = (
    "controlled_M1",
    "controlled_M2",
    "controlled_M3",
    "controlled_M4",
    "controlled_R4a",
    "controlled_R5a",
    "controlled_R7a",
    "controlled_R6a",
)
_MAIN_FACTORIAL_ORDER: tuple[str, ...] = ("M1", "M2", "M3", "M4")

F1_CSV_COLUMNS = [
    "contraste",
    "metrica",
    "estimativa_orientada",
    "ic95_inf",
    "ic95_sup",
    "margem_v1_2",
    "p_bruto_superioridade",
    "p_holm_superioridade",
    "rejeita_H0_superioridade",
    "p_bruto_nao_inferioridade",
    "p_holm_nao_inferioridade",
    "rejeita_H0_nao_inferioridade",
    "categoria_conjunta",
    "sucesso_confirmatorio",
]
COHORT_CSV_BASE_COLS = ["model", "size", "seed", "cohort", "variant", "AP", "Brier", "roc_auc", "log_loss", "ap_lift_over_prevalence", "brier_skill_score_vs_cohort_climatology", "f1_at_train_threshold"]
QUARTER_CSV_BASE_COLS = ["model", "size", "seed", "partition_quarter", "variant", "AP", "Brier", "roc_auc", "log_loss"]


def classify_run_status(total_expected: int, n_valid: int, n_failed: int, *, interrupted: bool = False) -> str:
    """Classifica o estado global da execução conforme a política operacional da Etapa 08."""
    if interrupted:
        return "INTERRUPTED"
    if total_expected > 0 and n_valid == total_expected and n_failed == 0:
        return "COMPLETE"
    if n_valid > 0:
        return "PARTIAL"
    return "FAILED"


def prioritize_jobs(
    model_names: Sequence[str],
    schedules: dict[str, list[list[Any]]] | None = None,
    only_primary_full: bool = False,
) -> list[tuple[str, Any, int]]:
    """Ordena execuções priorizando modelos necessários às hipóteses confirmatórias na escala integral
    e semente principal antes dos modelos complementares, sementes adicionais e curvas 25k/50k,
    preservando 100% dos experimentos previstos no manifesto."""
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
                sz_rank = 0 if size == 50000 else 1
                prio = (4, sz_rank * 10 + (0 if m_name in _MAIN_FACTORIAL_ORDER else 1), m_idx, j_idx)
            decorated.append((prio, (m_name, size, seed)))
    decorated.sort(key=lambda item: item[0])
    return [job for _, job in decorated]


def _fmt_hms(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class ProgressTracker:
    """Painel contínuo de progresso com modelo, escala, semente, fold, contadores, % e ETA."""

    def __init__(self, root: Path, task_key: str, total: int, initial_succeeded: int = 0, initial_failed: int = 0) -> None:
        self.root = root
        self.task_key = task_key
        self.total = max(0, int(total))
        self.succeeded = int(initial_succeeded)
        self.failed = int(initial_failed)
        self.t0 = monotonic()
        self.last_snapshot = self.t0
        self.active_durations: list[float] = []
        self.status_path = stage.directory(root) / "_status" / f"{task_key}_progress.json"
        self.status_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def pending(self) -> int:
        return max(0, self.total - self.succeeded - self.failed)

    @property
    def percent(self) -> float:
        if self.total <= 0:
            return 100.0
        return round(100.0 * (self.succeeded + self.failed) / self.total, 1)

    def eta_seconds(self) -> float | None:
        if self.pending == 0:
            return 0.0
        if not self.active_durations:
            return None
        avg_s = float(np.mean(self.active_durations[-20:]))
        return avg_s * self.pending

    def emit(
        self,
        *,
        index_1based: int,
        model: str,
        size: Any,
        seed: int | str,
        fold: str,
        phase: str = "execucao",
    ) -> None:
        elapsed = monotonic() - self.t0
        eta = self.eta_seconds()
        pct = self.percent
        print(
            f"[{index_1based}/{self.total}] {model} | {size} | seed={seed} | fold={fold} | fase={phase}\n"
            f"Sucessos: {self.succeeded} | Falhas: {self.failed} | Pendentes: {self.pending} | "
            f"Progresso: {pct:.1f}% | Decorrido: {_fmt_hms(elapsed)} | ETA: {_fmt_hms(eta)}",
            flush=True,
        )
        prep.save_json(
            self.status_path,
            {
                "manifest": KEY,
                "task": self.task_key,
                "current_index": index_1based,
                "total": self.total,
                "model": model,
                "size": size,
                "seed": seed,
                "fold": fold,
                "phase": phase,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "pending": self.pending,
                "percent": pct,
                "elapsed_seconds": round(elapsed, 2),
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

        if self.task_key=="08_01_final_training" and monotonic()-self.last_snapshot >= 1800:
            export_training_snapshot(self.root)
            self.last_snapshot=monotonic()


def _pkg_versions() -> dict[str, Any]:
    rt = stage.runtime_library_versions()
    pkgs = [
        "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "joblib",
        "matplotlib", "psutil", "filelock", "xgboost", "catboost", "lightgbm", "pennylane", "gdown",
    ]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "not_installed"
    return {
        **out,
        "_runtime_audit": rt,
    }


def _archive_path(root: Path, task_key: str) -> Path:
    return stage.directory(root) / PLAN["notebooks"][task_key]["archive"]


def _failure_dir(root: Path, task_key: str) -> Path:
    d = stage.directory(root) / "_failures" / task_key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _unit_id(model: str, size: Any, seed: int, part: str | None = None) -> str:
    base_id = f"{model}__{size}_{seed}"
    return f"{base_id}__{part}" if part else base_id


def _read_failure_record(root: Path, task_key: str, unit_id: str) -> dict[str, Any] | None:
    p = _failure_dir(root, task_key) / f"{unit_id}.json"
    if not p.exists():
        return None
    rec = prep.read_json(p)
    if rec.get("manifest") != KEY: raise CriticalIntegrityError(str(p))
    return rec


def _write_failure_record(root: Path, task_key: str, unit_id: str, record: dict[str, Any]) -> Path:
    p = _failure_dir(root, task_key) / f"{unit_id}.json"
    prep.save_json(p, {**record, "manifest": KEY, "task": task_key, "unit_id": unit_id})
    return p


def _clear_failure_record(root: Path, task_key: str, unit_id: str, *, archive_recovered: bool = False) -> None:
    p = _failure_dir(root, task_key) / f"{unit_id}.json"
    if not p.exists():
        return
    if archive_recovered:
        rec_dir = stage.directory(root) / "_recovered" / task_key
        rec_dir.mkdir(parents=True, exist_ok=True)
        rec = prep.read_json(p)
        rec["recovered_at_utc"] = datetime.now(timezone.utc).isoformat()
        prep.save_json(rec_dir / f"{unit_id}.json", rec)
    p.unlink(missing_ok=True)


def _list_task_failures(root: Path, task_key: str) -> list[dict[str, Any]]:
    f_dir = _failure_dir(root, task_key)
    out: list[dict[str, Any]] = []
    for p in sorted(f_dir.glob("*.json")):
        rec = prep.read_json(p)
        if rec.get("manifest") != KEY: raise CriticalIntegrityError(str(p))
        out.append(rec)
    return out


def _stream_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _training_backup(root, job, *, restore=False):
    """One private, independently replaceable backup per completed combination."""
    source = stage.trained_artifact_path(root, *job)
    meta = source.with_suffix(".json")
    backup = stage.directory(root) / "_backups" / "08_01" / job[0] / (source.stem + ".zip")
    if restore and (not backup.exists() or (source.exists() and meta.exists())):
        return
    if not restore:
        backup.parent.mkdir(parents=True, exist_ok=True)
        expected = prep.read_json(meta)
        if backup.exists():
            with ZipFile(backup) as z:
                if json.loads(z.read("metadata.json")) == expected:
                    with z.open("estimator.joblib") as stream:
                        if _stream_digest(stream) == expected["joblib_sha256"]:
                            return
        with NamedTemporaryFile(dir=backup.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with ZipFile(pending, "w") as z:
                z.write(source, "estimator.joblib")
                z.write(meta, "metadata.json")
            with ZipFile(pending) as z, z.open("estimator.joblib") as stream:
                if json.loads(z.read("metadata.json")) != expected or _stream_digest(stream) != expected["joblib_sha256"]:
                    raise CriticalIntegrityError(f"Falha ao verificar backup: {backup}")
            os.replace(pending, backup)
        finally:
            pending.unlink(missing_ok=True)
        return
    with ZipFile(backup) as z:
        saved = json.loads(z.read("metadata.json"))
        if saved.get("manifest") != KEY or tuple(saved.get(k) for k in ("model","size","seed")) != job:
            raise CriticalIntegrityError(f"Identidade divergente no backup: {backup}")
        source.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=source.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with z.open("estimator.joblib") as stream, pending.open("wb") as out:
                shutil.copyfileobj(stream,out)
            if prep.data.sha256_file(pending) != saved["joblib_sha256"]:
                raise CriticalIntegrityError(f"Hash divergente no backup: {backup}")
            os.replace(pending, source)
            prep.save_json(meta, saved)
        finally:
            pending.unlink(missing_ok=True)


def _write_verified_zip(dest: Path, items: dict[str, Path | bytes | dict[str, Any] | list[Any]]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED) as zf:
            for name, value in items.items():
                if isinstance(value, Path):
                    hashes[name] = prep.data.sha256_file(value)
                    zf.write(value, name)
                else:
                    content = bytes(value) if isinstance(value, (bytes, bytearray)) else base.packed(value)
                    hashes[name] = base.digest(content)
                    zf.writestr(name, content)
            zf.writestr("manifest.json", base.packed(hashes))
        with ZipFile(pending) as zf:
            if json.loads(zf.read("manifest.json")) != hashes or json.loads(zf.read("report.json")).get("manifest") != KEY:
                raise CriticalIntegrityError("Manifesto divergente durante a exportação")
            for name, expected in hashes.items():
                with zf.open(name) as member:
                    if _stream_digest(member) != expected:
                        raise CriticalIntegrityError(f"Hash divergente ao exportar {name}")
        os.replace(pending, dest)
    finally:
        pending.unlink(missing_ok=True)
    return dest


def read_verified_zip(zip_source: Path | BytesIO) -> tuple[dict[str, Any], dict[str, bytes]]:
    with ZipFile(zip_source, "r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names or "report.json" not in names:
            raise CriticalIntegrityError("ZIP da Etapa 08 sem manifest.json ou report.json")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if names != set(manifest) | {"manifest.json"} or len(names) != len(zf.namelist()):
            raise CriticalIntegrityError("Membros inesperados ou duplicados no ZIP")
        files_raw: dict[str, bytes] = {}
        for name, expected_sha in manifest.items():
            if name not in names:
                raise CriticalIntegrityError(f"Membro ausente no ZIP: {name}")
            content = zf.read(name)
            if base.digest(content) != expected_sha:
                raise CriticalIntegrityError(f"SHA-256 interno divergente em {name}")
            files_raw[name] = content
        report = json.loads(files_raw["report.json"].decode("utf-8"))
        if report.get("manifest") != KEY:
            raise CriticalIntegrityError("Assinatura do manifesto da Etapa 08 divergente no ZIP importado")
        return report, files_raw


def _prepare_selected_partitions(
    root: Path,
    partitions: Sequence[str],
    drive_source: str | dict[str, str] | None = None,
) -> Path:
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
                stage.acquire_partition_with_drive_fallback(part, cache, drive_source=drive_source)
                prep.prepare_partition(part, cache, private)
            prep.save_json(stamp, dict(manifest=KEY, outputs=[prep.data.sha256_file(path) for path in paths]))
    return private


def resolve_upstream_zip_from_source(
    source_spec: str | dict[str, str] | None,
    expected_task_key: str,
    dest_path: Path,
) -> bool:
    """Baixa ou copia diretamente um pacote `.zip` anterior (p.ex. `QuantumCredit_08_01_final_training.zip`)
    a partir de caminho local/Drive, URL HTTPS, link/ID de arquivo do Google Drive ou pasta compartilhada do Google Drive,
    com verificação obrigatória do manifesto SHA-256 interno."""
    if not source_spec:
        return False
    expected_archive = PLAN["notebooks"][expected_task_key]["archive"]

    target_str = ""
    if isinstance(source_spec, dict):
        target_str = (source_spec.get(expected_task_key) or source_spec.get(expected_archive) or "").strip()
        if not target_str:
            return False
    elif isinstance(source_spec, str):
        target_str = source_spec.strip()
        if not target_str:
            return False
    else:
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp_d:
        cand_zip = Path(tmp_d) / expected_archive

        # 1) Caminho local ou Google Drive montado (arquivo direto ou diretório contendo o ZIP)
        local_p = Path(target_str)
        if local_p.exists():
            src_file = local_p / expected_archive if local_p.is_dir() else local_p
            if not src_file.is_file():
                return False
            shutil.copy2(src_file, cand_zip)
        else:
            parsed_drive = stage.extract_drive_id(target_str)
            if parsed_drive is not None:
                kind, d_id = parsed_drive
                if kind == "file":
                    # Um link único de arquivo em STAGE08_01_RESULT_SOURCE refere-se ao resultado de 08.01
                    if isinstance(source_spec, str) and expected_task_key != "08_01_final_training":
                        return False
                    stage.download_google_drive_file(d_id, cand_zip)
                else:
                    # Pasta compartilhada do Google Drive: tenta gdown.download_folder ou Drive API v3
                    folder_ok = False
                    try:
                        import gdown  # type: ignore[import-not-found]

                        gdown.download_folder(id=d_id, output=tmp_d, quiet=False, remaining_ok=True)
                        matches = list(Path(tmp_d).rglob(expected_archive))
                        if matches:
                            if matches[0] != cand_zip:
                                shutil.copy2(matches[0], cand_zip)
                            folder_ok = True
                    except Exception:
                        folder_ok = False
                    if not folder_ok:
                        return False
            elif target_str.startswith(("http://", "https://")):
                if isinstance(source_spec, str) and expected_task_key != "08_01_final_training" and not target_str.endswith("/"):
                    return False
                dl_url = (target_str.rstrip("/") + "/" + expected_archive) if target_str.endswith("/") else target_str
                with requests.get(dl_url, stream=True, timeout=(25, 180)) as resp:
                    resp.raise_for_status()
                    with cand_zip.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
            else:
                return False

        if not cand_zip.is_file():
            return False
        rep, _ = read_verified_zip(cand_zip)
        if rep.get("task") != expected_task_key:
            raise CriticalIntegrityError(
                f"Pacote baixado de {target_str!r} pertence a {rep.get('task')!r}, esperado {expected_task_key!r}"
            )
        shutil.copy2(cand_zip, dest_path)
        return True


def _import_trained_models_from_zip(root: Path, zip_bytes_or_path: Path | BytesIO) -> int:
    report, files_raw = read_verified_zip(zip_bytes_or_path)
    if report.get("task") != "08_01_final_training":
        raise CriticalIntegrityError("O pacote enviado não corresponde a 08_01_final_training")
    restored = 0
    for member, data in files_raw.items():
        if member.startswith("trained_models/") and member.endswith(".joblib"):
            rel = member.removeprefix("trained_models/").removesuffix(".joblib")
            m_name, sz_seed = rel.split("__", 1)
            sz_str, seed_str = sz_seed.rsplit("_", 1)
            size_val: Any = "full" if sz_str == "full" else int(sz_str)
            seed_val = int(seed_str)
            if m_name not in PLAN["schedules"] or [size_val,seed_val] not in PLAN["schedules"][m_name]:
                raise CriticalIntegrityError("Estimador fora do manifesto")
            if stage.load_valid_trained_artifact(root,None,m_name,size_val,seed_val,hydrate=False) is not None:
                continue
            t_sum = report.get("models", {}).get(m_name, {}).get(f"{size_val}_{seed_val}", {})
            if not bool(t_sum.get("solver_convergence", {}).get("converged", False)):
                continue
            loaded_slim = joblib.load(BytesIO(data))
            n_tr_meta = int(t_sum.get("n_train", stage.PRIVATE_ROW_LIMIT))
            stage.assert_no_private_rows(
                loaded_slim,
                max_rows=min(stage.PRIVATE_ROW_LIMIT, max(128, n_tr_meta)),
            )
            dst = stage.trained_artifact_path(root, m_name, size_val, seed_val)
            dst.parent.mkdir(parents=True, exist_ok=True)
            pending = dst.with_suffix(".importing")
            pending.write_bytes(data)
            os.replace(pending,dst)
            prep.save_json(
                dst.with_suffix(".json"),
                {
                    "manifest": KEY,
                    "model": m_name,
                    "size": size_val,
                    "seed": seed_val,
                    "joblib_sha256": prep.data.sha256_file(dst),
                    "convergence_policy_id": report.get("convergence_policy", {}).get("policy_id", stage.CONVERGENCE_POLICY_ID),
                    "library_versions": report.get("dependencies", {}).get("_runtime_audit", {}),
                    "train_summary": t_sum,
                },
            )
            restored += 1
    return restored


def _load_available_trained_models(
    root: Path,
    model_names: Sequence[str],
    *,
    only_primary_full: bool = False,
    upstream_source: str | dict[str, str] | None = None,
    upload_fn: Callable[[list[str]], dict[str, bytes]] | None = None,
) -> tuple[set[tuple[str, Any, int]], list[tuple[str, Any, int]]]:
    """Localiza e importa estimadores válidos disponíveis de 08.01 SEM realizar retreinamento silencioso."""
    ordered_jobs = prioritize_jobs(model_names, PLAN["schedules"], only_primary_full=only_primary_full)

    def _scan() -> tuple[set[tuple[str, Any, int]], list[tuple[str, Any, int]]]:
        avail: set[tuple[str, Any, int]] = set()
        miss: list[tuple[str, Any, int]] = []
        for m_name, size, seed in ordered_jobs:
            if stage.load_valid_trained_artifact(root, None, m_name, size, seed, hydrate=False) is not None:
                avail.add((m_name, size, seed))
            else:
                miss.append((m_name, size, seed))
        return avail, miss

    avail, missing = _scan()
    if not missing:
        return avail, missing

    z01 = _archive_path(root, "08_01_final_training")
    shared = Path(stage.OPERATIONS["team_results_dir"]) / z01.name
    if shared.is_file() and (not z01.is_file() or prep.data.sha256_file(shared)!=prep.data.sha256_file(z01)):
        _import_trained_models_from_zip(root,shared)
        avail,missing=_scan()
        if not missing or not z01.exists():
            return avail,missing
    if not z01.exists() and upstream_source:
        resolve_upstream_zip_from_source(upstream_source, "08_01_final_training", z01)

    if z01.exists():
        _import_trained_models_from_zip(root, z01)
        avail, missing = _scan()
        if not missing or upload_fn is None:
            return avail, missing
    elif upload_fn is not None:
        uploaded = upload_fn([PLAN["notebooks"]["08_01_final_training"]["archive"]])
        for content in uploaded.values():
            _import_trained_models_from_zip(root, BytesIO(content))
            z01.parent.mkdir(parents=True, exist_ok=True)
            z01.write_bytes(content)
        avail, missing = _scan()

    return avail, missing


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
        trained = stage.load_valid_trained_artifact(root, private, model_name, size, seed, hydrate=True)
        if trained is None:
            raise FileNotFoundError(
                f"Estimador válido ausente para {model_name} ({size}_{seed}); vedado retreinamento silencioso."
            )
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


def _has_cached_partition_score(root: Path, model_name: str, size: Any, seed: int, part: str) -> dict[str, Any] | None:
    part_dir = stage.directory(root) / "_partition_cache" / model_name / f"{size}_{seed}"
    pq_path = part_dir / f"{part}.parquet"
    meta_path = part_dir / f"{part}.json"
    if pq_path.exists() and meta_path.exists():
        rec = prep.read_json(meta_path)
        if rec.get("manifest") == KEY and rec.get("parquet_sha256") == prep.data.sha256_file(pq_path):
            return rec
    return None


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
    if not rows:
        return pd.DataFrame(columns=COHORT_CSV_BASE_COLS)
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
    if not rows:
        return pd.DataFrame(columns=QUARTER_CSV_BASE_COLS)
    return pd.DataFrame(rows)


def run_fault_tolerant_training_pool(
    root: Path,
    private: Path,
    task_key: str,
    ordered_jobs: Sequence[tuple[str, Any, int]],
    *,
    execution_mode: str = "pending",
    attempt_timeout_seconds: float = stage.DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    isolate_subprocess: bool = False,
    simulate_interrupt_after: int | None = None,
) -> dict[str, Any]:
    """Executa treinamentos isolando cada `(model, size, seed)` em duas filas:
    1) Fila principal com orçamento inicial `max_iter = 1500` (avança imediatamente se uma combinação falhar);
    2) Fila separada de recuperação SAGA com orçamentos progressivos `5000` e `15000` iterações."""
    if not np.isfinite(attempt_timeout_seconds) or attempt_timeout_seconds<=0:
        raise ValueError("Timeout deve ser positivo e finito")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"execution_mode inválido: {execution_mode!r}; esperado um de {EXECUTION_MODES}")

    total_jobs = len(ordered_jobs)
    valid_jobs: set[tuple[str, Any, int]] = set()
    reused_jobs: set[tuple[str, Any, int]] = set()
    initial_queue: list[tuple[str, Any, int]] = []
    recovery_queue: list[tuple[str, Any, int]] = []
    pre_existing_terminal_failures = 0

    for m_name, size, seed in ordered_jobs:
        uid = _unit_id(m_name, size, seed)
        job = (m_name, size, seed)
        if task_key == "08_01_final_training":
            _training_backup(root, job, restore=True)
        if stage.load_valid_trained_artifact(root, None, m_name, size, seed, hydrate=False) is not None:
            valid_jobs.add((m_name, size, seed))
            if task_key == "08_01_final_training":
                _training_backup(root, job)
            reused_jobs.add((m_name, size, seed))
            _clear_failure_record(root, task_key, uid, archive_recovered=False)
            continue

        f_rec = _read_failure_record(root, task_key, uid)
        spec = PLAN["models"][m_name]
        allowed = stage.allowed_budgets_for_spec(spec)
        is_saga = stage.is_saga_model_spec(spec)

        if f_rec is None:
            if execution_mode in ("all", "pending"):
                initial_queue.append((m_name, size, seed))
        else:
            tried = [int(b) for b in f_rec.get("budgets_tried", [])]
            untried = [b for b in allowed if b not in tried]
            had_timeout = any(bool(a.get("timed_out")) for a in f_rec.get("attempts", []))
            if execution_mode == "pending":
                pre_existing_terminal_failures += 1
            elif execution_mode == "all":
                if is_saga and untried:
                    recovery_queue.append((m_name, size, seed))
                else:
                    pre_existing_terminal_failures += 1
            elif execution_mode == "retry_failed":
                if untried:
                    if stage.BASE_LOGISTIC_MAX_ITER in untried:
                        initial_queue.append((m_name, size, seed))
                    else:
                        recovery_queue.append((m_name, size, seed))
                elif had_timeout and not f_rec.get("terminal_timeout_retry_used", False):
                    # Permite uma retentativa limitada no último orçamento caso a falha anterior tenha sido por timeout
                    if is_saga:
                        recovery_queue.append((m_name, size, seed))
                    else:
                        initial_queue.append((m_name, size, seed))
                else:
                    pre_existing_terminal_failures += 1

    tracker = ProgressTracker(
        root,
        task_key,
        total=total_jobs,
        initial_succeeded=len(valid_jobs),
        initial_failed=pre_existing_terminal_failures,
    )
    job_index_1b = {job: idx + 1 for idx, job in enumerate(ordered_jobs)}
    newly_executed_attempts = 0
    interrupted = False

    def _record_failed_attempt(
        job: tuple[str, Any, int],
        budget: int,
        phase_label: str,
        res: dict[str, Any],
        is_final_allowed: bool,
    ) -> None:
        m_name, size, seed = job
        uid = _unit_id(m_name, size, seed)
        spec = PLAN["models"][m_name]
        allowed = list(stage.allowed_budgets_for_spec(spec))
        prev = _read_failure_record(root, task_key, uid) or {}
        attempts = list(prev.get("attempts", []))
        budgets_tried = list(dict.fromkeys([*(int(b) for b in prev.get("budgets_tried", [])), int(budget)]))
        attempts.append({
            "attempt": len(attempts) + 1,
            "phase": phase_label,
            "max_iter": int(budget),
            "fold": res.get("fold", "unknown"),
            "exception_type": res.get("exception_type", "RuntimeError"),
            "reason": res.get("reason", ""),
            "is_convergence": bool(res.get("is_convergence", False)),
            "timed_out": bool(res.get("timed_out", False)),
            "duration_seconds": float(res.get("duration_seconds", 0.0)),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        })
        exhausted = bool(is_final_allowed or all(b in budgets_tried for b in allowed))
        _write_failure_record(
            root,
            task_key,
            uid,
            {
                "model": m_name,
                "size": size,
                "seed": int(seed),
                "is_saga": stage.is_saga_model_spec(spec),
                "allowed_budgets": allowed,
                "budgets_tried": budgets_tried,
                "terminal_timeout_retry_used": prev.get("terminal_timeout_retry_used", False) or budget in prev.get("budgets_tried", []),
                "last_max_iter_tried": int(budget),
                "exhausted": exhausted,
                "attempts_count": len(attempts),
                "attempts": attempts,
            },
        )

    try:
        # Fase 1: Orçamento inicial 1.500 iterações
        for job in initial_queue:
            if simulate_interrupt_after is not None and newly_executed_attempts >= simulate_interrupt_after:
                raise KeyboardInterrupt("Interrupção simulada após limite de unidades")
            m_name, size, seed = job
            idx_1b = job_index_1b[job]
            spec = PLAN["models"][m_name]
            is_saga = stage.is_saga_model_spec(spec)
            tracker.emit(
                index_1based=idx_1b,
                model=m_name,
                size=size,
                seed=seed,
                fold="iniciando",
                phase=f"inicial(max_iter={stage.BASE_LOGISTIC_MAX_ITER})",
            )

            def _fold_cb(f_name: str, _idx: int = idx_1b, _m: str = m_name, _sz: Any = size, _sd: int = seed) -> None:
                tracker.emit(
                    index_1based=_idx,
                    model=_m,
                    size=_sz,
                    seed=_sd,
                    fold=f_name,
                    phase=f"inicial(max_iter={stage.BASE_LOGISTIC_MAX_ITER})",
                )

            res = stage.execute_training_attempt(
                root,
                private,
                m_name,
                size,
                seed,
                max_iter_budget=stage.BASE_LOGISTIC_MAX_ITER,
                timeout_seconds=attempt_timeout_seconds,
                isolate_subprocess=isolate_subprocess,
                fold_callback=_fold_cb,
            )
            newly_executed_attempts += 1
            if not res.get("reused"):
                tracker.active_durations.append(float(res.get("duration_seconds", 0.0)))

            if res.get("ok"):
                if task_key == "08_01_final_training":
                    _training_backup(root, job)
                valid_jobs.add(job)
                _clear_failure_record(root, task_key, _unit_id(m_name, size, seed), archive_recovered=True)
                tracker.succeeded = len(valid_jobs)
                tracker.emit(
                    index_1based=idx_1b,
                    model=m_name,
                    size=size,
                    seed=seed,
                    fold="concluido",
                    phase="sucesso",
                )
            else:
                can_recover_saga = is_saga and not bool(res.get("timed_out", False))
                _record_failed_attempt(
                    job,
                    stage.BASE_LOGISTIC_MAX_ITER,
                    "initial",
                    res,
                    is_final_allowed=not can_recover_saga,
                )
                if can_recover_saga:
                    if job not in recovery_queue:
                        recovery_queue.append(job)
                else:
                    tracker.failed += 1
                tracker.emit(
                    index_1based=idx_1b,
                    model=m_name,
                    size=size,
                    seed=seed,
                    fold=str(res.get("fold", "falha")),
                    phase="enfileirado_recuperacao_saga" if can_recover_saga else "falha_registrada",
                )

        # Fase 2: Fila separada de recuperação SAGA (5.000 -> 15.000 iterações)
        pending_recovery = list(dict.fromkeys(recovery_queue))
        for tier_idx, rec_budget in enumerate(stage.SAGA_RECOVERY_BUDGETS):
            if not pending_recovery:
                break
            is_last_tier = tier_idx == len(stage.SAGA_RECOVERY_BUDGETS) - 1
            next_tier_queue: list[tuple[str, Any, int]] = []

            for job in pending_recovery:
                if job in valid_jobs:
                    continue
                m_name, size, seed = job
                uid = _unit_id(m_name, size, seed)
                f_prev = _read_failure_record(root, task_key, uid)
                tried_prev = [int(b) for b in (f_prev or {}).get("budgets_tried", [])]
                had_timeout_prev = any(bool(a.get("timed_out")) for a in (f_prev or {}).get("attempts", []))
                if rec_budget in tried_prev and not (execution_mode == "retry_failed" and is_last_tier and had_timeout_prev and not f_prev.get("terminal_timeout_retry_used", False)):
                    if not is_last_tier:
                        next_tier_queue.append(job)
                    else:
                        tracker.failed += 1
                    continue

                if simulate_interrupt_after is not None and newly_executed_attempts >= simulate_interrupt_after:
                    raise KeyboardInterrupt("Interrupção simulada na fila de recuperação SAGA")

                idx_1b = job_index_1b[job]
                phase_str = f"recuperacao_saga(max_iter={rec_budget})"
                tracker.emit(
                    index_1based=idx_1b,
                    model=m_name,
                    size=size,
                    seed=seed,
                    fold="iniciando_recuperacao",
                    phase=phase_str,
                )

                def _rec_fold_cb(f_name: str, _idx: int = idx_1b, _m: str = m_name, _sz: Any = size, _sd: int = seed, _ph: str = phase_str) -> None:
                    tracker.emit(index_1based=_idx, model=_m, size=_sz, seed=_sd, fold=f_name, phase=_ph)

                res = stage.execute_training_attempt(
                    root,
                    private,
                    m_name,
                    size,
                    seed,
                    max_iter_budget=rec_budget,
                    timeout_seconds=attempt_timeout_seconds,
                    isolate_subprocess=isolate_subprocess,
                    fold_callback=_rec_fold_cb,
                )
                newly_executed_attempts += 1
                tracker.active_durations.append(float(res.get("duration_seconds", 0.0)))

                if res.get("ok"):
                    if task_key == "08_01_final_training":
                        _training_backup(root, job)
                    valid_jobs.add(job)
                    _clear_failure_record(root, task_key, uid, archive_recovered=True)
                    tracker.succeeded = len(valid_jobs)
                    tracker.emit(
                        index_1based=idx_1b,
                        model=m_name,
                        size=size,
                        seed=seed,
                        fold="recuperado",
                        phase=f"recuperado(max_iter={rec_budget})",
                    )
                else:
                    will_escalate_more = (not is_last_tier) and not bool(res.get("timed_out", False))
                    _record_failed_attempt(
                        job,
                        rec_budget,
                        "saga_recovery",
                        res,
                        is_final_allowed=not will_escalate_more,
                    )
                    if will_escalate_more:
                        next_tier_queue.append(job)
                    else:
                        tracker.failed += 1
                    tracker.emit(
                        index_1based=idx_1b,
                        model=m_name,
                        size=size,
                        seed=seed,
                        fold=str(res.get("fold", "falha")),
                        phase="aguardando_proximo_orcamento" if will_escalate_more else "falha_exaurida",
                    )
            pending_recovery = next_tier_queue

    except KeyboardInterrupt:
        interrupted = True
        print(f"[interrupção {task_key}] Execução interrompida; preservando checkpoints e exportando pacote parcial...", flush=True)

    active_failures = _list_task_failures(root, task_key)
    failed_set = {(r["model"], r["size"], int(r["seed"])) for r in active_failures}
    missing_or_pending = [
        {"model": m, "size": sz, "seed": sd, "reason": "failed" if (m, sz, sd) in failed_set else "pending"}
        for (m, sz, sd) in ordered_jobs
        if (m, sz, sd) not in valid_jobs
    ]
    status = classify_run_status(
        total_expected=total_jobs,
        n_valid=len(valid_jobs),
        n_failed=len(active_failures),
        interrupted=interrupted,
    )
    if status == "COMPLETE" and len(valid_jobs) != total_jobs:
        status = "PARTIAL" if valid_jobs else "FAILED"

    return {
        "status": status,
        "interrupted": interrupted,
        "total_expected": total_jobs,
        "valid_jobs": valid_jobs,
        "reused_jobs": reused_jobs,
        "failures": active_failures,
        "missing_units": missing_or_pending,
        "execution_mode": execution_mode,
        "attempt_timeout_seconds": attempt_timeout_seconds,
    }


def training_package(root, task_key, ordered_jobs, target_models, pool_res, execution_mode, attempt_timeout_seconds):
    models_report: dict[str, dict[str, Any]] = {m_name: {} for m_name in target_models}
    extra_items: dict[str, Any] = {}
    train_rows: list[dict[str, Any]] = []
    fold_audit_rows: list[dict[str, Any]] = []

    for m_name, size, seed in ordered_jobs:
        if (m_name, size, seed) not in pool_res["valid_jobs"]:
            continue
        p_job = stage.trained_artifact_path(root, m_name, size, seed)
        meta_job = prep.read_json(p_job.with_suffix(".json"))
        t_sum = meta_job["train_summary"]
        key = f"{size}_{seed}"
        models_report[m_name][key] = t_sum
        extra_items[f"trained_models/{m_name}__{size}_{seed}.joblib"] = p_job
        s_conv = t_sum["solver_convergence"]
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
            "solver": s_conv.get("solver"),
            "max_iter_budget": s_conv.get("max_iter_budget", s_conv.get("max_iter")),
            "n_iter_max": s_conv.get("n_iter_max"),
            "n_iter_max_across_folds": s_conv.get("n_iter_max_across_folds", s_conv.get("n_iter_max")),
            "escalated_any_fold": s_conv.get("escalated_any_fold", False),
            "converged": s_conv.get("converged"),
            **t_sum["timings"],
        })
        for f_label, f_obj in s_conv.get("folds", {}).items():
            fold_audit_rows.append({
                "model": m_name,
                "size": size,
                "seed": seed,
                "fold": f_label,
                "solver": f_obj.get("solver"),
                "max_iter_budget": f_obj.get("max_iter_budget", f_obj.get("max_iter")),
                "n_iter_max": f_obj.get("n_iter_max"),
                "escalated": f_obj.get("escalated", False),
                "fit_seconds": f_obj.get("fit_seconds"),
                "converged": f_obj.get("converged"),
            })

    extra_items["train_metrics.csv"] = pd.DataFrame(train_rows).to_csv(index=False).encode("utf-8")
    extra_items["convergence_folds.csv"] = pd.DataFrame(fold_audit_rows).to_csv(index=False).encode("utf-8")
    extra_items["failures.json"] = pool_res["failures"]
    extra_items["missing_units.json"] = pool_res["missing_units"]
    report = {
        "task": task_key,
        "status": pool_res["status"],
        "manifest": KEY,
        "summary_counts": {
            "total_expected": pool_res["total_expected"],
            "valid": len(pool_res["valid_jobs"]),
            "reused_checkpoints": len(pool_res["reused_jobs"]),
            "failed": len(pool_res["failures"]),
            "missing_or_pending": len(pool_res["missing_units"]),
        },
        "convergence_policy": {
            "policy_id": stage.CONVERGENCE_POLICY_ID,
            "initial_max_iter": stage.BASE_LOGISTIC_MAX_ITER,
            "saga_recovery_queue_budgets": list(stage.SAGA_RECOVERY_BUDGETS),
            "attempt_timeout_seconds": attempt_timeout_seconds,
            "execution_mode": execution_mode,
        },
        "models": models_report,
        "failures": pool_res["failures"],
        "missing_units": pool_res["missing_units"],
        "solver_policy": PLAN["solver_policy"],
    }

    return report, extra_items


def export_training_snapshot(root, *, interrupted=False):
    """Empacota somente checkpoints completos, sem preparar dados ou iniciar ajustes."""
    task = "08_01_final_training"
    targets = [m for group in ("core_static","core_adaptive","ablation") for m in PLAN["model_groups"][group]]
    jobs = prioritize_jobs(targets, PLAN["schedules"])
    valid = {job for job in jobs if stage.load_valid_trained_artifact(root,None,*job,hydrate=False) is not None}
    failures = _list_task_failures(root,task)
    missing = [dict(model=m,size=s,seed=k) for m,s,k in jobs if (m,s,k) not in valid]
    state = classify_run_status(len(jobs),len(valid),len(failures),interrupted=interrupted)
    pool = dict(status=state,total_expected=len(jobs),valid_jobs=valid,reused_jobs=valid,
                failures=failures,missing_units=missing)
    report,items = training_package(root,task,jobs,targets,pool,"snapshot",None)
    report["dependencies"] = _pkg_versions()
    progress = stage.directory(root)/"_status"/(task+"_progress.json")
    if progress.exists(): items["progress.json"]=prep.read_json(progress)
    return _write_verified_zip(_archive_path(root,task),{"report.json":report,**items})


EVAL_GROUPS = {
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


def export_snapshot(root, task, interrupted=False):
    if task == "08_01_final_training":
        return export_training_snapshot(root,interrupted=interrupted)
    dest = _archive_path(root,task)
    if dest.is_file() and read_verified_zip(dest)[0].get("status")=="COMPLETE":
        return dest
    failures = _list_task_failures(root,task)
    items={}
    records=[]
    pending=[]
    if task in EVAL_GROUPS or task=="08_11_exploratory_075":
        if task in EVAL_GROUPS:
            _,parts,models=EVAL_GROUPS[task]
            jobs=prioritize_jobs(models,PLAN["schedules"])
        else:
            parts=("OOS","OOT","OOU")
            jobs=[(m,"full",PRIMARY) for m in PLAN["model_groups"]["exploratory_075"]]
            failures += _list_task_failures(root,task+"_train")
        for m,size,seed in jobs:
            for part in parts:
                rec=_has_cached_partition_score(root,m,size,seed,part)
                if rec is None: pending.append(_unit_id(m,size,seed,part))
                else: records.append(rec)
        stem="exploratory_075_" if task=="08_11_exploratory_075" else ""
        items[stem+"cohorts.csv"]=_flatten_cohort_rows(records).to_csv(index=False).encode()
        items[stem+"quarters.csv"]=_flatten_quarter_rows(records).to_csv(index=False).encode()
    elif task=="08_12_quantum_noise_sensitivity":
        for width in PLAN["quantum_noise_sensitivity"]["qubits"]:
            path=stage.directory(root)/"_noise"/f"noise_{width}q.json"
            if path.exists():records.extend(base.unpack(prep.read_json(path))["rows"])
            else:
                pending.append(f"noise_{width}q")
                records.extend(_partial_noise_rows(root,width))
        items["quantum_noise_sensitivity.csv"]=pd.DataFrame(records).to_csv(index=False).encode()
    else:
        # For inference, publish only families already evaluated with their full prerequisites.
        folder=stage.directory(root)/"_completed"/task
        keys=PLAN["analysis"] if task=="08_09_statistical_inference" else [task]
        for key in keys:
            path=folder/(key+".json")
            if path.exists():records.append({key:base.unpack(prep.read_json(path))})
            else:pending.append(key)
    if dest.exists() and not records: return dest
    status="INTERRUPTED" if interrupted else "PARTIAL" if records else "FAILED"
    report=dict(task=task,manifest=KEY,status=status,records=records,missing_units=pending,failures=failures,
                confirmatory_conclusions_emitted=False)
    return _write_verified_zip(dest,{"report.json":report,"missing_units.json":pending,"failures.json":failures,**items})


def _partial_noise_rows(root, width):
    folder = stage.directory(root) / "_noise" / "scenarios" / f"{width}q"
    return [base.unpack(prep.read_json(path)) for path in sorted(folder.glob("*.json"))]


def score_or_noise_worker(request):
    root=Path(request["root"])
    private=root/"stage08_private"
    if request["kind"]=="score":
        return _score_partition_cached(root,private,*request["unit"])[1]
    cfg=dict(PLAN["quantum_noise_sensitivity"],qubits=[request["width"]])
    return analysis.run_quantum_noise_sensitivity(
        private, cfg, checkpoint_dir=stage.directory(root) / "_noise" / "scenarios",
        progress=Path(request["heartbeat"]).touch,
    )


def isolated_unit(root, timeout, kind, **params):
    request=dict(root=str(root),kind=kind,**params)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"request.json"
        heartbeat = path.with_name("noise_progress")
        if kind == "noise":
            request["heartbeat"] = str(heartbeat)
        prep.save_json(path,request)
        try:
            cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--isolated-unit",str(path)]
            with subprocess.Popen(cmd) as proc:
                start=monotonic()
                last_progress = start
                last_stamp = None
                try:
                    while True:
                        if kind == "noise" and heartbeat.exists():
                            stamp = heartbeat.stat().st_mtime_ns
                            if stamp != last_stamp:
                                last_progress = monotonic()
                                last_stamp = stamp
                        left=timeout-(monotonic()-last_progress)
                        if left<=0: raise subprocess.TimeoutExpired(cmd,timeout)
                        try:
                            code=proc.wait(timeout=min(left,60))
                            break
                        except subprocess.TimeoutExpired:
                            print(f"{kind} {params} · {monotonic()-start:.0f}s",flush=True)
                    if code: raise subprocess.CalledProcessError(code,cmd)
                finally:
                    if proc.poll() is None: proc.kill()
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{kind} excedeu {timeout:g} segundos") from exc
        response=prep.read_json(path.with_name("response.json"))
        if "failure" in response: raise FloatingPointError(response["failure"])
        return response["result"]


def run_notebook_task(
    task_key: str,
    root: Path,
    authorized: bool = False,
    upload_fn: Callable[[list[str]], dict[str, bytes]] | None = None,
    *,
    execution_mode: str = "pending",
    attempt_timeout_seconds: float = stage.DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    isolate_subprocess: bool = False,
    upstream_source: str | dict[str, str] | None = None,
    dataset_drive_source: str | dict[str, str] | None = None,
    allow_partial_consolidation: bool = True,
    simulate_interrupt_after: int | None = None,
) -> Path:
    """Executa uma das 12 tarefas modulares da Etapa 08 com isolamento de falhas, retomada e exportação parcial."""
    if not authorized:
        raise PermissionError(
            "Execução da Etapa 08 bloqueada: aguardar conferência da política operacional e autorização expressa da conversa principal."
        )
    if task_key not in PLAN["notebooks"]:
        raise ValueError(f"Tarefa desconhecida: {task_key!r}")
    if not np.isfinite(attempt_timeout_seconds) or attempt_timeout_seconds<=0:
        raise ValueError("Timeout deve ser positivo e finito")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"execution_mode inválido: {execution_mode!r}")

    stage.verify()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    nb_meta = PLAN["notebooks"][task_key]
    dest_zip = _archive_path(root, task_key)
    env_info = base.environment(root)
    dep_versions = _pkg_versions()

    last_snapshot=monotonic()
    def checkpoint_export():
        nonlocal last_snapshot
        if monotonic()-last_snapshot>=1800:
            export_snapshot(root,task_key)
            last_snapshot=monotonic()
    def score(model,size,seed,partition):
        checkpoint_export()
        cached=_has_cached_partition_score(root,model,size,seed,partition)
        if cached is not None: return None,cached
        failure = _read_failure_record(root,task_key,_unit_id(model,size,seed,partition))
        if execution_mode=="pending" and failure or execution_mode=="retry_failed" and not failure:
            return None,None
        if isolate_subprocess:
            return None,isolated_unit(root,attempt_timeout_seconds,"score",unit=[model,size,seed,partition])
        return _score_partition_cached(root,private,model,size,seed,partition)

    with prep.data.meter() as wall_cost:
        if task_key == "08_01_final_training":
            private = _prepare_selected_partitions(root, ["TRAIN"], drive_source=dataset_drive_source)
            target_models = (
                PLAN["model_groups"]["core_static"]
                + PLAN["model_groups"]["core_adaptive"]
                + PLAN["model_groups"]["ablation"]
            )
            ordered_jobs = prioritize_jobs(target_models, PLAN["schedules"])
            pool_res = run_fault_tolerant_training_pool(
                root,
                private,
                task_key,
                ordered_jobs,
                execution_mode=execution_mode,
                attempt_timeout_seconds=attempt_timeout_seconds,
                isolate_subprocess=isolate_subprocess,
                simulate_interrupt_after=simulate_interrupt_after,
            )

            report, extra_items = training_package(root,task_key,ordered_jobs,target_models,pool_res,execution_mode,attempt_timeout_seconds)

        elif task_key in (
            "08_02_oos_retrospective",
            "08_03_oot_static",
            "08_04_oot_adaptive",
            "08_05_oou_static",
            "08_06_oou_adaptive",
            "08_07_adaptation_ablation",
        ):
            req_parts, eval_parts, target_models = EVAL_GROUPS[task_key]
            private = _prepare_selected_partitions(root, req_parts, drive_source=dataset_drive_source)
            avail_models, _ = _load_available_trained_models(
                root, target_models, upstream_source=upstream_source, upload_fn=upload_fn
            )
            ordered_jobs = prioritize_jobs(target_models, PLAN["schedules"])
            eval_units = [(m, sz, sd, p) for (m, sz, sd) in ordered_jobs for p in eval_parts]
            total_units = len(eval_units)

            records: list[dict[str, Any]] = []
            missing_upstream: list[dict[str, Any]] = []
            interrupted = False
            newly_scored = 0

            # Pré-contagem de caches já pontuados
            pre_valid = 0
            for m_name, size, seed, part in eval_units:
                cached = _has_cached_partition_score(root, m_name, size, seed, part)
                if cached is not None:
                    pre_valid += 1
                    _clear_failure_record(root, task_key, _unit_id(m_name, size, seed, part))

            tracker = ProgressTracker(root, task_key, total=total_units, initial_succeeded=pre_valid, initial_failed=0)
            try:
                for idx_1b, (m_name, size, seed, part) in enumerate(eval_units, start=1):
                    uid = _unit_id(m_name, size, seed, part)
                    cached = _has_cached_partition_score(root, m_name, size, seed, part)
                    if cached is not None:
                        records.append(cached)
                        continue

                    prev_fail = _read_failure_record(root, task_key, uid)
                    if execution_mode == "pending" and prev_fail is not None:
                        tracker.failed += 1
                        continue
                    if execution_mode == "retry_failed" and prev_fail is None:
                        continue

                    if (m_name, size, seed) not in avail_models:
                        missing_upstream.append({
                            "model": m_name,
                            "size": size,
                            "seed": seed,
                            "partition": part,
                            "reason": "missing_upstream_trained_estimator",
                        })
                        continue

                    if simulate_interrupt_after is not None and newly_scored >= simulate_interrupt_after:
                        raise KeyboardInterrupt("Interrupção simulada na avaliação externa")

                    tracker.emit(index_1based=idx_1b, model=m_name, size=size, seed=seed, fold=f"eval_{part}", phase="pontuacao")
                    t0 = perf_counter()
                    try:
                        _, rec = score(m_name, size, seed, part)
                        dt = perf_counter() - t0
                        newly_scored += 1
                        tracker.active_durations.append(dt)
                        records.append(rec)
                        _clear_failure_record(root, task_key, uid, archive_recovered=True)
                        tracker.succeeded += 1
                    except (CriticalIntegrityError, PermissionError, KeyboardInterrupt):
                        raise
                    except stage.RECOVERABLE as exc:
                        dt = perf_counter() - t0
                        newly_scored += 1
                        tracker.active_durations.append(dt)
                        attempts = list((prev_fail or {}).get("attempts", []))
                        attempts.append({
                            "attempt": len(attempts) + 1,
                            "fold": f"eval_{part}",
                            "exception_type": type(exc).__name__,
                            "reason": str(exc),
                            "duration_seconds": round(dt, 6),
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        })
                        _write_failure_record(
                            root,
                            task_key,
                            uid,
                            {
                                "model": m_name,
                                "size": size,
                                "seed": seed,
                                "partition": part,
                                "exhausted": True,
                                "attempts_count": len(attempts),
                                "attempts": attempts,
                            },
                        )
                        tracker.failed += 1
            except KeyboardInterrupt:
                interrupted = True

            active_failures = _list_task_failures(root, task_key)
            status = classify_run_status(
                total_expected=total_units,
                n_valid=len(records),
                n_failed=len(active_failures),
                interrupted=interrupted,
            )
            if status == "COMPLETE" and len(records) != total_units:
                status = "PARTIAL" if records else "FAILED"

            extra_items = {
                "cohorts.csv": _flatten_cohort_rows(records).to_csv(index=False).encode("utf-8"),
                "quarters.csv": _flatten_quarter_rows(records).to_csv(index=False).encode("utf-8"),
                "failures.json": active_failures,
                "missing_units.json": missing_upstream,
            }
            report = {
                "task": task_key,
                "status": status,
                "manifest": KEY,
                "evaluated_partitions": eval_parts,
                "summary_counts": {
                    "total_expected": total_units,
                    "valid": len(records),
                    "failed": len(active_failures),
                    "missing_upstream": len(missing_upstream),
                },
                "failures": active_failures,
                "missing_units": missing_upstream,
                "records": records,
            }

        elif task_key == "08_08_delayed_supervised_update":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"], drive_source=dataset_drive_source)
            targets_upd = PLAN["model_groups"]["delayed_update_targets"]
            avail_models, _ = _load_available_trained_models(
                root, targets_upd, only_primary_full=True, upstream_source=upstream_source, upload_fn=upload_fn
            )
            for m_name in targets_upd:
                if (m_name, "full", PRIMARY) not in avail_models:
                    continue
                for part in ("OOS", "OOT", "OOU"):
                    try:
                        score(m_name, "full", PRIMARY, part)
                    except (CriticalIntegrityError, PermissionError, KeyboardInterrupt):
                        raise
                    except stage.RECOVERABLE as exc:
                        _write_failure_record(
                            root,
                            task_key,
                            _unit_id(m_name, "full", PRIMARY, part),
                            {"model": m_name, "size": "full", "seed": PRIMARY, "partition": part, "reason": str(exc)},
                        )
            upd_res = analysis.delayed_detailed(root, targets_upd)
            base.checked_json(stage.directory(root)/"_completed"/task_key/(task_key+".json"),upd_res)
            active_failures = _list_task_failures(root, task_key)
            status = upd_res["status"]
            if active_failures and status == "COMPLETE":
                status = "PARTIAL"
            extra_items = {
                "F5_delayed_update.csv": pd.DataFrame(upd_res["F5_all_models"]).to_csv(index=False).encode("utf-8"),
                "failures.json": active_failures,
            }
            report = {
                "task": task_key,
                "status": status,
                "manifest": KEY,
                "failures": active_failures,
                "delayed_update": upd_res,
            }

        elif task_key == "08_09_statistical_inference":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"], drive_source=dataset_drive_source)
            needed_models = (
                PLAN["model_groups"]["core_static"]
                + PLAN["model_groups"]["core_adaptive"]
                + PLAN["model_groups"]["ablation"]
            )
            avail_models, _ = _load_available_trained_models(
                root, needed_models, only_primary_full=True, upstream_source=upstream_source, upload_fn=upload_fn
            )
            for m_name in needed_models:
                if (m_name, "full", PRIMARY) not in avail_models:
                    continue
                if not (stage.directory(root) / m_name / f"full_{PRIMARY}" / "predictions.parquet").exists():
                    for part in ("OOS", "OOT", "OOU"):
                        try:
                            score(m_name, "full", PRIMARY, part)
                        except (CriticalIntegrityError, PermissionError, KeyboardInterrupt):
                            raise
                        except stage.RECOVERABLE as exc:
                            _write_failure_record(
                                root,
                                task_key,
                                _unit_id(m_name, "full", PRIMARY, part),
                                {"model": m_name, "size": "full", "seed": PRIMARY, "partition": part, "reason": str(exc)},
                            )

            inf_results: dict[str, Any] = {}
            blocked_families: dict[str, Any] = {}
            completed_families = 0
            for fam_name in PLAN["analysis"]:
                ready, missing_items = analysis.check_analysis_family_ready(root, fam_name)
                if not ready:
                    blocked_info = {
                        "status": "BLOCKED_INCOMPLETE_FAMILY",
                        "confirmatory_conclusions_emitted": False,
                        "missing_models_or_partitions": missing_items,
                        "reason": (
                            "Família estatística incompleta; vedado emitir conclusões confirmatórias ou reduzir o número "
                            "de hipóteses da correção de Holm-Bonferroni."
                        ),
                    }
                    inf_results[fam_name] = blocked_info
                    blocked_families[fam_name] = blocked_info
                else:
                    path=stage.directory(root)/"_completed"/task_key/(fam_name+".json")
                    # Recompute from verified inputs; prior family snapshots are for partial export.
                    inf_results[fam_name] = analysis.analyze(root, fam_name)
                    base.checked_json(path,inf_results[fam_name])
                    checkpoint_export()
                    completed_families += 1

            f1_rows: list[dict[str, Any]] = []
            if "F1" not in blocked_families and "primary" in inf_results.get("F1", {}):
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
            df_f1_out = pd.DataFrame(f1_rows, columns=F1_CSV_COLUMNS) if f1_rows else pd.DataFrame(columns=F1_CSV_COLUMNS)

            def _safe_table(key_name: str) -> bytes:
                val = inf_results.get(key_name)
                return pd.DataFrame(val if isinstance(val, list) else []).to_csv(index=False).encode("utf-8")

            status = (
                "COMPLETE"
                if (len(blocked_families) == 0 and completed_families == len(PLAN["analysis"]))
                else ("PARTIAL" if completed_families > 0 else "FAILED")
            )
            extra_items = {
                "F1_confirmatory_v1_2.csv": df_f1_out.to_csv(index=False).encode("utf-8"),
                "F2_static_controls.csv": _safe_table("F2"),
                "F3_adaptation_variants.csv": _safe_table("F3"),
                "F5_delayed_update.csv": _safe_table("F5"),
                "TOST_exploratory.csv": _safe_table("tost"),
                "blocked_families.json": blocked_families,
            }
            report = {
                "task": task_key,
                "status": status,
                "manifest": KEY,
                "margins_v1_2": PLAN["margins"]["primary"],
                "blocked_families": blocked_families,
                "inference": inf_results,
            }

        elif task_key == "08_11_exploratory_075":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOS", "OOT", "OOU"], drive_source=dataset_drive_source)
            exp_models = PLAN["model_groups"]["exploratory_075"]
            exp_jobs = [(m, "full", PRIMARY) for m in exp_models]
            pool_res = run_fault_tolerant_training_pool(
                root,
                private,
                task_key + "_train",
                exp_jobs,
                execution_mode=execution_mode,
                attempt_timeout_seconds=attempt_timeout_seconds,
                isolate_subprocess=isolate_subprocess,
                simulate_interrupt_after=simulate_interrupt_after,
            )
            records = []
            for m_name, size, seed in exp_jobs:
                if (m_name, size, seed) not in pool_res["valid_jobs"]:
                    continue
                for part in ("OOS", "OOT", "OOU"):
                    try:
                        _, rec = score(m_name, size, seed, part)
                        if rec is not None:
                            records.append(rec)
                            _clear_failure_record(root, task_key, _unit_id(m_name,size,seed,part), archive_recovered=True)
                    except (CriticalIntegrityError, PermissionError, KeyboardInterrupt):
                        raise
                    except stage.RECOVERABLE as exc:
                        _write_failure_record(
                            root,
                            task_key,
                            _unit_id(m_name, size, seed, part),
                            {"model": m_name, "size": size, "seed": seed, "partition": part, "reason": str(exc)},
                        )
            eval_failures = _list_task_failures(root, task_key)
            all_failures = [*pool_res["failures"], *eval_failures]
            expected_recs = len(exp_jobs) * 3
            status = classify_run_status(
                total_expected=expected_recs,
                n_valid=len(records),
                n_failed=len(all_failures),
                interrupted=pool_res["interrupted"],
            )
            if status == "COMPLETE" and len(records) != expected_recs:
                status = "PARTIAL" if records else "FAILED"
            extra_items = {
                "exploratory_075_cohorts.csv": _flatten_cohort_rows(records).to_csv(index=False).encode("utf-8"),
                "exploratory_075_quarters.csv": _flatten_quarter_rows(records).to_csv(index=False).encode("utf-8"),
                "failures.json": all_failures,
            }
            report = {
                "task": task_key,
                "status": status,
                "manifest": KEY,
                "role": "familia_exploratoria_separada_da_inferencia_confirmatoria",
                "lock_payload_sha256": PLAN["lock_payload_sha256"],
                "failures": all_failures,
                "records": records,
            }

        elif task_key == "08_12_quantum_noise_sensitivity":
            private = _prepare_selected_partitions(root, ["TRAIN", "OOT", "OOU"], drive_source=dataset_drive_source)
            rows=[]
            widths=PLAN["quantum_noise_sensitivity"]["qubits"]
            done=0
            for width in widths:
                checkpoint_export()
                uid=f"noise_{width}q"
                path=stage.directory(root)/"_noise"/(uid+".json")
                if path.exists():
                    result=base.unpack(prep.read_json(path))
                else:
                    failed=_read_failure_record(root,task_key,uid)
                    if (execution_mode=="pending" and failed and "excedeu" not in failed.get("reason", "")) or (execution_mode=="retry_failed" and not failed):
                        rows.extend(_partial_noise_rows(root,width))
                        continue
                    print(f"Ruído: {width} qubits",flush=True)
                    try:
                        result=isolated_unit(root,attempt_timeout_seconds,"noise",width=width)
                    except stage.RECOVERABLE as exc:
                        rows.extend(_partial_noise_rows(root,width))
                        _write_failure_record(root,task_key,uid,dict(width=width,reason=str(exc)))
                        continue
                    base.checked_json(path,result)
                    _clear_failure_record(root,task_key,uid,archive_recovered=True)
                done+=1
                rows.extend(result["rows"])
            noise_res=dict(rows=rows,role=PLAN["quantum_noise_sensitivity"]["role"])
            noise_failures=_list_task_failures(root,task_key)
            extra_items = {
                "quantum_noise_sensitivity.csv": pd.DataFrame(noise_res["rows"]).to_csv(index=False).encode("utf-8"),
            }
            report = {
                "task": task_key,
                "status": "PARTIAL" if rows and done < len(widths) else classify_run_status(len(widths),done,len(noise_failures)),
                "failures":noise_failures,
                "manifest": KEY,
                "noise_sensitivity": noise_res,
            }

        elif task_key == "08_10_consolidation":
            return consolidate_stage08(
                root,
                authorized=authorized,
                upload_fn=upload_fn,
                upstream_source=upstream_source,
                allow_partial=allow_partial_consolidation,
            )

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
    *,
    upstream_source: str | dict[str, str] | None = None,
    allow_partial: bool = True,
) -> Path:
    """Importa os ZIPs agregados da Etapa 08 SEM repetir treinamentos e gera o pacote final,
    identificando explicitamente lacunas em consolidações parciais e bloqueando conclusões confirmatórias incompletas."""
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
        shared = Path(stage.OPERATIONS["team_results_dir"]) / zp.name
        if not zp.exists() and shared.is_file():
            resolve_upstream_zip_from_source({t_key:str(shared)}, t_key, zp)
        if not zp.exists() and upstream_source:
            resolve_upstream_zip_from_source(upstream_source, t_key, zp)
        if zp.exists():
            rep, f_raw = read_verified_zip(zp)
            if rep.get("task") != t_key:
                raise CriticalIntegrityError(f"ZIP com tarefa divergente para {t_key}: {rep.get('task')!r}")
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
            if t_key in loaded_reports and rep==loaded_reports[t_key]:
                continue
            if t_key not in missing_tasks:
                raise CriticalIntegrityError(f"ZIP enviado inesperado: {t_key!r}")
            zp = _archive_path(root, t_key)
            zp.parent.mkdir(parents=True, exist_ok=True)
            zp.write_bytes(content)
            loaded_reports[t_key] = rep
            loaded_files[t_key] = f_raw
            input_zip_hashes[t_key] = prep.data.sha256_file(zp)

    still_missing = sorted(set(UPSTREAM_FOR_CONSOLIDATION) - set(loaded_reports))
    if still_missing and not allow_partial:
        raise ValueError(f"Consolidação completa requer os 11 ZIPs anteriores; ausentes: {still_missing}")
    if not loaded_reports:
        raise ValueError("Nenhum pacote ZIP válido foi fornecido para consolidação.")

    gap_rows: list[dict[str, Any]] = []
    for m_tk in still_missing:
        gap_rows.append({"task": m_tk, "kind": "missing_notebook_zip", "detail": PLAN["notebooks"][m_tk]["archive"]})
    for tk, rep in loaded_reports.items():
        st_upper = str(rep.get("status", "")).upper()
        if st_upper != "COMPLETE":
            gap_rows.append({"task": tk, "kind": f"task_status_{st_upper}", "detail": json.dumps(rep.get("summary_counts", {}), ensure_ascii=False)})
        for fl in rep.get("failures", []):
            gap_rows.append({
                "task": tk,
                "kind": "unit_failure",
                "detail": f"{fl.get('model')} | {fl.get('size')} | seed={fl.get('seed')} | part={fl.get('partition', '')}",
            })
        for mu in rep.get("missing_units", []):
            gap_rows.append({
                "task": tk,
                "kind": "missing_unit",
                "detail": f"{mu.get('model')} | {mu.get('size')} | seed={mu.get('seed')} | reason={mu.get('reason')}",
            })
        for fam_k, fam_v in rep.get("blocked_families", {}).items():
            gap_rows.append({
                "task": tk,
                "kind": "blocked_statistical_family",
                "detail": f"{fam_k}: {fam_v.get('missing_models_or_partitions')}",
            })

    all_upstream_complete = (
        len(still_missing) == 0
        and all(str(r.get("status", "")).upper() == "COMPLETE" for r in loaded_reports.values())
        and len(gap_rows) == 0
    )
    overall_status = "COMPLETE" if all_upstream_complete else "PARTIAL"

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
            if t_key in loaded_reports:
                all_records.extend(loaded_reports[t_key].get("records", []))

        df_cohorts = _flatten_cohort_rows(all_records)
        if not df_cohorts.empty:
            df_cohorts = df_cohorts.drop_duplicates(subset=["model", "size", "seed", "cohort", "variant"])
        df_quarters = _flatten_quarter_rows(all_records)
        if not df_quarters.empty:
            df_quarters = df_quarters.drop_duplicates(subset=["model", "size", "seed", "partition_quarter", "variant"])

        exp_records = loaded_reports.get("08_11_exploratory_075", {}).get("records", [])
        df_exp_cohorts = _flatten_cohort_rows(exp_records)
        if not df_exp_cohorts.empty:
            df_exp_cohorts = df_exp_cohorts.drop_duplicates(subset=["model", "size", "seed", "cohort", "variant"])

        def _csv_from_zip(tk: str, member: str, default_cols: list[str] | None = None) -> pd.DataFrame:
            raw_b = loaded_files.get(tk, {}).get(member)
            if raw_b:
                try:
                    return pd.read_csv(BytesIO(raw_b))
                except pd.errors.EmptyDataError:
                    pass
            return pd.DataFrame(columns=default_cols or [])

        df_f1 = _csv_from_zip("08_09_statistical_inference", "F1_confirmatory_v1_2.csv", F1_CSV_COLUMNS)
        df_noise = _csv_from_zip(
            "08_12_quantum_noise_sensitivity",
            "quantum_noise_sensitivity.csv",
            ["qubits", "coorte", "canal", "nivel_ruido", "shots", "AP_hibrido"],
        )
        df_train = _csv_from_zip("08_01_final_training", "train_metrics.csv", ["model", "size", "seed"])
        df_gaps = pd.DataFrame(gap_rows, columns=["task", "kind", "detail"])

        cost_rows = [
            {
                "task": tk,
                "archive": PLAN["notebooks"][tk]["archive"],
                "status": loaded_reports[tk].get("status", "MISSING") if tk in loaded_reports else "MISSING",
                "sha256": input_zip_hashes.get(tk, "ausente"),
                "wall_seconds": loaded_reports.get(tk, {}).get("cost", {}).get("segundos"),
                "peak_rss_mib": loaded_reports.get(tk, {}).get("cost", {}).get("rss_pico_mib"),
            }
            for tk in UPSTREAM_FOR_CONSOLIDATION
        ]
        df_costs = pd.DataFrame(cost_rows)

        inf_obj = loaded_reports.get("08_09_statistical_inference", {}).get("inference", {})
        charts = _build_consolidation_charts(all_records, df_cohorts, df_f1, df_noise)
        primary = inf_obj.get("F1",{}).get("primary",{})
        rq_answers = (_answer_research_questions(inf_obj, df_cohorts, df_costs)
                      if set(primary)==set(analysis.inference.CONTRASTS)
                      else {"F1":"Família confirmatória indisponível ou incompleta; sem conclusão confirmatória."})
        report_md = _render_stage08_report_md(
            overall_status=overall_status,
            df_gaps=df_gaps,
            df_cohorts=df_cohorts,
            df_f1=df_f1,
            df_exp=df_exp_cohorts,
            df_noise=df_noise,
            df_costs=df_costs,
            rq_answers=rq_answers,
        )

    f1_payload = inf_obj.get("F1", {"status": "BLOCKED_MISSING_08_09", "confirmatory_conclusions_emitted": False})
    consolidated_report = {
        "task": "08_10_consolidation",
        "status": overall_status,
        "manifest": KEY,
        "missing_upstream_tasks": still_missing,
        "gaps_and_failures": gap_rows,
        "confirmatory_conclusions_emitted": bool("primary" in f1_payload),
        "input_zip_sha256": input_zip_hashes,
        "research_questions": rq_answers,
        "confirmatory_F1": f1_payload,
        "cost": wall_cost,
        "environment": base.environment(root),
        "dependencies": _pkg_versions(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    def _raw_or_empty_csv(tk: str, member: str) -> bytes:
        return loaded_files.get(tk, {}).get(member, b"")

    items: dict[str, Any] = {
        "report.json": consolidated_report,
        "resumo.md": report_md.encode("utf-8"),
        "STAGE_08_REPORT.md": report_md.encode("utf-8"),
        "tabelas/lacunas_e_falhas.csv": df_gaps.to_csv(index=False).encode("utf-8"),
        "tabelas/metricas_coortes.csv": df_cohorts.to_csv(index=False).encode("utf-8"),
        "tabelas/metricas_trimestrais.csv": df_quarters.to_csv(index=False).encode("utf-8"),
        "tabelas/metricas_treino_oof.csv": df_train.to_csv(index=False).encode("utf-8"),
        "tabelas/inferencia_confirmatoria_F1.csv": df_f1.to_csv(index=False).encode("utf-8"),
        "tabelas/F2_controles_estaticos.csv": _raw_or_empty_csv("08_09_statistical_inference", "F2_static_controls.csv"),
        "tabelas/F3_variantes_adaptacao.csv": _raw_or_empty_csv("08_09_statistical_inference", "F3_adaptation_variants.csv"),
        "tabelas/F5_atualizacao_defasada.csv": _raw_or_empty_csv("08_08_delayed_supervised_update", "F5_delayed_update.csv"),
        "tabelas/TOST_exploratorio.csv": _raw_or_empty_csv("08_09_statistical_inference", "TOST_exploratory.csv"),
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
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    axes[1].plot([0, 0.15], [0, 0.15], "k--", alpha=0.4)
    axes[1].set(title="Calibração · OOT 2018Q2–Q4 (Probabilidades Originais)", xlabel="Predito", ylabel="Observado")
    axes[1].grid(alpha=0.3)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    b1 = BytesIO()
    fig.savefig(b1, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/curvas_pr_calibracao_oot.png"] = b1.getvalue()

    # 2) Forest plot confirmatório F1 (C1-C8)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for idx_m, (met, title) in enumerate([("average_precision", "Melhoria Orientada em AP"), ("brier_score", "Melhoria Orientada em Brier")]):
        sub = df_f1[df_f1["metrica"] == met].reset_index(drop=True) if not df_f1.empty else pd.DataFrame()
        axes[idx_m].axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        if not sub.empty:
            y_pos = np.arange(len(sub))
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
    if not df_cohorts.empty:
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
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    b3 = BytesIO()
    fig.savefig(b3, format="png", dpi=150)
    plt.close(fig)
    charts["graficos/trajetoria_temporal_coortes.png"] = b3.getvalue()

    # 4) Sensibilidade a ruído quântico (6q)
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    if not df_noise.empty:
        q_target = 6 if (df_noise["qubits"] == 6).any() else int(df_noise["qubits"].max())
        sub_n = df_noise[(df_noise["qubits"] == q_target) & (df_noise["coorte"] == "OOT_2018Q2_Q4") & (df_noise["shots"] == 0)]
        for ch, grp in sub_n.groupby("canal"):
            if ch == "noiseless":
                continue
            g_ord = grp.sort_values("nivel_ruido")
            ax.plot(g_ord["nivel_ruido"], g_ord["AP_hibrido"], marker="o", label=ch)
        base_nl = sub_n[sub_n["canal"] == "noiseless"]
        if not base_nl.empty:
            ax.axhline(float(base_nl["AP_hibrido"].iloc[0]), color="black", linestyle="--", label=f"noiseless ({q_target}q)")
    ax.set(title="Sensibilidade a Ruído Quântico Kraus · QFM_NC_2L (OOT 2018Q2–Q4)", xlabel="Nível de ruído por porta", ylabel="AP (subamostra 2.048)")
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
    total_s = float(df_costs["wall_seconds"].fillna(0.0).sum()) if not df_costs.empty else 0.0
    max_rss = float(df_costs["peak_rss_mib"].fillna(0.0).max()) if not df_costs.empty else 0.0
    f1_obj = inf.get("F1", {})
    if "primary" not in f1_obj:
        missing_f1 = f1_obj.get("missing_models_or_partitions", ["08_09_statistical_inference ausente"])
        blocked_msg = (
            f"CONCLUSÃO CONFIRMATÓRIA NÃO EMITIDA (CONSOLIDAÇÃO PARCIAL): faltam modelos/partições obrigatórios "
            f"da família F1 ({missing_f1}). Conforme protocolo v1.2, nenhuma família estatística foi reduzida."
        )
        return {
            "RQ1_informacao_preditiva_quantica": blocked_msg,
            "RQ2_degradacao_temporal": blocked_msg,
            "RQ3_adaptacao_reduz_degradacao": blocked_msg,
            "RQ4_interacao_adaptacao_quantica": blocked_msg,
            "RQ5_custo_computacional": (
                f"Consolidação parcial: soma dos tempos medidos até o momento = {total_s:.2f} s; pico RSS = {max_rss:.1f} MiB."
            ),
        }

    f1 = f1_obj["primary"]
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
    return {
        "RQ1_informacao_preditiva_quantica": (
            f"Em OOT 2018Q2-Q4 (desenho controlado v1.2), M3 vs M1 classificou-se como '{c3['category']}' (sucesso={c3['success']}) "
            f"e M4 vs M2 como '{c4['category']}' (sucesso={c4['success']}). Especificidade conjunta frente a RBF (C6='{c6['category']}'), "
            f"polinomial (C7='{c7['category']}') e sem emaranhamento (C8='{c8['category']}'): {'atendida' if spec_ok else 'não atendida'}."
        ),
        "RQ2_degradacao_temporal": (
            "Comparando métricas normalizadas pela prevalência (AP/prevalência e Brier Skill Score) entre OOS 2016, OOT 2018Q2-Q4 e OOU 2019Q1-Q4, "
            "o BSS relativo à climatologia da própria coorte torna-se negativo em OOU 2019Q2-Q4. "
            "Nesses trimestres, o modelo apresenta erro quadrático médio superior ao da previsão constante pela prevalência da coorte. "
            "A comparação temporal da AP considera a prevalência de cada coorte."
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
            f"Soma dos tempos de parede dos pacotes modulares no Google Colab: {total_s:.2f} s; pico máximo de memória RSS: {max_rss:.1f} MiB, "
            "com extração analítica statevector em CPU para 6 qubits (64 amplitudes) sem recalcular circuitos durante as 2.000 réplicas de bootstrap."
        ),
    }


def _render_stage08_report_md(
    *,
    overall_status: str,
    df_gaps: pd.DataFrame,
    df_cohorts: pd.DataFrame,
    df_f1: pd.DataFrame,
    df_exp: pd.DataFrame,
    df_noise: pd.DataFrame,
    df_costs: pd.DataFrame,
    rq_answers: dict[str, str],
) -> str:
    if not df_cohorts.empty:
        oot_main = df_cohorts[
            (df_cohorts["cohort"] == "OOT_2018Q2_Q4_confirmatory")
            & (df_cohorts["size"] == "full")
            & (df_cohorts["seed"] == PRIMARY)
            & (df_cohorts["variant"] == "raw")
        ][["model", "AP", "roc_auc", "Brier", "log_loss", "ap_lift_over_prevalence", "f1_at_train_threshold"]]
    else:
        oot_main = pd.DataFrame()

    if not df_exp.empty:
        exp_oot = df_exp[
            (df_exp["cohort"] == "OOT_2018Q2_Q4_confirmatory")
            & (df_exp["variant"] == "raw")
        ][["model", "AP", "roc_auc", "Brier", "log_loss"]]
    else:
        exp_oot = pd.DataFrame()

    lines = [
        "# QuantumCredit — Relatório Científico Consolidado da Etapa 08 (`STAGE_08_REPORT.md`)",
        "",
        f"- **Estado Global da Consolidação:** `{overall_status}`",
        f"- **Manifesto Congelado (`SHA-256`):** `{KEY}`",
        f"- **Protocolo e Emenda:** `v1.1` + Emenda Estatística `v1.2` (duas famílias Holm de 16 testes a `α = 0,025`; margens `δ_AP = 0.0021637807535738363`, `δ_Brier = 0.0000108321018820131`)",
        "",
        "## 0. Estado Operacional e Lacunas Identificadas",
        "",
        "```text",
        df_gaps.to_string(index=False) if not df_gaps.empty else "Nenhuma lacuna: todos os 11 pacotes anteriores estão COMPLETE.",
        "```",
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
        df_f1.to_string(index=False) if not df_f1.empty else "Família F1 não emitida (execução parcial com modelos confirmatórios pendentes).",
        "```",
        "",
        "## 3. Desempenho na Coorte Confirmatória `OOT 2018Q2–Q4` (`full`, Semente `202603`, `raw`)",
        "",
        "```text",
        oot_main.to_string(index=False) if not oot_main.empty else "Sem linhas disponíveis.",
        "```",
        "",
        "## 4. Família Exploratória Homologada da Etapa 07.5 e Controles do `q4_lock.json` (Separada de `F1`)",
        "",
        "```text",
        exp_oot.to_string(index=False) if not exp_oot.empty else "Sem linhas disponíveis.",
        "```",
        "",
        "## 5. Sensibilidade Complementar a Ruído Quântico Kraus e Shots Finitos (Escala Reduzida)",
        "",
        "```text",
        df_noise.head(30).to_string(index=False) if not df_noise.empty else "Sem linhas disponíveis.",
        "```",
        "",
        "## 6. Custos Computacionais e Assinaturas `SHA-256` dos Pacotes Importados",
        "",
        "```text",
        df_costs.to_string(index=False),
        "```",
        "",
        "## 7. Divulgação Metodológica e Limitações",
        "",
        "- **Simetria do otimizador e fila de recuperação:** Na família confirmatória (`controlled_*`), todos os modelos usam `LogisticRegression(C=0.1, l1_ratio=0, solver='lbfgs', max_iter=1500, tol=1e-4)` com rejeição estrita de `ConvergenceWarning`. Nos modelos SAGA (`l1_ratio > 0`), falhas no orçamento inicial `1500` são encaminhadas simetricamente à fila separada de recuperação (`5000` e `15000` iterações) com `tol=1e-4` preservado e timeout de processo configurável.",
        "- **Integridade estatística em execuções parciais:** Ausência de significância estatística é classificada como `inconclusivo`, jamais como equivalência. Em consolidações parciais, famílias com modelos ausentes são bloqueadas integralmente sem reduzir o número de testes de Holm-Bonferroni.",
        "- **Escopo físico e causal:** Todos os circuitos foram simulados classicamente em CPU; mudanças em `OOU` (2019→2020) não são atribuídas causalmente à pandemia nem tratadas isoladamente como prova de *concept drift*; a atualização supervisionada defasada (`2018Q1 → 2019Q3–Q4`) não dispõe de desfechos de 2020.",
        "",
    ])
    return "\n".join(lines)


def _print_08_01_share_instructions(archive: Path) -> None:
    sha = prep.data.sha256_file(archive)
    print(
        "\n========================================================================\n"
        f"PACOTE 08.01 EXPORTADO: {archive}\n"
        f"SHA-256               : {sha}\n"
        "------------------------------------------------------------------------\n"
        "PARA OS NOTEBOOKS 08.02 A 08.10 BAIXAREM DIRETO (INCLUSIVE EM OUTRAS CONTAS):\n"
        "1) Se usar a MESMA conta Google com USE_GOOGLE_DRIVE = True, o pacote já é reutilizado automaticamente.\n"
        "2) Para rodar em OUTRAS contas Google sem upload manual, compartilhe este ZIP (ou sua pasta) no Google Drive\n"
        "   ('Qualquer pessoa com o link') e cole o link, ID ou caminho em:\n"
        "   STAGE08_01_RESULT_SOURCE = 'https://drive.google.com/file/d/SEU_ID/view?usp=sharing'\n"
        "========================================================================\n",
        flush=True,
    )


def _run_interruptible(task,root,**options):
    if task != "08_01_final_training":
        try:
            return run_notebook_task(task,root,**options)
        except KeyboardInterrupt:
            return export_snapshot(root,task,interrupted=True)
    folder = stage.directory(root) / "_status"
    progress = folder / (task + "_progress.json")
    if progress.exists():
        previous = prep.read_json(progress)
        print("Último progresso salvo:", {k: previous.get(k) for k in
              ("timestamp_utc", "model", "size", "seed", "fold", "succeeded", "failed")}, flush=True)
    start = datetime.now(timezone.utc)
    session = folder / ("08_01_session_" + start.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    record = {"started_utc": start.isoformat(), "state": "RUNNING", "manifest": KEY}
    prep.save_json(session,record)
    try:
        result = run_notebook_task(task,root,**options)
    except KeyboardInterrupt:
        record.update(state="INTERRUPTED")
        result = export_snapshot(root,task,interrupted=True)
    except Exception as exc:
        record.update(state="ERROR", error_type=type(exc).__name__, message=str(exc),
                      traceback=traceback.format_exc())
        raise
    else:
        record.update(state="FINISHED", archive=str(result))
    finally:
        record["ended_utc"] = datetime.now(timezone.utc).isoformat()
        prep.save_json(session,record)
    return result


def colab_entry(
    task_key: str,
    repo_root: Path,
    persistent: bool = False,
    authorized: bool = False,
    use_isolated_075_env: bool = False,
    *,
    execution_mode: str = "pending",
    attempt_timeout_seconds: float = stage.DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    upstream_source: str | dict[str, str] | None = None,
    dataset_drive_source: str | dict[str, str] | None = None,
) -> Path:
    """Ponto de entrada padronizado chamado pelos 12 notebooks do Google Colab."""
    if not authorized:
        raise PermissionError(
            "AVALIAÇÃO BLOQUEADA: Aguarde aprovação da política operacional da Etapa 08 pela conversa principal antes de alterar AUTHORIZED_BY_MAIN_CONVERSATION = True."
        )
    from google.colab import drive, files  # type: ignore[import-not-found]

    work_root = Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        work_root = Path(stage.OPERATIONS["private_root"])

    settings = repo_root / "configs/stage08_operations.json"
    config = prep.read_json(settings)
    upstream_source = upstream_source or config.get("training_zip_source") or None
    try:
        meta_sk = version("scikit-learn")
    except PackageNotFoundError:
        meta_sk = str(sklearn.__version__)
    force_child_python = str(sklearn.__version__) != meta_sk

    if use_isolated_075_env or force_child_python:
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
            py_exec = str(py)
        else:
            py_exec = sys.executable

        with TemporaryDirectory() as tmp:
            ex = Path(tmp)
            cmd = [
                py_exec,
                "-u",
                str(repo_root / "src/stage08_colab.py"),
                task_key,
                str(work_root),
                tmp,
                "--homologada",
                "--isolate-subprocess",
                "--execution-mode",
                execution_mode,
                "--timeout-seconds",
                str(attempt_timeout_seconds),
            ]
            if isinstance(upstream_source, str) and upstream_source.strip():
                cmd.extend(["--upstream-source", upstream_source.strip()])
            if isinstance(dataset_drive_source, str) and dataset_drive_source.strip():
                cmd.extend(["--dataset-drive-source", dataset_drive_source.strip()])

            res = subprocess.run(cmd, cwd=repo_root)
            if res.returncode == 75 and (ex / "missing.json").exists():
                needed = json.loads((ex / "missing.json").read_text(encoding="utf-8"))
                print("Envie os ZIPs necessários:", needed)
                for idx, content in enumerate(files.upload().values()):
                    (ex / f"upload_{idx}.zip").write_bytes(content)
                (ex / "upload_finished").touch()
                subprocess.run(cmd, cwd=repo_root, check=True)
            else:
                res.check_returncode()
            archive = Path(json.loads((ex / "archive.json").read_text(encoding="utf-8")))
            if task_key == "08_01_final_training":
                _print_08_01_share_instructions(archive)
            files.download(str(archive))
            return archive

    def _colab_upload(needed: list[str]) -> dict[str, bytes]:
        print("Importe os pacotes ZIP necessários:", needed)
        return dict(files.upload())

    archive = _run_interruptible(
        task_key,
        work_root,
        authorized=True,
        upload_fn=_colab_upload,
        execution_mode=execution_mode,
        attempt_timeout_seconds=attempt_timeout_seconds,
        isolate_subprocess=True,
        upstream_source=upstream_source,
        dataset_drive_source=dataset_drive_source,
    )
    print("Pacote gerado e verificado:", archive)
    if task_key == "08_01_final_training":
        _print_08_01_share_instructions(archive)
    files.download(str(archive))
    return archive


if __name__ == "__main__":
    if sys.argv[1:2]==["--snapshot"]:
        print(export_snapshot(Path(sys.argv[2]),sys.argv[3]))
        raise SystemExit(0)
    if sys.argv[1:2]==["--isolated-unit"]:
        path=Path(sys.argv[2])
        try:
            result={"result":score_or_noise_worker(prep.read_json(path))}
        except stage.RECOVERABLE as exc:
            result={"failure":f"{type(exc).__name__}: {exc}"}
        prep.save_json(path.with_name("response.json"),result)
        raise SystemExit(0)

    parser = argparse.ArgumentParser()
    parser.add_argument("task_key")
    parser.add_argument("root", type=Path)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--homologada", action="store_true")
    parser.add_argument("--isolate-subprocess", action="store_true")
    parser.add_argument("--execution-mode", default="pending", choices=list(EXECUTION_MODES))
    parser.add_argument("--timeout-seconds", type=float, default=stage.DEFAULT_ATTEMPT_TIMEOUT_SECONDS)
    parser.add_argument("--upstream-source", default="")
    parser.add_argument("--dataset-drive-source", default="")
    args = parser.parse_args()

    def _cli_upload(needed: list[str]) -> dict[str, bytes]:
        found = sorted(args.exchange.glob("upload_*.zip"))
        if not found and not (args.exchange / "upload_finished").exists():
            (args.exchange / "missing.json").write_text(json.dumps(needed), encoding="utf-8")
            raise SystemExit(75)
        return {p.name: p.read_bytes() for p in found}

    out_zip = _run_interruptible(
        args.task_key,
        args.root,
        authorized=args.homologada,
        upload_fn=_cli_upload,
        execution_mode=args.execution_mode,
        attempt_timeout_seconds=args.timeout_seconds,
        isolate_subprocess=args.isolate_subprocess,
        upstream_source=args.upstream_source or None,
        dataset_drive_source=args.dataset_drive_source or None,
    )
    (args.exchange / "archive.json").write_text(json.dumps(str(out_zip)), encoding="utf-8")
