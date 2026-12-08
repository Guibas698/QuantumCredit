"""Experimentos externos congelados da Etapa 08. A entrada pública exige homologação explícita."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from time import monotonic, perf_counter
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
import warnings
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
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

CONVERGENCE_POLICY_ID = "stage08_fault_tolerant_recovery_queue_v2"
BASE_LOGISTIC_MAX_ITER = 1500
SAGA_RECOVERY_BUDGETS: tuple[int, ...] = (5000, 15000)
SAGA_ITER_LADDER: tuple[int, ...] = (BASE_LOGISTIC_MAX_ITER, *SAGA_RECOVERY_BUDGETS)
DEFAULT_ATTEMPT_TIMEOUT_SECONDS: float = 1800.0
SAGA_MAX_FIT_SECONDS: float = DEFAULT_ATTEMPT_TIMEOUT_SECONDS
EXPECTED_SKLEARN_VERSION = "1.6.1"


RECOVERABLE = (ConvergenceWarning, FloatingPointError, OverflowError, np.linalg.LinAlgError, TimeoutError)


class CriticalIntegrityError(ValueError):
    """Violação crítica de integridade científica, criptográfica ou de privacidade (nunca recuperável)."""


def is_saga_model_spec(spec: dict[str, Any]) -> bool:
    """Identifica simetricamente todos os modelos cuja regressão logística utiliza o solver SAGA (`l1_ratio > 0`)."""
    if spec.get("enrichment"):
        inner = {k: v for k, v in spec.items() if k != "enrichment"}
        return is_saga_model_spec(inner)
    if spec.get("engine") == "stage075":
        mod = spec.get("config", {}).get("model", {})
        return mod.get("family") == "logistic" and float(mod.get("l1_ratio", 0.0) or 0.0) > 0.0
    return spec.get("family") == "logistic" and float(spec.get("params", {}).get("l1_ratio", 0.0) or 0.0) > 0.0


def allowed_budgets_for_spec(spec: dict[str, Any]) -> tuple[int, ...]:
    """Orçamento inicial 1.500 para todos; fila separada de recuperação (5.000 e 15.000) exclusiva e simétrica para SAGA."""
    return SAGA_ITER_LADDER if is_saga_model_spec(spec) else (BASE_LOGISTIC_MAX_ITER,)

OPERATIONS = prep.read_json(ROOT / "configs/stage08_operations.json")
DRIVE_DATASET_FOLDER_ID = OPERATIONS["dataset_folder_id"]
DRIVE_DATASET_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_DATASET_FOLDER_ID}"
DRIVE_DATASET_ARCHIVES = OPERATIONS["dataset_archives"]


def runtime_library_versions() -> dict[str, Any]:
    """Inspeciona tanto os metadados instalados via pip quanto os módulos efetivamente carregados em memória."""
    mod_map = {
        "scikit-learn": "sklearn",
        "numpy": "numpy",
        "scipy": "scipy",
        "pandas": "pandas",
        "pyarrow": "pyarrow",
        "joblib": "joblib",
        "xgboost": "xgboost",
        "catboost": "catboost",
        "lightgbm": "lightgbm",
        "pennylane": "pennylane",
    }
    installed: dict[str, str] = {}
    loaded: dict[str, str] = {}
    for dist_name, mod_name in mod_map.items():
        try:
            installed[dist_name] = pkg_version(dist_name)
        except PackageNotFoundError:
            installed[dist_name] = "not_installed"
        mod_obj = sys.modules.get(mod_name)
        if mod_obj is not None and hasattr(mod_obj, "__version__"):
            loaded[dist_name] = str(mod_obj.__version__)
    return {
        "python": sys.version.split()[0],
        "sklearn_runtime": str(sklearn.__version__),
        "sklearn_metadata": installed["scikit-learn"],
        "sklearn_runtime_matches_metadata": str(sklearn.__version__) == installed["scikit-learn"],
        "sklearn_matches_expected_1_6_1": str(sklearn.__version__) == EXPECTED_SKLEARN_VERSION,
        "installed_metadata": installed,
        "loaded_in_memory": loaded,
    }


def extract_drive_id(source: str) -> tuple[str, str] | None:
    """Extrai ('file' | 'folder', drive_id) de links compartilhados do Google Drive ou IDs puros."""
    s = (source or "").strip()
    if not s:
        return None
    if re.fullmatch(r"[A-Za-z0-9_-]{20,80}", s):
        return ("file", s)
    if "drive.google.com" not in s and "drive.usercontent.google.com" not in s and "docs.google.com" not in s:
        return None
    m_folder = re.search(r"/folders/([A-Za-z0-9_-]{15,80})", s)
    if m_folder:
        return ("folder", m_folder.group(1))
    m_file = re.search(r"/file/d/([A-Za-z0-9_-]{15,80})", s)
    if m_file:
        return ("file", m_file.group(1))
    parsed = urlparse(s)
    qs = parse_qs(parsed.query)
    if "id" in qs and qs["id"]:
        return ("file", qs["id"][0])
    return None


def _looks_like_html(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return True
    with path.open("rb") as fh:
        head = fh.read(1024).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<title>google drive" in head


def _download_drive_via_requests(file_id: str, dest_tmp: Path) -> bool:
    session = requests.Session()
    headers = {"User-Agent": "QuantumCredit-Stage08-Colab/1.0"}
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with session.get(url, headers=headers, stream=True, timeout=(25, 180)) as resp:
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            html_text = resp.text
            m_act = re.search(r'<form[^>]+id="download-form"[^>]+action="([^"]+)"', html_text)
            if not m_act:
                return False
            action_url = m_act.group(1).replace("&amp;", "&")
            params = dict(re.findall(r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html_text))
            with session.get(action_url, params=params, headers=headers, stream=True, timeout=(25, 300)) as r2:
                r2.raise_for_status()
                if "text/html" in (r2.headers.get("Content-Type") or "").lower():
                    return False
                with dest_tmp.open("wb") as out_fh:
                    for chunk in r2.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out_fh.write(chunk)
        else:
            with dest_tmp.open("wb") as out_fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out_fh.write(chunk)
    return dest_tmp.exists() and not _looks_like_html(dest_tmp)


def _download_drive_via_colab_oauth(file_id: str, dest_tmp: Path) -> bool:
    if "google.colab" not in sys.modules:
        try:
            import google.colab  # noqa: F401
        except ImportError:
            return False
    from google.colab import auth  # type: ignore[import-not-found]
    import google.auth
    from google.auth.transport.requests import Request

    auth.authenticate_user()
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.readonly"])
    if not creds.valid:
        creds.refresh(Request())
    api_url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true"
    with requests.get(
        api_url,
        headers={"Authorization": f"Bearer {creds.token}"},
        stream=True,
        timeout=(25, 300),
    ) as resp:
        resp.raise_for_status()
        with dest_tmp.open("wb") as out_fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out_fh.write(chunk)
    return dest_tmp.exists() and not _looks_like_html(dest_tmp)


def download_google_drive_file(
    file_id: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    allow_colab_auth: bool = True,
) -> dict[str, Any]:
    """Baixa arquivo do Google Drive suportando links públicos, gdown e OAuth multi-conta do Colab,
    com verificação obrigatória de tamanho e SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            sz_ok = expected_bytes is None or dest.stat().st_size == int(expected_bytes)
            sha_val = prep.data.sha256_file(dest) if sz_ok else ""
            if sz_ok and (expected_sha256 is None or sha_val == expected_sha256):
                return {"method": "cache_reused", "sha256": sha_val, "bytes": dest.stat().st_size, "cache_reused": True}

        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.unlink(missing_ok=True)
        errors: list[str] = []
        method_used = ""

        try:
            if _download_drive_via_requests(file_id, tmp):
                method_used = "drive_usercontent_http"
        except Exception as exc:
            errors.append(f"http:{type(exc).__name__}:{exc}")
            tmp.unlink(missing_ok=True)

        if not method_used:
            try:
                import gdown  # type: ignore[import-not-found]

                out = gdown.download(id=file_id, output=str(tmp), quiet=False, fuzzy=True)
                if out and tmp.exists() and not _looks_like_html(tmp):
                    method_used = "gdown"
                else:
                    tmp.unlink(missing_ok=True)
            except Exception as exc:
                errors.append(f"gdown:{type(exc).__name__}:{exc}")
                tmp.unlink(missing_ok=True)

        if not method_used and allow_colab_auth:
            try:
                if _download_drive_via_colab_oauth(file_id, tmp):
                    method_used = "colab_oauth_drive_v3"
            except Exception as exc:
                errors.append(f"colab_oauth:{type(exc).__name__}:{exc}")
                tmp.unlink(missing_ok=True)

        if not method_used or not tmp.exists():
            tmp.unlink(missing_ok=True)
            raise IOError(f"Falha ao baixar ID {file_id!r} do Google Drive ({'; '.join(errors) or 'resposta HTML/vazia'}).")

        actual_bytes = tmp.stat().st_size
        if expected_bytes is not None and actual_bytes != int(expected_bytes):
            tmp.unlink(missing_ok=True)
            raise CriticalIntegrityError(
                f"Tamanho divergente em {dest.name}: esperado {expected_bytes} B, obtido {actual_bytes} B."
            )
        actual_sha = prep.data.sha256_file(tmp)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise CriticalIntegrityError(
                f"SHA-256 divergente em {dest.name}: esperado {expected_sha256}, obtido {actual_sha}."
            )
        os.replace(tmp, dest)
        return {"method": method_used, "sha256": actual_sha, "bytes": actual_bytes, "cache_reused": False}


def acquire_partition_with_drive_fallback(
    part: str,
    cache: Path,
    drive_source: str | dict[str, str] | None = None,
    prefer_mendeley: bool = False,
) -> dict[str, Any]:
    """Garante o membro `.sas7bdat` verificado no cache da Etapa 02/04: reutiliza cache, tenta Mendeley HTTP 206
    e, em caso de erro (como HTTP 403), obtém o ZIP original pelo Google Drive validando SHA-256 do ZIP e do SAS."""
    rec = prep.data.SPEC[part]
    expected_sas_sha = prep.AUDIT[part]["sas"]["sha256_membro_extraido"]
    cdir = Path(cache)
    cdir.mkdir(parents=True, exist_ok=True)
    dst = cdir / f"{part}.sas7bdat"
    meta_path = cdir / f"{part}.json"

    if dst.exists() and dst.stat().st_size == int(rec["bytes"]):
        if prep.data.sha256_file(dst) == expected_sas_sha:
            if not meta_path.exists() or prep.read_json(meta_path).get("origem") != rec:
                prep.save_json(
                    meta_path,
                    {
                        "particao": part,
                        "origem": rec,
                        "sha256_membro_extraido": expected_sas_sha,
                        "crc32_verificado": int(rec["crc"]) & 0xFFFFFFFF,
                        "bytes_descompactados_disco": int(rec["bytes"]),
                        "cache_reutilizado": True,
                    },
                )
            return {"part": part, "source": "sas_cache_reused", "sas_sha256": expected_sas_sha}

    old = cdir/"raw_sas"/dst.name
    if not dst.exists() and old.is_file() and old.stat().st_size==int(rec["bytes"]) and prep.data.sha256_file(old)==expected_sas_sha:
        import shutil
        tmp=dst.with_suffix(".restore")
        shutil.copyfile(old,tmp)
        if prep.data.sha256_file(tmp)!=expected_sas_sha:
            raise CriticalIntegrityError("Erro ao copiar o cache SAS existente")
        os.replace(tmp,dst)
        return acquire_partition_with_drive_fallback(part,cache,drive_source,prefer_mendeley)

    mendeley_error: str | None = None
    if prefer_mendeley:
        try:
            raw_p, _ = prep.data.acquire_partition(part, cache_dir=cache)
            if prep.data.sha256_file(raw_p) != expected_sas_sha:
                raise ValueError(f"Hash SAS divergente via Mendeley em {part}")
            return {"part": part, "source": "mendeley_http_206", "sas_sha256": expected_sas_sha}
        except Exception as exc:
            mendeley_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[aquisição {part}] Mendeley indisponível ({mendeley_error}); acionando fallback verificado no Google Drive ({rec['arquivo']})...",
                flush=True,
            )

    archive_name = str(rec["arquivo"])
    arc_spec = DRIVE_DATASET_ARCHIVES[archive_name]
    expected_zip_sha = str(arc_spec["sha256"])
    expected_zip_bytes = int(arc_spec["bytes"])
    file_id = str(arc_spec["file_id"])

    candidate_paths: list[Path] = [
        Path(cache) / "zips" / archive_name,
        Path(OPERATIONS["owner_dataset_dir"]) / archive_name,
        Path("/content/drive/MyDrive/QuantumCredit/cache/fm12_v3/zips") / archive_name,
        Path("/content/drive/MyDrive") / archive_name,
    ]
    if isinstance(drive_source, dict):
        override = drive_source.get(archive_name) or drive_source.get(part) or ""
        if override:
            parsed = extract_drive_id(override)
            if parsed and parsed[0] == "file":
                file_id = parsed[1]
            elif Path(override).exists():
                p_ov = Path(override)
                candidate_paths.insert(0, p_ov / archive_name if p_ov.is_dir() else p_ov)
    elif isinstance(drive_source, str) and drive_source.strip():
        s_ov = drive_source.strip()
        parsed = extract_drive_id(s_ov)
        if parsed and parsed[0] == "file":
            file_id = parsed[1]
        elif parsed is None and Path(s_ov).exists():
            p_ov = Path(s_ov)
            candidate_paths.insert(0, p_ov / archive_name if p_ov.is_dir() else p_ov)

    verified_zip_path: Path | None = None
    zip_dl_info: dict[str, Any] = {}
    for cand in candidate_paths:
        if cand.is_file() and cand.stat().st_size == expected_zip_bytes:
            if prep.data.sha256_file(cand) == expected_zip_sha:
                verified_zip_path = cand
                zip_dl_info = {"method": "local_or_mounted_drive_zip_cache", "sha256": expected_zip_sha, "cache_reused": True}
                break

    if verified_zip_path is None:
        zip_dest = Path(cache) / "zips" / archive_name
        zip_dl_info = download_google_drive_file(
            file_id,
            zip_dest,
            expected_sha256=expected_zip_sha,
            expected_bytes=expected_zip_bytes,
        )
        verified_zip_path = zip_dest

    tmp_sas = dst.with_suffix(".sas7bdat.part")
    tmp_sas.unlink(missing_ok=True)
    crc = 0
    with ZipFile(verified_zip_path, "r") as zf:
        if rec["membro"] not in zf.namelist():
            raise ValueError(f"Membro {rec['membro']!r} ausente em {verified_zip_path.name}")
        with zf.open(rec["membro"], "r") as src_fh, tmp_sas.open("wb") as out_fh:
            while True:
                block = src_fh.read(1024 * 1024)
                if not block:
                    break
                crc = zlib.crc32(block, crc)
                out_fh.write(block)

    if tmp_sas.stat().st_size != int(rec["bytes"]) or (crc & 0xFFFFFFFF) != (int(rec["crc"]) & 0xFFFFFFFF):
        tmp_sas.unlink(missing_ok=True)
        raise CriticalIntegrityError(f"CRC32 ou tamanho inválido ao extrair {part} de {verified_zip_path.name}")
    actual_sas_sha = prep.data.sha256_file(tmp_sas)
    if actual_sas_sha != expected_sas_sha:
        tmp_sas.unlink(missing_ok=True)
        raise CriticalIntegrityError(f"SHA-256 SAS divergente em {part}: esperado {expected_sas_sha}, obtido {actual_sas_sha}")

    os.replace(tmp_sas, dst)
    prep.save_json(
        meta_path,
        {
            "particao": part,
            "origem": rec,
            "sha256_membro_extraido": actual_sas_sha,
            "zip_sha256_verificado": expected_zip_sha,
            "crc32_verificado": int(rec["crc"]) & 0xFFFFFFFF,
            "bytes_compactados_baixados": int(rec["compactado"]),
            "bytes_descompactados_disco": int(rec["bytes"]),
            "cache_reutilizado": bool(zip_dl_info.get("cache_reused", False)),
            "metodo_aquisicao": f"google_drive_fallback:{zip_dl_info.get('method')}",
            "mendeley_fallback_reason": mendeley_error,
        },
    )
    return {
        "part": part,
        "source": f"google_drive_fallback:{zip_dl_info.get('method')}",
        "zip_sha256": expected_zip_sha,
        "sas_sha256": actual_sas_sha,
        "mendeley_fallback_reason": mendeley_error,
    }


def verify() -> str:
    for name, expected in PLAN["sources"].items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise CriticalIntegrityError("Fonte divergente: " + name)
    for name, expected in PLAN["stage075_inventory"].items():
        if prep.data.sha256_file(ROOT / name) != expected:
            raise CriticalIntegrityError("Arquivo divergente: " + name)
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
                acquire_partition_with_drive_fallback(part, cache)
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


def _append_convergence_audit(audit_log: Path | None, entry: dict[str, Any]) -> None:
    if audit_log is None:
        return
    audit_log.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(audit_log) + ".lock"):
        with audit_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


class FitFoldFailure(RuntimeError):
    """Encapsula falha recuperável em fold específico preservando contexto, tipo original e duração."""

    def __init__(self, context: dict[str, Any], exc: BaseException, duration_seconds: float, max_iter_budget: int) -> None:
        self.context = dict(context)
        self.original_type = type(exc).__name__
        self.original_message = str(exc)
        self.is_convergence = isinstance(exc, ConvergenceWarning)
        self.duration_seconds = round(float(duration_seconds), 6)
        self.max_iter_budget = int(max_iter_budget)
        super().__init__(
            f"{self.original_type} em model={context.get('model')} size={context.get('size')} "
            f"seed={context.get('seed')} fold={context.get('fold')} (max_iter={max_iter_budget}, "
            f"{self.duration_seconds:.3f}s): {self.original_message}"
        )


def fit_single_budget(
    family: str,
    params: dict[str, Any],
    seed: int,
    device: str,
    x_mat: np.ndarray,
    y_arr: np.ndarray,
    *,
    max_iter_budget: int = BASE_LOGISTIC_MAX_ITER,
    context: dict[str, Any] | None = None,
    audit_log: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Executa uma única tentativa de ajuste com orçamento explícito `max_iter_budget`:
    - Tentativa inicial usa sempre `max_iter = 1500`;
    - Orçamentos `5000` e `15000` são aplicados exclusivamente pela fila separada de recuperação SAGA;
    - Nunca ignora `ConvergenceWarning`; em caso de falha, interrompe imediatamente esta combinação."""
    ctx = dict(context or {"model": "unknown", "size": "unknown", "seed": int(seed), "fold": "unknown"})
    is_saga = family == "logistic" and float(params.get("l1_ratio", 0.0) or 0.0) > 0.0
    effective_max_iter = int(max_iter_budget) if is_saga else BASE_LOGISTIC_MAX_ITER
    t0 = perf_counter()
    try:
        if not is_saga or effective_max_iter == BASE_LOGISTIC_MAX_ITER:
            fitted = base.fit(family, params, seed, device, x_mat, y_arr)
        else:
            fitted = base.estimator(family, params, seed, device)
            fitted.set_params(max_iter=effective_max_iter)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                fitted.fit(x_mat, y_arr)
    except CriticalIntegrityError:
        raise
    except RECOVERABLE as exc:
        dt = perf_counter() - t0
        _append_convergence_audit(
            audit_log,
            {
                "policy_id": CONVERGENCE_POLICY_ID,
                "context": ctx,
                "solver": "saga" if is_saga else family,
                "status": "failed_attempt",
                "max_iter_budget": effective_max_iter,
                "exception_type": type(exc).__name__,
                "reason": str(exc),
                "duration_seconds": round(dt, 6),
            },
        )
        raise FitFoldFailure(ctx, exc, dt, effective_max_iter) from exc

    dt = perf_counter() - t0
    diag = solver_diagnostics(fitted, family, params)
    if not bool(diag.get("converged", True)):
        cw = ConvergenceWarning(f"n_iter_ ({diag.get('n_iter_max')}) atingiu max_iter ({effective_max_iter})")
        raise FitFoldFailure(ctx, cw, dt, effective_max_iter)
    diag.update({
        "policy_id": CONVERGENCE_POLICY_ID,
        "context": ctx,
        "max_iter_budget": effective_max_iter,
        "escalated": effective_max_iter > BASE_LOGISTIC_MAX_ITER,
        "fit_seconds": round(dt, 6),
    })
    _append_convergence_audit(
        audit_log,
        {
            "policy_id": CONVERGENCE_POLICY_ID,
            "context": ctx,
            "solver": diag.get("solver"),
            "status": "converged",
            "escalated": effective_max_iter > BASE_LOGISTIC_MAX_ITER,
            "max_iter_budget": effective_max_iter,
            "n_iter_max": diag.get("n_iter_max"),
            "duration_seconds": round(dt, 6),
        },
    )
    return fitted, diag


def build_fitted_estimator(
    spec: dict[str, Any],
    x: pd.DataFrame,
    y: pd.Series,
    seed: int,
    *,
    max_iter_budget: int = BASE_LOGISTIC_MAX_ITER,
    fit_context: dict[str, Any] | None = None,
    audit_log: Path | None = None,
) -> dict[str, Any]:
    """Ajusta estimador apenas no conjunto TRAIN fornecido; retorna objeto serializável com tempos e convergência."""
    ctx = dict(fit_context or {"model": "direct", "size": len(y), "seed": int(seed), "fold": "direct"})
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
        inner = build_fitted_estimator(
            plain, x.loc[keys], y.loc[keys], seed, max_iter_budget=max_iter_budget, fit_context=ctx, audit_log=audit_log
        )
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
        params = spec["config"]["model"]
        fam = params["family"]
        underlying_model = None
        predict_fn = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                if fam == "logistic":
                    from packaging.version import Version
                    ratio = params["l1_ratio"]
                    penalty = {} if Version(sklearn.__version__) >= Version("1.8") else {
                        "penalty": "l2" if ratio == 0 else "l1" if ratio == 1 else "elasticnet"}
                    underlying_model = LogisticRegression(
                        C=params["C"], solver="saga" if ratio else "lbfgs",
                        l1_ratio=ratio if not penalty or 0 < ratio < 1 else None,
                        class_weight={0: 1, 1: params["weight"]}, tol=params.get("tol", 1e-4),
                        random_state=seed, max_iter=max_iter_budget, **penalty)
                    underlying_model.fit(train_mat, y.to_numpy())
                else:
                    predict_fn = models.learner(params, train_mat, y.to_numpy(), seed, spec["device"])
                    for cell in getattr(predict_fn, "__closure__", None) or ():
                        if hasattr(cell.cell_contents, "predict_proba"):
                            underlying_model = cell.cell_contents
                            break
                s_diag = solver_diagnostics(underlying_model, fam, params)
                if not s_diag["converged"]:
                    raise ConvergenceWarning("Iterações esgotadas no ajuste exploratório")
        except RECOVERABLE as exc:
            raise FitFoldFailure(ctx, exc, perf_counter() - t_fit, max_iter_budget) from exc
        fit_s = perf_counter() - t_fit
        s_diag.update(policy_id=CONVERGENCE_POLICY_ID, context=ctx,
                      max_iter_budget=max_iter_budget if fam == "logistic" else None,
                      escalated=max_iter_budget > BASE_LOGISTIC_MAX_ITER, fit_seconds=round(fit_s, 6))
        return {
            "kind": "stage075",
            "rep_obj": rep_obj,
            "model": underlying_model,
            "predict_fn": None if underlying_model is not None else predict_fn,
            "feature_extraction_seconds": float(rep_obj.fit_feature_seconds_),
            "fit_seconds": float(fit_s),
            "solver_convergence": s_diag,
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
    model, s_diag = fit_single_budget(
        spec["family"],
        spec["params"],
        seed,
        spec["device"],
        train_mat,
        y.to_numpy(),
        max_iter_budget=max_iter_budget,
        context=ctx,
        audit_log=audit_log,
    )
    fit_s = perf_counter() - t_fit
    return {
        "kind": "frozen",
        "spec": dict(spec),
        "pipe": pipe,
        "model": model,
        "feature_extraction_seconds": float(feat_s),
        "fit_seconds": float(fit_s),
        "solver_convergence": s_diag,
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
            raise CriticalIntegrityError(f"Identificador individual de contrato detectado no artefato exportado: {path}")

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
            raise CriticalIntegrityError(f"Objeto pandas com linhas/identificadores no artefato exportado: {path}")
        if isinstance(o, np.ndarray):
            count += 1
            if o.ndim >= 1 and o.shape[0] >= max_rows:
                raise CriticalIntegrityError(f"Matriz com {o.shape[0]} linhas no artefato exportado: {path}")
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
                raise CriticalIntegrityError(f"Sequência com {len(o)} elementos no artefato exportado: {path}")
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


def train_model_artifact(
    private: Path,
    spec: dict[str, Any],
    seed: int,
    size: Any,
    *,
    model_name: str = "unspecified",
    max_iter_budget: int = BASE_LOGISTIC_MAX_ITER,
    audit_log: Path | None = None,
    fold_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Executa o treinamento completo em TRAIN (OOF 3 folds + calibração independente 2016Q4 + ajuste final),
    identificando modelo, escala, semente e fold em cada ajuste."""
    fold_convergence: dict[str, dict[str, Any]] = {}
    with prep.data.meter() as train_cost:
        x, y = prep.train_fold(private, "final", None if size == "full" else (size, seed))
        phase_dir = private / "oof_stage08" / base.signature([KEY, CONVERGENCE_POLICY_ID, spec, size, seed,
            prep.membership(x.index),runtime_library_versions()["installed_metadata"]])
        phase_dir.mkdir(parents=True, exist_ok=True)
        oof = np.empty(len(y), dtype=np.float64)
        oof_feat_s = 0.0
        oof_fit_s = 0.0
        for fold_idx, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y), start=1):
            fold_name = f"oof_fold_{fold_idx}"
            if fold_callback is not None:
                fold_callback(fold_name)
            fold_ctx = {"model": model_name, "size": size, "seed": int(seed), "fold": fold_name}
            phase = phase_dir / (fold_name + ".json")
            if phase.is_file():
                saved = base.unpack(prep.read_json(phase))
                if saved["members"] != prep.membership(x.index[b]) or not saved["diag"]["converged"]:
                    raise CriticalIntegrityError(f"Checkpoint OOF incompatível: {phase}")
                oof[b] = saved["p"]
                fold_convergence[fold_name] = saved["diag"]
                oof_feat_s += saved["features_s"]
                oof_fit_s += saved["fit_s"]
                continue
            fold_est = build_fitted_estimator(
                spec,
                x.iloc[a],
                y.iloc[a],
                seed,
                max_iter_budget=max_iter_budget,
                fit_context=fold_ctx,
                audit_log=audit_log,
            )
            fold_convergence[fold_name] = fold_est["solver_convergence"]
            oof_feat_s += fold_est["feature_extraction_seconds"]
            oof_fit_s += fold_est["fit_seconds"]
            p_fold, f_diag = score_fitted_estimator(fold_est, x.iloc[b], None, with_diagnostics=False)
            oof_feat_s += f_diag["feature_extraction_seconds"]
            oof[b] = p_fold
            base.checked_json(phase,dict(members=prep.membership(x.index[b]),p=p_fold.tolist(),
                diag=fold_convergence[fold_name],features_s=fold_est["feature_extraction_seconds"]+f_diag["feature_extraction_seconds"],
                fit_s=fold_est["fit_seconds"]))

        # Coorte interna de calibração das Etapas 05-07 (base ajustada em 2016Q1-Q3, nunca in-sample em Q4).
        q = prep.data.extract_quarters(x.index.to_series())
        dev = q.ne("2016Q4")
        buckets = base.buckets(x.index)
        lo, width, _ = base.CFG["q4_percent"]
        cal = ~dev & (buckets >= lo) & (buckets < lo + width)
        if fold_callback is not None:
            fold_callback("calibration_2016Q1_Q3")
        cal_ctx = {"model": model_name, "size": size, "seed": int(seed), "fold": "calibration_2016Q1_Q3"}
        cal_est = build_fitted_estimator(
            spec,
            x.loc[dev],
            y.loc[dev],
            seed,
            max_iter_budget=max_iter_budget,
            fit_context=cal_ctx,
            audit_log=audit_log,
        )
        fold_convergence["calibration_2016Q1_Q3"] = cal_est["solver_convergence"]
        cal_p, cal_diag = score_fitted_estimator(cal_est, x.loc[cal], x.loc[q.eq("2016Q3")], with_diagnostics=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            sigmoid = LogisticRegression(C=1e6, max_iter=1000).fit(base.logits(cal_p), y.loc[cal].to_numpy())

        def adjust(p: np.ndarray) -> np.ndarray:
            return sigmoid.predict_proba(base.logits(p))[:, 1]

        thresholds = {k: stage06.f1_threshold(y, p) for k, p in [("raw", oof), ("sigmoid", adjust(oof))]}
        if fold_callback is not None:
            fold_callback("final_full_fit")
        final_ctx = {"model": model_name, "size": size, "seed": int(seed), "fold": "final_full_fit"}
        final_est = build_fitted_estimator(
            spec,
            x,
            y,
            seed,
            max_iter_budget=max_iter_budget,
            fit_context=final_ctx,
            audit_log=audit_log,
        )
        fold_convergence["final_full_fit"] = final_est["solver_convergence"]

    final_conv = dict(final_est["solver_convergence"])
    final_conv.update({
        "policy_id": CONVERGENCE_POLICY_ID,
        "max_iter_budget": int(max_iter_budget),
        "converged": all(bool(fc.get("converged", False)) for fc in fold_convergence.values()),
        "escalated_any_fold": any(bool(fc.get("escalated", False)) for fc in fold_convergence.values()),
        "max_iter_across_folds": int(
            max(int(fc.get("max_iter", BASE_LOGISTIC_MAX_ITER)) for fc in fold_convergence.values())
        ),
        "n_iter_max_across_folds": int(
            max(int(fc.get("n_iter_max", 0)) for fc in fold_convergence.values())
        ),
        "folds": fold_convergence,
    })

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
        "solver_convergence": final_conv,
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


def _collect_sklearn_versions(obj: Any) -> set[str]:
    found: set[str] = set()
    seen: set[int] = set()

    def walk(o: Any, depth: int) -> None:
        if depth > 14 or o is None or isinstance(o, (str, bytes, bool, int, float, np.ndarray, np.generic)):
            return
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, BaseEstimator):
            ver = getattr(o, "_sklearn_version", None)
            if isinstance(ver, str) and ver:
                found.add(ver)
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
            return
        if isinstance(o, (list, tuple)):
            for v in o:
                walk(v, depth + 1)
            return
        st = getattr(o, "__dict__", None)
        if isinstance(st, dict):
            for v in st.values():
                walk(v, depth + 1)

    walk(obj, 0)
    return found


def inspect_checkpoint_compatibility(slim: dict[str, Any], meta: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Verifica se um checkpoint `.joblib` existente convergiu integralmente e foi serializado com
    versões compatíveis das bibliotecas científicas (especialmente `scikit-learn`)."""
    conv = meta.get("train_summary", {}).get("solver_convergence", {})
    if not bool(conv.get("converged", False)):
        return False, {"reason": "checkpoint_not_converged"}

    runtime_sk = str(sklearn.__version__)
    est_sk_versions = sorted(_collect_sklearn_versions(slim))
    for v in est_sk_versions:
        if v != runtime_sk:
            return False, {
                "reason": "sklearn_estimator_version_mismatch",
                "checkpoint_sklearn": v,
                "runtime_sklearn": runtime_sk,
            }

    saved_libs = meta.get("library_versions", {}).get("loaded_in_memory") or meta.get("library_versions", {}).get("installed_metadata") or {}
    saved_sk = saved_libs.get("scikit-learn")
    if saved_sk and saved_sk != "not_installed" and saved_sk != runtime_sk:
        return False, {
            "reason": "metadata_sklearn_version_mismatch",
            "checkpoint_sklearn": saved_sk,
            "runtime_sklearn": runtime_sk,
        }
    saved_np = saved_libs.get("numpy")
    runtime_np = str(np.__version__)
    if saved_np and saved_np != "not_installed" and saved_np.split(".")[0] != runtime_np.split(".")[0]:
        return False, {
            "reason": "numpy_major_version_mismatch",
            "checkpoint_numpy": saved_np,
            "runtime_numpy": runtime_np,
        }
    return True, {"sklearn_versions_verified": est_sk_versions or [runtime_sk], "runtime_sklearn": runtime_sk}


def load_valid_trained_artifact(
    root: Path,
    private: Path | None,
    name: str,
    size: Any,
    seed: int,
    *,
    hydrate: bool = True,
) -> dict[str, Any] | None:
    """Carrega um checkpoint `.joblib` válido, convergido e compatível sem realizar retreinamento silencioso."""
    path = trained_artifact_path(root, name, size, seed)
    meta_path = path.with_suffix(".json")
    if not (path.exists() and meta_path.exists()):
        return None
    meta = prep.read_json(meta_path)
    if (meta.get("model"),meta.get("size"),meta.get("seed")) != (name,size,seed):
        raise CriticalIntegrityError(f"Identidade divergente no checkpoint {path}")
    if meta.get("manifest") != KEY or meta.get("joblib_sha256") != prep.data.sha256_file(path):
        raise CriticalIntegrityError(f"Checkpoint divergente: {path}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            loaded_slim = joblib.load(path)
        except InconsistentVersionWarning:
            return None
    is_compat, compat_info = inspect_checkpoint_compatibility(loaded_slim, meta)
    if not is_compat:
        return None
    n_tr_meta = int(meta.get("train_summary", {}).get("n_train", PRIVATE_ROW_LIMIT))
    assert_no_private_rows(loaded_slim, max_rows=min(PRIVATE_ROW_LIMIT, max(128, n_tr_meta)))
    if not hydrate:
        out = dict(loaded_slim)
        out["checkpoint_reused"] = True
        out["checkpoint_compatibility"] = compat_info
        return out
    if private is None:
        raise ValueError("`private` é obrigatório quando `hydrate=True`")
    hydrated = hydrate_trained_artifact(loaded_slim, private, size, seed)
    hydrated["checkpoint_reused"] = True
    hydrated["checkpoint_compatibility"] = compat_info
    return hydrated


def save_trained_artifact(root: Path, name: str, size: Any, seed: int, trained: dict[str, Any]) -> Path:
    """Persiste imediatamente o estimador convergido e verificado sem linhas individuais."""
    conv = trained.get("train_summary", {}).get("solver_convergence", {})
    if not bool(conv.get("converged", False)):
        raise ValueError(f"Vedado salvar estimador não convergido: {name} {size}_{seed}")
    path = trained_artifact_path(root, name, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = path.with_suffix(".json")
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
            "convergence_policy_id": CONVERGENCE_POLICY_ID,
            "library_versions": runtime_library_versions(),
            "train_summary": trained["train_summary"],
        },
    )
    return path


def ensure_trained_artifact(
    root: Path,
    private: Path,
    name: str,
    size: Any,
    seed: int,
    *,
    max_iter_budget: int = BASE_LOGISTIC_MAX_ITER,
    fold_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    path = trained_artifact_path(root, name, size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_log = directory(root) / "_trained_models" / "_convergence_audit.jsonl"
    with FileLock(str(path.with_suffix(".lock"))):
        existing = load_valid_trained_artifact(root, private, name, size, seed, hydrate=True)
        if existing is not None:
            return existing
        trained = train_model_artifact(
            private,
            PLAN["models"][name],
            seed,
            size,
            model_name=name,
            max_iter_budget=max_iter_budget,
            audit_log=audit_log,
            fold_callback=fold_callback,
        )
        save_trained_artifact(root, name, size, seed, trained)
        trained["checkpoint_reused"] = False
        return trained


def execute_training_attempt(
    root: Path,
    private: Path,
    name: str,
    size: Any,
    seed: int,
    *,
    max_iter_budget: int = BASE_LOGISTIC_MAX_ITER,
    timeout_seconds: float = DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    isolate_subprocess: bool = False,
    fold_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Executa uma tentativa isolada `(name, size, seed)` com orçamento `max_iter_budget` e timeout configurável.

    Quando `isolate_subprocess=True` (padrão no Google Colab), executa em processo filho independente e
    encerra efetivamente o processo (`proc.kill()`) caso `timeout_seconds` seja atingido."""
    existing = load_valid_trained_artifact(root, None, name, size, seed, hydrate=False)
    if existing is not None:
        return {
            "ok": True,
            "reused": True,
            "fold": "checkpoint_reused",
            "max_iter_budget": int(max_iter_budget),
            "duration_seconds": 0.0,
        }

    t_start = monotonic()
    if not isolate_subprocess:
        last_fold = "setup"

        def _on_fold(f_name: str) -> None:
            nonlocal last_fold
            last_fold = f_name
            if fold_callback is not None:
                fold_callback(f_name)
            if timeout_seconds > 0 and (monotonic() - t_start) > timeout_seconds:
                raise TimeoutError(f"Timeout ({timeout_seconds}s) atingido ao entrar em {f_name}")

        try:
            ensure_trained_artifact(
                root,
                private,
                name,
                size,
                seed,
                max_iter_budget=max_iter_budget,
                fold_callback=_on_fold,
            )
            return {
                "ok": True,
                "reused": False,
                "fold": "final_full_fit",
                "max_iter_budget": int(max_iter_budget),
                "duration_seconds": round(monotonic() - t_start, 6),
            }
        except (CriticalIntegrityError, PermissionError, KeyboardInterrupt):
            raise
        except FitFoldFailure as ff:
            return {
                "ok": False,
                "recoverable": True,
                "is_convergence": ff.is_convergence,
                "timed_out": isinstance(ff.__cause__, TimeoutError),
                "fold": str(ff.context.get("fold", last_fold)),
                "exception_type": ff.original_type,
                "reason": ff.original_message,
                "max_iter_budget": int(max_iter_budget),
                "duration_seconds": round(monotonic() - t_start, 6),
            }
        except TimeoutError as te:
            return {
                "ok": False,
                "recoverable": True,
                "is_convergence": False,
                "timed_out": True,
                "fold": last_fold,
                "exception_type": "TimeoutError",
                "reason": str(te),
                "max_iter_budget": int(max_iter_budget),
                "duration_seconds": round(monotonic() - t_start, 6),
            }
        except RECOVERABLE as exc:
            return {
                "ok": False,
                "recoverable": True,
                "is_convergence": isinstance(exc, ConvergenceWarning),
                "timed_out": False,
                "fold": last_fold,
                "exception_type": type(exc).__name__,
                "reason": str(exc),
                "max_iter_budget": int(max_iter_budget),
                "duration_seconds": round(monotonic() - t_start, 6),
            }

    # Execução em subprocesso isolado com kill efetivo ao estourar timeout_seconds
    with TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        hb_file = tmp_p / "heartbeat.json"
        res_file = tmp_p / "result.json"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker-train-unit",
            str(root),
            str(private),
            str(name),
            str(size),
            str(int(seed)),
            str(int(max_iter_budget)),
            str(hb_file),
            str(res_file),
        ]
        worker_output = tmp_p / "worker.log"
        with worker_output.open("w", encoding="utf8") as stream:
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        seen_fold = ""
        last_update=monotonic()
        try:
            while proc.poll() is None:
                if hb_file.exists():
                    try:
                        cur_f = json.loads(hb_file.read_text(encoding="utf-8")).get("fold", "")
                        if cur_f and cur_f != seen_fold:
                            seen_fold = cur_f
                            if fold_callback is not None:
                                fold_callback(cur_f)
                    except (FileNotFoundError,json.JSONDecodeError):
                        pass
                if timeout_seconds > 0 and (monotonic() - t_start) > timeout_seconds:
                    proc.kill()
                    proc.wait(timeout=10)
                    return {
                        "ok": False,
                        "recoverable": True,
                        "is_convergence": False,
                        "timed_out": True,
                        "fold": seen_fold or "subprocess_running",
                        "exception_type": "TimeoutError",
                        "reason": f"Processo encerrado via kill() após exceder timeout de {timeout_seconds}s",
                        "max_iter_budget": int(max_iter_budget),
                        "duration_seconds": round(monotonic() - t_start, 6),
                    }
                if fold_callback is not None and monotonic()-last_update >= 60:
                    fold_callback(seen_fold or "preparando")
                    last_update=monotonic()
                time.sleep(0.5)
            out_tail = worker_output.read_text(encoding="utf8",errors="replace")[-2000:]
        except KeyboardInterrupt:
            proc.kill()
            proc.wait(timeout=10)
            raise

        if res_file.exists():
            payload = json.loads(res_file.read_text(encoding="utf-8"))
            if payload.get("critical_integrity"):
                raise CriticalIntegrityError(payload.get("reason", "Violação crítica de integridade no worker"))
            payload["duration_seconds"] = round(monotonic() - t_start, 6)
            return payload

        if proc.returncode == 0:
            return {
                "ok": True,
                "reused": False,
                "fold": seen_fold or "final_full_fit",
                "max_iter_budget": int(max_iter_budget),
                "duration_seconds": round(monotonic() - t_start, 6),
            }
        raise RuntimeError(f"Worker encerrou sem resultado verificável ({proc.returncode}): {out_tail}")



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


def _worker_train_unit_cli(argv: list[str]) -> int:
    root = Path(argv[0])
    private = Path(argv[1])
    name = argv[2]
    size: Any = "full" if argv[3] == "full" else int(argv[3])
    seed = int(argv[4])
    max_iter_budget = int(argv[5])
    hb_file = Path(argv[6])
    res_file = Path(argv[7])
    last_fold = "setup"

    def _hb(fold_name: str) -> None:
        nonlocal last_fold
        last_fold = fold_name
        tmp_hb = hb_file.with_suffix(".tmp")
        tmp_hb.write_text(json.dumps({"fold": fold_name, "ts": time.time()}), encoding="utf-8")
        os.replace(tmp_hb, hb_file)

    try:
        res = execute_training_attempt(
            root,
            private,
            name,
            size,
            seed,
            max_iter_budget=max_iter_budget,
            timeout_seconds=0.0,
            isolate_subprocess=False,
            fold_callback=_hb,
        )
        res_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return 0 if res.get("ok") else 86
    except CriticalIntegrityError as cie:
        res_file.write_text(
            json.dumps({"ok": False, "critical_integrity": True, "fold": last_fold, "reason": str(cie)}, ensure_ascii=False),
            encoding="utf-8",
        )
        return 88


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker-train-unit":
        from stage08 import _worker_train_unit_cli as run_worker
        raise SystemExit(run_worker(sys.argv[2:]))
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("root", type=Path)
    parser.add_argument("--homologada", action="store_true")
    args = parser.parse_args()
    print(main(args.name, args.root, args.homologada))
