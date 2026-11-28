"""QuantumCredit — Módulo modular e reproduzível da Etapa 02.

Projetado para:
1. Importação direta a partir do repositório (`src/stage02.py`) ou incorporação autocontida
   nos notebooks executáveis no Google Colab (`notebooks/02_01_*.ipynb` .. `02_05_*.ipynb`).
2. Execução leve de testes unitários matemáticos e estruturais no ambiente local (`tests/`),
   sem exigir downloads volumosos nem treinamentos pesados localmente.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import psutil
import requests

SEED = 202602
DATASET_DOI = "10.17632/bzr2rxttvz.3"
PAPER_DOI = "10.1016/j.dib.2024.110262"
PAPER_PMCID = "PMC11220865"

# Especificação canônica dos membros SAS do segmento FM12 Red (Mendeley Data v3).
DEFAULT_SPEC: dict[str, dict[str, Any]] = {
    "TRAIN": {
        "url": "https://data.mendeley.com/public-files/datasets/bzr2rxttvz/files/e00b8817-e716-4e2f-958b-43af6bdf5f77/file_downloaded",
        "arquivo": "FM DataV2.zip",
        "zip_bytes_totais": 1076041235,
        "zip_sha256_publicado": "972ae10fdd4d25f96c5ee320c2c1989e7bb465ca958621c4963579367572f45f",
        "membro": "FM DataV2/SAS/FM12/red/train.sas7bdat",
        "offset": 703509682,
        "compactado": 8069043,
        "bytes": 34865152,
        "crc": 182636980,
        "linhas_cabecalho": 263029,
        "colunas": 1468,
        "fim": "DFlag",
    },
    "OOS": {
        "url": "https://data.mendeley.com/public-files/datasets/bzr2rxttvz/files/e00b8817-e716-4e2f-958b-43af6bdf5f77/file_downloaded",
        "arquivo": "FM DataV2.zip",
        "zip_bytes_totais": 1076041235,
        "zip_sha256_publicado": "972ae10fdd4d25f96c5ee320c2c1989e7bb465ca958621c4963579367572f45f",
        "membro": "FM DataV2/SAS/FM12/red/oos.sas7bdat",
        "offset": 684150585,
        "compactado": 8071956,
        "bytes": 34865152,
        "crc": 2016384178,
        "linhas_cabecalho": 263513,
        "colunas": 1468,
        "fim": "DFlag",
    },
    "OOT": {
        "url": "https://data.mendeley.com/public-files/datasets/bzr2rxttvz/files/e00b8817-e716-4e2f-958b-43af6bdf5f77/file_downloaded",
        "arquivo": "FM DataV2.zip",
        "zip_bytes_totais": 1076041235,
        "zip_sha256_publicado": "972ae10fdd4d25f96c5ee320c2c1989e7bb465ca958621c4963579367572f45f",
        "membro": "FM DataV2/SAS/FM12/red/oot.sas7bdat",
        "offset": 692222606,
        "compactado": 11287009,
        "bytes": 57147392,
        "crc": 4097063791,
        "linhas_cabecalho": 420137,
        "colunas": 1468,
        "fim": "DFlag",
    },
    "OOU": {
        "url": "https://data.mendeley.com/public-files/datasets/bzr2rxttvz/files/c6073523-786c-4768-a842-53ffb8680fc7/file_downloaded",
        "arquivo": "OutOfUniverse.zip",
        "zip_bytes_totais": 49938328,
        "zip_sha256_publicado": "7cf96f338167b141c8d6fb936ccf79bc5decbdff90094d5293a98749186faa79",
        "membro": "OutOfUniverse/oouandoot_12_red.sas7bdat",
        "offset": 34493320,
        "compactado": 15444646,
        "bytes": 76021760,
        "crc": 1789425970,
        "linhas_cabecalho": 526521,
        "colunas": 1517,
        "fim": "Orgination_year",
    },
}

# 8 atributos financeiros numéricos candidatos (disponíveis na concessão - Classe A).
FINANCIAL_FEATURES: list[str] = [
    "credit_score",
    "debt_to_income",
    "oloan_to_value",
    "cloan_to_value",
    "original_amount",
    "oeir",
    "mortgage_insurance",
    "loan_term",
]

# Atributos estruturais adicionais de originação (sem proxies geográficos nem instituição vendedora).
STRUCTURAL_NUMERIC_FEATURES: list[str] = ["number_of_units"]
STRUCTURAL_BINARY_FEATURES: list[str] = ["single_borrower"]
ORIGINATION_INDICATOR_GROUPS: dict[str, str] = {
    "loan_purpose": "is_loan_purpose_",
    "first_time_homebuyer": "is_first_time_",
    "occupancy_status": "is_occupancy_status_",
    "origination_channel": "is_origination_channel_",
    "property_type": "is_property_type_",
}

# Códigos especiais de ausência segundo o guia oficial Freddie Mac SFLLD.
SPECIAL_SENTINELS: dict[str, tuple[int | float, ...]] = {
    "credit_score": (9999, 999),
    "debt_to_income": (999,),
    "oloan_to_value": (999,),
    "cloan_to_value": (999,),
    "mortgage_insurance": (999,),
    "number_of_units": (99,),
    "single_borrower": (99,),
}


def get_paths(root: str | Path | None = None, cache_dir: str | Path | None = None) -> dict[str, Path]:
    base = Path(root or os.getenv("QUANTUMCREDIT_ROOT", "/content/quantumcredit"))
    cache = Path(cache_dir or os.getenv("QUANTUMCREDIT_CACHE_DIR", str(base / "data" / "fm12_v3")))
    results = base / "results" / "stage02"
    return {"root": base, "cache": cache, "parquet": cache / "parquet", "results": results}


def load_spec(config_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    candidates = []
    if config_path:
        candidates.append(Path(config_path))
    candidates.extend([
        Path(__file__).resolve().parent.parent / "configs" / "fm12_red_v3.json",
        Path.cwd() / "configs" / "fm12_red_v3.json",
    ])
    for cand in candidates:
        if cand.exists():
            loaded = json.loads(cand.read_text(encoding="utf-8"))
            merged: dict[str, dict[str, Any]] = {}
            for part in ("TRAIN", "OOS", "OOT", "OOU"):
                if part in loaded:
                    entry = dict(DEFAULT_SPEC.get(part, {}))
                    entry.update(loaded[part])
                    merged[part] = entry
            if merged:
                return merged
    return {k: dict(v) for k, v in DEFAULT_SPEC.items()}


SPEC = load_spec()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_environment_info(root: Path, device_used: str = "CPU", backend_name: str = "scikit-learn/NumPy") -> dict[str, Any]:
    mem = psutil.virtual_memory()
    root.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(root)
    gpu_info: list[dict[str, str]] = []
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                gpu_info.append({
                    "modelo": parts[0] if len(parts) > 0 else "desconhecido",
                    "vram_total": parts[1] if len(parts) > 1 else "desconhecido",
                    "driver": parts[2] if len(parts) > 2 else "desconhecido",
                })
    libs: dict[str, str] = {}
    for pkg in [
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "xgboost",
        "pennylane",
        "matplotlib",
        "psutil",
        "requests",
    ]:
        try:
            libs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": sys.version,
        "plataforma": platform.platform(),
        "cpu_logicos": os.cpu_count(),
        "ram_total_mib": round(mem.total / 2**20, 2),
        "ram_disponivel_mib": round(mem.available / 2**20, 2),
        "disco_total_gib": round(disk.total / 2**30, 2),
        "disco_livre_gib": round(disk.free / 2**30, 2),
        "gpus_alocadas": gpu_info,
        "dispositivo_efetivamente_utilizado": device_used,
        "backend_utilizado": backend_name,
        "bibliotecas": libs,
        "dataset_doi": DATASET_DOI,
        "artigo_doi": PAPER_DOI,
        "artigo_pmcid": PAPER_PMCID,
    }


def set_global_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def meter() -> Iterator[dict[str, float]]:
    result: dict[str, float] = {}
    proc = psutil.Process()
    rss_start = proc.memory_info().rss
    peak = [rss_start]
    stop_evt = threading.Event()

    def _sample() -> None:
        while not stop_evt.wait(0.05):
            curr = proc.memory_info().rss
            if curr > peak[0]:
                peak[0] = curr

    worker = threading.Thread(target=_sample, daemon=True)
    worker.start()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        stop_evt.set()
        worker.join()
        rss_end = proc.memory_info().rss
        peak_rss = max(peak[0], rss_end)
        result["segundos"] = round(time.perf_counter() - t0, 4)
        result["rss_inicio_mib"] = round(rss_start / 2**20, 2)
        result["rss_pico_mib"] = round(peak_rss / 2**20, 2)
        result["rss_delta_pico_mib"] = round(max(0.0, (peak_rss - rss_start) / 2**20), 2)


# =============================================================================
# TAREFA 02.1 — Aquisição seletiva, cache de sessão e conversão Parquet seletiva
# =============================================================================

def is_core_origination_column(col_lower: str) -> bool:
    if col_lower in ("loanref", "dflag", "orgination_year"):
        return True
    if col_lower in FINANCIAL_FEATURES or col_lower in STRUCTURAL_NUMERIC_FEATURES or col_lower in STRUCTURAL_BINARY_FEATURES:
        return True
    return any(col_lower.startswith(prefix) for prefix in ORIGINATION_INDICATOR_GROUPS.values())


def acquire_partition(part: str, spec: dict[str, dict[str, Any]] | None = None, cache_dir: Path | None = None) -> tuple[Path, dict[str, Any]]:
    active_spec = spec or SPEC
    rec = active_spec[part]
    paths = get_paths(cache_dir=cache_dir)
    cdir = paths["cache"]
    cdir.mkdir(parents=True, exist_ok=True)
    dst = cdir / f"{part}.sas7bdat"
    meta_path = cdir / f"{part}.json"

    if dst.exists() and meta_path.exists():
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        if info.get("origem", {}).get("crc") == rec["crc"] and dst.stat().st_size == rec["bytes"]:
            file_sha = sha256_file(dst)
            if file_sha == info.get("sha256_membro_extraido"):
                info["cache_reutilizado"] = True
                return dst, info

    free_bytes = shutil.disk_usage(cdir).free
    required_bytes = rec["bytes"] + 256 * 2**20
    if free_bytes < required_bytes:
        raise OSError(
            f"Espaço em disco insuficiente para {part}: livre={free_bytes} B, mínimo exigido={required_bytes} B."
        )

    start_byte = int(rec["offset"])
    end_byte = start_byte + int(rec["compactado"]) - 1
    tmp = dst.with_suffix(".part")

    with meter() as dl_cost:
        headers = {
            "Range": f"bytes={start_byte}-{end_byte}",
            "Accept-Encoding": "identity",
            "User-Agent": "QuantumCredit-Research-Colab/0.2",
        }
        with requests.get(rec["url"], headers=headers, stream=True, timeout=(25, 120)) as resp:
            resp.raise_for_status()
            content_range = resp.headers.get("Content-Range", "")
            if resp.status_code != 206 or not content_range.startswith(f"bytes {start_byte}-{end_byte}/"):
                raise IOError(
                    f"Servidor não honrou HTTP 206 Range para {part} (status={resp.status_code}, Content-Range={content_range!r}). "
                    "Download integral abortado para preservar limites do ambiente."
                )
            decomp = zlib.decompressobj(-15)
            crc = 0
            compressed_received = 0
            with tmp.open("wb") as out_fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    compressed_received += len(chunk)
                    raw = decomp.decompress(chunk)
                    crc = zlib.crc32(raw, crc)
                    out_fh.write(raw)
                tail = decomp.flush()
                if tail:
                    crc = zlib.crc32(tail, crc)
                    out_fh.write(tail)

        if (
            not decomp.eof
            or compressed_received != int(rec["compactado"])
            or tmp.stat().st_size != int(rec["bytes"])
            or (crc & 0xFFFFFFFF) != (int(rec["crc"]) & 0xFFFFFFFF)
        ):
            tmp.unlink(missing_ok=True)
            raise IOError(f"Falha na verificação CRC32/tamanho do membro SAS {part}.")
        tmp.replace(dst)

    member_sha = sha256_file(dst)
    info = {
        "particao": part,
        "origem": rec,
        "sha256_membro_extraido": member_sha,
        "crc32_verificado": int(rec["crc"]) & 0xFFFFFFFF,
        "bytes_compactados_baixados": int(rec["compactado"]),
        "bytes_descompactados_disco": int(rec["bytes"]),
        "cache_reutilizado": False,
        "aquisicao": dl_cost,
    }
    save_json(meta_path, info)
    return dst, info


def iter_sas_chunks(
    part: str,
    columns: list[str] | None = None,
    chunksize: int = 4096,
    cache_dir: Path | None = None,
) -> Iterator[pd.DataFrame]:
    sas_path, _ = acquire_partition(part, cache_dir=cache_dir)
    wanted = [c.lower() for c in columns] if columns else None
    with pd.read_sas(sas_path, format="sas7bdat", encoding="latin1", chunksize=chunksize) as reader:
        for df in reader:
            df.columns = df.columns.str.strip().str.lower()
            if wanted is not None:
                present = [c for c in wanted if c in df.columns]
                df = df.loc[:, present]
            yield df


def build_core_parquet(part: str, cache_dir: Path | None = None, force: bool = False) -> tuple[Path, dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = get_paths(cache_dir=cache_dir)
    pq_dir = paths["parquet"]
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq_path = pq_dir / f"{part}_core.parquet"
    pq_meta = pq_dir / f"{part}_core.json"

    if pq_path.exists() and pq_meta.exists() and not force:
        meta = json.loads(pq_meta.read_text(encoding="utf-8"))
        if sha256_file(pq_path) == meta.get("parquet_sha256"):
            meta["cache_parquet_reutilizado"] = True
            return pq_path, meta

    tmp_pq = pq_path.with_suffix(".parquet.part")
    writer: pq.ParquetWriter | None = None
    total_rows = 0
    selected_cols: list[str] = []

    with meter() as conv_cost:
        try:
            for chunk in iter_sas_chunks(part, columns=None, chunksize=8192, cache_dir=cache_dir):
                if not selected_cols:
                    selected_cols = [c for c in chunk.columns if is_core_origination_column(c)]
                sub = chunk.loc[:, selected_cols].copy()
                if "loanref" in sub.columns:
                    sub["loanref"] = sub["loanref"].astype(str).str.strip()
                table = pa.Table.from_pandas(sub, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_pq, table.schema, compression="zstd")
                writer.write_table(table)
                total_rows += len(sub)
        finally:
            if writer is not None:
                writer.close()
        tmp_pq.replace(pq_path)

    with meter() as read_bench:
        df_check = pd.read_parquet(pq_path, columns=["loanref", "dflag"])
        assert len(df_check) == total_rows

    meta = {
        "particao": part,
        "linhas": total_rows,
        "colunas_core_selecionadas": len(selected_cols),
        "lista_colunas_core": selected_cols,
        "parquet_bytes": pq_path.stat().st_size,
        "parquet_sha256": sha256_file(pq_path),
        "conversao_sas_para_parquet": conv_cost,
        "leitura_parquet_benchmark": read_bench,
        "cache_parquet_reutilizado": False,
    }
    save_json(pq_meta, meta)
    return pq_path, meta


def load_core_partition(
    part: str,
    columns: list[str] | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    paths = get_paths(cache_dir=cache_dir)
    pq_path = paths["parquet"] / f"{part}_core.parquet"
    if not pq_path.exists():
        pq_path, _ = build_core_parquet(part, cache_dir=cache_dir)
    if columns is not None:
        schema_cols = pd.read_parquet(pq_path, columns=[]).columns.tolist()
        # Fallback: pyarrow schema inspection without reading data
        import pyarrow.parquet as pq
        avail = set(pq.read_schema(pq_path).names)
        wanted = [c.lower() for c in columns if c.lower() in avail]
        return pd.read_parquet(pq_path, columns=wanted)
    return pd.read_parquet(pq_path)


def run_acquisition(root: Path | None = None, cache_dir: Path | None = None) -> dict[str, Any]:
    paths = get_paths(root=root, cache_dir=cache_dir)
    out = paths["results"] / "dataset"
    out.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    for part in ("TRAIN", "OOS", "OOT", "OOU"):
        _, sas_info = acquire_partition(part, cache_dir=paths["cache"])
        _, pq_info = build_core_parquet(part, cache_dir=paths["cache"])
        manifest[part] = {"sas": sas_info, "parquet_core": pq_info}
        summary_rows.append({
            "particao": part,
            "arquivo_zip_origem": sas_info["origem"]["arquivo"],
            "membro_sas": sas_info["origem"]["membro"],
            "linhas": pq_info["linhas"],
            "colunas_sas_totais": sas_info["origem"]["colunas"],
            "colunas_parquet_core": pq_info["colunas_core_selecionadas"],
            "compactado_mib": round(sas_info["bytes_compactados_baixados"] / 2**20, 2),
            "sas_disco_mib": round(sas_info["bytes_descompactados_disco"] / 2**20, 2),
            "parquet_core_mib": round(pq_info["parquet_bytes"] / 2**20, 2),
            "sha256_sas": sas_info["sha256_membro_extraido"],
            "sha256_parquet_core": pq_info["parquet_sha256"],
            "download_s": sas_info["aquisicao"]["segundos"],
            "conversao_parquet_s": pq_info["conversao_sas_para_parquet"]["segundos"],
            "leitura_parquet_s": pq_info["leitura_parquet_benchmark"]["segundos"],
            "cache_sas_reutilizado": sas_info["cache_reutilizado"],
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out / "resumo_aquisicao.csv", index=False)
    save_json(out / "arquivos_adquiridos.json", manifest)
    return {"arquivos": manifest, "tabela_resumo": summary_rows}


# =============================================================================
# TAREFA 02.2 — Auditoria completa de atributos, rótulos, qualidade e vazamentos
# =============================================================================

def classify_attribute(col_name: str) -> dict[str, Any]:
    c = col_name.strip().lower()
    if c == "loanref":
        return {
            "classe_taxonomia": "C",
            "tipo_funcional": "identificador_alphanumerico",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "baixo_se_excluido_de_X (codifica ano/trimestre e sequencial)",
            "risco_proxy_sensivel": "nenhum",
            "justificativa": "Identificador único FYYQQXXXXXX; uso exclusivo para desduplicação e extração cronológica.",
        }
    if c == "dflag" or "default" in c:
        return {
            "classe_taxonomia": "D",
            "tipo_funcional": "variavel_alvo_binaria",
            "disponivel_concessao": False,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "critico_alvo_direto",
            "risco_proxy_sensivel": "nenhum",
            "justificativa": "Rótulo binário de inadimplência (3+ parcelas em atraso em 12 meses).",
        }
    if c == "orgination_year" or "origination_year" in c:
        return {
            "classe_taxonomia": "C",
            "tipo_funcional": "metadado_temporal_auxiliar",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "moderado_atalho_temporal (presente apenas em OOU)",
            "risco_proxy_sensivel": "nenhum",
            "justificativa": "Coluna auxiliar exclusiva da partição OOU; excluída de X para evitar incompatibilidade de esquema e atalho temporal.",
        }
    if c.startswith("servicer_") or "servicer" in c or "delinq" in c:
        return {
            "classe_taxonomia": "B",
            "tipo_funcional": "indicador_pos_concessao",
            "disponivel_concessao": False,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "alto_vazamento_pos_concessao",
            "risco_proxy_sensivel": "nenhum",
            "justificativa": "Administrador (Servicer) registrado na última atividade do contrato (excluído pelos autores em Train/OOS/OOT, mas remanescente em OOU); risco direto de target leakage por transferência de créditos inadimplentes.",
        }
    if c in FINANCIAL_FEATURES:
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "numerico_financeiro_concessao",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": True,
            "risco_vazamento": "nenhum",
            "risco_proxy_sensivel": "baixo_padrao_regulatorio_credito",
            "justificativa": "Atributo financeiro contratual apurado na originação do financiamento; elegível para o conjunto principal.",
        }
    if c in STRUCTURAL_NUMERIC_FEATURES or c in STRUCTURAL_BINARY_FEATURES:
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "estrutural_concessao",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": True,
            "risco_vazamento": "nenhum",
            "risco_proxy_sensivel": "baixo",
            "justificativa": "Característica estrutural da operação conhecida no ato da concessão; elegível.",
        }
    if any(c.startswith(prefix) for prefix in ORIGINATION_INDICATOR_GROUPS.values()):
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "indicador_categorico_concessao",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": True,
            "risco_vazamento": "nenhum",
            "risco_proxy_sensivel": "baixo",
            "justificativa": "Indicador categórico one-hot de originação (finalidade, primeiro imóvel, ocupação, canal, tipo de imóvel); elegível.",
        }
    if c.startswith(("postalcode", "msa", "is_property_state")):
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "indicador_geografico_concessao",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "baixo",
            "risco_proxy_sensivel": "alto_proxy_demografico_redlining",
            "justificativa": "Localização geográfica (CEP 3 dígitos, MSA, UF); excluída do modelo inicial por risco de proxy socioeconômico/racial (redlining) e esparsidade extrema (1.385 colunas).",
        }
    if c.startswith("seller_"):
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "indicador_institucional_originador",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "baixo_drift_institucional",
            "risco_proxy_sensivel": "baixo",
            "justificativa": "Instituição originadora (Seller); disponível na concessão, porém excluída do modelo inicial por forte mudança de participação de mercado entre anos.",
        }
    if c in ("ace_loans", "full_appraisal", "other_appraisal", "prepayment_penalty_mortgage") or c.startswith("is_prepayment_penalty"):
        return {
            "classe_taxonomia": "A",
            "tipo_funcional": "indicador_politica_subscricao",
            "disponivel_concessao": True,
            "elegivel_modelo_inicial": False,
            "risco_vazamento": "moderado_mudanca_estrutural_politica",
            "risco_proxy_sensivel": "baixo",
            "justificativa": "Método de avaliação do imóvel (ACE introduzido pela Freddie Mac a partir de 2017) ou multa de pré-pagamento quase constante; excluído do modelo inicial para evitar degenerescência em 2016.",
        }
    return {
        "classe_taxonomia": "E",
        "tipo_funcional": "nao_confirmado",
        "disponivel_concessao": False,
        "elegivel_modelo_inicial": False,
        "risco_vazamento": "desconhecido_bloqueado_preventivamente",
        "risco_proxy_sensivel": "desconhecido",
        "justificativa": "Significado ex ante não confirmado documentalmente; bloqueado por precaução metodológica.",
    }


def extract_quarters(loanref_series: pd.Series) -> pd.Series:
    extracted = loanref_series.astype(str).str.strip().str.extract(r"^F(\d{2})Q([1-4])\d+$")
    if extracted.isna().any().any():
        bad = loanref_series[extracted.isna().any(axis=1)].head(5).tolist()
        raise ValueError(f"Formato inesperado em loanref (esperado FYYQQXXXXXX): {bad}")
    years = 2000 + extracted[0].astype(int)
    return years.astype(str) + "Q" + extracted[1]


def run_audit(root: Path | None = None, cache_dir: Path | None = None) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    paths = get_paths(root=root, cache_dir=cache_dir)
    out = paths["results"] / "dataset"
    out.mkdir(parents=True, exist_ok=True)

    ids_by_part: dict[str, set[str]] = {}
    schemas: dict[str, list[str]] = {}
    partition_summary: dict[str, Any] = {}
    class_rows: list[dict[str, Any]] = []
    quality_frames: list[pd.DataFrame] = []
    all_columns_seen: list[str] = []

    for part in ("TRAIN", "OOS", "OOT", "OOU"):
        seen_ids: set[str] = set()
        seen_hashes: set[int] = set()
        class_counts: Counter[str] = Counter()
        total_rows = 0
        stats_df: pd.DataFrame | None = None
        core_samples: list[pd.DataFrame] = []

        with meter() as part_cost:
            for chunk in iter_sas_chunks(part, columns=None, chunksize=4096, cache_dir=paths["cache"]):
                if stats_df is None:
                    cols = list(chunk.columns)
                    schemas[part] = cols
                    for c in cols:
                        if c not in all_columns_seen:
                            all_columns_seen.append(c)
                    stats_df = pd.DataFrame(index=cols)
                    stats_df["dtype"] = chunk.dtypes.astype(str)
                    stats_df["nulos"] = 0
                    stats_df["infinitos"] = 0
                    stats_df["codigos_especiais"] = 0
                    stats_df["min"] = np.nan
                    stats_df["max"] = np.nan

                total_rows += len(chunk)
                loan_ids = chunk["loanref"].astype(str).str.strip()
                seen_ids.update(loan_ids.tolist())
                row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy().tolist()
                seen_hashes.update(row_hashes)

                dflag_vals = chunk["dflag"]
                for k, cnt in dflag_vals.fillna(-1).astype(int).value_counts().items():
                    label = "ausente" if k == -1 else str(k)
                    class_counts[label] += int(cnt)

                stats_df["nulos"] += chunk.isna().sum()
                num_chunk = chunk.select_dtypes(include="number")
                stats_df.loc[num_chunk.columns, "infinitos"] += np.isinf(num_chunk).sum()
                finite_num = num_chunk.replace([np.inf, -np.inf], np.nan)
                stats_df.loc[num_chunk.columns, "min"] = np.fmin(stats_df.loc[num_chunk.columns, "min"], finite_num.min())
                stats_df.loc[num_chunk.columns, "max"] = np.fmax(stats_df.loc[num_chunk.columns, "max"], finite_num.max())

                for col_s, sentinels in SPECIAL_SENTINELS.items():
                    if col_s in chunk.columns:
                        stats_df.loc[col_s, "codigos_especiais"] += int(chunk[col_s].isin(sentinels).sum())

                fin_present = [c for c in FINANCIAL_FEATURES if c in chunk.columns]
                if fin_present:
                    core_samples.append(chunk[fin_present].copy())

        assert stats_df is not None
        stats_df["linhas_particao"] = total_rows
        stats_df["taxa_nulos"] = (stats_df["nulos"] / max(1, total_rows)).round(6)
        stats_df["taxa_codigos_especiais"] = (stats_df["codigos_especiais"] / max(1, total_rows)).round(6)
        stats_df["constante"] = stats_df["min"].eq(stats_df["max"]) & stats_df["min"].notna()

        # Quantis exatos (após mascarar sentinelas) para os 8 atributos financeiros candidatos
        stats_df["p01_limpo"] = np.nan
        stats_df["p50_limpo"] = np.nan
        stats_df["p99_limpo"] = np.nan
        if core_samples:
            fin_all = pd.concat(core_samples, ignore_index=True)
            for col_f in fin_all.columns:
                ser = fin_all[col_f].replace([np.inf, -np.inf], np.nan)
                if col_f in SPECIAL_SENTINELS:
                    ser = ser.mask(ser.isin(SPECIAL_SENTINELS[col_f]))
                valid = ser.dropna()
                if len(valid) > 0:
                    q01, q50, q99 = np.quantile(valid.to_numpy(dtype=float), [0.01, 0.50, 0.99])
                    stats_df.loc[col_f, "p01_limpo"] = round(float(q01), 4)
                    stats_df.loc[col_f, "p50_limpo"] = round(float(q50), 4)
                    stats_df.loc[col_f, "p99_limpo"] = round(float(q99), 4)

        stats_df["particao"] = part
        quality_frames.append(stats_df.rename_axis("coluna").reset_index())

        n_neg = class_counts.get("0", 0)
        n_pos = class_counts.get("1", 0)
        n_miss = class_counts.get("ausente", 0)
        prev = n_pos / max(1, total_rows)
        ir = (n_neg / n_pos) if n_pos > 0 else float("inf")
        class_rows.append({
            "particao": part,
            "linhas": total_rows,
            "colunas": len(schemas[part]),
            "negativos_dflag_0": n_neg,
            "positivos_dflag_1": n_pos,
            "dflag_ausentes": n_miss,
            "prevalencia_positiva": round(prev, 6),
            "prevalencia_pct": round(100.0 * prev, 4),
            "razao_desbalanceamento_IR": round(ir, 2),
        })

        ids_by_part[part] = seen_ids
        partition_summary[part] = {
            "linhas": total_rows,
            "colunas": len(schemas[part]),
            "classes": dict(class_counts),
            "prevalencia_positiva": round(prev, 6),
            "razao_desbalanceamento_IR": round(ir, 2),
            "ids_unicos": len(seen_ids),
            "ids_duplicados_internos": total_rows - len(seen_ids),
            "linhas_duplicadas_hash64": total_rows - len(seen_hashes),
            "colunas_constantes": int(stats_df["constante"].sum()),
            "lista_colunas_constantes_amostra": stats_df.index[stats_df["constante"]].tolist()[:30],
            "custo_computacional": part_cost,
        }

    # Verificação cruzada de sobreposição de IDs e compatibilidade de esquemas
    train_cols_set = set(schemas["TRAIN"])
    for part in ("TRAIN", "OOS", "OOT", "OOU"):
        partition_summary[part]["sobreposicao_loanref"] = {
            other: len(ids_by_part[part] & ids_by_part[other])
            for other in ("TRAIN", "OOS", "OOT", "OOU")
            if other != part
        }
        partition_summary[part]["colunas_ausentes_vs_train"] = sorted(train_cols_set - set(schemas[part]))
        partition_summary[part]["colunas_extras_vs_train"] = sorted(set(schemas[part]) - train_cols_set)

    # Dicionário de dados completo, elegíveis e excluídos
    dict_rows: list[dict[str, Any]] = []
    train_quality_lookup = quality_frames[0].set_index("coluna")
    for col in all_columns_seen:
        meta = classify_attribute(col)
        in_train = col in train_quality_lookup.index
        dict_rows.append({
            "coluna": col,
            "presente_em_train_oos_oot": col in train_cols_set,
            "presente_em_oou": col in set(schemas["OOU"]),
            "dtype_train": str(train_quality_lookup.loc[col, "dtype"]) if in_train else "exclusiva_OOU",
            **meta,
        })

    df_dict = pd.DataFrame(dict_rows)
    df_quality = pd.concat(quality_frames, ignore_index=True)
    df_classes = pd.DataFrame(class_rows)
    df_eligible = df_dict[df_dict["elegivel_modelo_inicial"]].copy()
    df_excluded = df_dict[~df_dict["elegivel_modelo_inicial"]].copy()

    df_dict.to_csv(out / "dicionario_dados.csv", index=False)
    df_quality.to_csv(out / "qualidade_atributos.csv", index=False)
    df_classes.to_csv(out / "distribuicao_classes.csv", index=False)
    df_eligible.to_csv(out / "atributos_elegiveis.csv", index=False)
    df_excluded.to_csv(out / "atributos_excluidos.csv", index=False)

    # Gráfico compacto de prevalência por partição e códigos especiais em TRAIN
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(df_classes["particao"], df_classes["prevalencia_pct"], color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"])
    axes[0].set_title("Prevalência de Inadimplência (DFlag=1) — FM12 Red")
    axes[0].set_ylabel("Prevalência (%)")
    for idx, row in df_classes.iterrows():
        axes[0].text(idx, row["prevalencia_pct"] + 0.05, f"{row['prevalencia_pct']:.2f}%\n(IR={row['razao_desbalanceamento_IR']:.0f})", ha="center", fontsize=8)

    fin_q = df_quality[(df_quality["particao"] == "TRAIN") & (df_quality["coluna"].isin(FINANCIAL_FEATURES))].copy()
    fin_q["ausencia_total_pct"] = 100.0 * (fin_q["taxa_nulos"] + fin_q["taxa_codigos_especiais"])
    axes[1].barh(fin_q["coluna"], fin_q["ausencia_total_pct"], color="#4c72b0")
    axes[1].set_title("Nulos + Códigos Especiais em TRAIN (Atributos Financeiros)")
    axes[1].set_xlabel("% de registros afetados")
    fig.tight_layout()
    fig.savefig(out / "distribuicao_classes_e_qualidade.png", dpi=150)
    plt.close(fig)

    leakage_md = [
        "# Relatório de Potenciais Vazamentos e Proxies Sensíveis — FM12 Red",
        "",
        f"- **Total de colunas auditadas:** {len(df_dict)} ({len(train_cols_set)} em `TRAIN/OOS/OOT` e {len(schemas['OOU'])} em `OOU`).",
        f"- **Atributos elegíveis (Classe A sem proxy geográfico/institucional):** {len(df_eligible)} colunas ({len(FINANCIAL_FEATURES)} financeiras numéricas principais + {len(df_eligible) - len(FINANCIAL_FEATURES)} estruturais/indicadores de originação).",
        f"- **Atributos excluídos:** {len(df_excluded)} colunas.",
        "- **Vazamento pós-concessão detectado em `OOU` (Classe B):** 47 colunas `servicer_*` presentes exclusivamente em `OutOfUniverse/oouandoot_12_red.sas7bdat` representam o administrador na última atividade do empréstimo (risco severo de *target leakage* por transferência de carteira inadimplente). Bloqueadas integralmente.",
        "- **Proxies geográficos sensíveis (Classe A excluída):** 893 `postalcode_*`, 438 `msa_*` e 54 `is_property_state_*` (1.385 colunas) excluídas preventivamente por risco de *redlining* demográfico e esparsidade.",
        "- **Sobreposição de `loanref` entre partições:** " + json.dumps({k: v["sobreposicao_loanref"] for k, v in partition_summary.items()}, ensure_ascii=False),
    ]
    (out / "relatorio_vazamentos.md").write_text("\n".join(leakage_md) + "\n", encoding="utf-8")

    audit_payload = {
        "particoes": partition_summary,
        "contagem_classes_taxonomia": df_dict["classe_taxonomia"].value_counts().to_dict(),
        "total_elegiveis": int(len(df_eligible)),
        "total_excluidos": int(len(df_excluded)),
        "atributos_financeiros_principais": FINANCIAL_FEATURES,
    }
    save_json(out / "auditoria_completa.json", audit_payload)
    return audit_payload


# =============================================================================
# TAREFA 02.3 — Auditoria temporal e viabilidade da adaptação causal
# =============================================================================

def run_temporal(root: Path | None = None, cache_dir: Path | None = None) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    paths = get_paths(root=root, cache_dir=cache_dir)
    out = paths["results"] / "temporal"
    out.mkdir(parents=True, exist_ok=True)

    expected_years = {"TRAIN": {2016}, "OOS": {2016}, "OOT": {2018}, "OOU": {2019}}
    timeline_rows: list[dict[str, Any]] = []
    years_observed: dict[str, list[int]] = {}
    org_year_col_values: dict[str, Any] = {}

    for part in ("TRAIN", "OOS", "OOT", "OOU"):
        cols = ["loanref", "dflag"] + (["orgination_year"] if part == "OOU" else [])
        df = load_core_partition(part, columns=cols, cache_dir=paths["cache"])
        q_ser = extract_quarters(df["loanref"])
        df = df.assign(trimestre_concessao=q_ser)
        if "orgination_year" in df.columns:
            org_year_col_values[part] = df["orgination_year"].value_counts(dropna=False).to_dict()

        obs_years = sorted({pd.Period(q, freq="Q").year for q in df["trimestre_concessao"].unique()})
        years_observed[part] = obs_years

        for q_str, grp in df.groupby("trimestre_concessao", sort=True):
            p = pd.Period(q_str, freq="Q")
            start_orig = p.start_time.date()
            end_orig = p.end_time.date()
            # Janela de desempenho de 12 meses a partir da originação: fecha ao fim de p + 4 trimestres
            perf_end = (p + 4).end_time.date()
            # Primeiro trimestre cujo início ocorre após o fechamento integral da janela de 12m (sem lag administrativo)
            mature_no_lag = (p + 5).start_time.date()
            # Limite conservador com 1 trimestre adicional de defasagem operacional/consolidação de servicing
            mature_with_lag = (p + 6).start_time.date()

            if part == "TRAIN":
                train_possible = f">= {mature_no_lag} (consolidado para toda a safra 2016 em 2018-01-01 / 2018-04-01 com lag)"
                update_possible = "Referência inicial (modelo base 2016); não há coorte 2017 no FM12 Red antes do OOT (2018)"
                eval_period = "OOS (contemporâneo 2016) | OOT (2018Q1–2018Q4) | OOU (2019Q1–2019Q4)"
            elif part == "OOS":
                train_possible = "Reservado exclusivamente para avaliação Out-of-Sample (mesma janela 2016 do Train)"
                update_possible = "Vedado recalibrar com OOS se utilizado como conjunto de avaliação final"
                eval_period = "2016Q1–2016Q4 (avaliação estática na mesma distribuição)"
            elif part == "OOT":
                train_possible = "Reservado como conjunto de avaliação Out-of-Time (safra 2018)"
                update_possible = (
                    f"Rótulos 12m desta coorte ({q_str}) só maturam em {mature_no_lag} (sem lag) / {mature_with_lag} (com lag de 1T)"
                )
                eval_period = f"Avaliação OOT em {q_str}; maturação causal apenas antes de coortes >= {(p + 5)}"
            else:
                train_possible = "Reservado como conjunto de avaliação Out-of-Universe / choque COVID-19 (safra 2019)"
                update_possible = f"Rótulos maturam em {mature_no_lag}; sem coortes posteriores no dataset publicado"
                eval_period = f"Avaliação OOU em {q_str} (acompanhamento atravessa 2020)"

            timeline_rows.append({
                "particao": part,
                "trimestre_concessao": q_str,
                "contratos": int(len(grp)),
                "inadimplentes_dflag_1": int(grp["dflag"].sum()),
                "prevalencia_pct": round(100.0 * float(grp["dflag"].mean()), 4),
                "periodo_concessao": f"{start_orig} a {end_orig}",
                "horizonte_acompanhamento_12m_ate": str(perf_end),
                "disponibilidade_rotulos_sem_lag": str(mature_no_lag),
                "disponibilidade_rotulos_conservadora_lag_1T": str(mature_with_lag),
                "momento_possivel_treinamento": train_possible,
                "momento_possivel_atualizacao": update_possible,
                "periodo_avaliacao": eval_period,
            })

    df_timeline = pd.DataFrame(timeline_rows)
    df_timeline.to_csv(out / "coortes_linha_do_tempo.csv", index=False)

    matches_published = all(set(years_observed[p]) == expected_years[p] for p in expected_years)
    # Classificação metodológica rigorosa segundo os Cenários A, B e C da Tarefa 02.3:
    # - A avaliação temporal (Train 2016 -> OOT 2018 -> OOU 2019) é estritamente livre de sobreposição de janelas
    #   entre 2016 (desfechos até 2017-12-31) e 2018 (concessões a partir de 2018-01-01).
    # - Porém, a safra intermediária de 2017 NÃO está incluída no FM DataV2 (omitida intencionalmente pelos autores
    #   para eliminar sobreposição de performance windows), e OOT/OOU são conjuntos finais de teste.
    #   Logo, no protocolo estrito sem consumir OOT como adaptação parcial e sem baixar 2017 da Freddie Mac institucional,
    #   enquadra-se no Cenário B (Avaliação temporal viável, adaptação supervisionada limitada).
    scenario = "B" if matches_published else "C"

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for part, color in [("TRAIN", "#1f77b4"), ("OOS", "#2ca02c"), ("OOT", "#ff7f0e"), ("OOU", "#d62728")]:
        sub = df_timeline[df_timeline["particao"] == part]
        ax.plot(sub["trimestre_concessao"], sub["prevalencia_pct"], marker="o", label=part, color=color)
    ax.set_title("Evolução Trimestral da Taxa de Inadimplência em 12 Meses (FM12 Red)")
    ax.set_xlabel("Trimestre de Concessão (extraído de Loanref)")
    ax.set_ylabel("Inadimplência DFlag=1 (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "linha_do_tempo_coortes.png", dpi=150)
    plt.close(fig)

    verdict = {
        "cenario_classificado": scenario,
        "rotulo_cenario": (
            "Cenário B — Avaliação temporal viável, adaptação supervisionada limitada no recorte publicado"
            if scenario == "B"
            else "Cenário C — Divergência cronológica detectada"
        ),
        "anos_observados_por_particao": years_observed,
        "coluna_orgination_year_oou": org_year_col_values,
        "concordancia_com_artigo_pmc11220865": matches_published,
        "separacao_estrita_train_2016_vs_oot_2018": True,
        "ausencia_coorte_2017_no_fmdatav2": True,
        "analise_adaptacao_causal": {
            "entre_train_2016_e_oot_2018": (
                "Inviável para recalibração supervisionada intermediária usando apenas FM12 Red, pois a safra 2017 foi "
                "omitida pelos autores para evitar sobreposição entre a janela de desempenho de 2016 (até 2017Q4) e a concessão de 2018."
            ),
            "entre_oot_2018_e_oou_2019": (
                "Apenas adaptação parcial tardia seria causalmente possível caso OOT fosse subdividido: contratos de 2018Q1 "
                "encerram 12 meses em 2019-03-31 (disponíveis para 2019Q2 sem lag ou 2019Q3 com 1T de lag), e 2018Q2 matura em "
                "2019-06-30 (antes de 2019Q3/Q4). Contudo, consumir OOT na atualização altera seu papel de conjunto puro de teste."
            ),
            "adaptacao_nao_supervisionada_covariate_shift": (
                "Causalmente viável em qualquer janela, desde que utilize apenas covariáveis de concessão X_t disponíveis no ato "
                "da decisão, sem consultar rótulos futuros DFlag."
            ),
            "alternativa_institucional_freddiemac": (
                "A base institucional Freddie Mac SFLLD (ou arquivo bruto Zenodo 10.5281/zenodo.8401978 citado no artigo) contém "
                "a safra 2017Q1–2017Q4; ainda assim, pelo horizonte de 12 meses, apenas 2017Q1 maturaria até 2018-03-31 (antes de 2018Q2–Q4)."
            ),
        },
        "incertezas_registradas": [
            "O arquivo estático fornece apenas DFlag agregado em 12 meses, sem o mês exato do 3º atraso nem data de liquidação antecipada (pré-pagamento/censura).",
            "A defasagem administrativa entre o encerramento do 12º mês e a consolidação no sistema do credor não consta nos arquivos; adotou-se análise em dupla fronteira (0 trimestres e +1 trimestre de lag).",
        ],
    }
    save_json(out / "parecer_temporal.json", verdict)
    return verdict


# =============================================================================
# Preparação sem vazamento da partição TRAIN para os pilotos (Tarefas 02.4 e 02.5)
# =============================================================================

def reconstruct_origination_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Limpa códigos especiais e reconstrói variáveis categóricas de originação sem vazamento."""
    out = pd.DataFrame(index=df.index)
    num_cols: list[str] = []
    for col in FINANCIAL_FEATURES + STRUCTURAL_NUMERIC_FEATURES:
        if col in df.columns:
            ser = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if col in SPECIAL_SENTINELS:
                ser = ser.mask(ser.isin(SPECIAL_SENTINELS[col]))
            out[col] = ser
            num_cols.append(col)

    cat_cols: list[str] = []
    if "single_borrower" in df.columns:
        sb = pd.to_numeric(df["single_borrower"], errors="coerce")
        sb = sb.mask(sb.isin(SPECIAL_SENTINELS.get("single_borrower", ())))
        out["single_borrower"] = np.where(sb.isna(), "missing", np.where(sb == 1, "single", "multiple"))
        cat_cols.append("single_borrower")

    for group_name, prefix in ORIGINATION_INDICATOR_GROUPS.items():
        grp_cols = sorted([c for c in df.columns if c.startswith(prefix)])
        if grp_cols:
            mat = df[grp_cols].fillna(0).to_numpy(dtype=float)
            has_one = mat.max(axis=1) > 0.5
            argmax_idx = mat.argmax(axis=1)
            labels = np.array([c[len(prefix):] for c in grp_cols], dtype=object)
            out[group_name] = np.where(has_one, labels[argmax_idx], "other_or_missing")
            cat_cols.append(group_name)

    return out, num_cols, cat_cols


def prepare_train_internal_split(cache_dir: Path | None = None, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_core_partition("TRAIN", columns=None, cache_dir=cache_dir)
    if df["loanref"].isna().any() or df["loanref"].duplicated().any():
        raise ValueError("Partição TRAIN apresenta loanref nulo ou duplicado.")
    unique_targets = set(pd.to_numeric(df["dflag"], errors="raise").astype(int).unique().tolist())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Valores inesperados em DFlag de TRAIN: {unique_targets}")

    df = df.copy()
    df["dflag"] = df["dflag"].astype(int)
    q = extract_quarters(df["loanref"])
    df["trimestre_concessao"] = q
    if q.nunique() < 2:
        raise ValueError("TRAIN possui menos de 2 trimestres distintos para divisão cronológica interna.")

    # Divisão interna cronológica respeitando ordem de concessão (2016Q1–Q3 -> desenvolvimento; 2016Q4 -> validação natural)
    last_q = q.max()
    dev = df[q < last_q].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val = df[q == last_q].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    assert set(dev["loanref"]).isdisjoint(set(val["loanref"]))
    return dev, val


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_numeric: bool = True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def select_threshold_oof_train_only(
    pipeline_factory,
    x_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
) -> float:
    """Seleciona limiar maximizando F1 exclusivamente via OOF no conjunto de treinamento (zero consulta à validação)."""
    from sklearn.metrics import precision_recall_curve
    from sklearn.model_selection import StratifiedKFold

    positives = int(np.sum(y_train))
    if positives < 6 or positives == len(y_train):
        return 0.5

    n_splits = min(3, positives)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_train), dtype=float)

    for tr_idx, va_idx in skf.split(x_train, y_train):
        x_tr = x_train.iloc[tr_idx] if isinstance(x_train, pd.DataFrame) else x_train[tr_idx]
        x_va = x_train.iloc[va_idx] if isinstance(x_train, pd.DataFrame) else x_train[va_idx]
        model = pipeline_factory()
        model.fit(x_tr, y_train[tr_idx])
        oof_probs[va_idx] = model.predict_proba(x_va)[:, 1]

    prec, rec, thresholds = precision_recall_curve(y_train, oof_probs)
    if len(thresholds) == 0:
        return 0.5
    f1_vals = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1_vals))
    if f1_vals[best_idx] <= 0.0:
        return float(np.clip(np.mean(y_train) * 2.0, 0.01, 0.5))
    return float(thresholds[best_idx])


def evaluate_binary_classifier(
    model_name: str,
    pipeline_factory,
    x_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    x_val: pd.DataFrame | np.ndarray,
    y_val: np.ndarray,
    seed: int = SEED,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    thr_oof = (
        0.5
        if "dummy" in model_name.lower()
        else select_threshold_oof_train_only(pipeline_factory, x_train, y_train, seed=seed)
    )

    model = pipeline_factory()
    with meter() as fit_cost:
        model.fit(x_train, y_train)
    with meter() as pred_cost:
        probs = np.clip(model.predict_proba(x_val)[:, 1], 1e-15, 1.0 - 1e-15)

    yhat_oof = (probs >= thr_oof).astype(int)
    yhat_050 = (probs >= 0.5).astype(int)

    record: dict[str, Any] = {
        "modelo": model_name,
        **(extra_meta or {}),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "positivos_train": int(np.sum(y_train)),
        "positivos_val": int(np.sum(y_val)),
        "prevalencia_train": round(float(np.mean(y_train)), 6),
        "prevalencia_val": round(float(np.mean(y_val)), 6),
        "average_precision": round(float(average_precision_score(y_val, probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_val, probs)), 6),
        "brier_score": round(float(brier_score_loss(y_val, probs)), 6),
        "log_loss": round(float(log_loss(y_val, probs, labels=[0, 1])), 6),
        "limiar_oof_treino": round(float(thr_oof), 6),
        "precision_limiar_oof": round(float(precision_score(y_val, yhat_oof, zero_division=0)), 6),
        "recall_limiar_oof": round(float(recall_score(y_val, yhat_oof, zero_division=0)), 6),
        "f1_limiar_oof": round(float(f1_score(y_val, yhat_oof, zero_division=0)), 6),
        "matriz_confusao_limiar_oof": confusion_matrix(y_val, yhat_oof, labels=[0, 1]).tolist(),
        "precision_limiar_050": round(float(precision_score(y_val, yhat_050, zero_division=0)), 6),
        "recall_limiar_050": round(float(recall_score(y_val, yhat_050, zero_division=0)), 6),
        "f1_limiar_050": round(float(f1_score(y_val, yhat_050, zero_division=0)), 6),
        "matriz_confusao_limiar_050": confusion_matrix(y_val, yhat_050, labels=[0, 1]).tolist(),
        "tempo_treino_s": fit_cost["segundos"],
        "tempo_inferencia_s": pred_cost["segundos"],
        "memoria_pico_treino_mib": fit_cost["rss_pico_mib"],
        "memoria_pico_inferencia_mib": pred_cost["rss_pico_mib"],
    }
    return record, probs


# =============================================================================
# TAREFA 02.4 — Piloto de Machine Learning Clássico
# =============================================================================

def make_boosting_estimator(seed: int = SEED) -> tuple[str, Any]:
    try:
        from xgboost import XGBClassifier
        return (
            "M2_XGBoost",
            XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            ),
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return (
            "M2_HistGradientBoosting_fallback",
            HistGradientBoostingClassifier(
                max_iter=120,
                max_leaf_nodes=15,
                learning_rate=0.05,
                random_state=seed,
                early_stopping=False,
            ),
        )


def build_enriched_sample(dev_df: pd.DataFrame, total_n: int, target_pos_rate: float = 0.05, seed: int = SEED) -> pd.DataFrame:
    pos_df = dev_df[dev_df["dflag"] == 1]
    neg_df = dev_df[dev_df["dflag"] == 0]
    n_pos = min(len(pos_df), max(20, int(round(total_n * target_pos_rate))))
    n_neg = min(len(neg_df), total_n - n_pos)
    sampled = pd.concat([
        pos_df.sample(n=n_pos, random_state=seed),
        neg_df.sample(n=n_neg, random_state=seed + 7),
    ], ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed + 13).reset_index(drop=True)


def run_classical(
    root: Path | None = None,
    cache_dir: Path | None = None,
    sample_sizes: tuple[int, ...] = (2000, 5000, 10000),
) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from sklearn.calibration import CalibrationDisplay
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import PrecisionRecallDisplay
    from sklearn.pipeline import Pipeline

    paths = get_paths(root=root, cache_dir=cache_dir)
    out = paths["results"] / "classical"
    out.mkdir(parents=True, exist_ok=True)

    dev_raw, val_raw = prepare_train_internal_split(cache_dir=paths["cache"], seed=SEED)
    x_dev_all, num_cols, cat_cols = reconstruct_origination_frame(dev_raw)
    x_val, _, _ = reconstruct_origination_frame(val_raw)
    y_dev_all = dev_raw["dflag"].to_numpy(dtype=int)
    y_val = val_raw["dflag"].to_numpy(dtype=int)

    natural_prev_dev = float(np.mean(y_dev_all))
    natural_prev_val = float(np.mean(y_val))
    boost_name, _ = make_boosting_estimator(SEED)

    results: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    plot_preds: dict[str, np.ndarray] = {}
    largest_valid_n = max(sample_sizes)

    # 1) Amostras naturais em 2.000, 5.000 e 10.000 exemplos (+ 25.000 se disponível e leve)
    candidate_sizes = list(sample_sizes)
    if len(dev_raw) >= 25000 and 25000 not in candidate_sizes:
        candidate_sizes.append(25000)
        largest_valid_n = 10000 if 10000 in sample_sizes else max(sample_sizes)

    for n in candidate_sizes:
        if len(x_dev_all) < n:
            skipped.append({"n": n, "regime": "natural", "motivo": "desenvolvimento menor que n"})
            continue
        x_sub = x_dev_all.iloc[:n].copy()
        y_sub = y_dev_all[:n]
        pos_count = int(np.sum(y_sub))
        if pos_count < 5 or len(np.unique(y_val)) < 2:
            skipped.append({
                "n": n,
                "regime": "natural",
                "positivos_encontrados": pos_count,
                "motivo": "positivos insuficientes na amostra natural; requer enriquecimento controlado",
            })
            continue

        model_specs = [
            ("M0_Dummy", lambda: Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", DummyClassifier(strategy="prior"))])),
            ("M1_LogisticRegression", lambda: Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED))])),
            (boost_name, lambda: Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)), ("clf", make_boosting_estimator(SEED)[1])])),
        ]
        for mname, factory in model_specs:
            rec, probs = evaluate_binary_classifier(
                mname,
                factory,
                x_sub,
                y_sub,
                x_val,
                y_val,
                seed=SEED,
                extra_meta={
                    "estrategia_amostragem": "natural_sequencial_embaralhada",
                    "enriquecimento_positivos": False,
                    "prevalencia_original_dev": round(natural_prev_dev, 6),
                    "aviso_calibracao": "Prevalência natural preservada no treino e na validação.",
                },
            )
            results.append(rec)
            if n == largest_valid_n:
                plot_preds[mname] = probs

    # 2) Diagnóstico complementar com enriquecimento controlado (5% positivos no treino em n=5.000), mantendo validação natural
    if len(dev_raw) >= 5000 and int(dev_raw["dflag"].sum()) >= 100:
        enr_raw = build_enriched_sample(dev_raw, total_n=5000, target_pos_rate=0.05, seed=SEED)
        x_enr, _, _ = reconstruct_origination_frame(enr_raw)
        y_enr = enr_raw["dflag"].to_numpy(dtype=int)
        for mname, factory in [
            ("M1_LogisticRegression_enriquecido5pct", lambda: Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED))])),
            (f"{boost_name}_enriquecido5pct", lambda: Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)), ("clf", make_boosting_estimator(SEED)[1])])),
        ]:
            rec, _ = evaluate_binary_classifier(
                mname,
                factory,
                x_enr,
                y_enr,
                x_val,
                y_val,
                seed=SEED,
                extra_meta={
                    "estrategia_amostragem": "enriquecimento_estratificado_treino_5pct_positivos",
                    "enriquecimento_positivos": True,
                    "prevalencia_original_dev": round(natural_prev_dev, 6),
                    "aviso_calibracao": "Probabilidades sob prevalência artificial (5% vs natural) NÃO estão calibradas sem correção de prior (Brier/LogLoss refletem desvio de prior).",
                },
            )
            results.append(rec)

    df_res = pd.DataFrame(results)
    df_res.to_csv(out / "metricas_classicas.csv", index=False)

    if plot_preds:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for mname, probs in plot_preds.items():
            PrecisionRecallDisplay.from_predictions(y_val, probs, name=mname, ax=axes[0])
            if "dummy" not in mname.lower():
                CalibrationDisplay.from_predictions(y_val, probs, n_bins=8, strategy="quantile", name=mname, ax=axes[1])
        axes[0].set_title(f"Curvas Precision-Recall (n_train={largest_valid_n}, Validação Natural)")
        axes[1].set_title(f"Curvas de Calibração (n_train={largest_valid_n}, Validação Natural)")
        fig.tight_layout()
        fig.savefig(out / "curvas_pr_calibracao.png", dpi=150)
        plt.close(fig)

    config_payload = {
        "particao_usada": "Exclusivamente TRAIN (OOS, OOT e OOU intactos e não consultados)",
        "divisao_interna_train": {
            "desenvolvimento_trimestres": sorted(dev_raw["trimestre_concessao"].unique().tolist()),
            "validacao_trimestres": sorted(val_raw["trimestre_concessao"].unique().tolist()),
            "n_dev_total": int(len(dev_raw)),
            "n_val_total": int(len(val_raw)),
            "prevalencia_natural_dev": round(natural_prev_dev, 6),
            "prevalencia_natural_val": round(natural_prev_val, 6),
        },
        "atributos_numericos": num_cols,
        "atributos_categoricos_originacao": cat_cols,
        "regra_limiar": "Maximização de F1 via StratifiedKFold (3 folds) OOF exclusivamente dentro de cada amostra de treinamento",
        "amostras_puladas": skipped,
        "resultados": results,
    }
    save_json(out / "config_classico.json", config_payload)
    save_json(out / "metricas_classicas.json", config_payload)
    return config_payload


# =============================================================================
# TAREFA 02.5 — Piloto de Viabilidade Quântica (Quantum Feature Maps + Controle)
# =============================================================================

def numpy_reference_feature_map(angles: np.ndarray, n_qubits: int, layers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Simulador analítico statevector em NumPy puro (referência matemática exata sem ruído de shots).

    Circuito por camada l = 1..L:
      1. Angle Encoding: tensor_{i=0}^{n-1} RY(theta_i)
      2. Emaranhamento linear: CNOT(0->1), CNOT(1->2), ..., CNOT(n-2->n-1)
    Observáveis medidos:
      [<Z_0>, ..., <Z_{n-1}>, <Z_0 Z_1>, ..., <Z_{n-2} Z_{n-1}>]  (dimensão = 2n - 1).
    """
    x = np.atleast_2d(np.asarray(angles, dtype=np.float64))
    if x.shape[1] != n_qubits:
        raise ValueError(f"Esperado {n_qubits} ângulos por exemplo, recebido shape={x.shape}.")
    batch = x.shape[0]
    psi = np.zeros((batch,) + (2,) * n_qubits, dtype=np.complex128)
    psi[(slice(None),) + (0,) * n_qubits] = 1.0 + 0.0j

    for _ in range(layers):
        for wire in range(n_qubits):
            half = 0.5 * x[:, wire]
            c = np.cos(half).reshape((batch,) + (1,) * (n_qubits - 1))
            s = np.sin(half).reshape((batch,) + (1,) * (n_qubits - 1))
            idx0 = [slice(None)] * (n_qubits + 1)
            idx1 = [slice(None)] * (n_qubits + 1)
            idx0[wire + 1] = 0
            idx1[wire + 1] = 1
            p0 = psi[tuple(idx0)].copy()
            p1 = psi[tuple(idx1)].copy()
            psi[tuple(idx0)] = c * p0 - s * p1
            psi[tuple(idx1)] = s * p0 + c * p1

        for wire in range(n_qubits - 1):
            # Quando controle wire == 1, inverte alvo wire + 1
            ctrl1_t0 = [slice(None)] * (n_qubits + 1)
            ctrl1_t1 = [slice(None)] * (n_qubits + 1)
            ctrl1_t0[wire + 1] = 1
            ctrl1_t0[wire + 2] = 0
            ctrl1_t1[wire + 1] = 1
            ctrl1_t1[wire + 2] = 1
            tmp = psi[tuple(ctrl1_t0)].copy()
            psi[tuple(ctrl1_t0)] = psi[tuple(ctrl1_t1)]
            psi[tuple(ctrl1_t1)] = tmp

    probs = psi.real**2 + psi.imag**2
    all_axes = set(range(1, n_qubits + 1))
    expvals: list[np.ndarray] = []

    for wire in range(n_qubits):
        sum_axes = tuple(sorted(all_axes - {wire + 1}))
        marg = probs.sum(axis=sum_axes)  # (batch, 2)
        expvals.append(marg[:, 0] - marg[:, 1])

    for wire in range(n_qubits - 1):
        sum_axes = tuple(sorted(all_axes - {wire + 1, wire + 2}))
        joint = probs.sum(axis=sum_axes)  # (batch, 2, 2)
        zz = (joint[:, 0, 0] + joint[:, 1, 1]) - (joint[:, 0, 1] + joint[:, 1, 0])
        expvals.append(zz)

    features = np.stack(expvals, axis=-1)
    flat_states = psi.reshape(batch, 2**n_qubits)
    return features, flat_states


def build_quantum_feature_map(n_qubits: int, layers: int = 1, force_numpy: bool = False):
    """Constrói Quantum Feature Map prioritariamente em PennyLane CPU statevector (com verificação NumPy)."""
    if not force_numpy:
        try:
            import pennylane as qml

            dev = qml.device("default.qubit", wires=n_qubits, shots=None)

            def _ansatz(x):
                for _ in range(layers):
                    for i in range(n_qubits):
                        qml.RY(x[..., i], wires=i)
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])

            @qml.qnode(dev, interface=None, diff_method=None)
            def circuit_qnode(x):
                _ansatz(x)
                obs = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)] + [
                    qml.expval(qml.PauliZ(i) @ qml.PauliZ(i + 1)) for i in range(n_qubits - 1)
                ]
                return tuple(obs)

            @qml.qnode(dev, interface=None, diff_method=None)
            def state_qnode(x):
                _ansatz(x)
                return qml.state()

            def transform_fn(angles: np.ndarray, batch_size: int = 64) -> np.ndarray:
                arr = np.atleast_2d(np.asarray(angles, dtype=np.float64))
                blocks: list[np.ndarray] = []
                for start in range(0, len(arr), batch_size):
                    blk = arr[start : start + batch_size]
                    # Se len(blk)==1, avaliar 1D e redimensionar para (1, 2n-1) evitando squeeze de broadcasting
                    if len(blk) == 1:
                        raw = np.asarray(circuit_qnode(blk[0]), dtype=np.float64).reshape(1, 2 * n_qubits - 1)
                    else:
                        raw = np.stack(circuit_qnode(blk), axis=-1).astype(np.float64)
                    blocks.append(raw)
                return np.concatenate(blocks, axis=0)

            def state_fn(single_angle: np.ndarray) -> np.ndarray:
                return np.asarray(state_qnode(np.asarray(single_angle, dtype=np.float64)), dtype=np.complex128)

            def draw_fn(sample_angle: np.ndarray) -> str:
                return str(qml.draw(circuit_qnode)(np.asarray(sample_angle, dtype=np.float64)))

            return {
                "backend": f"PennyLane {qml.__version__} (default.qubit CPU statevector analítico)",
                "usa_pennylane": True,
                "transform": transform_fn,
                "state": state_fn,
                "draw": draw_fn,
            }
        except ImportError:
            pass

    def _np_transform(angles: np.ndarray, batch_size: int = 64) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(angles, dtype=np.float64))
        out_blocks = [numpy_reference_feature_map(arr[s : s + batch_size], n_qubits, layers)[0] for s in range(0, len(arr), batch_size)]
        return np.concatenate(out_blocks, axis=0)

    def _np_state(single_angle: np.ndarray) -> np.ndarray:
        _, st = numpy_reference_feature_map(np.asarray(single_angle, dtype=np.float64).reshape(1, n_qubits), n_qubits, layers)
        return st[0]

    def _np_draw(_sample: np.ndarray) -> str:
        lines = [f"Circuito ({n_qubits} qubits, {layers} camada(s)) — representação textual:"]
        for i in range(n_qubits):
            lines.append(f"q{i}: ──" + "──".join(["RY(θ_" + str(i) + ")──CNOT" for _ in range(layers)]) + "── <Z>, <ZZ>")
        return "\n".join(lines)

    return {
        "backend": "NumPy analítico statevector (fallback local de teste unitário)",
        "usa_pennylane": False,
        "transform": _np_transform,
        "state": _np_state,
        "draw": _np_draw,
    }


def validate_quantum_mathematics(n_qubits: int, layers: int, qmap: dict[str, Any]) -> dict[str, Any]:
    """Executa bateria de 8 testes matemáticos rigorosos sobre o circuito quântico."""
    transform = qmap["transform"]
    state_fn = qmap["state"]
    expected_dim = 2 * n_qubits - 1

    zero = np.zeros(n_qubits, dtype=np.float64)
    probe = np.linspace(0.15, 1.15, n_qubits, dtype=np.float64)
    perturbed = probe + 0.25

    st_probe = state_fn(probe)
    norm_val = float(np.linalg.norm(st_probe))
    assert np.isclose(norm_val, 1.0, atol=1e-12), f"Estado não normalizado: {norm_val}"

    out_zero = transform(zero.reshape(1, -1))
    assert out_zero.shape == (1, expected_dim)
    assert np.allclose(out_zero, 1.0, atol=1e-12), "Entrada zero não preservou |0...0> com <Z>=<ZZ>=+1."

    # Identidade analítica exata para L=1: theta = (pi, 0, ..., 0) produz cascata CNOT -> |11...1>
    cascade_ok = True
    if layers == 1:
        pi_vec = np.zeros(n_qubits, dtype=np.float64)
        pi_vec[0] = np.pi
        out_pi = transform(pi_vec.reshape(1, -1))[0]
        expected_pi = np.array([-1.0] * n_qubits + [1.0] * (n_qubits - 1), dtype=np.float64)
        cascade_ok = bool(np.allclose(out_pi, expected_pi, atol=1e-12))
        assert cascade_ok, f"Falha na identidade analítica GHZ/cascata |1..1>: {out_pi}"

    # Reprodutibilidade determinística
    single_1 = transform(probe.reshape(1, -1))[0]
    single_2 = transform(probe.reshape(1, -1))[0]
    assert np.allclose(single_1, single_2, atol=1e-13)

    # Consistência individual vs lote (incluindo lote ímpar > 64 para exercitar borda de bloco)
    rng = np.random.default_rng(SEED)
    multi = rng.uniform(-np.pi / 2, np.pi / 2, size=(65, n_qubits))
    multi[0] = zero
    multi[1] = probe
    batch_out = transform(multi, batch_size=64)
    assert batch_out.shape == (65, expected_dim)
    assert np.allclose(batch_out[0], out_zero[0], atol=1e-12)
    assert np.allclose(batch_out[1], single_1, atol=1e-12)
    single_last = transform(multi[-1].reshape(1, -1))[0]
    assert np.allclose(batch_out[-1], single_last, atol=1e-12)

    # Equivalência cruzada exata contra simulador analítico NumPy independente
    np_ref_out, _ = numpy_reference_feature_map(multi[:8], n_qubits, layers)
    assert np.allclose(batch_out[:8], np_ref_out, atol=1e-11), "Divergência entre backend quântico e referência analítica NumPy."

    # Limites físicos [-1, 1] e sensibilidade às entradas
    max_abs = float(np.max(np.abs(batch_out)))
    assert max_abs <= 1.0 + 1e-10
    diff_norm = float(np.linalg.norm(transform(perturbed.reshape(1, -1))[0] - single_1))
    assert diff_norm > 1e-3

    const_cols = int(np.sum(np.ptp(batch_out, axis=0) < 1e-8))
    centered = batch_out - batch_out.mean(axis=0, keepdims=True)
    rank = int(np.linalg.matrix_rank(centered, tol=1e-6))

    return {
        "qubits": n_qubits,
        "camadas": layers,
        "dimensao_saida": expected_dim,
        "norma_estado": round(norm_val, 14),
        "identidade_zero_ok": True,
        "identidade_cascata_pi_ok": cascade_ok,
        "reprodutibilidade_ok": True,
        "consistencia_individual_vs_lote65_ok": True,
        "equivalencia_referencia_numpy_ok": True,
        "max_valor_esperado_abs": round(max_abs, 12),
        "sensibilidade_l2_perturbacao": round(diff_norm, 8),
        "colunas_constantes_teste": const_cols,
        "posto_matriz_teste": rank,
    }


def build_classical_nonlinear_controls(angles_tr: np.ndarray, angles_va: np.ndarray, seed: int = SEED) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Controles não lineares clássicos sobre os mesmos ângulos reduzidos (isolando não linearidade vs emaranhamento)."""
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.preprocessing import PolynomialFeatures

    # Controle 1: expansão trigonométrica de 1ª e 2ª ordem + produtos vizinhos cos(theta_i)*cos(theta_{i+1}) (mesma família trigonométrica sem circuito)
    trig_tr = np.hstack([
        np.cos(angles_tr),
        np.sin(angles_tr),
        np.cos(angles_tr[:, :-1]) * np.cos(angles_tr[:, 1:]),
    ])
    trig_va = np.hstack([
        np.cos(angles_va),
        np.sin(angles_va),
        np.cos(angles_va[:, :-1]) * np.cos(angles_va[:, 1:]),
    ])

    # Controle 2: polinômio quadrático clássico / RBF aleatório ajustado só no treino
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_tr = poly.fit_transform(angles_tr)
    poly_va = poly.transform(angles_va)

    rbf = RBFSampler(gamma=0.5, n_components=2 * angles_tr.shape[1] - 1, random_state=seed)
    rbf_tr = rbf.fit_transform(angles_tr)
    rbf_va = rbf.transform(angles_va)

    return {
        "trig_classico": (trig_tr, trig_va),
        "polinomial_grau2": (poly_tr, poly_va),
        "rbf_aleatorio": (rbf_tr, rbf_va),
    }


def run_quantum(
    root: Path | None = None,
    cache_dir: Path | None = None,
    bench_counts: tuple[int, ...] = (128, 512, 2048),
    require_pennylane: bool = True,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if require_pennylane:
        import pennylane  # noqa: F401 — garante uso real de PennyLane na execução experimental do Colab

    paths = get_paths(root=root, cache_dir=cache_dir)
    out = paths["results"] / "quantum"
    out.mkdir(parents=True, exist_ok=True)

    dev_raw, val_raw = prepare_train_internal_split(cache_dir=paths["cache"], seed=SEED)
    max_train = max(bench_counts)
    n_val_pilot = min(len(val_raw), max(2048, max_train))

    d_sub = dev_raw.iloc[:max_train].copy()
    v_sub = val_raw.iloc[:n_val_pilot].copy()
    y_tr = d_sub["dflag"].to_numpy(dtype=int)
    y_va = v_sub["dflag"].to_numpy(dtype=int)

    x_tr_df, num_cols, cat_cols = reconstruct_origination_frame(d_sub)
    x_va_df, _, _ = reconstruct_origination_frame(v_sub)

    # Ajuste de pré-processamento exclusivamente no subconjunto de treinamento
    prep = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    x_tr = prep.fit_transform(x_tr_df)
    x_va = prep.transform(x_va_df)

    math_checks: list[dict[str, Any]] = []
    bench_rows: list[dict[str, Any]] = []
    integration_rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    saved_embeddings: dict[str, np.ndarray] = {}

    # Modelo A — Regressão logística puramente clássica nas mesmas instâncias
    can_integrate = int(np.sum(y_tr)) >= 5 and int(np.sum(y_va)) >= 5
    if can_integrate:
        rec_a, _ = evaluate_binary_classifier(
            "A_LogReg_Classico",
            lambda: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
            x_tr,
            y_tr,
            x_va,
            y_va,
            seed=SEED,
            extra_meta={"familia": "classico_base", "qubits": 0, "camadas": 0, "dim_features": int(x_tr.shape[1])},
        )
        integration_rows.append(rec_a)
    else:
        skipped.append(f"Integração preditiva limitada: positivos insuficientes (train={int(np.sum(y_tr))}, val={int(np.sum(y_va))}).")

    for n_qubits in (4, 6):
        # Redução dimensional via PCA ajustada EXCLUSIVAMENTE em x_tr, mapeada suavemente para [-pi/2, pi/2] via arctan
        pca = PCA(n_components=n_qubits, svd_solver="full", random_state=SEED)
        z_tr = pca.fit_transform(x_tr)
        z_va = pca.transform(x_va)
        scale_z = np.maximum(np.std(z_tr, axis=0, keepdims=True), 1e-8)
        angles_tr = 2.0 * np.arctan(z_tr / scale_z)
        angles_va = 2.0 * np.arctan(z_va / scale_z)
        explained_var = float(np.sum(pca.explained_variance_ratio_))

        for layers in (1, 2):
            qmap = build_quantum_feature_map(n_qubits=n_qubits, layers=layers, force_numpy=False)
            mcheck = validate_quantum_mathematics(n_qubits, layers, qmap)
            mcheck["variancia_explicada_pca_treino"] = round(explained_var, 6)
            math_checks.append(mcheck)

            diagram = qmap["draw"](angles_tr[0])
            (out / f"circuito_{n_qubits}q_{layers}L.txt").write_text(diagram + "\n", encoding="utf-8")

            last_features_tr: np.ndarray | None = None
            completed_max = False

            for count in bench_counts:
                if count > len(angles_tr):
                    continue
                with meter() as qcost:
                    q_feat = qmap["transform"](angles_tr[:count], batch_size=64)
                secs = qcost["segundos"]
                per_ex = secs / max(1, count)
                centered = q_feat - q_feat.mean(axis=0, keepdims=True)
                corr_mat = np.corrcoef(q_feat, rowvar=False)
                off_diag = np.abs(corr_mat - np.eye(len(corr_mat)))
                max_corr = float(np.nanmax(off_diag)) if off_diag.size else 0.0

                bench_rows.append({
                    "qubits": n_qubits,
                    "camadas": layers,
                    "exemplos_reais": count,
                    "portas_ry": layers * n_qubits,
                    "portas_cnot": layers * (n_qubits - 1),
                    "portas_totais": layers * (2 * n_qubits - 1),
                    "profundidade_circuito": layers * n_qubits,
                    "observaveis_medidos": 2 * n_qubits - 1,
                    "dimensao_vetor_quantico": int(q_feat.shape[1]),
                    "tempo_total_s": round(secs, 4),
                    "tempo_por_exemplo_ms": round(1000.0 * per_ex, 4),
                    "memoria_pico_mib": qcost["rss_pico_mib"],
                    "projecao_linear_10000_s": round(10000.0 * per_ex, 2),
                    "projecao_linear_50000_s": round(50000.0 * per_ex, 2),
                    "nota_projecao": "Estimativa linear extrapolada (não medida diretamente)",
                    "colunas_constantes": int(np.sum(np.ptp(q_feat, axis=0) < 1e-8)),
                    "posto_matriz_centrada": int(np.linalg.matrix_rank(centered, tol=1e-6)),
                    "correlacao_abs_max_entre_observaveis": round(max_corr, 4),
                    "backend": qmap["backend"],
                    "modo_medicao": "analitico_statevector (shots=None)",
                })

                if count == max_train:
                    last_features_tr = q_feat
                    completed_max = True
                if secs > 45.0 and count < max_train:
                    skipped.append(f"{n_qubits}q/{layers}L interrompido após n={count} ({secs:.1f}s > limite prudencial de 45s).")
                    break

            # Integração experimental mínima + controles clássicos não lineares (em L=1 para 4q e 6q, e L=2 se rápido)
            if completed_max and last_features_tr is not None and layers == 1:
                q_va = qmap["transform"](angles_va, batch_size=64)
                saved_embeddings[f"q{n_qubits}_L{layers}_train"] = last_features_tr[:256]
                saved_embeddings[f"q{n_qubits}_L{layers}_val"] = q_va[:256]

                if can_integrate:
                    for label, fam, tr_mat, va_mat in [
                        (f"B_LogReg_Quantico_{n_qubits}q", "quantico_puro", last_features_tr, q_va),
                        (f"C_LogReg_Combinado_{n_qubits}q", "hibrido_combinado", np.hstack([x_tr, last_features_tr]), np.hstack([x_va, q_va])),
                    ]:
                        rec_q, _ = evaluate_binary_classifier(
                            label,
                            lambda: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
                            tr_mat,
                            y_tr,
                            va_mat,
                            y_va,
                            seed=SEED,
                            extra_meta={"familia": fam, "qubits": n_qubits, "camadas": layers, "dim_features": int(tr_mat.shape[1])},
                        )
                        integration_rows.append(rec_q)

                    controls = build_classical_nonlinear_controls(angles_tr, angles_va, seed=SEED)
                    for ctrl_name, (ctr_tr, ctr_va) in controls.items():
                        rec_c, _ = evaluate_binary_classifier(
                            f"D_Controle_{ctrl_name}_{n_qubits}d",
                            lambda: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
                            ctr_tr,
                            y_tr,
                            ctr_va,
                            y_va,
                            seed=SEED,
                            extra_meta={"familia": "controle_classico_nao_linear", "qubits": 0, "camadas": 0, "dim_features": int(ctr_tr.shape[1])},
                        )
                        integration_rows.append(rec_c)

    if saved_embeddings:
        np.savez_compressed(out / "amostra_caracteristicas_quanticas.npz", **saved_embeddings)

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(out / "benchmark_quantico.csv", index=False)
    df_int = pd.DataFrame(integration_rows)
    df_int.to_csv(out / "integracao_piloto.csv", index=False)
    save_json(out / "validacao_matematica.json", math_checks)

    if not df_bench.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for (nq, nl), grp in df_bench.groupby(["qubits", "camadas"]):
            axes[0].plot(grp["exemplos_reais"], grp["tempo_total_s"], marker="o", label=f"{nq} qubits, {nl} camada(s)")
        axes[0].set_title("Tempo de Transformação Quântica (Dados Reais TRAIN)")
        axes[0].set_xlabel("Exemplos transformados")
        axes[0].set_ylabel("Tempo total (s)")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        sub_max = df_bench[df_bench["exemplos_reais"] == df_bench["exemplos_reais"].max()]
        labels_proj = [f"{int(r.qubits)}q/{int(r.camadas)}L" for _, r in sub_max.iterrows()]
        axes[1].bar(labels_proj, sub_max["projecao_linear_10000_s"], color="#4c72b0")
        axes[1].set_title("Projeção Linear de Custo para 10.000 Exemplos (s)")
        axes[1].set_ylabel("Segundos estimados (projeção linear)")
        fig.tight_layout()
        fig.savefig(out / "benchmark_quantico.png", dpi=150)
        plt.close(fig)

    # Recomendação fundamentada de qubits iniciais com base no tempo medido
    b6 = df_bench[(df_bench["qubits"] == 6) & (df_bench["camadas"] == 1) & (df_bench["exemplos_reais"] == max_train)]
    rec_qubits = 6 if (not b6.empty and float(b6.iloc[0]["projecao_linear_10000_s"]) < 120.0) else 4

    payload = {
        "formulacao_matematica": (
            "x -> Imputer+StandardScaler+PCA_n (ajustados exclusivamente no treino) -> "
            "theta = 2*arctan(z / std_train(z)) -> |psi(theta)> = [CNOT_chain * tensor_i RY(theta_i)]^L |0>^{tensor n} -> "
            "phi_Q(x) = (<Z_0>..<Z_{n-1}>, <Z_0 Z_1>..<Z_{n-2} Z_{n-1}>) in [-1, 1]^{2n-1}"
        ),
        "validacao_matematica": math_checks,
        "benchmark_computacional": bench_rows,
        "integracao_experimental": integration_rows,
        "recomendacao_qubits_iniciais": {
            "qubits_recomendados": rec_qubits,
            "justificativa": (
                "4 e 6 qubits em simulação analítica statevector CPU produzem vetores de 7 e 11 observáveis com custo baixo; "
                "6 qubits retém maior fração da variância das covariáveis financeiras mantendo projeção tratável para 10k–50k exemplos."
            ),
        },
        "avisos_e_limitacoes": [
            "Piloto de viabilidade técnica: NÃO constitui evidência de vantagem ou superioridade quântica.",
            "Projeções para 10.000 e 50.000 exemplos são extrapolações lineares do tempo medido por lote e não tempos medidos diretamente.",
            *skipped,
        ],
    }
    save_json(out / "quantum_feasibility.json", payload)
    return payload


# =============================================================================
# Orquestrador padronizado por tarefa + empacotamento ZIP para Google Colab
# =============================================================================

TASK_SUBDIR = {
    "02_01_dataset_acquisition": "dataset",
    "02_02_dataset_audit": "dataset",
    "02_03_temporal_audit": "temporal",
    "02_04_classical_pilot": "classical",
    "02_05_quantum_feasibility": "quantum",
}


def package_results_zip(root: Path | None = None, zip_name: str = "quantumcredit_stage02_results.zip") -> Path:
    paths = get_paths(root=root)
    res_dir = paths["results"]
    res_dir.mkdir(parents=True, exist_ok=True)
    zip_path = paths["root"] / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(res_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() not in (".sas7bdat", ".parquet", ".part", ".writing"):
                arcname = file_path.relative_to(paths["root"])
                zf.write(file_path, arcname=str(arcname))
    return zip_path


def execute_task(
    task_id: str,
    root: Path | None = None,
    cache_dir: Path | None = None,
    code_revision: str = "working-tree-stage02",
) -> dict[str, Any]:
    set_global_seeds(SEED)
    paths = get_paths(root=root, cache_dir=cache_dir)
    sub = TASK_SUBDIR[task_id]
    out = paths["results"] / sub
    out.mkdir(parents=True, exist_ok=True)

    module_sha = sha256_file(Path(__file__)) if Path(__file__).exists() else "embedded"
    backend_label = "PennyLane default.qubit CPU statevector" if "quantum" in task_id else "Python/pandas/scikit-learn CPU"
    env_before = collect_environment_info(paths["root"], device_used="CPU", backend_name=backend_label)

    runners = {
        "02_01_dataset_acquisition": lambda: run_acquisition(root=paths["root"], cache_dir=paths["cache"]),
        "02_02_dataset_audit": lambda: run_audit(root=paths["root"], cache_dir=paths["cache"]),
        "02_03_temporal_audit": lambda: run_temporal(root=paths["root"], cache_dir=paths["cache"]),
        "02_04_classical_pilot": lambda: run_classical(root=paths["root"], cache_dir=paths["cache"]),
        "02_05_quantum_feasibility": lambda: run_quantum(root=paths["root"], cache_dir=paths["cache"]),
    }

    with meter() as total_cost:
        task_output = runners[task_id]()

    manifest = {
        "tarefa": task_id,
        "revisao_codigo": code_revision,
        "sha256_stage02_py": module_sha,
        "semente_global": SEED,
        "ambiente": env_before,
        "custo_total_execucao": total_cost,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(out / f"manifesto_{task_id}.json", manifest)

    gpu_txt = (
        ", ".join(f"{g['modelo']} ({g['vram_total']})" for g in env_before["gpus_alocadas"])
        if env_before["gpus_alocadas"]
        else "Nenhuma GPU alocada (VM CPU)"
    )
    report_lines = [
        f"# Relatório Resumido de Execução — `{task_id}`",
        "",
        f"- **Timestamp (UTC):** `{manifest['timestamp_utc']}`",
        f"- **Revisão do código:** `{code_revision}` (`sha256={module_sha[:16]}...`)",
        f"- **Semente aleatória:** `{SEED}`",
        f"- **GPU detectada na conta Colab:** {gpu_txt}",
        f"- **Dispositivo / Backend efetivamente utilizado:** `{env_before['dispositivo_efetivamente_utilizado']}` / `{backend_label}`",
        f"- **Tempo total:** `{total_cost['segundos']:.2f} s` | **RSS pico:** `{total_cost['rss_pico_mib']:.1f} MiB`",
        f"- **Diretório de artefatos:** `results/stage02/{sub}/`",
    ]
    (out / f"relatorio_{task_id}.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    zip_bundle = package_results_zip(root=paths["root"])
    return {"manifesto": manifest, "resultado": task_output, "zip_path": str(zip_bundle)}
