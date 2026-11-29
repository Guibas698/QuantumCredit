"""Preparação FM12 Red. Diretório privado contém dados individuais."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from copy import deepcopy
from importlib.metadata import version


import numpy as np
import pandas as pd


import stage02 as data
import stage03_frozen_protocol as frozen

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def verify_freeze(root=ROOT):
    manifest = read_json(root / "configs/stage03_protocol_freeze_manifest.json")
    for name, rec in manifest["frozen_files"].items():
        path = root / name
        if path.stat().st_size != rec["bytes"] or data.sha256_file(path) != rec["sha256"]:
            raise ValueError(f"Congelamento divergente em {name}")
    return manifest["protocol_id"]


PROTOCOL = read_json(ROOT / "configs/stage03_experimental_protocol.json")
AUDIT = read_json(ROOT / "results/stage02/dataset/arquivos_adquiridos.json")
CONFIG = read_json(ROOT / "configs/stage04_preparation.json")
NUM = list(data.FINANCIAL_FEATURES) + list(data.STRUCTURAL_NUMERIC_FEATURES)
CAT = ["single_borrower", *data.ORIGINATION_INDICATOR_GROUPS]
FEATURES = NUM + CAT


def check_features(frame):
    if list(frame.columns) != FEATURES:
        raise ValueError("Preditores ou ordem fora da lista de concessão aprovada")
    return frame


def membership(keys):
    if keys.has_duplicates or keys.hasnans:
        raise ValueError("Identificadores ausentes ou repetidos")
    # Loanref é ASCII alfanumérico segundo o esquema do FM12.
    return {"n": len(keys), "ordered_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()}


def natural_sample(keys, size, seed):
    if seed not in PROTOCOL["seeds"]["subsample_seeds_25k_50k"]:
        raise ValueError("Semente não congelada")
    indices = np.random.default_rng(seed).choice(len(keys), size=size, replace=False)
    return keys.take(np.sort(indices))


def write_table(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=True, compression="zstd")
    tmp.replace(path)


def coerce_partition(core, part):
    if list(core.columns) != AUDIT[part]["parquet_core"]["lista_colunas_core"]:
        raise ValueError(f"Esquema de origem divergente em {part}")
    core = core.set_index("loanref", verify_integrity=True)
    quarter = data.extract_quarters(core.index.to_series())
    expected = CONFIG["years"][part]
    if set(quarter) != {f"{expected}Q{q}" for q in range(1, 5)}:
        raise ValueError(f"Safras inválidas em {part}")
    if not core.dflag.isin([0, 1]).all():
        raise ValueError("DFlag inválido")
    x, _, _ = data.reconstruct_origination_frame(core)
    check_features(x)
    return x.assign(quarter=quarter), core[["dflag"]].astype("int8")


def prepare_partition(part, cache, private):
    raw, meta = data.acquire_partition(part, cache_dir=cache)
    expected_sha = AUDIT[part]["sas"]["sha256_membro_extraido"]
    if meta["origem"] != data.SPEC[part] or data.sha256_file(raw) != expected_sha:
        raise ValueError(f"Origem ou hash SAS divergente em {part}")
    x_path = private / "features" / f"{part}.parquet"
    y_path = private / "outcomes" / f"{part}.parquet"
    manifest = private / f"{part}.json"
    stamp = [expected_sha, data.sha256_file(Path(__file__)), verify_freeze(),
             data.sha256_file(ROOT / "configs/stage04_preparation.json")]
    if manifest.exists():
        rec = read_json(manifest)
        if rec["stamp"] == stamp and all(p.exists() and data.sha256_file(p) == h
                for p, h in zip((x_path, y_path), rec["hashes"], strict=True)):
            return
    # Vincula a projeção SAS à origem verificada antes da reutilização.
    binding = cache / "parquet" / f"{part}_source.json"
    prior = [expected_sha, AUDIT[part]["parquet_core"]["parquet_sha256"]]
    pq_path = cache / "parquet" / f"{part}_core.parquet"
    current = [expected_sha, data.sha256_file(pq_path)] if pq_path.exists() else None
    trusted = current == prior or (binding.exists() and read_json(binding) == current)
    core_path, core_meta = data.build_core_parquet(part, cache_dir=cache, force=not trusted)
    save_json(binding, [expected_sha, core_meta["parquet_sha256"]])
    core = pd.read_parquet(core_path)
    if len(core) != data.SPEC[part]["linhas_cabecalho"]:
        raise ValueError("Número de contratos divergente")
    x, y = coerce_partition(core, part)
    write_table(x, x_path)
    write_table(y, y_path)
    save_json(manifest, {"stamp": stamp, "hashes": [data.sha256_file(p) for p in (x_path, y_path)],
                         "core_sha256": core_meta["parquet_sha256"]})


def select_rows(private, part, quarter=None, sample=None, columns=None):
    if part not in CONFIG["years"]:
        raise ValueError("Partição inválida")
    path = private / "features" / f"{part}.parquet"
    cols = FEATURES if columns is None else columns
    frame = pd.read_parquet(path, columns=[*cols, "quarter"])
    if sample is not None:
        size, seed = sample
        if part != "TRAIN" or size not in PROTOCOL["sampling"]["scale_analysis_train_sizes"]:
            raise ValueError("Amostra fora do desenho")
        frame = frame.loc[natural_sample(frame.index, size, seed)]
    if quarter is not None:
        frame = frame.loc[frame.quarter.isin(quarter)]
    return frame.drop(columns="quarter")


def _aligned_labels(private, part, keys):
    y = pd.read_parquet(private / "outcomes" / f"{part}.parquet")
    if not y.index.is_unique or not keys.is_unique:
        raise ValueError("Identificador repetido")
    return y.loc[keys, "dflag"]


def train_fold(private, scope="internal", sample=None):
    if scope not in ("internal", "final"):
        raise ValueError("Ajuste permitido apenas no TRAIN interno ou completo")
    quarters = CONFIG["development"] if scope == "internal" else None
    x = select_rows(private, "TRAIN", quarters, sample)
    return check_features(x), _aligned_labels(private, "TRAIN", x.index)


def fit_features(private, representation, adaptation="static", scope="internal", sample=None,
                 alpha=0.5, force_numpy=False):
    if adaptation not in ("static", *frozen.NONSTATIC_HISTORY_MODES):
        raise ValueError("Modo fora do caminho causal")
    if alpha not in PROTOCOL["adaptive_encoding"]["shrinkage_alpha_grid"]:
        raise ValueError("Alpha fora da grade")
    x, _ = train_fold(private, scope, sample)
    # O imputador congelado preserva colunas inteiramente ausentes no fold.
    model = frozen.build_factorial_feature_pipeline(NUM, CAT, representation=representation,
        adaptation=adaptation, alpha=alpha, force_numpy=force_numpy)
    model.fit(x)
    model._stage04_scope = scope
    model._stage04_sample = sample
    return model


def transform(model, x):
    matrix = model.transform(check_features(x))
    if matrix.shape[0] != len(x) or not np.isfinite(matrix).all():
        raise ValueError("Transformação incompatível ou não finita")
    return pd.DataFrame(matrix, index=x.index)


def history_source(part, quarter):
    if part not in CONFIG["years"] or quarter not in [f"{CONFIG['years'][part]}Q{i}" for i in range(1, 5)]:
        raise ValueError("Coorte desconhecida")
    if part == "OOS":
        return None
    if part == "TRAIN" and quarter != "2016Q4":
        raise ValueError("A validação interna ocorre em 2016Q4")
    if quarter == "2018Q1":
        return "TRAIN", "2016Q4"
    if quarter == "2019Q1":
        return "OOT", "2018Q4"
    return part, str(pd.Period(quarter, freq="Q") - 1)


def for_cohort(base, private, part, quarter, source=None, sample=None):
    if getattr(base, "_stage04_bound", False):
        raise ValueError("Reutilize o ajuste original, sem histórico anterior")
    if part == "TRAIN" and base._stage04_scope != "internal":
        raise ValueError("O ajuste completo já viu a validação interna")
    if part != "TRAIN" and base._stage04_scope != "final":
        raise ValueError("A coorte externa requer o ajuste final")
    if sample is not None and sample != base._stage04_sample:
        raise ValueError("A amostra deve coincidir com a do ajuste")
    sample = base._stage04_sample
    expected = history_source(part, quarter)
    if source is not None and source != expected:
        raise ValueError("Histórico futuro, contemporâneo ou de partição incorreta")
    model = deepcopy(base)
    model._stage04_bound = True
    if expected is None:
        return model, {"history": "TRAIN_fit"}
    hist_part, hist_q = expected
    x = select_rows(private, hist_part, [hist_q], sample if hist_part == "TRAIN" else None)
    if x.empty:
        raise ValueError("Trimestre histórico obrigatório ausente")
    log = frozen.set_adaptation_history(model, check_features(x))
    return model, {"history": list(expected), **membership(x.index), "components": log}


def matured_update(private, part, quarter, as_of):
    if part != "OOU" or quarter not in ("2019Q3", "2019Q4"):
        raise ValueError("Coorte não autorizada para atualização supervisionada")
    date = pd.Timestamp(as_of)
    if pd.isna(date) or not pd.Timestamp("2019-07-01") <= date <= pd.Period(quarter, freq="Q").start_time:
        raise ValueError("Data fora da janela supervisionada madura")
    x = select_rows(private, "OOT", ["2018Q1"])
    if x.empty:
        raise ValueError("Coorte madura ausente")
    return x, _aligned_labels(private, "OOT", x.index)


def audit_splits(private):
    manifests, samples, seen = {}, {}, set()
    for part in CONFIG["years"]:
        x = pd.read_parquet(private / "features" / f"{part}.parquet", columns=["quarter"])
        y = pd.read_parquet(private / "outcomes" / f"{part}.parquet", columns=[])
        if not x.index.equals(y.index) or seen.intersection(x.index):
            raise ValueError("Sobreposição ou desalinhamento entre X e y")
        seen.update(x.index)
        manifests[part] = {"all": membership(x.index), "quarters": {
            q: membership(g.index) for q, g in x.groupby("quarter", sort=True)}}
        if part == "TRAIN":
            train_y = _aligned_labels(private, part, x.index)
            manifests[part]["all"]["positives"] = int(train_y.sum())
            for size in PROTOCOL["sampling"]["scale_analysis_train_sizes"]:
                for seed in PROTOCOL["seeds"]["subsample_seeds_25k_50k"]:
                    keys = natural_sample(x.index, size, seed)
                    name = f"{size}_{seed}"
                    write_table(x.loc[keys], private / "samples" / f"{name}.parquet")
                    samples[name] = {**membership(keys), "positives": int(train_y.loc[keys].sum())}
            split = PROTOCOL["sampling"]
            for name, quarters, field in [
                ("development", CONFIG["development"], "internal_development_rows_2016Q1_Q3"),
                ("validation", ["2016Q4"], "internal_validation_rows_2016Q4")]:
                rec = membership(x.index[x.quarter.isin(quarters)])
                if rec["n"] != split[field]:
                    raise ValueError("Tamanho do fold incorreto")
                manifests[part][name] = rec
    return {"splits": manifests, "samples": samples}


def run(cache, output):
    cache, output = Path(cache), Path(output)
    private = cache / "stage04_private"
    protocol = verify_freeze()
    with data.meter() as cost:
        for part in CONFIG["years"]:
            prepare_partition(part, cache, private)
        report = audit_splits(private)
        timeline = pd.read_csv(ROOT / "results/stage02/temporal/coortes_linha_do_tempo.csv")
        for row in timeline.itertuples():
            observed = report["splits"][row.particao]["quarters"][row.trimestre_concessao]["n"]
            if observed != row.contratos:
                raise ValueError(f"Divergência da auditoria em {row.particao} {row.trimestre_concessao}")
        # Smoke real do pré-processador: ajuste interno, esquema efetivo e categorias de validação.
        model = fit_features(private, "classical")
        validation = select_rows(private, "TRAIN", ["2016Q4"])
        transformed = transform(model, validation)
        report["internal_validation_shape"] = list(transformed.shape)
    report.update(protocol=protocol, cost=cost, base_commit=CONFIG["base_commit"],
                  cohort_roles=CONFIG["cohort_roles"],
                  stage04_sha256=data.sha256_file(Path(__file__)),
                  dependencies={p: version(p) for p in ["numpy","pandas","scikit-learn","pyarrow"]},
                  partitions={p: read_json(private / f"{p}.json") for p in CONFIG["years"]})
    save_json(output / "manifest.json", report)
    return output / "manifest.json"
