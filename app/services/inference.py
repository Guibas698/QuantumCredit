import hashlib
import io
import os
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from config import CORE, EXTRAS, INVENTORY, KEY, OPS, PRIVATE, WORK

FIELDS = {
    "credit_score": ("Credit score (pontos)", 690), "debt_to_income": ("Dívida / renda (%)", 32.0),
    "oloan_to_value": ("Financiamento / valor do imóvel (%)", 80.0),
    "cloan_to_value": ("Financiamento combinado / valor do imóvel (%)", 80.0),
    "original_amount": ("Valor original (USD)", 204000.0), "oeir": ("Taxa de juros original (% a.a.)", 3.875),
    "mortgage_insurance": ("Seguro hipotecário (%)", 0.0), "loan_term": ("Prazo (meses)", 360),
    "number_of_units": ("Unidades do imóvel", 1),
}
CATEGORIES = {"single_borrower": "Mutuários", "loan_purpose": "Finalidade", "first_time_homebuyer": "Primeira compra",
              "occupancy_status": "Ocupação", "origination_channel": "Canal de originação", "property_type": "Tipo de imóvel"}

def package():
    record = INVENTORY["08_01_final_training"]
    filename = record["arquivo_original"]
    candidates = [WORK / "results/stage08" / KEY / filename, Path(OPS["team_results_dir"]) / filename]
    if os.getenv("QC_MODEL_ZIP"):
        candidates.insert(0, Path(os.environ["QC_MODEL_ZIP"]))
    return next((p for p in candidates if p.is_file()), None)

def prerequisites():
    return os.getenv("QC_PUBLIC_ONLY") != "1" and package() is not None and all((PRIVATE / path).is_file() for path in
          ("TRAIN.json", "features/TRAIN.parquet", "outcomes/TRAIN.parquet"))

@lru_cache(maxsize=4)
def verify_partition(part):
    import stage04 as prep
    meta = prep.read_json(PRIVATE / f"{part}.json")
    if meta["stamp"][0] != prep.AUDIT[part]["sas"]["sha256_membro_extraido"]:
        raise ValueError("Origem da partição privada divergente.")
    paths = [PRIVATE / folder / f"{part}.parquet" for folder in ("features", "outcomes")]
    if [prep.data.sha256_file(p) for p in paths] != meta["hashes"]:
        raise ValueError("Integridade da partição privada divergente.")
    return True

@lru_cache(maxsize=1)
def models():
    import stage08 as stage
    from stage08_colab import read_verified_zip
    verify_partition("TRAIN")
    path = package()
    if path is None:
        raise FileNotFoundError("Pacote privado 08.01 ausente.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INVENTORY["08_01_final_training"]["sha256"]:
        raise ValueError("Use o pacote 08.01 completo registrado no inventário.")
    report, members = read_verified_zip(io.BytesIO(data))
    runtime = report["dependencies"]["_runtime_audit"]
    for library in ("scikit-learn", "numpy", "scipy", "pandas", "joblib"):
        if version(library) != runtime["loaded_in_memory"][library]:
            raise ValueError(f"Versão incompatível de {library}. Instale app/requirements.txt.")
    result = {}
    refs = {}
    for name in CORE + EXTRAS:
        slim = joblib.load(io.BytesIO(members[f"trained_models/{name}__full_202603.joblib"]))
        meta = dict(train_summary=report["models"][name]["full_202603"], library_versions=runtime)
        if not stage.inspect_checkpoint_compatibility(slim, meta)[0]:
            raise ValueError(f"Estimador incompatível: {name}")
        hydrated = stage.hydrate_trained_artifact({**slim, **refs}, PRIVATE, "full", 202603)
        result[name] = hydrated
        refs = {k: hydrated[k] for k in ("train_num_ref", "train_q4_hist")}
    return result

@lru_cache(maxsize=1)
def categories():
    import stage04 as prep
    verify_partition("TRAIN")
    x = prep.select_rows(PRIVATE, "TRAIN", columns=prep.CAT)
    return {k: sorted(x[k].dropna().unique().tolist()) for k in prep.CAT}

def example():
    return {**{k: v for k, (_, v) in FIELDS.items()}, **{k: v[0] for k,v in categories().items()}}

def estimate(values, part, quarter, names):
    import stage08 as stage
    prep = stage.prep
    if set(values) != set(prep.FEATURES) or not all(np.isfinite(values[k]) for k in prep.NUM):
        raise ValueError("Verifique os atributos de originação.")
    for k in prep.NUM:
        if values[k] in prep.data.SPECIAL_SENTINELS.get(k, ()):
            raise ValueError(f"{k}: use um valor observado em vez do código reservado para ausência.")
    for k, options in categories().items():
        if values[k] not in options:
            raise ValueError(f"Categoria fora do esquema de TRAIN: {k}")
    x = prep.check_features(pd.DataFrame([values], columns=prep.FEATURES))
    bank = models()
    source = prep.history_source(part, quarter)
    hist = None
    if source:
        if source == ("TRAIN", "2016Q4"):
            hist = bank[CORE[0]]["train_q4_hist"]
        else:
            verify_partition(source[0])
            hist = prep.select_rows(PRIVATE, source[0], [source[1]])
        if hist.empty:
            raise ValueError("Histórico temporal vazio.")
    rows = []
    for name in names:
        trained = bank[name]
        raw, _ = stage.score_fitted_estimator(trained["final_est"], x, hist)
        calibrated = trained["sigmoid"].predict_proba(stage.base.logits(raw))[:, 1]
        rows.append((name, float(raw[0]), float(calibrated[0])))
    return pd.DataFrame(rows, columns=["Modelo", "Original", "Calibrada"])
