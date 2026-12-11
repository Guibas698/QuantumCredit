"""Serviço de inferência privada sob demanda e diagnóstico passo a passo do pipeline científico."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import pandas as pd
from packaging.version import Version

from config import (
    CATEGORICAL_SPECS,
    CORE,
    INVENTORY,
    MODEL_META,
    NUMERIC_SPECS,
    PRIVATE,
    model_label,
)
from services.artifacts import ArtifactIntegrityError, discover_artifacts, read_verified_stage08_zip
from services.results import adaptive_effective_moments, table


def check_runtime_compatibility(expected_runtime: dict[str, str] | None = None) -> tuple[bool, str, bool]:
    """Verifica compatibilidade de ABI para desserialização segura dos estimadores scikit-learn 1.6.1.

    Retorna `(abi_ok, mensagem, is_version_conflict)`.
    """
    try:
        sk_ver = version("scikit-learn")
    except PackageNotFoundError:
        return (
            False,
            "Runtime essencial ativo (scikit-learn/joblib não instalados). Execute setup.bat para habilitar inferência privada.",
            False,
        )

    req_sk = (expected_runtime or {}).get("scikit-learn", "1.6.1")
    if sk_ver != req_sk:
        return (
            False,
            f"Versão de scikit-learn ({sk_ver}) incompatível com os estimadores serializados ({req_sk}). "
            f"Execute setup.bat para alinhar scikit-learn=={req_sk}.",
            True,
        )

    for pkg, min_major in (("numpy", 2), ("pandas", 2), ("scipy", 1), ("joblib", 1)):
        try:
            v = Version(version(pkg))
            if v.major != min_major:
                return False, f"Versão principal incompatível de {pkg} ({v}); esperado {min_major}.x.", True
        except PackageNotFoundError:
            return False, f"Dependência científica opcional ausente ({pkg}). Execute setup.bat para instalar.", False
    return True, f"scikit-learn {sk_ver} · ABI verificada", False


def runtime_status() -> dict[str, Any]:
    """Retorna diagnóstico leve de prontidão sem carregar estimadores na inicialização."""
    disc = discover_artifacts()
    abi_ok, abi_msg, is_conflict = check_runtime_compatibility()

    if disc.public_only_forced:
        return {
            "mode": "public",
            "ready": False,
            "badge": "Modo Público · Dados Agregados",
            "detail": "Execução configurada com QC_PUBLIC_ONLY=1. Módulos analíticos ativos.",
            "discovery": disc,
            "abi_ok": abi_ok,
            "abi_msg": abi_msg,
        }

    if not disc.manifest_key_ok:
        return {
            "mode": "error",
            "ready": False,
            "badge": "Erro de Manifesto",
            "detail": disc.manifest_error,
            "discovery": disc,
            "abi_ok": abi_ok,
            "abi_msg": abi_msg,
        }

    if disc.private_zip_error:
        return {
            "mode": "error",
            "ready": False,
            "badge": "Bloqueio de Integridade",
            "detail": disc.private_zip_error,
            "discovery": disc,
            "abi_ok": abi_ok,
            "abi_msg": abi_msg,
        }

    if disc.private_zip_path is None or not disc.private_zip_verified:
        return {
            "mode": "public",
            "ready": False,
            "badge": "Modo Público · Dados Agregados",
            "detail": "Pacote privado 08.01 não localizado. Resultados homologados e laboratório quântico disponíveis.",
            "discovery": disc,
            "abi_ok": abi_ok,
            "abi_msg": abi_msg,
        }

    if not abi_ok:
        if is_conflict:
            return {
                "mode": "error",
                "ready": False,
                "badge": "Dependência Incompatível",
                "detail": abi_msg,
                "discovery": disc,
                "abi_ok": abi_ok,
                "abi_msg": abi_msg,
            }
        return {
            "mode": "public",
            "ready": False,
            "badge": "Modo Público · Pacote Essencial",
            "detail": abi_msg,
            "discovery": disc,
            "abi_ok": abi_ok,
            "abi_msg": abi_msg,
        }

    hist_mode = (
        "Partições stage08_private verificadas"
        if "TRAIN" in disc.raw_partitions_available
        else "Momentos agregados verificados (08.04/08.06 · equivalência exata)"
    )
    return {
        "mode": "full",
        "ready": True,
        "badge": "Modo Completo · Inferência Ativa",
        "detail": f"Pacote 08.01 verificado por SHA-256. Adaptação causal via {hist_mode.lower()}.",
        "discovery": disc,
        "abi_ok": abi_ok,
        "abi_msg": abi_msg,
        "history_mechanism": hist_mode,
    }


@lru_cache(maxsize=1)
def _verified_training_archive() -> tuple[dict[str, Any], dict[str, bytes]]:
    """Valida SHA-256 externo e manifesto interno SHA-256 do pacote 08.01 uma única vez sob demanda."""
    disc = discover_artifacts()
    if disc.public_only_forced or disc.private_zip_path is None:
        raise FileNotFoundError("Pacote privado QuantumCredit_08_01_final_training.zip indisponível.")
    if disc.private_zip_error:
        raise ArtifactIntegrityError(disc.private_zip_error)

    raw_bytes = disc.private_zip_path.read_bytes()
    expected_sha = INVENTORY["08_01_final_training"]["sha256"]
    if hashlib.sha256(raw_bytes).hexdigest() != expected_sha:
        raise ArtifactIntegrityError("Assinatura SHA-256 do pacote 08.01 divergente durante leitura.")

    report, members = read_verified_stage08_zip(raw_bytes)
    runtime_loaded = report["dependencies"]["_runtime_audit"]["loaded_in_memory"]
    abi_ok, abi_msg, _ = check_runtime_compatibility(runtime_loaded)
    if not abi_ok:
        raise ValueError(abi_msg)
    return report, members


def available_full_models() -> list[str]:
    """Lista os estimadores full__seed202603 efetivamente contidos no pacote 08.01."""
    _, members = _verified_training_archive()
    suffix = "__full_202603.joblib"
    found = [
        k.split("/", 1)[1][: -len(suffix)]
        for k in members
        if k.startswith("trained_models/") and k.endswith(suffix)
    ]
    return sorted(found)


@lru_cache(maxsize=20)
def load_single_model(model_name: str) -> dict[str, Any]:
    """Carrega e audita sob demanda um único estimador serializado (full, seed=202603)."""
    import joblib
    import stage08 as stage

    stage.verify()
    report, members = _verified_training_archive()
    member_key = f"trained_models/{model_name}__full_202603.joblib"
    if member_key not in members:
        raise KeyError(f"Estimador {model_name} (full · seed 202603) não encontrado no pacote 08.01.")

    slim = joblib.load(io.BytesIO(members[member_key]))
    stage.assert_no_private_rows(slim)
    runtime = report["dependencies"]["_runtime_audit"]
    summary = report["models"][model_name]["full_202603"]
    compatible, reason = stage.inspect_checkpoint_compatibility(
        slim,
        {"train_summary": summary, "library_versions": runtime},
    )
    if not compatible:
        raise ArtifactIntegrityError(f"Checkpoint incompatível para {model_name}: {reason}")
    slim = dict(slim)
    slim["final_est"] = stage._restore_qmap_closures(slim["final_est"])
    return slim


@lru_cache(maxsize=1)
def schema_metadata() -> dict[str, Any]:
    """Extrai medianas e categorias exatas de TRAIN diretamente do ColumnTransformer ajustado."""
    m1 = load_single_model("controlled_M1")
    prep_ct = m1["final_est"]["pipe"].named_steps["prep"]
    num_pipe = prep_ct.named_transformers_["num"]
    num_cols = list(prep_ct.transformers_[0][2])
    medians = dict(zip(num_cols, [float(v) for v in num_pipe.steps[0][1].statistics_]))
    scaler = num_pipe.steps[1][1]
    means = dict(zip(num_cols, [float(v) for v in scaler.mean_]))
    scales = dict(zip(num_cols, [float(v) for v in scaler.scale_]))

    cat_pipe = prep_ct.named_transformers_["cat"]
    cat_cols = list(prep_ct.transformers_[1][2])
    ohe = cat_pipe.steps[-1][1]
    categories = {
        col: [str(v) for v in cats if str(v) != "__MISSING__"]
        for col, cats in zip(cat_cols, ohe.categories_)
    }
    return {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "medians": medians,
        "means": means,
        "scales": scales,
        "categories": categories,
    }


@lru_cache(maxsize=4)
def _verify_raw_partition_if_present(part: str) -> bool:
    import stage04 as prep

    meta_file = PRIVATE / f"{part}.json"
    feat_file = PRIVATE / "features" / f"{part}.parquet"
    out_file = PRIVATE / "outcomes" / f"{part}.parquet"
    if not (meta_file.is_file() and feat_file.is_file() and out_file.is_file()):
        return False
    meta = prep.read_json(meta_file)
    if meta["stamp"][0] != prep.AUDIT[part]["sas"]["sha256_membro_extraido"]:
        raise ArtifactIntegrityError(f"Assinatura SAS divergente na partição local {part}.")
    if [prep.data.sha256_file(feat_file), prep.data.sha256_file(out_file)] != meta["hashes"]:
        raise ArtifactIntegrityError(f"Hashes Parquet divergentes na partição local {part}.")
    return True


def _apply_verified_aggregate_moments(
    est: dict[str, Any],
    model_name: str,
    part: str,
    quarter: str,
) -> dict[str, Any]:
    """Aplica os momentos causais efetivos homologados (08.04/08.06) preservando equivalência numérica exata."""
    import stage03
    import stage04 as prep

    if est.get("kind") != "frozen":
        return est
    spec = est["spec"]
    if spec["mode"] not in prep.frozen.NONSTATIC_HISTORY_MODES:
        return est

    source = prep.history_source(part, quarter)
    if source is None:
        # OOS 2016: sem histórico anterior elegível; ref_mu_ e ref_sigma_ já são mu0_ e sigma0_ de TRAIN.
        return est

    pq_key = f"{part}_{quarter}"
    moments_bank = adaptive_effective_moments()
    eff = moments_bank.get((model_name, pq_key))
    if eff is None:
        raise KeyError(
            f"Momentos causais agregados não encontrados para {model_name} em {pq_key}."
        )

    cloned_est = dict(est)
    active_pipe = deepcopy(est["pipe"])
    for sub in prep.frozen._iter_estimators(active_pipe):
        if (
            isinstance(sub, prep.frozen.AdaptiveLinearStandardizer)
            and sub.mode in prep.frozen.NONSTATIC_HISTORY_MODES
            and "linear" in eff
        ):
            mu_eff, sig_eff = eff["linear"]
            sub.mode = "causal_full"
            sub.ref_mu_ = np.asarray(mu_eff, dtype=np.float64)
            sub.ref_sigma_ = np.asarray(sig_eff, dtype=np.float64)
            sub.history_updated_ = True
        elif (
            isinstance(sub, stage03.AdaptiveAngularEncoder)
            and sub.mode in prep.frozen.NONSTATIC_HISTORY_MODES
            and "angular" in eff
        ):
            mu_eff, sig_eff = eff["angular"]
            sub.mode = "causal_full"
            sub.ref_mu_ = np.asarray(mu_eff, dtype=np.float64)
            sub.ref_sigma_ = np.asarray(sig_eff, dtype=np.float64)
            sub.history_updated_ = True

    cloned_est["pipe"] = active_pipe
    cloned_est["spec"] = {**spec, "mode": "static"}
    return cloned_est


def _extract_pipeline_xray(
    x_df: pd.DataFrame,
    part: str,
    quarter: str,
) -> dict[str, Any]:
    """Extrai os vetores intermediários reais de controlled_M3 (estático) e controlled_M4 (adaptativo)."""
    import stage03
    import stage04 as prep

    meta = schema_metadata()
    m3 = load_single_model("controlled_M3")["final_est"]
    m4_raw = load_single_model("controlled_M4")["final_est"]
    m4_ready = _apply_verified_aggregate_moments(m4_raw, "controlled_M4", part, quarter)

    pipe_static = m3["pipe"]
    pipe_adapt = m4_ready["pipe"]

    prep_vec = pipe_static.named_steps["prep"].transform(x_df)[0]
    n_num = len(meta["num_cols"])
    z_scores = dict(zip(meta["num_cols"], [float(v) for v in prep_vec[:n_num]]))

    def trace_quantum_branch(pipe_obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arr = pipe_obj.named_steps["prep"].transform(x_df)
        union = pipe_obj.named_steps["union"]
        lin_vec = union.transformer_list[0][1].transform(arr)[0]
        q_pipe = union.transformer_list[1][1]
        ang_enc = q_pipe.named_steps["ang"]
        q_map = q_pipe.named_steps["map"]
        pca_vec = ang_enc.pca_.transform(arr) if hasattr(ang_enc, "pca_") else arr[:, :6]
        theta_vec = ang_enc.transform(arr)
        obs_vec = q_map.transform(theta_vec)
        return lin_vec[:n_num], pca_vec[0], theta_vec[0], obs_vec[0]

    lin_s, pca_s, theta_s, obs_s = trace_quantum_branch(pipe_static)
    lin_a, _, theta_a, obs_a = trace_quantum_branch(pipe_adapt)

    n_q = len(theta_s)
    obs_labels = [f"⟨Z{i}⟩" for i in range(n_q)] + [f"⟨Z{i}Z{i+1}⟩" for i in range(n_q - 1)]

    return {
        "num_cols": meta["num_cols"],
        "z_scores_train": z_scores,
        "linear_static": [float(v) for v in lin_s],
        "linear_adapted": [float(v) for v in lin_a],
        "pca_6d": [float(v) for v in pca_s],
        "theta_static": [float(v) for v in theta_s],
        "theta_adapted": [float(v) for v in theta_a],
        "saturated_count_static": int(np.sum(np.abs(theta_s) > 2.0)),
        "saturated_count_adapted": int(np.sum(np.abs(theta_a) > 2.0)),
        "obs_labels": obs_labels,
        "obs_static": [float(v) for v in obs_s],
        "obs_adapted": [float(v) for v in obs_a],
    }


def quarter_reference_prevalence(part: str, quarter: str) -> dict[str, float | int] | None:
    """Consulta a prevalência real observada naquele trimestre nas tabelas públicas da Etapa 08."""
    qt = table("metricas_trimestrais")
    pq = f"{part}_{quarter}"
    sub = qt[(qt["partition_quarter"] == pq) & (qt["model"] == "controlled_M1") & (qt["size"] == "full") & (qt["variant"] == "raw")]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return {
        "n": int(row["n"]),
        "positives": int(row["positives"]),
        "prevalence": float(row["prevalence"]),
    }


def simulate_contract(
    values: dict[str, Any],
    part: str,
    quarter: str,
    extra_models: list[str] | None = None,
) -> dict[str, Any]:
    """Executa inferência real nos modelos M1–M4 e controles selecionados para um contrato hipotético."""
    import stage08 as stage

    prep = stage.prep
    meta = schema_metadata()

    expected_cols = set(prep.FEATURES)
    if set(values.keys()) != expected_cols:
        missing = expected_cols - set(values.keys())
        raise ValueError(f"Atributos obrigatórios ausentes: {', '.join(sorted(missing))}")

    clean_row: dict[str, Any] = {}
    for k in prep.NUM:
        val = float(values[k])
        if not np.isfinite(val):
            raise ValueError(f"Valor numérico inválido em {NUMERIC_SPECS[k]['label']}.")
        if val in prep.data.SPECIAL_SENTINELS.get(k, ()):
            raise ValueError(
                f"{NUMERIC_SPECS[k]['label']}: o valor {val} é código sentinela reservado para ausência no Freddie Mac."
            )
        clean_row[k] = val

    for k in prep.CAT:
        cval = str(values[k])
        if cval not in meta["categories"][k]:
            raise ValueError(f"Categoria inválida para {CATEGORICAL_SPECS[k]['label']}: {cval!r}.")
        clean_row[k] = cval

    x_df = prep.check_features(pd.DataFrame([clean_row], columns=prep.FEATURES))
    source = prep.history_source(part, quarter)

    # Usa partição bruta stage08_private somente se existir localmente; caso contrário, momentos agregados verificados
    raw_hist: pd.DataFrame | None = None
    history_mode = "Momentos causais agregados verificados (08.04/08.06)"
    if source is not None and _verify_raw_partition_if_present(source[0]):
        raw_hist = prep.select_rows(PRIVATE, source[0], [source[1]])
        history_mode = f"Partição local stage08_private ({source[0]} · {source[1]})"

    requested = list(dict.fromkeys([*CORE, *(extra_models or [])]))
    rows: list[dict[str, Any]] = []
    skipped_warnings: list[str] = []

    for name in requested:
        is_core = name in CORE
        try:
            trained = load_single_model(name)
            est = trained["final_est"]
            if raw_hist is not None:
                raw_prob, timings = stage.score_fitted_estimator(est, x_df, raw_hist, with_diagnostics=False)
            else:
                hydrated_est = _apply_verified_aggregate_moments(est, name, part, quarter)
                raw_prob, timings = stage.score_fitted_estimator(hydrated_est, x_df, None, with_diagnostics=False)
            cal_prob = trained["sigmoid"].predict_proba(stage.base.logits(raw_prob))[:, 1]
            rows.append(
                {
                    "code": name,
                    "Modelo": model_label(name, short=True),
                    "Título completo": model_label(name, short=False),
                    "Regime": MODEL_META.get(name, {}).get("regime", "Experimental"),
                    "Família": MODEL_META.get(name, {}).get("family", "Complementar"),
                    "Original": float(raw_prob[0]),
                    "Calibrada": float(cal_prob[0]),
                    "Tempo (ms)": round(1000.0 * (timings["feature_extraction_seconds"] + timings["inference_seconds"]), 2),
                }
            )
        except Exception as exc:
            if is_core:
                raise
            skipped_warnings.append(f"{name}: controle indisponível ({exc})")

    df_res = pd.DataFrame(rows)
    base_raw = float(df_res.loc[df_res["code"] == "controlled_M1", "Original"].iloc[0])
    base_cal = float(df_res.loc[df_res["code"] == "controlled_M1", "Calibrada"].iloc[0])
    df_res["Δ vs M1 (p.p. · Original)"] = 100.0 * (df_res["Original"] - base_raw)
    df_res["Δ vs M1 (p.p. · Calibrada)"] = 100.0 * (df_res["Calibrada"] - base_cal)

    xray = _extract_pipeline_xray(x_df, part, quarter)
    q_ref = quarter_reference_prevalence(part, quarter)

    return {
        "predictions": df_res,
        "source": source,
        "history_mode": history_mode,
        "quarter_ref": q_ref,
        "xray": xray,
        "warnings": skipped_warnings,
    }
