"""Serviço de consulta aos resultados públicos homologados da Etapa 08 (com verificação SHA-256)."""
from __future__ import annotations

import io
import json
from functools import lru_cache
from typing import Any
from zipfile import ZipFile

import pandas as pd

from services.artifacts import public_archive_bytes


@lru_cache(maxsize=24)
def table(name: str) -> pd.DataFrame:
    """Carrega uma tabela consolidada do pacote QuantumCredit_08_consolidation.zip validado."""
    raw = public_archive_bytes("08_10_consolidation")
    with ZipFile(io.BytesIO(raw)) as zf:
        return pd.read_csv(zf.open(f"tabelas/{name}.csv"))


@lru_cache(maxsize=8)
def task_report(task_key: str) -> dict[str, Any]:
    """Carrega o report.json interno de um pacote público verificado da Etapa 08."""
    raw = public_archive_bytes(task_key)
    with ZipFile(io.BytesIO(raw)) as zf:
        return json.loads(zf.read("report.json"))


@lru_cache(maxsize=1)
def adaptive_effective_moments() -> dict[tuple[str, str], dict[str, list[list[float]]]]:
    """Extrai os momentos causais efetivos (mu_eff, sigma_eff) verificados em 08.04, 08.06 e 08.07.

    Permite hidratação local matematicamente exata (erro numérico 0.0 em float64) dos modelos
    adaptativos (full, seed=202603) sem armazenar dados individuais de contratos de TRAIN/OOT/OOU.
    """
    bank: dict[tuple[str, str], dict[str, list[list[float]]]] = {}
    for task_key in ("08_04_oot_adaptive", "08_06_oou_adaptive", "08_07_adaptation_ablation"):
        rep = task_report(task_key)
        for rec in rep.get("records", []):
            if str(rec.get("size")) != "full" or int(rec.get("seed", 0)) != 202603:
                continue
            model = str(rec.get("model", ""))
            for pq, qdata in rec.get("quarters", {}).items():
                eff = qdata.get("effective_moments")
                if eff:
                    bank[(model, pq)] = eff
    return bank


@lru_cache(maxsize=16)
def evaluation_curves(
    cohort: str,
    model: str,
    variant: str = "raw",
) -> dict[str, dict[str, list[float]]] | None:
    """Recupera curvas reais Precision-Recall e de Calibração dos pacotes públicos 08.02–08.06."""
    if cohort.startswith("OOS_"):
        tasks = ("08_02_oos_retrospective",)
    elif cohort.startswith("OOT_"):
        tasks = ("08_04_oot_adaptive", "08_03_oot_static")
    elif cohort.startswith("OOU_"):
        tasks = ("08_06_oou_adaptive", "08_05_oou_static")
    else:
        return None

    for tkey in tasks:
        rep = task_report(tkey)
        for rec in rep.get("records", []):
            if (
                rec.get("model") == model
                and str(rec.get("size")) == "full"
                and int(rec.get("seed", 0)) == 202603
            ):
                cdata = rec.get("cohorts", {}).get(cohort, {}).get(variant)
                if cdata and "pr" in cdata and "reliability" in cdata:
                    return {"pr": cdata["pr"], "reliability": cdata["reliability"]}
    return None


@lru_cache(maxsize=1)
def dataset_overview_metrics() -> dict[str, float | int]:
    """Resumo populacional consolidado das quatro partições FM12 Red."""
    qt = table("metricas_trimestrais")
    train = table("metricas_treino_oof")
    pop = qt.query("model == 'controlled_M1' and size == 'full' and variant == 'raw'").drop_duplicates(
        "partition_quarter"
    )
    tr = train.query("model == 'controlled_M1' and size == 'full' and seed == 202603").iloc[0]
    total_n = int(tr.n_train + pop.n.sum())
    total_pos = int(tr.positives_train + pop.positives.sum())
    return {
        "total_contracts": total_n,
        "total_defaults": total_pos,
        "overall_prevalence": total_pos / total_n,
        "train_n": int(tr.n_train),
        "train_pos": int(tr.positives_train),
        "train_prev": float(tr.positives_train / tr.n_train),
        "n_specs_trained": int(train.model.nunique()),
        "n_converged_runs": int(train["converged"].sum()),
    }


def research_questions_summary() -> list[dict[str, str]]:
    """Síntese fiel e homologada das 5 perguntas de pesquisa da Etapa 08 (incluindo correção de RQ2)."""
    return [
        {
            "code": "RQ1",
            "title": "A representação quântica QFM_NC_2L acrescenta informação preditiva?",
            "verdict": "Ganho residual em Brier · Sem superioridade em AP · Sem vantagem sobre controles clássicos",
            "tone": "warning",
            "body": (
                "Na coorte confirmatória OOT 2018Q2–Q4 (321.083 contratos, prevalência 1,38%), adicionar os 11 observáveis de "
                "QFM_NC_2L produziu redução estatisticamente significativa porém diminuta no Brier Score "
                "(C3 estático M3−M1: +0,0000150, p_Holm = 0,0080; C4 adaptativo M4−M2: +0,0000040, p_Holm = 0,0080), "
                "sem ganho significativo em Average Precision (C3: −0,000201; C4: −0,000004). Frente aos controles "
                "clássicos iso-dimensionais RBF (R4a, C6) e Polinomial (R5a, C7), M4 atingiu apenas não inferioridade "
                "em ambas as métricas, sem evidência de superioridade quântica."
            ),
        },
        {
            "code": "RQ2",
            "title": "Os modelos sofrem degradação temporal entre 2016, 2018 e 2019?",
            "verdict": "Degradação severa de calibração sob choque de prevalência (Ressalva documental homologada)",
            "tone": "negative",
            "body": (
                "A prevalência do evento sobe de 1,15% (TRAIN 2016) e 1,16% (OOS 2016) para 1,38% (OOT 2018Q2–Q4) e "
                "4,95% (OOU 2019, atingindo 6,60% em 2019Q4). O poder de ordenação reduz-se de AP/prevalência = 2,69× "
                "(OOS) para 2,44× (OOT) e 1,50× (OOU em M4), enquanto o Brier Score passa de 0,01141 (OOS) para 0,04813 "
                "(OOU). Embora o BSS contra o prior histórico de TRAIN (1,15%) permaneça positivo (+0,0104 em M1; "
                "+0,0073 em M4), o BSS relativo à climatologia contemporânea da própria coorte cai de +0,0082 (OOS) "
                "para −0,0199 (M1) e −0,0231 (M4) em OOU (negativo em 2019Q2: −0,0097; 2019Q3: −0,0379; 2019Q4: −0,0414), "
                "refletindo subestimação sistemática diante do salto de inadimplência."
            ),
        },
        {
            "code": "RQ3",
            "title": "A adaptação não supervisionada causal reduz a degradação temporal?",
            "verdict": "Sim em qualidade probabilística (Brier) · Não inferior em discriminação (AP)",
            "tone": "positive",
            "body": (
                "A adaptação causal suavizada (E2, α=0,5) utilizando apenas covariáveis de trimestres estritamente "
                "anteriores melhorou significativamente o Brier Score na coorte confirmatória OOT 2018Q2–Q4 tanto no ramo "
                "clássico (C1 M2−M1: +0,0000453, p_Holm = 0,0080) quanto no híbrido (C2 M4−M3: +0,0000343, "
                "p_Holm = 0,0080), preservando não inferioridade formal em Average Precision (C1: +0,000113, p_Holm = 0,126; "
                "C2: +0,000311, p_Holm = 0,060)."
            ),
        },
        {
            "code": "RQ4",
            "title": "A adaptação beneficia especialmente a representação quântica (interação positiva)?",
            "verdict": "Hipótese refutada · Contraste de interação C5 classificado como inferioridade",
            "tone": "negative",
            "body": (
                "O contraste fatorial de interação C5 = (M4−M3) − (M2−M1) resultou em +0,000198 em AP (não significativo, "
                "p_Holm = 0,208) e −0,0000112 em melhoria orientada de Brier (o ganho absoluto de Brier de M2 sobre M1 "
                "superou o de M4 sobre M3, ultrapassando a margem −δ_Brier = −0,00001083; p_Holm de não inferioridade = 0,654). "
                "Pela regra pré-registrada da Emenda v1.2, C5 recebeu classificação conjunta de inferioridade, e o "
                "critério conjunto de especificidade quântica (C2, C4, C5, C6, C7 e C8) não foi atingido."
            ),
        },
        {
            "code": "RQ5",
            "title": "Qual é o custo computacional da abordagem híbrida simulada?",
            "verdict": "Viável em 6 qubits (~5× a ~11× o custo clássico) · Barreira exponencial O(2ⁿ) acima de ~20 qubits",
            "tone": "info",
            "body": (
                "Em simulação clássica statevector vetorizada em CPU (TRAIN integral = 263.029 contratos, semente 202603), "
                "a extração final de características custou 14,86 s em controlled_M3 e 10,62 s em controlled_M4 contra "
                "1,27 s em controlled_M1, com tempo total OOF + calibração + ajuste final de 54,5 s (controlled_M4) e "
                "69,4 s (controlled_M3) vs. 10,5 s (controlled_M1) e 11,5 s (controlled_M2). A soma dos tempos dos "
                "pacotes modulares da Etapa 08 foi de 51.355,6 s no Google Colab, com pico máximo de memória RSS de 1.720,3 MiB."
            ),
        },
    ]
