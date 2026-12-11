"""Configuração centralizada e metadados de domínio do QuantumCredit — Credit Risk Lab."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

ARCHIVES = ROOT / "resultados_experimentos_colab" / "etapa_08"
INVENTORY = json.loads((ARCHIVES / "inventario.json").read_text(encoding="utf8"))
OPS = json.loads((ROOT / "configs" / "stage08_operations.json").read_text(encoding="utf8"))

KEY = "c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f"

ARTIFACTS_DIR = Path(os.getenv("QC_ARTIFACTS_DIR", str(ROOT / "artifacts" / "private")))
WORK = Path(os.getenv("QC_WORK_ROOT", str(ROOT / "artifacts")))
PRIVATE = WORK / "stage08_private"

CORE = ["controlled_M1", "controlled_M2", "controlled_M3", "controlled_M4"]
EXTRAS = [
    "controlled_R3s",
    "controlled_R4a",
    "controlled_R5a",
    "controlled_R7a",
    "M1",
    "M2",
    "M3",
    "M4",
    "R4a",
    "R5a",
]

MODEL_META: dict[str, dict[str, str]] = {
    "controlled_M1": {
        "short": "M1 · Clássico Estático",
        "title": "M1 — Clássico Estático (Controlado)",
        "family": "Fatorial controlado",
        "regime": "Estático",
        "desc": "Regressão logística L2 (C=0,1) sobre os 28 atributos clássicos pré-processados com parâmetros fixos de TRAIN 2016.",
    },
    "controlled_M2": {
        "short": "M2 · Clássico Adaptativo",
        "title": "M2 — Clássico Adaptativo Causal (Controlado)",
        "family": "Fatorial controlado",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Mesma arquitetura linear de M1 com recentragem e reescala causal suavizada nos 9 atributos numéricos contínuos.",
    },
    "controlled_M3": {
        "short": "M3 · Híbrido Estático",
        "title": "M3 — Híbrido Quântico-Clássico Estático (Controlado)",
        "family": "Fatorial controlado",
        "regime": "Estático",
        "desc": "Concatena o ramo clássico estático aos 11 observáveis Z/ZZ do circuito QFM_NC_2L (6 qubits, 30 portas) sem adaptação temporal.",
    },
    "controlled_M4": {
        "short": "M4 · Híbrido Adaptativo",
        "title": "M4 — Híbrido Quântico-Clássico Adaptativo (Controlado)",
        "family": "Fatorial controlado",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Adaptação causal suavizada aplicada simetricamente ao ramo linear clássico e à codificação angular quântica QFM_NC_2L.",
    },
    "controlled_R3s": {
        "short": "R3s · Quântico Isolado",
        "title": "R3s — Observáveis Quânticos Isolados (Controlado)",
        "family": "Controle quântico",
        "regime": "Estático",
        "desc": "Classificador alimentado exclusivamente pelos 11 observáveis Z/ZZ do circuito de 6 qubits, sem o ramo clássico direto.",
    },
    "controlled_R4s": {
        "short": "R4s · Controle RBF Estático",
        "title": "R4s — Controle Clássico RBF Iso-Dimensional (Estático)",
        "family": "Controle clássico",
        "regime": "Estático",
        "desc": "Substitui o circuito quântico por 11 Random Fourier Features (RBF) sobre os mesmos 6 ângulos projetados.",
    },
    "controlled_R4a": {
        "short": "R4a · Controle RBF Adaptativo",
        "title": "R4a — Controle Clássico RBF Iso-Dimensional (Adaptativo)",
        "family": "Controle clássico",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Controle RBF de 11 características submetido exatamente à mesma adaptação linear e angular de M4 (contraste C6).",
    },
    "controlled_R5s": {
        "short": "R5s · Polinomial Estático",
        "title": "R5s — Controle Polinomial Grau 2 Iso-Dimensional (Estático)",
        "family": "Controle clássico",
        "regime": "Estático",
        "desc": "Substitui o circuito quântico por 11 termos quadráticos e bilineares adjacentes dos mesmos 6 ângulos.",
    },
    "controlled_R5a": {
        "short": "R5a · Polinomial Adaptativo",
        "title": "R5a — Controle Polinomial Grau 2 Iso-Dimensional (Adaptativo)",
        "family": "Controle clássico",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Controle polinomial iso-dimensional com a mesma adaptação causal de M4 (contraste C7).",
    },
    "controlled_R6s": {
        "short": "R6s · Trigonométrico 1L Estático",
        "title": "R6s — Equivalente Trigonométrico Exato 1 Camada (Estático)",
        "family": "Controle analítico",
        "regime": "Estático",
        "desc": "Expressão analítica clássica exatamente equivalente ao circuito de 1 camada RY + CNOT.",
    },
    "controlled_R6a": {
        "short": "R6a · Trigonométrico 1L Adaptativo",
        "title": "R6a — Equivalente Trigonométrico Exato 1 Camada (Adaptativo)",
        "family": "Controle analítico",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Equivalente analítico de 1 camada com codificação angular adaptativa causal.",
    },
    "controlled_R7s": {
        "short": "R7s · Sem Emaranhamento Estático",
        "title": "R7s — Circuito Produto Sem Emaranhamento (Estático)",
        "family": "Controle quântico",
        "regime": "Estático",
        "desc": "Mesmas rotações RY, RZ e RX de 2 camadas sem portas CNOT.",
    },
    "controlled_R7a": {
        "short": "R7a · Sem Emaranhamento Adaptativo",
        "title": "R7a — Circuito Produto Sem Emaranhamento (Adaptativo)",
        "family": "Controle quântico",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Circuito de 6 qubits sem portas CNOT com adaptação causal (contraste C8 de efeito do emaranhamento).",
    },
    "controlled_R2": {
        "short": "R2 · PCA 6D Isolado",
        "title": "R2 — Projeção Linear PCA 6D Isolada (Controlado)",
        "family": "Controle clássico",
        "regime": "Estático",
        "desc": "Utiliza apenas as 6 componentes principais lineares antes da codificação angular.",
    },
    "M1": {
        "short": "M1 (Otimizado)",
        "title": "M1 — Clássico Estático (Hiperparâmetros Otimizados)",
        "family": "Fatorial complementar",
        "regime": "Estático",
        "desc": "Variante complementar com regularização selecionada em validação interna de TRAIN.",
    },
    "M2": {
        "short": "M2 (Otimizado)",
        "title": "M2 — Clássico Adaptativo (Hiperparâmetros Otimizados)",
        "family": "Fatorial complementar",
        "regime": "Adaptativo causal",
        "desc": "Variante complementar clássica com α e regularização selecionados em TRAIN.",
    },
    "M3": {
        "short": "M3 (Otimizado)",
        "title": "M3 — Híbrido Estático (Hiperparâmetros Otimizados)",
        "family": "Fatorial complementar",
        "regime": "Estático",
        "desc": "Variante complementar híbrida estática com hiperparâmetros selecionados em TRAIN.",
    },
    "M4": {
        "short": "M4 (Otimizado)",
        "title": "M4 — Híbrido Adaptativo (Hiperparâmetros Otimizados)",
        "family": "Fatorial complementar",
        "regime": "Adaptativo causal",
        "desc": "Variante complementar híbrida adaptativa com hiperparâmetros selecionados em TRAIN.",
    },
    "R0": {
        "short": "R0 · Dummy Prior",
        "title": "R0 — Classificador Dummy (Prevalência de TRAIN)",
        "family": "Referência basal",
        "regime": "Estático",
        "desc": "Prediz constantemente a prevalência histórica observada em TRAIN 2016 (1,153%).",
    },
    "R1s": {
        "short": "R1s · XGBoost Estático",
        "title": "R1s — Gradient Boosting XGBoost (Estático)",
        "family": "Referência não linear",
        "regime": "Estático",
        "desc": "Árvores impulsionadas clássicas ajustadas sobre os atributos originais estáticos.",
    },
    "R1a": {
        "short": "R1a · XGBoost Adaptativo",
        "title": "R1a — Gradient Boosting XGBoost (Adaptativo)",
        "family": "Referência não linear",
        "regime": "Adaptativo causal",
        "desc": "XGBoost aplicado após padronização numérica adaptativa causal.",
    },
    "R4a": {
        "short": "R4a · RBF (Otimizado)",
        "title": "R4a — Controle RBF Adaptativo (Otimizado)",
        "family": "Controle complementar",
        "regime": "Adaptativo causal",
        "desc": "Controle RBF adaptativo sob seleção individual de hiperparâmetros.",
    },
    "R5a": {
        "short": "R5a · Polinomial (Otimizado)",
        "title": "R5a — Controle Polinomial Adaptativo (Otimizado)",
        "family": "Controle complementar",
        "regime": "Adaptativo causal",
        "desc": "Controle polinomial adaptativo sob seleção individual de hiperparâmetros.",
    },
    "M3_4q": {
        "short": "M3_4q · Híbrido 4 Qubits",
        "title": "M3_4q — Ablação Híbrida de 4 Qubits (7 Observáveis)",
        "family": "Ablação quântica",
        "regime": "Estático",
        "desc": "Reduz a largura do circuito QFM_NC_2L para 4 qubits (20 portas, 7 observáveis Z/ZZ).",
    },
    "M4_E0": {
        "short": "M4_E0 · Estático (α=0)",
        "title": "M4_E0 — Ablação Estática (Sem Recentragem)",
        "family": "Ablação temporal",
        "regime": "E0 · Estático",
        "desc": "Mantém momentos congelados de TRAIN (equivalente funcional a M3).",
    },
    "M4_E1": {
        "short": "M4_E1 · Recentragem Integral",
        "title": "M4_E1 — Ablação de Recentragem Causal Integral (α=1, sem clipping)",
        "family": "Ablação temporal",
        "regime": "E1 · Integral",
        "desc": "Substitui integralmente média e desvio pelo trimestre histórico elegível sem amortecimento.",
    },
    "M4_E3": {
        "short": "M4_E3 · Lote Transdutivo",
        "title": "M4_E3 — Sensibilidade Transdutiva no Lote Contemporâneo",
        "family": "Sensibilidade transdutiva",
        "regime": "E3 · Transdutivo",
        "desc": "Estima momentos no próprio lote avaliado (não prospectivo para contrato individual; análise separada).",
    },
    "M4lin": {
        "short": "M4lin · Adaptação Só Linear",
        "title": "M4lin — Ablação com Adaptação Apenas no Ramo Linear",
        "family": "Ablação de ramo",
        "regime": "Adaptativo parcial",
        "desc": "Adapta somente os 9 atributos lineares contínuos, mantendo ângulos quânticos estáticos.",
    },
    "M4ang": {
        "short": "M4ang · Adaptação Só Angular",
        "title": "M4ang — Ablação com Adaptação Apenas na Codificação Angular",
        "family": "Ablação de ramo",
        "regime": "Adaptativo parcial",
        "desc": "Mantém o ramo clássico estático e adapta somente os 6 ângulos de entrada do circuito QFM_NC_2L.",
    },
    "M2_E0": {
        "short": "M2_E0 · Clássico Estático (α=0)",
        "title": "M2_E0 — Ablação Clássica Estática (Sem Recentragem)",
        "family": "Ablação temporal",
        "regime": "E0 · Estático",
        "desc": "Mantém momentos congelados de TRAIN no ramo linear clássico (equivalente funcional a M1).",
    },
    "M2_E1": {
        "short": "M2_E1 · Clássico Recentragem Integral",
        "title": "M2_E1 — Ablação Clássica de Recentragem Causal Integral (α=1)",
        "family": "Ablação temporal",
        "regime": "E1 · Integral",
        "desc": "Substitui integralmente média e desvio do ramo clássico pelo trimestre histórico elegível.",
    },
    "M2_E3": {
        "short": "M2_E3 · Clássico Lote Transdutivo",
        "title": "M2_E3 — Sensibilidade Clássica Transdutiva no Lote Contemporâneo",
        "family": "Sensibilidade transdutiva",
        "regime": "E3 · Transdutivo",
        "desc": "Estima momentos do ramo linear no próprio lote avaliado (análise separada).",
    },
    "M1_enriched": {
        "short": "M1_enriched · Reamostrado + Elkan",
        "title": "M1_enriched — Clássico com Subamostragem Enriquecida e Correção Bayes/Elkan",
        "family": "Ablação de amostragem",
        "regime": "Estático",
        "desc": "Treinado em subamostra balanceada com correção analítica de prior para a prevalência natural.",
    },
    "controlled_R3a": {
        "short": "R3a · Quântico Isolado Adaptativo",
        "title": "R3a — Observáveis Quânticos Isolados Adaptativos (Controlado)",
        "family": "Controle quântico",
        "regime": "Adaptativo causal (α=0,5)",
        "desc": "Classificador alimentado apenas pelos 11 observáveis Z/ZZ com codificação angular adaptativa.",
    },
    "R2": {
        "short": "R2 · PCA 6D (Otimizado)",
        "title": "R2 — Projeção Linear PCA 6D Isolada (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Projeção PCA de 6 componentes sob seleção individual de regularização.",
    },
    "R3s": {
        "short": "R3s · Quântico Isolado (Otimizado)",
        "title": "R3s — Observáveis Quânticos Isolados Estático (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Circuito QFM_NC_2L isolado sob seleção individual de hiperparâmetros.",
    },
    "R3a": {
        "short": "R3a · Quântico Isolado Adapt. (Otimizado)",
        "title": "R3a — Observáveis Quânticos Isolados Adaptativo (Otimizado)",
        "family": "Controle complementar",
        "regime": "Adaptativo causal",
        "desc": "Circuito QFM_NC_2L isolado adaptativo sob seleção individual de hiperparâmetros.",
    },
    "R4s": {
        "short": "R4s · RBF Estático (Otimizado)",
        "title": "R4s — Controle RBF Estático (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Controle RBF estático sob seleção individual de hiperparâmetros.",
    },
    "R5s": {
        "short": "R5s · Polinomial Estático (Otimizado)",
        "title": "R5s — Controle Polinomial Estático (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Controle polinomial grau 2 estático sob seleção individual de hiperparâmetros.",
    },
    "R6s": {
        "short": "R6s · Trig. 1L Estático (Otimizado)",
        "title": "R6s — Equivalente Trigonométrico 1L Estático (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Equivalente analítico 1L estático sob seleção individual de hiperparâmetros.",
    },
    "R6a": {
        "short": "R6a · Trig. 1L Adaptativo (Otimizado)",
        "title": "R6a — Equivalente Trigonométrico 1L Adaptativo (Otimizado)",
        "family": "Controle complementar",
        "regime": "Adaptativo causal",
        "desc": "Equivalente analítico 1L adaptativo sob seleção individual de hiperparâmetros.",
    },
    "R7s": {
        "short": "R7s · Sem Emaranhamento Est. (Otimizado)",
        "title": "R7s — Circuito Produto Sem Emaranhamento Estático (Otimizado)",
        "family": "Controle complementar",
        "regime": "Estático",
        "desc": "Circuito sem CNOT estático sob seleção individual de hiperparâmetros.",
    },
    "R7a": {
        "short": "R7a · Sem Emaranhamento Adapt. (Otimizado)",
        "title": "R7a — Circuito Produto Sem Emaranhamento Adaptativo (Otimizado)",
        "family": "Controle complementar",
        "regime": "Adaptativo causal",
        "desc": "Circuito sem CNOT adaptativo sob seleção individual de hiperparâmetros.",
    },
}

EXPLORATORY_075_LABELS: dict[str, tuple[str, str]] = {
    "explore_04_classic": ("07.5 · LogReg Clássico (04/classic)", "07.5 [Candidato 04/classic] — Regressão Logística Otimizada"),
    "explore_04_hybrid": ("07.5 · LogReg Híbrido (04/hybrid)", "07.5 [Controle Lock 04] — Regressão Logística Híbrida Pareada"),
    "explore_04_trig": ("07.5 · LogReg Trigonométrico (04/trig)", "07.5 [Controle Lock 04] — Regressão Logística Trigonométrica"),
    "explore_05_original": ("07.5 · XGBoost Base (05/original)", "07.5 [Candidato 05/original] — XGBoost Clássico Otimizado"),
    "explore_05_matched_derived": ("07.5 · XGBoost Derivadas (05/derived)", "07.5 [Controle Lock 05] — XGBoost com Features Financeiras Derivadas"),
    "explore_05_matched_hybrid": ("07.5 · XGBoost Híbrido (05/hybrid)", "07.5 [Controle Lock 05] — XGBoost Híbrido Pareado"),
    "explore_05_matched_trig": ("07.5 · XGBoost Trig. (05/trig)", "07.5 [Controle Lock 05] — XGBoost com Controle Trigonométrico"),
    "explore_06_hybrid": ("07.5 · CatBoost Híbrido (06/hybrid)", "07.5 [Candidato 06/hybrid] — CatBoost Híbrido Selecionado"),
    "explore_06_classic": ("07.5 · CatBoost Clássico (06/classic)", "07.5 [Controle Lock 06] — CatBoost Clássico Melhor da Grade"),
    "explore_06_matched_hybrid": ("07.5 · CatBoost Híbrido Pareado", "07.5 [Controle Lock 06] — CatBoost Híbrido Pareado"),
    "explore_06_classic_same_hp": ("07.5 · CatBoost Clássico Mesmos HPs", "07.5 [Controle Lock 06] — CatBoost Clássico com Mesmos Hiperparâmetros"),
    "explore_07_hybrid": ("07.5 · LightGBM Híbrido (07/hybrid)", "07.5 [Candidato 07/hybrid] — LightGBM Híbrido Selecionado"),
    "explore_07_classic": ("07.5 · LightGBM Clássico (07/classic)", "07.5 [Controle Lock 07] — LightGBM Clássico Melhor da Grade"),
    "explore_07_matched_hybrid": ("07.5 · LightGBM Híbrido Pareado", "07.5 [Controle Lock 07] — LightGBM Híbrido Pareado"),
    "explore_07_classic_same_hp": ("07.5 · LightGBM Clássico Mesmos HPs", "07.5 [Controle Lock 07] — LightGBM Clássico com Mesmos Hiperparâmetros"),
}


def model_label(name: str, short: bool = False) -> str:
    meta = MODEL_META.get(name)
    if meta:
        return meta["short"] if short else meta["title"]
    exp_meta = EXPLORATORY_075_LABELS.get(name)
    if exp_meta:
        return exp_meta[0] if short else exp_meta[1]
    if name.startswith(("exp075_", "explore_")):
        return name.replace("exp075_", "07.5 · ").replace("explore_", "07.5 · ")
    return name


COHORT_LABELS: dict[str, str] = {
    "OOT_2018Q2_Q4_confirmatory": "OOT 2018Q2–Q4 · Confirmatória Principal (321.083 contratos)",
    "OOS_2016Q1_Q4_retrospective": "OOS 2016Q1–Q4 · Retrospectiva Contemporânea (263.513 contratos)",
    "OOT_2018Q1_zero_lag_sensitivity": "OOT 2018Q1 · Sensibilidade Defasagem Zero (99.054 contratos)",
    "OOT_2018_all": "OOT 2018Q1–Q4 · Safra 2018 Completa (420.137 contratos)",
    "OOU_2019_all": "OOU 2019Q1–Q4 · Mudança Severa de Regime (526.521 contratos)",
    "OOU_2019Q3_Q4_late_regime": "OOU 2019Q3–Q4 · Regime Tardio Elegível à Atualização 08.08 (324.495 contratos)",
}

METRICS: dict[str, str] = {
    "AP": "Average Precision (AP)",
    "ap_lift_over_prevalence": "AP / Prevalência (Lift)",
    "Brier": "Brier Score (↓ melhor)",
    "roc_auc": "ROC-AUC",
    "log_loss": "Log Loss (↓ melhor)",
    "brier_skill_score_vs_cohort_climatology": "BSS vs. Climatologia da Coorte",
    "brier_skill_score_vs_historical_prior": "BSS vs. Prior Histórico de TRAIN",
    "calibration_slope": "Calibration Slope",
    "calibration_in_the_large_intercept": "Calibration Intercept (In-the-Large)",
}

CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "single_borrower": {
        "single": "Um único mutuário (single)",
        "multiple": "Dois ou mais co-mutuários (multiple)",
    },
    "loan_purpose": {
        "purc": "Aquisição de imóvel residencial (purc)",
        "noca": "Refinanciamento sem troco / Rate-Term (noca)",
        "cash": "Refinanciamento com extração de caixa / Cash-Out (cash)",
    },
    "first_time_homebuyer": {
        "homeowner_no": "Mutuário recorrente / Não é 1º imóvel (homeowner_no)",
        "homeowner": "Comprador do primeiro imóvel (homeowner)",
    },
    "occupancy_status": {
        "prim": "Residência principal (prim)",
        "seco": "Segunda residência / veraneio (seco)",
        "inve": "Imóvel para investimento / locação (inve)",
    },
    "origination_channel": {
        "reta": "Varejo direto / Retail (reta)",
        "corr": "Correspondente hipotecário / Correspondent (corr)",
        "brok": "Corretor independente / Broker (brok)",
    },
    "property_type": {
        "sing": "Residência unifamiliar padrão (sing)",
        "pud": "Condomínio horizontal planejado / PUD (pud)",
        "cond": "Apartamento em condomínio vertical (cond)",
        "manu": "Habitação pré-fabricada / Manufactured (manu)",
        "coop": "Cooperativa habitacional / Co-op (coop)",
    },
}

NUMERIC_SPECS: dict[str, dict[str, float | int | str]] = {
    "credit_score": {
        "label": "Credit Score na concessão (pontos)",
        "default": 699,
        "min": 300,
        "max": 850,
        "step": 1,
        "help": "Pontuação de crédito FICO registrada na originação (mediana TRAIN 2016: 699).",
        "group": "financial",
    },
    "debt_to_income": {
        "label": "Comprometimento de renda · DTI (%)",
        "default": 37.0,
        "min": 1.0,
        "max": 65.0,
        "step": 0.5,
        "help": "Razão entre obrigações mensais de dívida e renda bruta mensal (mediana TRAIN 2016: 37,0%).",
        "group": "financial",
    },
    "original_amount": {
        "label": "Valor original financiado · UPB (USD)",
        "default": 204000.0,
        "min": 10000.0,
        "max": 1500000.0,
        "step": 5000.0,
        "help": "Saldo devedor principal contratado na data de concessão (mediana TRAIN 2016: USD 204.000).",
        "group": "loan",
    },
    "oeir": {
        "label": "Taxa de juros nominal original (% a.a.)",
        "default": 3.875,
        "min": 1.0,
        "max": 12.0,
        "step": 0.125,
        "help": "Taxa anual contratual original da hipoteca (mediana TRAIN 2016: 3,875% a.a.).",
        "group": "loan",
    },
    "loan_term": {
        "label": "Prazo contratual de amortização (meses)",
        "default": 360,
        "min": 60,
        "max": 480,
        "step": 12,
        "help": "Prazo total do contrato em meses (padrão hipotecário de 30 anos = 360 meses).",
        "group": "loan",
    },
    "oloan_to_value": {
        "label": "Loan-to-Value original · LTV (%)",
        "default": 79.0,
        "min": 5.0,
        "max": 105.0,
        "step": 1.0,
        "help": "Razão entre o financiamento principal e o valor avaliado do imóvel (mediana TRAIN 2016: 79%).",
        "group": "loan",
    },
    "cloan_to_value": {
        "label": "LTV combinado total · CLTV (%)",
        "default": 80.0,
        "min": 5.0,
        "max": 115.0,
        "step": 1.0,
        "help": "Razão combinada incluindo eventuais hipotecas secundárias sobre o imóvel (mediana TRAIN 2016: 80%).",
        "group": "loan",
    },
    "mortgage_insurance": {
        "label": "Cobertura de seguro hipotecário · MI (%)",
        "default": 0.0,
        "min": 0.0,
        "max": 50.0,
        "step": 1.0,
        "help": "Percentual de cobertura de seguro privado de crédito hipotecário (0% usual quando LTV ≤ 80%).",
        "group": "loan",
    },
    "number_of_units": {
        "label": "Unidades residenciais no imóvel",
        "default": 1,
        "min": 1,
        "max": 4,
        "step": 1,
        "help": "Quantidade de unidades habitacionais na propriedade financiada (1 a 4 unidades).",
        "group": "property",
    },
}

CATEGORICAL_SPECS: dict[str, dict[str, str]] = {
    "single_borrower": {
        "label": "Composição de mutuários",
        "default": "single",
        "help": "Indica se o contrato possui um único devedor ou co-mutuários solidários.",
        "group": "financial",
    },
    "first_time_homebuyer": {
        "label": "Histórico de aquisição imobiliária",
        "default": "homeowner_no",
        "help": "Classificação Freddie Mac de comprador do primeiro imóvel residencial.",
        "group": "financial",
    },
    "property_type": {
        "label": "Tipologia construtiva do imóvel",
        "default": "sing",
        "help": "Categoria física e jurídica da propriedade dada em garantia.",
        "group": "property",
    },
    "occupancy_status": {
        "label": "Finalidade de ocupação declarada",
        "default": "prim",
        "help": "Uso declarado do imóvel pelo mutuário no momento da concessão.",
        "group": "property",
    },
    "loan_purpose": {
        "label": "Finalidade da operação de crédito",
        "default": "purc",
        "help": "Enquadramento contratual de originação: compra ou modalidade de refinanciamento.",
        "group": "origination",
    },
    "origination_channel": {
        "label": "Canal institucional de originação",
        "default": "reta",
        "help": "Canal pelo qual a proposta hipotecária foi submetida e originada.",
        "group": "origination",
    },
}

SYNTHETIC_PRESETS: dict[str, dict[str, object]] = {
    "Mediana Histórica (Referência TRAIN 2016)": {
        "subtitle": "Contrato representativo central da safra de desenvolvimento de 2016.",
        "period": "OOT 2018Q3",
        "values": {
            "credit_score": 699,
            "debt_to_income": 37.0,
            "oloan_to_value": 79.0,
            "cloan_to_value": 80.0,
            "original_amount": 204000.0,
            "oeir": 3.875,
            "mortgage_insurance": 0.0,
            "loan_term": 360,
            "number_of_units": 1,
            "single_borrower": "single",
            "loan_purpose": "purc",
            "first_time_homebuyer": "homeowner_no",
            "occupancy_status": "prim",
            "origination_channel": "reta",
            "property_type": "sing",
        },
    },
    "Prime Conservador (Baixa Alavancagem)": {
        "subtitle": "Co-mutuários com FICO elevado, LTV de 68% e baixo comprometimento de renda.",
        "period": "OOT 2018Q3",
        "values": {
            "credit_score": 772,
            "debt_to_income": 25.0,
            "oloan_to_value": 68.0,
            "cloan_to_value": 68.0,
            "original_amount": 265000.0,
            "oeir": 3.625,
            "mortgage_insurance": 0.0,
            "loan_term": 360,
            "number_of_units": 1,
            "single_borrower": "multiple",
            "loan_purpose": "purc",
            "first_time_homebuyer": "homeowner_no",
            "occupancy_status": "prim",
            "origination_channel": "reta",
            "property_type": "sing",
        },
    },
    "Primeiro Imóvel Alavancado (LTV 95% + MI)": {
        "subtitle": "Aquisição de primeiro imóvel com LTV alto, DTI de 45% e cobertura de seguro hipotecário.",
        "period": "OOU 2019Q3",
        "values": {
            "credit_score": 648,
            "debt_to_income": 45.0,
            "oloan_to_value": 95.0,
            "cloan_to_value": 95.0,
            "original_amount": 185000.0,
            "oeir": 4.625,
            "mortgage_insurance": 30.0,
            "loan_term": 360,
            "number_of_units": 1,
            "single_borrower": "single",
            "loan_purpose": "purc",
            "first_time_homebuyer": "homeowner",
            "occupancy_status": "prim",
            "origination_channel": "corr",
            "property_type": "cond",
        },
    },
    "Refinanciamento Cash-Out Sob Estresse": {
        "subtitle": "Extração de liquidez em imóvel de investimento via broker, score pressionado e taxa elevada.",
        "period": "OOU 2019Q4",
        "values": {
            "credit_score": 620,
            "debt_to_income": 48.0,
            "oloan_to_value": 85.0,
            "cloan_to_value": 88.0,
            "original_amount": 280000.0,
            "oeir": 5.125,
            "mortgage_insurance": 12.0,
            "loan_term": 360,
            "number_of_units": 2,
            "single_borrower": "single",
            "loan_purpose": "cash",
            "first_time_homebuyer": "homeowner_no",
            "occupancy_status": "inve",
            "origination_channel": "brok",
            "property_type": "pud",
        },
    },
}
