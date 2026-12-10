"""Módulo 4 — Laboratório Quântico: Arquitetura QFM_NC_2L, Simulador de Observáveis e Ruído 08.12."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.design import (
    STRETCH_KW,
    callout,
    chart,
    circuit_diagram,
    data_table,
    kpi_grid,
    page_header,
    pipeline_strip,
    section_header,
)
from config import COHORT_LABELS, model_label
from services.results import table

ANGLE_PRESETS: dict[str, str] = {
    "Gradiente Padrão (0,25 a 1,50 rad)": "Excitação moderada na região linear da transformação arctan.",
    "Origem Neutra (θ = 0 rad)": "Estado basal após o deslocamento de simetria π/4 na porta RY.",
    "Regime Saturado (|θ| > 2,2 rad)": "Simula contratos nas caudas extremas de distribuição temporal.",
    "Alternância Assimétrica (+1,4 / -1,4 rad)": "Maximiza gradientes cruzados no acoplamento RZ de fio vizinho.",
}

CHANNEL_LABELS: dict[str, str] = {
    "depolarizing": "Ruído Despolarizante (Depolarizing Channel)",
    "phase_damping": "Amortecimento de Fase / Defasagem (Phase Damping)",
    "amplitude_damping": "Amortecimento de Amplitude / Relaxação T1 (Amplitude Damping)",
    "finite_shots": "Amostragem de Shots Finitos (Ruído Estatístico de Medição)",
}

NOISE_METRICS: dict[str, str] = {
    "pureza_media_tr_rho2": "Pureza Média do Estado Quântico Tr(ρ²)",
    "desvio_medio_observaveis_l2_vs_ideal": "Desvio Médio L2 dos Observáveis vs. Statevector Ideal",
    "variancia_media_observaveis": "Variância Média dos Observáveis",
    "AP_hibrido": "Average Precision (Modelo Híbrido sob Ruído)",
    "Brier_hibrido": "Brier Score (Modelo Híbrido sob Ruído · ↓ melhor)",
    "delta_AP_hibrido_menos_M2": "Diferença de AP vs. Clássico M2 na Mesma Amostra",
}


def _preset_angles(name: str, n: int) -> list[float]:
    if name.startswith("Origem"):
        return [0.0] * n
    if name.startswith("Regime"):
        return [round(2.35 * (1 if i % 2 == 0 else -1), 2) for i in range(n)]
    if name.startswith("Alternância"):
        return [round(1.40 * (1 if i % 2 == 0 else -1), 2) for i in range(n)]
    return [round(0.25 * (i + 1), 2) for i in range(n)]


def render() -> None:
    from services.quantum_sim import simulate_qfm_noncommuting

    page_header(
        kicker="Módulo 04 · Quantum Feature Map & Sensibilidade a Ruído",
        title="Laboratório Quântico (QFM_NC_2L)",
        subtitle=(
            "Inspeção arquitetural e simulação numérica em tempo real do circuito não comutativo de duas camadas "
            "com data re-uploading, emaranhamento em anel deslocado e observáveis Hermitianos locais e correlacionados."
        ),
        badges=[
            ("Simulação Clássica Exata em CPU · Sem Hardware Quântico Real", "warning"),
            ("6 Qubits · 30 Portas · 11 Observáveis (Z, ZZ)", "cyan"),
            ("Ablação 4 Qubits · 20 Portas · 7 Observáveis", ""),
        ],
    )

    pipeline_strip(
        [
            ("1. Origem", "28 Atributos Clássicos", "9 numéricos contínuos + 19 indicadores categóricos pré-concessão", False),
            ("2. Escala", "Pré-processamento", "Imputação por mediana + padronização ajustada apenas em TRAIN", False),
            ("3. Compressão", "Projeção PCA (nD)", "Redução linear ortogonal para n = 6 (principal) ou n = 4 (ablação)", False),
            ("4. Adaptação", "Codificação Angular", "θᵢ = 2·arctan((zᵢ − μₑ)/σₑ) com amortecimento causal α = 0,5", True),
            ("5. Circuito", "QFM_NC_2L", "RY(θᵢ+π/4) → Anel CNOT 1 → RZ(θᵢ₊₁) → RX(θᵢ) → Anel CNOT 2", True),
            ("6. Medição", "2n − 1 Observáveis", "6 expectativas ⟨Zᵢ⟩ + 5 correlações ⟨ZᵢZᵢ₊₁⟩ ∈ [−1, 1]", True),
            ("7. Fusão", "Classificador Híbrido", "Regressão logística L2 sobre ramo clássico ⊕ observáveis quânticos", False),
        ]
    )

    tab_sim, tab_comp, tab_noise = st.tabs(
        [
            "1. Circuito QFM_NC_2L & Simulador Ao Vivo",
            "2. Comparação 4 vs. 6 Qubits e Controles Iso-Dimensionais",
            "3. Sensibilidade a Ruído Quântico e Shots Finitos (08.12)",
        ]
    )

    with tab_sim:
        c_cfg1, c_cfg2, c_cfg3 = st.columns([1.2, 1.05, 1.45])
        n_qubits = int(
            c_cfg1.radio(
                "Largura do registrador",
                [6, 4],
                format_func=lambda q: f"{q} qubits ({'Principal' if q == 6 else 'Ablação'})",
                horizontal=True,
                key="qlab_nq",
            )
        )
        entangle = bool(
            c_cfg2.toggle(
                "Ativar anéis de emaranhamento CNOT",
                value=True,
                help="Quando desativado, reproduz o controle produto R7 (rotações RY, RZ e RX sem portas CNOT).",
                key="qlab_ent",
            )
        )
        preset_choice = c_cfg3.selectbox(
            "Perfil angular sintético",
            list(ANGLE_PRESETS.keys()),
            help=ANGLE_PRESETS.get(st.session_state.get("qlab_preset", ""), ""),
            key="qlab_preset",
        )
        b_col1, b_col2 = st.columns([1.0, 2.5])
        if b_col1.button("Carregar ângulos do perfil", key="qlab_apply_preset", **STRETCH_KW):
            for idx, val in enumerate(_preset_angles(preset_choice, 6)):
                st.session_state[f"qlab_th_{idx}"] = val
        b_col2.caption(ANGLE_PRESETS[preset_choice])

        n_gates = 5 * n_qubits if entangle else 3 * n_qubits
        n_obs = 2 * n_qubits - 1
        dim_hilbert = 2**n_qubits
        kpi_grid(
            [
                {"label": "Espaço de Hilbert", "value": f"2^{n_qubits} = {dim_hilbert}", "sub": f"Vetor de estado complexo ℂ^{dim_hilbert} em float64/complex128", "tone": ""},
                {"label": "Total de Portas", "value": str(n_gates), "sub": f"{3 * n_qubits} rotações (RY, RZ, RX) + {2 * n_qubits if entangle else 0} CNOTs", "tone": "neutral"},
                {"label": "Observáveis Extraídos", "value": str(n_obs), "sub": f"{n_qubits} locais ⟨Zᵢ⟩ + {n_qubits - 1} adjacentes ⟨ZᵢZᵢ₊₁⟩", "tone": "positive"},
                {"label": "Backend de Execução", "value": "Statevector CPU", "sub": "Contração tensorial NumPy equivalente ao PennyLane default.qubit", "tone": "warning"},
            ]
        )

        st.markdown("##### Vetor de Entrada Angular Sintético $\\boldsymbol{\\theta} \\in (-\\pi, \\pi)^n$ (radianos)")
        slider_cols = st.columns(n_qubits)
        defaults = _preset_angles(preset_choice, n_qubits)
        angles: list[float] = []
        for i in range(n_qubits):
            skey = f"qlab_th_{i}"
            if skey not in st.session_state:
                st.session_state[skey] = defaults[i]
            angles.append(
                float(
                    slider_cols[i].slider(
                        f"θ{i} (fio q{i})",
                        min_value=-3.14,
                        max_value=3.14,
                        step=0.05,
                        key=skey,
                    )
                )
            )

        # Diagrama fiel do circuito com ângulos ativos nos tooltips
        chart(circuit_diagram(n_qubits=n_qubits, entangle=entangle, angles=angles), key="qlab_circuit_fig")

        # Cálculo exato pelo simulador statevector (idêntico a src/stage03.py) comparando com e sem emaranhamento
        arr_th = np.asarray([angles], dtype=np.float64)
        obs_ent, _ = simulate_qfm_noncommuting(arr_th, n_qubits, entangle=True)
        obs_prod, _ = simulate_qfm_noncommuting(arr_th, n_qubits, entangle=False)
        active_obs = obs_ent[0] if entangle else obs_prod[0]
        labels = [f"⟨Z{i}⟩" for i in range(n_qubits)] + [f"⟨Z{i}Z{i+1}⟩" for i in range(n_qubits - 1)]

        section_header(
            "Expectativas Calculadas pelo Simulador Statevector",
            "Comparação direta entre a configuração selecionada e o efeito físico dos anéis CNOT.",
        )
        fig_obs = go.Figure()
        fig_obs.add_trace(
            go.Bar(
                name="Com Emaranhamento CNOT (QFM_NC_2L)",
                x=labels,
                y=obs_ent[0],
                marker_color="#22d3ee" if entangle else "rgba(34, 211, 238, 0.35)",
            )
        )
        fig_obs.add_trace(
            go.Bar(
                name="Sem Emaranhamento (Produto · Controle R7)",
                x=labels,
                y=obs_prod[0],
                marker_color="#f472b6" if not entangle else "rgba(244, 114, 182, 0.42)",
            )
        )
        fig_obs.update_layout(barmode="group")
        fig_obs.update_yaxes(title="Valor esperado ⟨O⟩ ∈ [-1, 1]", range=[-1.05, 1.05])
        chart(fig_obs, height=310, key="qlab_obs_bar")

        l2_diff = float(np.linalg.norm(obs_ent[0] - obs_prod[0]))
        st.caption(
            f"Norma L2 da diferença induzida pelo emaranhamento CNOT para este vetor angular: **{l2_diff:.4f}**. "
            "Ao contrário do circuito inicial de 1 camada (cujas expectativas colapsam em produtos clássicos de cossenos, "
            "controle R6), a inserção não comutativa RZ + RX entre os dois anéis CNOT gera interferências multiqubit genuínas."
        )

    with tab_comp:
        section_header(
            "Ablação Arquitetural Real na Etapa 08: 4 vs. 6 Qubits e Controles Clássicos/Quânticos",
            "Resultados medidos nas coortes externas (escala integral · semente 202603 · probabilidades originais).",
        )
        co = table("metricas_coortes")
        q_coh = st.selectbox(
            "Coorte para comparação arquitetural",
            ["OOT_2018Q2_Q4_confirmatory", "OOS_2016Q1_Q4_retrospective", "OOU_2019_all"],
            format_func=lambda c: COHORT_LABELS[c],
            key="qlab_arch_coh",
        )
        arch_models = [
            "controlled_M3",
            "M3_4q",
            "controlled_R7s",
            "controlled_R6s",
            "controlled_R4s",
            "controlled_R5s",
            "controlled_R3s",
            "controlled_M4",
            "controlled_R7a",
            "controlled_R6a",
            "controlled_R4a",
            "controlled_R5a",
        ]
        sub_a = co[
            (co["cohort"] == q_coh)
            & (co["size"].astype(str) == "full")
            & (co["seed"] == 202603)
            & (co["variant"] == "raw")
            & (co["model"].isin(arch_models))
        ].copy()
        sub_a["Arquitetura"] = sub_a["model"].map(lambda m: model_label(m, short=False))
        data_table(
            sub_a[["Arquitetura", "AP", "ap_lift_over_prevalence", "roc_auc", "Brier"]]
            .rename(columns={"ap_lift_over_prevalence": "AP / Prev.", "roc_auc": "ROC-AUC"})
            .sort_values("Brier")
            .style.format({"AP": "{:.6f}", "AP / Prev.": "{:.3f}×", "ROC-AUC": "{:.4f}", "Brier": "{:.6f}"})
        )
        callout(
            "Interpretação Arquitetural",
            "Observáveis quânticos isolados (<code>controlled_R3s</code>, sem o ramo clássico direto) perdem poder "
            "discriminativo substancial devido à compressão em 6 componentes. Na fusão híbrida, 6 qubits (<code>controlled_M3</code>) "
            "e 4 qubits (<code>M3_4q</code>) exibem desempenho muito próximo, e no regime adaptativo <code>controlled_M4</code> "
            "supera ligeiramente o circuito sem emaranhamento <code>controlled_R7a</code> em Brier (contraste C8: +0,0000049, p_Holm = 0,0080), "
            "porém permanece estatisticamente indistinguível dos controles clássicos RBF e Polinomial.",
            tone="info",
        )

    with tab_noise:
        section_header(
            "Experimento Complementar 08.12 — Sensibilidade a Ruído Quântico e Shots Finitos",
            "64 cenários simulados em matriz densidade (operadores de Kraus) e amostragem multinomial em CPU.",
        )
        df_n = table("sensibilidade_ruido_quantico")
        nc1, nc2, nc3 = st.columns([1.0, 1.25, 1.35])
        n_coh = nc1.selectbox("Coorte avaliada", sorted(df_n["coorte"].unique()), key="qlab_ncoh")
        n_chan = nc2.selectbox(
            "Canal físico simulado",
            list(CHANNEL_LABELS.keys()),
            format_func=lambda k: CHANNEL_LABELS[k],
            key="qlab_nchan",
        )
        n_met = nc3.selectbox(
            "Variável de resposta",
            list(NOISE_METRICS.keys()),
            format_func=lambda k: NOISE_METRICS[k],
            key="qlab_nmet",
        )

        # Inclui o ponto noiseless (nível 0) junto ao canal contínuo para ancorar a comparação ideal vs ruidoso
        if n_chan == "finite_shots":
            sub_n = df_n[(df_n["coorte"] == n_coh) & (df_n["canal"] == "finite_shots")].copy()
            x_col = "shots"
            x_title = "Número de medições repetidas (shots · escala log)"
        else:
            sub_n = df_n[(df_n["coorte"] == n_coh) & (df_n["canal"].isin(["noiseless", n_chan]))].copy()
            x_col = "nivel_ruido"
            x_title = "Intensidade do parâmetro de ruído por camada (p / γ)"

        fig_n = go.Figure()
        for q_width, color in [(6, "#22d3ee"), (4, "#a78bfa")]:
            sq = sub_n[sub_n["qubits"] == q_width].sort_values(x_col)
            if sq.empty:
                continue
            fig_n.add_trace(
                go.Scatter(
                    x=sq[x_col],
                    y=sq[n_met],
                    mode="lines+markers",
                    name=f"QFM_NC_2L · {q_width} qubits",
                    line=dict(color=color, width=2.5),
                    marker=dict(size=8),
                )
            )
            if n_met == "AP_hibrido" and q_width == 6:
                fig_n.add_hline(
                    y=float(sq["AP_classico_M2_mesma_amostra"].iloc[0]),
                    line_dash="dot",
                    line_color="#f59e0b",
                    annotation_text="Referência clássica M2 na mesma subamostra",
                )
            elif n_met == "Brier_hibrido" and q_width == 6:
                fig_n.add_hline(
                    y=float(sq["Brier_classico_M2_mesma_amostra"].iloc[0]),
                    line_dash="dot",
                    line_color="#f59e0b",
                    annotation_text="Referência clássica M2 na mesma subamostra",
                )

        if n_chan == "finite_shots":
            fig_n.update_xaxes(type="log", title=x_title)
        else:
            fig_n.update_xaxes(title=x_title)
        fig_n.update_yaxes(title=NOISE_METRICS[n_met])
        chart(fig_n, height=340, key="qlab_noise_fig")

        with st.expander("Tabela completa do canal selecionado (Ideal vs. Ruidoso)", expanded=False):
            cols_show = [
                "qubits",
                "canal",
                "nivel_ruido",
                "shots",
                "pureza_media_tr_rho2",
                "desvio_medio_observaveis_l2_vs_ideal",
                "AP_hibrido",
                "Brier_hibrido",
                "delta_AP_hibrido_menos_M2",
            ]
            data_table(sub_n[cols_show])
