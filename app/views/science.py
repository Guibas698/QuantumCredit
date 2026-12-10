"""Módulo 5 — Resultados Científicos: Contrastes C1–C8, Perguntas RQ1–RQ5, Família 07.5 e Limitações."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.design import callout, chart, data_table, kpi_grid, page_header, section_header
from config import COHORT_LABELS, model_label
from services.results import research_questions_summary, table

CONTRAST_LABELS: dict[str, str] = {
    "C1_adaptacao_classica_M2_vs_M1": "C1 · Adaptação Clássica (M2 − M1)",
    "C2_adaptacao_hibrida_M4_vs_M3": "C2 · Adaptação Híbrida (M4 − M3)",
    "C3_representacao_estatica_M3_vs_M1": "C3 · Ramo Quântico Estático (M3 − M1)",
    "C4_representacao_adaptativa_M4_vs_M2": "C4 · Ramo Quântico Adaptativo (M4 − M2)",
    "C5_interacao_(M4-M3)-(M2-M1)": "C5 · Interação Fatorial (M4−M3)−(M2−M1)",
    "C6_especificidade_M4_vs_R4a_RBF": "C6 · Especificidade vs. RBF (M4 − R4a)",
    "C7_especificidade_M4_vs_R5a_Poly": "C7 · Especificidade vs. Polinomial (M4 − R5a)",
    "C8_especificidade_M4_vs_R7a_SemEmaranhamento": "C8 · Efeito do Emaranhamento (M4 − R7a)",
}

SUPP_CONTRAST_LABELS: dict[str, str] = {
    **CONTRAST_LABELS,
    "M3_R4s": "M3 vs. R4s (RBF Estático)",
    "M3_R5s": "M3 vs. R5s (Polinomial Estático)",
    "M3_R6s": "M3 vs. R6s (Trigonométrico 1L Estático)",
    "M3_R7s": "M3 vs. R7s (Sem Emaranhamento Estático)",
    "M4_R6a": "M4 vs. R6a (Trigonométrico 1L Adaptativo)",
}

TASK_DISPLAY_LABELS: dict[str, str] = {
    "08_01_final_training": "08.01 · Treinamento Final (TRAIN)",
    "08_02_oos_retrospective": "08.02 · OOS 2016 Retrospectivo",
    "08_03_oot_static": "08.03 · OOT 2018 Estáticos",
    "08_04_oot_adaptive": "08.04 · OOT 2018 Adaptativos",
    "08_05_oou_static": "08.05 · OOU 2019 Estáticos",
    "08_06_oou_adaptive": "08.06 · OOU 2019 Adaptativos",
    "08_07_adaptation_ablation": "08.07 · Ablações E0–E3 e Ramos",
    "08_08_delayed_supervised_update": "08.08 · Atualização Defasada (F5)",
    "08_09_statistical_inference": "08.09 · Inferência Bootstrap (v1.2)",
    "08_11_exploratory_075": "08.11 · Família Exploratória 07.5",
    "08_12_quantum_noise_sensitivity": "08.12 · Ruído Quântico Kraus/Shots",
}

CATEGORY_DISPLAY: dict[str, tuple[str, str]] = {
    "superioridade_com_nao_inferioridade": ("Superioridade (Brier) + NI (AP)", "#10b981"),
    "nao_inferioridade_em_ambas": ("Não Inferioridade (AP e Brier)", "#f59e0b"),
    "inferioridade": ("Inferioridade (Falha em NI)", "#ef4444"),
}


def render() -> None:
    f1 = table("inferencia_confirmatoria_F1")

    page_header(
        kicker="Módulo 05 · Inferência Confirmatória & Transparência Científica",
        title="Resultados Científicos Homologados",
        subtitle=(
            "Evidência estatística integral da Etapa 08 sob o Protocolo Congelado v1.1 e a Emenda Estatística v1.2 "
            "(coorte confirmatória OOT 2018Q2–Q4 · 321.083 contratos · 2.000 réplicas de bootstrap pareado · semente 202699)."
        ),
        badges=[
            ("16 Testes Bilaterais + 16 Testes NI (Holm α = 0,025)", "cyan"),
            ("Margem NI (AP): δ = 0,0021638", ""),
            ("Margem NI (Brier): δ = 0,00001083", ""),
            ("Resultados Negativos Reportados Integralmente", "positive"),
        ],
    )

    kpi_grid(
        [
            {
                "label": "Superioridade Brier + NI em AP",
                "value": "5 / 8 contrastes",
                "sub": "C1 (M2−M1), C2 (M4−M3), C3 (M3−M1), C4 (M4−M2) e C8 (M4−R7a)",
                "tone": "positive",
            },
            {
                "label": "Superioridade em AP após Holm",
                "value": "0 / 8 contrastes",
                "sub": "Nenhum contraste rejeitou H0 bilateral de superioridade em Average Precision",
                "tone": "warning",
            },
            {
                "label": "Não Inferioridade em Ambas",
                "value": "2 / 8 contrastes",
                "sub": "C6 (M4 vs. RBF R4a) e C7 (M4 vs. Polinomial R5a) dentro das margens v1.2",
                "tone": "neutral",
            },
            {
                "label": "Interação & Vantagem Quântica",
                "value": "Inferioridade (C5)",
                "sub": "Critério conjunto de especificidade quântica não atingido · Sem vantagem quântica",
                "tone": "negative",
            },
        ]
    )

    tab_f1, tab_rq, tab_exp, tab_cost = st.tabs(
        [
            "1. Contrastes C1–C8 (v1.2)",
            "2. Perguntas RQ1–RQ5",
            "3. Controles (F2) & Família 07.5",
            "4. Custos & Limitações",
        ]
    )

    with tab_f1:
        m_choice = st.radio(
            "Desfecho co-primário orientado para melhoria (valores > 0 favorecem o 1º termo do contraste)",
            ["brier_score", "average_precision"],
            format_func=lambda m: "Brier Score Orientado (−ΔBrier · melhoria probabilística)"
            if m == "brier_score"
            else "Average Precision Orientada (+ΔAP · discriminação de eventos raros)",
            horizontal=True,
            key="sci_f1_metric",
        )
        d = f1[f1["metrica"] == m_choice].copy()
        d["label"] = d["contraste"].map(lambda c: CONTRAST_LABELS.get(c, c))
        d["cat_text"] = d["categoria_conjunta"].map(lambda c: CATEGORY_DISPLAY.get(c, (c, "#94a3b8"))[0])
        d["color"] = d["categoria_conjunta"].map(lambda c: CATEGORY_DISPLAY.get(c, (c, "#94a3b8"))[1])
        margin = float(d["margem_v1_2"].iloc[0])

        fig = go.Figure()
        for _, row in d.iloc[::-1].iterrows():
            est = float(row["estimativa_orientada"])
            lo = float(row["ic95_inf"])
            hi = float(row["ic95_sup"])
            fig.add_trace(
                go.Scatter(
                    x=[est],
                    y=[row["label"]],
                    mode="markers",
                    marker=dict(size=11, color=row["color"], line=dict(color="#f8fafc", width=1)),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[hi - est],
                        arrayminus=[est - lo],
                        color=row["color"],
                        thickness=2.2,
                        width=5,
                    ),
                    name=row["cat_text"],
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{row['label']}</b><br>"
                        f"Estimativa orientada: {est:+.7f}<br>"
                        f"IC 95%: [{lo:+.7f}, {hi:+.7f}]<br>"
                        f"p_Holm (Sup.): {float(row['p_holm_superioridade']):.4f} · "
                        f"p_Holm (NI): {float(row['p_holm_nao_inferioridade']):.4f}<br>"
                        f"Classificação conjunta: {row['cat_text']}<extra></extra>"
                    ),
                )
            )
        fig.add_vline(
            x=0.0,
            line_color="#cbd5e1",
            line_width=1.4,
            annotation_text="Δ = 0",
            annotation_position="top right",
            annotation_yshift=14,
        )
        fig.add_vline(
            x=-margin,
            line_dash="dot",
            line_color="#f59e0b",
            line_width=1.8,
            annotation_text=f"Limite NI (−δ = {-margin:.6f})",
            annotation_position="top left",
            annotation_yshift=14,
        )
        tick_fmt = "+.5f" if m_choice == "brier_score" else "+.4f"
        fig.update_xaxes(title="Efeito orientado para melhoria (Δ) e IC de 95%", tickformat=tick_fmt)
        fig.update_yaxes(title="")
        chart(fig, height=400, key="sci_forest_fig")

        # Tabela formatada legível de F1
        out_f1 = d[
            [
                "label",
                "estimativa_orientada",
                "ic95_inf",
                "ic95_sup",
                "p_bruto_superioridade",
                "p_holm_superioridade",
                "p_holm_nao_inferioridade",
                "cat_text",
            ]
        ].rename(
            columns={
                "label": "Contraste Confirmatório",
                "estimativa_orientada": "Estimativa (Δ)",
                "ic95_inf": "IC 95% Inf.",
                "ic95_sup": "IC 95% Sup.",
                "p_bruto_superioridade": "p Bruto (Sup.)",
                "p_holm_superioridade": "p Holm (Sup.)",
                "p_holm_nao_inferioridade": "p Holm (NI)",
                "cat_text": "Decisão Conjunta Pré-Registrada",
            }
        )
        data_table(
            out_f1.style.format(
                {
                    "Estimativa (Δ)": "{:+.7f}",
                    "IC 95% Inf.": "{:+.7f}",
                    "IC 95% Sup.": "{:+.7f}",
                    "p Bruto (Sup.)": "{:.4f}",
                    "p Holm (Sup.)": "{:.4f}",
                    "p Holm (NI)": "{:.4f}",
                }
            )
        )

    with tab_rq:
        section_header(
            "Respostas às Perguntas de Pesquisa (RQ1–RQ5)",
            "Conclusões auditadas sem omissão de achados nulos ou desfavoráveis.",
        )
        for item in research_questions_summary():
            callout(
                f"{item['code']} — {item['title']}  [{item['verdict']}]",
                item["body"],
                tone=item["tone"],
            )

        with st.expander("Resumo do Protocolo Metodológico v1.1 e Emenda Estatística v1.2", expanded=False):
            st.markdown(
                """
- **Particionamento estrito por safra:** `TRAIN 2016` (263.029 contratos, ajuste e calibração OOF/2016Q4), `OOS 2016` (263.513, retrospectiva contemporânea), `OOT 2018` (99.054 em Q1 sensibilidade + 321.083 em Q2–Q4 confirmatória conservadora) e `OOU 2019` (526.521, desfechos acompanhados até 2020).
- **Orçamento controlado (`controlled_*`):** Regularização logística L2 com $C = 0,1$, sem ponderação artificial de classes, semente principal `202603`, amortecimento causal $\\alpha = 0,5$ e mesmo orçamento de 11 características não lineares entre `QFM_NC_2L`, `RBF` e `Polinomial`.
- **Reamostragem pareada:** 2.000 réplicas de bootstrap estratificado por trimestre e classe (`semente 202699`), reutilizando exatamente os mesmos índices de contrato para todos os modelos e operando sobre probabilidades pré-computadas.
- **Controle de multiplicidade:** Família de 16 testes bilaterais de superioridade ($\\alpha = 0,025$, Holm-Bonferroni) + família de 16 testes unilaterais de não inferioridade ($\\alpha = 0,025$, Holm-Bonferroni). Ausência de significância nunca é interpretada como equivalência sem teste formal com margens justificadas.
                """
            )

    with tab_exp:
        c_e1, c_e2 = st.columns([1.05, 1.0], gap="large")
        with c_e1:
            section_header(
                "Família Exploratória Homologada da Etapa 07.5 (Pacote 08.11)",
                "Os 4 candidatos congelados em q4_lock.json avaliados separadamente da família confirmatória.",
            )
            exp_df = table("familia_exploratoria_075")
            exp_coh = st.selectbox(
                "Coorte de avaliação (08.11)",
                ["OOT_2018Q2_Q4_confirmatory", "OOS_2016Q1_Q4_retrospective", "OOU_2019_all"],
                format_func=lambda c: COHORT_LABELS.get(c, c),
                key="sci_exp_coh",
            )
            sub_e = exp_df[(exp_df["cohort"] == exp_coh) & (exp_df["variant"] == "raw")].copy()
            sub_e["Candidato"] = sub_e["model"].map(lambda m: model_label(m, short=False))
            data_table(
                sub_e[["Candidato", "AP", "ap_lift_over_prevalence", "roc_auc", "Brier"]]
                .rename(columns={"ap_lift_over_prevalence": "AP / Prev.", "roc_auc": "ROC-AUC"})
                .sort_values("AP", ascending=False)
                .style.format({"AP": "{:.6f}", "AP / Prev.": "{:.3f}×", "ROC-AUC": "{:.4f}", "Brier": "{:.6f}"})
            )
            st.caption(
                "Em OOT 2018Q2–Q4, a regressão logística otimizada (explore_04_classic e controle explore_04_trig) "
                "atingiu a maior AP da família exploratória (~0,03368), superando ligeiramente os boosters não lineares "
                "(LightGBM 07/hybrid, XGBoost 05/original e CatBoost 06/hybrid) sem evidência de ganho do ramo quântico."
            )

        with c_e2:
            section_header(
                "Controles Estáticos (F2) & Equivalência Exploratória TOST",
                "Testes complementares contra baselines clássicos e analíticos.",
            )
            sub_tab = st.radio(
                "Conjunto complementar",
                ["F2_controles_estaticos", "TOST_exploratorio"],
                format_func=lambda k: "F2 · Controles Estáticos (M3 vs. Baselines)" if "F2" in k else "TOST · Equivalência Exploratória (±δ)",
                horizontal=True,
                key="sci_f2_tost",
            )
            df_sup = table(sub_tab).copy()
            df_sup["Contraste"] = df_sup["contraste"].map(lambda c: SUPP_CONTRAST_LABELS.get(c, c))
            df_sup["Métrica"] = df_sup["metrica"].map({"average_precision": "AP", "brier_score": "Brier Score"}).fillna(df_sup["metrica"])
            if "p_holm" in df_sup.columns:
                df_sup["Sig. Holm"] = df_sup["rejeita_H0_holm"].map({True: "Sim", False: "Não"})
                disp_sup = df_sup[["Contraste", "Métrica", "estimativa", "p_holm", "Sig. Holm"]].rename(
                    columns={"estimativa": "Estimativa (Δ)", "p_holm": "p Holm"}
                )
                data_table(disp_sup.style.format({"Estimativa (Δ)": "{:+.6f}", "p Holm": "{:.4f}"}))
            else:
                df_sup["Equiv. (±δ)"] = df_sup["equivalence_exploratory"].map({True: "Sim", False: "Não"})
                disp_sup = df_sup[["Contraste", "Métrica", "estimativa", "p_valor_bilateral", "Equiv. (±δ)"]].rename(
                    columns={"estimativa": "Estimativa (Δ)", "p_valor_bilateral": "p Bilateral"}
                )
                data_table(disp_sup.style.format({"Estimativa (Δ)": "{:+.6f}", "p Bilateral": "{:.4f}"}))

    with tab_cost:
        c_cost1, c_cost2 = st.columns([1.1, 1.0], gap="large")
        with c_cost1:
            section_header(
                "Custos Computacionais Reais Medidos no Google Colab",
                "Tempo de relógio e consumo máximo de memória RSS por pacote da Etapa 08.",
            )
            costs = table("custos_computacionais").copy()
            costs["Minutos"] = costs["wall_seconds"] / 60.0
            costs["Pacote"] = costs["task"].map(lambda t: TASK_DISPLAY_LABELS.get(t, t))
            fig_c = go.Figure(
                go.Bar(
                    x=costs["Minutos"],
                    y=costs["Pacote"],
                    orientation="h",
                    marker_color="#22d3ee",
                    text=[f"{m:.1f} min · {r:.0f} MiB" for m, r in zip(costs["Minutos"], costs["peak_rss_mib"])],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Tempo: %{x:.2f} min<extra></extra>",
                )
            )
            fig_c.update_xaxes(title="Tempo de execução (minutos)", range=[0, float(costs["Minutos"].max()) * 1.32])
            fig_c.update_yaxes(autorange="reversed", title="")
            chart(fig_c, height=380, key="sci_cost_fig")

        with c_cost2:
            section_header(
                "Limitações Científicas e Ameaças à Validade",
                "Fronteiras explícitas de interpretação do estudo.",
            )
            callout(
                "1. Escala Quântica Simulada Classicamente",
                "Todos os circuitos (4 e 6 qubits) foram avaliados via simulação statevector e matriz densidade em CPU. "
                "A simulação exata cresce exponencialmente (<i>O</i>(2<sup><i>n</i></sup>)), tornando registradores largos "
                "intratáveis classicamente e sujeitos a barreiras de ruído e conectividade em dispositivos NISQ reais.",
                tone="warning",
            )
            callout(
                "2. Horizonte de Maturação e Adaptação Não Supervisionada",
                "O evento binário requer janela de 12 meses de acompanhamento, impondo defasagem natural à atualização "
                "supervisionada. A adaptação causal utiliza apenas momentos de covariáveis <i>P</i>(<i>X</i>) e não consegue "
                "reajustar autonomamente o intercepto logístico diante de saltos exógenos na taxa base <i>P</i>(<i>Y</i> = 1).",
                tone="info",
            )
            callout(
                "3. Escopo Populacional e Regulatório",
                "Os resultados referem-se a hipotecas residenciais prime/near-prime padronizadas dos EUA (Freddie Mac "
                "FM12 Red, sem variáveis geográficas ou pós-concessão). O protótipo tem finalidade exclusivamente "
                "científica e educacional.",
                tone="info",
            )
