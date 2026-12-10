"""Módulo 1 — Visão Geral executiva e científica do QuantumCredit — Credit Risk Lab."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.design import MODEL_COLORS, callout, chart, kpi_grid, page_header, section_header
from config import COHORT_LABELS, CORE, INVENTORY, METRICS, MODEL_META, model_label
from services.results import dataset_overview_metrics, table


def _fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def render() -> None:
    ov = dataset_overview_metrics()
    co = table("metricas_coortes")
    qt = table("metricas_trimestrais")

    page_header(
        kicker="Módulo 01 · Síntese Executiva & Arquitetura Experimental",
        title="QuantumCredit — Credit Risk Lab",
        subtitle=(
            "Investigação empírica reproduzível de representações híbridas quântico-clássicas (QFM_NC_2L) e "
            "codificação angular adaptativa causal aplicadas à predição de inadimplência hipotecária sob mudanças "
            "severas de regime temporal (Freddie Mac FM12 Red · 2016 a 2020)."
        ),
        badges=[
            ("Protocolo Congelado v1.1 + Emenda v1.2", "cyan"),
            ("Etapa 08 Homologada · 8/10", "positive"),
            ("Simulação Statevector & Kraus em CPU", ""),
            ("Zero Vazamento Temporal", "positive"),
        ],
    )

    kpi_grid(
        [
            {
                "label": "Contratos Analisados",
                "value": _fmt_int(int(ov["total_contracts"])),
                "sub": "4 partições FM12 Red (TRAIN 263k · OOS 264k · OOT 420k · OOU 527k)",
                "tone": "",
            },
            {
                "label": "Prevalência Global",
                "value": f"{100.0 * float(ov['overall_prevalence']):.2f}%",
                "sub": f"{_fmt_int(int(ov['total_defaults']))} inadimplentes (90+ dias em até 12 meses)",
                "tone": "warning",
            },
            {
                "label": "Treinamentos Convergidos",
                "value": f"{int(ov['n_converged_runs'])} / 309",
                "sub": f"{int(ov['n_specs_trained'])} especificações em 08.01 (3 escalas × até 5 sementes)",
                "tone": "positive",
            },
            {
                "label": "Pacotes Experimentais",
                "value": f"{len(INVENTORY)} / {len(INVENTORY)}",
                "sub": "100% verificados por assinatura criptográfica SHA-256",
                "tone": "neutral",
            },
        ]
    )

    # Linha dupla principal: Fatorial Confirmatório vs Evolução Temporal
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        section_header(
            "Desenho Fatorial Principal (M1–M4)",
            "Comparação controlada sob mesmo orçamento L2 (C=0,1) e α=0,5 na escala integral (semente 202603).",
        )
        c1, c2 = st.columns([1.35, 1.0])
        selected_cohort = c1.selectbox(
            "Coorte de avaliação",
            list(COHORT_LABELS.keys()),
            format_func=lambda k: COHORT_LABELS.get(k, k),
            key="ov_cohort",
        )
        selected_metric = c2.selectbox(
            "Indicador principal",
            ["Brier", "AP", "ap_lift_over_prevalence", "roc_auc"],
            format_func=lambda k: METRICS[k],
            key="ov_metric",
        )

        sub_f = co[
            (co["cohort"] == selected_cohort)
            & (co["size"].astype(str) == "full")
            & (co["seed"] == 202603)
            & (co["variant"] == "raw")
            & (co["model"].isin(CORE))
        ].copy()
        sub_f["order"] = sub_f["model"].map({m: i for i, m in enumerate(CORE)})
        sub_f = sub_f.sort_values("order")
        sub_f["label"] = sub_f["model"].map(lambda m: model_label(m, short=True))

        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=sub_f[selected_metric],
                y=sub_f["label"],
                orientation="h",
                marker=dict(
                    color=[MODEL_COLORS.get(m, "#22d3ee") for m in sub_f["model"]],
                    line=dict(color="#0b1623", width=1),
                ),
                text=[f"{v:.6f}" if selected_metric in ("AP", "Brier") else f"{v:.4f}" for v in sub_f[selected_metric]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>" + METRICS[selected_metric] + ": %{x:.6f}<extra></extra>",
            )
        )
        vmin = float(sub_f[selected_metric].min())
        vmax = float(sub_f[selected_metric].max())
        span = max(vmax - vmin, abs(vmax) * 0.015, 1e-6)
        fig_bar.update_xaxes(
            title=METRICS[selected_metric],
            range=[max(0.0, vmin - 1.8 * span), vmax + 2.4 * span],
        )
        fig_bar.update_yaxes(autorange="reversed", title="")
        chart(fig_bar, height=295, key="ov_bar_chart")

    with col_right:
        section_header(
            "Evolução Temporal entre Safras (2016Q1–2019Q4)",
            "Choque de prevalência em OOU 2019 frente ao erro quadrático probabilístico (Brier Score).",
        )
        t_view = st.radio(
            "Série comparativa",
            ["Prevalência do evento vs. Brier Score (M1 vs. M4)", "Poder discriminativo normalizado (AP / Prevalência)"],
            horizontal=True,
            key="ov_traj_mode",
        )
        q_sub = qt[
            (qt["size"].astype(str) == "full")
            & (qt["seed"] == 202603)
            & (qt["variant"] == "raw")
            & (qt["model"].isin(CORE))
        ].copy()
        q_sub["Trimestre"] = q_sub["partition_quarter"].str.split("_").str[-1]
        q_sub = q_sub.sort_values("Trimestre")

        fig_tr = go.Figure()
        if t_view.startswith("Prevalência"):
            m1_q = q_sub[q_sub["model"] == "controlled_M1"]
            m4_q = q_sub[q_sub["model"] == "controlled_M4"]
            fig_tr.add_trace(
                go.Bar(
                    x=m1_q["Trimestre"],
                    y=100.0 * m1_q["prevalence"],
                    name="Prevalência observada (%)",
                    marker_color="rgba(245, 158, 11, 0.28)",
                    marker_line=dict(color="#f59e0b", width=1),
                    hovertemplate="Trimestre %{x}<br>Prevalência: %{y:.2f}%<extra></extra>",
                )
            )
            fig_tr.add_trace(
                go.Scatter(
                    x=m1_q["Trimestre"],
                    y=100.0 * m1_q["Brier"],
                    name="100 × Brier · M1 Estático",
                    mode="lines+markers",
                    line=dict(color="#94a3b8", width=2.2, dash="dot"),
                    hovertemplate="M1 Estático (%{x})<br>100 × Brier: %{y:.4f}<extra></extra>",
                )
            )
            fig_tr.add_trace(
                go.Scatter(
                    x=m4_q["Trimestre"],
                    y=100.0 * m4_q["Brier"],
                    name="100 × Brier · M4 Híbrido Adaptativo",
                    mode="lines+markers",
                    line=dict(color="#22d3ee", width=2.6),
                    hovertemplate="M4 Adaptativo (%{x})<br>100 × Brier: %{y:.4f}<extra></extra>",
                )
            )
            fig_tr.update_yaxes(title="Escala percentual (% / 100 × Brier)")
        else:
            for m in CORE:
                ms = q_sub[q_sub["model"] == m]
                fig_tr.add_trace(
                    go.Scatter(
                        x=ms["Trimestre"],
                        y=ms["ap_lift_over_prevalence"],
                        name=model_label(m, short=True),
                        mode="lines+markers",
                        line=dict(color=MODEL_COLORS[m], width=2.3),
                        hovertemplate=f"<b>{model_label(m, short=True)}</b> (%{{x}})<br>AP / Prevalência: %{{y:.3f}}×<extra></extra>",
                    )
                )
            fig_tr.update_yaxes(title="Múltiplo sobre prevalência (AP / π)")
        chart(fig_tr, height=295, key="ov_traj_chart")

    # Principais conclusões científicas em hierarquia semântica clara
    section_header(
        "Principais Conclusões Científicas Homologadas",
        "Síntese transparente da inferência confirmatória F1 (16 hipóteses · 2.000 réplicas de bootstrap pareado · Holm α = 0,025).",
    )
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        callout(
            "1. Adaptação Causal Melhora Brier Score",
            "A recentragem e reescala causal suavizada (E2, α=0,5) reduziu significativamente o erro probabilístico "
            "tanto no modelo clássico (<b>C1: M2 vs. M1</b>, p_Holm = 0,0080) quanto no híbrido (<b>C2: M4 vs. M3</b>, "
            "p_Holm = 0,0080), mantendo não inferioridade formal em Average Precision.",
            tone="positive",
        )
    with k2:
        callout(
            "2. Ausência de Vantagem Quântica Comprovada",
            "Nenhum contraste demonstrou superioridade em Average Precision após correção de Holm. Frente aos controles "
            "clássicos iso-dimensionais <b>RBF (C6)</b> e <b>Polinomial (C7)</b> com os mesmos 6 ângulos, o híbrido M4 "
            "atingiu apenas não inferioridade estatística.",
            tone="warning",
        )
    with k3:
        callout(
            "3. Interação Negativa e Ressalva de Climatologia",
            "A interação fatorial <b>C5 = (M4−M3)−(M2−M1)</b> foi classificada como <b>inferioridade</b> em Brier. "
            "Em OOU 2019 (prevalência 4,95%), o BSS frente à climatologia contemporânea torna-se negativo em 2019Q2–Q4 "
            "apesar de permanecer positivo frente ao prior histórico de TRAIN (1,15%).",
            tone="negative",
        )

    # Explorador resumido de modelos sob demanda
    with st.expander("Consultar matriz detalhada de modelos e controles na coorte selecionada", expanded=False):
        variant = st.radio(
            "Variante probabilística",
            ["raw", "sigmoid"],
            format_func=lambda v: "Original (raw · confirmatória)" if v == "raw" else "Calibrada (sigmoide Platt 2016Q4)",
            horizontal=True,
            key="ov_exp_var",
        )
        filt = co[
            (co["cohort"] == selected_cohort)
            & (co["size"].astype(str) == "full")
            & (co["seed"] == 202603)
            & (co["variant"] == variant)
        ].copy()
        default_mods = [
            m
            for m in [*CORE, "controlled_R4a", "controlled_R5a", "controlled_R7a", "R1s", "R1a"]
            if m in set(filt["model"])
        ]
        chosen = st.multiselect(
            "Filtrar especificações",
            sorted(filt["model"].unique()),
            default=default_mods,
            format_func=lambda m: model_label(m, short=True),
            key="ov_exp_models",
        )
        view_df = filt[filt["model"].isin(chosen)].drop_duplicates("model").copy()
        if not view_df.empty:
            view_df["Especificação"] = view_df["model"].map(lambda m: model_label(m, short=False))
            view_df["Regime"] = view_df["model"].map(lambda m: MODEL_META.get(m, {}).get("regime", "Complementar"))
            cols_map = {
                "Especificação": "Especificação",
                "Regime": "Regime",
                "AP": "AP",
                "ap_lift_over_prevalence": "AP / Prev.",
                "roc_auc": "ROC-AUC",
                "Brier": "Brier Score",
                "brier_skill_score_vs_cohort_climatology": "BSS (Coorte)",
                "brier_skill_score_vs_historical_prior": "BSS (Prior TRAIN)",
                "n": "Contratos",
            }
            out_df = view_df[list(cols_map.keys())].rename(columns=cols_map).sort_values("Brier Score")
            st.dataframe(
                out_df.style.format(
                    {
                        "AP": "{:.6f}",
                        "AP / Prev.": "{:.3f}×",
                        "ROC-AUC": "{:.4f}",
                        "Brier Score": "{:.6f}",
                        "BSS (Coorte)": "{:+.5f}",
                        "BSS (Prior TRAIN)": "{:+.5f}",
                        "Contratos": "{:,.0f}",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
