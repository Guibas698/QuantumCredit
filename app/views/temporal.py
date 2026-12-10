"""Módulo 3 — Laboratório Temporal: Safras 2016–2019, BSS Duplo, Deslocamento e Ablações E0–E3."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.design import MODEL_COLORS, callout, chart, data_table, kpi_grid, page_header, section_header
from config import COHORT_LABELS, CORE, METRICS, model_label
from services.results import evaluation_curves, table

SHIFT_METRICS: dict[str, str] = {
    "prevalence": "Prevalência observada do evento",
    "psi_max": "PSI máximo (9 atributos numéricos vs. TRAIN)",
    "ks_mean": "Estatística KS média (vs. TRAIN)",
    "wasserstein_mean": "Distância de Wasserstein média padronizada",
    "frac_abs_theta_gt_2rad": "Fração de ângulos saturados (|θ| > 2 rad)",
    "mean_abs_prob_change_vs_static": "Alteração média de probabilidade |Δp| vs. estático",
}


def render() -> None:
    co = table("metricas_coortes")
    qt = table("metricas_trimestrais")

    page_header(
        kicker="Módulo 03 · Dinâmica de Safras & Mudança Distribucional",
        title="Laboratório Temporal (2016–2019)",
        subtitle=(
            "Explore a transição entre a referência contemporânea (OOS 2016), o cenário prospectivo confirmatório "
            "(OOT 2018) e o regime severo sob choque de inadimplência acompanhado até 2020 (OOU 2019)."
        ),
        badges=[
            ("OOS 2016 · 263.513 contratos (1,16%)", ""),
            ("OOT 2018 · 420.137 contratos (1,37%)", "cyan"),
            ("OOU 2019 · 526.521 contratos (4,95%)", "warning"),
        ],
    )

    # Resumo comparativo das 3 safras em M4 vs M1
    c_oos = co.query("cohort == 'OOS_2016Q1_Q4_retrospective' and model == 'controlled_M4' and size == 'full' and variant == 'raw'").iloc[0]
    c_oot = co.query("cohort == 'OOT_2018Q2_Q4_confirmatory' and model == 'controlled_M4' and size == 'full' and variant == 'raw'").iloc[0]
    c_oou = co.query("cohort == 'OOU_2019_all' and model == 'controlled_M4' and size == 'full' and variant == 'raw'").iloc[0]
    peak_row = qt.query("model == 'controlled_M1' and size == 'full' and variant == 'raw'").sort_values("prevalence", ascending=False).iloc[0]
    peak_q_name = str(peak_row["partition_quarter"]).split("_")[-1]
    peak_prev = float(peak_row["prevalence"])

    kpi_grid(
        [
            {
                "label": "OOS 2016 · Retrospectiva",
                "value": f"Prev. {100.0 * c_oos.prevalence:.2f}%",
                "sub": f"M4 AP/π: {c_oos.ap_lift_over_prevalence:.2f}× · Brier: {c_oos.Brier:.5f} · BSS Coorte: {c_oos.brier_skill_score_vs_cohort_climatology:+.4f}",
                "tone": "neutral",
            },
            {
                "label": "OOT 2018Q2–Q4 · Confirmatória",
                "value": f"Prev. {100.0 * c_oot.prevalence:.2f}%",
                "sub": f"M4 AP/π: {c_oot.ap_lift_over_prevalence:.2f}× · Brier: {c_oot.Brier:.5f} · BSS Coorte: {c_oot.brier_skill_score_vs_cohort_climatology:+.4f}",
                "tone": "",
            },
            {
                "label": "OOU 2019 · Regime Severo",
                "value": f"Prev. {100.0 * c_oou.prevalence:.2f}%",
                "sub": f"M4 AP/π: {c_oou.ap_lift_over_prevalence:.2f}× · Brier: {c_oou.Brier:.5f} · BSS Coorte: {c_oou.brier_skill_score_vs_cohort_climatology:+.5f}",
                "tone": "warning",
            },
            {
                "label": f"Pico Trimestral ({peak_q_name})",
                "value": f"{100.0 * peak_prev:.2f}%",
                "sub": f"Salto de {peak_prev / 0.011527246:.2f}× sobre a prevalência de desenvolvimento de TRAIN 2016 (1,15%)",
                "tone": "negative",
            },
        ]
    )

    ctrl1, ctrl2 = st.columns([0.85, 2.35])
    variant = ctrl1.radio(
        "Variante de probabilidade",
        ["raw", "sigmoid"],
        format_func=lambda v: "Original (raw · confirmatória)" if v == "raw" else "Calibrada (sigmoide 2016Q4)",
        horizontal=True,
        key="tmp_variant",
    )

    q_base = qt[(qt["size"].astype(str) == "full") & (qt["seed"] == 202603) & (qt["variant"] == variant)].copy()
    q_base["Trimestre"] = q_base["partition_quarter"].str.split("_").str[-1]
    avail_models = sorted(q_base["model"].unique())
    selected_models = ctrl2.multiselect(
        "Modelos estáticos, adaptativos e controles para comparação temporal",
        options=avail_models,
        default=[m for m in CORE if m in avail_models],
        format_func=lambda m: model_label(m, short=True),
        key="tmp_models",
    )

    tab_traj, tab_bss, tab_abl, tab_curves = st.tabs(
        [
            "1. Trajetória Trimestral",
            "2. Brier Skill Score (Dupla Referência)",
            "3. Ablações E0–E3 & Defasada (08.08)",
            "4. Curvas PR & Calibração",
        ]
    )

    with tab_traj:
        c_a, c_b = st.columns(2, gap="large")
        with c_a:
            perf_metric = st.selectbox(
                "Métrica preditiva trimestral",
                ["ap_lift_over_prevalence", "AP", "roc_auc", "Brier", "log_loss"],
                format_func=lambda k: METRICS[k],
                key="tmp_perf_m",
            )
            sub_p = q_base[q_base["model"].isin(selected_models)].drop_duplicates(["Trimestre", "model"]).sort_values("Trimestre")
            fig_p = go.Figure()
            for m in selected_models:
                ms = sub_p[sub_p["model"] == m]
                if ms.empty:
                    continue
                is_static = "Estático" in model_label(m, short=False)
                fig_p.add_trace(
                    go.Scatter(
                        x=ms["Trimestre"],
                        y=ms[perf_metric],
                        name=model_label(m, short=True),
                        mode="lines+markers",
                        line=dict(color=MODEL_COLORS.get(m), width=2.3, dash="dot" if is_static else "solid"),
                    )
                )
            fig_p.update_yaxes(title=METRICS[perf_metric])
            chart(fig_p, height=330, key="tmp_perf_chart")

        with c_b:
            shift_metric = st.selectbox(
                "Indicador de mudança distribucional / prevalência",
                list(SHIFT_METRICS.keys()),
                format_func=lambda k: SHIFT_METRICS[k],
                key="tmp_shift_m",
            )
            ref_mod = "controlled_M4" if "controlled_M4" in avail_models else selected_models[0]
            target_mods = (
                [ref_mod]
                if shift_metric in ("prevalence", "psi_max", "ks_mean", "wasserstein_mean")
                else [m for m in selected_models if not q_base[q_base["model"] == m][shift_metric].isna().all()]
            )
            fig_s = go.Figure()
            for m in target_mods or [ref_mod]:
                ms = q_base[q_base["model"] == m].drop_duplicates("Trimestre").sort_values("Trimestre").dropna(subset=[shift_metric])
                if ms.empty:
                    continue
                y_vals = 100.0 * ms[shift_metric] if shift_metric == "prevalence" else ms[shift_metric]
                fig_s.add_trace(
                    go.Scatter(
                        x=ms["Trimestre"],
                        y=y_vals,
                        name=SHIFT_METRICS[shift_metric] if len(target_mods) == 1 else model_label(m, short=True),
                        mode="lines+markers",
                        fill="tozeroy" if len(target_mods) == 1 else None,
                        line=dict(color=MODEL_COLORS.get(m, "#f59e0b"), width=2.4),
                        showlegend=True,
                    )
                )
            fig_s.update_yaxes(
                title=SHIFT_METRICS[shift_metric] + (" (%)" if shift_metric == "prevalence" else "")
            )
            chart(fig_s, height=330, key="tmp_shift_chart")

        callout(
            "Rigor Metodológico: Mudança de Distribuição vs. Concept Drift",
            "Os indicadores <b>PSI</b>, <b>KS</b> e <b>Wasserstein</b> quantificam deslocamento marginal nas covariáveis "
            "de originação <i>P</i>(<i>X</i>), enquanto a curva de prevalência reflete alteração na taxa base <i>P</i>(<i>Y</i> = 1) "
            "(especialmente nas coortes de 2019 cujas janelas de 12 meses alcançam 2020). Isoladamente, variações marginais ou de "
            "prevalência <b>não comprovam causalmente mudança na relação condicional <i>P</i>(<i>Y</i> | <i>X</i>) (concept drift)</b> "
            "nem devem ser atribuídas de modo causal direto à pandemia sem identificação econométrica dedicada.",
            tone="info",
        )

    with tab_bss:
        section_header(
            "Distinção Obrigatória: Referência Histórica de TRAIN vs. Climatologia Contemporânea",
            "Preservação integral da correção documental da Etapa 08 (RQ2) sobre o Brier Skill Score.",
        )
        callout(
            "Por que as duas referências de Brier Skill Score divergem em OOU 2019?",
            "O <b>BSS vs. Prior Histórico de TRAIN</b> compara o modelo com um preditor constante fixado na prevalência "
            "passada de 2016 (1,15%): como esse prior constante subestima fortemente a prevalência de 4,95% "
            "em 2019, o BSS histórico permanece positivo (+0,0073 em M4). Já o <b>BSS vs. Climatologia da Própria Coorte</b> "
            "compara o modelo com a prevalência contemporânea observada em cada período (<i>p̄<sub>t</sub></i> · (1 − <i>p̄<sub>t</sub></i>)): "
            "sem atualização supervisionada de intercepto para o novo patamar de inadimplência, <code>controlled_M4</code> "
            "apresenta <b>BSS negativo em OOU 2019Q2–Q4</b> (−0,0097 em 2019Q2; −0,0379 em 2019Q3; −0,0414 em 2019Q4; −0,0231 no consolidado OOU).",
            tone="warning",
        )

        bss_mod = st.selectbox(
            "Modelo para decomposição das duas referências de BSS",
            options=selected_models or CORE,
            index=(selected_models or CORE).index("controlled_M4") if "controlled_M4" in (selected_models or CORE) else 0,
            format_func=lambda m: model_label(m, short=False),
            key="tmp_bss_mod",
        )
        ms_bss = q_base[q_base["model"] == bss_mod].drop_duplicates("Trimestre").sort_values("Trimestre")
        fig_bss = go.Figure()
        fig_bss.add_trace(
            go.Bar(
                x=ms_bss["Trimestre"],
                y=ms_bss["brier_skill_score_vs_historical_prior"],
                name="BSS vs. Prior Histórico de TRAIN (1,15%)",
                marker_color="#60a5fa",
            )
        )
        fig_bss.add_trace(
            go.Bar(
                x=ms_bss["Trimestre"],
                y=ms_bss["brier_skill_score_vs_cohort_climatology"],
                name="BSS vs. Climatologia Contemporânea do Trimestre",
                marker_color="#22d3ee",
            )
        )
        fig_bss.add_hline(y=0.0, line_color="#ef4444", line_width=1.4, line_dash="dash")
        fig_bss.update_layout(barmode="group")
        fig_bss.update_yaxes(title="Brier Skill Score (positivo = supera a referência)")
        chart(fig_bss, height=340, key="tmp_bss_chart")

    with tab_abl:
        col_ab1, col_ab2 = st.columns([1.15, 1.0], gap="large")
        with col_ab1:
            section_header(
                "Ablações de Adaptação (E0, E1, E2, E3 e Ramos M4lin/M4ang)",
                "Desempenho em OOT 2018Q2–Q4 e OOU 2019 (full · semente 202603 · raw).",
            )
            abl_cohort = st.radio(
                "Coorte da ablação",
                ["OOT_2018Q2_Q4_confirmatory", "OOU_2019_all"],
                format_func=lambda c: COHORT_LABELS[c],
                horizontal=True,
                key="tmp_abl_coh",
            )
            abl_models = ["M4_E0", "M4_E1", "controlled_M4", "M4lin", "M4ang", "M4_E3", "M2_E0", "M2_E1", "controlled_M2", "M2_E3"]
            sub_ab = co[
                (co["cohort"] == abl_cohort)
                & (co["size"].astype(str) == "full")
                & (co["seed"] == 202603)
                & (co["variant"] == "raw")
                & (co["model"].isin(abl_models))
            ].copy()
            sub_ab["Estratégia"] = sub_ab["model"].map(lambda m: model_label(m, short=True))
            data_table(
                sub_ab[["Estratégia", "AP", "ap_lift_over_prevalence", "Brier", "brier_skill_score_vs_cohort_climatology"]]
                .rename(
                    columns={
                        "ap_lift_over_prevalence": "AP / Prev.",
                        "brier_skill_score_vs_cohort_climatology": "BSS (Coorte)",
                    }
                )
                .style.format(
                    {"AP": "{:.6f}", "AP / Prev.": "{:.3f}×", "Brier": "{:.6f}", "BSS (Coorte)": "{:+.5f}"}
                )
            )
            st.caption(
                "Nota: E2 corresponde ao protocolo causal amortecido principal (controlled_M2 e controlled_M4, α=0,5). "
                "E3 utiliza estatísticas do próprio lote contemporâneo (cenário transdutivo, não prospectivo individual)."
            )

        with col_ab2:
            section_header(
                "Inferência Formal das Ablações (Família F3 & F5 Defasada)",
                "Contrastes pareados com correção de Holm.",
            )
            f_choice = st.radio(
                "Tabela estatística",
                ["F3_variantes_adaptacao", "F5_atualizacao_defasada"],
                format_func=lambda k: "F3 · Ablações E0/E1/E2/E3 e Ramos" if "F3" in k else "F5 · Atualização Supervisionada Defasada (08.08)",
                horizontal=True,
                key="tmp_f35_choice",
            )
            f_df = table(f_choice)[["contraste", "metrica", "estimativa", "p_holm", "rejeita_H0_holm"]].copy()
            f_labels = {
                "M2_E0": "M2 (E2) vs. M2_E0 (Estático)",
                "M2_E1": "M2 (E2) vs. M2_E1 (Integral)",
                "M4_E0": "M4 (E2) vs. M4_E0 (Estático)",
                "M4_E1": "M4 (E2) vs. M4_E1 (Integral)",
                "angular": "M4 (Ambos) vs. M4ang (Só Angular)",
                "linear": "M4 (Ambos) vs. M4lin (Só Linear)",
            }
            f_df["Contraste"] = f_df["contraste"].map(
                lambda c: f_labels.get(c, f"{model_label(c, short=True)} (Atualizado vs. Fixo)" if f_choice == "F5_atualizacao_defasada" else c)
            )
            f_df["Métrica"] = f_df["metrica"].map({"average_precision": "AP", "brier_score": "Brier Score"}).fillna(f_df["metrica"])
            f_df["Sig. Holm"] = f_df["rejeita_H0_holm"].map({True: "Sim", False: "Não"})
            disp_f = f_df[["Contraste", "Métrica", "estimativa", "p_holm", "Sig. Holm"]].rename(
                columns={"estimativa": "Estimativa (Δ)", "p_holm": "p Holm"}
            )
            data_table(disp_f.style.format({"Estimativa (Δ)": "{:+.6f}", "p Holm": "{:.4f}"}))
            if f_choice == "F5_atualizacao_defasada":
                st.caption(
                    "A atualização supervisionada complementar (08.08) utiliza exclusivamente desfechos maduros de "
                    "OOT 2018Q1 para avaliar OOU 2019Q3–Q4; não dispõe de rótulos da crise de 2020."
                )

    with tab_curves:
        section_header(
            "Curvas Precision-Recall e Diagramas de Confiabilidade Reais (Etapa 08)",
            "Extraídas diretamente dos pacotes verificados 08.02 a 08.06.",
        )
        curve_coh = st.selectbox(
            "Coorte das curvas",
            list(COHORT_LABELS.keys()),
            format_func=lambda c: COHORT_LABELS[c],
            key="tmp_curve_coh",
        )
        cv1, cv2 = st.columns(2, gap="large")
        fig_pr = go.Figure()
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 0.25],
                y=[0, 0.25],
                mode="lines",
                name="Calibração perfeita (y = x)",
                line=dict(color="#64748b", dash="dash"),
            )
        )
        max_axis = 0.08
        for m in (selected_models or CORE)[:6]:
            curves = evaluation_curves(curve_coh, m, variant=variant)
            if not curves:
                continue
            color = MODEL_COLORS.get(m)
            fig_pr.add_trace(
                go.Scatter(
                    x=curves["pr"]["recall"],
                    y=curves["pr"]["precision"],
                    mode="lines",
                    name=model_label(m, short=True),
                    line=dict(color=color, width=2.1),
                )
            )
            pred_c = curves["reliability"]["predicted"]
            obs_c = curves["reliability"]["observed"]
            if pred_c and obs_c:
                max_axis = max(max_axis, float(max(pred_c)), float(max(obs_c)))
            fig_rel.add_trace(
                go.Scatter(
                    x=pred_c,
                    y=obs_c,
                    mode="lines+markers",
                    name=model_label(m, short=True),
                    line=dict(color=color, width=2.1),
                )
            )
        with cv1:
            fig_pr.update_xaxes(title="Recall (Sensibilidade)")
            fig_pr.update_yaxes(title="Precision (Valor Preditivo Positivo)")
            fig_pr.update_layout(title="Curva Precision-Recall")
            chart(fig_pr, height=340, key="tmp_pr_chart")
        with cv2:
            upper = min(1.0, max_axis * 1.12)
            fig_rel.update_xaxes(title="Probabilidade média predita", range=[0, upper])
            fig_rel.update_yaxes(title="Frequência empírica observada", range=[0, upper])
            fig_rel.update_layout(title="Curva de Calibração (Confiabilidade)")
            chart(fig_rel, height=340, key="tmp_rel_chart")
