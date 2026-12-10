"""Módulo 2 — Simulador de Risco Hipotecário com Inferência Real e Raio-X do Pipeline."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.design import MODEL_COLORS, callout, chart, kpi_grid, page_header, pipeline_strip, section_header
from config import (
    CATEGORICAL_SPECS,
    CATEGORY_LABELS,
    EXTRAS,
    NUMERIC_SPECS,
    SYNTHETIC_PRESETS,
    model_label,
)
from services import artifacts, inference

PERIOD_OPTIONS = [
    f"{part} {year}Q{q}"
    for part, year in [("OOT", 2018), ("OOU", 2019), ("OOS", 2016)]
    for q in range(1, 5)
]


def _init_form_state() -> None:
    if "sim_active_preset" not in st.session_state:
        st.session_state["sim_ver"] = 0
        first_name = next(iter(SYNTHETIC_PRESETS))
        _apply_preset_to_state(first_name)


def _apply_preset_to_state(preset_name: str) -> None:
    ver = int(st.session_state.get("sim_ver", 0)) + 1
    st.session_state["sim_ver"] = ver
    preset = SYNTHETIC_PRESETS[preset_name]
    st.session_state["sim_active_preset"] = preset_name
    st.session_state[f"sim_period_{ver}"] = str(preset["period"])
    vals = preset["values"]
    for k, v in vals.items():  # type: ignore[union-attr]
        st.session_state[f"sim_f_{ver}_{k}"] = v
    st.session_state.pop("sim_last_result", None)


def _render_missing_private_instructions(status: dict) -> None:
    info = artifacts.missing_private_instructions()
    tone = "negative" if status["mode"] == "error" else "info"
    title = (
        "Inferência bloqueada por verificação de integridade ou ambiente"
        if status["mode"] == "error"
        else "Simulador em Modo Público — Pacote Privado 08.01 Necessário para Inferência Ao Vivo"
    )
    callout(title, status["detail"], tone=tone)

    st.markdown("#### Como habilitar os estimadores reais da Etapa 08 localmente")
    st.markdown(
        f"""
1. Obtenha o pacote homologado **`{info['filename']}`** gerado pelo notebook `08.01` no Google Drive do projeto (`{info['drive_folder_hint']}`).
2. Coloque o arquivo ZIP (sem precisar descompactar) na pasta local privada ignorada pelo Git:
   - **`{info['target_dir']}`**
   - *(Opcional)* Ou aponte a variável de ambiente `QC_MODEL_ZIP` para o caminho completo do arquivo `.zip`.
3. Assinatura criptográfica SHA-256 exigida pelo inventário oficial:
   - `{info['sha256']}`
4. Recarregue esta página. Não é necessário baixar os datasets brutos (`TRAIN.parquet`, `OOT.parquet`, `OOU.parquet`): o laboratório hidrata a adaptação causal com equivalência numérica exata (`erro 0.0` em IEEE-754) a partir dos momentos agregados verificados dos pacotes `08.04` e `08.06`.
        """
    )


def _num_widget(col, key: str) -> float | int:
    ver = int(st.session_state.get("sim_ver", 0))
    spec = NUMERIC_SPECS[key]
    is_int = isinstance(spec["default"], int)
    state_key = f"sim_f_{ver}_{key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = spec["default"]
    if is_int:
        return int(
            col.number_input(
                str(spec["label"]),
                min_value=int(spec["min"]),
                max_value=int(spec["max"]),
                step=int(spec["step"]),
                help=str(spec["help"]),
                key=state_key,
            )
        )
    return float(
        col.number_input(
            str(spec["label"]),
            min_value=float(spec["min"]),
            max_value=float(spec["max"]),
            step=float(spec["step"]),
            format="%.3f" if key == "oeir" else "%.1f",
            help=str(spec["help"]),
            key=state_key,
        )
    )


def _cat_widget(col, key: str, valid_options: list[str]) -> str:
    ver = int(st.session_state.get("sim_ver", 0))
    spec = CATEGORICAL_SPECS[key]
    labels_map = CATEGORY_LABELS.get(key, {})
    state_key = f"sim_f_{ver}_{key}"
    if state_key not in st.session_state or st.session_state[state_key] not in valid_options:
        st.session_state[state_key] = spec["default"] if spec["default"] in valid_options else valid_options[0]
    return str(
        col.selectbox(
            str(spec["label"]),
            options=valid_options,
            format_func=lambda v: labels_map.get(v, v),
            help=str(spec["help"]),
            key=state_key,
        )
    )


def render(status: dict) -> None:
    page_header(
        kicker="Módulo 02 · Inferência Experimental Sob Demanda",
        title="Simulador Acadêmico de Risco Hipotecário",
        subtitle=(
            "Simule um contrato hipotecário hipotético utilizando exclusivamente os atributos reais de pré-concessão "
            "do protocolo FM12 Red e compare as probabilidades estimadas pelos modelos clássicos e híbridos "
            "quântico-clássicos (escala integral · semente 202603)."
        ),
        badges=[
            ("Escopo Estritamente Acadêmico · Sem Decisão de Concessão", "warning"),
            ("Evento: 90+ Dias de Atraso em até 12 Meses", "cyan"),
            ("Carregamento Sob Demanda (@lru_cache)", ""),
        ],
    )

    if not status.get("ready"):
        _render_missing_private_instructions(status)
        return

    _init_form_state()
    meta = inference.schema_metadata()
    avail_models = set(inference.available_full_models())
    avail_extras = [m for m in EXTRAS if m in avail_models]

    # Seletor rápido de perfis sintéticos pré-preenchidos
    section_header(
        "Perfis Sintéticos de Referência",
        "Carregue um cenário hipotecário típico para preencher o formulário ou ajuste livremente cada atributo abaixo.",
    )
    p_cols = st.columns([2.2, 1.0])
    chosen_preset = p_cols[0].selectbox(
        "Cenário pré-configurado",
        list(SYNTHETIC_PRESETS.keys()),
        index=list(SYNTHETIC_PRESETS.keys()).index(st.session_state["sim_active_preset"]),
        key="sim_preset_picker",
    )
    if p_cols[1].button("Aplicar perfil selecionado", use_container_width=True):
        _apply_preset_to_state(chosen_preset)
        st.rerun()
    st.caption(str(SYNTHETIC_PRESETS[chosen_preset]["subtitle"]))

    ver = int(st.session_state.get("sim_ver", 0))
    period_key = f"sim_period_{ver}"

    # Formulário estruturado nos 5 grupos exigidos
    values: dict[str, object] = {}
    with st.form(f"mortgage_simulation_form_{ver}"):
        st.markdown("##### 1. Perfil Financeiro do Mutuário")
        g1 = st.columns(4)
        values["credit_score"] = _num_widget(g1[0], "credit_score")
        values["debt_to_income"] = _num_widget(g1[1], "debt_to_income")
        values["single_borrower"] = _cat_widget(g1[2], "single_borrower", meta["categories"]["single_borrower"])
        values["first_time_homebuyer"] = _cat_widget(
            g1[3], "first_time_homebuyer", meta["categories"]["first_time_homebuyer"]
        )

        st.markdown("##### 2. Características do Financiamento")
        g2a = st.columns(3)
        values["original_amount"] = _num_widget(g2a[0], "original_amount")
        values["oeir"] = _num_widget(g2a[1], "oeir")
        values["loan_term"] = _num_widget(g2a[2], "loan_term")
        g2b = st.columns(3)
        values["oloan_to_value"] = _num_widget(g2b[0], "oloan_to_value")
        values["cloan_to_value"] = _num_widget(g2b[1], "cloan_to_value")
        values["mortgage_insurance"] = _num_widget(g2b[2], "mortgage_insurance")

        st.markdown("##### 3. Características do Imóvel")
        g3 = st.columns(3)
        values["property_type"] = _cat_widget(g3[0], "property_type", meta["categories"]["property_type"])
        values["occupancy_status"] = _cat_widget(g3[1], "occupancy_status", meta["categories"]["occupancy_status"])
        values["number_of_units"] = _num_widget(g3[2], "number_of_units")

        st.markdown("##### 4. Informações da Concessão & 5. Contexto Temporal")
        g4 = st.columns([1.0, 1.0, 1.1])
        values["loan_purpose"] = _cat_widget(g4[0], "loan_purpose", meta["categories"]["loan_purpose"])
        values["origination_channel"] = _cat_widget(
            g4[1], "origination_channel", meta["categories"]["origination_channel"]
        )
        if period_key not in st.session_state or st.session_state[period_key] not in PERIOD_OPTIONS:
            st.session_state[period_key] = "OOT 2018Q3"
        selected_period = g4[2].selectbox(
            "Safra e trimestre de avaliação",
            options=PERIOD_OPTIONS,
            help="Define a janela histórica estritamente anterior utilizada na adaptação não supervisionada causal (M2, M4 e controles adaptativos).",
            key=period_key,
        )

        selected_extras = st.multiselect(
            "Controles adicionais opcionais para comparação (full · semente 202603)",
            options=avail_extras,
            default=[m for m in ("controlled_R4a", "controlled_R5a") if m in avail_extras],
            format_func=lambda m: model_label(m, short=False),
        )

        run_btn = st.form_submit_button(
            "Executar Simulação Científica nos Modelos M1–M4",
            type="primary",
            use_container_width=True,
        )

    # Executa automaticamente na primeira abertura ou ao submeter
    if run_btn or "sim_last_result" not in st.session_state:
        part, quarter = selected_period.split()
        try:
            with st.spinner("Executando pipeline pré-concessão, circuito QFM_NC_2L e inferência calibrada…"):
                res = inference.simulate_contract(values, part, quarter, selected_extras)
                res["period_label"] = selected_period
                st.session_state["sim_last_result"] = res
        except Exception as exc:
            callout("Erro durante a validação ou inferência do contrato", str(exc), tone="negative")
            return

    res = st.session_state["sim_last_result"]
    df_pred: pd.DataFrame = res["predictions"]
    src = res["source"]
    q_ref = res["quarter_ref"]

    for w in res.get("warnings", []):
        st.warning(w)

    # Resumo hierárquico dos 4 modelos fatoriais principais
    section_header(
        f"Estimativas de Probabilidade — Coorte {res['period_label']}",
        "As probabilidades reportam risco estimado de inadimplência em 12 meses; não constituem score comercial nem recomendação de aprovação/rejeição.",
    )

    core_rows = df_pred[df_pred["code"].str.startswith("controlled_M")].set_index("code")
    cards = []
    for code, tone in [
        ("controlled_M1", "neutral"),
        ("controlled_M2", ""),
        ("controlled_M3", ""),
        ("controlled_M4", "positive"),
    ]:
        if code in core_rows.index:
            r = core_rows.loc[code]
            delta_pp = float(r["Δ vs M1 (p.p. · Original)"])
            delta_txt = "Referência estática basal" if code == "controlled_M1" else f"Δ vs. M1: {delta_pp:+.3f} p.p. (original)"
            cards.append(
                {
                    "label": str(r["Modelo"]),
                    "value": f"{100.0 * float(r['Original']):.2f}%",
                    "sub": f"Calibrada (sigmoide): {100.0 * float(r['Calibrada']):.2f}% · {delta_txt}",
                    "tone": tone,
                }
            )
    kpi_grid(cards)

    # Proveniência temporal causal
    hist_desc = (
        f"Janela histórica causal utilizada: <b>{src[0]} · {src[1]}</b> ({res['history_mode']}). "
        "Nenhum desfecho ou covariável contemporânea do próprio trimestre avaliado foi consultado."
        if src
        else "Avaliação em <b>OOS 2016</b>: sem trimestre anterior externo; momentos mantidos na referência congelada de <b>TRAIN 2016</b>."
    )
    prev_note = (
        f" Prevalência observada na população real de {res['period_label']}: "
        f"<b>{100.0 * float(q_ref['prevalence']):.2f}%</b> ({int(q_ref['positives']):,} eventos em {int(q_ref['n']):,} contratos)."
        if q_ref
        else ""
    )
    callout("Rastreabilidade Temporal e Calibração", hist_desc + prev_note, tone="info")

    # Gráfico comparativo e tabela lado a lado
    c_chart, c_table = st.columns([1.15, 1.0], gap="large")
    with c_chart:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Probabilidade Original (raw · confirmatória)",
                x=df_pred["Modelo"],
                y=100.0 * df_pred["Original"],
                marker_color=[MODEL_COLORS.get(c, "#22d3ee") for c in df_pred["code"]],
                hovertemplate="<b>%{x}</b><br>Original: %{y:.3f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Probabilidade Calibrada (sigmoide Platt 2016Q4)",
                x=df_pred["Modelo"],
                y=100.0 * df_pred["Calibrada"],
                marker_color="rgba(148, 163, 184, 0.42)",
                marker_line=dict(color="#cbd5e1", width=1.2),
                hovertemplate="<b>%{x}</b><br>Calibrada: %{y:.3f}%<extra></extra>",
            )
        )
        if q_ref:
            prev_pct = 100.0 * float(q_ref["prevalence"])
            fig.add_trace(
                go.Scatter(
                    x=df_pred["Modelo"],
                    y=[prev_pct] * len(df_pred),
                    mode="lines",
                    name=f"Prevalência do trimestre ({prev_pct:.2f}%)",
                    line=dict(color="#f59e0b", width=1.8, dash="dot"),
                )
            )
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Probabilidade estimada (%)", ticksuffix="%")
        chart(fig, height=340, key="sim_comp_chart")

    with c_table:
        disp = df_pred[
            ["Modelo", "Regime", "Original", "Calibrada", "Δ vs M1 (p.p. · Original)", "Tempo (ms)"]
        ].copy()
        st.dataframe(
            disp.style.format(
                {
                    "Original": "{:.3%}",
                    "Calibrada": "{:.3%}",
                    "Δ vs M1 (p.p. · Original)": "{:+.4f}",
                    "Tempo (ms)": "{:.2f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    # Explicação das etapas de processamento + Raio-X ao vivo deste contrato!
    section_header(
        "Raio-X das Etapas de Processamento deste Contrato",
        "Inspeção interna real da transformação de controlled_M3 (estático) vs. controlled_M4 (adaptativo causal).",
    )
    xray = res["xray"]
    pipeline_strip(
        [
            ("Etapa 1", "Pré-processamento", "9 numéricos (mediana + z-score) + 6 categóricos one-hot (28 cols)", False),
            ("Etapa 2", "Ramo Linear", "Adaptação causal suavizada (α=0,5) nos 9 atributos contínuos", False),
            ("Etapa 3", "Projeção PCA", "Compressão ortogonal ajustada em TRAIN para 6 componentes", False),
            ("Etapa 4", "Codificação Angular", f"θ ∈ (-π, π)⁶ via arctan · Saturados |θ|>2: {xray['saturated_count_adapted']}/6", True),
            ("Etapa 5", "Circuito QFM_NC_2L", "6 qubits · 30 portas (RY, RZ, RX + 2 anéis CNOT) em CPU", True),
            ("Etapa 6", "Classificador L2", "Concatena 28 features clássicas + 11 observáveis ⟨Z⟩, ⟨ZZ⟩", False),
        ]
    )

    t_ang, t_obs, t_num = st.tabs(
        [
            "Codificação Angular (Estática vs. Adaptativa)",
            "Observáveis Quânticos ⟨Z⟩ e ⟨ZZ⟩",
            "Perfil Numérico Padronizado (z-score)",
        ]
    )
    with t_ang:
        q_idx = [f"θ{i} (PCA {i+1})" for i in range(len(xray["theta_static"]))]
        fig_th = go.Figure()
        fig_th.add_trace(
            go.Bar(name="M3 · Ângulo Estático (rad)", x=q_idx, y=xray["theta_static"], marker_color="#a78bfa")
        )
        fig_th.add_trace(
            go.Bar(name="M4 · Ângulo Adaptado Causal (rad)", x=q_idx, y=xray["theta_adapted"], marker_color="#22d3ee")
        )
        fig_th.add_hline(y=2.0, line_dash="dot", line_color="#f59e0b", annotation_text="Limiar de saturação (+2 rad)")
        fig_th.add_hline(y=-2.0, line_dash="dot", line_color="#f59e0b")
        fig_th.update_layout(barmode="group")
        fig_th.update_yaxes(title="Ângulo de rotação (radianos)", range=[-3.25, 3.25])
        chart(fig_th, height=270, key="sim_xray_theta")

    with t_obs:
        fig_ob = go.Figure()
        fig_ob.add_trace(
            go.Bar(name="M3 · Observáveis Estáticos", x=xray["obs_labels"], y=xray["obs_static"], marker_color="#a78bfa")
        )
        fig_ob.add_trace(
            go.Bar(name="M4 · Observáveis Adaptados", x=xray["obs_labels"], y=xray["obs_adapted"], marker_color="#22d3ee")
        )
        fig_ob.update_layout(barmode="group")
        fig_ob.update_yaxes(title="Valor esperado Hermitiano ∈ [-1, 1]", range=[-1.05, 1.05])
        chart(fig_ob, height=270, key="sim_xray_obs")

    with t_num:
        df_z = pd.DataFrame(
            {
                "Atributo": [NUMERIC_SPECS[c]["label"] for c in xray["num_cols"]],
                "z-score Estático (vs. TRAIN 2016)": xray["linear_static"],
                "z-score Adaptado Causal (M2/M4)": xray["linear_adapted"],
            }
        )
        st.dataframe(
            df_z.style.format(
                {
                    "z-score Estático (vs. TRAIN 2016)": "{:+.3f}",
                    "z-score Adaptado Causal (M2/M4)": "{:+.3f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
