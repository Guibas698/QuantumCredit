"""Componentes visuais reutilizáveis e padronização gráfica Plotly do Credit Risk Lab."""
from __future__ import annotations

import html
import inspect
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

STRETCH_KW: dict[str, Any] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)


def data_table(data: Any) -> None:
    """Renderiza tabela padronizada ocupando a largura total sem avisos de depreciação."""
    st.dataframe(data, hide_index=True, **STRETCH_KW)

PALETTE = [
    "#22d3ee",  # Ciano principal (M4 / destaque)
    "#60a5fa",  # Azul claro (M2)
    "#94a3b8",  # Ardósia (M1 basal)
    "#a78bfa",  # Violeta técnico (M3)
    "#10b981",  # Esmeralda semântico
    "#f59e0b",  # Âmbar semântico
    "#f472b6",  # Rosa analítico (controles)
]

MODEL_COLORS: dict[str, str] = {
    "controlled_M1": "#94a3b8",
    "controlled_M2": "#60a5fa",
    "controlled_M3": "#a78bfa",
    "controlled_M4": "#22d3ee",
    "M1": "#64748b",
    "M2": "#3b82f6",
    "M3": "#8b5cf6",
    "M4": "#06b6d4",
    "controlled_R4a": "#f59e0b",
    "controlled_R5a": "#10b981",
    "controlled_R7a": "#f472b6",
    "controlled_R3s": "#eab308",
}


def page_header(
    kicker: str,
    title: str,
    subtitle: str,
    badges: Sequence[tuple[str, str]] | None = None,
) -> None:
    badge_html = ""
    if badges:
        spans = "".join(
            f'<span class="qc-badge {html.escape(tone)}">{html.escape(text)}</span>'
            for text, tone in badges
        )
        badge_html = f'<div class="qc-badge-row">{spans}</div>'
    st.markdown(
        f"""
        <div class="qc-hero">
            <div class="qc-kicker">{html.escape(kicker)}</div>
            <div class="qc-hero-title">{html.escape(title)}</div>
            <p class="qc-hero-sub">{html.escape(subtitle)}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_grid(items: Iterable[Mapping[str, str]]) -> None:
    cards = []
    for item in items:
        tone = html.escape(item.get("tone", ""))
        label = html.escape(str(item["label"]))
        value = html.escape(str(item["value"]))
        sub = html.escape(str(item.get("sub", "")))
        cards.append(
            f'<div class="qc-kpi-card {tone}">'
            f'<div class="qc-kpi-label">{label}</div>'
            f'<div class="qc-kpi-value">{value}</div>'
            f'<div class="qc-kpi-sub">{sub}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="qc-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(title: str, body: str, tone: str = "info") -> None:
    st.markdown(
        f"""
        <div class="qc-callout {html.escape(tone)}">
            <div class="qc-callout-title">{html.escape(title)}</div>
            <div class="qc-callout-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<p class="qc-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="qc-section-hdr">
            <h3 class="qc-section-title">{html.escape(title)}</h3>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_strip(steps: Sequence[tuple[str, str, str, bool]]) -> None:
    blocks = []
    for tag, title, desc, is_quantum in steps:
        q_cls = "quantum" if is_quantum else ""
        blocks.append(
            f'<div class="qc-step {q_cls}">'
            f'<div class="qc-step-num">{html.escape(tag)}</div>'
            f'<div class="qc-step-title">{html.escape(title)}</div>'
            f'<div class="qc-step-desc">{html.escape(desc)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="qc-pipeline">{"".join(blocks)}</div>', unsafe_allow_html=True)


def chart(fig: go.Figure, height: int | None = None, key: str | None = None) -> None:
    layout_kwargs: dict[str, object] = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 30, 47, 0.45)",
        colorway=PALETTE,
        margin=dict(l=52, r=26, t=42, b=40),
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#cbd5e1", size=12),
        title_font=dict(size=14, color="#f1f5f9"),
        hoverlabel=dict(bgcolor="#0b1623", bordercolor="#2b4c6b", font_size=12, font_color="#f1f5f9"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color="#cbd5e1"),
        ),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#1c3147", zerolinecolor="#2b4c6b", linecolor="#1e354d", automargin=True)
    fig.update_yaxes(gridcolor="#1c3147", zerolinecolor="#2b4c6b", linecolor="#1e354d", automargin=True)
    chart_kw: dict[str, Any] = (
        {"width": "stretch"}
        if "width" in inspect.signature(st.plotly_chart).parameters
        else {"use_container_width": True}
    )
    st.plotly_chart(fig, theme=None, key=key, **chart_kw)


def circuit_diagram(
    n_qubits: int = 6,
    entangle: bool = True,
    angles: Sequence[float] | None = None,
) -> go.Figure:
    """Diagrama interativo fiel à arquitetura QFM_NC_2L (ou variante produto sem emaranhamento)."""
    fig = go.Figure()
    c1_start = 2.0
    rz_x = c1_start + (n_qubits if entangle else 0.8) + 0.6
    rx_x = rz_x + 1.1
    c2_start = rx_x + 1.0
    meas_z_x = c2_start + (n_qubits if entangle else 0.8) + 0.7
    meas_zz_x = meas_z_x + 1.15
    total_x = meas_zz_x + 1.45

    stages = [
        (0.45, rz_x - 0.35, "Camada 1 · RY + Anel CNOT 1", "rgba(34, 211, 238, 0.045)"),
        (rz_x - 0.25, meas_z_x - 0.45, "Camada 2 · Re-uploading (RZ, RX) + Anel CNOT 2", "rgba(96, 165, 250, 0.045)"),
        (meas_z_x - 0.35, total_x - 0.35, "Medição (Z, ZZ)", "rgba(16, 185, 129, 0.05)"),
    ]
    for x0, x1, label, fill in stages:
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=-0.56,
            y1=n_qubits - 0.42,
            fillcolor=fill,
            line=dict(color="#1e354d", width=1),
            layer="below",
        )
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=-0.92,
            text=label,
            showarrow=False,
            font=dict(size=11, color="#cbd5e1"),
        )

    for w in range(n_qubits):
        fig.add_shape(
            type="line",
            x0=0.1,
            x1=meas_zz_x,
            y0=w,
            y1=w,
            line=dict(color="#35526e", width=1.6),
            layer="below",
        )

    th = list(angles) if angles is not None and len(angles) == n_qubits else [0.25 * (i + 1) for i in range(n_qubits)]

    gate_specs = [
        (1.0, "RY", "#0e7490", "#ecfeff", [f"RY(θ{i} + π/4) = {th[i] + np.pi / 4:+.3f} rad" for i in range(n_qubits)]),
        (rz_x, "RZ", "#1e3a8a", "#dbeafe", [f"RZ(θ{(i + 1) % n_qubits}) = {th[(i + 1) % n_qubits]:+.3f} rad (fio vizinho)" for i in range(n_qubits)]),
        (rx_x, "RX", "#3b0764", "#f3e8ff", [f"RX(θ{i}) = {th[i]:+.3f} rad (re-uploading)" for i in range(n_qubits)]),
    ]
    for gx, gtext, gcolor, tcolor, hovers in gate_specs:
        fig.add_trace(
            go.Scatter(
                x=[gx] * n_qubits,
                y=list(range(n_qubits)),
                mode="markers+text",
                text=[gtext] * n_qubits,
                customdata=hovers,
                marker=dict(symbol="square", size=30, color=gcolor, line=dict(color="#38bdf8", width=1)),
                textfont=dict(color=tcolor, size=10.5, family="Segoe UI, sans-serif"),
                hovertemplate="Qubit q%{y}<br>%{customdata}<extra></extra>",
                showlegend=False,
            )
        )

    if entangle:
        for ring_idx, (offset, shift, color) in enumerate([(c1_start, 0, "#22d3ee"), (c2_start, 1, "#60a5fa")], start=1):
            for j in range(n_qubits):
                ctrl = (j + shift) % n_qubits
                targ = (j + shift + 1) % n_qubits
                xpos = offset + j * 0.88
                fig.add_trace(
                    go.Scatter(
                        x=[xpos, xpos],
                        y=[ctrl, targ],
                        mode="lines+markers",
                        line=dict(color=color, width=2),
                        marker=dict(
                            symbol=["circle", "circle-cross"],
                            size=[8, 15],
                            color=[color, "#0b1623"],
                            line=dict(color=color, width=2),
                        ),
                        hovertemplate=f"Anel CNOT {ring_idx} · Porta {j + 1}<br>Controle q{ctrl} → Alvo q{targ}<extra></extra>",
                        showlegend=False,
                    )
                )

    fig.add_trace(
        go.Scatter(
            x=[meas_z_x] * n_qubits,
            y=list(range(n_qubits)),
            mode="markers+text",
            text=[f"⟨Z{i}⟩" for i in range(n_qubits)],
            marker=dict(symbol="square", size=30, color="#064e3b", line=dict(color="#10b981", width=1.2)),
            textfont=dict(color="#d1fae5", size=9.5),
            hovertemplate="Observável local de 1 corpo: ⟨Z%{y}⟩ ∈ [-1, 1]<extra></extra>",
            showlegend=False,
        )
    )

    zz_y = [i + 0.5 for i in range(n_qubits - 1)]
    for i in range(n_qubits - 1):
        fig.add_shape(
            type="line",
            x0=meas_zz_x,
            x1=meas_zz_x,
            y0=i,
            y1=i + 1,
            line=dict(color="#10b981", width=1.5, dash="dot"),
        )
    fig.add_trace(
        go.Scatter(
            x=[meas_zz_x] * (n_qubits - 1),
            y=zz_y,
            mode="markers+text",
            text=[f"ZZ{i}{i+1}" for i in range(n_qubits - 1)],
            marker=dict(symbol="diamond", size=24, color="#065f46", line=dict(color="#34d399", width=1.2)),
            textfont=dict(color="#ecfdf5", size=8.5),
            hovertemplate="Correlação longitudinal adjacente: ⟨Z_i Z_{i+1}⟩ ∈ [-1, 1]<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=175 + 44 * n_qubits,
        margin=dict(l=72, r=24, t=22, b=16),
        plot_bgcolor="rgba(11, 22, 35, 0.65)",
    )
    fig.update_xaxes(visible=False, range=[0, total_x])
    fig.update_yaxes(
        tickvals=list(range(n_qubits)),
        ticktext=[f"|q{i}⟩ = |0⟩" for i in range(n_qubits)],
        range=[n_qubits - 0.22, -1.32],
        gridcolor="rgba(0,0,0,0)",
    )
    return fig
