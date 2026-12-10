"""Ponto de entrada da aplicação local QuantumCredit — Credit Risk Lab (Etapa 09)."""
from __future__ import annotations

import html
import streamlit as st

from components.design import callout
from config import KEY, ROOT
from services import inference
from views import dashboard, quantum, risk, science, temporal

st.set_page_config(
    page_title="QuantumCredit — Credit Risk Lab",
    page_icon="Q",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = ROOT / "app" / "assets" / "lab.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf8')}</style>", unsafe_allow_html=True)

MODULES = {
    "Visão geral": "Módulo 1 · Síntese executiva e modelos",
    "Simulador de risco": "Módulo 2 · Inferência hipotecária ao vivo",
    "Laboratório temporal": "Módulo 3 · Safras 2016–2019 e BSS",
    "Laboratório quântico": "Módulo 4 · QFM_NC_2L e ruído 08.12",
    "Resultados científicos": "Módulo 5 · Contrastes C1–C8 e RQ1–RQ5",
}

status = inference.runtime_status()
disc = status["discovery"]

with st.sidebar:
    st.markdown(
        """
        <div class="qc-brand">
            <div class="qc-brand-mark">QC</div>
            <div>
                <div class="qc-brand-title">QuantumCredit</div>
                <div class="qc-brand-sub">Credit Risk Lab</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected = st.radio(
        "Navegação científica",
        options=list(MODULES.keys()),
        format_func=lambda k: k,
        label_visibility="collapsed",
    )
    st.caption(MODULES[selected])

    st.markdown(
        f"""
        <div class="qc-mode-box {html.escape(status['mode'])}">
            <div class="qc-mode-label">{html.escape(status['badge'])}</div>
            <div class="qc-mode-desc">{html.escape(status['detail'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Diagnóstico local de artefatos", expanded=False):
        st.caption(f"**Manifesto v1.2:** `{KEY[:16]}…` ({'OK' if disc.manifest_key_ok else 'ERRO'})")
        st.caption(f"**Pacotes públicos:** `{disc.public_zips_present}/{disc.public_zips_expected}` presentes")
        if disc.private_zip_path:
            st.caption(f"**Pacote 08.01:** `{disc.private_zip_path.name}` (SHA-256 verificado)")
            st.caption(f"**Origem:** `{disc.private_zip_path.parent}`")
        else:
            st.caption("**Pacote 08.01:** ausente / modo público")
        st.caption(f"**Runtime:** `{status['abi_msg']}`")
        if disc.skipped_mismatched_candidates:
            st.caption(f"**Candidatos parciais ignorados:** {len(disc.skipped_mismatched_candidates)}")

    st.divider()
    st.caption("Freddie Mac FM12 Red · 1.473.200 contratos\n\nEtapa 08 Homologada · Execução Local CPU")

# Isolamento de falhas por módulo para que um erro localizado nunca derrube a aplicação inteira
try:
    if selected == "Visão geral":
        dashboard.render()
    elif selected == "Simulador de risco":
        risk.render(status)
    elif selected == "Laboratório temporal":
        temporal.render()
    elif selected == "Laboratório quântico":
        quantum.render()
    elif selected == "Resultados científicos":
        science.render()
except Exception as exc:
    callout(
        f"Falha isolada ao renderizar o módulo '{selected}'",
        f"O sistema interceptou uma exceção localizada sem interromper os demais módulos: "
        f"<code>{html.escape(type(exc).__name__)}: {html.escape(str(exc))}</code>",
        tone="negative",
    )
