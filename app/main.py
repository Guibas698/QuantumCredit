import streamlit as st
from config import ROOT
from services import inference
from views import dashboard, quantum, risk, science, temporal

st.set_page_config(page_title="QuantumCredit · Credit Risk Lab",page_icon="◈",layout="wide")
st.markdown("<style>"+(ROOT/"app/assets/lab.css").read_text(encoding="utf8")+"</style>",unsafe_allow_html=True)
pages={"Dashboard científico":dashboard.render,"Simulador de risco":risk.render,
       "Laboratório temporal":temporal.render,"Laboratório quântico":quantum.render,
       "Resultados científicos":science.render}
with st.sidebar:
    st.markdown('<div class="labbrand"><span>Q</span>QuantumCredit</div>',unsafe_allow_html=True)
    selected=st.radio("Credit Risk Lab",list(pages))
    st.divider()
    full=False
    reason=""
    if inference.prerequisites():
        try:
            with st.spinner("Conferindo modelos privados…"):
                inference.models()
            full=True
        except (ValueError, OSError, ImportError, KeyError) as exc:
            reason=str(exc)
    st.caption("Modo completo · inferência privada" if full else "Demonstração pública · dados agregados")
    if reason: st.warning(reason)
    st.caption("FM12 Red · Freddie Mac\n\nProtocolo v1.1 · Emenda v1.2")
st.title(selected)
if selected=="Dashboard científico":
    st.write("Credit Risk Lab acompanha a inadimplência hipotecária e compara modelos clássicos, quânticos simulados e híbridos entre safras.")
if selected=="Simulador de risco":
    risk.render(full)
else:
    pages[selected]()
