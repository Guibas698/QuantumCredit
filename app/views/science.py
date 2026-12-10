import plotly.graph_objects as go
import streamlit as st
from components.design import chart
from services.results import table,questions

def render():
    st.write("Cinco dos oito contrastes atingiram superioridade em Brier e não inferioridade em AP. Nenhum demonstrou superioridade em AP após Holm. A interação foi classificada como inferioridade e o critério conjunto de especificidade quântica ficou fora do limiar definido.")
    f=table("inferencia_confirmatoria_F1")
    metric=st.radio("Desfecho confirmatório",["average_precision","brier_score"],horizontal=True)
    d=f[f.metrica==metric].copy()
    st.subheader("Efeito orientado e intervalo de confiança de 95%")
    fig=go.Figure(go.Scatter(x=d.estimativa_orientada,y=d.contraste.str.split("_").str[0],mode="markers",
        error_x=dict(type="data",array=d.ic95_sup-d.estimativa_orientada,arrayminus=d.estimativa_orientada-d.ic95_inf,symmetric=False),
        text=d.contraste,hovertemplate="%{text}<br>Δ %{x:.7f}<extra></extra>"))
    fig.add_vline(x=0,line_color="#758798")
    fig.add_vline(x=-float(d.margem_v1_2.iloc[0]),line_dash="dot",line_color="#ecb276")
    chart(fig)
    st.caption("Valores positivos favorecem o primeiro termo do contraste. A linha pontilhada indica o limite de não inferioridade (−δ).")
    st.dataframe(d,hide_index=True,use_container_width=True)
    titles=["Informação preditiva quântica","Degradação temporal","Adaptação causal","Interação fatorial","Custo computacional"]
    for (code,answer),title in zip(questions(),titles,strict=True):
        with st.expander(f"{code} · {title}"): st.write(answer)
    with st.expander("Comparações com controles clássicos"):
        st.dataframe(table("F2_controles_estaticos"),hide_index=True,use_container_width=True)
