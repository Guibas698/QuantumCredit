import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from components.design import chart,circuit
from services.results import table

def render():
    from stage03 import numpy_qfm_noncommuting
    sim,noise=st.tabs(["Circuito e observáveis","Sensibilidade ao ruído"])
    with sim:
        a,b=st.columns(2)
        n=a.radio("Largura do circuito",[4,6],index=1,horizontal=True)
        ent=b.toggle("Emaranhamento CNOT",value=True)
        st.caption("Simulação clássica por vetor de estado · QFM_NC_2L com dois anéis CNOT ou controle produto sem emaranhamento.")
        chart(circuit(n,ent))
        st.write("O encoder projeta os atributos pré-processados em ângulos. RY recebe θᵢ + π/4. Após o primeiro anel, RZ recebe θ do fio vizinho e RX reaplica θᵢ. O segundo anel desloca a ordem dos controles. O classificador híbrido combina o ramo clássico com as expectativas Z e ZZ adjacentes.")
        st.markdown("**Entrada angular hipotética (radianos)**")
        cols=st.columns(3)
        angles=[cols[i%3].slider(f"θ{i}",-3.14,3.14,round(0.25*(i+1),2),key=f"theta_{i}") for i in range(n)]
        obs,_=numpy_qfm_noncommuting(np.array([angles]),n,entangle=ent)
        labels=[f"Z{i}" for i in range(n)]+[f"Z{i}Z{i+1}" for i in range(n-1)]
        chart(px.bar(pd.DataFrame({"Observável":labels,"Expectativa":obs[0]}),x="Observável",y="Expectativa",range_y=[-1,1]))
    with noise:
        df=table("sensibilidade_ruido_quantico")
        a,b=st.columns(2)
        cohort=a.selectbox("Coorte",sorted(df.coorte.unique()))
        channel=b.selectbox("Canal",list(df.canal.unique()))
        sub=df[(df.coorte==cohort)&(df.canal==channel)].copy()
        metric=st.selectbox("Medida",["AP_hibrido","Brier_hibrido","pureza_media_tr_rho2","desvio_medio_observaveis_l2_vs_ideal","variancia_media_observaveis"])
        sub["Qubits"]=sub.qubits.astype(str)
        chart(px.line(sub,x="shots" if channel=="finite_shots" else "nivel_ruido",y=metric,color="Qubits",markers=True))
        st.caption("Experimento 08.12 · 64 cenários · matriz densidade Kraus e amostragem finita simuladas em CPU.")
