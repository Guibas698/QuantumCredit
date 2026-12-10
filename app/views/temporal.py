import plotly.express as px
import streamlit as st
from config import CORE, METRICS
from components.design import chart
from services.results import table

def render():
    st.write("Acompanhe as safras de 2016 (OOS), 2018 (OOT) e 2019 (OOU). Os pontos representam trimestres de concessão.")
    frame=table("metricas_trimestrais")
    variant=st.radio("Probabilidades",["raw","sigmoid"],horizontal=True)
    frame=frame[(frame["size"]=="full") & (frame.seed==202603) & (frame.variant==variant)].copy()
    frame["Trimestre"]=frame.partition_quarter.str.split("_").str[-1]
    metrics={**METRICS,"prevalence":"Prevalência","brier_skill_score_vs_cohort_climatology":"BSS · climatologia da coorte",
             "brier_skill_score_vs_historical_prior":"BSS · prior de TRAIN","psi_max":"PSI máximo",
             "wasserstein_mean":"Wasserstein médio","ks_mean":"KS médio"}
    a,b=st.columns([2,1])
    models=a.multiselect("Modelos e ablações",sorted(frame.model.unique()),CORE)
    metric=b.selectbox("Indicador",metrics.keys(),format_func=metrics.get,index=list(metrics).index("prevalence"))
    obs=frame[frame.model.isin(models)].drop_duplicates(["Trimestre","model"]).dropna(subset=[metric]).sort_values("Trimestre")
    if obs.empty: st.info("Indicador indisponível nesta seleção.")
    else: chart(px.line(obs,x="Trimestre",y=metric,color="model",markers=True,labels={metric:metrics[metric],"model":"Modelo"}))
    with st.expander("Como interpretar mudança temporal",expanded=True):
        st.write("PSI, KS e Wasserstein descrevem mudanças nas distribuições dos atributos. A prevalência mede a frequência do evento. Uma mudança nessas séries, isoladamente, é insuficiente para demonstrar mudança na relação entre atributos e desfecho (concept drift).")
        st.write("O BSS compara o erro quadrático com uma referência explícita. Em OOU 2019Q2–Q4, o BSS de controlled_M4 ficou negativo em relação à climatologia da própria coorte. O prior histórico utiliza a prevalência de TRAIN.")
    with st.expander("Ablações E0–E3"):
        st.write("Compare M2_E0, M2_E1 e M2_E3 com controlled_M2 (E2), ou os correspondentes M4. O desenho E3 utiliza o lote corrente e tem interpretação transdutiva.")
        st.dataframe(table("F3_variantes_adaptacao"),hide_index=True,use_container_width=True)
