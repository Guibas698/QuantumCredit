import plotly.express as px
import streamlit as st
from components.design import chart
from config import CORE, METRICS, INVENTORY
from services.results import table

def render():
    co = table("metricas_coortes")
    qt = table("metricas_trimestrais")
    train = table("metricas_treino_oof")
    pop = qt.query("model == 'controlled_M1' and size == 'full' and variant == 'raw'").drop_duplicates("partition_quarter")
    tr = train.query("model == 'controlled_M1' and size == 'full'").iloc[0]
    total = int(tr.n_train + pop.n.sum())
    positives = int(tr.positives_train + pop.positives.sum())
    a,b,c,d = st.columns(4)
    for col,label,value in [(a,"Contratos analisados",f"{total:,}".replace(",",".")),(b,"Inadimplência",f"{100*positives/total:.2f}%"),
                            (c,"Modelos do treino 08.01",train.model.nunique()),(d,"Experimentos concluídos",len(INVENTORY))]:
        col.metric(label,value)
    st.caption(f"TRAIN, OOS, OOT e OOU · {positives:,} positivos e {total-positives:,} negativos. Evento: três ou mais parcelas em atraso nos primeiros 12 meses.")
    st.subheader("Comparação de modelos")
    level=st.radio("Resolução temporal",["Coorte","Trimestre"],horizontal=True)
    frame,period=(co,"cohort") if level=="Coorte" else (qt,"partition_quarter")
    a,b,c,d=st.columns([2,1,1,1])
    periods=sorted(frame[period].unique())
    default="OOT_2018Q2_Q4_confirmatory"
    cohort=a.selectbox("Período",periods,index=periods.index(default) if default in periods else 0)
    size=b.selectbox("Escala",["full","50000","25000"])
    seed=c.selectbox("Semente",sorted(frame.seed.unique()))
    variant=d.selectbox("Probabilidade",["raw","sigmoid"])
    filt=frame[(frame[period]==cohort)&(frame["size"].astype(str)==size)&(frame.seed==seed)&(frame.variant==variant)]
    options=sorted(filt.model.unique())
    names=st.multiselect("Modelos · controlled_ identifica o desenho controlado",options,default=[m for m in CORE if m in options] or options[:4])
    metric=st.selectbox("Métrica",list(METRICS),format_func=METRICS.get)
    sub=filt[filt.model.isin(names)].drop_duplicates("model")
    if sub.empty: st.info("Selecione uma combinação disponível.")
    else:
        chart(px.bar(sub,x=metric,y="model",orientation="h",color_discrete_sequence=["#48d6c9"],labels={metric:METRICS[metric],"model":"Modelo"}))
        st.dataframe(sub[["model",*METRICS,"n","positives"]],hide_index=True,use_container_width=True)
    with st.expander("Custos de execução no Colab"):
        st.dataframe(table("custos_computacionais")[["task","wall_seconds","peak_rss_mib"]],hide_index=True,use_container_width=True)
