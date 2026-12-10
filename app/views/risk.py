import plotly.express as px
import streamlit as st
from components.design import chart
from config import CORE, EXTRAS
from services import inference

def render(full):
    st.write("Estime a probabilidade experimental de três ou mais parcelas em atraso em até 12 meses após a concessão. Uso acadêmico, sem validação para decisões financeiras reais.")
    if not full:
        st.info("A inferência requer o ZIP privado do 08.01 e o cache stage08_private. Consulte o modo completo no README. Os resultados agregados estão disponíveis nos outros módulos.")
        return
    opts=inference.categories()
    scenario=st.radio("Exemplo hipotético",["Hipoteca A","Hipoteca B"],horizontal=True)
    values={}
    with st.form("contrato_"+scenario):
        columns=st.columns(3)
        override={"credit_score":650,"debt_to_income":42.0,"oloan_to_value":90.0,"cloan_to_value":90.0,"mortgage_insurance":25.0}
        for i,(key,(label,default)) in enumerate(inference.FIELDS.items()):
            value=override.get(key,default) if scenario=="Hipoteca B" else default
            values[key]=columns[i%3].number_input(label,value=value,min_value=type(value)(0))
        for i,(key,label) in enumerate(inference.CATEGORIES.items()):
            values[key]=columns[i%3].selectbox(label,opts[key])
        period=st.selectbox("Safra e trimestre de referência",
            [f"{part} {year}Q{q}" for part,year in [("OOT",2018),("OOU",2019),("OOS",2016)] for q in range(1,5)])
        labels={"controlled_R3s":"Quântico isolado · controlado", "controlled_R4a":"RBF · controlado",
                "controlled_R5a":"Polinomial · controlado","controlled_R7a":"Sem emaranhamento · controlado",
                "R4a":"RBF · otimizado", "R5a":"Polinomial · otimizado"}
        extras=st.multiselect("Comparações adicionais (full · 202603)", EXTRAS, format_func=labels.get)
        submit=st.form_submit_button("Estimar probabilidades",type="primary")
    if submit:
        part,q=period.split()
        from stage04 import history_source
        source=history_source(part,q)
        st.caption("Histórico adaptativo: "+(" · ".join(source) if source else "referência de TRAIN do pipeline congelado")+" · Probabilidade calibrada por sigmoide da Etapa 08.")
        try:
            result=inference.estimate(values,part,q,CORE+extras)
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Inferência indisponível para esta seleção. {error}")
            return
        result["Diferença vs. M1 (p.p., original)"]=100*(result.Original-result.Original.iloc[0])
        long=result.melt("Modelo",["Original","Calibrada"],var_name="Variante",value_name="Probabilidade")
        fig=px.bar(long,x="Modelo",y="Probabilidade",color="Variante",barmode="group")
        fig.update_yaxes(tickformat=".1%")
        chart(fig)
        st.dataframe(result.style.format({"Original":"{:.3%}","Calibrada":"{:.3%}","Diferença vs. M1 (p.p., original)":"{:+.4f}"}),hide_index=True,use_container_width=True)
