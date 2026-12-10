import plotly.graph_objects as go
import streamlit as st

PALETTE = ["#47dbce", "#9ca9ff", "#f1b578", "#77acdb", "#eb92b3", "#9aca89", "#c7a1da"]
def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=PALETTE, margin=dict(l=10,r=12,t=28,b=12), font_color="#c8d8df",
                      legend=dict(orientation="h",yanchor="top",y=-.22))
    fig.update_xaxes(gridcolor="#233543")
    fig.update_yaxes(gridcolor="#233543")
    st.plotly_chart(fig, use_container_width=True, theme=None)

def circuit(n, entangle):
    fig = go.Figure()
    for wire in range(n):
        fig.add_shape(type="line",x0=0,x1=2*n+5,y0=wire,y1=wire,line_color="#416170",layer="below")
    for x,text in [(1,"RY"),(n+2,"RZ"),(n+3,"RX"),(2*n+5,"Z")]:
        fig.add_trace(go.Scatter(x=[x]*n,y=list(range(n)),mode="markers+text",text=[text]*n,
            marker=dict(symbol="square",size=27,color="#174d59"),textfont=dict(color="#a1fff5",size=10),
            hoverinfo="skip",showlegend=False))
    if entangle:
        for offset,shift in [(2,0),(n+4,1)]:
            for j in range(n):
                a,b=(j+shift)%n,(j+shift+1)%n
                fig.add_trace(go.Scatter(x=[offset+j]*2,y=[a,b],mode="lines+markers",
                    line_color="#7da9c4",marker=dict(symbol=["circle","cross"],size=[6,12]),
                    showlegend=False,hovertemplate=f"CNOT q{a} → q{b}<extra></extra>"))
    fig.update_layout(height=100+37*n)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(tickvals=list(range(n)),ticktext=[f"q{i}" for i in range(n)],autorange="reversed")
    return fig
