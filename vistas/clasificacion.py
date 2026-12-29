import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from calculos import clasificacion as cl
from comun import macizo
from vistas.dibujo import metric_row


def _guardar(**kw):
    geo = st.session_state.setdefault("geo", {})
    geo.update({k: v for k, v in kw.items() if v is not None})
    if "rmr" in kw and "q" not in kw and not st.session_state.get("q_medido"):
        kw["q"] = cl.q_desde_rmr(cl.rmr76(kw["rmr"]))                    # sin un Q propio, se estima con el RMR
    st.session_state.q_medido = st.session_state.get("q_medido", False) or "jn" in kw
    macizo.poner(**kw)
    st.toast("Enviado al macizo: ya lo usan la malla y el sostenimiento")


def _idx(opciones, valor, defecto):
    lista = list(opciones)
    return lista.index(valor) if valor in lista else defecto


def _tab_rmr():
    st.caption("Bieniawski (1989). Elige la condición observada en el mapeo; la valoración se suma sola.")
    jr = st.session_state.get("juntas_rmr", {})
    if jr:
        st.info("Persistencia, abertura u orientación tomadas del módulo Discontinuidades: "
                + ", ".join(f"{k} = {v}" for k, v in jr.items()))
    c1, c2 = st.columns(2)
    res = c1.selectbox("1 · Resistencia de la roca intacta", list(cl.RESISTENCIA), index=2)
    rqd = c2.selectbox("2 · RQD", list(cl.RQD), index=2)
    esp = c1.selectbox("3 · Espaciamiento de juntas", list(cl.ESPACIAMIENTO), index=2)
    agua = c2.selectbox("5 · Agua subterránea", list(cl.AGUA), index=1)
    st.markdown("**4 · Condición de las juntas**")
    c1, c2, c3 = st.columns(3)
    per = c1.selectbox("Persistencia", list(cl.PERSISTENCIA), index=_idx(cl.PERSISTENCIA, jr.get("persistencia"), 1))
    ape = c2.selectbox("Abertura", list(cl.APERTURA), index=_idx(cl.APERTURA, jr.get("apertura"), 2))
    rug = c3.selectbox("Rugosidad", list(cl.RUGOSIDAD), index=2)
    rel = c1.selectbox("Relleno", list(cl.RELLENO), index=1)
    met = c2.selectbox("Meteorización", list(cl.METEORIZACION), index=2)
    ori = c3.selectbox("Orientación respecto a la labor", list(cl.ORIENTACION_TUNEL),
                       index=_idx(cl.ORIENTACION_TUNEL, jr.get("orientacion"), 2))
    r = cl.rmr89(res, rqd, esp, per, ape, rug, rel, met, agua, ori)

    metric_row([("RMR89 básico", r.basico), ("Ajuste", r.ajuste), ("RMR89 ajustado", r.rmr), ("Clase", r.clase)])
    st.caption(f"Roca clase {r.clase}: {r.calidad}.")
    metric_row([("GSI (RMR seco − 5)", r.gsi), ("RMR76 aprox.", f"{cl.rmr76(r.basico):.0f}"), ("Q estimado", f"{r.q_estimado:.2f}")])
    df = pd.DataFrame({"Parámetro": list(r.detalle), "Valoración": list(r.detalle.values())})
    fig = go.Figure(go.Bar(x=df["Valoración"], y=df["Parámetro"], orientation="h", marker_color="#1f6fb2",
                           text=df["Valoración"], textposition="outside"))
    fig.update_layout(height=320, margin=dict(l=10, r=30, t=10, b=10), xaxis_title="Puntos",
                      yaxis=dict(autorange="reversed"), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

    s = cl.SOSTENIMIENTO_RMR[r.clase]
    with st.container(border=True):
        st.markdown(f"**Guía de sostenimiento de Bieniawski (1989) · Clase {r.clase}**")
        st.markdown(f"- **Excavación:** {s['excavacion']}\n- **Pernos:** {s['pernos']}\n"
                    f"- **Shotcrete:** {s['shotcrete']}\n- **Cimbras:** {s['cimbras']}")
        st.caption("Referencia para un túnel en herradura de 10 m excavado con voladura. "
                   "Para labores mineras usa el diseño de la labor o la cartilla de tu mina.")
    if st.button("Usar este RMR en toda la app", width="stretch", key="rmr_btn"):
        _guardar(rmr=r.basico, rmr_aj=r.ajuste, gsi=r.gsi)


def _tab_q():
    st.caption("Barton et al. (1974). Q = (RQD/Jn)·(Jr/Ja)·(Jw/SRF).")
    c1, c2 = st.columns(2)
    rqd = c1.number_input("RQD (%)", 0.0, 100.0, 60.0, 1.0)
    jn_t = c2.selectbox("Jn · familias de juntas", list(cl.JN), index=5)
    jr_t = c1.selectbox("Jr · rugosidad", list(cl.JR), index=1)
    ja_t = c2.selectbox("Ja · alteración", list(cl.JA), index=1)
    jw_t = c1.selectbox("Jw · agua", list(cl.JW), index=0)
    srf_t = c2.selectbox("SRF · condición de esfuerzos", list(cl.SRF), index=5)
    c1, c2 = st.columns(2)
    ancho = c1.number_input("Ancho de la labor (m)", 1.0, 30.0, 4.0, 0.1)
    esr_t = c2.selectbox("Tipo de excavación (ESR)", list(cl.ESR), index=0)
    jn, jr = cl.JN[jn_t], cl.JR[jr_t]
    r = cl.q_barton(rqd, jn, jr, cl.JA[ja_t], cl.JW[jw_t], cl.SRF[srf_t], ancho, cl.ESR[esr_t])

    metric_row([("Q", f"{r.q:.3f}"), ("Calidad", r.calidad), ("RMR76 estimado", f"{r.rmr_estimado:.0f}")])
    metric_row([("Tamaño de bloque RQD/Jn", f"{r.rqd_jn:.1f}"), ("Resistencia al corte Jr/Ja", f"{r.jr_ja:.2f}"),
                ("Esfuerzo activo Jw/SRF", f"{r.jw_srf:.3f}")])
    metric_row([("De = B/ESR (m)", f"{r.de:.2f}"), ("Vano sin soporte (m)", f"{r.vano_sin_soporte:.2f}"),
                ("Perno L = 2 + 0.15B/ESR (m)", f"{r.long_perno:.2f}"), ("Presión (t/m²)", f"{r.presion_t_m2:.2f}")])
    (st.warning if r.requiere_soporte else st.success)(
        f"Ancho {ancho:.1f} m {'>' if r.requiere_soporte else '≤'} vano máximo sin soporte {r.vano_sin_soporte:.2f} m "
        f"(2·ESR·Q^0.4): {'requiere sostenimiento' if r.requiere_soporte else 'autosoportante'}")

    # Ubicación en el eje de calidad Q
    fig = go.Figure()
    lims = [0.001, 0.01, 0.1, 1, 4, 10, 40, 100, 400, 1000]
    nombres = ["Excep. mala", "Extr. mala", "Muy mala", "Mala", "Regular", "Buena", "Muy buena", "Extr. buena", "Excep. buena"]
    colores = ["#7b241c", "#a93226", "#cb4335", "#e67e22", "#f4d03f", "#7dcea0", "#52be80", "#27ae60", "#1e8449"]
    for i, n in enumerate(nombres):
        fig.add_shape(type="rect", x0=lims[i], x1=lims[i + 1], y0=0, y1=1, fillcolor=colores[i], line_width=0)
        fig.add_annotation(x=(lims[i] * lims[i + 1]) ** 0.5, y=0.5, text=n, showarrow=False, textangle=-90,
                           font=dict(size=10, color="white" if i < 3 else "#222"))
    fig.add_trace(go.Scatter(x=[r.q], y=[1.15], mode="markers+text", marker=dict(symbol="triangle-down", size=16, color="#111"),
                             text=[f"Q = {r.q:.2f}"], textposition="top center", showlegend=False))
    fig.update_xaxes(type="log", range=[-3, 3], title="Q")
    fig.update_yaxes(visible=False, range=[0, 1.5])
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    if st.button("Usar este Q en toda la app", width="stretch", key="q_btn"):
        _guardar(q=r.q, jn=jn, jr=jr, rmr=round(r.rmr_estimado) + 5)


def _tab_gsi():
    st.caption("Cartilla GSI por estructura y condición de las juntas (Marinos y Hoek). "
               "Valores centrales aproximados: cada mina debe calibrar su cartilla y su sostenimiento.")
    c1, c2 = st.columns(2)
    est = c1.selectbox("Estructura", list(cl.ESTRUCTURA), format_func=lambda k: f"{k} · {cl.ESTRUCTURA[k]}", index=1)
    con = c2.selectbox("Condición de las juntas", list(cl.CONDICION), format_func=lambda k: f"{k} · {cl.CONDICION[k]}", index=2)
    gsi = cl.gsi_cartilla(est, con)
    rmr = gsi + 5
    clase, cal = cl.clase_rmr(rmr)
    metric_row([("Código", f"{est}/{con}"), ("GSI", gsi), ("RMR89 ≈ GSI + 5", rmr), ("Tipo de roca", clase)])
    st.caption(f"Roca tipo {clase}: {cal}.")

    tab = cl.tabla_gsi()
    filas, cols = list(cl.ESTRUCTURA), list(cl.CONDICION)
    z = [[tab[f][c] for c in cols] for f in filas]
    txt = [[f"{f}/{c}<br><b>{tab[f][c]}</b>" for c in cols] for f in filas]
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=filas, text=txt, texttemplate="%{text}", colorscale="RdYlGn",
                               zmin=0, zmax=90, showscale=False, hovertemplate="GSI %{z}<extra></extra>"))
    fig.add_shape(type="rect", x0=cols.index(con) - 0.5, x1=cols.index(con) + 0.5, y0=filas.index(est) - 0.5,
                  y1=filas.index(est) + 0.5, line=dict(color="#111", width=4))
    fig.update_yaxes(autorange="reversed", title="Estructura")
    fig.update_xaxes(side="top", title="Condición de las juntas")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, width="stretch")
    if st.button("Usar este GSI en toda la app", width="stretch", key="gsi_btn"):
        _guardar(gsi=gsi, rmr=rmr)


def render():
    st.title("Clasificación geomecánica")
    t1, t2, t3, t4 = st.tabs(["RMR89", "Q de Barton", "Cartilla GSI", "Correlaciones"])
    with t1:
        _tab_rmr()
    with t2:
        _tab_q()
    with t3:
        _tab_gsi()
    with t4:
        c1, c2 = st.columns(2)
        rmr = c1.number_input("RMR89 básico", 0.0, 100.0, 45.0)
        q = c2.number_input("Q", 0.001, 1000.0, 1.0, format="%.3f")
        metric_row([("RMR76 ≈ RMR89 − 5", f"{cl.rmr76(rmr):.0f}"), ("Q: e^((RMR76−44)/9)", f"{cl.q_desde_rmr(cl.rmr76(rmr)):.3f}"), ("GSI ≈ RMR89 − 5", f"{rmr - 5:.0f}")])
        metric_row([("RMR76 desde Q: 9·ln Q + 44", f"{cl.rmr_desde_q(q):.1f}"), ("RMR89 desde Q", f"{cl.rmr_desde_q(q) + 5:.1f}")])
        st.caption("Bieniawski (1976) y Hoek et al. (1995). Son correlaciones promedio con dispersión alta.")
    geo = st.session_state.get("geo")
    if geo:
        st.info("Valores enviados al macizo: " + ", ".join(f"{k} = {v:.2f}" if isinstance(v, float) else f"{k} = {v}"
                                                                        for k, v in geo.items()))
