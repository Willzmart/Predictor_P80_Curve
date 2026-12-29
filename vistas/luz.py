import numpy as np
import plotly.graph_objects as go
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from nucleo import evidencia as ev
from vistas.dibujo import metric_row


def render():
    ss = st.session_state
    st.title("Luz máxima y roca mala")
    st.caption("Curva de luz para labores con ingreso de personal, ampliada con minas de RMR menor de 45. " + ev.FUENTES["pakalnis"] + ".")
    M = ss.get("malla") or {}
    c = st.columns(2)
    rmr0 = c[0].number_input("RMR76 básico", 10, 95, min(max(o_ejemplo("rmr76", 40), 10), 95), disabled=fijo())
    b = c[1].number_input("Luz (m)", 1.0, 40.0, float(min(max(M.get("ancho", 5.0), 1.0), 40.0)), 0.1,
                          help="Diámetro del mayor círculo que cabe en planta entre paredes o pilares. En una intersección es mayor que el ancho de la labor.")
    plano = st.checkbox("Hay juntas casi horizontales en la corona (−10 puntos de RMR)", help="Los autores están revisando si esta corrección vale en roca muy fracturada.")
    rmr = max(rmr0 - 10 * plano, 5)
    e, i = ev.luz(rmr)
    z = ev.zona_luz(rmr, b)
    metric_row([("Luz estable", f"{e:.1f} m" if e > 0 else "Ninguna"), ("Inestable desde", f"{i:.1f} m"), ("Altura de falla (Unal)", f"{ev.altura_falla(rmr, b):.2f} m")])
    {"estable": st.success, "potencialmente inestable": st.warning, "inestable": st.error}[z](
        f"Con RMR76 {rmr} una luz de {b:.1f} m cae en la zona **{z}**." +
        ("" if z == "estable" else " Requiere más que el empernado local de la base de datos (pernos de 1.8 m en malla de 1.2 × 1.2 m)."))
    f = go.Figure()
    x = np.linspace(24.5, 94, 140)
    E, U = [ev.luz(v)[0] for v in x], [min(ev.luz(v)[1], 45) for v in x]
    f.add_trace(go.Scatter(x=x, y=E, mode="lines", line=dict(color="#2f9e44", width=2.5), name="Límite estable"))
    f.add_trace(go.Scatter(x=x, y=U, mode="lines", line=dict(color="#c92a2a", width=2.5), fill="tonexty", fillcolor="rgba(240,140,0,.18)", name="Límite inestable"))
    f.add_trace(go.Scatter(x=[rmr], y=[b], mode="markers", marker=dict(size=14, color="#1c4e80", line=dict(color="white", width=2)), name="Tu labor"))
    f.update_xaxes(title="RMR76", range=[10, 95])
    f.update_yaxes(title="Luz (m)", range=[0, max(20, 1.4 * b)])
    f.update_layout(height=420, plot_bgcolor="white", margin=dict(l=5, r=5, t=10, b=5), legend=dict(orientation="h", y=-.2))
    st.plotly_chart(f, width="stretch", key="luz_f")
    st.caption("Las dos líneas se leyeron de la figura 4 del paper (error de lectura cercano a 0.5 m). La estabilidad es de corto plazo, propia de tajeos. "
               "Sostén primero las cuñas identificadas; la curva no las evalúa.")
    st.subheader("Pega y carguío según el RMR")
    g = ev.pega_por_rmr(rmr0)
    if g is None:
        st.info("No hay datos con RMR menor de 15.")
    else:
        st.write(f"**Avance por pega:** {g[0]:.1f} m" + (f" a {g[1]:.1f} m" if g[1] > g[0] else "") + (f", {g[2]}" if g[2] else "") + ". Mina SSX, luz sostenida de 5 m.")
        if M and M["avance"] > g[1] + .05 and rmr0 <= 55:
            st.warning(f"Tu malla avanza {M['avance']:.2f} m por pega, más de lo que usó esa mina con este RMR.")
    st.write(f"**Carguío:** {ev.carguio_por_rmr(rmr0)}. Mina Goldstrike, frente de 5 × 5 m." + (f" Tu malla usa {M['kg']:.0f} kg en {M['ancho']:.1f} × {M['alto']:.1f} m." if M else ""))
    st.caption("Son prácticas de dos minas de oro de Nevada, no límites generales.")
