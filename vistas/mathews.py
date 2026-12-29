import altair as alt
import pandas as pd
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import cargas as c
from calculos import mathews as mt
from calculos import dibujo3d
from nucleo import evidencia as ev
from vistas.dibujo import ver
from vistas.dibujo import metric_row


def render():
    ss = st.session_state
    st.title("Estabilidad de tajeos (Mathews)")
    st.subheader("1 · Macizo rocoso")
    cc = st.columns(4)
    rqd = cc[0].number_input("RQD (%)", 0.0, 100.0, o_ejemplo("rqd", 85.0), disabled=fijo())
    jn = cc[1].number_input("Jn", 0.5, 20.0, o_ejemplo("jn", 3.0), 0.5, disabled=fijo())
    jr = cc[2].number_input("Jr", 0.5, 4.0, o_ejemplo("jr", 3.0), 0.5, disabled=fijo())
    ja = cc[3].number_input("Ja", 0.75, 20.0, 1.0, 0.25)
    q = mt.qc(rqd, jn, jr, ja)

    st.subheader("2 · Tajeo")
    cc = st.columns(4)
    ancho = cc[0].number_input("Ancho (potencia) (m)", 0.5, 100.0, 25.0)
    largo = cc[1].number_input("Longitud (m)", 1.0, 300.0, 30.0)
    alto = cc[2].number_input("Altura (m)", 1.0, 300.0, 75.0)
    buz = cc[3].number_input("Buzamiento de la veta (°)", 45.0, 90.0, 80.0)
    cc = st.columns(4)
    z = cc[0].number_input("Profundidad (m)", 10.0, 5000.0, o_ejemplo("prof", 1000.0), 10.0, disabled=fijo())
    gamma = cc[1].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.75), 0.05, disabled=fijo())
    k = cc[2].number_input("K", 0.1, 5.0, o_ejemplo("k", 1.4), 0.1, disabled=fijo())
    sc = cc[3].number_input("σc roca intacta (MPa)", 1.0, 400.0, o_ejemplo("ucs", 120.0), disabled=fijo())
    sv = c.tension_vertical(gamma, z)
    metric_row([("Qc", f"{q:.2f}"), ("σv (MPa)", f"{sv:.1f}"), ("σh (MPa)", f"{k * sv:.1f}")])

    st.subheader("3 · Esfuerzos inducidos y junta crítica")
    st.caption("El esfuerzo inducido en cada superficie se lee de las curvas de Mathews (Fig. del ejemplo 17) "
               "o de un modelo numérico. Los valores por defecto son los del ejemplo 17.")
    cc = st.columns(4)
    ind = {
        "Corona": cc[0].number_input("σ1 corona (MPa)", 0.0, 500.0, 70.0),
        "Caja techo": cc[1].number_input("σ1 caja techo (MPa)", 0.0, 500.0, 28.5),
        "Caja piso": cc[2].number_input("σ1 caja piso (MPa)", 0.0, 500.0, 28.5),
        "Laterales": cc[3].number_input("σ1 laterales (MPa)", 0.0, 500.0, 38.0),
    }
    bj = st.number_input("Buzamiento de la junta crítica (°)", 0.0, 90.0, 0.0)

    filas = mt.tajeo_rectangular(ancho, largo, alto, buz, sv, k, sc, q, ind, bj)
    df = pd.DataFrame(filas).rename(columns={"superficie": "Superficie"})
    st.dataframe(df.round(2), hide_index=True, width="stretch")

    ver(dibujo3d.tajeo(ancho, largo, alto, buz, filas), "v3_tajeo", "Rojo: el N más bajo de las cuatro superficies; verde: el más alto. "
        "Es una comparación entre ellas, no un veredicto de estabilidad.")
    graf = alt.Chart(df).mark_circle(size=140).encode(
        x=alt.X("S:Q", scale=alt.Scale(type="log", domain=[1, 60]), title="Radio hidráulico S (m)"),
        y=alt.Y("N:Q", scale=alt.Scale(type="log", domain=[0.01, 1000]), title="Número de estabilidad N"),
        color="Superficie:N", tooltip=["Superficie", alt.Tooltip("N:Q", format=".2f"), alt.Tooltip("S:Q", format=".2f")])
    st.altair_chart(graf, width="stretch")
    st.info("Ubica cada punto (S, N) en el gráfico de Mathews ampliado y en los contornos de isoprobabilidad "
            "del libro (Fig. 80 a 83) para leer la probabilidad de estabilidad, falla y falla mayor. "
            "La app no incluye esas curvas porque el libro no publica sus ecuaciones.")
    st.caption("A: lineal entre σc/σ1 = 2 (0.1) y 10 (1.0). B: curva digitalizada (0°→0.5, 20°→0.2, 90°→1.0). "
               "C = 8 − 7·cos(buzamiento).")
    st.subheader("4 · Dilución esperada")
    st.caption("Gráfico de Suorineni y otros (2016), 226 casos de tajeos abiertos en Australia más una segunda mina. Usa N′ con los factores de Potvin (B y C distintos a los "
               "de arriba), por eso no coincide con N.")
    cc = st.columns(2)
    ff = cc[0].number_input("Factor de falla F para las cajas", 0.01, 1.0, 1.0, 0.05,
                            help="Suorineni (1998). 1 = sin falla cerca. El paper no trae la tabla para calcularlo; no funciona para fallas en la corona.")
    obj = cc[1].selectbox("Dilución que aceptas", [d[0] for d in ev.DILUCION], index=1)
    ang = {"Corona": bj, "Caja techo": 180 - buz - bj, "Caja piso": buz - bj, "Laterales": 90 - bj}
    dip = {"Corona": 0.0, "Caja techo": buz, "Caja piso": 90.0, "Laterales": 90.0}
    dl = []
    for f in filas:
        n = f["superficie"]
        np_ = q * f["A"] * ev.factor_b_potvin(ang[n]) * ev.factor_c_potvin(dip[n]) * (ff if n.startswith("Caja") else 1.0)
        dl.append({"Superficie": n, "N′": np_, "Radio hidráulico (m)": f["S"], "Dilución esperada": ev.dilucion(np_, f["S"]), f"Radio máximo para {obj} (m)": "más de 16" if (r := ev.rh_para(np_, obj)) > 16 else f"{r:.1f}"})
    st.dataframe(pd.DataFrame(dl).round(2), hide_index=True, width="stretch")
    if any(not (2 <= d["Radio hidráulico (m)"] <= 16 and .1 <= d["N′"] <= 100) for d in dl):
        st.warning("Alguna superficie sale del rango con datos (radio de 2 a 16 m, N′ de 0.1 a 100): ese resultado es extrapolado.")
    if q < 1:
        st.info("Q′ menor de 1: en 45 casos de roca mala de Nevada el desprendimiento equivalente (ELOS) quedó por debajo de 1 m cuando el radio hidráulico era menor de 3.5 m "
                "(Pakalnis y otros, 2007).")
    st.caption("Los límites entre clases se leyeron de la figura; los autores aún los consideran preliminares, y hay casos de cada clase a ambos lados. "
               "La dilución es de cada pared, no la del tajeo completo.")
    corona = next(f for f in filas if f["superficie"] == "Corona")
    if st.button("Enviar N y S de la corona al cable bolting", width="stretch"):
        ss.mathews_corona = (corona["N"], corona["S"])
        st.toast("Enviado")
