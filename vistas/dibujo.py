"""Bloque reutilizable para mostrar la sección y la planta del sostenimiento."""
import streamlit as st

from calculos import dibujo3d
from calculos.dibujo import Sostenimiento, figura_planta, figura_seccion
from nucleo import escena as E


def ver(f, clave, nota=""):
    """Muestra una figura 3D con la ayuda de manejo."""
    st.plotly_chart(E.encuadrar(f), width="stretch", key=clave, config=E.CFG)
    st.caption("Arrastra para girar, pellizca o usa la rueda para acercar, y toca la leyenda para ocultar elementos." + (" " + nota if nota else ""))


def mostrar(s: Sostenimiento, clave: str, avance_def: float = 6.0):
    c1, c2 = st.columns(2)
    av = c1.slider("Tramo a mostrar (m)", 2.0, 20.0, avance_def, 1.0, key=f"av_{clave}")
    tb = c2.toggle("Malla en tresbolillo", value=True, key=f"tb_{clave}")
    t0, t1, t2 = st.tabs(["Vista 3D", "Sección transversal", "Planta desarrollada"])
    with t0:
        ver(dibujo3d.labor(s, av, tb), f"v3_{clave}")
    with t1:
        st.plotly_chart(figura_seccion(s), width="stretch", key=f"sec_{clave}")
    with t2:
        st.plotly_chart(figura_planta(s, av, tb), width="stretch", key=f"pl_{clave}")
    st.caption("En la sección y la planta, el ícono de cámara descarga la imagen.")


# ---------------------------------------------------------------- piezas comunes de las vistas
def num(label, value, **kw):
    return st.number_input(label, value=float(value), **kw)


def metric_row(items):
    cols = st.columns(len(items))
    for col, (lab, val) in zip(cols, items):
        col.metric(lab, val)


def veredicto(ok: bool, texto: str):
    (st.success if ok else st.error)(("✅ " if ok else "❌ ") + texto)
