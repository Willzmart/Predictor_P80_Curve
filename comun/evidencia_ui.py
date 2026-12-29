"""Pestaña que contrasta la malla con reglas publicadas. No cambia el diseño."""
import streamlit as st

from comun import estructuras as es
from comun import macizo as mz
from core.slot import SLOT_DIR
from nucleo import evidencia as ev


def _disparo(res, labor, so):
    """(longitud, ciega, área) si la chimenea slot se dispara entera."""
    if labor != "Producción" or so is None or not (res.scene3d.get("kind") == "vertical" or (res.holes.grupo < 0).any()):
        return None
    if so.blast.startswith("Por tramos"):
        return None
    L = float(res.holes[res.holes.grupo < 0].L.max()) if (res.holes.grupo < 0).any() else so.L
    i = res.p.get("slot_info") or {}
    return i.get("H", L), so.direction != SLOT_DIR[0], i.get("area", so.a * so.b)


def pestana(res, labor, frontal, marco, so):
    if so is None and res.scene3d.get("kind") == "vertical" and labor == "Producción":
        so = st.session_state.get("_slot_op")
    F = ev.revisar(res, labor, mz.datos() if mz.definido() else None, es.familias(), mz.datos()["rumbo"] if frontal else marco, _disparo(res, labor, so))
    st.caption("Compara tu malla con lo que recomiendan o midieron otros. Solo informa: no cambia taladros ni cargas.")
    if not F:
        st.info("Ninguna de las reglas incluidas se aplica a esta malla.")
    else:
        for e, t in (("Revisar", "**Fuera de la referencia**"), ("Cumple", "**Dentro de la referencia**"), ("Dato", "**Para tener en cuenta**")):
            q = [f for f in F if f["Estado"] == e]
            if q:
                st.markdown(t)
                for f in q:
                    with st.container(border=True):
                        c = st.columns([2, 1, 1])
                        c[0].markdown(f"**{f['Tema']}**")
                        c[1].markdown(f"Tu diseño: {f['Tu diseño']}")
                        c[2].markdown(f"Referencia: {f['Referencia']}")
                        st.caption(f"{f['Lectura']}  \n{f['Fuente']}")
    falta = [t for t, ok in (("tus datos del macizo rocoso", mz.definido()), ("las familias de juntas", bool(es.familias()))) if not ok]
    if falta:
        st.info("Faltan " + " y ".join(falta) + " para completar el contraste.")
