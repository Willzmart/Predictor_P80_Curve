"""Fallas y familias compartidas por la malla y el sostenimiento."""
import math

import pandas as pd
import streamlit as st

from comun.memoria import tabla
from superficie.motor import ABS

REL = [a[0] for a in ABS]
COL = {"n": "Falla", "d": "Buzamiento (°)", "a": "Dir. buzamiento (°)", "e": "Espesor (m)", "r": "Relleno", "phi": "φ (°)", "c": "Cohesión (kPa)",
       "x": "x (m, + derecha)", "z": "z (m, altura)", "y": "Prof. (m)"}


def fallas():
    return st.session_state.setdefault("fallas", [])


def familias():
    return st.session_state.get("fam_frente") or []


def _num(v, d=0.0):
    try:
        v = float(v)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def limpiar(filas):
    o, vistos = [], set()
    for f in filas:
        d, a = _num(f.get("d"), math.nan), _num(f.get("a"), math.nan)
        if not (math.isfinite(d) and math.isfinite(a)) or not 0 <= d <= 90:
            continue
        r = f.get("r")
        r = REL.index(r) if r in REL else int(r) if r in (0, 1, 2, 3) else 3
        n = str(f.get("n")).strip()[:16] if isinstance(f.get("n"), str) and f["n"].strip() else f"F{len(o) + 1}"
        while n in vistos:
            n += "'"
        vistos.add(n)
        o.append(dict(n=n, d=d, a=a % 360, e=min(max(_num(f.get("e"), 0.1), 0.0), 20.0), r=r, phi=min(max(_num(f.get("phi"), 20.0), 1.0), 60.0), c=min(max(_num(f.get("c")), 0.0), 5000.0),
                      x=_num(f.get("x")), y=_num(f.get("y")), z=_num(f.get("z"), 1.5)))
    return o[:12]


def _agregar():
    ss = st.session_state
    g = {k: ss.get(f"nf_{k}") for k in COL}
    ss.fallas = limpiar(fallas() + [g | dict(n=g["n"] or f"F{len(fallas()) + 1}")])
    ss.fallas_v = ss.get("fallas_v", 0) + 1
    ss.nf_n = ""


def editor_fallas():
    ss, C = st.session_state, st.column_config
    st.caption("Una fila por falla. La posición es un punto por donde pasa el plano: **x** a la derecha del eje mirando el "
               "frente, **z** altura sobre el piso y **profundidad** 0 si se ve en el frente (o los metros por delante si la "
               "detectó un sondaje). Vale para galerías y rampas; en chimenea, pique y producción la ubicas en la pestaña «Fallas» de cada malla.")
    with st.expander("Agregar una falla", expanded=not fallas()):
        c = st.columns(3)
        c[0].text_input(COL["n"], "", max_chars=16, key="nf_n", placeholder=f"F{len(fallas()) + 1}")
        c[1].number_input(COL["d"], 0.0, 90.0, 60.0, 1.0, key="nf_d")
        c[2].number_input(COL["a"], 0.0, 360.0, 0.0, 5.0, key="nf_a")
        c[0].number_input(COL["e"], 0.0, 20.0, 0.2, 0.05, key="nf_e")
        c[1].selectbox(COL["r"], REL, index=3, key="nf_r")
        c[2].number_input(COL["phi"], 1.0, 60.0, 20.0, 1.0, key="nf_phi")
        c[0].number_input(COL["x"], -50.0, 50.0, 0.0, 0.1, key="nf_x")
        c[1].number_input(COL["z"], -50.0, 50.0, 1.5, 0.1, key="nf_z")
        c[2].number_input(COL["y"], 0.0, 100.0, 0.0, 0.1, key="nf_y")
        c[0].number_input(COL["c"], 0.0, 5000.0, 0.0, 10.0, key="nf_c", help="Del relleno, medida con ensayos. Deja 0 si no la tienes: una falla casi nunca conserva cohesión.")
        st.button("Agregar", on_click=_agregar, type="primary", disabled=len(fallas()) >= 12)
    if not fallas():
        return []
    df = tabla("fallas", lambda: pd.DataFrame([[f["n"], f["d"], f["a"], f["e"], REL[f["r"]], f["phi"], f.get("c", 0.0), f["x"], f["z"], f["y"]]
                                               for f in fallas()], columns=list(COL.values())).astype(
                   {c: float for k, c in COL.items() if k not in "nr"}), (ss.get("_visita"), ss.get("fallas_v", 0)),
               num_rows="dynamic", hide_index=True, width="stretch", column_config={
                   COL["n"]: C.TextColumn(max_chars=16), COL["r"]: C.SelectboxColumn(options=REL, default=REL[3]),
                   COL["d"]: C.NumberColumn(min_value=0.0, max_value=90.0, required=True),
                   COL["a"]: C.NumberColumn(min_value=0.0, max_value=360.0, required=True),
                   COL["e"]: C.NumberColumn(min_value=0.0, max_value=20.0, default=0.2, step=0.01),
                   COL["phi"]: C.NumberColumn(min_value=1.0, max_value=60.0, default=20.0), COL["c"]: C.NumberColumn(min_value=0.0, max_value=5000.0, default=0.0), COL["x"]: C.NumberColumn(default=0.0, step=0.01),
                   COL["z"]: C.NumberColumn(default=1.5, step=0.01), COL["y"]: C.NumberColumn(default=0.0, min_value=0.0, step=0.01)})
    inv = {v: k for k, v in COL.items()}
    ss.fallas = limpiar(df.rename(columns=inv).to_dict("records"))
    return ss.fallas
