import math

import pandas as pd
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import arcos_noruegos as an
from calculos import cimbras as ci
from calculos.dibujo import Sostenimiento
from vistas import dibujo
from vistas.dibujo import metric_row, veredicto


def render():
    st.title("Arcos noruegos")
    st.caption("Viga curva de shotcrete armado con fierro grado 60 (arco ligero, tradicional o marco reticulado). "
               "Para macizos de calidad mala a muy mala.")

    st.subheader("1 · Cargas y momento último")
    cc = st.columns(4)
    la = cc[0].number_input("Ancho La (m)", 1.0, 15.0, 3.2, 0.1)
    r = cc[1].number_input("Radio r (m)", 0.5, 8.0, 1.5, 0.05)
    h = cc[2].number_input("Hastial h' (m)", 0.1, 10.0, 1.5, 0.1)
    a = cc[3].number_input("Espaciamiento a (m)", 0.3, 3.0, 1.0, 0.1)
    cc = st.columns(3)
    g = cc[0].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.5), 0.05, disabled=fijo())
    rmr = cc[1].number_input("RMR89 ajustado", 0, 100, o_ejemplo("rmr89a", 30), disabled=fijo())
    alfa = cc[2].number_input("α (Cuadro 14)", 0.1, 3.0, float(ci.alfa_cuadro14(rmr)), 0.05)
    qt = alfa * la * g * a
    b = ci.biron(qt, r, h, 1400)
    modo_mu = st.radio("Momento último Mu", ["Máximo |M| de Biron", "Ingresar Mu"], horizontal=True)
    if modo_mu.startswith("Máx"):
        fcg = st.number_input("Factor de carga", 1.0, 2.0, 1.7, 0.1, help="Mu = factor × momento de servicio. La E.060 usa 1.7 para empujes de terreno; el libro usa el momento sin mayorar.")
        mu = fcg * b.m_max_abs
        st.caption(f"Momento de servicio |M| = {b.m_max_abs:.2f} t·m; Mu = {fcg:.1f} × {b.m_max_abs:.2f} = {mu:.2f} t·m.")
    else:
        mu = st.number_input("Mu (t·m)", 0.1, 100.0, 3.43)
    metric_row([("qt (t/m)", f"{qt:.2f}"), ("Ay (t)", f"{b.ay:.2f}"), ("Mu (t·m)", f"{mu:.2f}")])

    st.subheader("2 · Sección")
    tipo = st.selectbox("Tipo", ["Arco ligero", "Arco noruego tradicional", "Marco reticulado"])
    cc = st.columns(4)
    bb = cc[0].number_input("Ancho b (cm)", 10.0, 80.0, 28.0)
    hh = cc[1].number_input("Altura h (cm)", 10.0, 80.0, 23.0)
    fc = cc[2].number_input("f'c shotcrete (kg/cm²)", 140.0, 500.0, 210.0, 10.0)
    fy = cc[3].number_input("fy (kg/cm²)", 2800.0, 5000.0, 4200.0, 100.0)
    cc = st.columns(4)
    rec = cc[0].number_input("Recubrimiento (cm)", 2.0, 10.0, 4.0, 0.5)
    v_t = cc[1].selectbox("Varilla de tracción", list(an.VARILLAS), index=2)
    v_e = cc[2].selectbox("Estribo", list(an.VARILLAS), index=0)
    v_c = cc[3].selectbox("Varilla de compresión", list(an.VARILLAS), index=0 if tipo != "Marco reticulado" else 2)
    d = an.peralte_efectivo(hh, rec, an.VARILLAS[v_e][0], an.VARILLAS[v_t][0])
    dp = rec + an.VARILLAS[v_e][0] + an.VARILLAS[v_c][0] / 2
    if d <= dp + 1:
        st.error(f"Con {hh:.0f} cm de altura no entran las varillas con su recubrimiento. Sube la altura.")
        return
    s = an.diseno_seccion(mu, bb, d, fc, fy, dp)
    if not s.cumple and not math.isfinite(s.as_compresion):
        st.error(f"La sección de {bb:.0f} × {hh:.0f} cm no resiste Mu = {mu:.2f} t·m: el acero de compresión queda sin trabajar. Aumenta la altura.")
        return

    metric_row([("d (cm)", f"{d:.2f}"), ("ρ requerida", f"{s.rho_req:.4f}" if s.rho_req else "excede"),
                ("ρ máx", f"{s.rho_max:.4f}"), ("ρ mín", f"{s.rho_min:.4f}")])
    metric_row([("As req (cm²)", f"{s.as_req:.2f}" if s.as_req else "—"), ("As máx (cm²)", f"{s.as_max:.2f}"),
                ("As mín (cm²)", f"{s.as_min:.2f}"), ("φMn (t·m)", f"{s.mn:.2f}")])
    if s.doble:
        st.warning("La cuantía requerida supera la máxima: se coloca acero en compresión (doblemente reforzado).")
        if s.fs_comp is not None and s.fs_comp < fy:
            st.caption(f"El acero de compresión no fluye: fs = {s.fs_comp:.0f} kg/cm² (ec. 116).")
    n_t = an.n_varillas(s.as_traccion, v_t)
    n_c = an.n_varillas(s.as_compresion, v_c) if (s.doble or tipo != "Arco ligero") else 0
    st.dataframe(pd.DataFrame([
        {"Zona": "Tracción", "Área (cm²)": round(s.as_traccion, 2), "Varillas": f"{n_t} Ø {v_t}"},
        {"Zona": "Compresión", "Área (cm²)": round(s.as_compresion, 2) if n_c else 0,
         "Varillas": f"{n_c} Ø {v_c}" if n_c else "— (solo arco ligero simplemente reforzado)"},
    ]), hide_index=True, width="stretch")
    veredicto(s.mn >= mu - 1e-6 and s.cumple, f"φMn = {s.mn:.2f} t·m ≥ Mu = {mu:.2f} t·m" if s.mn >= mu - 1e-6
              else f"φMn = {s.mn:.2f} < Mu: aumentar la sección")

    st.subheader("3 · Detalles")
    db = an.VARILLAS[v_t][0]
    z = an.zapata(db, fc, fy, bb)
    e = an.estribos(hh, min(an.VARILLAS[v_t][0], an.VARILLAS[v_c][0]), an.VARILLAS[v_e][0])
    metric_row([("Ld (cm)", f"{z.ld:.1f}"), ("Doblez 12db (cm)", f"{z.l_doblez:.1f}"),
                ("Altura zapata K (cm)", f"{z.altura_k:.1f}"), ("Ancho zapata m (cm)", f"{z.ancho_m:.1f}")])
    metric_row([("Zona de confinamiento (cm)", f"{e.zona_conf:.0f}"), ("s confinamiento ≤ (cm)", f"{e.s_conf:.1f}"),
                ("s central ≤ (cm)", f"{e.s_central:.1f}"), ("Traslape tipo A (cm)", an.TRASLAPE_A[v_t])])
    st.caption("Primer estribo a 5 cm del cubo. Traslapes: acero junto a la roca en el tercio central; "
               "acero interior en el tercio junto al dado. Recubrimiento mínimo 4 cm.")

    st.subheader("4 · Dibujo")
    dibujo.mostrar(Sostenimiento(2 * r, h + r, arco_cm=hh, arco_b_cm=bb, arco_esp=a, shotcrete_cm=5.0, h_carga=alfa * la,
                                 titulo=f"{tipo} {bb:.0f} × {hh:.0f} cm @ {a:.2f} m"), "arco")
