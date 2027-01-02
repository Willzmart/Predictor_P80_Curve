"""Diseño de mallas de perforación y voladura subterránea — avance, chimeneas, piques y producción.

Fuentes: Carpio Chávez (2025), López Jimeno et al. (IGME, 1987), Konya (Manual de voladura), material del
curso de taladros largos (Llontop; Salas), Guía del explosivista de Enaex y papers de voladura en anillos.
Es una página de la app unificada; ver app.py.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from shapely.geometry import Polygon

from core import energy as en
from core import fragmentation as fr
from core import report
from core import sequencing as sq
from core import viz
from core import viz_energy as ve
from core.avance import CHARGE_METHODS, CONTOUR_CHARGES, DESIGNS, AvanceOptions, Drill, run_avance
from core.common import (CARTRIDGES, EXPLOSIVES, EXSANEL_LP, EXSANEL_MS, FANEL_MS, KONYA_EQS, KONYA_KD, KONYA_KR,
                         KONYA_KS, P80_REFERENCIAS, Rock, make_explosive, ms_por_metro)
from core.cuts import CUT_NOTES, CUT_TYPES
from core.domains import EDGE_MODES, EDGE_TECH, GRADE_UNITS, PVC_ID_MM, DomainOptions
from core.drilling import DrillSetup
from nucleo import evidencia as ev
from core.slot import SLOT_BLAST, SLOT_CUTS, SLOT_DIR, SlotOptions, run_slot

SLOT_METHOD = "Chimenea slot con Simba (taladros largos)"
VEIN_METHOD = "Avance de producción (galería en veta)"
from core.vein import HW_SIDES, SEL_ORDERS, VeinOptions, apply_selective, apply_vein, selective_cut_x
from core.produccion import CE0_TABLE, CRITERIA, DEFAULTS, DESDE, FAN_STEMMING, LARGOS, METODOS_UI, PROD_METHODS, TRAZADOS, ProdOptions, ancho_paralelo, burden_por_confinamiento, confinamiento, ensayo_crater, run_produccion
from core.sections import GALLERY_TYPES, PRESETS, VERTICAL_TYPES, build_section, build_vertical_section
from comun import ml_ui, dilucion_ui, macizo as mz
from comun import contingencias_ui, evidencia_ui, frente_ui, juntas_ui, labor_ui
from comun import produccion_ui as pui
from core.vertical import CHIMENEA_METHODS, PIQUE_METHODS, VerticalOptions, run_vertical

ASSETS = Path(__file__).parents[1] / "assets"
ss = st.session_state
ss.setdefault("overrides", {})
ss.setdefault("seq", None)
ss.setdefault("seq_sig", None)
ss.setdefault("emem", {})

# =============================================================================
# BARRA LATERAL
# =============================================================================
st.sidebar.title("Datos de entrada")
labor = st.sidebar.radio("Tipo de labor", ["Avance", "Chimenea", "Pique", "Producción"], horizontal=True)


def _et_do():
    """E_t y Δ_o de Livingston, a mano o desde un ensayo de cráter propio."""
    c = st.columns(2)
    ss_ = st.session_state
    ss_.setdefault("liv_et", 1.5)
    ss_.setdefault("liv_do", .5)
    with st.expander("Calcular con mi ensayo de cráter"):
        st.caption("Dispara la misma carga corta (largo hasta 6 diámetros) a varias profundidades, en la roca del tajeo, hasta que ya no se forme cráter. Anota la profundidad al centro de la carga y el volumen del cráter (0 si no se formó).")
        Q = st.number_input("Carga por tiro (kg)", .05, 100., 3., .05, key="liv_q")
        t = st.data_editor(pd.DataFrame({"Prof. (m)": [.83, 1.08, 1.24, 1.51, 1.71, 1.91], "Vol. (m³)": [.7, 2.1, 1.34, .88, .32, 0.]}), num_rows="dynamic", hide_index=True, key="liv_t",
                           column_config={"Prof. (m)": st.column_config.NumberColumn(width="small", format="%.2f"), "Vol. (m³)": st.column_config.NumberColumn(width="small", format="%.2f")})
        e = ensayo_crater(Q, t.iloc[:, 0], t.iloc[:, 1])
        if not e:
            st.info("Hacen falta al menos tres tiros con cráter.")
        else:
            st.markdown(f"**E_t = {e['Et']:.2f}** · profundidad crítica {e['N']:.2f} m · óptima {e['do']:.2f} m (**Δo = {e['delta']:.2f}**) · radio {e['r']:.2f} m")
            if e["rango"][1] is None:
                st.warning("Ningún tiro quedó sin cráter: la profundidad crítica real es mayor. Agrega tiros más profundos.")

            def usar():
                ss_["liv_et"], ss_["liv_do"] = round(min(max(e["Et"], .8), 3.), 2), round(min(max(e["delta"], .3), .8), 2)
            st.button("Usar estos valores", on_click=usar, key="liv_b")
        st.caption("La tabla de ejemplo resume el ensayo de Liu y otros (2018), con tiros de 3 kg en skarn.")
    return (c[0].number_input("E_t (Livingston)", .8, 3., step=.05, key="liv_et", help="Depende de tu roca y tu explosivo. Ensayos publicados: 1.3 en skarn con RQD de 75 a 100 % y 2.1 en gneis fracturado. Mídelo antes de diseñar."),
            c[1].number_input("Δ_o", .3, .8, step=.05, key="liv_do"))


def explosive_picker(label, default, cart_default, key, allow_bulk=True, abajo=False, principal=True):
    """Selector de explosivo; si el agua no lo permite, devuelve el apto."""
    return pui.apto(_explosivo(label, default, cart_default, key, allow_bulk), AG, cost, abajo, principal)


def _explosivo(label, default, cart_default, key, allow_bulk=True):
    names = [n for n in EXPLOSIVES if allow_bulk or not EXPLOSIVES[n]["granel"]] + ["Personalizado"]
    name = st.selectbox(label, names, index=names.index(default), key=key + "n")
    if name == "Personalizado":
        c1, c2 = st.columns(2)
        custom = dict(name="Personalizado", vod=c1.number_input("VOD (m/s)", 1500, 8000, 5000, key=key + "v"),
                      rho=c2.number_input("Densidad (g/cm³)", 0.6, 1.6, 1.10, key=key + "r"),
                      rws=c1.number_input("RWS (% ANFO)", 40, 180, 90, key=key + "w") / 100,
                      E_MJkg=c2.number_input("Energía (MJ/kg; 0 = RWS·3.82)", 0.0, 8.0, 0.0, 0.05, key=key + "e"))
        bulk = c2.checkbox("A granel", False, key=key + "g")
        custom["agua"] = 2 if c1.checkbox("Resiste el agua", True, key=key + "a") else 0
        if bulk:
            custom.update(cart="granel", w_cart=0.0, L_cart=1.0, granel=True)
        else:
            custom.update(cart="—", w_cart=c1.number_input("Peso cartucho (kg)", 0.02, 2.0, 0.25, key=key + "c"),
                          L_cart=c2.number_input("Long. cartucho (m)", 0.1, 0.8, 0.3048, key=key + "l"), granel=False)
        return make_explosive("Personalizado", custom=custom)
    if EXPLOSIVES[name]["granel"]:
        ex = make_explosive(name)
    else:
        cart = st.selectbox("Cartucho", list(CARTRIDGES), index=list(CARTRIDGES).index(cart_default), key=key + "k")
        ex = make_explosive(name, cart)
    st.caption(f"ρ = {ex.rho:.2f} g/cm³ · VOD = {ex.vod:.0f} m/s · RWS = {ex.rws * 100:.0f} % · "
               f"energía ≈ {ex.energy:.2f} MJ/kg")
    return ex


ROCK_MODES = ["Un solo dominio litológico", "Por dominios: mineral, caja techo y caja piso"]


def _rock(m):
    return Rock(RMR=m["rmr"], GSI=m["gsi"], RQD=m["rqd"], UCS=m["ucs"], rho=m["gamma"], Q=m["q"], JSF=mz.jsf(m), E=m["e"], sigma_t=mz.sigma_t(m), nu=m["nu"], Vp_user=m["vp"] or None)


multi = bool(mz.datos()["cajas"])
rock_mode = ROCK_MODES[int(multi)]
ore = _rock(mz.actual(0))
hw_rock, fw_rock = (_rock(mz.actual(1)), _rock(mz.actual(2))) if multi else (None, None)
rock_where = "Mineral"
with st.sidebar.expander("Roca en uso", expanded=False):
    if multi and labor != "Producción":
        rock_where = mz.elegir_donde(st, "_malla")
    _que = ("ucs", "gamma", "e", "st", "nu", "vp", "rmr", "gsi", "rqd", "q", "jsf")
    if multi:
        for _i, _n in enumerate(mz.DONDE):
            st.markdown(f"**{_n}:** {mz.texto(mz.actual(_i), _que)}")
            st.caption(f"VPP crítica: {(ore, hw_rock, fw_rock)[_i].ppv_crit:,.0f} mm/s")
        if labor == "Producción":
            st.caption("El burden y la carga salen del mineral; las cajas se usan para la sobrerotura, la dilución y la estabilidad.")
        mz.enlace()
    else:
        mz.resumen(st, mz.actual(0), _que)
rock = {"Mineral": ore, "Caja techo": hw_rock, "Caja piso": fw_rock}[rock_where] or ore

with st.sidebar.expander("Iniciación", expanded=False):
    _face = labor != "Producción" or ss.get("prod_method") == VEIN_METHOD
    system = st.selectbox("Sistema de iniciación", sq.SYSTEMS, index=2 if _face else 4)
    primer = st.radio("Posición del cebo", ["Fondo", "Boca"], horizontal=True)
    if labor == "Producción":
        st.caption("En anillos largos, prueba dos cebos iguales y simultáneos a 1/3 y 2/3 de la carga, algo más arriba en abanicos. En Malmberget la rotura de la ceja bajó de 3.0 a 2.1 m, "
                   "con burden de 3.5 m (Zhang, 2014). Evita un cebo junto a la boca. La vibración cercana puede pasar del doble: mídela si hay estructuras próximas. La app no simula este efecto.")
with st.sidebar.expander("Costos unitarios", expanded=False):
    cost = dict(drill=st.number_input("Perforación (US$/m)", 0.0, 100.0, 2.5, 0.1),
                exp=st.number_input("Explosivo (US$/kg)", 0.0, 50.0, 4.0, 0.1),
                acc=st.number_input("Accesorios por taladro (US$)", 0.0, 100.0, 3.0, 0.1),
                cord=st.number_input("Cordón detonante (US$/m)", 0.0, 10.0, 0.35, 0.05,
                                     help="Solo en el contorno con cartuchos (avance)."),
                spacer=st.number_input("Espaciador: caña / tubo (US$/m)", 0.0, 10.0, 0.15, 0.05),
                pvc=st.number_input("Tubo de PVC para desacoplar (US$/m)", 0.0, 20.0, 1.20, 0.1))

AG = pui.agua(labor, cost)
AG["correr"] = None                       # la misma corrida con otros explosivos, para comparar con taladros secos


def _sobre(so, H, k):
    """Sobreperforación de una chimenea ciega."""
    c = st.columns(2)
    v = round(.075 * H, 1) if so.cut.startswith("Malla") else 0.0
    so.extra_c = c[0].number_input("Sobreperforar cargados (m)", 0.0, 4.0, min(v, 2.0), 0.1, key=f"{k}_xc{v}", help="Ernest Henry pasa 2 m los cargados y 4 m los vacíos en chimeneas de 22 a 30 m. Aquí se propone lo mismo en proporción a la altura. "
                                   "Pon 0 si arriba hay una labor cercana.")
    so.extra_v = c[1].number_input("Sobreperforar vacíos (m)", 0.0, 6.0, min(2 * v, 4.0), 0.1, key=f"{k}_xv{v}")


def slot_sidebar():
    """Barra lateral y cálculo de la chimenea slot con Simba (producción)."""
    so = SlotOptions()
    bl_ = ss.get("sl_cut", "").startswith("Malla")
    with st.sidebar.expander("Chimenea slot", expanded=True):
        so.kind = st.selectbox("Sección", VERTICAL_TYPES, index=0, key="sl_kind")
        c1, c2 = st.columns(2)
        so.a = c1.number_input("Lado x / diámetro (m)", 1.2, 6.0, 2.0, 0.1, key="sl_a")
        so.b = c2.number_input("Lado y (m)", 1.2, 6.0, so.a, 0.1, key="sl_b") if so.kind.startswith("Rect") else so.a
        so.L = c1.number_input("Longitud (altura entre subniveles, m)", 5.0, 80.0, 20.0, 0.5, key="sl_L")
        so.dip_deg = float(st.slider("Inclinación de la chimenea — dip (°)", 45, 90, 90, key="sl_dip",
                                     help="Longitud medida a lo largo del eje; 90 = vertical."))
        so.direction = st.radio("Perforación", SLOT_DIR, key="sl_dir")
        so.cut = st.selectbox("Diseño del cuele", SLOT_CUTS, key="sl_cut")
        so.blast = st.selectbox("Voladura", SLOT_BLAST, key="sl_bl",
                                help="Sesión 16 del curso: VCR/por tramos, integral o integral en 2–3 tramos con tacos "
                                     "intermedios.")
        c1, c2 = st.columns(2)
        if so.blast.startswith("Por tramos"):
            so.tramo = c1.number_input("Altura del tramo (m)", 1.0, 8.0, 3.0, 0.5, key="sl_tr")
            so.T_collar = c2.number_input("Retacado (m)", 0.2, 3.0, 0.5, 0.1, key="sl_tc")
        else:
            so.T_fondo = c1.number_input("Taco de fondo y boca (m)", 0.3, 4.0, 1.0, 0.1, key="sl_tf")
            if "espaciadas" in so.blast:
                so.n_tramos = c2.number_input("N° de cargas", 2, 4, 2, key="sl_nt")
                so.T_inter = c1.number_input("Taco intermedio (m)", 0.5, 5.0, 2.0, 0.1, key="sl_ti")
        so.booster_kg = c2.number_input("Booster por carga (kg)", 0.0, 1.0, 0.15, 0.01, key="sl_bo")
    with st.sidebar.expander("Perforación (Simba) y explosivo", expanded=False):
        c1, c2 = st.columns(2)
        so.D1_mm = c1.number_input("Ø cargados (mm)", 45.0, 115.0, 63.5, 0.5, key="sl_d1")
        so.D2_mm = c2.number_input("Ø vacíos (mm)", 64.0, 203.0, 101.6, 0.5, key="sl_d2")
        so.NB = 7 if bl_ else c1.number_input("N° de vacíos", 1, 12 if ss.get("sl_cut", "").startswith("Holm") else 4, 2, key="sl_nb")
        if bl_:
            c1.caption("7 vacíos, los de la malla blindada")
        so.blind = so.direction == SLOT_DIR[1] and st.checkbox("Chimenea ciega (no llega a otra labor)", False, key="sl_bd")
        if so.blind:
            so.toe_gap, so.T_fondo = 0.0, 0.0
            _sobre(so, so.L, "sl")
        so.alpha = c2.number_input("Desviación (m/m)", 0.0, 0.05, 0.01, 0.005, key="sl_al")
        so.Lmax_ft = c1.number_input("Capacidad del equipo (pies)", 30.0, 200.0, 102.0, 1.0, key="sl_lm",
                                     help="Simba: hasta 102 pies (≈ 31.1 m) con barras de extensión.")
        so.rod_ft = c2.number_input("Barra (pies)", 4.0, 6.0, 5.0, 1.0, key="sl_rod")
        sx = explosive_picker("Explosivo", "ANFO (granel)", '1 1/4" x 12"', "slx", abajo=so.direction == SLOT_DIR[0])
    with st.sidebar.expander("Esponjamiento y ensanche", expanded=False):
        c1, c2 = st.columns(2)
        so.swell = c1.slider("Esponjamiento (%)", 10, 60, 30, key="sl_sw") / 100
        so.L_exp = c2.number_input("Long. de expansión (m)", 1.0, 30.0, 4.0, 0.5, key="sl_le",
                                   help="Tramo de la labor inferior que recibe el material volado.")
        so.drift_w = c1.number_input("Ancho labor inferior (m)", 2.0, 8.0, 4.0, 0.1, key="sl_dw")
        so.drift_h = c2.number_input("Alto labor inferior (m)", 2.0, 8.0, 4.0, 0.1, key="sl_dh")
        so.widen = st.checkbox("Ensanchar a cámara slot (sesión 8)", False, key="sl_wd")
        if so.widen:
            so.slot_len = c1.number_input("Largo del slot (m)", 3.0, 40.0, 8.0, 0.5, key="sl_sl")
            so.slot_w = c2.number_input("Ancho del slot (m)", 2.0, 10.0, 4.0, 0.5, key="sl_sw2")
            so.SB = st.slider("S/B del ensanche", 1.0, 1.2, 1.1, 0.05, key="sl_sb")
    r = run_slot(rock, sx, so, cost)
    AG.update(correr=lambda M, k: run_slot(rock, M.get(id(sx), sx), so, k), abajo=so.direction == SLOT_DIR[0], arriba=so.direction != SLOT_DIR[0])
    ss["_slot_op"] = so
    r = labor_ui.disenar("Producción", r, lambda **k: run_slot(rock, sx, dataclasses.replace(so, **k), cost), so, r.frag["min_dim"] / 3)
    params = [("Método", SLOT_METHOD), ("Sección", f"{so.kind} {so.a:.2f} × {so.b:.2f} m"), ("Longitud", f"{so.L:.1f} m"),
              ("Perforación", so.direction), ("Inclinación", f"{so.dip_deg:.0f}°"), ("Cuele", so.cut),
              ("Voladura", so.blast),
              ("Ø cargados / vacíos", f"{so.D1_mm:.1f} / {so.D2_mm:.1f} mm × {so.NB}"),
              ("Equipo", f"Simba, capacidad {so.Lmax_ft:.0f} pies, barra {so.rod_ft:.0f} pies"), ("Explosivo", sx.label())]
    return r, sx, [sx], params


def avance_sidebar(vein=False, cut_x_fn=None, prefer_burn=False):
    """Barra lateral y cálculo de una labor de avance (también el avance de producción en veta)."""
    with st.sidebar.expander("Sección de la galería", expanded=True):
        kind = st.selectbox("Tipo de galería", GALLERY_TYPES)
        preset = st.selectbox("Sección típica", ["1.00 x 1.50 (labor artesanal)", "1.50 x 1.50"] + list(PRESETS),
                              index=4 if vein else 8, key="sec_preset_v" if vein else None)
        dims = {"1.00 x 1.50 (labor artesanal)": (1.0, 1.5), "1.50 x 1.50": (1.5, 1.5)}.get(preset) or \
            PRESETS.get(preset) or (3.5, 3.5)
        c1, c2 = st.columns(2)
        A = c1.number_input("Ancho A (m)", 0.8, 12.0, float(dims[0]), 0.05)
        Hs = c2.number_input("Alto H (m)", 1.0, 12.0, float(dims[1]), 0.05)
        r_arch = st.number_input("Radio del baúl r (m)", 0.1, A / 2, min(1.25, A / 2), 0.05) \
            if kind.startswith("Baúl") else None
        top_w = st.number_input("Ancho en el techo (m)", 0.3, A, round(0.8 * A, 2), 0.05) \
            if kind.startswith("Trapezoidal") else None
        narrow = st.checkbox("Modo labor estrecha", value=A * Hs <= 4.0,
                             help="Limita el cuele al ancho disponible y compara con el predimensionamiento de Carpio.")
        if A < 1.5 or Hs < 1.5:
            st.warning("Sección menor a 1.5 × 1.5 m: revise el estándar de sostenimiento y evacuación.")
    with st.sidebar.expander("Cuele", expanded=True):
        design = st.radio("Criterio de diseño de la malla", DESIGNS,
                          help="Konya: B = 0.012·(2ρe/ρr + 1.5)·De; auxiliares S = 1.1B, T = 0.5B; piso T = 0.2B; "
                               "recorte S = 0.45–0.60 m, B = 1.3S, q = D²/12 g/m; look-out 0.1 + H·tan 2°.")
        default_cut = "Quemado simple" if (narrow or prefer_burn) else (
            "Cuña quemada — Konya (barreno vacío grande)" if design.startswith("Konya") else CUT_TYPES[0])
        cut_type = st.selectbox("Tipo de cuele", CUT_TYPES, index=CUT_TYPES.index(default_cut),
                                key=f"cut{design[:3]}{narrow}{prefer_burn}")
        st.caption(CUT_NOTES.get(cut_type, ""))
        cut_method, cut_factor, n_quad, burn_sp = "Holmberg", 1.7, None, None
        vertex, advf, dcr, Et, dlo = 60.0, 0.475, 200.0, 1.5, 0.5
        if cut_type.startswith("Cilíndrico 4"):
            cut_method = st.radio("B_max del arranque", ["Holmberg", "Pearse"], horizontal=True)
            if cut_method == "Holmberg":
                cut_factor = st.radio("Factor", [1.7, 1.5], horizontal=True, format_func=lambda v: f"{v}·Ø_equiv")
            if st.radio("N° de cuadrantes", ["Automático", "Manual"], horizontal=True) == "Manual":
                n_quad = st.slider("Cuadrantes", 1, 3, 3)
        elif cut_type in ("Quemado simple", "Quemado Sarrois"):
            if st.checkbox("Fijar distancia entre ejes", False):
                burn_sp = st.number_input("Distancia (m)", 0.06, 0.30, 0.12, 0.01)
        elif cut_type in ("En V / cuña", "En abanico", "Instantáneo piramidal"):
            vertex = st.slider("Ángulo interior de la cuña (°)", 40, 90, 60)
            if cut_type != "Instantáneo piramidal":
                advf = st.slider("Avance / ancho", 0.40, 0.55, 0.475, 0.005)
        elif cut_type.startswith("Cráter"):
            dcr = st.number_input("Ø barreno central (mm)", 76.0, 250.0, 200.0, 1.0)
            Et, dlo = _et_do()
    with st.sidebar.expander("Perforación", expanded=False):
        c1, c2 = st.columns(2)
        d1 = c1.number_input("Ø producción (mm)", 22.0, 76.0, 32.0 if narrow else 45.0, 1.0)
        d2 = c2.number_input("Ø vacío / rimado (mm)", 22.0, 203.0, 38.0 if narrow else 102.0, 1.0)
        NB = c1.number_input("N° de vacíos", 1, 4, 2)
        bar_ft = c2.number_input("Barra (pies)", 3.0, 20.0, 4.0 if narrow else 11.0, 0.5)
        eff = st.slider("Eficiencia de perforación (%)", 70, 100, 95)
        Fm = st.selectbox("Error de perforación F", ["Dato directo", "Ec. 26", "Ec. 27"])
        Fv, alpha, ecol = 0.04, 10.0, 20.0
        if Fm == "Dato directo":
            Fv = st.number_input("F (m)", 0.0, 0.5, 0.04, 0.005)
        elif Fm == "Ec. 26":
            alpha = c1.number_input("α (mm/m)", 0.0, 50.0, 10.0)
            ecol = c2.number_input("e (mm)", 0.0, 100.0, 20.0)
    with st.sidebar.expander("Explosivos y carga", expanded=False):
        exm = explosive_picker("Explosivo principal", "Emulnor 1000", '7/8" x 7"' if narrow else '1 1/4" x 12"', "am")
        exc = explosive_picker("Explosivo de corona", "Emulnor 500", '1" x 12"', "ac", principal=False)
        charge_method = st.selectbox("Método de carga", CHARGE_METHODS)
        atac = st.number_input("Factor de atacado del cartucho", 0.6, 1.0, 1.0, 0.05,
                               help="Longitud que ocupa el cartucho atacado / longitud nominal. Las plantillas del "
                                    "curso usan 0.8 (el cartucho se comprime y aumenta la carga por metro).")
        exm.atacado = exc.atacado = atac
    with st.sidebar.expander("Contorno y otros", expanded=False):
        contour_mode = st.selectbox("Contorno", ["Voladura controlada (S = K·Ø1, q = 90·Ø1²)",
                                                 "Sin voladura controlada (f = 1.2, S/B = 1.25)"],
                                    index=1 if narrow else 0)
        cc_kw = {}
        if contour_mode.startswith("Voladura controlada"):
            cc_kw["contour_charge"] = st.selectbox(
                "Carguío del contorno", CONTOUR_CHARGES,
                help="Cómo se logra la carga lineal baja del contorno: como carga continua equivalente (solo cálculo), "
                     "con cartuchos del explosivo de corona separados por espaciadores (caña o tubo) y unidos con "
                     "cordón detonante, o con cartuchos de corona continuos (desacoplados del taladro).")
            if cc_kw["contour_charge"] != CONTOUR_CHARGES[0]:
                c1, c2 = st.columns(2)
                cc_kw["n_bottom"] = int(c1.number_input("Cartuchos de fondo", 0, 3, 1,
                                                        help="Del explosivo principal, para romper el pie."))
                spaced = cc_kw["contour_charge"] == CONTOUR_CHARGES[1]
                cc_kw["cord"] = c2.checkbox("Cordón detonante", spaced, key=f"cord{spaced}")
                if cc_kw["cord"]:
                    cc_kw["cord_gm"] = c1.number_input("Cordón (g/m)", 3.0, 12.0, 5.0, 0.5)
        c1, c2 = st.columns(2)
        gamma = c1.number_input("γ (°)", 0.0, 10.0, 3.0, 0.5)
        Kc = c2.number_input("K corona", 10.0, 20.0, 15.0, 0.5)
        c_rule = st.selectbox("Ĉ", ["Iterativa", "c + 0.05"])
        offset = st.number_input("Separación del contorno (m)", 0.0, 0.3, 0.10, 0.01)
        cut_h = st.number_input("Altura del cuele (m)", 0.3, 8.0, 0.6, 0.05) if st.checkbox("Fijar altura del cuele") else None
        if st.checkbox("Taladros de cuneta", False, key="cun_on",
                       help="Cuneta de drenaje junto a un hastial, bajo el nivel del piso: se agregan taladros con la "
                            "carga del arrastre que salen al final del disparo."):
            c1, c2 = st.columns(2)
            cc_kw["cuneta"] = True
            cc_kw["cuneta_side"] = c1.radio("Lado de la cuneta", ["Derecha", "Izquierda"], key="cun_side")
            cc_kw["cuneta_w"] = c2.number_input("Ancho (m)", 0.2, 1.0, 0.40, 0.05, key="cun_w")
            cc_kw["cuneta_d"] = c2.number_input("Profundidad (m)", 0.15, 0.8, 0.30, 0.05, key="cun_d")
        cut_xu = st.number_input("Posición horizontal del cuele (m)", -6.0, 6.0, 0.0, 0.05, key="cx_val",
                                 help="0 = eje de la labor; + a la derecha mirando el frente.") \
            if st.checkbox("Mover el cuele hacia un lado", key="cx_on") else None
        beff = st.slider("Eficiencia de voladura (%)", 70, 100, 95) / 100
    key = f"Avance|{cut_type}"
    ov = ss.overrides.get(key, (None, None))
    section = build_section(kind, A, Hs, r_arch, top_w)
    drill = Drill(d1_mm=d1, d2_mm=d2, NB=int(NB), bar_m=bar_ft * 0.3048, eff=eff / 100, F_method=Fm, F_value=Fv,
                  alpha_mm_m=alpha, e_mm=ecol)
    opts = AvanceOptions(cut_type=cut_type, cut_method=cut_method, cut_factor=float(cut_factor), n_quadrants=n_quad,
                         burn_spacing=burn_sp, vertex_deg=vertex, adv_factor=advf, d_crater_mm=dcr, Et=Et,
                         delta_o=dlo, gamma_deg=gamma, K_corona=Kc, contour_mode=contour_mode, c_hat_rule=c_rule,
                         contour_offset=offset, cut_height=cut_h, blast_eff=beff, charge_method=charge_method,
                         narrow=narrow, cut_x=cut_xu, B_prod_override=ov[0], SB_prod=ov[1] or (1.1 if design.startswith("Konya") else 1.25),
                         design=design, **cc_kw)
    opts0 = dataclasses.replace(opts)
    res = run_avance(section, rock, drill, exm, exc, opts, cost)
    AG.update(correr=lambda M, k: run_avance(section, rock, drill, M.get(id(exm), exm), M.get(id(exc), exc), dataclasses.replace(opts0), k), abajo=False, arriba=False)
    if cut_x_fn is not None:      # cuele dentro de la región del primer disparo (voladura selectiva)
        cx = cut_x_fn(section, res.p["cut_center"][1])
        if cx is not None:
            opts0.cut_x = cx
            res = run_avance(section, rock, drill, exm, exc, opts0, cost)
    # las familias de juntas del mapeo ajustan el contorno y las ayudas
    _correr = lambda **k: run_avance(section, rock, drill, exm, exc, dataclasses.replace(opts0, **k), cost)
    res = juntas_ui.disenar(res, _correr)
    _jt = ss.get("_jt") or {}
    res = frente_ui.contorno_dano(res, rock, {e.label(): e.energy for e in (exm, exc)}, exm.energy, _correr, _jt.get("k") if _jt.get("on") else None)
    if ss.get("_cd"):
        pdf_dano = [("Daño admisible del contorno", f"{ss['_cd']['adm']:.2f} m (McKenzie)")]
    else:
        pdf_dano = []
    main_exp = exm
    used_exps = [exm, exc]
    pdf_params = [("Sección", f"{kind} {A:.2f} × {Hs:.2f} m"), ("Criterio de diseño", design),
                  ("Cuele", cut_type), ("Ø producción / vacío", f"{d1:.0f} / {d2:.0f} mm × {int(NB)}"),
                  ("Barra · eficiencia", f"{bar_ft:.1f} pies · {eff} %"), ("Explosivo", exm.label()),
                  ("Explosivo de corona", exc.label()), ("Método de carga", charge_method), ("Contorno", contour_mode)] + pdf_dano
    if cc_kw.get("cuneta"):
        pdf_params.append(("Cuneta", f"{cc_kw['cuneta_w']:.2f} × {cc_kw['cuneta_d']:.2f} m, hastial "
                                     f"{cc_kw['cuneta_side'].lower()}"))
    if cc_kw.get("contour_charge", CONTOUR_CHARGES[0]) != CONTOUR_CHARGES[0]:
        pdf_params.append(("Carguío del contorno", cc_kw["contour_charge"] +
                           (f"; {cc_kw['n_bottom']} cartucho(s) de fondo" if cc_kw.get("n_bottom") else "") +
                           (f"; cordón {cc_kw['cord_gm']:g} g/m" if cc_kw.get("cord") else "")))
    if vein:
        key = f"Producción|Avance en veta|{cut_type}"
    return res, exm, [exm, exc], pdf_params, key, section


# ---------------------------------------------------------------------------
res = None
err = None
method = None
ajuste = None
slot_op = None
try:
    if labor == "Avance":
        res, main_exp, used_exps, pdf_params, key, _sec = avance_sidebar()
    elif labor in ("Chimenea", "Pique"):
        methods = CHIMENEA_METHODS if labor == "Chimenea" else PIQUE_METHODS
        with st.sidebar.expander("Sección y método", expanded=True):
            method = st.selectbox("Método", methods)
            vkind = st.selectbox("Sección", VERTICAL_TYPES, index=0 if labor == "Chimenea" else 1)
            c1, c2 = st.columns(2)
            a = c1.number_input("Lado x / diámetro (m)", 1.0, 12.0, 1.8 if labor == "Chimenea" else 6.0, 0.1)
            b = c2.number_input("Lado y (m)", 1.0, 12.0, a, 0.1) if vkind.startswith("Rect") else a
            long_m = labor == "Chimenea" and method in CHIMENEA_METHODS[3:]
            length = st.number_input("Longitud de la chimenea (m)", 5.0, 150.0, 30.0, 1.0) if long_m else 30.0
            tramo = st.number_input("Altura de cada pega (m)", 1.0, 6.0, 3.0, 0.5) if long_m else 3.0
            lmax_v = st.number_input("Capacidad del equipo (pies)", 30.0, 200.0, 102.0, 1.0,
                                     help="Simba: hasta 102 pies (≈ 31.1 m).") if long_m else 102.0
            cut_o = None
            if not long_m and method not in (PIQUE_METHODS[0], PIQUE_METHODS[1], PIQUE_METHODS[5]):
                if st.checkbox("Elegir otro cuele", False):
                    cut_o = st.selectbox("Cuele", CUT_TYPES)
            dcen = st.number_input("Ø chimenea piloto / barreno central (m)", 0.1, 3.0, 1.5 if labor == "Chimenea" else 1.2,
                                   0.05) if method in (CHIMENEA_METHODS[6], PIQUE_METHODS[5]) else 1.5
            incl = st.slider("Inclinación de barrenos del cuele (° desde la horizontal)", 50, 75, 60) \
                if method in (PIQUE_METHODS[2], PIQUE_METHODS[3]) else 60
            vdip = 90
            if labor == "Chimenea":
                vdip = st.slider("Inclinación de la chimenea — dip (°)", 35, 90, 90,
                                 help="Respecto a la horizontal (90 = vertical). La malla se diseña en la sección "
                                      "perpendicular al eje y los taladros son paralelos al eje. Echaderos: ≥ 50–60°.")
        with st.sidebar.expander("Perforación y explosivo", expanded=False):
            dflt = {CHIMENEA_METHODS[3]: (64, 150, 1), CHIMENEA_METHODS[4]: (89, 102, 1), CHIMENEA_METHODS[5]: (114, 102, 1),
                    CHIMENEA_METHODS[6]: (64, 102, 1), CHIMENEA_METHODS[1]: (38, 127, 1),
                    CHIMENEA_METHODS[2]: (38, 64, 3)}.get(method, (38 if labor == "Chimenea" else 45, 102, 2))
            c1, c2 = st.columns(2)
            vd1 = c1.number_input("Ø producción (mm)", 22.0, 200.0, float(dflt[0]), 1.0)
            vd2 = c2.number_input("Ø vacío (mm)", 22.0, 250.0, float(dflt[1]), 1.0)
            vNB = c1.number_input("N° de vacíos", 1, 4, int(dflt[2]))
            vbar = c2.number_input("Barra (pies)", 3.0, 20.0, 8.0 if labor == "Chimenea" else 12.0, 0.5)
            veff = st.slider("Eficiencia (%)", 70, 100, 95, key="veff")
            vF = st.number_input("Error de perforación F (m)", 0.0, 0.5, 0.05, 0.005)
            vexp = explosive_picker("Explosivo", "Emulsión a granel" if vd1 >= 60 else "Emulnor 1000",
                                    '1 1/4" x 12"', f"ve{labor}{methods.index(method)}", abajo=labor == "Pique")
            contour = st.selectbox("Contorno", ["Recorte (S ≈ 13·D)", "Voladura controlada (S = K·Ø, q = 90·Ø²)"])
            ratio_blk = st.number_input("Dimensión mínima / bloque máximo", 2.0, 8.0, 3.0, 0.5,
                                        help="Verificación de atascos: el bloque mayor debe ser varias veces menor que la sección.")
            Et_v, dlo_v, kv = 1.5, 0.5, 0.8
            if method in (CHIMENEA_METHODS[4], CHIMENEA_METHODS[5]):
                Et_v, dlo_v = _et_do()
                if method == CHIMENEA_METHODS[5]:
                    kv = st.number_input("S / D_o", 0.5, 1.5, 0.8, 0.05)
        key = f"{labor}|{method}"
        ov = ss.overrides.get(key, (None, None))
        vs = build_vertical_section(vkind, a, b)
        vo = VerticalOptions(method=method, cut_type=cut_o, d1_mm=vd1, d2_mm=vd2, NB=int(vNB), bar_m=vbar * 0.3048,
                             eff=veff / 100, F=vF, length=length, tramo=tramo, contour=contour, d_central=dcen, Et=Et_v,
                             delta_o=dlo_v, k_vcr=kv, ratio_bloque=ratio_blk, inclin_deg=incl, B_override=ov[0],
                             SB=ov[1] or 1.25, Lmax_ft=lmax_v, dip_deg=float(vdip))
        res = run_vertical(labor, vs, rock, vexp, vo, cost)
        AG.update(correr=lambda M, k: run_vertical(labor, vs, rock, M.get(id(vexp), vexp), dataclasses.replace(vo), k), abajo=labor == "Pique", arriba=labor == "Chimenea")
        res = labor_ui.disenar(labor, res, lambda **k: run_vertical(labor, vs, rock, vexp, dataclasses.replace(vo, **k), cost), vo,
                               vs.min_dim / ratio_blk if labor == "Chimenea" else 0.5)
        main_exp = vexp
        used_exps = [vexp]
        pdf_params = [("Método", method), ("Sección", f"{vkind} {a:.2f} × {b:.2f} m"),
                      ("Ø producción / vacío", f"{vd1:.0f} / {vd2:.0f} mm × {int(vNB)}"), ("Barra", f"{vbar:.1f} pies"),
                      ("Explosivo", vexp.label()), ("Contorno", contour)]
        if labor == "Chimenea":
            pdf_params.append(("Inclinación de la chimenea", f"{vdip}°" + (" (vertical)" if vdip == 90 else "")))
    else:
        method = st.sidebar.selectbox("Método", METODOS_UI + [SLOT_METHOD, VEIN_METHOD], key="prod_method")
        if method == SLOT_METHOD:
            res, main_exp, used_exps, pdf_params = slot_sidebar()
            key = f"Producción|{method}"
        elif method == VEIN_METHOD:
            vo = VeinOptions()
            with st.sidebar.expander("Veta", expanded=True):
                st.caption("Galería o subnivel que avanza dentro de la veta: la malla es la de un avance y el material "
                           "volado se cuenta como producción (mineral + desmonte de las cajas).")
                c1, c2 = st.columns(2)
                vo.potencia = c1.number_input("Potencia de la veta (m)", 0.1, 30.0, 1.2, 0.05, key="vn_w",
                                              help="Ancho verdadero, perpendicular a las cajas.")
                vo.dip_deg = float(c2.slider("Buzamiento (°)", 20, 90, 70, key="vn_dip"))
                vo.hw_side = c1.radio("Caja techo hacia la", HW_SIDES, key="vn_side",
                                      help="Lado del frente (mirando el frente) hacia donde buza la veta.")
                vo.offset = c2.number_input("Desplazamiento del eje de la veta (m)", -10.0, 10.0, 0.0, 0.05, key="vn_off",
                                            help="Distancia horizontal, a media altura, entre el eje de la labor y el "
                                                 "centro de la veta (+ a la derecha).")
                vo.grade = c1.number_input("Ley in situ (0 = no calcular)", 0.0, 10000.0, 0.0, 0.1, key="vn_g")
                vo.grade_unit = c2.selectbox("Unidad de ley", GRADE_UNITS, key="vn_gu")
                if vo.grade:
                    vo.waste_grade = c1.number_input("Ley del desmonte", 0.0, 10000.0, 0.0, 0.1, key="vn_gw")
            with st.sidebar.expander("Voladura selectiva", expanded=False):
                vo.selective = st.checkbox("Disparar el mineral y el desmonte por separado", False, key="vn_sel",
                                           help="Circado / desquinche: se perfora todo el frente y se dispara en dos (o "
                                                "tres) pegas; cada una se limpia por separado. El cuele se ubica en la "
                                                "región del primer disparo.")
                if vo.selective:
                    vo.order = st.radio("Orden", SEL_ORDERS, key="vn_ord")
                    c1, c2 = st.columns(2)
                    vo.e_contact = c1.number_input("Sobrerotura en el contacto (m)", 0.0, 0.5, 0.10, 0.01, key="vn_ec",
                                                   help="Franja del dominio que aún no se vuela y que rompe el disparo "
                                                        "(sale con él).")
                    vo.residual = c2.number_input("Material no limpiado (%)", 0.0, 30.0, 5.0, 0.5, key="vn_res",
                                                  help="Parte de cada disparo que queda en el piso y sale con el "
                                                       "siguiente.") / 100
            cfn = (lambda sec_, y_: selective_cut_x(sec_, vo, y_)[0]) if vo.selective else None
            res, main_exp, used_exps, pdf_params, key, vsec = avance_sidebar(vein=True, cut_x_fn=cfn, prefer_burn=vo.selective)
            ajuste = frente_ui.aplicar(res, cost)          # antes del balance de la veta, que reparte el explosivo
            apply_vein(res, vsec, vo, ore, hw_rock, fw_rock, cost)
            if vo.selective:
                apply_selective(res, vsec, vo, ore, hw_rock, fw_rock,
                                selective_cut_x(vsec, vo, res.p["cut_center"][1])[1])
                key += "|selectiva"
            pdf_params = [("Método", VEIN_METHOD)] + pdf_params + [
                ("Veta (potencia · buzamiento)", f"{vo.potencia:.2f} m · {vo.dip_deg:.0f}° hacia la {vo.hw_side.lower()}"),
                ("Desplazamiento del eje de la veta", f"{vo.offset:+.2f} m")]
            if vo.selective:
                pdf_params.append(("Voladura selectiva", f"{vo.order}; sobrerotura {vo.e_contact:.2f} m; "
                                                         f"no limpiado {100 * vo.residual:.0f} %"))
            if vo.grade:
                pdf_params.append(("Ley in situ / desmonte", f"{vo.grade:g} / {vo.waste_grade:g} {vo.grade_unit}"))
        else:
            with st.sidebar.expander("Método de explotación", expanded=True):
                Dd, crit_d = DEFAULTS[method]
                full = una = False
                if method in (LARGOS, PROD_METHODS[3]):
                    una = st.radio("Galerías disponibles", ["Superior e inferior", "Solo la inferior (frente ciego)"], key=f"una_{PROD_METHODS.index(method)}",
                                   help="Frente ciego: no hay labor en el nivel de arriba. Se perfora, se carga y se limpia desde la misma galería, en retirada, y arriba queda roca. "
                                        "Con solo la galería superior no se diseña: la roca rota no tendría por dónde salir.").startswith("Solo")
                    if una:
                        st.info("**Frente ciego.** Taladros en realce desde la galería inferior; la chimenea slot también es ciega." if method == LARGOS else
                                "**VCR invertido.** Cada taladro lleva una carga por rebanada y todas salen en un solo disparo, de abajo hacia arriba: nadie vuelve a entrar bajo el tajeo abierto para recargar.")
                if method == PROD_METHODS[3]:
                    full = st.radio("Los taladros paralelos se perforan desde", ["Una galería", "Un corte inferior de todo el ancho" if una else "Un corte superior de todo el ancho"], index=int(not una), key=f"pd_{method[:6]}_{PROD_METHODS.index(method)}{'_c' if una else ''}",
                                    help="Un taladro paralelo empieza dentro de la labor. Desde una galería solo se cubre su propio ancho. Para un tajeo más ancho hay que abrir antes todo su techo "
                                         "(overcut) o perforar en abanico.").startswith("Un corte")
                    if method == PROD_METHODS[0] and not full:
                        Dd = 89
                criterion = st.selectbox("Criterio de burden", CRITERIA, index=CRITERIA.index(crit_d))
                po = ProdOptions(method=method, criterion=criterion, una_galeria=una)
                c1, c2 = st.columns(2)
                po.D_mm = c1.number_input("Ø perforación (mm)", 25.0, 250.0, float(114 if una and method == PROD_METHODS[3] else Dd), 1.0)
                geo = {PROD_METHODS[0]: (30.0, 10.0, 30.0) if full else (20.0, 4.0, 20.0), PROD_METHODS[1]: (20.0, 1.5, 15.0),
                       PROD_METHODS[2]: (20.0, 12.0, 15.0), PROD_METHODS[3]: (20.0, 8.0, 30.0),
                       PROD_METHODS[4]: (20.0, 8.0, 6.0), PROD_METHODS[5]: (4.0, 8.0, 5.0),
                       PROD_METHODS[6]: (15.0, 2.0, 3.0), PROD_METHODS[7]: (4.0, 2.0, 4.0),
                       PROD_METHODS[8]: (20.0, 15.0, 30.0), LARGOS: (20.0, 3.0, 20.0)}[method]
                if una:
                    geo = (20.0, 3.0, 15.0) if method == LARGOS else (20.0, 4.0, 8.0)
                lab_len = "Longitud de barreno (m)" if method in (PROD_METHODS[5], PROD_METHODS[7]) else "Largo del tajeo (m)"
                po.length = c2.number_input(lab_len, 1.0, 300.0, geo[0], 0.5)
                lab_w = {PROD_METHODS[4]: "Ancho de cámara (m)", PROD_METHODS[5]: "Ancho de cámara (m)"}.get(
                    method, "Potencia / ancho AV (m)")
                if method == LARGOS:
                    lab_w = "Potencia real de la veta (m)"
                wv = c1.number_input(lab_w, 0.1 if method == LARGOS else 0.5, 100.0, geo[1], 0.1)
                aviso_ancho = st.container()
                if method in (PROD_METHODS[4], PROD_METHODS[5]):
                    po.room = wv
                po.width = wv
                lab_h = {PROD_METHODS[2]: "Altura del abanico ascendente (m)", PROD_METHODS[4]: "Altura del banco (m)",
                         PROD_METHODS[5]: "Altura del banco (m)", PROD_METHODS[6]: "Altura de la tajada (m)",
                         PROD_METHODS[7]: "Altura de la tajada (m)", PROD_METHODS[8]: "Altura total de la cámara (m)"}.get(
                    method, "Altura entre niveles (m)")
                if una:
                    lab_h = "Alto del tajeo, desde el techo de la galería (m)"
                hv = c2.number_input(lab_h, 1.0, 120.0, geo[2], 0.5)
                po.height = hv
                po.up_h = hv
                if method == LARGOS:
                    st.markdown("**Veta y galería**")
                    c1, c2 = st.columns(2)
                    bz = c1.number_input("Buzamiento (°)", 40.0, 90.0, 75.0, 1.0, key="lg_dip")
                    az = mz.campo(c2, "rumbo_pr", "Azimut de la galería (°)", suf="_lg", help="Hacia donde avanza la explotación, desde la cara libre.")
                    rv = c1.number_input("Rumbo de la veta (°)", 0.0, 359.9, float(round(az, 1)), 5.0, key=f"lg_rum_{az:.1f}", help="Regla de la mano derecha: mirando hacia el rumbo, la veta buza a tu derecha.")
                    c2.metric("Buza hacia", f"{(rv + 90) % 360:.0f}°")
                    po.veta_n = tuple(float(q) for q in frente_ui.frente.Marco(az, "produccion", (1, 2)).normal(bz, (rv + 90) % 360))
                    dif = abs((rv - az + 90) % 180 - 90)
                    if dif > 45:
                        po.transversal = True
                        po.width = st.number_input("Ancho del tajeo, a lo largo del rumbo (m)", 3.0, 40.0, 10.0, 0.5, key="lg_wt")
                        po.length = round(wv / math.sin(math.radians(bz)) / max(math.sin(math.radians(dif)), 0.3), 1)
                        kx = -po.veta_n[2] / po.veta_n[0]
                        st.info(f"La galería cruza la veta ({dif:.0f}° con el rumbo): tajeo **transversal** de {po.length:.1f} m de caja a caja." + (
                            f" Los anillos se inclinan {min(math.degrees(math.atan(kx)), 30):.0f}° para seguir los contactos." if kx > 0.02 else ""))
                        if kx < -0.02:
                            st.warning(f"En este sentido los contactos se inclinan hacia la cara libre y los anillos quedan verticales. Con el azimut {(az + 180) % 360:.0f}° seguirían los contactos.")
                        if dif < 75:
                            st.caption("Los contactos se dibujan perpendiculares a la galería; con este ángulo, en planta son oblicuos.")
                    elif dif > 2:
                        st.info(f"La veta se aparta {100 * math.tan(math.radians(dif)):.0f} cm de la galería por cada metro de avance: la app diseña cada anillo por separado.")
                    if not po.transversal:
                        wm = st.number_input("Ancho mínimo del tajeo (m)", 0.5, 5.0, 1.0, 0.1, key="lg_min", help="Si la veta es más angosta, el tajeo se abre hasta este ancho y la diferencia cuenta como dilución planeada. "
                                             "En la mina Pope John, con vetas de 0.2 a 0.5 m, los tajeos quedaron de 2.3 a 2.9 m de ancho real.")
                        if wm > wv:
                            po.width, po.veta_m = wm, wv
                            st.info(f"La veta mide {wv:.2f} m y el tajeo se abre a {wm:.2f} m: cerca de {100 * (1 - wv / wm):.0f} % de dilución planeada, antes de contar la sobrerotura.")
                    po.desde = DESDE[1] if una else st.radio("Se perfora desde", DESDE, key="lg_desde")
                    po.trazado = st.selectbox("Trazado de los taladros", TRAZADOS, key="lg_tr", help="Automática: compara paralela, mixta y abanico, y elige la que cubre la veta con menos metros perforados.")
                    c1, c2 = st.columns(2)
                    lg_s = 0.0 if una else c1.number_input("Galería superior: distancia al centro de la veta (m)", -15.0, 15.0, 0.0, 0.1, key="lg_ys", help="Medida en el piso de la galería. Positiva a la izquierda, mirando hacia el avance.")
                    lg_i = c2.number_input("Galería inferior: distancia al centro de la veta (m)", -15.0, 15.0, 0.0, 0.1, key="lg_yi", help="Medida en el techo de la galería.")
                    po.ce0_key = st.selectbox("Tipo de roca (Tabla 24.4)", list(CE0_TABLE), index=1, key="lg_ce")
                    po.breakthrough = st.toggle("Taladros pasantes a la galería inferior", True, key="lg_pas") if po.desde == DESDE[0] else True
                    if una:
                        z_ = ev.zona_luz(max(rock.RMR - 5, 0), po.width / math.sin(math.radians(bz)))
                        st.caption(f"El techo ciego tiene {po.width / math.sin(math.radians(bz)):.1f} m de luz: {z_} según Pakalnis, con RMR76 {max(rock.RMR - 5, 0):.0f}. No hay galería arriba para poner cables.")
                        if bz < 50:
                            st.warning("Con menos de 50° la roca rota puede no bajar sola a la galería.")
                    elif not po.breakthrough:
                        po.toe_gap = st.number_input("Puente sobre la galería inferior (m)", 0.3, 5.0, 1.0, 0.1, key="lg_pu")
                if method in (PROD_METHODS[0], PROD_METHODS[1]):
                    lab_dip = "Buzamiento de la veta / inclinación de los taladros (°)" if method == PROD_METHODS[1] \
                        else "Inclinación de los taladros paralelos (°)"
                    po.dip_deg = st.slider(lab_dip, 45, 90, 90, help="90° = verticales. El carrusel del Simba gira en "
                                           "'dip' para perforar los taladros paralelos inclinados.")
                    if po.dip_deg < 90:
                        po.dip_side = 1.0 if st.radio("Sentido de la inclinación", ["Hacia −y (izquierda)",
                                                      "Hacia +y (derecha)"], horizontal=True).startswith("Hacia −") else -1.0
                    tipo = st.radio("Perforación", ["Pasante (conecta las dos labores)", "Ciega"], horizontal=True,
                                    help="Pasante: el taladro sale a la labor inferior. Ciega: se deja un puente de roca "
                                         "sobre la labor inferior.")
                    po.breakthrough = tipo.startswith("Pasante")
                    if not po.breakthrough:
                        po.toe_gap = st.number_input("Puente sobre la labor inferior (m)", 0.3, 5.0, 1.0, 0.1)
                if method == PROD_METHODS[2]:
                    po.fan_type = st.radio("Abanico", ["Ascendente", "Descendente", "Ambos sentidos"], horizontal=True)
                    if po.fan_type != "Ascendente":
                        po.down_h = st.number_input("Altura del abanico descendente (m)", 1.0, 40.0, 10.0, 0.5)
                    po.ce0_key = st.selectbox("Tipo de roca (Tabla 24.4)", list(CE0_TABLE), index=1)
                    po.SB = st.slider("S/B (1.3–2)", 1.3, 2.0, 2.0, 0.05)
                if method == PROD_METHODS[3]:
                    po.k_vcr = st.number_input("S / D_o", 0.6, 1.5, 1.0, 0.05)
                    if po.una_galeria:
                        po.f_reb = st.number_input("Altura de rebanada / D_o", 0.7, 1.33, 1.0, 0.05, help="Hacia arriba hay una sola cara libre y el hueco se va cerrando. Liu y otros (2018) pasaron de 1.07 a 0.93–1.0 para romper 32 m, con salida por los dos extremos.")
                    po.Et, po.delta_o = _et_do()
                    if not una:
                        po.corona = st.number_input("Altura del pilar corona (m)", 1.0, 20.0, 6.0, 0.5)
                if method == PROD_METHODS[4]:
                    po.pillar = st.number_input("Lado del pilar (m)", 2.0, 30.0, 6.0, 0.5)
                if method in (PROD_METHODS[4], PROD_METHODS[5]):
                    st.markdown("**Galería piloto**")
                    c1, c2 = st.columns(2)
                    po.h_head = c1.number_input("Alto (m)", 2.0, 10.0, 4.0, 0.1, key="dm_hh", help="Galería que se abre primero, encima del banco. El techo queda a banco + galería, y el pilar mide la suma de ambas.")
                    if method == PROD_METHODS[4]:
                        gw = c2.number_input("Ancho (m)", 2.0, 100.0, float(wv), 0.1, key=f"cp_gw{wv}", help="Igual al ancho de cámara: todos los taladros son verticales. Más angosta: la app perfora vertical donde cabe el equipo y en abanico hacia los pilares.")
                        with st.popover("Equipo de perforación", width="stretch"):
                            c1, c2 = st.columns(2)
                            ph_ = c1.number_input("Altura del pivote (m)", 0.8, 2.5, 1.4, 0.05, key="cp_ph")
                            cw_ = c2.number_input("Carrusel: ancho (m)", 0.3, 4.0, 1.2, 0.05, key="cp_cw")
                            ch_ = c1.number_input("Carrusel: alto (m)", 0.2, 3.0, 0.8, 0.05, key="cp_ch")
                            po.Lmax_ft = c2.number_input("Longitud máxima (pies)", 10.0, 200.0, 102.0, 1.0, key="cp_lm")
                        po.piloto = DrillSetup(kind="Rectangular", width=min(gw, wv), height=po.h_head, pivot_h=ph_, car_w=cw_, car_h=ch_)
                if method == PROD_METHODS[6]:
                    po.incl_deg = st.slider("Inclinación de los barrenos (°)", 50, 65, 60)
                if method == PROD_METHODS[8]:
                    po.phase_h = st.number_input("Altura de cada banco (m)", 2.0, 20.0, 8.0, 0.5)
                    po.orient_h = st.radio("Banqueo", ["Vertical (50–65 mm)", "Horizontal (32–45 mm)"]) .startswith("Horiz")
                if method == PROD_METHODS[2]:
                    po.fan_stem = st.selectbox("Retacado de los anillos", FAN_STEMMING)
                    po.ring_dip = st.slider("Inclinación del anillo — dip (°)", 60, 90, 90,
                                            help="90° = anillo vertical. El carrusel gira en 'dip' e inclina el plano "
                                                 "del abanico hacia el slot.")
            if criterion.startswith("Konya"):
                with st.sidebar.expander("Konya: ecuación y correcciones", expanded=True):
                    po.konya_eq = st.selectbox("Ecuación del burden", KONYA_EQS)
                    if "6.3" in po.konya_eq:
                        po.stv = st.number_input("Potencia relativa por volumen Stv (ANFO = 100)", 50.0, 250.0, 100.0, 5.0)
                    po.Kd = KONYA_KD[st.selectbox("Kd — orientación de los estratos (Tabla 6.3)", list(KONYA_KD), index=2)]
                    po.Ks = KONYA_KS[st.selectbox("Ks — estructura geológica (Tabla 6.4)", list(KONYA_KS), index=1)]
                    po.Kr = KONYA_KR[st.selectbox("Kr — número de hileras (Tabla 6.2)", list(KONYA_KR), index=0)]
                    po.konya_delayed = st.radio("Iniciación entre taladros de una fila", ["Retardada", "Instantánea"],
                                                horizontal=True) == "Retardada"
                    po.konya_S = st.checkbox("Espaciamiento por la relación de rigidez L/B (ecs. 7.1–7.4)", True)
                    st.caption("Taco T = 0.7·B (ec. 6.4); sobreperforación J = 0.3·B (ec. 6.6) en bancos.")
            elif criterion.startswith("Ash"):
                with st.sidebar.expander("Ash", expanded=True):
                    po.Kb = st.number_input("Constante Kb", 15.0, 45.0, 30.0, 1.0,
                                            help="Plantilla del curso: 25 (ANFO) y 30 (emulsión).")
            if method == LARGOS:
                with st.sidebar.expander("Galerías y equipo", expanded=False):
                    def _gal(nm, k, y):
                        st.markdown(f"**{nm}**")
                        kd = st.selectbox("Sección", GALLERY_TYPES, key=f"lg_k{k}")
                        c1, c2 = st.columns(2)
                        w_, h_ = c1.number_input("Ancho (m)", 2.0, 20.0, 4.0, 0.1, key=f"lg_w{k}"), c2.number_input("Alto (m)", 2.0, 8.0, 4.0, 0.1, key=f"lg_h{k}")
                        return DrillSetup(kind=kd, width=w_, height=h_, radius=min(1.0, w_ / 2) if kd.startswith("Baúl") else None, top_w=round(0.8 * w_, 2) if kd.startswith("Trap") else None, drift_y=y)
                    po.other = _gal("Galería inferior", "i", lg_i)
                    po.drill = DrillSetup(kind=po.other.kind, width=po.other.width, height=po.other.height, radius=po.other.radius, top_w=po.other.top_w) if una else _gal("Galería superior", "s", lg_s)
                    st.markdown("**Equipo de perforación**")
                    c1, c2 = st.columns(2)
                    po.drill.pivot_h = c1.number_input("Altura del pivote (m)", 0.8, 2.5, 1.4, 0.05, key="lg_ph")
                    po.drill.car_w = c2.number_input("Carrusel: ancho (m)", 0.3, 4.0, 1.2, 0.05, key="lg_cw", help="Rectángulo que ocupa el carrusel en la sección. Míralo en el catálogo de tu equipo.")
                    po.drill.car_h = c1.number_input("Carrusel: alto (m)", 0.2, 3.0, 0.8, 0.05, key="lg_ch")
                    po.Lmax_ft = c2.number_input("Longitud máxima (pies)", 30.0, 200.0, 102.0, 1.0, key="lg_lm")
                    po.rod_ft = c1.number_input("Barra (pies)", 4.0, 6.0, 5.0, 1.0, key="lg_ba")
                    if max(po.drill.width, po.other.width) > 6:
                        z = ev.zona_luz(max(rock.RMR - 5, 0), max(po.drill.width, po.other.width))
                        st.caption(f"Con RMR76 {max(rock.RMR - 5, 0):.0f}, una luz de {max(po.drill.width, po.other.width):.1f} m es {z} según Pakalnis.")
            elif method in PROD_METHODS[:4]:
                with st.sidebar.expander("Labor de perforación y equipo", expanded=False):
                    parallel = method != PROD_METHODS[2]
                    dk = st.selectbox("Sección de la labor", GALLERY_TYPES, index=0 if not full else 3, disabled=full,
                                      key=f"dk{full}")
                    dpre = st.selectbox("Sección típica", list(PRESETS), index=3 if method == PROD_METHODS[1] else 5,
                                        key=f"dpre{method[:6]}")
                    ddim = PRESETS.get(dpre) or (4.0, 4.0)
                    c1, c2 = st.columns(2)
                    dw = c1.number_input("Ancho (m)", 2.0, 8.0, float(ddim[0]), 0.1, key=f"dw{dpre}") if not full else wv + 0.4
                    if full:
                        c1.metric("Ancho (m)", f"{dw:.1f}", help="Todo el ancho del tajeo más 0.2 m por lado para el equipo.")
                    dh = c2.number_input("Alto (m)", 2.0, 8.0, float(ddim[1]), 0.1, key=f"dh{dpre}")
                    dr = st.number_input("Radio del baúl (m)", 0.1, dw / 2, min(1.0, dw / 2), 0.05) \
                        if dk.startswith("Baúl") and not full else None
                    dtw = st.number_input("Ancho en el techo (m)", 0.5, dw, round(0.8 * dw, 2), 0.05) \
                        if dk.startswith("Trap") and not full else None
                    st.markdown("**Equipo de perforación**")
                    c1, c2 = st.columns(2)
                    ph = c1.number_input("Altura del pivote (m)", 0.8, 2.5, 1.4, 0.05,
                                         help="Punto de giro del equipo sobre el piso de la labor: 1.3–1.5 m típico.")
                    py_ = c2.number_input("Pivote: desplazamiento lateral (m)", -3.0, 3.0, 0.0, 0.05) if not parallel else 0.0
                    cw = c1.number_input("Carrusel: ancho (m)", 0.3, 4.0, 1.2, 0.05,
                                         help="Rectángulo que encierra el carrusel en la sección; varía por equipo "
                                              "(consulte el catálogo del fabricante).")
                    chh = c2.number_input("Carrusel: alto (m)", 0.2, 3.0, 0.8, 0.05)
                    cdz = c1.number_input("Carrusel: desfase vertical (m)", -1.5, 1.5, 0.0, 0.05,
                                          help="Posición del centro del rectángulo respecto al pivote.")
                    nd, dy_ = 1, 0.0
                    if parallel and not full:
                        dy_ = st.number_input("Eje de la galería respecto al eje del tajeo (m)", -10.0, 10.0, 0.0, 0.05,
                                              help="Se perfora desde una sola galería por nivel.")
                    st.markdown("**Capacidad del equipo de taladros largos**")
                    c1, c2 = st.columns(2)
                    po.Lmax_ft = c1.number_input("Longitud máxima (pies)", 30.0, 200.0, 102.0, 1.0,
                                                 help="Simba: hasta 102 pies (≈ 31.1 m) con barras de extensión.")
                    po.rod_ft = c2.number_input("Barra (pies)", 4.0, 6.0, 5.0, 1.0)
                    po.drill = DrillSetup(kind=dk if not full else "Rectangular", width=dw, height=dh, radius=dr, top_w=dtw,
                                          pivot_h=ph, pivot_y=py_, car_w=cw, car_h=chh, car_dz=cdz, n_drifts=int(nd),
                                          drift_y=dy_, full_width=full)
                    if parallel and not full and wv > ancho_paralelo(po.drill):
                        piso = po.drill.section().floor_width
                        with aviso_ancho:
                            st.error(f"El tajeo mide {wv:.1f} m y la galería {piso:.1f} m: en paralelo no se puede cubrir todo el ancho.")
                            op = ["Solo el ancho de la galería"] if method == PROD_METHODS[3] else ["Abanico desde la misma galería", "Paralelos, solo el ancho de la galería"]
                            sol = st.radio("Diseñar", op, key=f"pd_sol_{len(op)}")
                            st.caption("La otra salida es ensanchar la galería o elegir «Un corte superior de todo el ancho»."
                                       + (" El abanico se dibuja con cajas verticales." if po.dip_deg < 90 and sol.startswith("Aban") else ""))
                            if sol.startswith("Aban"):
                                method = po.method = PROD_METHODS[2]
                                if criterion == DEFAULTS[PROD_METHODS[0]][1]:
                                    criterion = po.criterion = DEFAULTS[method][1]      # consumo específico, el de los abanicos
                                    st.caption("Burden por consumo específico, el criterio para abanicos en subniveles.")
                                po.fan_type, po.down_h, parallel, po.dip_deg = "Descendente", hv, False, 90.0
                                po.ce0_key = st.selectbox("Tipo de roca (Tabla 24.4)", list(CE0_TABLE), index=1, key="pd_ce0")
                                po.SB = st.slider("S/B del abanico", 1.3, 2.0, 2.0, 0.05, key="pd_sb")
                                po.fan_stem = st.selectbox("Retacado de los anillos", FAN_STEMMING, key="pd_ret")
                    if full:
                        z = ev.zona_luz(max(rock.RMR - 5, 0), dw)
                        (aviso_ancho.info if z == "estable" else aviso_ancho.warning)(f"Antes de perforar hay que abrir un corte {'inferior' if una else 'superior'} de {dw:.1f} × {dh:.1f} m en todo el tajeo. Con RMR76 {max(rock.RMR - 5, 0):.0f}, esa luz es {z} según Pakalnis"
                                         + ("." if z == "estable" else ": sostenla o reduce el ancho."))
                    lvl = "inferior" if parallel else {"Ascendente": "superior", "Descendente": "inferior"}.get(
                        po.fan_type, "superior e inferior")
                    if not una:
                        st.markdown(f"**Galería del otro nivel ({lvl})**")
                    po.other_on = not una and st.checkbox(f"Dibujar la galería {lvl}", True, key="oth_on",
                                              help="Galería de extracción / undercut bajo el tajeo (taladros paralelos) o "
                                                   "galería del nivel siguiente hacia donde llegan los abanicos.")
                    if po.other_on:
                        ok_ = st.selectbox("Sección de la galería", GALLERY_TYPES, index=0, key="oth_k")
                        c1, c2 = st.columns(2)
                        ow = c1.number_input("Ancho (m) ", 2.0, 101.0, wv if full else 4.0, 0.1, key=f"oth_w{int(full)}_{wv if full else 0}",
                                             help="Con corte superior de todo el ancho, abajo también se abre el corte inferior de todo el ancho." if full else None)
                        oh = c2.number_input("Alto (m) ", 2.0, 10.0, 4.0, 0.1, key="oth_h")
                        orr = min(1.0, ow / 2) if ok_.startswith("Baúl") else None
                        otw = round(0.8 * ow, 2) if ok_.startswith("Trap") else None
                        ody = c1.number_input("Desplazamiento lateral (m)", -10.0, 10.0, 0.0, 0.1, key="oth_dy")
                        po.other = DrillSetup(kind=ok_, width=ow, height=oh, radius=orr, top_w=otw, drift_y=ody)
                    st.caption("Una sola labor de perforación por nivel; el carrusel gira con el 'dip' de cada taladro.")
            if method == PROD_METHODS[3]:
                po.slot_on = False          # VCR: la cara libre es el corte inferior (undercut), sin chimenea slot
            if method in (*PROD_METHODS[:3], LARGOS):
                with st.sidebar.expander("Chimenea slot (cara libre inicial)", expanded=False):
                    po.slot_on = st.checkbox("Incluir chimenea slot", True, key=f"so{method[:6]}",
                                             help="En taladros largos la producción arranca hacia una chimenea slot "
                                                  "ensanchada de caja a caja.")
                    if po.slot_on:
                        so = SlotOptions(widen=True)
                        ci = "_c" if una else ""
                        so.kind = st.selectbox("Sección", VERTICAL_TYPES, index=0, key="ps_kind")
                        c1, c2 = st.columns(2)
                        so.a = c1.number_input("Lado transversal (m)", 1.2, 6.0, 2.0, 0.1, key="ps_a")
                        so.b = c2.number_input("Lado longitudinal (m)", 1.2, 6.0, 2.0, 0.1, key="ps_b") \
                            if so.kind.startswith("Rect") else so.a
                        so.direction = SLOT_DIR[1] if una else st.radio("Perforación del slot", SLOT_DIR, key="ps_dir")
                        so.cut = st.selectbox("Cuele", SLOT_CUTS, key="ps_cut")
                        so.blast = st.selectbox("Voladura del slot", SLOT_BLAST[1:] if una else SLOT_BLAST, key="ps_bl" + ci, help="Una chimenea ciega se dispara completa: para cargarla por tramos habría que entrar bajo ella." if una else None)
                        c1, c2 = st.columns(2)
                        so.D1_mm = c1.number_input("Ø cargados (mm)", 45.0, 115.0, 63.5, 0.5, key="ps_d1")
                        so.D2_mm = c2.number_input("Ø vacíos (mm)", 64.0, 203.0, 203.0 if una else 101.6, 0.5, key="ps_d2" + ci)
                        so.NB = 7 if so.cut.startswith("Malla") else c1.number_input("N° de vacíos", 1, 12 if so.cut.startswith("Holm") else 7 if una else 4, 3 if una else 2, key="ps_nb" + ci)
                        so.booster_kg = c2.number_input("Booster (kg)", 0.0, 1.0, 0.15, 0.01, key="ps_bo")
                        if so.blast.startswith("Por tramos"):
                            so.tramo = c1.number_input("Altura del tramo (m)", 1.0, 8.0, 3.0, 0.5, key="ps_tr")
                        so.blind = una or st.radio("Tipo", ["Pasante", "Ciega"], horizontal=True, key="ps_bd") == "Ciega"
                        if so.blind and not una:
                            so.toe_gap = st.number_input("Puente (m)", 0.3, 5.0, 1.0, 0.1, key="ps_tg")
                        if una:
                            _sobre(so, po.height, "ps")
                        so.widen = st.checkbox("Ensanchar de caja a caja (cámara slot)", True, key="ps_wd")
                        if method == LARGOS and so.widen:
                            po.ensanche_fan = st.checkbox("Si la veta es más ancha que la galería, llevar el slot hasta las cajas con abanicos", True, key="ps_fan",
                                                          help="Como en la mina Bousquet 2: tajeos de 15 m con acceso de 5 m, chimenea al centro y abanicos a los lados (Henning y otros, 2001).")
                        if so.widen:
                            so.slot_w = c1.number_input("Espesor de la cámara slot (m)", 2.0, 10.0, 4.0, 0.5, key="ps_sw")
                            so.SB = c2.slider("S/B ensanche", 1.0, 1.2, 1.1, 0.05, key="ps_sb")
                        so.alpha = 0.01
                        po.slot = so
                        st.caption("La chimenea se perfora con la misma inclinación de los taladros paralelos y su ensanche "
                                   "abarca todo el ancho del tajeo; la primera fila de producción sale hacia ella con el "
                                   "burden y espaciamiento de producción.")
            if method in (*PROD_METHODS[:8], LARGOS):
                rp_m = method in (PROD_METHODS[4], PROD_METHODS[5])
                with st.sidebar.expander("Sobrerotura y estabilidad por dominios (pilares, techo y piso)" if rp_m else
                                         "Sobrerotura y dilución por dominios (cajas)", expanded=False):
                    dmo, hw_, fw_ = DomainOptions(), hw_rock or ore, fw_rock or ore      # sin cajas propias, la del mineral
                    dmo.on = st.checkbox("Evaluar sobrerotura, dilución y estabilidad", True, key="dm_on",
                                         help="Usa el mineral, la caja techo y la caja piso del apartado Macizo rocoso.")
                    if dmo.on:
                        st.caption(f"Rocas del apartado Macizo rocoso — VPP crítica: mineral {ore.ppv_crit:,.0f}, caja "
                                   f"techo {hw_.ppv_crit:,.0f}, caja piso {fw_.ppv_crit:,.0f} mm/s" + ("" if multi else ". Usas la misma roca para las cajas; si son otra, actívalas ahí."))
                        inclined = method in (PROD_METHODS[0], PROD_METHODS[1]) and po.dip_deg < 90 or method == LARGOS and not po.transversal and bz < 89
                        if rp_m:
                            st.caption("Cámaras y pilares: los pilares son mineral (apartado Macizo rocoso); se evalúan "
                                       "su ancho efectivo y su FS, el techo (abertura de Barton) y el piso.")
                        elif inclined:
                            st.caption("Con taladros inclinados, la caja techo es la pared que queda sobre el mineral "
                                       "(lado hacia el que buza la veta).")
                        else:
                            dmo.hw_side = -1.0 if st.radio("Caja techo al lado", ["−y (izquierda)", "+y (derecha)"],
                                                           horizontal=True, key="dm_side").startswith("−") else 1.0

                        dmo.hw, dmo.fw = hw_, fw_
                        if rp_m:
                            st.caption("Manto: el techo es la caja techo y el piso es la caja piso.")
                            c1, c2 = st.columns(2)
                            roof_is = c1.selectbox("Techo", ["Caja techo (estéril)", "Mineral"], key="dm_rw")
                            floor_is = c2.selectbox("Piso", ["Mineral", "Caja piso (estéril)"], key="dm_fw")
                            dmo.roof_waste = roof_is.startswith("Caja")
                            dmo.floor_waste = floor_is.startswith("Caja")
                            dmo.back = hw_ if dmo.roof_waste else None
                            dmo.floor = fw_ if dmo.floor_waste else None
                            st.markdown("**Pilares y techo**")
                            c1, c2 = st.columns(2)
                            if method == PROD_METHODS[5]:
                                po.pillar = c1.number_input("Lado del pilar (m)", 2.0, 30.0, 6.0, 0.5, key="dm_pw")
                            dmo.depth = c2.number_input("Profundidad (m)", 10.0, 2500.0, 200.0, 10.0, key="dm_H")
                            dmo.h_head = po.h_head if po.piloto is None or po.piloto.width >= po.room - 0.05 else 0.0      # más angosta: a los lados la roca sigue sobre el banco
                            dmo.rho_over = c2.number_input("ρ recubrimiento (t/m³)", 1.8, 4.0, 2.7, 0.05, key="dm_ro")
                            dmo.esr = c1.number_input("ESR (Barton)", 0.8, 5.0, 3.0, 0.1, key="dm_esr",
                                                      help="Labores mineras temporales: 3–5; permanentes: 1.6.")
                            dmo.K_hg = c2.number_input("K Hedley–Grant (MPa)", 20.0, 300.0, 133.0, 1.0, key="dm_khg")
                        if method == PROD_METHODS[2] and po.fan_type != "Descendente":
                            bk = st.selectbox("Techo / corona sobre los abanicos", ["Mineral", "Caja techo"], key="dm_bk")
                            dmo.back = ore if bk == "Mineral" else hw_
                        if method in (PROD_METHODS[6], PROD_METHODS[7]):
                            st.caption("Corte y relleno: el techo de la tajada es mineral (apartado Macizo rocoso) y el "
                                       "piso es relleno. El daño al techo no diluye, pero afecta la seguridad del "
                                       "frente; las cajas sí diluyen.")
                        st.markdown("**Vibración y sobrerotura**")
                        c1, c2, c3 = st.columns(3)
                        dmo.K = mz.campo(c1, "hp_k", "K (H–P)", suf="_d")
                        dmo.alpha = mz.campo(c2, "hp_a", "α (H–P)", suf="_d")
                        dmo.n_ob = c3.number_input("n × VPP crít.", 1.0, 8.0, 4.0, 0.5, key="dm_n",
                                                   help="Umbral de sobrerotura = n × VPP crítica de la caja. El valor 4 es del curso y coincide con el del proyecto MRD canadiense, citado por Liu y otros (1998).")
                        dmo.edge_mode = st.selectbox("Taladros de borde", EDGE_MODES, key="dm_em")
                        if dmo.edge_mode == EDGE_MODES[1]:
                            dmo.edge_factor = st.slider("Factor de carga en el borde", 0.15, 1.0, 0.6, 0.05, key="dm_f")
                        elif dmo.edge_mode == EDGE_MODES[2]:
                            dmo.elos_target = st.number_input("ELOS objetivo (m)", 0.0, 3.0, 0.3, 0.05, key="dm_t")
                        if dmo.edge_mode != EDGE_MODES[0]:
                            dmo.edge_tech = st.selectbox(
                                "Técnica de carguío en el borde", EDGE_TECH, key="dm_tech",
                                help="Cómo se logra la carga reducida en la fila paralela al contacto: string loading "
                                     "(cordón de emulsión más delgado que el taladro), tubo de PVC que desacopla la "
                                     "carga o cargas seccionadas con tacos inertes.")
                            if dmo.edge_tech == EDGE_TECH[1]:
                                dmo.string_min = st.slider("Carga mínima del string loading (% de la plena)", 20, 60, 30,
                                                           5, key="dm_smin") / 100
                            elif dmo.edge_tech == EDGE_TECH[2]:
                                dmo.pvc = st.selectbox("Tubo de PVC (Ø nominal)", list(PVC_ID_MM), index=2, key="dm_pvc")
                            elif dmo.edge_tech == EDGE_TECH[3]:
                                dmo.deck_len = st.number_input("Longitud de cada carga (m)", 0.3, 6.0, 1.5, 0.1,
                                                               key="dm_dl")
                        c1, c2 = st.columns(2)
                        dmo.grade = c1.number_input("Ley in situ del mineral", 0.0, 1000.0, 0.0, 0.1, key="dm_g")
                        dmo.grade_unit = c2.selectbox("Unidad", GRADE_UNITS, key="dm_gu")
                        st.caption("K y α de Holmberg–Persson son propios de cada sitio: calíbrelos con monitoreo de "
                                   "vibraciones para que el ELOS estimado sea confiable.")
                    po.domains = dmo
            with st.sidebar.expander("Parámetros del esquema", expanded=False):
                c1, c2 = st.columns(2)
                fdef = {PROD_METHODS[5]: 1.45, PROD_METHODS[6]: 0.85, PROD_METHODS[7]: 1.20}.get(method, 1.0)
                po.f = c1.number_input("Factor de fijación f", 0.8, 1.6, fdef, 0.05,
                                       help="Langefors: vertical 1.0; 3:1 0.9; 2:1 0.85. Holmberg: arriba/horizontal 1.45; abajo 1.20")
                if method != PROD_METHODS[2]:
                    po.SB = c2.number_input("S/B", 1.0, 2.0, 1.5 if method == LARGOS else 1.25, 0.05)
                po.rows_blast = c1.number_input("Filas por voladura", 1, 50, 1 if una and method == PROD_METHODS[3] else 3)
                po.col_ratio = c2.number_input("Columna / fondo", 0.3, 1.0, 0.5 if method != PROD_METHODS[2] else 0.6, 0.05)
                if method in (*PROD_METHODS[:3], LARGOS):
                    po.full_column = st.checkbox("Carga continua en toda la longitud del taladro", True,
                                                 help="Taladros largos: la columna llega a todo el taladro descontando "
                                                      "el taco de boca y el iniciador va en el fondo. Desmarque para "
                                                      "cargas espaciadas (decks).")
                if not po.full_column or method not in (*PROD_METHODS[:3], LARGOS):
                    po.q_deck_max = c1.number_input("Carga máx. por sección de taladro (kg)", 20.0, 500.0, 150.0, 10.0)
                if method == LARGOS:
                    po.c_boca = st.slider("Abanico: la carga empieza donde los taladros se separan (× S)", 0.15, 0.6, 0.5, 0.05, key="lg_cb",
                                          help="Cerca de la galería los taladros se juntan y por eso se deja la boca sin carga. Con 0.5 la app carga menos que las minas publicadas con mallas parecidas: "
                                               "de 0.25 a 0.30 kg/t, contra 0.40 en Ernest Henry y de 0.37 a 0.45 en MATSA. Bájalo para acercarte a tu factor de carga real y revisa la dilución.")
                po.k_T = c2.number_input("Factor de retacado", 0.5, 2.0, 1.0, 0.1)
                po.alpha = c1.number_input("Desviación (m/m)", 0.0, 0.05, 0.01, 0.005)
                po.e_coll = c2.number_input("Error de emboquille (m)", 0.0, 0.3, 0.05, 0.01)
                po.staggered = st.checkbox("Malla al tresbolillo", True) if method != LARGOS else False
                ab_ = po.desde != DESDE[1] if method == LARGOS else po.fan_type != "Ascendente" if method == PROD_METHODS[2] else not una if method == PROD_METHODS[3] else method in (*PROD_METHODS[:2], PROD_METHODS[4]) or method == PROD_METHODS[8] and not po.orient_h
                ar_ = po.desde != DESDE[0] if method == LARGOS else po.fan_type != "Descendente" if method == PROD_METHODS[2] else una if method == PROD_METHODS[3] else method == PROD_METHODS[6]
                comb = False
                if AG["k"] == 2 and ab_ and not ar_ and method != PROD_METHODS[3]:
                    if method == LARGOS and po.breakthrough:
                        st.caption("Tus taladros son pasantes: el agua drena a la galería inferior y no debería estancarse. Elige «agua que fluye» o apaga «Taladros pasantes a la galería inferior».")
                    comb = st.toggle("Carga combinada: emulsión donde hay agua y ANFO arriba", False, key="ag_comb", help="Solo si puedes bombear el agua que la emulsión empuja hacia arriba antes de echar el ANFO.")
                cam_, AG["cambiar"] = AG["cambiar"], AG["cambiar"] and not comb
                pexp = explosive_picker("Explosivo", "ANFO (granel)" if po.D_mm >= 51 else "Emulnor 1000",
                                        '1 1/4" x 12"', f"pe{PROD_METHODS.index(method)}", abajo=ab_)
                AG["cambiar"] = cam_
                if comb and pexp.granel and pexp.agua < 1:
                    po.agua_fondo, po.ex_fondo = AG["hw"], make_explosive("Emulsión a granel")
                    AG["avisos"].clear()
                elif comb:
                    st.caption("La carga combinada es para ANFO u otro agente a granel sin resistencia al agua.")
            if method in (PROD_METHODS[5], PROD_METHODS[7]) or (method == PROD_METHODS[8] and po.orient_h):
                with st.sidebar.expander("Voladura controlada del contorno", expanded=False):
                    st.caption("Recorte (Holmberg, corona): S = K·Ø, B = S/0.8, q = 90·Ø². "
                               + ("En breasting se recorta el techo y/o las paredes (contactos de la veta)."
                                  if method == PROD_METHODS[7] else
                                  "En el banqueo el techo ya está excavado; se recortan las paredes (pilares)."))
                    c1, c2 = st.columns(2)
                    if method == PROD_METHODS[7]:
                        po.ctrl_roof = c1.checkbox("Recorte del techo", True, key="pc_roof")
                    po.ctrl_walls = c2.checkbox("Recorte de paredes" if method == PROD_METHODS[7] else
                                                "Recorte de paredes (pilares)", method != PROD_METHODS[7], key="pc_walls")
                    if po.ctrl_roof or po.ctrl_walls:
                        po.K_c = c1.number_input("K (S = K·Ø)", 10.0, 20.0, 15.0, 0.5, key="pc_K")
                        po.c_off = c2.number_input("Separación del contorno (m)", 0.0, 0.3, 0.10, 0.01, key="pc_off")
                        po.contour_charge = st.selectbox("Carguío del contorno", CONTOUR_CHARGES, index=1, key="pc_cc")
                        if po.contour_charge != CONTOUR_CHARGES[0]:
                            po.exc = explosive_picker("Explosivo de contorno", "Emulnor 500", '1" x 12"', "pcx",
                                                      allow_bulk=False, principal=False)
                            c1, c2 = st.columns(2)
                            po.n_bottom = int(c1.number_input("Cartuchos de fondo", 0, 3, 1, key="pc_nf"))
                            spaced = po.contour_charge == CONTOUR_CHARGES[1]
                            po.cord = c2.checkbox("Cordón detonante", spaced, key=f"pc_cord{spaced}")
                            if po.cord:
                                po.cord_gm = c1.number_input("Cordón (g/m)", 3.0, 12.0, 5.0, 0.5, key="pc_gm")
            key = f"Producción|{method}"
            ov = ss.overrides.get(key, (None, None))
            po.B_override = ov[0]
            if ov[1]:
                po.SB = ov[1]
            res = run_produccion(rock, pexp, po, cost)
            AG.update(correr=lambda M, k: run_produccion(rock, M.get(id(pexp), pexp), dataclasses.replace(po, exc=M.get(id(po.exc), po.exc)), k), abajo=ab_, arriba=ar_)
            if method in (*PROD_METHODS[:4], LARGOS):
                pui.pasar_tajeo(method, dataclasses.replace(po, width=wv, veta_m=None, length=po.width) if po.transversal else po, *((bz, rv + 90) if method == LARGOS else ()))
            slot_op = po.slot
            res = labor_ui.disenar(labor, res, lambda **k: run_produccion(rock, pexp, dataclasses.replace(po, **k), cost), po)
            if res.p.get("kg_fondo"):                      # el tramo mojado se paga al precio del resistente
                f_ = res.p["kg_fondo"] / max(float(res.holes.kg[res.holes.grupo >= 0].sum()), 1e-9) * res.summary["Explosivo total (kg)"] * (AG["precio"] - cost["exp"])
                for k_ in ("Costo explosivo (US$)", "Costo total por disparo (US$)"):
                    res.summary[k_] += f_
                res.summary["Costo por tonelada (US$/t)"] += f_ / max(res.summary["Tonelaje roto (t)"], 1e-9)
            main_exp = pexp
            used_exps = [pexp] + ([po.exc] if po.exc else []) + ([po.ex_fondo] if po.ex_fondo else [])
            pdf_params = [("Método", method), ("Criterio de burden", criterion), ("Ø perforación", f"{po.D_mm:.0f} mm"),
                          ("Geometría (largo · ancho · alto)", f"{po.length:.1f} · {po.width:.1f} · {po.height:.1f} m"),
                          ("Explosivo", pexp.label()), ("Filas por voladura", po.rows_blast),
                          ("Desviación · emboquille", f"{po.alpha * 100:.1f} % · {po.e_coll:.2f} m")]
            if multi:
                pdf_params.append(("Caja techo (RMR · σci · VPP crít.)",
                                   f"{hw_rock.RMR} · {hw_rock.UCS:.0f} MPa · {hw_rock.ppv_crit:,.0f} mm/s"))
                pdf_params.append(("Caja piso (RMR · σci · VPP crít.)",
                                   f"{fw_rock.RMR} · {fw_rock.UCS:.0f} MPa · {fw_rock.ppv_crit:,.0f} mm/s"))
            if method in (PROD_METHODS[0], PROD_METHODS[1]):
                pdf_params.append(("Taladros paralelos", f"{po.dip_deg:.0f}° · " + ("pasantes" if po.breakthrough
                                   else f"ciegos (puente {po.toe_gap:.1f} m)")))
            if method == PROD_METHODS[2]:
                pdf_params.append(("Inclinación del anillo", f"{po.ring_dip:.0f}°"))
            if method == LARGOS:
                pdf_params += [("Trazado", res.p["malla"]), ("Veta (buzamiento · rumbo)", f"{bz:.0f}° · {rv:.0f}°"), ("Azimut de la galería", f"{az:.0f}°"), ("Se perfora desde", "Galería inferior, frente ciego" if una else po.desde)]
            if method in (*PROD_METHODS[:3], LARGOS):
                pdf_params.append(("Chimenea slot", "sí — " + (po.slot.direction if po.slot else "")
                                   if po.slot_on else "no"))
            if method == PROD_METHODS[3]:
                pdf_params.append(("Cara libre", "techo de la galería inferior; frente ciego, un solo disparo" if una else "corte inferior (undercut), sin chimenea slot"))
            if method == PROD_METHODS[4]:
                pdf_params.append(("Galería piloto", f"{po.piloto.width:.1f} × {po.h_head:.1f} m"))
            if po.ctrl_roof or po.ctrl_walls:
                pdf_params.append(("Recorte del contorno", ", ".join((["techo"] if po.ctrl_roof else []) +
                                                                     (["paredes"] if po.ctrl_walls else [])) +
                                   f"; {po.contour_charge}" + (f" ({po.exc.label()})" if po.exc else "")))
            if po.domains is not None and po.domains.on and po.domains.edge_mode != EDGE_MODES[0]:
                pdf_params.append(("Carguío de los taladros de borde", po.domains.edge_tech))
except Exception as e:  # noqa: BLE001
    err = e

# el avance de producción en veta se trata como un avance en las vistas, la energía y el secuenciamiento
face_labor = "Avance" if (labor == "Avance" or (labor == "Producción" and method == VEIN_METHOD)) else labor
if res is None:
    st.error(f"No se pudo generar el diseño con estos datos: {err}")
    st.stop()

frontal = face_labor == "Avance"
if labor == "Avance":
    ajuste = frente_ui.aplicar(res, cost)
elif not frontal:
    _k = labor_ui.clave(labor, res)
    ajuste = frente_ui.aplicar(res, cost, labor_ui.fallas(_k), labor_ui.marco(res, _k))
contingencias_ui.aplicar(labor, res, cost)
H = res.holes
sig = (labor, res.metodo, len(H), round(float(H.x.sum()), 3), round(float(H.kg.sum()), 3), system)
if ss.seq_sig != sig:
    ss.seq = None

# =============================================================================
# ENCABEZADO
# =============================================================================
st.title(f"Diseño de voladura — {labor}")
st.html("<style>.vys-movil{display:none}@media(max-width:768px){.vys-movil{display:block;padding:.6rem .8rem;border-radius:.5rem;background:rgba(0,116,107,.12)}}</style>"
        "<div class='vys-movil'>Los datos de entrada están en el botón <b>»</b>, arriba a la izquierda.</div>")
st.caption(f"{res.metodo}")
S = res.summary
m = st.columns(6)
m[0].metric("Taladros + vacíos", f"{len(H)} + {0 if res.relief is None else len(res.relief)}")
adv_key = "Avance por disparo (m)" if "Avance por disparo (m)" in S else "Avance por pega (m)" if "Avance por pega (m)" in S else None
if adv_key:
    m[1].metric("Avance", f"{S[adv_key]:.2f} m")
else:
    m[1].metric("Volumen por voladura", f"{S['Volumen roto (m³)']:.0f} m³")
m[2].metric("Explosivo por voladura", f"{S['Explosivo total (kg)']:.1f} kg")
m[3].metric("Factor de carga", f"{S['Factor de carga (kg/m³)']:.2f} kg/m³")
m[4].metric("Consumo", f"{S['Factor de carga (g/t)']:.0f} g/t")
m[5].metric("Costo (US$/m)" if "Costo por metro de avance (US$/m)" in S else "Costo (US$/t)",
            f"{S.get('Costo por metro de avance (US$/m)', S.get('Costo por tonelada (US$/t)', 0)):.1f}")
if labor == "Producción" and not res.p.get("vein"):
    st.caption("Volumen, explosivo, perforación y costo son de una sola voladura." +
               (" La chimenea slot no entra en ese costo; sus cantidades están en «Resumen y exportación»." if res.p.get("slot") else ""))
if res.p.get("vein"):
    vn = res.p["vein"]
    m2 = st.columns(6)
    m2[0].metric("Mineral por disparo", f"{vn['t_ore']:.1f} t")
    m2[1].metric("Desmonte por disparo", f"{vn['t_waste']:.1f} t")
    m2[2].metric("Dilución", f"{100 * vn['dilution']:.0f} %")
    m2[3].metric("Mineral por metro", f"{S['Mineral por metro de avance (t/m)']:.1f} t/m")
    if vn["grade_dil"] is not None:
        gu = next(k for k in S if k.startswith("Ley diluida"))
        m2[4].metric("Ley diluida", f"{vn['grade_dil']:.2f} {gu[13:-1]}")
    if "Costo por tonelada de mineral (US$/t)" in S:
        m2[5].metric("Costo por t de mineral", f"{S['Costo por tonelada de mineral (US$/t)']:.1f} US$/t")
    sl = res.p.get("selective")
    if sl:
        m3 = st.columns(6)
        m3[0].metric("Disparos (selectiva)", sl["n"])
        m3[1].metric("Mineral a planta", f"{sl['plant_ore']:.1f} t")
        m3[2].metric("Desmonte a planta", f"{sl['plant_w']:.1f} t")
        m3[3].metric("Dilución selectiva", f"{100 * sl['dil_sel']:.0f} %",
                     f"{100 * (sl['dil_sel'] - sl['dil_conv']):+.0f} pts vs un disparo", delta_color="inverse")
        m3[4].metric("Recuperación minera", f"{100 * sl['rec']:.0f} %")
        if sl["grade_plant"] is not None:
            m3[5].metric("Ley a planta", f"{sl['grade_plant']:.2f} {sl['unit']}")
if ss.overrides.get(key, (None, None))[0]:
    st.info(f"Burden impuesto por la optimización de P80: B = {ss.overrides[key][0]:.2f} m "
            f"(S/B = {ss.overrides[key][1] or 1.25:.2f}). Puede restablecerlo en la pestaña de fragmentación.")
if labor == "Avance":
    ss.malla = dict(tipo=_sec.kind, radio=_sec.radius or None, techo=_sec.top_width if _sec.kind.startswith("Trapezoidal") else None,
                    ancho=float(res.view2d["dims"][0]), alto=float(res.view2d["dims"][1]), avance=float(S[adv_key]),
                    kg=float(S["Explosivo total (kg)"]), taladros=len(H), fc=float(S["Factor de carga (kg/m³)"]),
                    metodo=res.metodo) | frente_ui.calcular_dano(res, rock, {e.label(): e.energy for e in used_exps},
                                                                 main_exp.energy)
_fem = dict(holes=H, relief=res.relief, contorno=res.view2d["outline"], fuentes=res.sources, sig=sig, boca=primer == "Boca", metodo=res.metodo, simult=res.simultaneous, rmr=rock.RMR,
            exps={e.label(): (e.rho * 1000, e.vod) for e in [main_exp, *used_exps]})
if frontal:
    ss["_fem"] = _fem
else:                                                            # chimenea, pique, slot y producción: cada una con sus ejes
    ss["_fem_pozo" if _k != "Producción" else "_fem_taj"] = _fem | dict(
        holes=en.blast_holes(res, "voladura"), todos=res.holes[res.holes.grupo >= 0] if _k == "Producción" else res.holes, clave=_k, marco=labor_ui.marco(res, _k), sc=res.scene3d, vista=res.view2d.get("kind"), rws=main_exp.rws,
        dip=(po.dip_deg, po.dip_side) if _k == "Producción" and res.metodo in PROD_METHODS[:2] else (90.0, 1), avance=res.scene3d.get("advance"))
for w in dict.fromkeys(res.warnings):
    st.warning(w)
if AG["correr"]:
    if AG["k"]:
        pdf_params.append(("Agua en los taladros", AG["cond"] + (f", {AG['hw']:.1f} m" if AG["hw"] else "")))
    pui.comparar(AG, res, AG["correr"], cost, face_labor)

if frontal:
    juntas_ui.anuncio(res)
else:
    labor_ui.anuncio(labor, res)
_nom = ["Memoria de cálculo", "Fragmentación (P80)", "Vista 2D", "Vista 3D y carguío", "Energía", "Secuenciamiento",
        "Resumen y exportación", "Fallas en el frente" if frontal else "Fallas", "Juntas en la malla"] + \
    (["Daño y sostenimiento"] if labor == "Avance" else []) + ["Contraste con publicaciones"] + (["Dilución por voladura"] if labor == "Producción" else []) + ["Contingencias"]
_ord = [0, 2, 8, 7, 9, 1, 3, 4, 5, 11, 10, 6] if labor == "Avance" else [0, 2, 8, 7, 1, *([10] if labor == "Producción" else []), 3, 4, 5, len(_nom) - 1, 9, 6]      # orden en pantalla
_t = dict(zip(_ord, st.tabs([_nom[i] for i in _ord])))
tabs = [_t[i] for i in range(len(_nom))]
emap = {e.label(): e.energy for e in used_exps}

# =============================================================================
with tabs[0]:
    note = res.p.get("note") or ""
    cnote = res.p.get("cut_note") or ""
    if note:
        st.info(note)
    if cnote:
        st.caption("Cuele: " + cnote)
    if face_labor == "Avance":
        c1, c2 = st.columns(2)
        if (ASSETS / "diagrama_flujo.png").exists():
            with c1.expander("Diagrama de flujo del método Holmberg"):
                st.image(str(ASSETS / "diagrama_flujo.png"), width="stretch")
        if (ASSETS / "cueles_1x1.5.png").exists():
            with c2.expander("Cueles quemados para labores de 1.0 × 1.5 m"):
                st.image(str(ASSETS / "cueles_1x1.5.png"), width="stretch")
    log = res.log.df()
    for fase in sorted(log.Fase.unique(), key=lambda f: f.split(" ")[0]):
        with st.expander(fase, expanded=True):
            st.dataframe(log[log.Fase == fase].drop(columns="Fase"), hide_index=True, width="stretch")
    if res.p.get("selective"):
        with st.expander("Voladura selectiva: disparos por separado", expanded=True):
            st.dataframe(res.p["selective"]["table"].rename(columns={"Explosivo_kg": "Explosivo (kg)",
                                                                     "Mineral_t": "Mineral (t)",
                                                                     "Desmonte_t": "Desmonte (t)"}),
                         hide_index=True, width="stretch")
            st.caption("Cada disparo es una pega distinta: se dispara, se ventila y se limpia antes del siguiente. "
                       "El cuele va en el primer disparo; los siguientes salen hacia el vacío que deja el anterior. "
                       "En la pestaña Secuenciamiento cada disparo se secuencia con sus propios tiempos.")
    if res.p.get("burden_table") is not None:
        with st.expander("Comparación de criterios de burden (mismo Ø y explosivo)", expanded=False):
            st.dataframe(res.p["burden_table"].round(3), hide_index=True, width="stretch")
            st.caption("Konya, Ash, Torbica y Lapcevic, Pearse (PD de Cook) y McKenzie/Andersen: curso de taladros "
                       "largos; Rustan: Onederra y Chitombo (2007). Úselos como primera aproximación y valide con "
                       "pruebas de campo (Konya: ±10 %).")
    if labor == "Producción" and st.toggle("Comprobar con el libro (taladros largos en vetas angostas)", key="ver_libro", help="Las calculadoras que antes estaban en «Taladros largos (libro)»: slot, retardos, burden, LCOU y Kuz-Ram. No cambian tu malla."):
        with st.container(border=True):
            pui.libro()
    st.subheader("Distribución por zona")
    zt = H.groupby("zona", sort=False).agg(N=("id", "count"), B_m=("B", "mean"), S_m=("S", "mean"),
                                          L_m=("L", "mean"), kg_tal=("kg", "mean"), kg=("kg", "sum"))
    st.dataframe(zt.reindex([z for z in res.zone_order if z in zt.index]).round(3), width="stretch")

# =============================================================================
with tabs[1]:
    fp = res.frag
    if fp is None:
        st.info("Este diseño no tiene parámetros de fragmentación.")
    elif fp["Lc"] <= 0.05:
        st.warning("El taco ocupa todo el taladro: no queda carga con la que calcular la fragmentación. Reduce el diámetro o el taco, o alarga el taladro.")
    else:
        verify = fp["modo"] == "verificar"
        st.markdown(f"Se analiza la zona de **{fp['zona']}**. " + (
            "En chimeneas el P80 no se optimiza: se verifica que el bloque mayor no atasque la labor."
            if verify else "El burden puede optimizarse para alcanzar el P80 objetivo."))
        route = st.radio("Ruta", ["Ruta A — Kuz-Ram", "Ruta B — Modelo ML híbrido"], horizontal=True)
        c1, c2, c3 = st.columns(3)
        ref = c1.selectbox("Referencia (Carpio 6.1.7)", list(P80_REFERENCIAS))
        rng = P80_REFERENCIAS[ref]
        P80_t = c2.number_input("P80 objetivo (cm)", 2.0, 200.0, float(np.mean(rng)) if rng else 20.0, 0.5)
        B_lim = float(fp.get("B_limit") or fp["B"] * 1.5)
        SB_now = fp["S"] / fp["B"] if fp["B"] > 0 else 1.25
        B_min = c3.number_input("Burden mínimo a evaluar (m)", 0.1, max(0.15, B_lim - 0.05),
                                float(min(max(0.1, 0.4 * B_lim), B_lim - 0.1)), 0.05)
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        finos = c1.toggle("Modelo de finos (Lownds, 1996)", True, key="fr_finos", help="Kuz-Ram suele quedarse corto en finos. Bajo el P40 la curva sigue una ley de potencia de exponente 2/3. "
                          "No cambia el P50, el P80 ni el burden óptimo. Apágalo en roca masiva: ahí daría finos de más.")
        x_fino = c2.number_input("Contar como fino bajo (cm)", 0.1, 20.0, 1.0, 0.1, key="fr_xfino")
        best_B = best_SB = None
        if route.startswith("Ruta A"):
            c1, c2 = st.columns(2)
            fmodel = c1.radio("Distribución", ["Kuz-Ram (Rosin-Rammler)", "KCO (Swebrec, Ouchterlony 2005)"],
                              horizontal=True, help="KCO corrige la subestimación de finos de Kuz-Ram (paper "
                                                    "'Comparative analysis of rock fragmentation models').")
            xmax_in = None
            if fmodel.startswith("KCO"):
                xmax_in = c2.number_input("Tamaño máximo in situ x_max (cm; 0 = mín(B, S))", 0.0, 500.0, 0.0, 5.0) or None
            with st.expander("Exponentes de Kuznetsov (calibración local)", expanded=False):
                st.caption("X50 = A·K^(−e₁)·Q^(e₂)·(115/RWS)^(e₃). Valores clásicos 0.8, 1/6 y 19/30; el paper "
                           "'Reparametrización de la ecuación de Kuznetsov' ajusta estos exponentes con datos de mina.")
                cc = st.columns(3)
                ea = cc[0].number_input("e₁", 0.3, 1.5, 0.8, 0.01)
                eb = cc[1].number_input("e₂", 0.0, 0.6, round(1 / 6, 4), 0.01)
                ec = cc[2].number_input("e₃", 0.2, 1.2, round(19 / 30, 4), 0.01)
            with st.expander("Factor de roca A (Lilly)", expanded=False):
                mode = st.radio("Cálculo de A", ["Lilly", "Valor directo"], horizontal=True)
                if mode == "Lilly":
                    c1, c2, c3 = st.columns(3)
                    i1, i2 = juntas_ui.indices_lilly() if frontal else labor_ui.indices_lilly(labor, res)
                    rmd = c1.selectbox("RMD", list(fr.RMD_OPTS), index=1)
                    jps = c2.selectbox("JPS", list(fr.JPS_OPTS), index=i1)
                    jpa = c3.selectbox("JPA", list(fr.JPA_OPTS), index=i2)
                    if ss.get("fam_on" if frontal else f"fam_on_{labor_ui.clave(labor, res)}") and frente_ui.es.familias():
                        st.caption("JPS y JPA parten de tus familias de juntas.")
                    Arf, parts = fr.rock_factor(rmd, jps, jpa, rock.rho, rock.E, rock.UCS)
                    st.caption(f"A = {Arf:.2f} · " + " · ".join(f"{k} = {v:.1f}" for k, v in parts.items()))
                else:
                    Arf = st.number_input("A", 1.0, 22.0, 7.0, 0.1)
            if mode != "Lilly":
                pass
            k = fr.KuzRamInput(A=Arf, q=fp["q"], Lc=fp["Lc"], H=fp["H"], d_mm=fp["d_mm"], W=fp["W"],
                               rws_pct=fp["rws"], SB=SB_now, K_ref=fp.get("K_override"),
                               B_ref=fp["B"] if fp.get("K_override") else None,
                               model="KCO" if fmodel.startswith("KCO") else "Kuz-Ram", xmax_cm=xmax_in, ea=ea, eb=eb,
                               ec=ec, finos=finos, cob=fp.get("cob"))
            cur = fr.kuzram(fp["B"], k, fp["S"])
            p100 = fr.size_model(cur, 99)
            c = [*st.columns(3), *st.columns(3)]
            c[0].metric("B actual", f"{fp['B']:.2f} m")
            c[1].metric("K (kg/m³)", f"{cur['K']:.2f}")
            c[2].metric("X50", f"{cur['X50']:.1f} cm")
            c[3].metric("n", f"{cur['n']:.2f}")
            c[4].metric("P80", f"{cur['P80']:.1f} cm", f"{cur['P80'] - P80_t:+.1f}", delta_color="inverse")
            c[5].metric("P99 (bloque mayor)", f"{p100:.0f} cm")
            base = {**cur, "finos": False}
            if not frontal:
                ss["_fem_pozo" if _k != "Producción" else "_fem_taj"]["kr"] = cur
            st.page_link(ss._pags["femf" if frontal else "femz" if _k != "Producción" else "femj"], label="Simular esta malla con elementos finitos", icon=":material/grain:")
            c = st.columns(3)
            c[0].metric("P20", f"{cur['P20']:.1f} cm")
            c[1].metric(f"Finos bajo {x_fino:g} cm", f"{float(fr.passing_model(cur, x_fino)):.1f} %")
            c[2].metric("P20 sin modelo de finos", f"{fr.size_model(base, 20):.1f} cm")
            if labor == "Producción" and not frontal and res.scene3d.get("box"):
                w = res.scene3d["box"][3] - res.scene3d["box"][2]
                K = confinamiento(w, cur["B"], fp["q"])
                if K > 1.1:
                    bm = burden_por_confinamiento(w, fp["q"])
                    st.warning((f"Veta confinada: con {w:.1f} m de ancho y {cur['B']:.2f} m de burden, las cajas reducen el cráter {K:.1f} veces. " if math.isfinite(K) else
                                f"Burden excesivo para esta carga: con {cur['B']:.2f} m y {fp['q']:.2f} kg/m no se forma cráter, ni aun sin cajas. ")
                               + f"Para esta carga y este ancho, el gráfico de An y otros (2018) admite hasta {bm:.2f} m. Es un modelo numérico para taladros de 45 mm con emulsión, escalado a tu carga por metro: úsalo como alerta.")
            if "min_dim" in fp:
                lim = 100 * fp["min_dim"] / fp["ratio"]
                ok = p100 <= lim
                (st.success if ok else st.error)(
                    f"Verificación de atascos: P99 = {p100:.0f} cm {'≤' if ok else '>'} dimensión mínima / "
                    f"{fp['ratio']:.0f} = {lim:.0f} cm.")
            st.latex(r"X_{50}=A\,K^{-e_1}Q^{e_2}\left(\tfrac{115}{RWS}\right)^{e_3}\;\;"
                     r"n=\left(2.2-14\tfrac{B}{d}\right)\sqrt{\tfrac{1+S/B}{2}}\left(1-\tfrac{W}{B}\right)\tfrac{L_c}{H}")
            if cur.get("model") == "KCO":
                st.latex(r"P(x)=\frac{1}{1+\left[\ln(x_{max}/x)/\ln(x_{max}/X_{50})\right]^{b}},\quad "
                         r"b=2\ln 2\,\ln(x_{max}/X_{50})\,n")
                st.caption(f"x_max = {cur['xmax']:.0f} cm · b = {cur['b']:.2f}")
            else:
                st.latex(r"P_{80}=X_{50}\left(\tfrac{\ln 5}{\ln 2}\right)^{1/n}")
            if res.p.get("fan_note"):
                st.caption(res.p["fan_note"])
                st.caption("Contraste con toda la cadena de la app, sin ajustar: con la malla de Ernest Henry (Ø 102 mm, burden 2.6 m) da un P50 de 28 a 29 cm y un P80 de 47 a 53; midieron 22 y 39. Con la de una mina de oro de "
                           "Sudáfrica (Ø 76 mm, burden 2 m), de 22 a 25 y de 38 a 47; midieron 12 y 29. Sale grueso sobre todo porque la app carga menos que esas minas: si bajas a 0.25 «la carga empieza donde los taladros se separan», "
                           "da 21 y 34, y 17 y 28. No ve los bolones sueltos: en Sudáfrica el mayor fue de 129 cm.")
            if labor == "Producción" and res.p.get("anillos"):
                with st.expander("Otra estimación para abanicos (Khodayari y otros, 2026)", expanded=False):
                    from nucleo.fem import fracturas_rqd
                    q0 = res.p["anillos"][0]
                    cs_ = Polygon(q0["seccion"]).area * fp["q"] / max(q0["kg"], 1e-6)
                    c1, c2 = st.columns(2)
                    fd_ = c1.number_input("Fracturas por metro", 0.1, 50.0, round(min(float(fracturas_rqd(rock.RQD)), 50.0), 1), 0.1, key=f"kh_fd_{rock.RQD:.0f}", help="Parte de tu RQD.")
                    is_ = c2.number_input("Esfuerzo in situ en el anillo (MPa)", 0.0, 50.0, 1.0, 0.5, key="kh_is", help="El estudio usó de 1 a 10 MPa; en su mina, 1 a 2.")
                    pk, fu = ev.khodayari(fp["d_mm"], fp["B"], cs_, main_exp.rho, rock.st, fd_, is_)
                    if fu:
                        st.info("No se aplica a este diseño. Fuera del estudio: " + "; ".join(fu) + ".")
                    else:
                        cm = st.columns(3)
                        for z_, a_, b_ in zip(cm, ("P20", "P50", "P80"), pk):
                            z_.metric(f"{a_} (cm)", f"{b_:.1f}")
                        st.caption("Regresión de 34 simulaciones calibradas con la mina Ernest Henry, donde el anillo rompe contra roca suelta: en un tajeo abierto debería salir más fino. Error frente a la mina: menos de 10 % en el P80 y hasta 26 % en el P20.")
            if labor == "Producción" and ss.get("prod_method") in (LARGOS, PROD_METHODS[4]):
                with st.expander("Comprobar con elementos finitos", expanded=False):
                    from vistas import simulacion
                    simulacion.tajeo(fp, dict(E=rock.E, nu=rock.nu, rho=rock.rho, ucs=rock.UCS, st=rock.st), main_exp.vod, rock.RQD, lambda z: fr.passing_model(cur, z) / 100)
            opt_r, curve = fr.optimize_burden_kuzram(k, P80_t, B_min, B_lim)
            g1, g2 = st.columns(2)
            f1 = go.Figure()
            f1.add_trace(go.Scatter(x=curve.B, y=curve.P80, name="P80(B)", line=dict(width=3, color="#c2416f")))
            f1.add_trace(go.Scatter(x=curve.B, y=curve.X50, name="X50(B)", line=dict(dash="dot", color="#888")))
            f1.add_hline(y=P80_t, line=dict(dash="dash", color="#2ca02c"), annotation_text="Objetivo")
            if rng:
                f1.add_hrect(y0=rng[0], y1=rng[1], fillcolor="#2ca02c", opacity=0.08, line_width=0)
            f1.add_vline(x=B_lim, line=dict(dash="dash", color="#d62728"), annotation_text="Límite")
            f1.add_trace(go.Scatter(x=[opt_r["B"]], y=[opt_r["P80"]], mode="markers", name="Óptimo",
                                    marker=dict(size=14, symbol="star", color="#ff7f0e")))
            f1.update_layout(height=360, xaxis_title="Burden B (m)", yaxis_title="cm", plot_bgcolor="white",
                             margin=dict(l=10, r=10, t=30, b=10))
            g1.plotly_chart(f1, width="stretch")
            f2 = go.Figure()
            for lab, rr, col in [("Actual", cur, "#888"), ("Óptimo", opt_r, "#c2416f")]:
                x, R = fr.model_curve(rr, xmax=max(cur["P80"], opt_r["P80"]) * 2.5)
                f2.add_trace(go.Scatter(x=x, y=R, name=f"{lab}: P80 = {rr['P80']:.1f} cm", line=dict(color=col, width=3)))
            if finos:
                f2.add_trace(go.Scatter(x=x, y=fr.passing_model(base, x), name="Actual sin modelo de finos", line=dict(color="#888", width=1.5, dash="dot")))
            f2.add_hline(y=80, line=dict(dash="dot"))
            f2.update_xaxes(type="log")
            f2.update_layout(height=360, xaxis_title="Tamaño (cm)", yaxis_title="% pasante", plot_bgcolor="white",
                             margin=dict(l=10, r=10, t=30, b=10))
            f2.update_layout(legend=dict(orientation="h", y=-0.25))
            g2.plotly_chart(f2, width="stretch")
            if cur["n"] <= 0.3:
                st.caption("La uniformidad n salió en su mínimo, 0.3: esta malla queda fuera de lo que Kuz-Ram representa y la curva es poco confiable, sobre todo en los finos.")
            if finos:
                st.caption("Finos: sobre diez curvas medidas en bancos y tajeos, Kuz-Ram da un P20 25 % más grueso en promedio y con este modelo el promedio queda centrado. "
                           "El error de cada voladura sigue siendo de un factor de 1.3, incluso conociendo el P50 y el P80."
                           + ("" if labor == "Producción" else f" No hay granulometrías medidas de {'avance' if labor not in ('Chimenea', 'Pique') else labor.lower()}: ahí es una extrapolación."))
            if not verify:
                if opt_r["converged"]:
                    st.success(f"B óptimo = {opt_r['B']:.2f} m · S = {opt_r['S']:.2f} m → P80 = {opt_r['P80']:.1f} cm.")
                else:
                    st.warning(f"El objetivo no se alcanza en [{B_min:.2f}, {B_lim:.2f}] m; lo más cercano es "
                               f"B = {opt_r['B']:.2f} m (P80 = {opt_r['P80']:.1f} cm).")
                best_B, best_SB = opt_r["B"], SB_now
        else:
            base_vals = dict(d_mm=fp["d_mm"], q=fp["q"], H=fp["H"], Lc=fp["Lc"], Lt=fp["H"] - fp["Lc"], RMR=rock.RMR, RMR76=max(rock.RMR - 5, 0),
                             GSI=rock.GSI, RQD=rock.RQD, UCS=rock.UCS, rho_r=rock.rho, E=rock.E, st=rock.st, Vp=rock.Vp, VOD=main_exp.vod, rho_e=main_exp.rho,
                             RWS=main_exp.rws * 100, A_sec=S.get("Área de la sección (m²)"))
            ml = ml_ui.ruta(f"sub_{face_labor}", fr.ml_features(fp["B"], SB_now, base_vals), lambda b, s: fr.ml_features(b, s, base_vals), fp["B"], SB_now, P80_t,
                            (B_min, B_lim), (1.0, 1.6), fr.DemoSurrogate(), ["B", "S", "d_mm", "q", "Lc", "H", "RMR", "RWS"], finos, x_fino,
                            f"Usa un modelo entrenado con datos de **{face_labor.lower()}**: no mezcles avance, producción y superficie.", verify)
            if ml and ml["optimo"]:
                best_B, best_SB = ml["optimo"]["B"], ml["optimo"]["SB"]
        if not verify:
            c1, c2 = st.columns(2)
            if c1.button("Aplicar burden óptimo al diseño", type="primary", disabled=best_B is None):
                ss.overrides[key] = (float(best_B), float(best_SB))
                st.rerun()
            if c2.button("Restablecer burden del método", disabled=key not in ss.overrides):
                ss.overrides.pop(key, None)
                st.rerun()

# =============================================================================
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    label = c1.selectbox("Etiqueta", ["id", "periodo", "kg", "ninguna"] + (["disparo"] if "disparo" in H else []),
                         format_func={"id": "N° de taladro", "periodo": "N° de retardo", "kg": "Carga (kg)",
                                      "ninguna": "Sin etiqueta", "disparo": "N° de disparo (selectiva)"}.get)
    vec = c2.checkbox("Vectores de salida (con secuencia)", False)
    opn = c3.checkbox("Aberturas del cuele", True)
    st.plotly_chart(viz.view_2d(res, label, ss.seq, vec and ss.seq is not None, opn), width="stretch")
    if res.p.get("anillos"):
        A_ = res.p["anillos"]
        st.subheader("Anillo por anillo" if res.metodo == LARGOS else "Fila por fila", anchor=False)
        k_ = st.slider("Anillo" if res.metodo == LARGOS else "Fila", 1, len(A_), 1, key=f"lg_ani_{len(A_)}") if len(A_) > 1 else 1
        q_ = A_[k_ - 1]
        cm = st.columns(4)
        cm[0].metric("Trazado", q_["tipo"])
        cm[1].metric("Taladros", q_["n"])
        cm[2].metric("Perforación", f"{q_['m']:.0f} m")
        cm[3].metric("Sección cubierta", f"{100 * q_['cobertura']:.0f} %")
        st.plotly_chart(viz.anillo(res, k_ - 1), width="stretch")
        st.markdown("**Por qué este trazado**")
        st.dataframe([{"Trazado": a, "Resulta": b, "Taladros": c, "Metros por anillo": round(d), "Sección cubierta (%)": round(100 * e), "Taladro más largo (m)": round(f, 1)} for a, b, c, d, e, f in q_["comparacion"]], hide_index=True, width="stretch")
        st.caption("Se elige el de menos metros entre los que cubren la sección. Se cuenta como cubierta la roca a menos de 0.56 espaciamientos de un taladro: es el alcance con el traslape máximo de grietas que acepta Aegis (Nong y otros, 2025).")
        if (mj := res.p.get("mejora")):
            gal_ = "superior" if mj["superior"] else "inferior"
            st.info(f"**Mueve la galería {gal_}** a {mj['offset']:+.1f} m del centro de la veta (hoy {mj['actual']:+.1f} m) y todo el anillo se perfora en paralelo: {mj['n']} taladros y {mj['metros']:.0f} m, contra {mj['n_hoy']} taladros y {mj['hoy']:.0f} m. "
                    "El pivote queda sobre la prolongación de la veta.")
        rt, (iz, de) = res.p["rotura"], q_["socava"]
        cm = st.columns(3)
        lg_ = res.metodo == LARGOS
        cm[0].metric("Traslape de grietas en el fondo", f"{100 * rt['traslape']:.0f} %", help=f"2r/S − 1, con r = {rt['r']:.2f} m de rotura por taladro y S = {rt['S']:.2f} m. Aegis recomienda de 2 a 12 %. Negativo: las grietas de dos taladros vecinos no se juntan y puede quedar roca gruesa entre ellos.")
        lg_ and cm[1].metric("Socavación de la caja techo", f"{iz if res.p['techo_izq'] else de:.1f} m", help="Lo que la galería inferior pasa del contacto. Fue lo que más pesó en la dilución de vetas angostas de la mina Pope John (Ricketts y otros, 2021).")
        lg_ and cm[2].metric("Socavación de la caja piso", f"{de if res.p['techo_izq'] else iz:.1f} m")
        if rt["traslape"] < 0:
            st.caption(f"Con tu K y α cada taladro rompe {rt['r']:.2f} m. Si están calibrados, espera material grueso entre los fondos: baja el espaciamiento o sube el diámetro. Si no lo están, toma el dato como un indicio.")
    fsl = viz.slot_plan(res)
    if fsl is not None:
        st.plotly_chart(fsl, width="stretch")
    fcb = viz.corte_banco(res)
    if fcb is not None:
        st.subheader("Corte a lo largo de la cámara", anchor=False)
        st.plotly_chart(fcb, width="stretch")
    fsv = viz.section_view(res)
    if fsv is not None:
        st.plotly_chart(fsv, width="stretch")
        st.caption("Cada taladro paralelo se perfora con el pivote sobre la prolongación de su eje, a la altura del "
                   "pivote sobre el piso de la labor; el carrusel gira con el 'dip' del taladro y, si el rectángulo "
                   "girado no cabe en la labor (choca con paredes o techo), el taladro queda fuera del alcance (rojo).")

with tabs[3]:
    c1, c2, c3, c4 = st.columns(4)
    sh = c1.checkbox("Labor / bloque", True)
    si = c2.checkbox("Iniciación", True)
    st_ = c3.checkbox("Taco / retacado", True)
    zf = c4.multiselect("Zonas", res.zone_order, default=[], placeholder="Todas")
    _f3 = viz.view_3d(res, system, primer, sh, si, st_, zf or None, ss.seq)
    if frontal:
        frente_ui.fallas_en_3d(_f3, res)
    else:
        labor_ui.fallas_en_3d(_f3, labor, res)
    st.plotly_chart(_f3, width="stretch")
    st.plotly_chart(viz.hole_profiles(res, primer), width="stretch")

# =============================================================================
with tabs[4]:
    st.markdown("Energía de cada taladro y su distribución en el macizo. La concentración 3D de explosivo sigue a "
                "**Kleine (1988)** como la presentan **Onederra y Chitombo (2007)** —es la base de los planos de energía "
                "de JKSimBlast/2D Ring que pide el curso—; la PPV de campo cercano es la de **Holmberg y Persson (1980)**.")
    etab = en.hole_energy_table(res, emap, main_exp.energy, rock.rho)
    vol_s = S.get("Volumen roto (m³)", np.nan)
    c = st.columns(4)
    c[0].metric("Energía total de la malla", f"{etab.E_MJ.sum():,.0f} MJ")
    c[1].metric("Energía media por taladro", f"{etab.E_MJ.mean():.1f} MJ")
    c[2].metric("Energía lineal media", f"{etab.E_lineal_MJm.mean():.2f} MJ/m")
    c[3].metric("Factor de energía (voladura)",
                f"{S['Explosivo total (kg)'] * main_exp.energy / (vol_s * rock.rho):.2f} MJ/t" if vol_s == vol_s else "—")
    g1, g2 = st.columns([1.25, 1])
    g1.plotly_chart(ve.energy_bars(etab, res.zone_colors), width="stretch")
    g2.dataframe(etab.round(3), hide_index=True, width="stretch", height=360)
    st.divider()
    scope = "voladura"
    if face_labor == "Producción" and not res.p.get("blast_all"):
        scope = st.radio("Taladros considerados", ["voladura", "malla"], horizontal=True,
                         format_func={"voladura": f"Una voladura ({res.p.get('rows_blast', 1)} fila(s) o anillo(s))",
                                      "malla": "Toda la malla dibujada"}.get,
                         help="La concentración de Kleine suma todas las cargas: con toda la malla crece con el tamaño "
                              "del patrón. Onederra la evalúa sobre el anillo o la voladura.")
    seg = en.segments(res, emap, main_exp.energy, en.blast_holes(res, scope))
    frame = en.plane_frame(res)
    c1, c2, c3 = st.columns([1.3, 1, 1])
    field = c1.radio("Variable", ["Concentración de explosivo (kg/t)", "Concentración de energía (MJ/t)",
                                  "Factor de carga 3D (kg/m³)", "PPV de campo cercano — Holmberg–Persson (mm/s)"])
    pos = c2.slider(frame["name"] + " (m)", float(frame["lo"]), float(frame["hi"]), float(frame["default"]),
                    float(max((frame["hi"] - frame["lo"]) / 100, 0.01)))
    res_n = c3.select_slider("Resolución", [80, 110, 140, 180], value=110)
    thr = []
    pf_kgt = S["Factor de carga (g/t)"] / 1000 if S.get("Factor de carga (g/t)") == S.get("Factor de carga (g/t)") else 0.5
    if field.startswith("PPV"):
        cc = st.columns(4)
        Khp = mz.campo(cc[0], "hp_k", "K (H–P)")
        ahp = mz.campo(cc[1], "hp_a", "α (H–P)")
        ppvc = rock.ppv_crit * mz.datos()["f_dano"]
        cc[2].metric("Umbral de daño = factor · σt·Vp/E", f"{ppvc:,.0f} mm/s")
        brk = cc[3].number_input("Umbral de rotura (mm/s)", 100.0, 20000.0, float(round(mz.datos()["f_rot"] * rock.ppv_crit, -1)), 50.0,
                                 help="Plantilla del curso: ≈ 4 × VPP crítica. El factor se cambia en Macizo rocoso.")
        thr = [(ppvc, "Inicio de daño", "#1f3b73"), (brk, "Rotura", "#2ca02c"), (mz.datos()["f_ext"] * rock.ppv_crit, "Se alargan grietas", "#7aa6c2")]
        for c in (res.p.get("domains") or {}).get("contacts", []):
            thr.append((c["thr"], f"Sobrerotura en {c['name'].lower()}", c["color"]))
        unit, title = "mm/s", "PPV de Holmberg–Persson (envolvente)"
    else:
        unit = {"Concentración de explosivo (kg/t)": "kg/t", "Concentración de energía (MJ/t)": "MJ/t",
                "Factor de carga 3D (kg/m³)": "kg/m³"}[field]
        base = {"kg/t": pf_kgt, "MJ/t": pf_kgt * main_exp.energy, "kg/m³": pf_kgt * rock.rho}[unit]
        tv = st.number_input(f"Umbral a resaltar ({unit})", 0.001, 1000.0, max(float(round(base, 3)), 0.001), float(round(base / 20, 4) or 0.01),
                             help="Por defecto, el factor de carga del diseño. Onederra y Chitombo: rotura en el pie de "
                                  "los anillos con 0.25–0.35 kg/t.")
        thr = [(tv, "Umbral", "#1f3b73")]
        title = field.split(" (")[0]
    ekey = (sig, scope, field, round(pos, 3), res_n, tuple(round(t[0], 4) for t in thr),
            (Khp, ahp) if field.startswith("PPV") else None)
    if ekey not in ss.emem:
        uu, vv, PP = en.plane_grid(res, frame, pos, nx=res_n)
        if field.startswith("PPV"):
            F = en.hp_ppv(PP, seg, Khp, ahp)
        else:
            F = en.kleine(PP, seg, rock.rho, energy=(unit == "MJ/t")) * (rock.rho if unit == "kg/m³" else 1.0)
        if len(ss.emem) > 12:
            ss.emem.clear()
        ss.emem[ekey] = (uu, vv, F)
    uu, vv, F = ss.emem[ekey]
    vmax = None if field.startswith("PPV") else float(min(np.nanpercentile(F, 97), 4 * thr[0][0]))
    st.plotly_chart(ve.energy_map_2d(res, uu, vv, F, frame, pos, title, unit, thr, vmax=vmax,
                                     log=field.startswith("PPV")), width="stretch")
    view_ax = (0, 2) if res.labor == "Avance" else ((0, 1) if (res.labor in ("Chimenea", "Pique") or
                                                               res.view2d.get("kind") == "plan") else (1, 2))
    ss.energy_last = dict(uu=uu, vv=vv, F=F, title=f"{title} — {frame['name']} = {pos:.2f} m", unit=unit,
                          thresholds=[(t[0], t[1], t[2]) for t in thr], labels=frame["labels"], vmax=vmax,
                          outline=res.view2d.get("outline") if frame["axes"] == view_ax else None, sig=sig)
    within = (F >= thr[0][0]).mean() * 100
    if field.startswith("PPV"):
        st.caption(f"{within:.0f} % del plano supera la VPP crítica y {(F >= thr[min(1, len(thr) - 1)][0]).mean() * 100:.0f} % el umbral "
                   "de rotura. Se grafica la envolvente de la PPV de cada taladro (salen en retardos distintos). Calibre "
                   "K y α con monitoreos de campo cercano.")
    else:
        st.caption(f"{within:.0f} % del plano supera el umbral de {thr[0][0]:.3g} {unit}. El valor es una concentración "
                   "equivalente a una esfera centrada en cada elemento de carga (Kleine): en el plano del burden se "
                   "aproxima al factor de carga. No considera los tiempos de retardo (análisis estático 3D).")
    st.subheader("Vista 3D de la energía")
    c1, c2 = st.columns(2)
    show_iso = c1.checkbox("Mostrar la zona que supera el umbral (isosuperficie)", False)
    iso = None
    if show_iso:
        ikey = ("iso", sig, scope, field, tuple(round(t[0], 4) for t in thr))
        if ikey not in ss.emem:
            X, Y, Z, PV = en.volume_grid(seg, n=26)
            FV = (en.hp_ppv(PV, seg, Khp, ahp) if field.startswith("PPV")
                  else en.kleine(PV, seg, rock.rho, energy=(unit == "MJ/t")) * (rock.rho if unit == "kg/m³" else 1.0))
            ss.emem[ikey] = (X, Y, Z, FV)
        X, Y, Z, FV = ss.emem[ikey]
        iso = (X, Y, Z, FV, thr[min(1, len(thr) - 1)][0], unit)
    st.plotly_chart(ve.energy_3d(res, seg, iso, c2.checkbox("Contorno de la labor", True)), width="stretch")

# =============================================================================
with tabs[5]:
    prod = face_labor == "Producción"
    if (nd_ := res.p.get("cargas_taladro", 0)) > 1:
        st.info(f"Cada taladro lleva **{nd_} cargas**, con {res.p['retardo_rebanada']:.0f} ms o más entre una y la siguiente, de abajo hacia arriba. Aquí se ordena la salida de los taladros de una misma rebanada: "
                f"repite ese orden en cada rebanada. El peso por retardo que ves es de todo el taladro; por carga es {float(H.kg.max()) / nd_:.1f} kg.")
    c1, c2, c3 = st.columns(3)
    with c1:
        pm_ = [sq.POR_METRO] if "t_slot" in H and H.t_slot.notna().all() else []
        meth = st.radio("Método", pm_ + ["Por filas", "MILP", "Heurística"] if prod else ["MILP", "Heurística"],
                        format_func={sq.POR_METRO: "Por metro de chimenea (un disparo)", "Por filas": "Por filas (Du Pont)", "MILP": "MILP exacto (HiGHS)",
                                     "Heurística": "Heurística"}.get)
        tl = st.slider("Tiempo límite MILP (s)", 5, 120, 20) if meth == "MILP" else 20
        classic = st.checkbox("Respetar el orden por zonas / filas", True)
        cut_single = st.checkbox("Un taladro por retardo en el cuele", not prod)
        sim_on = st.checkbox("Zonas simultáneas (corona controlada, cuele instantáneo)", True)
    with c2:
        nmax = st.number_input("Máx. taladros por retardo", 1, 100, 4 if not prod else 10)
        qm = st.radio("Carga máxima por retardo", ["Directa", "Por vibraciones (PPV)"], horizontal=True)
        if qm == "Directa":
            qmax = st.number_input("Q máx (kg)", 0.5, 5000.0, 25.0 if not prod else 400.0, 0.5)
        else:
            _dv = ss.get("devine") or dict(K=267.57, beta=1.62)
            Ks = st.number_input("K", 1.0, 20000.0, float(_dv["K"]), 1.0, help="Carpio cap. V: K = 267.57, α = 1.62. "
                                 "Si calibras en Vibraciones, aquí aparece tu ley.")
            beta = st.number_input("α / β", 0.3, 4.0, float(_dv["beta"]), 0.01)
            Dm = st.number_input("Distancia (m)", 2.0, 1000.0, 30.0)
            ppv = st.number_input("PPV admisible (mm/s)", 1.0, 1000.0, 340.0)
            qmax = sq.qmax_from_ppv(ppv, Dm, Ks, beta)
            st.caption(f"Q máx = {qmax:.1f} kg")
        link = st.slider("Radio de alivio (× B)", 1.2, 3.0, 1.6, 0.1)
    with c3:
        cfg = dict(ms_m=ms_por_metro(rock.RMR))
        carpio_gap = False
        if system.startswith("Carmex"):
            cfg.update(burn=st.number_input("Combustión de la mecha (s/m)", 80.0, 250.0, 150.0, 5.0),
                       dt_s=st.number_input("Retardo entre salidas (s)", 0.5, 10.0, 2.0, 0.5),
                       tail=st.number_input("Mecha fuera del taladro (m)", 0.1, 1.5, 0.35, 0.05),
                       primer=primer, Lt=float(H.Lt.median()))
        elif system == "Electrónico":
            cfg.update(t0=st.number_input("t inicial (ms)", 0.0, 1000.0, 0.0),
                       dt_ms=st.number_input("Intervalo (ms)", 1.0, 1000.0, 25.0 if prod else 50.0))
        elif system.endswith("tabla propia"):
            txt = st.text_area("Tiempos (ms)", ", ".join(str(t) for t in EXSANEL_LP))
            cfg["table"] = [float(t) for t in txt.replace(";", ",").split(",") if t.strip()]
        else:
            st.dataframe(pd.DataFrame({"N°": range(1, 21), "Exsanel MS": EXSANEL_MS, "Exsanel LP": EXSANEL_LP,
                                       "Fanel MS": FANEL_MS}), hide_index=True, height=200)
        if meth == sq.POR_METRO:
            st.caption("Los tiempos salen del diseño: necesitas detonadores electrónicos.")
        if not prod and not system.startswith(("Carmex", "Electrónico")):
            carpio_gap = st.checkbox(f"Tiempo mínimo entre taladros del arranque (Carpio Tabla 04: "
                                     f"{cfg['ms_m']} ms/m × L)", True)
        if prod:
            cfg.update(row_ms=st.number_input("Entre filas (ms)", 1.0, 500.0, 75.0),
                       hole_ms=st.number_input("Entre barrenos de una fila (ms)", 0.0, 200.0, 50.0 if nd_ > 1 else 10.0, key=f"hole_ms{nd_ > 1}",
                                               help="En el VCR invertido, 50 ms: Liu y otros (2018) dispararon primero los del centro y 50 ms después los de afuera." if nd_ > 1 else None))
            if nd_ > 1:
                cfg["centro"] = True
            if meth == "Por filas" and res.scene3d.get("anillo_banco"):
                cfg["centro"] = True
                st.caption("Cada fila sale del centro hacia los pilares. Si empieza por la esquina, el pilar la confina y en la simulación casi no arranca.")
            if meth == "Por filas" and "orden_c" in H and float(H.orden_c.max()) > 0.5:
                cfg["centro"] = st.checkbox("Cada anillo sale del centro hacia las cajas", True, key="seq_centro", help="El siguiente anillo espera a que termine el anterior.")
    if prod and (si_ := res.p.get("slot_info")) and not pm_:
        with st.expander(f"Secuencia de la chimenea slot: {si_['dur']:.1f} s, se dispara antes que la producción"):
            hs_ = res.holes[(res.holes.grupo < 0) & res.holes.t_slot.notna()].sort_values("t_slot") if "t_slot" in res.holes else res.holes.iloc[:0]
            st.caption((f"Entre los cuatro primeros taladros, {50 * si_['H']:.0f} ms (50 ms por metro): en una chimenea ciega la roca tiene que caer antes de que salga el siguiente. Después, 10 a 20 ms por metro. Son los tiempos de la mina Ernest Henry (Purvis y Liu, 2017; Hawtin y otros, 2021)."
                        if si_["ciega"] else f"Entre taladros, {22 * si_['H']:.0f} ms (22 ms por metro), el mínimo de Chandrakar y otros (2023).")
                       + f" Usa detonadores electrónicos, con {si_['ini']} iniciador(es) por taladro al mismo tiempo.")
            t_ = hs_[["id", "zona", "t_slot", "kg", "X0", "Y0"]].rename(columns={"t_slot": "Salida (ms)", "X0": "x (m)", "Y0": "y (m)"}).round(2)
            st.dataframe(t_, hide_index=True, width="stretch")
            st.download_button("Descargar secuencia del slot (CSV)", t_.to_csv(index=False).encode("utf-8"), "secuencia_slot.csv", "text/csv")
    if labor == "Producción" and not res.p.get("vein"):
        pui.lcou(res, main_exp, float(H.d_mm.median()))
        if system != "Electrónico":
            pui.exanel(res, rock)
    q_unit = H.cargas.map(sq.deck_max) if meth == "Por filas" else H.kg
    if st.button("Calcular secuencia", type="primary"):
        if q_unit.max() > qmax:
            st.error(f"Una carga de {q_unit.max():.1f} kg supera Q máx ({qmax:.1f} kg)"
                     + (" — reduzca la carga por sección del taladro." if meth == "Por filas" else "."))
        else:
            opt = dict(classic=classic, qmax=qmax, nmax=int(nmax), cut_single=cut_single, method=meth, time_limit=tl,
                       link=link, carpio_gap=carpio_gap, simultaneous=res.simultaneous if sim_on else set())
            with st.spinner("Calculando…"):
                seq, info = sq.run_sequencing_blasts(H, res.sources, opt, system, cfg, rock.RMR,
                                                     (res.p.get("selective") or {}).get("sources"))
            ss.seq, ss.seq_sig, ss.seq_info, ss.seq_qmax = seq, sig, info, qmax
            st.rerun()
    if ss.seq is not None:
        seq, info = ss.seq, ss.seq_info
        c = st.columns(5)
        c[0].metric("Retardos", info["n_periods"])
        c[1].metric("Duración", f"{seq.t_ms.max() / 1000:.2f} s")
        per_delay = (seq.groupby("t_ms").kg_carga.sum() if "Por filas" in info["method"]
                     else seq.groupby("periodo").kg.sum())
        c[2].metric("Carga máx./retardo", f"{per_delay.max():.1f} kg")
        c[3].metric("Radio de alivio", f"{info['link']:.2f}·B")
        c[4].metric("Mín. entre cueles", f"{info['gap_ms']:.0f} ms" if carpio_gap else "—")
        st.caption("Método: " + info["method"] + (f" · {info.get('milp_status', '')}" if "milp_status" in info else ""))
        g1, g2 = st.columns([1.1, 1])
        g1.plotly_chart(viz.sequence_animation(res, seq), width="stretch")
        g2.plotly_chart(viz.view_2d(res, "periodo", seq, True, False, height=620), width="stretch")
        if "Por filas" in info["method"]:
            dd = seq.assign(periodo=seq.t_ms.rank(method="dense").astype(int), kg=seq.kg_carga)
            st.caption("Por filas: cada barreno (y cada sección de carga, +50 ms) sale en un tiempo propio; "
                       "se grafica la carga por instante de detonación.")
            st.plotly_chart(viz.charge_per_delay(dd, ss.seq_qmax), width="stretch")
        else:
            st.plotly_chart(viz.charge_per_delay(seq, ss.seq_qmax), width="stretch")
        cols = (["disparo"] if "disparo" in seq else []) + \
            ["orden", "id", "zona", "periodo", "n_detonador", "t_ms", "predecesor", "kg", "x", "y"] + \
            (["mecha_m"] if "mecha_m" in seq else [])
        st.dataframe(seq[cols].round(3), hide_index=True, width="stretch")
        st.download_button("Descargar secuencia (CSV)", seq[cols].to_csv(index=False).encode("utf-8"),
                           "secuencia.csv", "text/csv")
        if nd_ > 1:
            f1 = seq[seq.periodo == 1].t_ms
            paso = res.p["retardo_rebanada"] + float(f1.max() - f1.min())
            with st.expander(f"Tiempos de las {nd_} rebanadas de la primera fila", expanded=True):
                st.caption(f"Cada rebanada espera a que termine la de abajo: {paso:.0f} ms entre una y otra. La fila completa dura {(paso * (nd_ - 1) + float(f1.max() - f1.min())) / 1000:.2f} s.")
                t_ = pd.DataFrame({"Taladro": seq[seq.periodo == 1].id} | {f"Rebanada {k + 1} (ms)": (f1 - f1.min() + k * paso).round() for k in range(nd_)})
                st.dataframe(t_, hide_index=True, width="stretch")
                st.download_button("Descargar rebanadas (CSV)", t_.to_csv(index=False).encode("utf-8"), "rebanadas.csv", "text/csv")
        with st.expander("Daño al macizo: VPP crítica y ley de Devine (curso de taladros largos)"):
            c1, c2, c3 = st.columns(3)
            Kd_ = c1.number_input("K (Devine)", 10.0, 5000.0, 420.14, 1.0, key="kdev",
                                  help="PPV = K·(D/√Q)^(−α). Plantilla del curso (Ejemplo 3): K = 420.14, α = 2.081.")
            ad_ = c2.number_input("α (Devine)", 0.5, 3.5, 2.081, 0.01, key="adev")
            ppv_c = c3.number_input("VPP crítica (mm/s)", 10.0, 20000.0, float(round(rock.ppv_crit, 0)), 10.0,
                                    help="σt·Vp/E con los datos de Macizo rocoso.")
            Qd = float(per_delay.max())
            Ddam = math.sqrt(Qd) * (Kd_ / ppv_c) ** (1 / ad_)
            st.write(f"Con Q = {Qd:.1f} kg por retardo, la PPV supera la VPP crítica ({ppv_c:,.0f} mm/s) hasta "
                     f"**{Ddam:.2f} m** del disparo; a 4 × VPP crítica (rotura) hasta "
                     f"**{math.sqrt(Qd) * (Kd_ / (4 * ppv_c)) ** (1 / ad_):.2f} m**.")
            dd = np.linspace(max(0.3, 0.1 * Ddam), max(4 * Ddam, 5), 60)
            figd = go.Figure(go.Scatter(x=dd, y=Kd_ * (dd / math.sqrt(Qd)) ** (-ad_), name="PPV"))
            figd.add_hline(y=ppv_c, line=dict(dash="dash", color="#d62728"), annotation_text="VPP crítica")
            figd.update_layout(height=280, xaxis_title="Distancia (m)", yaxis_title="PPV (mm/s)", yaxis_type="log",
                               plot_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(figd, width="stretch")
        with st.expander("Daño al shotcrete (Carpio cap. V)"):
            c1, c2, c3 = st.columns(3)
            fc = c1.number_input("f'c del shotcrete (MPa)", 10.0, 60.0, 23.5, 0.5)
            Ksh = c2.number_input("K del sitio", 50.0, 2000.0, 267.57)
            ash = c3.number_input("α del sitio", 0.8, 2.5, 1.62, 0.01)
            Qd = float(per_delay.max())
            r_sh = sq.shotcrete(fc, None, 0.2, 2400, Ksh, ash, Qd)
            st.write(f"E = {r_sh['E']:.1f} GPa · Vp = {r_sh['Vp']:.0f} m/s · V crítica = {r_sh['Vcrit']:.0f} mm/s · "
                     f"con Q = {Qd:.1f} kg por retardo, el shotcrete se daña hasta **d = {r_sh['d']:.2f} m** del disparo.")

# =============================================================================
with tabs[6]:
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.subheader("Indicadores")
        st.dataframe(pd.DataFrame({"Indicador": list(S), "Valor": [round(float(v), 3) for v in S.values()]}),
                     hide_index=True, width="stretch")
    with c2:
        st.subheader("Carga por zona")
        zt = H.groupby("zona", sort=False).agg(Taladros=("id", "count"), Cartuchos=("n_cart", "sum"),
                                              Explosivo=("explosivo", "first"), kg=("kg", "sum"))
        st.dataframe(zt.round(2), width="stretch")
    cols = ["id", "zona", "x", "y", "X0", "Y0", "Z0", "ux", "uy", "uz", "L", "B", "S", "explosivo", "n_cart", "kg"] + \
        (["alcance"] if "alcance" in H else []) + (["dominio"] if "dominio" in H else []) + \
        (["disparo"] if "disparo" in H else []) + (["tecnica"] if "tecnica" in H else [])
    st.dataframe(H[cols].round(3), hide_index=True, width="stretch")
    d1c, d2c, d3c = st.columns(3)
    d1c.download_button("Taladros (CSV)", H[cols].to_csv(index=False).encode("utf-8"), "taladros.csv", "text/csv")
    d2c.download_button("Memoria de cálculo (CSV)", res.log.df().to_csv(index=False).encode("utf-8"),
                        "memoria_calculo.csv", "text/csv")
    d3c.download_button("Resumen (JSON)", json.dumps({"labor": labor, "metodo": res.metodo,
                                                      "resumen": {k: float(v) for k, v in S.items()}},
                                                     ensure_ascii=False, indent=2).encode("utf-8"),
                        "resumen.json", "application/json")
    st.divider()
    st.subheader("Exportar el diseño a PDF")
    st.caption("Plano acotado de la malla con el origen de coordenadas, columnas de carga por zona, mapa de energía y "
               "cuadro de taladros (ubicación, orientación, longitud, taco, carga, explosivo y retardo).")
    c1, c2, c3 = st.columns(3)
    info = dict(proyecto=c1.text_input("Proyecto", "Diseño de perforación y voladura"),
                mina=c2.text_input("Mina / unidad", ""), responsable=c3.text_input("Elaborado por", ""),
                revisor=c1.text_input("Revisado por", ""), labor=labor,
                observaciones=c2.text_input("Observaciones", ""))
    inc_e = c3.checkbox("Incluir el mapa de energía (pestaña Energía)", True)
    inc_s = c3.checkbox("Incluir la malla de tiempos y retardos", True,
                        help="Si no se calculó la secuencia, se usa una por defecto (heurística; por filas en producción).")
    if st.button("Generar PDF", type="primary"):
        el = ss.get("energy_last")
        seq_pdf = ss.seq if ss.seq is not None else None
        if seq_pdf is None and inc_s:
            try:      # secuencia por defecto (heurística o por filas) para la malla de tiempos del PDF
                opt_d = dict(classic=classic, qmax=max(float(qmax), float(q_unit.max()) + 1e-6), nmax=int(nmax),
                             cut_single=cut_single, method=(pm_ or ["Por filas"])[0] if prod else "Heurística", time_limit=tl,
                             link=link, carpio_gap=carpio_gap, simultaneous=res.simultaneous if sim_on else set())
                seq_pdf, _ = sq.run_sequencing_blasts(H, res.sources, opt_d, system, cfg, rock.RMR,
                                                      (res.p.get("selective") or {}).get("sources"))
            except Exception:  # noqa: BLE001
                seq_pdf = None
        with st.spinner("Generando el PDF…"):
            pdf = report.build_pdf(res, info, pdf_params + [("Modelo del macizo", rock_mode + ("" if not multi else
                                                                               f" — labor en: {rock_where}")),
                                                            ("Macizo de diseño (RMR · RQD · σci · ρ)",
                                                             f"{rock.RMR} · {rock.RQD} % · {rock.UCS:.0f} MPa · "
                                                             f"{rock.rho:.2f} t/m³"),
                                                            ("Iniciación", system)],
                                   seq=seq_pdf if inc_s else None,
                                   energy=el if (inc_e and el and el.get("sig") == sig) else None, system=system)
        ss.pdf_bytes = pdf
    if ss.get("pdf_bytes"):
        st.download_button("Descargar PDF del diseño", ss.pdf_bytes, f"diseno_{labor.lower()}.pdf", "application/pdf")

with tabs[7]:
    if frontal:
        frente_ui.pestana_fallas(res, rock, emap, main_exp.energy, ajuste)
    else:
        labor_ui.pestana_fallas(labor, res, rock, emap, main_exp.energy, ajuste, frente_ui.reglas_ui)
with tabs[8]:
    if frontal:
        juntas_ui.pestana(res, rock, emap, main_exp.energy)
    else:
        labor_ui.pestana_juntas(labor, res)
if labor == "Avance":
    with tabs[9]:
        frente_ui.pestana_dano(res, rock, emap, main_exp.energy)
if labor == "Producción":
    with tabs[_nom.index("Dilución por voladura")]:
        dilucion_ui.pestana(res)
with tabs[_nom.index("Contingencias")]:
    contingencias_ui.pestana(labor, res, rock, {e.label(): (e.rho * 1000, e.vod) for e in [main_exp, *used_exps]}, emap, main_exp.energy, cost,
                             ss.seq[0] if isinstance(ss.seq, tuple) else ss.seq if isinstance(ss.seq, pd.DataFrame) else None)
with tabs[_nom.index("Contraste con publicaciones")]:
    evidencia_ui.pestana(res, labor, frontal, None if frontal else labor_ui.marco(res, labor_ui.clave(labor, res)), slot_op)
