"""Ruta B del P80: modelo de aprendizaje automático entrenado por el usuario + Evolución Diferencial.

La usan «Malla y voladura» y «Voladura de superficie». Cada página entrega sus variables en las unidades del catálogo; aquí se
empareja cada variable del modelo con una de la app o con un valor fijo, porque cada modelo trae sus propios nombres y unidades.
"""
import io
import math
import pickle
import re
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st

from core import fragmentation as fr
from comun import memoria

FIJO = "Valor fijo"
# clave: (nombre que se ve, otros nombres con que suele venir en un modelo)
CATALOGO = {
    "B": ("Burden (m)", "burden b bur"), "S": ("Espaciamiento (m)", "s esp espaciamiento spacing"), "SB": ("S/B", "sb s_b relacion_sb"),
    "d_mm": ("Diámetro (mm)", "d_mm diametro_mm diam_mm diametro diameter d dh"), "d_pulg": ("Diámetro (pulg)", "d_pulg diametro_pulg diametro_in d_in"),
    "d_m": ("Diámetro (m)", "d_m diametro_m"),
    "Hb": ("Altura de banco (m)", "hb altura_banco altura_de_banco bench_height altura"), "H": ("Longitud del taladro (m)", "h l longitud longitud_taladro longitud_de_perforacion profundidad hole_length hl"),
    "Lt": ("Taco (m)", "lt taco t stemming st"), "J": ("Pasadura (m)", "j pasadura sobreperforacion sobre_perforacion subdrilling u"),
    "Lc": ("Longitud de carga (m)", "lc longitud_de_carga longitud_carga"), "q": ("Carga lineal (kg/m)", "q carga_lineal densidad_de_carga"),
    "Q": ("Carga por taladro (kg)", "carga_por_taladro kg_taladro carga explosivo_kg"),
    "K": ("Factor de carga (kg/m³)", "k fc_kgm3 kg_m3 factor_de_carga powder_factor pf consumo_especifico fp"),
    "Kt": ("Factor de potencia (kg/t)", "kt kg_t factor_de_potencia factor_potencia fp_kgt pf_kgt"),
    "HB": ("Hb/B", "h_b hb_b"), "BD": ("B/D", "b_d bd"), "TB": ("Taco/B", "t_b tb"), "JB": ("Pasadura/B", "u_b j_b"),
    "RMR": ("RMR89", "rmr rmr89"), "RMR76": ("RMR76", "rmr76"), "GSI": ("GSI", "gsi"), "RQD": ("RQD (%)", "rqd"), "UCS": ("σci (MPa)", "ucs sci resistencia rcu"),
    "rho_r": ("Densidad de la roca (t/m³)", "rho_r densidad_roca densidad_de_roca densidad_de_la_roca rock_density sg gamma"),
    "Vp": ("Vp (m/s)", "vp velocidad_p"), "Vp_km": ("Vp (km/s)", "vp_km vp_kms"), "E": ("E (GPa)", "e young modulo_de_young e_gpa"), "st": ("Tracción (MPa)", "traccion st_mpa brasileno"),
    "BI": ("Volabilidad de Lilly (BI)", "bi blastability lilly"), "XB": ("Bloque natural medio (m)", "xb bloque_natural"),
    "VOD": ("VOD (m/s)", "vod"), "VOD_km": ("VOD (km/s)", "vod_km vod_kms"), "rho_e": ("Densidad del explosivo (g/cm³)", "rho_e densidad_explosivo densidad_del_explosivo"),
    "RWS": ("RWS (% ANFO)", "rws"), "A_sec": ("Área de la sección (m²)", "a_sec area area_seccion seccion"),
    "nf": ("Filas", "filas nf n_filas"), "trb": ("Retardo entre taladros (ms)", "trb retardo_taladros"), "trf": ("Retardo entre filas (ms)", "trf retardo_filas"),
}


def norma(t):
    t = "".join(c for c in unicodedata.normalize("NFD", str(t).replace("³", "3")) if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


_ALIAS = {}
for _k, (_n, _a) in CATALOGO.items():
    for _x in (_k, _n, *_a.split()):
        _ALIAS.setdefault(norma(_x), _k)


def emparejar(nombre, disponibles):
    """Variable de la app que corresponde a un nombre del modelo, o None. Prefiere la clave exacta y luego los otros nombres, con o sin la unidad."""
    if nombre in disponibles:
        return nombre
    for t in (norma(nombre), norma(re.sub(r"[\(\[].*?[\)\]]", "", str(nombre)))):
        if _ALIAS.get(t) in disponibles:
            return _ALIAS[t]
    return None


# ---------------------------------------------------------------- modelo
class Modelo:
    """Junta el estimador con su escalador, sus variables y, si lo trae, el escalador de la salida."""

    def __init__(self, objeto, nombre=""):
        self.nombre, self.esc, self.esc_y, vs = nombre, None, None, None
        if isinstance(objeto, dict):
            d = {norma(k): v for k, v in objeto.items()}
            toma = lambda *ks: next((d[k] for k in ks if d.get(k) is not None), None)
            self.est = toma("model", "modelo", "estimator", "estimador", "best_model", "mejor_modelo", "pipeline")
            self.esc = toma("scaler", "scaler_x", "x_scaler", "escalador", "escalador_x", "preprocessor", "preprocesador")
            self.esc_y = toma("scaler_y", "y_scaler", "escalador_y")
            vs = toma("features", "feature_names", "variables", "columnas", "columns", "x_cols")
        else:
            self.est = objeto
        if not hasattr(self.est, "predict"):
            raise ValueError("El archivo no contiene un modelo con «predict».")
        if vs is None:
            vs = next((n for n in (fr.model_feature_names(o) for o in (self.esc, self.est) if o is not None) if n), None)
        self.vars = [str(v) for v in vs] if vs is not None else None
        o = self.esc if self.esc is not None else self.est
        self.nvar = len(self.vars) if self.vars else getattr(o, "n_features_in_", None)

    def predecir(self, fila):
        """fila: valores en el orden de self.vars."""
        X = pd.DataFrame([fila], columns=self.vars)
        if self.esc is not None:
            X = self.esc.transform(X if hasattr(self.esc, "feature_names_in_") else X.to_numpy())
            if hasattr(self.est, "feature_names_in_") and not isinstance(X, pd.DataFrame) and np.shape(X)[1] == len(self.est.feature_names_in_):
                X = pd.DataFrame(X, columns=self.est.feature_names_in_)
        elif not hasattr(self.est, "feature_names_in_") and not hasattr(self.est, "steps"):
            X = X.to_numpy()
        y = self.est.predict(X)
        if self.esc_y is not None:
            y = self.esc_y.inverse_transform(np.reshape(y, (-1, 1)))
        return float(np.ravel(y)[0])

    def rangos(self):
        """{variable: (mínimo, máximo)} del entrenamiento, si algún escalador lo guarda. Con media y desviación se usan ±3 desviaciones."""
        es = [self.esc, *[s for _, s in getattr(self.est, "steps", [])[:-1]]]
        for e in es:
            if e is None or self.vars is None:
                continue
            if hasattr(e, "data_min_") and len(e.data_min_) == len(self.vars):
                return {v: (float(a), float(b)) for v, a, b in zip(self.vars, e.data_min_, e.data_max_)}
            if getattr(e, "mean_", None) is not None and getattr(e, "scale_", None) is not None and len(e.mean_) == len(self.vars):
                return {v: (float(m - 3 * s), float(m + 3 * s)) for v, m, s in zip(self.vars, e.mean_, e.scale_)}
        return {}


def leer(datos, nombre=""):
    """Abre un .joblib o .pkl. Devuelve (Modelo, None) o (None, mensaje)."""
    err = None
    for f in (lambda: __import__("joblib").load(io.BytesIO(datos)), lambda: pickle.loads(datos)):
        try:
            return Modelo(f(), nombre), None
        except ModuleNotFoundError as e:
            return None, f"El modelo necesita la librería «{(e.name or '').split('.')[0]}», que no está instalada. Agrégala a requirements.txt y reinicia la app."
        except Exception as e:  # noqa: BLE001
            err = err or e
            if isinstance(e, ValueError) and "predict" in str(e):
                return None, str(e)
    return None, f"No se pudo abrir el modelo: {err}. Suele pasar si se guardó con otra versión de scikit-learn."


def cargar(sitio, demo, ayuda=""):
    """Selector del modelo. Se conserva al cambiar de página; no entra en el proyecto guardado."""
    ss = st.session_state
    g = ss.setdefault("_modelos_ml", {})
    st.markdown("Carga tu modelo (.joblib o .pkl). **Abre solo archivos tuyos o de confianza**: este formato puede ejecutar código." + (" " + ayuda if ayuda else ""))
    n = ss.setdefault("_ml_n", 0)
    up = st.file_uploader("Modelo", type=["joblib", "pkl", "pickle"], key=f"archivo_ml_{sitio}_{n}")
    if up is not None and (g.get(sitio) is None or g[sitio][0] != up.file_id):
        m, e = leer(up.getvalue(), up.name)
        if e:
            st.error(e)
        else:
            g[sitio] = (up.file_id, m)
    if sitio in g:
        c = st.columns([3, 1], vertical_alignment="center")
        c[0].success(f"Modelo en uso: **{g[sitio][1].nombre}**.")

        def quitar():
            g.pop(sitio, None)
            ss["_ml_n"] = n + 1
        c[1].button("Quitar", key=f"w_ml_q_{sitio}", on_click=quitar, width="stretch")
        return g[sitio][1], False
    if st.checkbox("Usar el sustituto de DEMOSTRACIÓN (no es un modelo real)", True, key=f"ml_demo_{sitio}"):
        return Modelo(demo, "demostración"), True
    return None, False


# ---------------------------------------------------------------- variables
def _valor(t):
    try:
        return float(str(t).replace(",", "."))
    except ValueError:
        return str(t)


def variables(sitio, m, valores, defecto):
    """Tabla para emparejar las variables. Devuelve una función {clave: valor} -> fila del modelo, o None si falta algo."""
    disp = {k: CATALOGO[k][0] for k in CATALOGO if valores.get(k) is not None}
    if not m.vars:
        st.caption("El modelo no guarda los nombres de sus variables. Elígelas en el mismo orden con que lo entrenaste"
                   + (f": son {m.nvar}." if m.nvar else "."))
        v = st.multiselect("Orden de las variables", list(disp), default=[k for k in defecto if k in disp], format_func=disp.get, key=f"ml_orden_{sitio}")
        if not v or m.nvar and len(v) != m.nvar:
            if v:
                st.error(f"El modelo pide {m.nvar} variables y elegiste {len(v)}.")
            return None
        m = _con_vars(m, v)
    par = {v: emparejar(v, disp) for v in m.vars}
    inv = {n: k for k, n in disp.items()}
    with st.expander(f"Variables del modelo ({len(m.vars)})", expanded=any(p is None for p in par.values())):
        st.caption("Revisa que cada variable tome el dato correcto **y en la misma unidad** con que entrenaste. Usa «Valor fijo» para lo que la app no calcula, como la litología: "
                   "si está codificada en columnas de 0 y 1, pon 1 en la tuya y 0 en las demás.")
        base = lambda: pd.DataFrame([[v, disp[p] if p else FIJO, None] for v, p in par.items()], columns=["Variable del modelo", "Toma de la app", "Valor fijo"]).astype({"Valor fijo": object})
        t = memoria.tabla(f"ml_{sitio}", base, (m.vars, sorted(disp)), hide_index=True, width="stretch", height=35 * (len(m.vars) + 1) + 3, disabled=["Variable del modelo"], column_config={
            "Toma de la app": st.column_config.SelectboxColumn(options=[*disp.values(), FIJO], required=True), "Valor fijo": st.column_config.TextColumn()})
        plan, falta = [], []
        for v, a, b in t.itertuples(index=False):
            if a == FIJO:
                plan.append((None, None if b is None or pd.isna(b) or not str(b).strip() else _valor(b)))
                if plan[-1][1] is None:
                    falta.append(v)
            else:
                plan.append((inv.get(a), None))
                if a not in inv:
                    falta.append(v)
        fila = lambda x: [x[k] if k else b for k, b in plan]
        if not falta:
            st.caption("Con este diseño entran: " + " · ".join(f"{v} = {x:.4g}" if isinstance(x, (int, float)) else f"{v} = {x}" for v, x in zip(m.vars, fila(valores))) + ".")
    if falta:
        st.error("Falta el valor de: " + ", ".join(falta) + ". Elige de dónde sale o escribe un valor fijo.")
        return None
    fila.modelo = m
    return fila


def _con_vars(m, v):
    import copy
    o = copy.copy(m)
    o.vars = list(v)
    return o


def fuera_de_rango(m, fila):
    """Variables que salen del rango de entrenamiento."""
    r = m.rangos()
    return [f"{v} = {x:.4g} (entrenado de {r[v][0]:.4g} a {r[v][1]:.4g})" for v, x in zip(m.vars, fila)
            if v in r and isinstance(x, (int, float)) and r[v][1] > r[v][0] and not r[v][0] - 1e-9 <= x <= r[v][1] + 1e-9]


# ---------------------------------------------------------------- pantalla
def ruta(sitio, valores, rasgos, B, SB, obj, lim_B, lim_SB, demo, defecto, finos, x_fino, nota="", verificar=False, ayuda=""):
    """Dibuja la ruta B. rasgos(B, S/B) -> valores del catálogo para esa malla, o None si la malla no es válida.
    Devuelve dict(p80, n, curva, demo, optimo) o None si todavía no hay predicción."""
    m, es_demo = cargar(sitio, demo, ayuda)
    if m is None:
        return None
    c = st.columns(3)
    que = c[0].radio("Predice", ["P80", "X50"], horizontal=True, key=f"ml_que_{sitio}")
    esc = {"cm": 1.0, "mm": 0.1, "m": 100.0, "pulg": 2.54}[c[1].selectbox("Unidad", ["cm", "mm", "m", "pulg"], key=f"ml_uni_{sitio}")]
    n = c[2].number_input("n de la curva", 0.5, 3.0, 1.5, 0.05, key=f"ml_n_{sitio}", help="Uniformidad de Rosin-Rammler. El modelo predice un solo tamaño; con n se dibuja el resto de la curva.")
    if nota:
        st.caption(nota)
    fila = variables(sitio, m, valores, defecto)
    if fila is None:
        return None
    m = fila.modelo

    def p80(x):
        y = m.predecir(fila(x)) * esc
        return y * fr.LN5_LN2 ** (1 / n) if que == "X50" else y
    try:
        hoy = p80(valores)
    except Exception as e:  # noqa: BLE001
        st.error(f"El modelo no pudo predecir con estas variables: {e}")
        return None
    if not math.isfinite(hoy) or hoy <= 0:
        st.error(f"El modelo devolvió {hoy:.3g} cm, un tamaño imposible. Revisa las unidades y las variables.")
        return None
    if es_demo:
        st.warning("Estás viendo el sustituto de demostración: es Kuz-Ram con una deformación inventada. Sirve para conocer la pantalla, no para diseñar.")
    fuera = fuera_de_rango(m, fila(valores))
    if fuera:
        st.warning("El diseño sale del rango con que se entrenó el modelo, y ahí la predicción no es confiable: " + "; ".join(fuera) + ".")
    curva = dict(model="Kuz-Ram", n=n, X50=hoy / fr.LN5_LN2 ** (1 / n), finos=finos)
    c = st.columns(3)
    c[0].metric("P80 con el diseño actual", f"{hoy:.1f} cm", f"{hoy - obj:+.1f}", delta_color="inverse")
    c[1].metric("P20 estimado", f"{fr.size_model(curva, 20):.1f} cm")
    c[2].metric(f"Finos bajo {x_fino:g} cm", f"{float(fr.passing_model(curva, x_fino)):.1f} %")
    st.caption(f"El modelo solo predice el {que}. El P20 y los finos salen de una curva Rosin-Rammler con n = {n:.2f}" + (" y la cola de Lownds." if finos else "."))
    r = dict(p80=hoy, n=n, curva=curva, demo=es_demo, optimo=None)
    if verificar:
        return r
    c = st.columns(2)
    sb = c[0].slider("Rango S/B", 1.0, 2.0, lim_SB, 0.05, key=f"ml_sb_{sitio}")
    lam = c[1].slider("Peso del costo λ", 0.0, 1.0, 0.15, 0.05, key=f"ml_lam_{sitio}", help="Con 0 solo busca el P80. Al subirlo, prefiere mallas más abiertas, con menos perforación.")
    ss, firma = st.session_state, repr((m.nombre, m.vars, fila(valores), que, esc, n, obj, lim_B, sb, lam))
    if st.button("Optimizar con Evolución Diferencial", key=f"w_ml_opt_{sitio}"):
        with st.spinner("Optimizando…"):
            def f(b, s):
                x = rasgos(b, s)
                return p80(x) if x else None
            ss[f"_ml_res_{sitio}"] = (firma, fr.optimizar(f, lim_B, sb, obj, lam))
    v = ss.get(f"_ml_res_{sitio}")
    if v and v[0] == firma:
        q = v[1]
        c = st.columns(3)
        c[0].metric("B óptimo", f"{q['B']:.2f} m", f"{q['B'] - B:+.2f}", delta_color="off")
        c[1].metric("S óptimo", f"{q['S']:.2f} m", f"{q['S'] - B * SB:+.2f}", delta_color="off")
        c[2].metric("P80", f"{q['P80']:.1f} cm")
        if abs(q["P80"] - obj) > 0.05 * obj:
            st.warning("El óptimo queda a más de 5 % del P80 pedido. Prueba con λ en 0 o amplía el rango de burden; si no cambia, el modelo no llega a ese tamaño con este taladro y explosivo.")
        x = rasgos(q["B"], q["S"] / q["B"])
        w = fuera_de_rango(m, fila(x)) if x else []
        if w:
            st.warning("La malla óptima sale del rango de entrenamiento: " + "; ".join(w) + ".")
        r["optimo"] = q
    return r
