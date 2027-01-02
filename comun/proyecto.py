"""Guardar y abrir el proyecto completo (malla, macizo, estructuras, sostenimiento y superficie) en un solo JSON."""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from comun import estructuras, macizo, memoria, sup as sup_
from superficie import diseno as D

ESQUEMA = "voladura-integral/v1"
SUELTOS = ("sigma_1", "sigma_2", "sigma_ci", "peso_t_m", "capacidad_t", "long_min_perno", "presion_labor", "vcrit", "k_vib", "alfa_vib",
           "qmax", "ce_tl", "mathews_corona", "devine", "juntas_rmr", "geo", "q_medido", "fam_frente", "fam_ejemplo", "fal_pos", "disc_v", "nombre", "malla", "agua_malla", "tajeo_malla", "contingencias", "cont_registro")


def _plano(x):
    if isinstance(x, dict):
        return {str(k): _plano(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plano(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x if x is None or isinstance(x, (str, int, float, bool)) else None


def _tab(df):
    return dict(columnas=list(map(str, df.columns)), num=[bool(pd.api.types.is_numeric_dtype(t)) for t in df.dtypes],
                filas=_plano(df.astype(object).where(df.notna(), None).values.tolist()))


def guardar():
    ss = st.session_state
    o = dict(esquema=ESQUEMA, fecha=datetime.now().isoformat(timespec="seconds"), macizo=_plano(macizo.datos()),
             macizo_propio=macizo.definido(), fallas=_plano(estructuras.fallas()),
             sueltos={k: _plano(ss[k]) for k in SUELTOS if k in ss},
             overrides=_plano(ss.get("overrides", {})),
             paginas={p: {k: _plano(v) for k, v in m.items()} for p, m in ss.get("_mem", {}).items()},
             tablas={n: dict(firma=t["firma"], ultimo=_tab(t["ultimo"])) for n, t in ss.get("_tablas", {}).items() if "ultimo" in t and n != "fallas"})
    if "S" in ss:
        o["superficie"] = json.loads(json.dumps({k: v for k, v in ss.S.items() if k not in ("med", "por")}, default=str))
        o["superficie_medidas"] = _plano(ss.S.get("med", {}))
    return json.dumps(o, ensure_ascii=False, indent=1)


def _cajas_anteriores(m, propio):
    """Hasta la versión 21 las cajas y el JSF se escribían en la barra lateral de la malla subterránea."""
    o = {}
    if m.get("rock_mode", "").startswith("Por dominios"):
        o = dict(cajas=1, donde={"Caja techo": 1, "Caja piso": 2}.get(m.get("rock_where"), 0))
        for v, n in (("hw_", "ct_"), ("fw_", "cp_")):
            o |= {n + b: m[v + a] for a, b in dict(rmr="rmr", gsi="gsi", rqd="rqd", ucs="ucs", rho="gamma", q="q", e="e", st="st", vp="vp").items() if m.get(v + a) is not None}
    r = propio.get("rmr", 50)
    auto = 1.0 if r > 60 else 0.9 if r > 40 else 0.8 if r > 20 else 0.7
    j = m.get(memoria.clave_de("malla", "number_input", ["JSF", 0.5, 1.0, auto, 0.05]))
    return o | (dict(jsf=j) if j and j != auto else {})


def abrir(texto):
    """Repone el proyecto. Primero revisa todo el archivo y recién entonces cambia la sesión."""
    o = json.loads(texto)
    if not isinstance(o, dict) or o.get("esquema") != ESQUEMA:
        raise ValueError("El archivo no es un proyecto de esta app.")
    ss = st.session_state
    sup = None
    if isinstance(o.get("superficie"), dict):
        med = o.get("superficie_medidas") or {}
        sup = D.abrir(json.dumps(dict(entradas=o["superficie"], taladros=[
            dict(id=k, longitud_medida=v.get("l"), agua_m=v.get("w"), cargado=v.get("c")) for k, v in med.items()])))
    tab = {}
    for n, t in (o.get("tablas") or {}).items():
        u = t["ultimo"]
        df = pd.DataFrame(u["filas"], columns=u["columnas"])
        for c, num in zip(u["columnas"], u["num"]):
            if num:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        tab[str(n)] = dict(firma=str(t["firma"]), base=df, ultimo=df, visita=-1, n=ss.get("_ntab", 0))
        ss["_ntab"] = ss.get("_ntab", 0) + 1
    fal = estructuras.limpiar(o.get("fallas") or [])
    mem = {str(p): {k: v for k, v in m.items() if not k.startswith("_")} for p, m in (o.get("paginas") or {}).items()
           if isinstance(m, dict)}
    from core.produccion import LARGOS, METODOS_UI, PROD_METHODS
    if mem.get("malla", {}).get("prod_method") in PROD_METHODS and mem["malla"]["prod_method"] not in METODOS_UI:      # los tres métodos que se unieron en la versión 24
        mem["malla"]["prod_method"] = LARGOS
        largos = True
    else:
        largos = False
    for k in list(ss):                                        # empezar limpio: nada del proyecto anterior
        if not k.startswith("_") and k not in ("abrir_v",):
            del ss[k]
    ss["_mem"], ss["_tablas"] = mem, tab
    if largos:
        ss["_largos_unidos"] = True
    for k, v in (o.get("sueltos") or {}).items():
        if k in SUELTOS and v is not None:
            ss[k] = tuple(v) if k == "mathews_corona" else v
    ss.pop("macizo", None)
    macizo.poner(**{k: v for k, v in (o.get("macizo") or {}).items() if isinstance(v, (int, float))})
    if "cajas" not in (o.get("macizo") or {}):
        macizo.poner(**_cajas_anteriores(mem.get("malla", {}), macizo.datos()))
        if sup is not None and sup_.adoptar(sup):
            ss["_roca_aparte"] = True
    ss.macizo_propio = bool(o.get("macizo_propio"))
    if ss.macizo_propio and "rmr_aj" not in (o.get("macizo") or {}):          # hasta la versión 25 el Q se estimaba con el RMR89
        d, n = macizo.datos(), 0
        if not ss.get("q_medido"):
            for p in ("", "ct_", "cp_") if d["cajas"] else ("",):
                if abs(d[p + "q"] / math.exp((d[p + "rmr"] - 44) / 9) - 1) < .005:
                    d[p + "q"], n = max(math.exp((d[p + "rmr"] - 49) / 9), .001), n + 1
        ss["_rmr_v26"] = n
    ss.fallas = fal
    ss.overrides = {k: tuple(v) for k, v in (o.get("overrides") or {}).items() if isinstance(v, list)}
    if sup is not None:
        ss.S, ss.v, ss.na, ss.msg = sup, 0, 0, ""
