"""Memoria entre páginas.

Streamlit olvida los campos de una página cuando se pasa a otra. Aquí cada campo recibe una clave propia
(página + tipo + etiqueta + opciones + valor inicial) y su último valor se guarda aparte; al volver a la página se
repone. Como el valor inicial forma parte de la clave, si cambia un dato compartido (por ejemplo el RMR) el campo
toma el valor nuevo, igual que en las apps originales.
"""
import hashlib

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

TIPOS = ("number_input", "text_input", "text_area", "selectbox", "multiselect", "radio", "checkbox", "toggle", "slider",
         "select_slider")
NO_CLAVE = {"help", "on_change", "args", "kwargs", "format_func", "width", "label_visibility", "placeholder", "horizontal"}
AJENAS = ("w_", "ed_", "archivo_", "mz_", "tbl_")       # claves que ya administra otra parte de la app


def clave_de(pagina, tipo, a, kw=()):
    return f"m_{tipo}_" + hashlib.md5(repr((pagina, a, sorted(dict(kw).items()))).encode()).hexdigest()[:16]


def _clave(tipo, a, kw):
    a = [x for x in a if not callable(x)]
    return clave_de(st.session_state.get("_pag"), tipo, a, {n: v for n, v in kw.items() if n not in NO_CLAVE})


def _envolver(tipo, original):
    def campo(self, *a, **kw):
        ss = st.session_state
        if not ss.get("_pag"):
            return original(self, *a, **kw)
        if kw.get("key") is None:
            kw["key"] = _clave(tipo, a, kw)
        k = str(kw["key"])
        v = original(self, *a, **kw)
        if not k.startswith(AJENAS):
            ss.setdefault("_mem", {}).setdefault(ss["_pag"], {})[k] = v
        return v
    campo.__name__ = tipo
    campo.__doc__ = original.__doc__
    return campo


def instalar():
    if getattr(DeltaGenerator, "_con_memoria", False):
        return
    for t in TIPOS:
        setattr(DeltaGenerator, t, _envolver(t, getattr(DeltaGenerator, t)))
        setattr(st, t, getattr(st._main, t))
    DeltaGenerator._con_memoria = True


def entrar(pagina):
    """Se llama antes de dibujar la página: si es otra, repone lo que se había escrito en ella."""
    ss = st.session_state
    if ss.get("_pag") == pagina:
        return False
    ss["_previa"], ss["_pag"] = ss.get("_pag"), pagina
    ss["_visita"] = ss.get("_visita", 0) + 1
    for k, v in ss.get("_mem", {}).get(pagina, {}).items():
        ss[k] = v
    return True


def tabla(nombre, base, firma="", **kw):
    """Tabla editable que conserva lo escrito al salir y volver. `base` es una función que da los datos iniciales;
    solo se vuelve a usar cuando cambia la firma."""
    ss = st.session_state
    t = ss.setdefault("_tablas", {})
    firma = hashlib.md5(repr(firma).encode()).hexdigest()
    e = t.get(nombre)
    if e is None or e["firma"] != firma:
        e = t[nombre] = dict(firma=firma, base=base(), visita=ss.get("_visita"), n=ss.get("_ntab", 0))
        ss["_ntab"] = e["n"] + 1
    elif e["visita"] != ss.get("_visita"):
        e.update(base=e["ultimo"] if "ultimo" in e else e["base"], visita=ss.get("_visita"), n=ss.get("_ntab", 0))
        ss["_ntab"] = e["n"] + 1
    e["ultimo"] = st.data_editor(e["base"], key=f"tbl_{nombre}_{e['n']}", **kw)
    return e["ultimo"].copy()
