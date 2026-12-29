"""RumiRurak: Diseño de Voladura y Sostenimiento. Una sola app para minería subterránea y superficial.

Ejecutar:  streamlit run app.py
"""
import hashlib
import sys
import threading
import types
from pathlib import Path

import streamlit as st

VERSION = "34.0"
RAIZ = Path(__file__).resolve().parent
PAQUETES = ("calculos", "comun", "core", "nucleo", "superficie", "vistas")


def _al_dia():
    """Al subir una versión nueva, el servidor puede seguir con módulos viejos en memoria. Si los archivos cambiaron, los
    descarta para que se carguen de nuevo. También compara la carpeta con MANIFIESTO.txt: (faltan, distintos)."""
    m = sys.modules.setdefault("_vys_estado", types.ModuleType("_vys_estado"))
    with m.__dict__.setdefault("candado", threading.Lock()):
        sello = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for p in PAQUETES for f in sorted((RAIZ / p).glob("**/*.py")))
        if m.__dict__.get("sello") != sello:
            for n in [n for n in sys.modules if n.split(".")[0] in PAQUETES]:
                del sys.modules[n]
            faltan, distintos, lista = [], [], RAIZ / "MANIFIESTO.txt"
            for linea in lista.read_text("utf-8").splitlines() if lista.exists() else []:
                h, n = linea.split(" ", 1)
                f = RAIZ / n
                if not f.exists():
                    faltan.append(n)
                elif hashlib.md5(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12] != h:
                    distintos.append(n)
            m.sello, m.faltan, m.distintos = sello, faltan, distintos
        return m.faltan, m.distintos


FALTAN, DISTINTOS = _al_dia()
if FALTAN:
    st.error(f"La instalación de la versión {VERSION} está incompleta. Faltan {len(FALTAN)} archivos: " + ", ".join(FALTAN[:12]) +
             ". Súbelos con sus carpetas; GitHub acepta 100 archivos por carga desde el navegador.")
    st.stop()
if DISTINTOS:
    st.warning(f"Hay {len(DISTINTOS)} archivos que no son de la versión {VERSION}: " + ", ".join(DISTINTOS[:12]) +
               ". Si quedaron de una versión anterior, vuelve a subirlos. Si los editaste tú, borra MANIFIESTO.txt.")

from calculos import MARCA  # noqa: E402
from comun import memoria  # noqa: E402

memoria.instalar()
from vistas import (altos_esfuerzos, arcos_noruegos, cable_bolting, cargas, cimbras, clasificacion, discontinuidades, labor, luz,  # noqa: E402
                    madera, mathews, pernos, shotcrete, simulacion, tajeo, taladros_largos, vibraciones)

ss = st.session_state
for k, v in dict(sigma_1=32.0, sigma_2=16.0, peso_t_m=9.18, capacidad_t=15.0, long_min_perno=1.85, presion_labor=8.0).items():
    ss.setdefault(k, v)

PIE = "Prototipo académico. Todo diseño debe revisarlo un ingeniero responsable antes de usarse en operación."
SOST = {"tajeo": (tajeo, "Tajeo y labores (3D)", "view_in_ar"), "luz": (luz, "Luz máxima y roca mala", "width"), "cargas": (cargas, "Cargas sobre la excavación", "download"), "pernos": (pernos, "Pernos de anclaje", "push_pin"),
        "cimbras": (cimbras, "Cimbras", "door_open"), "shotcrete": (shotcrete, "Shotcrete", "format_paint"),
        "madera": (madera, "Madera", "forest"), "plegables": (types.SimpleNamespace(render=pernos.plegables), "Pernos plegables (labores angostas)", "build"),
        "dinamico": (types.SimpleNamespace(render=altos_esfuerzos.dinamico), "Sostenimiento dinámico", "electric_bolt"), "altos": (altos_esfuerzos, "Altos esfuerzos (libro)", "bolt"),
        "mathews": (mathews, "Mathews (tajeos)", "show_chart"), "cable": (cable_bolting, "Cable bolting", "cable"),
        "arcos": (arcos_noruegos, "Arcos noruegos", "architecture")}


def _vista(mod, compartidos=False):
    def render():
        for k in ("_ejemplo", "_del_macizo"):
            ss.pop(k, None)
        aviso = st.empty()
        mod.render()
        if ss.get("_ejemplo"):
            aviso.warning("Esta página muestra datos de roca de un ejemplo del libro, distintos de los de otras páginas. Llena primero «Macizo rocoso» para usar los tuyos en toda la app.")
        elif ss.get("_del_macizo"):
            with aviso.container():
                st.caption("Los campos bloqueados vienen de «Macizo rocoso».")
                st.page_link(P["macizo"], label="Editar en Macizo rocoso", icon=":material/landscape:")
        if compartidos:
            st.divider()
            st.caption(f"Valores que se pasan entre módulos: σ1 = {ss.sigma_1:.2f} MPa · σ2 = {ss.sigma_2:.2f} MPa · peso a sostener = "
                       f"{ss.peso_t_m:.2f} t/m · perno mínimo = {ss.long_min_perno:.2f} m · capacidad del perno = {ss.capacidad_t:.2f} t. "
                       "1 t = 9.81 kN (el libro redondea a 10 kN).")
        st.caption(PIE)
    return render


def _s(fun, titulo, url, icono):
    return st.Page(_vista(types.SimpleNamespace(render=fun)), title=titulo, url_path=url, icon=f":material/{icono}:")


def _p(mod, titulo, url, icono, comp=False):
    return st.Page(_vista(mod, comp), title=titulo, url_path=url, icon=f":material/{icono}:")


P = dict(inicio=st.Page("paginas/inicio.py", title="Inicio", icon=":material/home:", default=True),
         macizo=st.Page("paginas/macizo_rocoso.py", title="Macizo rocoso", url_path="macizo", icon=":material/landscape:"),
         clasif=_p(clasificacion, "Clasificación (RMR, Q, GSI)", "clasificacion", "straighten"),
         disc=_p(discontinuidades, "Discontinuidades y fallas", "discontinuidades", "layers"),
         malla=st.Page("paginas/subterranea.py", title="Malla y voladura", url_path="malla", icon=":material/grid_on:"),
         vib=_p(vibraciones, "Vibraciones", "vibraciones", "vibration"),
         tl=_p(taladros_largos, "Taladros largos (libro)", "taladros-largos", "vertical_align_bottom"),
         labor=_p(labor, "Diseño de la labor", "labor", "foundation", True),
         superficie=st.Page("paginas/superficie.py", title="Voladura de superficie", url_path="superficie", icon=":material/terrain:"),
         vibsup=st.Page("paginas/vibraciones_sup.py", title="Vibraciones de superficie", url_path="vibraciones-superficie", icon=":material/vibration:"),
         femf=_s(simulacion.frentes, "Elementos finitos en frentes", "fem-frentes", "blur_on"),
         femz=_s(simulacion.pozos, "Elementos finitos en chimeneas y piques", "fem-pozos", "vertical_align_center"),
         femj=_s(simulacion.tajeos, "Elementos finitos en producción", "fem-produccion", "grain"),
         femt=_s(simulacion.taludes, "Elementos finitos en taludes", "fem-taludes", "blur_linear"),
         emp=_s(simulacion.empirico, "Daño empírico (H–P, Heelan, energía)", "dano-empirico", "adjust"),
         taludes=st.Page("paginas/taludes.py", title="Sostenimiento de taludes", url_path="taludes", icon=":material/landslide:"))
for k, (mod, tit, ic) in SOST.items():
    P[k] = _p(mod, tit, k, ic, True)
pg = st.navigation({"": [P["inicio"]], "Macizo": [P["macizo"], P["clasif"], P["disc"]], "Voladura subterránea": [P["malla"], P["vib"], P["tl"]],
                    "Sostenimiento": [P["labor"], *(P[k] for k in SOST)], "Superficie": [P["superficie"], P["vibsup"], P["taludes"]],
                    "Simulación": [P["femf"], P["femz"], P["femj"], P["femt"], P["emp"]]}, position="top")
st.set_page_config(page_title=MARCA if pg.url_path in ("", "inicio") else f"{pg.title} · {MARCA}", page_icon=str(RAIZ / "assets" / "icono.png"),
                   layout="wide" if pg.url_path in ("malla", "superficie", "tajeo", "fem-frentes", "fem-pozos", "fem-produccion", "fem-taludes", "dano-empirico") else "centered",
                   initial_sidebar_state="collapsed" if pg.url_path == "superficie" else "auto")
st.logo(str(RAIZ / "assets" / "barra.png"), size="large")
ss["_pags"] = P
if memoria.entrar(pg.url_path or "inicio") and pg.url_path == "superficie" and "v" in ss:
    ss.v += 1                                                  # rehace las tablas de superficie con sus datos actuales
pg.run()
if pg.url_path in ("", "inicio"):
    st.caption(f"Versión {VERSION}")
