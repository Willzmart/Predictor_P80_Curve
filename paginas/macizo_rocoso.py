"""Única página donde se escribe la roca. Los demás módulos solo la leen."""
import json

import streamlit as st

from calculos import cargas as c
from comun import estructuras, sup
from comun import macizo as mz
from superficie import diseno as D

ss = st.session_state
m = mz.datos()


def _estimar(p):
    a = mz.actual({"": 0, "ct_": 1, "cp_": 2}[p])
    mz.poner(**{p + "q": c.q_desde_rmr(mz.rmr("rmr76", a)), p + "gsi": a["rmr"] - 5})


def _estructuras():
    sup.iniciar()
    o = dict(estructuras=dict(
        juntas=[dict(buzamiento=f["dip"], direccion_buzamiento=f["dipdir"], abertura_mm=f.get("abertura")) for f in estructuras.familias()],
        fallas=[dict(nombre=f["n"], buzamiento=f["d"], direccion_buzamiento=f["a"], espesor_m=f["e"], relleno=estructuras.REL[f["r"]],
                     friccion=f["phi"], x_m=0, y_m=0) for f in estructuras.fallas()]))
    D.importar_macizo(ss.S, json.dumps(o))
    ss.v += 1
    ss.aviso_mz = True, "Familias y fallas copiadas a Superficie. Las fallas llegan con su orientación; ponles su posición en el banco."


def _importar():
    sup.iniciar()
    p = "su_" if m["su_propia"] and ss.get("mz_imp_en") == "Superficie" else ""
    try:
        S = json.loads(json.dumps(ss.S, default=str))
        ok = D.importar_macizo(S, ss.get("mz_imp") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        ss.aviso_mz = False, "Ese texto no es un JSON válido. Copia el archivo completo."
        return
    n = dict(ucs="ucs", densidad="gamma", vp="vp", E="e", st="st", rmr="rmr", gsi="gsi", hd="hd")
    kw = {p + n[k]: S["sg" if k == "densidad" else k] for k in ok if k in n}
    if kw:
        mz.poner(**kw)
    if "discontinuidades" in ok:
        ss.S["jun"], ss.S["fal"], ss.S["az"] = S["jun"], S["fal"], S["az"]
        ss.v += 1
    ok = [k for k in ok if k != "código"]
    ss.aviso_mz = (True, f"Datos cargados: {', '.join(ok)}." + (" Las discontinuidades van a Superficie." if "discontinuidades" in ok else "")) if ok else (
        False, "No encontré campos conocidos (ucs, densidad, vp, E, σt, rmr, gsi).")


def _separar():
    mz.separar_superficie() if ss.mz_su_propia else mz.poner(su_propia=0)


def _roca(p, calidad, intacta):
    """Campos de un dominio, en dos bloques."""
    st.markdown("**Calidad del macizo**")
    cc = st.columns(3)
    for i, k in enumerate(calidad):
        mz.campo(cc[i % 3], p + k if k not in ("jn", "jr") else k, dict(jn="Jn (familias de juntas)", jr="Jr (rugosidad)").get(k))
    if "q" in calidad:
        a = mz.actual({"": 0, "ct_": 1, "cp_": 2}[p])
        mz.aviso_q(a)
        st.button("Estimar Q y GSI con el RMR", on_click=_estimar, args=(p,), key=f"b_est_{p}", help="Q = e^((RMR76 − 44)/9) y GSI = RMR89 − 5. El GSI pide el RMR en seco: si tu mapeo descontó agua, calcúlalo en Clasificación.")
    st.markdown("**Roca intacta**")
    cc = st.columns(3)
    for i, k in enumerate(intacta):
        mz.campo(cc[i % 3], p + k)


st.title("Macizo rocoso", anchor=False)
st.caption("La roca se escribe solo aquí. La usan la voladura subterránea y de superficie, las vibraciones, el sostenimiento, los taludes y los elementos finitos.")
volver = next((p for p in ss._pags.values() if p.url_path and p.url_path == ss.get("_previa")), None)
if volver:
    st.page_link(volver, label=f"Volver a {volver.title}", icon=":material/arrow_back:")
if "aviso_mz" in ss:
    ok, t = ss.pop("aviso_mz")
    (st.success if ok else st.error)(t)
if not mz.definido():
    st.info("Son valores iniciales de ejemplo. Al cambiar cualquiera, los módulos del libro dejan de mostrar sus ejemplos y usan tus datos.")
    st.button("Usar estos valores tal como están", on_click=lambda: mz.poner(rmr=m["rmr"]))

mz.interruptor(st, "v76", "Mi mapeo está en RMR76", help="Escribe el valor de 1976 y la app lo convierte con RMR89 = RMR76 + 5.")
CAL, INT = ("rmr", "gsi", "rqd", "q"), ("ucs", "st", "e", "gamma", "vp", "nu")
with st.container(border=True):
    st.subheader("Mineral" if m["cajas"] else "Roca de la labor", anchor=False)
    _roca("", CAL + ("jn", "jr", "jsf"), INT + (("hd", "mi") if not m["su_propia"] else ()))
    mz.campo(st, "rmr_aj")
    a = mz.actual()
    st.caption(f"Roca donde se excava la labor: RMR89 {a['rmr']} · RMR76 {mz.rmr('rmr76', a)} · ajustados por orientación {mz.rmr('rmr89a', a)} y {mz.rmr('rmr76a', a)}.")
    with st.expander("Qué RMR usa cada fórmula"):
        st.markdown("""| Fórmula | RMR |
|---|---|
| Q = e^((RMR − 44)/9), luz, pega y adherencia de pernos (Pakalnis, 2007), módulo para el empuje en madera (Serafim y Pereira, 1983) | 76 básico |
| Carga de Unal (1983) en labores, puntales e intersecciones | 76, con el ajuste por orientación en la labor |
| Clases y sostenimiento de Bieniawski (1989), α del Cuadro 14, cuadros de MARSA | 89, con el ajuste por orientación en la labor |
| GSI = RMR − 5 | 89, en seco |
| SMR de taludes (Romana, 1985) | 89 básico |
| JSF, consumo específico, tiempos por metro y factor de carga de la voladura subterránea | 89 básico. Las fuentes no aclaran la versión |

La versión depende de con cuál se calibró cada fórmula, no de si la mina es subterránea o superficial. RMR76 = RMR89 − 5 es exacto solo en roca seca; con agua la diferencia es menor y el resultado queda del lado seguro.""")
    st.page_link(ss._pags["clasif"], label="Calcular RMR, Q o GSI paso a paso", icon=":material/arrow_forward:")
with st.container(border=True):
    st.subheader("Cajas", anchor=False)
    if mz.interruptor(st, "cajas", "Las cajas son distintas del mineral", help="Para vetas y mantos. Cada método usa la roca que le toca: el burden sale del mineral; la dilución y la sobrerotura, de las cajas."):
        for t, p in zip(st.tabs(["Caja techo", "Caja piso"]), ("ct_", "cp_")):
            with t:
                _roca(p, CAL + ("jsf",), INT)
        mz.elegir_donde(st)
with st.container(border=True):
    st.subheader("Superficie", anchor=False)
    ss.mz_su_propia = bool(m["su_propia"])
    if st.toggle("El tajo o la cantera está en otra roca", key="mz_su_propia", on_change=_separar, help="Apagado, la voladura de superficie y los taludes usan la misma roca de la labor."):
        _roca("su_", ("rmr", "gsi", "rqd"), INT + ("hd", "mi"))
        st.caption("Para el SMR de taludes, el RMR es el básico: el SMR aplica su propio ajuste por orientación.")
    else:
        st.caption("Usa la misma roca de la labor." + (" En concreto, el mineral." if m["cajas"] else ""))
    if estructuras.familias() or estructuras.fallas():
        st.button("Copiar familias y fallas a Superficie", on_click=_estructuras, help="Reemplaza las que ya tenga el banco. Se copian aparte porque en cada sitio tienen otra posición.")
with st.container(border=True):
    st.subheader("Ubicación y esfuerzos de la labor", anchor=False)
    cc = st.columns(3)
    for i, k in enumerate(("prof", "k", "rumbo")):
        mz.campo(cc[i], k)
    st.caption("Cambian de una labor a otra, así que también se pueden editar en sus módulos. Es el mismo dato en todos.")
with st.container(border=True):
    st.subheader("Daño por voladura", anchor=False)
    cc = st.columns(5)
    for i, k in enumerate(("hp_k", "hp_a", "f_ext", "f_dano", "f_rot")):
        mz.campo(cc[i], k)
    cc = st.columns(4)
    a = mz.actual()
    v = mz.ppv_critica(a)
    cc[0].metric("VPP crítica = σt·Vp/E", f"{v:,.0f} mm/s")
    cc[1].metric("Se extienden grietas", f"{v * m['f_ext']:,.0f} mm/s")
    cc[2].metric("Umbral de daño", f"{v * m['f_dano']:,.0f} mm/s")
    cc[3].metric("Umbral de rotura", f"{v * m['f_rot']:,.0f} mm/s")
    st.caption("Es el criterio de McKenzie. Andrieux, McKenzie, Heilig y Drolet (1994) lo probaron en Val-d'Or: con una VPP crítica teórica de 1400 mm/s, las grietas viejas se alargaron "
               "desde 300 a 400 mm/s, las nuevas aparecieron desde 850 a 1000 y la sobrerotura desde 3500 a 4500.")
    st.caption((f"Calculado con la roca de la labor: {mz.DONDE[m['donde']].lower()}. " if m["cajas"] else "") + "El módulo de vibraciones del libro usa otra forma, Vcrit = 0.1·σci·Vp/Ei, con el módulo de la "
               "roca intacta. Si aquí pones el módulo del macizo, los dos valores no coincidirán.")
with st.expander("Traer datos de tu app geomecánica"):
    if m["su_propia"]:
        st.radio("Guardar en", ["Labor", "Superficie"], horizontal=True, key="mz_imp_en")
    st.text_area("Pega el JSON", key="mz_imp", placeholder='{"ucs":110,"densidad":2.6,"rmr":62}')
    st.button("Importar", on_click=_importar)
