from pathlib import Path

import streamlit as st

from calculos import NOMBRE
from comun import estructuras, local, macizo, proyecto

ss = st.session_state
P = ss._pags


def _abrir():
    f = ss.get(f"pr_{ss.get('abrir_v', 0)}")
    if f is not None:
        _reponer(f.getvalue)


def _recuperar():
    f = ss.get("auto_sel")
    if f is not None:
        _reponer(f[0].read_bytes)


def _reponer(leer):
    try:
        proyecto.abrir(leer().decode("utf-8-sig"))
        ss.aviso = (True, "Proyecto abierto." + (" Es de una versión anterior y su diseño de superficie usaba otra roca: la guardé en «Macizo rocoso» como roca propia de superficie. "
                                                  "Si es la misma de la labor, apágala ahí." if ss.pop("_roca_aparte", None) else "") + (
            " Tu malla de taladros largos usa ahora el método que reúne paralelos y abanico: revisa la veta y las galerías." if ss.pop("_largos_unidos", None) else "") + (
            " Desde la versión 26 el RMR se guarda como RMR89 básico: si el tuyo ya tenía el ajuste por orientación, corrígelo en Macizo rocoso." + (" El Q estimado con el RMR se recalculó con el RMR76." if _r26 else "") if (_r26 := ss.pop("_rmr_v26", None)) is not None else ""))
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError, OSError) as e:
        ss.aviso = (False, str(e) if "proyecto" in str(e) else "No se pudo abrir: el archivo está incompleto o no es un proyecto.")
    ss.abrir_v = ss.get("abrir_v", 0) + 1


with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.image(str(Path(__file__).parents[1] / "assets" / "logo.png"), width=190)
    with st.container(width=440):
        st.header(NOMBRE, anchor=False)
        st.caption("Perforación y voladura subterránea y de superficie, geomecánica y sostenimiento con los mismos datos.")
if "aviso" in ss:
    ok, t = ss.pop("aviso")
    (st.success if ok else st.error)(t)

m, M, F, fam = macizo.datos(), ss.get("malla"), estructuras.fallas(), estructuras.familias()
st.subheader("Subterránea", anchor=False)
PASOS = [
    ("macizo", "1. Macizo rocoso", f"RMR89 {m['rmr']} · Q {m['q']:.2f} · σci {m['ucs']:.0f} MPa" + ("" if macizo.definido() else " (valores iniciales)") + (" · cajas distintas" if m["cajas"] else "") + (" · superficie en otra roca" if m["su_propia"] else "")),
    ("disc", "2. Discontinuidades y fallas", f"{len(F)} falla(s) · {len(fam)} familia(s)" + (" de ejemplo" if fam and ss.get("fam_ejemplo") else "")),
    ("malla", "3. Malla y voladura", f"{M['ancho']:.2f} × {M['alto']:.2f} m · {M['taladros']} taladros · {M['kg']:.1f} kg · avance {M['avance']:.2f} m"
     if M else "Avance, chimenea, pique y producción"),
    ("labor", "4. Sostenimiento de la labor", "Recibe la sección excavada y la zona dañada de la malla"),
    ("tajeo", "5. Tajeo y labores en 3D", "Cuñas, juntas y fallas en el tajeo y sus labores, con el sostenimiento que piden"),
    ("plegables", "6. Pernos plegables", "Pernos que se doblan para entrar en labores angostas; diseño estático"),
    ("dinamico", "7. Sostenimiento dinámico", "Labores con riesgo de estallido, sin registros sísmicos"),
]
for k, t, d in PASOS:
    with st.container(border=True):
        st.page_link(P[k], label=f"**{t}**", width="stretch")
        st.caption(d)
st.subheader("Superficie", anchor=False)
with st.container(border=True):
    st.page_link(P["superficie"], label="**Voladura de superficie**", width="stretch")
    st.caption("Tajo, cantera, trinchera, zanja, rampa y más. Lee su roca de «Macizo rocoso»; si el tajo está en otra roca, actívala ahí.")

for k, t, d in (("vibsup", "Vibraciones de superficie", "Puntos a proteger, ley del sitio, onda elemental, retardos y onda aérea"),
                ("taludes", "Sostenimiento de taludes", "Planos, cuñas, rotura circular, SMR, anclajes y bermas; recibe el daño de la voladura")):
    with st.container(border=True):
        st.page_link(P[k], label=f"**{t}**", width="stretch")
        st.caption(d)

st.subheader("Proyecto", anchor=False)
if local.activo():
    st.caption("En esta PC tu trabajo se guarda solo mientras avanzas. Descarga el proyecto para archivarlo o llevarlo a otra PC.")
    if ss.get("_auto_error"):
        st.warning(f"No se pudo autoguardar: {ss['_auto_error']}. Descarga el proyecto antes de cerrar.")
    if rec := local.lista():
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.selectbox("Trabajos recientes en esta PC", rec, format_func=lambda x: x[1], key="auto_sel", width=360)
            st.button("Recuperar", on_click=_recuperar, icon=":material/history:", help="Reemplaza lo que tienes abierto en esta ventana.")
else:
    st.caption("La app no guarda nada en el servidor: descarga el proyecto antes de cerrar.")
c1, c2 = st.columns(2)
nombre = c1.text_input("Nombre del proyecto", "Proyecto", key="nombre", max_chars=60)
limpio = "".join(x if x.isalnum() or x in "-_ " else "_" for x in nombre).strip() or "Proyecto"
ss["_guardado"] = proyecto.guardar()
c1.download_button("Guardar proyecto (JSON)", ss["_guardado"], f"{limpio}.json", "application/json", width="stretch", type="primary")
c2.file_uploader("Abrir un proyecto guardado", type="json", key=f"pr_{ss.get('abrir_v', 0)}", on_change=_abrir)
