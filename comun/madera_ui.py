"""Campos comunes de los cuadros de madera para «Diseño de la labor» y «Madera»."""
import math
from types import SimpleNamespace

import streamlit as st

from calculos import cuadros as cq
from calculos import ensambles as en
from calculos import madera_practica as mp
from core.sections import GALLERY_TYPES, build_section

SOLO_LIBRO = "Solo el corte del libro"
CAJAS = {"Completo, dos postes": 0, "Cojo: caja izquierda competente": -1, "Cojo: caja derecha competente": 1}


def campos(cc, d=None, rmr=None, prof=None):
    """Rellena en `d` los datos del cuadro. Usa rmr y profundidad para proponer K."""
    d = d or SimpleNamespace()
    rmr = (d.rmr if getattr(d, "rmr76", None) is None else d.rmr76) if rmr is None else rmr      # Serafim y Pereira piden RMR76
    prof = d.profundidad if prof is None else prof
    adm = cc[0].selectbox("Esfuerzos admisibles de la madera", list(cq.ADMISIBLES) + ["Escribir"],
                          help="La norma E.010 da valores bastante menores que los del libro.")
    est = cc[1].selectbox("Estado de la madera", list(cq.ESTADOS), disabled=adm != cq.LIBRO,
                          help="Con más de 20 % de humedad la resistencia baja a cerca de la mitad. Los valores de la E.010 y los escritos no se tocan.")
    if adm == "Escribir":
        d.sigma_madera = cc[0].number_input("σ adm. flexión (kg/cm²)", 50.0, 600.0, 280.0)
        d.tau_madera = cc[1].number_input("τ adm. corte (kg/cm²)", 5.0, 100.0, 30.0)
        d.sigma_c_madera = cc[0].number_input("σ adm. compresión (kg/cm²)", 50.0, 600.0, 280.0)
        d.sigma_perp_madera = cc[1].number_input("σ perpendicular a la fibra (kg/cm²)", 5.0, 200.0, 48.9)
        cc[0].caption("Escribe valores admisibles, no de rotura. De rotura, el eucalipto da cerca de 1080 en flexión y 76 en corte.")
    else:
        d.sigma_madera, d.tau_madera, d.sigma_c_madera, d.sigma_perp_madera = cq.admisibles(adm, est)
    d.metodo_poste = cc[0].selectbox("Flexión del poste", cq.METODOS, help="El libro lleva al poste el momento del sombrero. La tesis de Chalhuane "
                                     "lo carga con el empuje del hastial. Se usa el mayor, salvo que elijas otro.")
    d.k_hastial = cc[1].number_input("K del hastial (σh/σv)", 0.0, 3.0, round(min(mp.k_hastial(rmr, prof), 3.0), 2), 0.05,
                                     help="Propuesto con Sheorey, el RMR76 y la profundidad. En labores someras crece.")
    d.apoyo_encribado = cc[0].selectbox("Apoyo del encribado en el sombrero", cq.APOYOS,
                                        help="Topear sobre los postes casi elimina la flexión; al centro la duplica.")
    d.holgura_madera = cc[1].number_input("Espacio para topes y encostillado (m)", 0.0, 0.5, 0.05, 0.01)
    d.angulo_max = cc[0].number_input("Inclinación máxima del poste (°)", 0.0, 15.0, cq.ANG_MAX, 1.0,
                                       help="Chalhuane usa 4°; MARSA, 5° en 7' × 8' y 7° en 8' × 8'; INGEMMET, un diámetro por metro (cerca de 10°).")
    d.patilla = cc[1].number_input("Patilla bajo el piso (m)", 0.0, 0.6, 0.30, 0.05, help="Chalhuane usa 0.30 m, y 0.40 m del lado de la cuneta.")
    e = cc[0].selectbox("Unión de poste y sombrero", en.TIPOS + [SOLO_LIBRO],
                        help="El rebaje quita madera donde el corte es mayor. La app revisa la sección que queda y eso puede subir el diámetro. "
                             "La fórmula del libro no descuenta el rebaje.")
    d.ensamble = None if e == SOLO_LIBRO else e
    d.cojo = CAJAS[cc[1].selectbox("Postes", list(CAJAS), help="El cuadro cojo lleva un solo poste; el otro extremo del sombrero entra en la caja competente.")]
    d.solera = cc[0].toggle("Con solera", disabled=bool(d.cojo), help="Para piso débil o que se levanta. En el cuadro cojo no se calcula.") and not d.cojo
    return d


def armado(d):
    """Los datos de armado para `cuadros.completar` y `cuadros.disenar`."""
    return dict(apoyo=d.apoyo_encribado, patilla=d.patilla, espiga=.05 if d.ensamble else .04, solera=d.solera, cojo=d.cojo)


def union(c, r, tau, sperp, empuje):
    """Medidas para cortar la unión y comparación entre tipos."""
    if not r.ensamble:
        return
    e, D = r.ensamble, c.d * 100
    st.subheader("Unión de poste y sombrero")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(en.figura(e.tipo, D, c.angulo), width="stretch", key="union")
    c2.markdown("\n".join(f"- {k}: **{v}**" for k, v in en.medidas(e.tipo, D)))
    c2.caption("Medidas en cm. " + en.USO[e.tipo] + "." + (" La cabeza del poste se corta en cuña para seguir su inclinación." if c.angulo > .5 else ""))
    filas = []
    for t in en.TIPOS:
        k = en.revisar(t, D, r.v, tau, empuje, r.h)
        filas.append({"Unión": t, "Corte": f"{k.uso_corte:.0%}", "Aplastamiento": f"{k.perp:.0f} de {sperp:.0f}",
                      "Resalte contra el hastial": "no sujeta" if math.isinf(k.tope) else f"{k.tope:.0f} de {sperp:.0f}", "Para": en.USO[t]})
    st.dataframe(filas, hide_index=True, width="stretch")
    st.caption("Mismo diámetro y misma carga en las cinco. Aplastamiento y resalte en kg/cm², contra el admisible perpendicular a la fibra.")


def practica(c, pulg, esp):
    """Piezas a cortar, vida útil y costo por metro."""
    st.subheader("Madera, vida útil y costo")
    n = c.n_postes
    st.markdown(f'Por cuadro, Ø {pulg}": **{n} poste{"s" * (n > 1)} de {c.largos[0]:.2f} m** (con {"espigas" if c.solera else "patilla y espiga"}), '
                f'**1 sombrero de {c.largo_sombrero:.2f} m**' + (f' y **1 solera de {c.largo_solera:.2f} m**' if c.solera else '') + '.')
    if max(c.largos) > 3.05:
        st.warning(f"Hay una pieza de {max(c.largos):.2f} m y la madera se vende en 10 pies (3.05 m): pídela a medida.")
    cc = st.columns(3)
    cor = cc[0].selectbox("Madera", ["Sin corteza", "Con corteza"])
    amb = cc[1].selectbox("Ambiente", ["Húmedo", "Seco"])
    plazo = cc[2].number_input("La labor debe durar (meses)", 1, 240, 12)
    v = mp.VIDA[cor, amb]
    n = mp.reposiciones(v, plazo)
    cc = st.columns(3)
    pu = cc[0].number_input("Puntal de 3 m (S/)", 1.0, 1000.0, round(mp.precio_puntal(pulg), 0), 1.0)
    mano = cc[1].number_input("Mano de obra, herramientas y EPP (S/ por cuadro)", 0.0, 5000.0, mp.MANO, 5.0)
    tc = cc[2].number_input("Tipo de cambio (S/ por US$)", 1.0, 10.0, round(mp.TC, 2), 0.01)
    k = mp.costo(pulg, c.largos, esp, pu, mano, tc=tc)
    cc = st.columns(3)
    cc[0].metric("Costo por cuadro", f"US$ {k.cuadro:,.0f}")
    cc[1].metric("Costo por metro", f"US$ {k.metro:,.0f}")
    cc[2].metric("Vida útil de referencia", f"{v} meses")
    if n:
        st.warning(f"Para {plazo} meses hay que reponer el cuadro {n} {'vez' if n == 1 else 'veces'}: cerca de US$ {k.metro * (n + 1):,.0f} por metro en total.")
    st.caption("Vida útil: mina La Shole, Parcoy. Costos: minera Chalhuane, 2025, con encribado cada dos cuadros y enrejado en cada uno. "
               "Son de una sola mina cada uno: cámbialos por los tuyos. Sobre 9\" el precio del puntal es extrapolado.")


# ---------------------------------------------------------------- selector del tipo de galería, igual al de las mallas
def elegir(k, ancho=4.0, alto=4.0, indice=1):
    """Devuelve dict(tipo, ancho, alto, radio, techo). El alto puede cambiar en la herradura, que tiene proporciones fijas."""
    tipo = st.selectbox("Tipo de galería", GALLERY_TYPES, index=indice, key=k + "tipo")
    cc = st.columns(3)
    A = cc[0].number_input("Ancho (m)", 0.8, 20.0, ancho, 0.1, key=k + "ancho")
    H = cc[1].number_input("Alto (m)", 1.0, 20.0, alto, 0.1, key=k + "alto")
    r = t = None
    if tipo.startswith("Baúl"):
        r = cc[2].number_input("Radio del baúl (m)", 0.1, A / 2, min(1.25, A / 3), 0.05)
    if tipo.startswith("Trapezoidal"):
        t = cc[2].number_input("Ancho en el techo (m)", 0.3 * A, A, 0.8 * A, 0.05)
    s = build_section(tipo, A, H, r, t)
    if abs(s.height - H) > 0.01:
        st.caption(f"Con ese ancho, la herradura queda de {s.height:.2f} m de alto.")
    return dict(tipo=tipo, ancho=A, alto=s.height, radio=r, techo=t)


def de_malla(M):
    return dict(tipo=M.get("tipo") or GALLERY_TYPES[0], ancho=M["ancho"], alto=M["alto"], radio=M.get("radio"), techo=M.get("techo"))


def ampliar(s, ancho, alto):
    """La misma forma con las medidas excavadas (proyecto + sobrerotura)."""
    da, dh = ancho - s["ancho"], alto - s["alto"]
    r = s["radio"] + min(da / 2, dh) if s["radio"] and s["tipo"].startswith("Baúl") else s["radio"]
    t = s["techo"] + da if s["techo"] else None
    return dict(tipo=s["tipo"], ancho=ancho, alto=build_section(s["tipo"], ancho, alto, r, t).height, radio=r, techo=t)
