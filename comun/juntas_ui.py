"""Las familias del mapeo dentro del diseño de la malla de avance: propuesta, aprobación y comparación."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import estructuras as es
from comun import macizo as mz
from core import energy as en
from nucleo import dano, juntas
from superficie.graficos import FAMILIAS

ss = st.session_state


def disenar(res0, correr):
    """res0: malla sin juntas. Devuelve la malla con los factores aprobados, o res0 si no se han aprobado."""
    ss["_jt"] = None
    fam = es.familias()
    if not fam:
        return res0
    with st.sidebar.expander("Juntas del mapeo", expanded=bool(ss.get("fam_on"))):
        on = st.toggle("Diseñar la malla con las familias", value=False, key="fam_on",
                       help="Las familias se registran en «Discontinuidades y fallas».")
        Mx = st.number_input("Bloque máximo admisible (m)", 0.1, 3.0, 0.5, 0.05,
                             help="El mayor bloque que acepta tu equipo de limpieza o el echadero.")
        S0 = res0.p["Bp_prod"] * _sb(res0)
        p = juntas.proponer(fam, mz.datos()["rumbo"], S0, Mx)
        st.caption("Factores sobre el espaciamiento. La carga por taladro baja con ellos para no subir el consumo. Parten de la propuesta y puedes cambiarlos.")
        c = st.columns(2)
        f = {k: c[i % 2].number_input(n, 0.5, 1.0, float(p.factor[k]), 0.05) for i, (k, n) in enumerate(juntas.LADOS.items())}
        fa = c[1].number_input("Ayudas (burden)", 0.5, 1.0, float(p.f_ayudas), 0.05)
    ss["_jt"] = d = dict(p=p, f=f, fa=fa, on=on, base=res0, S0=S0, Mx=Mx, cambia=min([*f.values(), fa]) < 1)
    if not d["cambia"]:
        d["con"] = res0
        return res0
    k = dict(f_lado=f | {"ayudas": fa ** 2})                      # cada ayuda rompe fa² del volumen: se mantiene el kg/m³
    if fa < 1:
        k["B_prod_override"] = res0.p["Bp_prod"] * fa
        k["SB_prod"] = _sb(res0)
    con = correr(**k)
    con.p["f_lado"] = f
    d["con"], d["k"] = con, k
    if on:
        con.warnings += [a for a in p.avisos if a not in con.warnings]
        return con
    return res0


def _sb(res):
    return res.frag["S"] / res.frag["B"]


def _aplicar():
    ss.fam_on = True


def anuncio(res):
    d = ss.get("_jt")
    if d is None:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.info("Esta malla no toma en cuenta las juntas. Registra tu mapeo tipo Dips y la malla las usará.")
        c2.page_link(ss._pags["disc"], label="Mapear juntas", icon=":material/layers:")
        return
    ej = " Ojo: son las familias de ejemplo, no las tuyas." if ss.get("fam_ejemplo") else ""
    if d["on"]:
        (st.warning if ej else st.success)("Malla diseñada con las familias de juntas." + ej)
    elif d["cambia"]:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.info("Tus familias de juntas piden cambios en la malla. Compara el efecto en «Juntas en la malla» y decide." + ej)
        c2.button("Aplicar a la malla", on_click=_aplicar, width="stretch")


def indices_lilly():
    """Posición inicial de JPS y JPA en sus listas cuando la malla usa las familias."""
    d = ss.get("_jt")
    if not d or not d["on"]:
        return 1, 1
    a, b = juntas.lilly(es.familias(), mz.datos()["rumbo"], d["Mx"])
    return {10: 0, 20: 1, 50: 2}.get(a, 1), {20: 0, 30: 1, 40: 2}.get(b, 1)


def _frente(res, T, titulo):
    ol = np.array(res.view2d["outline"])
    f = go.Figure()
    f.add_trace(go.Scatter(x=ol[:, 0], y=ol[:, 1], mode="lines", fill="toself", fillcolor="#f3eee8", line=dict(color="#333", width=2.5), hoverinfo="skip",
                           showlegend=False))
    for i, (n, L) in enumerate(T):
        x, y = [], []
        for s in L:
            x += [s[0][0], s[-1][0], None]
            y += [s[0][1], s[-1][1], None]
        if x:
            f.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=FAMILIAS[i % len(FAMILIAS)], width=1.2), opacity=.55, name=f"Familia {n}", hoverinfo="skip"))
    H = res.holes
    for g, col, z in (("Cuele", "#d62728", H.cuele.astype(bool)), ("Ayudas", "#1f77b4", H.zona.str.startswith("Ayuda")),
                      ("Contorno", "#111", H.zona.isin(["Corona", "Hastiales"])), ("Arrastre", "#7f7f00", H.zona.isin(["Arrastre", "Cuneta"]))):
        q = H[z]
        if len(q):
            f.add_trace(go.Scatter(x=q.x, y=q.y, mode="markers", marker=dict(size=9, color=col, line=dict(color="white", width=1)), name=g, text=q.id,
                                   customdata=q.kg, hovertemplate="T%{text}: %{customdata:.2f} kg<extra></extra>"))
    f.update_xaxes(title="x (m)", constrain="domain")
    f.update_yaxes(scaleanchor="x")
    f.update_layout(title=titulo, height=430, plot_bgcolor="white", margin=dict(l=5, r=5, t=40, b=5), legend=dict(orientation="h", y=-.16))
    return f


def _filas(res, rock, emap, e0):
    H, S, m = res.holes, res.summary, mz.datos()

    def esp(z, lado=0):
        q = H[(H.zona == z) & (H.x * lado >= 0)] if lado else H[H.zona == z]
        return float(q.S.mean()) if len(q) else np.nan
    y = float((H.Lt.median() + H.L.median()) / 2)
    pf = dano.perfil(res.view2d["outline"], en.segments(None, emap, e0, H), y, [m["f_dano"] * rock.ppv_crit], m["hp_k"], m["hp_a"], paso=.05)
    d = dano.resumen(pf, 0)
    return {"Taladros cargados": (len(H), 0), "Espaciamiento en corona (m)": (esp("Corona"), 2), "Espaciamiento en hastial izquierdo (m)": (esp("Hastiales", -1), 2),
            "Espaciamiento en hastial derecho (m)": (esp("Hastiales", 1), 2), "Burden de ayudas (m)": (res.p["Bp_prod"], 2),
            "Explosivo (kg)": (S["Explosivo total (kg)"], 1), "Factor de carga (kg/m³)": (S["Factor de carga (kg/m³)"], 2),
            "Perforación (m)": (S["Perforación total (m)"], 1), "Costo (US$/m)": (S.get("Costo por metro de avance (US$/m)", np.nan), 1),
            "Daño en el techo (m)": (d["Techo"], 2), "Daño en hastial izquierdo (m)": (d["Hastial izquierdo"], 2), "Daño en hastial derecho (m)": (d["Hastial derecho"], 2)}


def pestana(res, rock, emap, e0):
    d = ss.get("_jt")
    if d is None:
        st.info("Todavía no hay familias. Pega tu mapeo (buzamiento, dirección y, si lo tienes, espaciamiento) en «Discontinuidades y fallas».")
        st.page_link(ss._pags["disc"], label="Mapear juntas", icon=":material/add_circle:")
        return
    p = d["p"]
    if ss.get("fam_ejemplo"):
        st.warning("Estas familias salen de los datos de ejemplo. Carga tu mapeo antes de decidir.")
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    mz.campo(c1, "rumbo", suf="_j")
    c2.page_link(ss._pags["disc"], label="Editar el mapeo", icon=":material/layers:")
    st.markdown("**Qué encuentra cada familia en el frente**")
    st.dataframe(pd.DataFrame([{"Familia": a["nombre"], "Con la corona (°)": None if a["corona"] is None else round(a["corona"]),
                                "Con los hastiales (°)": None if a["izq"] is None else round(a["izq"]),
                                "Espaciamiento (m)": a["s"], "Separación en el frente (m)": None if not a["traza"] else round(a["traza"], 2),
                                "Nota": "casi paralela al frente" if a["paralela"] else ""} for a in p.familias]), hide_index=True, width="stretch")
    for a in p.avisos:
        st.warning(a)
    st.markdown("**Propuesta y por qué**")
    F = [{"Zona": n, "Factor propuesto": p.factor[k], "En uso": d["f"][k],
          "Motivo": "ninguna familia deja traza" if p.angulo[k][0] is None else f"la peor es {p.angulo[k][1]}, a {p.angulo[k][0]:.0f}° del contorno"} for k, n in juntas.LADOS.items()]
    if p.Js is None:
        mot = "falta el espaciamiento de las juntas"
    elif p.f_ayudas < 1:
        mot = f"juntas cada {p.Js:.2f} m: más grandes que el bloque admisible ({d['Mx']:.2f} m) y más juntas que los taladros ({d['S0']:.2f} m)"
    elif p.Js < d["Mx"]:
        mot = f"juntas cada {p.Js:.2f} m: los bloques naturales ya son menores que el admisible"
    else:
        mot = f"juntas cada {p.Js:.2f} m, más separadas que los taladros: la malla ya corta cada bloque"
    F.append({"Zona": "Ayudas", "Factor propuesto": p.f_ayudas, "En uso": d["fa"], "Motivo": mot})
    st.dataframe(pd.DataFrame(F), hide_index=True, width="stretch")
    if not d["cambia"]:
        st.success("Con estas familias la malla no necesita cambios.")
    else:
        a, b = d["base"], d["con"]
        A = juntas.trazas(a.view2d["outline"], p.familias)
        c1, c2 = st.columns(2)
        c1.plotly_chart(_frente(a, A, "Sin juntas"), width="stretch", key="jt_a")
        c2.plotly_chart(_frente(b, A, "Con juntas"), width="stretch", key="jt_b")
        x, y = _filas(a, rock, emap, e0), _filas(b, rock, emap, e0)
        st.dataframe(pd.DataFrame([{"Dato": k, "Sin juntas": f"{v:.{n}f}" if v == v else "—", "Con juntas": f"{y[k][0]:.{n}f}" if y[k][0] == y[k][0] else "—",
                                    "Cambio": f"{y[k][0] - v:+.{n}f}" if v == v and y[k][0] == y[k][0] else "—"} for k, (v, n) in x.items()]), hide_index=True, width="stretch")
        st.caption("Comparación antes de los ajustes por fallas, que se aplican después." + (" Las familias sin espaciamiento se dibujan cada 0,6 m." if any(not q["s"] for q in p.familias) else ""))
        if d["on"]:
            st.success("La malla ya usa estos factores. Para volver atrás, desactiva «Diseñar la malla con las familias» en la barra lateral.")
        else:
            st.button("Aplicar a la malla", on_click=_aplicar, type="primary", key="jt_ap")
    st.caption("El ángulo sale de Worsey (1981): la sobrerotura crece cuando la junta se acerca a la línea del contorno, y mucho por debajo de 20°. Esa tesis es de precorte en "
               "taludes y no da factores: 0.90, 0.80 y 0.70 (menos de 60°, 45° y 20°) son una propuesta mía que debes ajustar con tus disparos. Singh (2000) confirma los umbrales (perjudica por debajo de 60° y con menos de 15° el contorno controlado casi no mejora), pero tampoco publica factores. El RMR y el RQD ya entran en la "
               "constante de roca, así que la cantidad de juntas no se cuenta dos veces.")
