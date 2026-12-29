"""Dilución por voladura en los métodos de producción: cuánta caja rompe la fila de borde, qué la controla y cómo calibrarla con el CMS."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import macizo, memoria
from core import domains as dm

CLASE = ((.5, "solo daño por voladura"), (1, "desprendimiento menor"), (2, "desprendimiento moderado"), (1e9, "desprendimiento severo o colapso posible"))
COL = ["Caja", "Carga lineal (kg/m)", "Longitud de carga (m)", "Distancia al contacto (m)", "ELOS medido (m)"]


# Kidd Creek (Liu y otros, 1998): taladro de 114 mm, 11.8 kg/m, ajuste con geófonos a pocos metros. K50 = media; K95 = 95 % de confianza
KIDD = (("Suecia, roca dura (libro)", 700., .70), ("Kidd Creek, media", 252., .574), ("Kidd Creek, 95 % de confianza", 488., .574))
OBS = [("Dugald River (Australia), 37 tajeos", "0.44", "7.1 % en caja techo", "Emulsión convencional"),
       ("Dugald River, 5 tajeos", "0.33", "4.7 % en caja techo", "Emulsión de baja energía (RBS 50 a 70) junto a la caja techo, misma malla"),
       ("Kidd Creek (Canadá), 114 mm", "≈ 0.6 desde el taladro", "–", "Alcance calculado de la rotura inmediata, a 4 veces la PPV crítica"),
       ("Geco (Canadá), 6 tajeos", "–", "2 a 15 % de sobrerotura", "No se relacionó con la carga por retardo")]
# Henning y Mitri (2007): sobrerotura posible en la caja techo por pérdida de confinamiento (contorno σ3 = 0)
SECUENCIA = {"Primario aislado": .51, "Primario sobre un tajeo relleno": .67, "Primario sobre dos tajeos rellenos": .69, "Secundario, relleno a un lado": 1.18, "Secundario, relleno a ambos lados": 2.11}


def _con(b, K, a):
    c = dict(b, K=K, alpha=a)
    e = dm.elos_con(c)
    return e, 100 * float(dm.dilucion(c, e)[1])


def _publicados(b, J, D):
    st.subheader("Contraste con minas medidas", anchor=False)
    st.markdown("K y α deciden el resultado más que cualquier otro dato. Este es tu diseño con la atenuación de cada sitio:")
    f = []
    for n, K, a in (("En uso ahora", b["K"], b["alpha"]), *KIDD):
        e, x = _con(b, K, a)
        f.append({"Atenuación": n, "K": K, "α": a, **{f"ELOS {b['P'][j]['name'].lower()} (m)": round(e[j], 2) for j in J}, "Dilución total (%)": round(x, 1)})
    st.dataframe(f, hide_index=True, width="stretch")
    st.caption("Prueba de la fórmula: con los datos de Kidd Creek da 0.55 m de rotura inmediata y el paper reporta unos 0.6 m; con K y α suecos daría 1.8 m. "
               "Allí se vieron grietas nuevas desde 1050 a 1350 mm/s, daño en roca foliada desde 650 a 900 y apertura de grietas existentes desde 420. "
               "K, α y la PPV crítica van juntas: si cambias solo K y α, un ELOS de 0 no prueba que la caja quede sana. Mira también el mineral pegado, que sube.")

    def poner():
        macizo.poner(hp_k=488., hp_a=.574)
    st.button("Usar K y α de Kidd Creek (95 %) en toda la app", on_click=poner, key="w_dl_kidd",
              help="También cambian la zona dañada del frente y las vibraciones. Solo tiene sentido si tu roca se parece; lo correcto es medir en tu mina.")
    st.dataframe([dict(zip(("Mina", "ELOS (m)", "Dilución", "Nota"), o)) for o in OBS], hide_index=True, width="stretch")
    st.caption(f"Tu cálculo: {100 * D:.1f} %. Dugald River mide la dilución de la caja techo sobre el volumen diseñado; compáralo con el ELOS de tu caja techo antes que con el porcentaje.")

    st.subheader("Lo que la voladura no explica", anchor=False)
    st.markdown("En 1067 tajeos de Australia Occidental, las variables de voladura pesaron cerca de **36 %** en la sobrerotura. La calidad de la roca y los esfuerzos pesaron 39 %, y la forma y el tamaño del tajeo, 26 %.")
    c = st.columns(3)
    q = c[0].selectbox("Lugar del tajeo en la secuencia", list(SECUENCIA), key="dl_sec")
    H = c[1].number_input("Altura de la caja expuesta (m)", 3., 150., 30., 1., key="dl_H")
    x = c[2].number_input("Falla: distancia a la caja (m; 0 = la corta)", 0., 200., 50., 1., key="dl_fal", help="Deja un valor grande si no hay fallas cerca.")
    e = max((b["P"][j]["elos"] for j in J if b["P"][j]["diluye"]), default=0.)
    st.write(f"Rotura por voladura en tu diseño: hasta **{e:.2f} m**. Desprendimiento posible por pérdida de confinamiento: **{SECUENCIA[q]:.2f} m** en el modelo de referencia "
             "(caja de 30 m de alto, 20 m de largo y 80° de buzamiento, GSI 65). Es un tope que supone roca sin resistencia a la tracción, así que no los sumes sin más.")
    if x == 0:
        st.error("Una falla que corta la caja es el peor caso, sobre todo si sale en la parte baja del tajeo y forma de 20 a 45° con la caja. En dos tajeos estudiados el modelo dio cerca del doble de desprendimiento, de unos 2.5 a 5 m.")
    elif x < .08 * H:
        st.warning(f"Falla a menos de {.08 * H:.1f} m: en el modelo suma poco, porque esa roca ya se soltaría sin ella. Revísala en sección: si llega a cortar la caja, es el peor caso.")
    elif x < .2 * H:
        st.error(f"Falla entre 0.08 y 0.2 veces la altura ({.08 * H:.1f} a {.2 * H:.1f} m): es la distancia que más desprendimiento añade cuando no corta la caja.")
    elif x < .3 * H:
        st.warning(f"Falla entre 0.2 y 0.3 veces la altura ({.2 * H:.1f} a {.3 * H:.1f} m): su efecto ya baja, pero todavía puede aumentar el desprendimiento.")
    st.caption("Fuentes: Liu y otros (1998), Evans y otros (Dugald River, OneMine), Germain y Hadjigeorgiou (1997), Jang y otros (2015 y 2016), Henning y Mitri (2007) y Suorineni y otros (1999). "
               "Germain y Hadjigeorgiou advierten que comparar la PPV calculada con el CMS dio resultados poco concluyentes en dos minas: por eso hace falta calibrar.")


def clase(e):
    return next(t for u, t in CLASE if e < u)


def _barra(f, alto):
    f.update_layout(height=alto, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12), hoverlabel=dict(namelength=-1))
    st.plotly_chart(f, width="stretch")


def pestana(res):
    d = res.p.get("domains")
    if not d or not d.get("base") or not any(len(p["h"]) for p in d["base"]["P"]):
        st.info("Este método no tiene cajas que evaluar, o la evaluación está apagada. Actívala en la barra lateral, en «Sobrerotura y dilución por dominios». "
                "Está disponible para taladros largos, VCR, cámaras y pilares, y corte y relleno.")
        return
    b = d["base"]
    J = [j for j, p in enumerate(b["P"]) if len(p["h"])]
    st.caption("Estima la caja que rompe la fila de taladros junto al contacto con Holmberg–Persson: la rotura llega hasta donde la PPV baja a "
               f"{b['n']:g} veces la velocidad crítica de esa roca. No incluye el desprendimiento posterior por esfuerzos, gravedad o tiempo abierto.")
    if not macizo.datos()["cajas"]:
        st.warning("Las cajas usan la misma roca del mineral. Si las tuyas son distintas, regístralas en «Macizo rocoso»: una caja más débil se rompe más lejos y la dilución sube.")
    tw, D, D2 = dm.dilucion(b, [p["elos"] for p in b["P"]])
    plan = b["t_plan"] / (b["t_ore"] + b["t_plan"]) if b["t_plan"] else 0.0
    c = st.columns(4)
    c[0].metric("Dilución total", f"{100 * D:.1f} %", help="Estéril / (mineral + estéril).")
    c[1].metric("Solo por voladura", f"{100 * (tw - b['t_plan']) / (b['t_ore'] + tw):.1f} %")
    c[2].metric("Planeada", f"{100 * plan:.1f} %", help="Por abrir el tajeo más ancho que la veta.")
    c[3].metric("Estéril / mineral", f"{100 * D2:.1f} %", help="Otra definición usual. Di siempre cuál usas: con 30 % en esta, la primera da 23 %.")
    if d.get("grade_dil") is not None and d.get("grade"):
        st.write(f"La ley baja de {d['grade']:.2f} a **{d['grade_dil']:.2f} {d['unit']}**.")
    peg = dm.pegado(b)
    st.dataframe([{"Contacto": b["P"][j]["name"], "Taladros de borde": len(b["P"][j]["h"]), "Distancia media (m)": round(float(b["P"][j]["h"][:, 2].mean()), 2), "ELOS (m)": round(b["P"][j]["elos"], 2),
                   "Lectura": clase(b["P"][j]["elos"]) if b["P"][j]["diluye"] else "no diluye", "Estéril (t/m)": round(b["P"][j]["elos"] * b["P"][j]["Lw"] * b["P"][j]["rho"], 1) if b["P"][j]["diluye"] else 0.0,
                   "Mineral pegado (m)": round(peg[j], 2)} for j in J], hide_index=True, width="stretch")
    st.caption("ELOS: sobrerotura promedio de la pared. La lectura sigue los rangos de Clark y Pakalnis (1997). Mineral pegado: lo que faltaría romper para llegar al contacto; es pérdida de mineral, no dilución.")

    _publicados(b, J, D)

    st.subheader("Rango probable", anchor=False)
    c = st.columns([1, 2], vertical_alignment="bottom")
    fac = c[0].number_input("Error típico de la PPV (factor)", 1.0, 4.0, 2.0, 0.1, key="dl_fac", help="2 si usas K y α de libro. Cerca de 1.3 si los calibraste con geófonos cerca de los taladros. Son valores orientativos.")
    E, X = dm.simular(b, fac)
    q = 100 * np.percentile(X, [10, 50, 90])
    c[1].markdown(f"Con ese error y la desviación al azar, 8 de cada 10 tajeos quedarían entre **{q[0]:.1f} y {q[2]:.1f} %**, con mediana de {q[1]:.1f} %."
                  + (" El rango es muy ancho: sin calibrar K y α, úsalo para comparar diseños, no para comprometer una ley." if q[2] - q[0] > 15 else ""))
    f = go.Figure(go.Histogram(x=100 * X, nbinsx=40, marker_color="#8a9a5b", hovertemplate="%{x} %: %{y} casos<extra></extra>"))
    f.add_vline(x=100 * D, line=dict(color="#c8553d", width=2), annotation_text="cálculo de arriba")
    f.update_xaxes(title="Dilución total (%)")
    f.update_yaxes(title="Casos")
    _barra(f, 260)
    st.caption("El cálculo de arriba supone que todos los taladros se desvían hacia la caja: es el lado seguro. Aquí cada uno se desvía al azar.")

    st.subheader("Qué la controla", anchor=False)
    casos = [("Vibración × 1.5", dict(ppv=1.5)), ("Sin error de perforación", dict(desv=0)), ("Fila de borde 0.3 m más lejos", dict(dist=.3)), ("Carga de borde × 0.7", dict(carga=.7)), ("Carga de borde × 0.5", dict(carga=.5))]
    y = [100 * float(dm.dilucion(b, dm.elos_con(b, **k))[1]) - 100 * D for _, k in casos]
    f = go.Figure(go.Bar(y=[n for n, _ in casos], x=y, orientation="h", marker_color=["#c8553d" if v > 0 else "#2f7a2b" for v in y], text=[f"{v:+.1f}" for v in y], textposition="outside", cliponaxis=False, hoverinfo="skip"))
    f.update_xaxes(title="Cambio en la dilución (puntos porcentuales)", range=[min(y + [0]) * 1.25 - .5, max(y + [0]) * 1.25 + .5])
    f.update_yaxes(autorange="reversed")
    _barra(f, 250)

    st.subheader("Distancia de la fila de borde al contacto", anchor=False)
    JC = [j for j in J if b["P"][j]["caja"]] or J
    c = st.columns(2)
    j = c[0].selectbox("Contacto", JC, format_func=lambda i: b["P"][i]["name"], key="dl_cont")
    meta = c[1].number_input("ELOS que aceptas (m)", 0.0, 2.0, 0.3, 0.05, key="dl_meta")
    p = b["P"][j]
    h, xs = p["h"], np.linspace(0, 3, 121)
    qm, Lm, er, dh = np.median(h[:, 0]), np.median(h[:, 1]), float(np.mean(h[:, 3] + h[:, 4])), float(h[:, 2].mean())
    f = go.Figure()
    for k, col in ((1., "#c8553d"), (.75, "#d9a036"), (.5, "#2f7a2b")):
        R = float(dm.radio(qm * k, Lm, b["n"] * p["ppv"], b["K"], b["alpha"]))
        f.add_scatter(x=xs, y=np.maximum(0, R + er - xs), mode="lines", line=dict(color=col, width=3), name=f"{qm * k:.1f} kg/m" + (" (diseño)" if k == 1 else ""), hovertemplate="a %{x:.2f} m: ELOS %{y:.2f} m<extra></extra>")
    f.add_hline(y=meta, line=dict(color="#777", dash="dot"), annotation_text="ELOS aceptado")
    f.add_vline(x=dh, line=dict(color="#1f6fb2", dash="dash"), annotation_text="diseño")
    f.update_xaxes(title="Distancia de la fila de borde al contacto (m)")
    f.update_yaxes(title="ELOS (m)", rangemode="tozero")
    _barra(f, 330)
    T = []
    for k in (1., .75, .5, .35):
        a, z = dm.ventana(b, j, meta, k)
        T.append({"Carga lineal (kg/m)": round(qm * k, 2), "Distancia mínima (m)": round(a, 2), "Distancia máxima (m)": round(z, 2), "": f"✅ entre {a:.2f} y {z:.2f} m" if z >= a else "❌ rompe la caja antes de limpiar el mineral"})
    st.dataframe(T, hide_index=True, width="stretch")
    st.caption("Mínima: respeta el ELOS aceptado. Máxima: el mineral todavía se rompe hasta el contacto. Si la caja es más débil que el mineral puede no haber distancia que cumpla las dos: baja el diámetro, acepta más ELOS o sostén la caja. "
               "La carga reducida se aplica en la barra lateral, en «Taladros de borde». En abanicos la curva es aproximada, porque cada taladro llega al contacto con otro ángulo.")

    with st.expander("Calibrar con tajeos medidos (CMS)"):
        st.markdown("Escribe una fila por pared medida. La app despeja el umbral de rotura que explica cada ELOS.")
        cajas = [b["P"][i]["name"] for i in JC]
        t = memoria.tabla("dl_cms", lambda: pd.DataFrame({k: pd.Series(dtype=object if k == COL[0] else float) for k in COL}), cajas, num_rows="dynamic", hide_index=True, width="stretch",
                          column_config={COL[0]: st.column_config.SelectboxColumn(options=cajas), **{k: st.column_config.NumberColumn(min_value=0.0) for k in COL[1:]}}).dropna()
        ok = t[(t[COL[1]] > 0) & (t[COL[2]] > 0) & (t[COL[3]] + t[COL[4]] > .05) & (t[COL[4]] > 0)]
        ppv = {p["name"]: p["ppv"] for p in b["P"]}
        ns = [dm.calibrar([tuple(r[1:])], ppv[r[0]], b["K"], b["alpha"])[0] for r in ok.itertuples(index=False)]
        util = [n for n, e in zip(ns, ok[COL[4]]) if e < .5]
        if len(ok):
            st.dataframe([{"Caja": a, "ELOS medido (m)": e, "n × VPP crítica": round(n, 1), "Se usa": "Sí" if e < .5 else "No: pasa de 0.5 m, la pared pudo soltarse sola"} for a, e, n in zip(ok[COL[0]], ok[COL[4]], ns)], hide_index=True, width="stretch")
        if len(util) >= 3:
            n = float(np.clip(round(2 * np.median(util)) / 2, 1, 8))
            st.write(f"Mediana de {len(util)} paredes: **{np.median(util):.1f}**, entre {min(util):.1f} y {max(util):.1f}. Hoy usas {b['n']:g}.")

            def poner():
                st.session_state["dm_n"] = n
            st.button(f"Usar {n:g} como umbral", on_click=poner, key="w_dl_n")
        else:
            st.caption("Hacen falta al menos tres paredes con ELOS mayor que 0 y menor que 0.5 m. Por encima, el CMS mezcla la voladura con el desprendimiento de la pared.")
    st.caption("Es una estimación sin calibrar con tu mina. La estabilidad de la caja se revisa aparte, en «Tajeo y labores (3D)» y «Mathews (tajeos)»: si la pared es inestable, la dilución real será mayor aunque la voladura sea buena.")
