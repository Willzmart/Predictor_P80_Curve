import math

import pandas as pd
import streamlit as st

from calculos import FIRMA
from calculos import altos_esfuerzos as ae
from calculos import dibujo3d
from comun.macizo import actual, fijo, o_ejemplo
from vistas.dibujo import ver
from vistas.dibujo import metric_row, veredicto


def render():
    st.title("Altos esfuerzos y estallido de rocas")
    st.page_link(st.session_state._pags["dinamico"], label="Para diseñar el soporte sin registros sísmicos: Sostenimiento dinámico", icon=":material/electric_bolt:")
    t1, t2 = st.tabs(["Demanda de energía", "Energía de deformación"])

    with t1:
        st.caption("Energía cinética del bloque eyectado (ec. 57-60) y sistema de sostenimiento "
                   "que la absorbe con FS de energía ≥ 2 (ec. 61).")
        cc = st.columns(3)
        ml = cc[0].number_input("Magnitud ML (Richter)", -2.0, 6.0, 2.9, 0.1)
        r = cc[1].number_input("Distancia foco–zona R (m)", 1.0, 1000.0, 15.0, 1.0)
        m = cc[2].number_input("Masa eyectada (kg)", 10.0, 100000.0, 6000.0, 100.0)
        cc = st.columns(3)
        di = cc[0].number_input("Distancia de eyección di (m)", 0.0, 10.0, 1.2, 0.1)
        ubic = cc[1].selectbox("Ubicación del bloque", list(ae.Q_UBICACION), index=1)
        fs = cc[2].number_input("FS de energía", 1.0, 5.0, 2.0, 0.1)
        cc = st.columns(3)
        area = cc[2].number_input("Área que cubre el bloque (m²)", 0.1, 100.0, 1.0, 0.1, help="Superficie de la pared de donde sale la masa. El ejemplo del libro equivale a 1 m².")
        ci = cc[0].slider("Ci (0.2 a 0.4)", 0.2, 0.4, 0.4, 0.01)
        phi = cc[1].slider("φ (0.53 a 1.14)", 0.53, 1.14, 0.53, 0.01)
        e = ae.estallido(ml, r, m, di, ae.Q_UBICACION[ubic], ci, phi, fs, area)
        metric_row([("R0 (m)", f"{e.r0:.2f}"), ("PPV (m/s)", f"{e.ppv:.2f}"),
                    ("Ekt (kJ/m²)", f"{e.ekt:.1f}"), ("Demanda FS·Ekt (kJ/m²)", f"{e.demanda:.1f}")])
        st.info(f"Intensidad del daño (Cuadro N°26): **{e.intensidad}**")
        esp = m / 1000 / actual()["gamma"] / area
        st.caption(f"Con esa área, la masa equivale a una capa de {esp:.2f} m de roca.")
        if e.ekt <= 0:
            st.info(f"La energía cinética no alcanza para levantar el bloque {di:.1f} m desde el piso: a esa distancia no hay demanda.")
        if e.eg:
            st.caption(f"Componente cinética {e.ek:.1f} kJ + gravitatoria {e.eg:.1f} kJ.")

        M = st.session_state.get("malla") or dict(ancho=4.0, alto=4.0)
        ver(dibujo3d.eyeccion(m, di, r, actual()["gamma"], M["ancho"], M["alto"], ubic), "v3_eyec",
            f"Labor de {M['ancho']:.1f} × {M['alto']:.1f} m. El bloque se dibuja como un cubo de esa masa.")
        st.subheader("Sistema de sostenimiento")
        elegidos = st.multiselect("Elementos que trabajan juntos", list(ae.ELEMENTOS_ENERGIA),
                                  default=["Shotcrete con malla reforzada", "Yielding Super Swellex"])
        energias = {}
        for el in elegidos:
            lo, hi = ae.ELEMENTOS_ENERGIA[el]
            energias[el] = st.slider(f"{el} (kJ/m²)", float(lo), float(hi), (lo + hi) / 2, 0.5) if hi > lo else float(lo)
        cap = ae.capacidad_sistema(energias)
        metric_row([("Capacidad del sistema (kJ/m²)", f"{cap:.1f}"), ("FS de energía", f"{cap / e.ekt:.2f}" if e.ekt else "—")])
        veredicto(cap >= e.demanda, "El sistema absorbe la demanda" if cap >= e.demanda and e.ekt > 0 else "Sin demanda de energía en este caso" if e.ekt <= 0
                  else f"Faltan {e.demanda - cap:.1f} kJ/m²: agregar elementos dúctiles")
        st.dataframe(pd.DataFrame([{"Elemento": k, "Energía (kJ/m²)": f"{v[0]}–{v[1]}" if v[1] > v[0] else f"{v[0]}"}
                                   for k, v in ae.ELEMENTOS_ENERGIA.items()]), hide_index=True, width="stretch")
        st.caption("Energías de los Cuadros N°27 y 28 (rangos de referencia).")

    with t2:
        cc = st.columns(3)
        s1 = cc[0].number_input("σ1 (MPa)", 0.0, 300.0, 60.0)
        s2 = cc[1].number_input("σ2 (MPa)", 0.0, 300.0, 30.0)
        s3 = cc[2].number_input("σ3 (MPa)", 0.0, 300.0, 20.0)
        cc = st.columns(2)
        er = cc[0].number_input("Módulo de elasticidad (GPa)", 1.0, 150.0, o_ejemplo("e", 50.0), disabled=fijo())
        nu = cc[1].number_input("Poisson ν", 0.05, 0.49, o_ejemplo("nu", 0.25), 0.01, disabled=fijo())
        edr = ae.energia_deformacion(s1, s2, s3, er * 1000, nu)
        st.metric("Energía de deformación (kJ/m³)", f"{edr * 1000:.1f}")
        st.caption("Ec. 56 en su forma elástica 1/(2E); el libro imprime 1/E.")


# ================================================================ sostenimiento dinámico
NADA = "Ninguno"
FTE = ("Fuentes: Kaiser y Malovichko (2022), Kaiser y Moss (2022), Cai y Kaiser (2018 y 2022), Kaiser y Cai (2012) y Morissette y Hadjigeorgiou (2019). "
       "Las capacidades del libro de 2018 vienen de un borrador y son para prefactibilidad.")


def _fs(x):
    return "sin demanda" if x == float("inf") else f"{x:.2f}"


def _grafico(zonas, ts, s):
    import numpy as np
    import plotly.graph_objects as go
    f = go.Figure()
    d = np.linspace(0, max([ae.MPDL] + [t.fin for t in ts]) * 1.02, 300)
    f.add_scatter(x=d * 1000, y=[ae.remanente([t for t in ts if t.di <= max(x, zonas[0][1].d0) + 1e-9], s, x) for x in d], mode="lines", name="Le queda al sistema",
                  line=dict(color="#c0392b", width=3))
    for (z, D, _, v), col in zip(zonas, ("#1f6fb2", "#e08e0b")):
        if D.e <= 0:
            continue
        P = [D.ruta(u) for u in np.linspace(0, 1, 30)]
        f.add_scatter(x=[p[0] * 1000 for p in P], y=[p[1] for p in P], mode="lines", name=f"Demanda en {z.lower()}", line=dict(color=col, width=3))
        f.add_scatter(x=[P[-1][0] * 1000], y=[P[-1][1]], mode="markers", marker=dict(color=col, size=11), showlegend=False, hovertemplate="%{x:.0f} mm · %{y:.1f} kJ/m²<extra></extra>")
        if 1 < v.fsd < 20:
            Q = [D.ruta(u) for u in np.linspace(1, v.fsd, 30)]
            f.add_scatter(x=[p[0] * 1000 for p in Q], y=[p[1] for p in Q], mode="lines", name=f"Hasta la falla, {z.lower()}", line=dict(color=col, width=2, dash="dot"))
    f.update_xaxes(title="Desplazamiento en la cabeza del perno (mm)", rangemode="tozero")
    f.update_yaxes(title="Energía (kJ/m²)", rangemode="tozero")
    f.update_layout(height=400, plot_bgcolor="white", margin=dict(l=5, r=5, t=10, b=5), legend=dict(orientation="h", y=-.22))
    return f


def _vista3d(sec, zonas, esp, largo, desde):
    """La labor con sus pernos, la roca ya fracturada y el volumen que estalla en cada zona."""
    import numpy as np

    from calculos.dibujo import Sostenimiento, _punto_en_perimetro
    from nucleo import escena as E
    s, L = Sostenimiento(sec["ancho"], sec["alto"], tipo=sec.get("tipo"), radio=sec.get("radio"), techo=sec.get("techo"), pernos_long=largo, pernos_esp=esp, pernos_desde_piso=desde), 5.0
    f = dibujo3d.labor(s, L)
    U = [(u, _punto_en_perimetro(s, u, 0.02)) for u in np.linspace(-12, 12, 481)]
    for z, D, dv in zonas:
        for lado in ((0,) if z == "Techo" else (-1, 1)):
            q = [p for u, p in U if p and ((abs(p[1][1]) > .5) if lado == 0 else (abs(p[1][1]) <= .5 and p[1][0] * lado > 0))]
            if len(q) < 2 or D.prof <= 0:
                continue
            capa = lambda d, y: [(p[0] + n[0] * d, y, p[1] + n[1] * d) for p, n in q]
            for a, b, col, nom in ((0, dv[0], "#e8b071", "Roca ya fracturada"), (dv[0], dv[0] + dv[1], "#c0392b", "Volumen que estalla")):
                if b <= a:
                    continue
                nom = nom if not any(t.name == nom for t in f.data) else None
                E.franja(f, capa(b, 0), capa(b, L), col, .30, nom)
                for y in (0, L):
                    E.franja(f, capa(a, y), capa(b, y), col, .55)
    return f


def dinamico():
    from comun import macizo
    from vistas.dibujo import ver
    ss = st.session_state
    st.title("Sostenimiento dinámico")
    st.caption("Para labores con riesgo de estallido. No pide registros sísmicos: estima lo que se mueve la roca al romperse y revisa si al soporte le queda capacidad para aguantarlo.")
    m, M = macizo.actual(), ss.get("malla") or {}
    with st.expander("1 · Labor y esfuerzos", expanded=True):
        labor = st.selectbox("Tipo de labor", list(ae.LABORES))
        macizo.elegir_donde(st, "_din")
        m = macizo.actual()
        vert, corona, pilar = labor.startswith("Chimenea"), labor.startswith("Corona"), labor.startswith("Pared de pilar")
        angosta, cruce = "angosta" in labor, labor.startswith("Intersección")
        c = st.columns(3)
        usa = bool(M) and not (vert or corona or pilar or cruce)
        ancho = c[0].number_input("Lado o diámetro (m)" if vert else "Luz de la intersección (m)" if cruce else "Ancho (m)", .8, 30., float(M["ancho"]) if usa else 1.2 if angosta else 6. if cruce else 2. if vert else 4., .1,
                                  help="Diámetro del mayor círculo que cabe en planta." if cruce else "Llega de «Malla y voladura»." if usa else None)
        alto = ancho if vert else c[1].number_input("Alto (m)", .8, 30., float(M["alto"]) if usa else 1.8 if angosta else 4., .1)
        prof, k = macizo.campo(c[0], "prof", suf="_din"), macizo.campo(c[1], "k", suf="_din")
        fac, ext = 1.0, 0.0
        if labor.startswith("Labor junto"):
            fac = c[2].number_input("Aumento de esfuerzo por el tajeo", 1., 5., 1.5, .1, help="Supuesto para empezar. Sácalo de tu modelo numérico y repítelo en cada etapa del minado.")
        elif corona:
            fac = c[2].number_input("σ1 en la corona / σh", 1., 8., 1.85, .05, help="1.85 es la proporción del ejemplo 17 del libro de sostenimiento. Sube cuando el puente se adelgaza.")
        elif pilar:
            ext = c[2].number_input("Extracción (%)", 5., 90., 60., 1., help="Área tributaria: σ del pilar = σv / (1 − extracción).") / 100
        sv = m["gamma"] * ae.G * prof / 1000
        sig = ae.esfuerzo_contorno(labor, sv, k, fac, ext)
        if st.toggle("Tengo el esfuerzo de un modelo numérico"):
            cc = st.columns(len(sig))
            sig = {z: cc[i].number_input(f"σ máximo en {z.lower()} (MPa)", 0., 600., round(s, 1), 1.) for i, (z, s) in enumerate(sig.items())}
        macizo.resumen(st, m, ("ucs", "gamma", "rmr", "gsi"))
        sl = {z: s / m["ucs"] for z, s in sig.items()}
        metric_row([(f"σ máx. en {z.lower()} (MPa)", f"{s:.0f}") for z, s in sig.items()] + [(f"σ/σci en {z.lower()}", f"{sl[z]:.2f}") for z in sig])
        if m["rmr"] < 40:
            st.warning(f"Con RMR89 {m['rmr']} la roca es poco frágil: lo esperable es que se deforme o se caiga, no que estalle. Este módulo no cubre roca que fluye o se cierra de a pocos.")
    visto = st.toggle("Se han visto estallidos o ruidos de roca en esta zona")
    activa = {z: x >= ae.SL_INICIO or visto for z, x in sl.items()}
    a_eq = ancho / 2 if cruce or vert else ae.radio_equivalente(ancho, alto)
    peor = max(sl.values())
    b0, s0 = ae.valores_iniciales(max(peor, ae.SL_INICIO + 1e-6) if visto else peor)
    with st.expander("2 · Demanda", expanded=False):
        st.caption("Sin datos de tu mina se usan los valores iniciales que proponen Kaiser y Malovichko para secciones usuales. Ajústalos con lo que midas: profundidad de falla, convergencia y rocas lanzadas.")
        c = st.columns(3)
        bloq = st.toggle("Roca en bloques o con estructuras que mandan", help="La roca suelta se toma como un cuarto del ancho en el techo y un cuarto del alto en el hastial.")
        db = c[0].number_input("Roca ya fracturada (m)", 0., 5., b0, .1, help="0.3 a 0.5 m. Se mide con taladros de sondeo.")
        dsb = c[1].number_input("Profundidad del estallido (m)", 0., 5., s0, .1, help="0.5 m con σ/σci menor de 0.8 y 1 m por encima, en galerías usuales. En labores de menos de 3 m suele sobrestimar.")
        bf = c[2].number_input("Esponjamiento (%)", .5, 30., 5., .5, help="4 a 6 % con soporte eficaz; hasta 8 % en zonas muy esforzadas; 15 % con soporte ligero.") / 100
        tr = c[0].number_input("Duración del estallido (ms)", 5., 100., 25., 1., help="20 a 50 ms. Más corta, más violenta.") / 1000
        lad = 1 if c[1].selectbox("Lados que revientan", ["Uno", "Dos a la vez"], help="Uno solo mueve el doble y pide cuatro veces más energía.") == "Uno" else 2
        frac = 1. if c[2].selectbox("Roca que se acelera", ["Fracturada + mitad del estallido", "Todo (extremo)"]).startswith("Todo") else .5
        d0 = c[0].number_input("Deformación previa del soporte (mm)", 0., 300., float(round(db * bf * 1000)), 1., help="Lo que ya se movió la pared desde que pusiste los pernos. Al inicio, lo que se esponja la roca ya fracturada. Usa tu convergencia medida.") / 1000
        ev = st.toggle("Sumar un evento sísmico lejano supuesto")
        pgv = dev = 0.0
        mn = r = None
        if ev:
            c = st.columns(3)
            ml = c[0].number_input("Magnitud ML", 0., 5., 2., .1)
            r = c[1].number_input("Distancia (m)", 10., 1000., 50., 5.)
            e0 = ae.estallido(ml, r, 1000, 0, 0)
            mn, pgv = ml + .5, e0.ppv
            dev = c[2].number_input("Deformación extra (mm)", 0., 200., float(round(min(10 * pgv, 200), 1)), 1., help="El único ejemplo publicado suma 20 mm con 2 m/s; de ahí salen 10 mm por cada m/s.") / 1000
            st.caption(f"Velocidad de la roca con la misma ley de «Altos esfuerzos»: {pgv:.2f} m/s. Es un escenario que eliges tú, no un pronóstico.")
    with st.expander("3 · Soporte", expanded=True):
        c = st.columns(2)
        ret = c[0].selectbox("Soporte de superficie", list(ae.RETENCION), index=6)
        pz = ae.RETENCION[ret][0]
        punz = c[1].number_input("Carga que resiste bajo la placa (kN)", 5., 500., sum(pz) / 2, 5., help="Si es menor que la carga del perno, la placa perfora la malla y el perno no llega a trabajar. Cámbiala solo si la ensayaste.")
        ops, filas = [NADA, *ae.TENDONES], []
        rota = max(max(db, max(ancho, alto) / 4 if bloq else 0.) + (dsb if any(activa.values()) else 0.), max(ae.profundidad_falla(x, a_eq) for x in sl.values()))
        pide = max(2.4, math.ceil(round((rota + .1 + ae.ANCLA) * 10, 6)) / 10)          # largo que ancla detrás de la roca rota
        luz_min = min([ancho if z != "Techo" else alto for z in sig])
        for i, (t0, e0_) in enumerate((("Perno de cono modificado (MCB) 17.3 mm", 1.0), (NADA, 1.5), (NADA, 1.5))):
            c = st.columns([3, 1, 1, 1])
            t = c[0].selectbox(f"Perno {i + 1}", ops, index=ops.index(t0))
            if t == NADA:
                continue
            cab = bool(ae.TENDONES[t].get("cable"))
            L = c[1].number_input("Largo (m)", 1., 15., (q0 := float(max(5., pide) if cab else min(pide, max(round(luz_min - .1, 1), 1.)))), .1, key=f"din_L{i}{int(cab)}{q0}")
            s = c[2].number_input("Malla (m)", .6, 3., e0_, .1, key=f"din_s{i}")
            di = c[3].number_input("Puesto a (mm)", 0., 300., 0., 5., key=f"din_d{i}", help="Convergencia que ya había al instalarlo. Solo cuenta si es menor que la deformación previa.")
            filas.append((t, L, s, di / 1000))
        c = st.columns(3)
        bajo = c[0].selectbox("Capacidad de los pernos", ["Media", "Baja (conservador)"]).startswith("Baja")
        rep = c[1].slider("Deformación que toma el perno dentro de la roca (%)", 0, 50, 25, 5, help="El resto llega a la placa. Kaiser y Moss usan 25 %.") / 100
        fr = c[2].slider("Parte de la energía de la superficie que se cuenta", .5, .9, .7, .05, help="Cai y Kaiser recomiendan 0.5 a 0.9.")
    sup = ae.superficie(ret, fr, bajo)
    st.header("Resultado")
    calma = [z for z in sig if not activa[z]]
    if calma:
        st.info(f"En {' y '.join(z.lower() for z in calma)} σ/σci es menor que {ae.SL_INICIO:.2f}: no se espera estallido por deformación. " + ("Solo se revisa el evento lejano." if ev else "Ahí basta el diseño estático."))
    zonas, det, motivos = [], [], []
    for z in sig:
        if not activa[z] and not ev:
            continue
        x = dsb if activa[z] else 0.0
        b = max(db, (ancho if z == "Techo" else alto) / 4) if bloq else db
        if not activa[z]:
            b = max(b, .3)
        techo = z == "Techo"
        D = ae.demanda(b, x, bf, tr, m["gamma"], techo, d0, lad, pgv, dev, frac, ae.profundidad_falla(sl[z], a_eq))
        luz = alto if techo else ancho
        q = [ae.tendon(t, L, s, D.prof, punz, luz, di, rep, bajo) for t, L, s, di in filas]
        ts = [t for t, _ in q if t]
        motivos += [f"{z}: {w}" for t, w in q if not t]
        v = ae.verificar(D, ts, sup)
        zonas.append((z, D, ts, v))
        det.append((z, D, (b, x), luz))
    if not zonas:
        st.page_link(ss._pags["labor"], label="Ir al diseño estático de la labor", icon=":material/foundation:")
        st.caption("Si en la mina ya hubo estallidos, activa el interruptor de arriba: el cálculo elástico puede quedarse corto. " + FTE)
        return
    for z, D, ts, v in zonas:
        with st.container(border=True):
            st.markdown(f"**{'✅' if v.cumple else '❌'} {z}** · " + ("cumple" if v.cumple else "no cumple por " + ", ".join(v.fallas) if ts else "ningún perno trabaja"))
            metric_row([("Desplazamiento (mm)", f"{(D.d0 + D.dd) * 1000:.0f}"), ("Velocidad (m/s)", f"{max(D.v, pgv):.1f}"), ("Energía (kJ/m²)", f"{D.e:.1f}"), ("Roca rota (m)", f"{D.prof:.1f}")])
            metric_row([("FS desplazamiento (≥ 1.5)", _fs(v.fsd)), ("FS energía (≥ 2.25)", _fs(v.fse)), ("FS carga (≥ 1.5)", _fs(v.fsl) if D.carga else "no aplica")])
    for w in dict.fromkeys(motivos):
        st.warning(w)
    if any("no entra recto" in w for w in motivos):
        st.info("No reemplaces ese perno por uno plegable: no hay ensayos de impacto de pernos con muesca. Amplía la labor donde haga falta o usa cable o pernos con acople ensayado.")
    if max(D.e for _, D, _, _ in zonas) > ae.MPESL:
        st.error("La demanda pasa de 50 kJ/m², el máximo práctico de un soporte. Aquí se reduce el riesgo cambiando el minado: secuencia, destensado o menos personal expuesto.")
    peor_z = min(zonas, key=lambda q: q[3].fsd)
    if peor_z[2]:
        st.plotly_chart(_grafico([(z, D, None, v) for z, D, _, v in zonas], peor_z[2], sup), width="stretch", key="din_g")
        st.caption("La línea roja baja porque cada milímetro que se deforma el soporte gasta capacidad. El sistema falla donde la demanda la toca.")
        lims = [ae.convergencia_limite(D, ts, sup) for _, D, ts, _ in zonas]
        if all(x is not None for x in lims):
            st.success(f"**Refuerza antes de que la pared se mueva {min(lims) * 1000:.0f} mm** desde que pusiste el soporte. Pasado ese punto, este sistema ya no cumple.")
    with st.expander("Comparar sistemas", expanded=not all(v.cumple for *_, v in zonas)):
        c = st.columns(2)
        Lb = c[0].number_input("Largo de los pernos (m)", 1., 6., max([f[1] for f in filas if not ae.TENDONES[f[0]].get("cable")] or [pide]), .1)
        Lc = c[1].number_input("Largo de los cables (m)", 2., 15., 5., .5)
        R = ae.comparar([(z, D, luz) for z, D, _, luz in det], Lb, Lc, punz, sup, rep, bajo)
        st.dataframe(pd.DataFrame([{"Sistema": q["sistema"], "Malla mayor que cumple": f"{q['esp']:.1f} × {q['esp']:.1f} m" if q["esp"] else "No cumple", "Pernos/m²": f"{q['pernos']:.2f}" if q["esp"] else "–",
                                    "FS desplaz.": _fs(q["fsd"]) if q["esp"] else "–", "FS energía": _fs(q["fse"]) if q["esp"] else "–"} for q in R]), hide_index=True, width="stretch")
        if any(q["motivo"] for q in R):
            st.markdown("**Por qué no cumplen**\n" + "\n".join(f"- **{q['sistema']}.** {q['motivo']}" for q in R if q["motivo"]))
        st.caption("Con el soporte de superficie elegido arriba. En los alternados, cada tipo va en uno de cada dos puestos.")
    with st.expander("Vista 3D"):
        if vert:
            st.caption("La vista 3D está disponible para labores horizontales.")
        else:
            sec = dict(ancho=ancho, alto=alto, **({x: M.get(x) for x in ("tipo", "radio", "techo")} if usa and abs(ancho - M["ancho"]) + abs(alto - M["alto"]) < .02 else dict(tipo="Rectangular")))
            L, s = (filas[0][1], filas[0][2]) if filas else (None, None)
            ver(_vista3d(sec, [(z, D, dv) for z, D, dv, _ in det], s, L, .5), "din_3d", "Se dibuja el primer perno de la lista.")
    if ev and not vert:
        with st.expander("Qué aguantó en tres minas de Sudbury"):
            ppv = ae.ppv_hedley(mn, r)
            s1 = max(sv, k * sv) / m["ucs"]
            t = [q for z in sig for q in ae.sudbury(z, ancho, s1)]
            st.caption(f"Con tu evento, la ley de Hedley da {ppv:.0f} mm/s (magnitud Nuttli {mn:.1f}). σ1 del terreno / σci = {s1:.2f}. Los umbrales salen de 324 lugares dañados y solo sirven de contraste.")
            if t:
                st.dataframe(pd.DataFrame([{"Zona": q[0], "Refuerzo": q[5], "Superficie": q[6], "Aguantó hasta (mm/s)": q[9], "Tu evento": "Dentro" if ppv <= q[9] else "Fuera"} for q in t]), hide_index=True, width="stretch")
            else:
                st.info("Esa base no tiene casos con tu ancho y tu nivel de esfuerzo.")
    lin = [f"# Sostenimiento dinámico: {labor}", "", f"- Sección {ancho:.2f} × {alto:.2f} m, profundidad {prof:.0f} m, K = {k}, σci = {m['ucs']:.0f} MPa, γ = {m['gamma']} t/m³",
           f"- Roca fracturada {db} m, estallido {dsb} m, esponjamiento {bf:.1%}, duración {tr * 1000:.0f} ms, deformación previa {d0 * 1000:.0f} mm", f"- Evento lejano: {f'{pgv:.2f} m/s' if ev else 'no considerado'}",
           f"- Superficie: {ret} ({punz:.0f} kN bajo la placa)", *[f"- {t}, {L:.1f} m, malla {s:.1f} m, puesto a {di * 1000:.0f} mm" for t, L, s, di in filas], "",
           "| Zona | σ/σci | Desplazamiento (mm) | Energía (kJ/m²) | FS desplazamiento | FS energía | FS carga | Cumple |", "|---|---|---|---|---|---|---|---|",
           *[f"| {z} | {sl[z]:.2f} | {(D.d0 + D.dd) * 1000:.0f} | {D.e:.1f} | {_fs(v.fsd)} | {_fs(v.fse)} | {_fs(v.fsl) if D.carga else '–'} | {'Sí' if v.cumple else 'No'} |" for z, D, _, v in zonas], "",
           *[f"- {w}" for w in dict.fromkeys(motivos)], "", FTE, "", "Prediseño sin calibrar con datos de la mina. Debe revisarlo un ingeniero geomecánico.", "", FIRMA]
    st.download_button("Descargar reporte (.md)", "\n".join(lin).encode("utf-8"), "sostenimiento_dinamico.md", "text/markdown", width="stretch")
    st.error("Es un prediseño sin calibrar: no autoriza el ingreso de personal. Antes de usarlo hacen falta mediciones de tu mina, ensayos de los pernos y la firma de un geomecánico.")
    st.caption(FTE)
