import pandas as pd
import streamlit as st

from calculos import cargas as c
from calculos import pernos as p
from comun.macizo import fijo, o_ejemplo
from nucleo import evidencia as ev
from calculos.dibujo import Sostenimiento
from vistas import dibujo
from vistas.dibujo import metric_row, num


def render():
    ss = st.session_state
    st.title("Pernos de anclaje")
    t1, t2, t3, t4 = st.tabs(["Helicoidal", "Fricción", "Corte por torsión", "Diseño de malla"])

    # ---------------------------------------------- Helicoidal
    with t1:
        col1, col2 = st.columns(2)
        acero = col1.selectbox("Acero", list(p.ACEROS_HELICOIDAL), index=1)
        fy = p.ACEROS_HELICOIDAL[acero]
        dp = col2.selectbox("Diámetro del perno (mm)", [19, 22, 25], index=0)
        cementante = col1.radio("Cementante", ["Lechada", "Cartucho / resina"])
        d_rec = p.diametro_taladro_recomendado(dp, cementante == "Lechada")
        dt = col2.number_input("Diámetro del taladro (mm)", 20.0, 80.0, float(d_rec))
        st.caption(f"Recomendado: {d_rec:.0f} mm (perno + {18 if cementante == 'Lechada' else 15} mm)")
        lp_total = col1.number_input("Longitud del perno (m)", 0.5, 6.0, max(2.1, ss.long_min_perno + 0.1), 0.1)
        fc = col2.number_input("f'c de la lechada (kg/cm²)", 100.0, 500.0, 285.0, 5.0)
        lp_cm = (lp_total - 0.10) * 100  # 10 cm para platina y tuerca

        if dt <= dp + 3:
            st.error(f"El taladro de {dt:.0f} mm no deja espacio para la lechada alrededor del perno de {dp} mm. Usa {d_rec:.0f} mm.")
            dt = float(dp + 4)
        r = p.perno_helicoidal(dp, fy, lp_cm, dt, fc)
        metric_row([("Área (cm²)", f"{r.area:.2f}"), ("Capacidad T1 (t)", f"{r.capacidad_kg / 1000:.2f}"),
                    ("Long. desarrollo (cm)", f"{r.long_desarrollo:.0f}")])
        metric_row([("τ mínima (kg/cm²)", f"{r.tau_min:.2f}"), ("τ lechada 0.1f'c", f"{r.tau_lechada:.1f}"),
                    ("Long. efectiva (cm)", f"{lp_cm:.0f}")])
        if r.adherencia_ok:
            st.success("La lechada desarrolla la adherencia necesaria para que el acero llegue a fluencia.")
        else:
            st.error("La adherencia de la lechada es menor que la mínima: subir f'c o la longitud.")
        if lp_total < ss.long_min_perno:
            st.warning(f"El perno es más corto que la longitud mínima de {ss.long_min_perno:.2f} m de la zona plástica.")

        with st.expander("Lechada de cemento"):
            ac = st.number_input("Relación a/c", 0.25, 0.6, 0.305, 0.005, format="%.3f")
            le = p.lechada(dt, dp, lp_cm, ac)
            metric_row([("Lechada/taladro (L)", f"{le.volumen_taladro_l:.2f}"),
                        ("Agua/bolsa (L)", f"{le.agua_por_bolsa_l:.1f}"),
                        ("Taladros/bolsa", f"{le.taladros_por_bolsa:.1f}")])
            if ac < 0.305:
                st.warning("El libro recomienda a/c ≥ 0.305 para lograr f'c ≥ 285 kg/cm².")
        if st.button("Usar este perno en el diseño de malla", width="stretch", key="u1"):
            ss.capacidad_t = r.capacidad_kg / 1000
            st.toast(f"Capacidad = {ss.capacidad_t:.2f} t")

    # ---------------------------------------------- Fricción
    with t2:
        tipo = st.selectbox("Tipo de perno", list(p.PERNOS_FRICCION) + ["Personalizado"])
        base = p.PERNOS_FRICCION.get(tipo, dict(d_ext_mm=39.0, t_mm=2.0, fy=4200.0))
        cc = st.columns(3)
        dext = cc[0].number_input("Ø instalado (mm)", 20.0, 80.0, base["d_ext_mm"])
        esp_t = cc[1].number_input("Espesor (mm)", 0.5, 6.0, base["t_mm"])
        fyf = cc[2].number_input("fy (kg/cm²)", 2000.0, 7000.0, base["fy"])
        rf_ = p.perno_tubular(dext, esp_t, fyf)
        metric_row([("Área de acero (cm²)", f"{rf_.area:.2f}"),
                    ("Capacidad (t)", f"{rf_.capacidad_kg / 1000:.2f}"),
                    ("t por cm² de acero", f"{rf_.capacidad_por_cm2:.2f}")])
        st.caption("Es la capacidad del acero. Si la adherencia da menos, manda la adherencia.")
        with st.expander("Adherencia medida en ensayos de arranque", expanded=True):
            ca = st.columns(2)
            ta = ca[0].selectbox("Perno ensayado", ev.TIPOS_ADH, index=1)
            ra = ca[1].number_input("RMR76 de la roca", 0, 100, o_ejemplo("rmr76", 45), disabled=fijo())
            la = ca[0].number_input("Longitud anclada fuera de la zona suelta (m)", 0.1, 6.0, 1.5, 0.1)
            gi = ca[1].selectbox("Giro del perno al instalarlo", list(ev.GIRO))
            tm, nota = ev.adherencia(ta, ra)
            if tm is None:
                st.warning("Sin valor: " + nota + ". Haz ensayos de arranque.")
            else:
                adh = tm * la * ev.GIRO[gi]
                metric_row([("Adherencia (t/m)", f"{tm:.2f}"), ("Por adherencia (t)", f"{adh:.2f}"), ("Capacidad que manda (t)", f"{min(adh, rf_.capacidad_kg / 1000):.2f}")])
                st.caption(nota + ". El giro sale de 211 pernos de 2.4 m: 11.06 t sin giro, 7.87 t con más de 90° y 6.24 t con más de 180°.")
                if adh < rf_.capacidad_kg / 1000:
                    st.info("La adherencia controla: el perno deslizaría antes de que el acero fluya.")
                if st.button("Usar la capacidad que manda en el diseño de malla", width="stretch", key="u3"):
                    ss.capacidad_t = min(adh, rf_.capacidad_kg / 1000)
                    st.toast(f"Capacidad = {ss.capacidad_t:.2f} t")
            st.caption("Son valores de otras minas para empezar. Los reemplazan tus ensayos: 90 % de los pernos debe alcanzar el valor de diseño.")
        with st.expander("Capacidad de bolsa de las mallas metálicas"):
            st.dataframe(pd.DataFrame([{"Malla": k, "Bolsa (t)": x} for k, x in ev.BOLSA.items()]), hide_index=True, width="stretch")
            st.caption("Pakalnis y otros (2007), tabla 3.")
        with st.expander("Fuerza de fricción (Hakansson y Li, 1997)"):
            fc_ = st.columns(2)
            lf = fc_[0].number_input("Longitud efectiva (m)", 0.5, 6.0, 2.0)
            qf = fc_[1].number_input("Tensión de contacto q (MPa)", 0.01, 30.0, 0.5)
            phi = fc_[0].number_input("Ángulo de fricción ϕ (°)", 5.0, 60.0, 30.0)
            ii = fc_[1].number_input("Rugosidad del taladro i (°)", 0.0, 30.0, 5.0)
            ff = p.fuerza_friccion_t(dext, lf, qf, phi, ii)
            st.metric("Fuerza de fricción (t)", f"{ff:.2f}")
            if ff < rf_.capacidad_kg / 1000:
                st.info("La fricción controla: el perno deslizaría antes de que el acero fluya.")
        if st.button("Usar este perno en el diseño de malla", width="stretch", key="u2"):
            ss.capacidad_t = rf_.capacidad_kg / 1000
            st.toast(f"Capacidad = {ss.capacidad_t:.2f} t")

    # ---------------------------------------------- Torsión
    with t3:
        cc = st.columns(2)
        tubular = cc[0].radio("Sección", ["Tubular (Split Set, Swellex…)", "Maciza (helicoidal)"])
        dext_t = cc[1].number_input("Ø exterior (mm) ", 10.0, 80.0, 39.5)
        tt = cc[1].number_input("Espesor (mm) ", 0.5, 6.0, 2.4) if tubular.startswith("Tub") else None
        fy_t = cc[0].number_input("fy del acero (kg/cm²)", 2000.0, 7000.0, 4200.0)
        lp_t = cc[1].number_input("Longitud efectiva (cm)", 50.0, 600.0, 200.0)
        bloque = cc[0].number_input("Peso del bloque (kg)", 0.0, 50000.0, 2250.0, 50.0)
        rt = p.torsion_perno(dext_t, fy_t, lp_t, tt, bloque)
        metric_row([("J (cm⁴)", f"{rt.j:.3f}"), ("Carga máx. al corte (t)", f"{rt.p_max_kg / 1000:.2f}"),
                    ("Giro a la falla (°)", f"{rt.angulo_falla_deg:.1f}")])
        (st.success if rt.estable else st.error)(
            f"Bloque de {bloque / 1000:.2f} t → {'estable' if rt.estable else 'falla por corte'} "
            f"(giro estimado {rt.angulo_actual_deg:.1f}°)")
        st.caption("τmax = 0.5·fy y factor 0.53 para elementos a corte, como en el libro.")

    # ---------------------------------------------- Malla
    with t4:
        cc = st.columns(2)
        w = cc[0].number_input("Peso a sostener (t/m de avance)", 0.1, 500.0, float(ss.peso_t_m))
        cap = cc[1].number_input("Capacidad del perno (t)", 0.5, 50.0, float(ss.capacidad_t))
        fs = cc[0].number_input("Factor de seguridad", 1.0, 5.0, 2.0, 0.1)
        ancho_s = cc[1].number_input("Ancho a sostener (m)", 1.0, 40.0, 6.0, 0.5,
                                     help="El libro usa el ancho de la labor. Para incluir hastiales usa el perímetro.")
        largo = st.number_input("Longitud de la labor (m)", 1.0, 10000.0, 300.0, 10.0)
        mz = p.diseno_malla(w, cap, fs, ancho_s, largo)
        metric_row([("Pernos/m", f"{mz.pernos_por_m:.2f} → {mz.pernos_por_m_redondeado}"),
                    ("Densidad (pernos/m²)", f"{mz.densidad:.2f}"),
                    ("Malla cuadrada (m)", f"{mz.espaciamiento:.2f} × {mz.espaciamiento:.2f}")])
        metric_row([("Pernos en total", f"{mz.total:,}"), ("FS con redondeo", f"{mz.fs_real:.2f}"),
                    ("Long. mínima (m)", f"{ss.long_min_perno:.2f}")])
        if mz.espaciamiento < 0.8:
            st.warning("Espaciamiento muy cerrado: conviene un perno de mayor capacidad u otro sostenimiento.")
        with st.expander("Ver la malla dibujada", expanded=True):
            cc = st.columns(3)
            b_d = cc[0].number_input("Ancho de la labor (m)", 1.0, 40.0, float(ancho_s), 0.1, key="bd_p")
            h_d = cc[1].number_input("Alto de la labor (m)", 1.0, 40.0, max(float(ancho_s), 3.0), 0.1, key="hd_p")
            lp_d = cc[2].number_input("Longitud del perno (m)", 0.5, 12.0, max(2.1, float(ss.long_min_perno) + 0.1), 0.1, key="lp_p")
            if h_d < b_d / 2:
                st.warning("Para dibujar, la altura debe ser al menos la mitad del ancho.")
            else:
                dibujo.mostrar(Sostenimiento(b_d, h_d, pernos_long=lp_d, pernos_esp=mz.espaciamiento,
                                             titulo=f"Malla {mz.espaciamiento:.2f} × {mz.espaciamiento:.2f} m"), "pernos")


# ================================================================ pernos plegables
def _dibujo_plegable(d, techo, ancho, alto, suelta, cabeza=.10):
    import plotly.graph_objects as go
    f, pr = go.Figure(), max(d.largo, suelta) + .3
    x0, x1, y0, y1 = -.4, ancho + (.4 if techo else pr), -.3, alto + (pr if techo else .3)
    z = (0, alto, ancho, alto + suelta) if techo else (ancho, 0, ancho + suelta, alto)
    for (a, b, c, e), col, w in (((x0, y0, x1, y1), "#d6d3cd", 0), (z, "#e8b071", 0), ((0, 0, ancho, alto), "#ffffff", 2)):
        f.add_shape(type="rect", x0=a, y0=b, x1=c, y1=e, fillcolor=col, line=dict(color="#444", width=w), layer="below")
    mx, my, h = [], [], (alto if techo else ancho) - cabeza
    for i in range(d.fila):
        t = d.sep_fila * (i + .5)
        a, b = [t, t], [h, h + d.largo]
        f.add_scatter(x=a if techo else b, y=b if techo else a, mode="lines", line=dict(color="#1f5fa8", width=5), name="Perno", showlegend=i == 0)
        for q in d.dobleces or []:
            mx.append(t if techo else h + q)
            my.append(h + q if techo else t)
    if mx:
        f.add_scatter(x=mx, y=my, mode="markers", marker=dict(color="#c0392b", size=10, symbol="diamond"), name="Punto de doblez")
    f.add_scatter(x=[None], y=[None], mode="markers", marker=dict(color="#e8b071", size=12, symbol="square"), name="Roca suelta")
    f.update_xaxes(range=[x0, x1], title="m", showgrid=False, zeroline=False)
    f.update_yaxes(range=[y0, y1], scaleanchor="x", title="m", showgrid=False, zeroline=False)
    f.update_layout(height=440, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor="white", legend=dict(orientation="h", y=-.18))
    return f


def plegables():
    from dataclasses import replace

    from calculos.altos_esfuerzos import G, SL_INICIO, esfuerzo_contorno
    from comun import estructuras, macizo
    ss = st.session_state
    st.title("Pernos plegables para labores angostas")
    st.caption("Diseño estático. El perno se dobla para entrar y se endereza dentro del taladro. Sirve cuando el perno que necesitas es más largo que el espacio libre.")
    M, L = ss.get("malla") or {}, ss.get("pleg_labor") or {}
    if L and L["malla"] == (M.get("ancho"), M.get("alto")):
        st.info(f"Datos de «{L['nombre']}», desde «Diseño de la labor»: {L['ancho']:.2f} × {L['alto']:.2f} m y {L['zona']:.2f} m de roca suelta en el techo.")
        M = {**M, "ancho": L["ancho"], "alto": L["alto"]}
    else:
        L = {}
    macizo.elegir_donde(st, "_pleg")
    m = macizo.actual()
    c = st.columns(2)
    ancho = c[0].number_input("Ancho de la labor (m)", .6, 10., float(min(max(M.get("ancho", 1.2), .6), 10.)), .1)
    alto = c[1].number_input("Alto de la labor (m)", .8, 10., float(min(max(M.get("alto", 1.8), .8), 10.)), .1)
    techo = st.radio("¿Dónde va el perno?", ["Techo", "Caja techo o hastial"], index=1, horizontal=True) == "Techo"
    dn = max((M["dano"][z] for z in (("Techo",) if techo else ("Hastial derecho", "Hastial izquierdo"))), default=0.) if M.get("dano") else 0.
    c, buz, phi = st.columns(2), 90., 30.
    if techo:
        r = macizo.rmr("rmr76a", m)
        h0 = max(L.get("zona") or (100 - r) / 100 * ancho, dn, .05)
        suelta = c[0].number_input("Altura de roca suelta (m)", .05, 5., round(min(h0, 5.), 2), .05, help=f"Al inicio, la mayor entre {'la carga de «Diseño de la labor»' if L else f'Unal con RMR76 {r}'} y la zona dañada por la voladura ({dn:.2f} m). Cámbiala por lo que midas.")
    else:
        suelta = c[0].number_input("Espesor de la losa suelta (m)", .05, 3., round(min(max(dn, .4), 3.), 2), .05, help=f"Zona dañada por la voladura: {dn:.2f} m." if dn else "Mídelo en el frente o con el espaciamiento de las juntas paralelas a la caja.")
        buz = c[1].number_input("Buzamiento de la caja (°)", 30., 90., 75., 1.)
        phi = c[0].number_input("Fricción de la discontinuidad (°)", 10., 60., 30., 1.)
    fs = c[1].number_input("Factor de seguridad", 1.2, 4., 2., .1, help="Li (2017) recomienda de 1.5 a 3.")
    macizo.resumen(st, m, ("ucs", "gamma", "rmr"))
    esp = [f["espaciamiento"] for f in estructuras.familias() if f.get("espaciamiento")]
    e_j = sum(esp) / len(esp) if esp else 0.
    with st.expander("Anclaje, instalación y perforación"):
        c = st.columns(2)
        dt = c[0].number_input("Diámetro del taladro (mm)", 23., 64., 28., 1.)
        tau = c[1].number_input("Adherencia última (MPa)", .3, 10., 2.8, .1, help="0.1·f'c con f'c de 285 kg/cm², como en «Pernos de anclaje». Con resina, en minas de carbón se midió 7 MPa o más. Confírmala con ensayos de arranque.")
        fsa = c[0].number_input("Factor de seguridad de la adherencia", 1., 4., 1.5, .1)
        mar = c[1].number_input("Holgura para maniobrar (m)", 0., .5, .10, .05)
        per = c[0].number_input("Largo de perforadora y apoyo (m)", .2, 2.5, .70, .05, help="Supuesto. Mide tu equipo.")
        raz = c[1].number_input("Largo del cordón / espacio libre", 1., 5., p.RAZON_CORDON, .02, help="1.42 es lo mayor probado en mina: cordón de 3.2 m en 2.25 m de alto, ya con dificultad (Fuller y O'Grady, 1993).")
        amin = c[1].number_input("Anclaje mínimo tras la roca suelta (m)", .30, 2., 1. if L else p.ANCLAJE_MIN, .05, help="«Diseño de la labor» exige 1 m a todos los pernos. Aquí el mínimo es 0.30 m si no vienes de allí; la adherencia se verifica siempre.")
        tope = 1.5 if not .3 <= e_j <= 1 else round(min(1.5, 3 * e_j), 2)
        smax = c[0].number_input("Espaciamiento máximo (m)", .6, 2.5, max(tope, .6), .1, help="Li (2017): hasta 3 veces el espaciamiento medio de juntas, si está entre 0.3 y 1 m." + (f" El tuyo es {e_j:.2f} m." if e_j else ""))
    with st.expander("Capacidad de los pernos (kN)"):
        st.caption("Es la carga de rotura en el punto más débil. Cámbiala por la del certificado de tu proveedor.")
        cat = [replace(q, capacidad_kN=st.number_input(q.nombre, 10., 800., float(q.capacidad_kN), 1., help=q.fuente)) for q in p.PLEGABLES]

    s = esfuerzo_contorno("Galería", m["gamma"] * G * m["prof"] / 1000, m["k"])["Techo" if techo else "Hastial"] / m["ucs"]
    if s > SL_INICIO or st.toggle("Se han visto estallidos o ruidos de roca en esta zona"):
        st.error((f"σ/σci = {s:.2f} en esa pared, mayor que {SL_INICIO:.2f}: puede haber estallidos. " if s > SL_INICIO else "Hay estallidos en la zona. ") + "Este diseño estático no es aplicable, y no hay ensayos de impacto de pernos con muesca.")
        st.page_link(ss._pags["dinamico"], label="Ir a Sostenimiento dinámico", icon=":material/electric_bolt:")
        return
    espacio, dim = (alto, ancho) if techo else (ancho, alto)
    ds = [p.disenar_plegable(q, "techo" if techo else "caja", espacio, dim, m["gamma"], suelta, buz, phi, fs, dt, tau, fsa, mar, .10, raz, smax, .6, per, amin) for q in cat]
    o = p.recomendar_plegable(ds)
    st.header("Resultado")
    if o is None:
        st.error("Ningún perno de la lista cumple. Revisa los motivos de la tabla; puede hacer falta cuadro, puntal o ampliar la labor.")
    else:
        st.success(f"**{o.perno.nombre}**, {o.pies} pies ({o.largo:.2f} m)")
        metric_row([("Pernos por fila", o.fila), ("Distancia entre filas", f"{o.sep_avance:.2f} m"), ("Factor de seguridad", f"{o.fs:.1f}")])
        st.caption(f"Capacidad de diseño: {o.capacidad:.0f} kN ({o.capacidad / 9.81:.1f} t) por perno; controla la {o.controla}." .replace("la acero", "el acero") + f" Anclaje tras la roca suelta: {o.anclaje:.2f} m.")
        if o.perno.tipo == "rigido":
            st.info("La barra rígida entra en esta labor y no tiene punto débil: no necesitas un perno plegable.")
        if o.dobleces:
            st.write("Pide el doblez a " + " y ".join(f"**{x:.2f} m**" for x in o.dobleces) + " de la cabeza del perno.")
        if o.barrenos and o.barrenos > 1:
            st.warning(f"El taladro necesita {o.barrenos} barrenos sucesivos o acoplados: el espacio no permite uno solo.")
        st.plotly_chart(_dibujo_plegable(o, techo, ancho, alto, suelta), width="stretch", key="pleg_g")
        if st.button("Usar este perno en el diseño de malla", width="stretch", key="u_pleg"):
            ss.capacidad_t = o.capacidad / 9.81
            st.toast(f"Capacidad = {ss.capacidad_t:.2f} t")
    st.dataframe(pd.DataFrame([{"Perno": d.perno.nombre, "Cumple": "Sí" if d.cumple else "No", "Largo (pies)": str(d.pies or "–"), "Máximo que entra (m)": f"{d.largo_max:.2f}",
                                "Filas cada (m)": f"{d.sep_avance:.2f}", "FS": f"{d.fs:.1f}", "Motivo": d.motivo} for d in ds]), hide_index=True, width="stretch")
    st.caption("No incluye agua, sismicidad ni el corte del perno, y supone el perno perpendicular a la pared. Antes de usarlo: prueba de doblado a 90° para buscar fisuras en la muesca y ensayos de arranque. "
               "Fuentes: catálogo Jennmar, Barratt (1997), Fuller y O'Grady (1993) y Li (2017).")
