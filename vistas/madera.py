import math

import plotly.graph_objects as go
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import cimbras as ci
from calculos import madera as md
from calculos import madera_practica as mp
from calculos import madera_practica as cm
from calculos import cuadros as cq
from calculos import dibujo3d
from calculos.dibujo import Sostenimiento
from comun import madera_ui
from vistas import dibujo
from vistas.dibujo import ver
from vistas.dibujo import metric_row, veredicto


LUZ = "Luz libre que necesito"


def render():
    st.title("Sostenimiento con madera")
    t1, t4, t2, t3 = st.tabs(["Cuadros", "Chimeneas", "Puntales y Jack Pot", "Castillos (woodpacks)"])

    with t1:
        M = st.session_state.get("malla")
        op = (["De la malla de voladura"] if M else []) + ["Elegir tipo de galería", LUZ, "Cuadro recto Lc × Ly (ejemplo del libro)"]
        o = st.radio("Sección", op, horizontal=True)
        if o == op[-1]:
            _libro()
        elif o == LUZ:
            _por_luz()
        else:
            _ajustado(madera_ui.de_malla(M) if o == op[0] and M else madera_ui.elegir("mad_", 2.4, 2.7, 0))

    with t2:
        cc = st.columns(3)
        rmr = cc[0].number_input("RMR76 de la caja techo", 0, 100, o_ejemplo("rmr76", 45, 1), disabled=fijo())
        e = cc[1].number_input("Espaciamiento de puntales E (m)", 0.5, 4.0, 1.5, 0.1)
        gamma2 = cc[2].number_input("γ (t/m³) ", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
        cc = st.columns(3)
        buz = cc[0].number_input("Buzamiento de la veta (°)", 0.0, 90.0, 35.0)
        alt = cc[1].number_input("Altura de minado (cm)", 50.0, 600.0, 160.0, 10.0)
        dp = cc[2].number_input("Ø del puntal (pulg)", 3.0, 16.0, 8.0, 0.5)
        scm = st.number_input("σ adm. compresión del eucalipto (kg/cm²)", 50.0, 400.0, 206.0)
        p = md.puntal(rmr, e, gamma2, buz, alt, dp * md.PULG, scm)
        metric_row([("ht (m)", f"{p.ht:.2f}"), ("Block muerto (t)", f"{p.p_bloque:.2f}"),
                    ("P·cosθ axial (t)", f"{p.p_axial:.2f}"), ("P·senθ (t)", f"{p.p_tangencial:.2f}")])
        metric_row([("λ", f"{p.lam:.1f}"), ("ω", f"{p.omega:.2f}"), ("σ actuante (kg/cm²)", f"{p.sigma:.1f}"),
                    ("FS", f"{p.fs:.1f}" if math.isfinite(p.fs) else "—")])
        if not math.isfinite(p.fs):
            st.info("Con estos datos no hay carga axial sobre el puntal.")
        else:
            veredicto(p.fs >= 1.5, f"Puntal de {dp}\" {'adecuado' if p.fs >= 1.5 else 'insuficiente'} (FS = {p.fs:.1f})")
        for t in mp.avisos_puntal(alt, dp * md.PULG, buz):
            st.warning(t)
        st.caption("Pie en patilla de 2 a 8 pulgadas según el piso; cabeza sobre una plantilla de 2 a 3 pulgadas de espesor y 18 a 22 de largo (MARSA).")
        ver(dibujo3d.puntales(buz, alt / 100, e, dp, p.ht), "v3_puntales", "Los puntales se dibujan normales a las cajas.")
        st.subheader("Jack Pot")
        metric_row([("Carga máx. del puntal (t)", f"{p.p_max:.1f}"), ("Presión máx. de inflado (MPa)", f"{p.inflado_mpa:.1f}"),
                    ("Jack Pot sugerido", f"{p.jack_pot} mm" if p.jack_pot else "> 260 mm")])
        st.caption("Jack Pot: el diámetro comercial inmediato superior al del puntal (140, 160, 175, 190, 220, 260 mm).")

    with t3:
        _castillos()
    with t4:
        _chimeneas()


def _alfa(cc):
    if cc[1].radio("Factor α", ["Directo", "Desde RMR (Cuadro 14)"]) == "Directo":
        return cc[2].number_input("α (factor de Biron)", 0.1, 3.0, 0.70, 0.05)
    return ci.alfa_cuadro14(cc[2].number_input("RMR89 ajustado", 0, 100, o_ejemplo("rmr89a", 30), disabled=fijo()))


def _datos(con_forma=True):
    cc = st.columns(3)
    gamma = cc[0].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
    alfa = _alfa(cc)
    cc = st.columns(2)
    a = cc[0].number_input("Espaciamiento a (m)", 0.3, 3.0, 1.0, 0.1)
    modo = cc[1].selectbox("Forma del cuadro", cq.MODOS) if con_forma else None
    with st.expander("Madera, postes y encribado"):
        d = madera_ui.campos(st.columns(2), None, o_ejemplo("rmr76", 30), o_ejemplo("prof", 500.0))
    st.info(mp.aviso_espaciamiento(o_ejemplo("rmr89a", 30), a))
    kw = dict(sigma=d.sigma_madera, tau=d.tau_madera, sigma_c=d.sigma_c_madera, k_lat=d.k_hastial, metodo=d.metodo_poste, ensamble=d.ensamble)
    return gamma, alfa, a, modo, d, kw


def _resultado(c, r, d, sec, pulg, a, h_carga):
    sp = d.sigma_perp_madera
    metric_row([("Sombrero", f"{c.largo_sombrero:.2f} m"), ("Postes", f"{c.largo_poste:.2f} m" + (f" a {c.angulo:.0f}°" if c.angulo > .5 else "")),
                ("Libre techo / piso", f"{c.libre_techo:.1f} / {c.libre_piso:.1f} m"), ("Alto libre", f"{c.libre_alto:.2f} m")])
    metric_row([("Carga por poste", f"{r.v / 1000:.1f} t"), ("Mu sombrero (kg·m)", f"{r.mu / 100:,.0f}"),
                ("Mu poste (kg·m)", f"{r.mu_poste / 100:,.0f}"), ("λ / ω", f"{r.lam:.0f} / {r.omega:.2f}")])
    for u, t in ((r.uso_poste, "Poste, flexión y pandeo"), (r.uso_sombrero, "Sombrero, flexión"), (r.uso_corte, "Corte del libro, sin descontar el rebaje" if r.ensamble else "Corte en el destaje"),
                 *([(r.uso_ensamble, "Corte en el sombrero rebajado")] if r.ensamble else [])):
        veredicto(u <= 1, f"{t}: {u:.0%} de lo admisible")
    if c.solera:
        s = cq.revisar_solera(c, r, d.sigma_madera)
        veredicto(s.uso <= 1, f"Solera, flexión: {s.uso:.0%} de lo admisible")
        st.info(f"Cada poste carga el piso con {s.sin:.0f} t/m² sin solera y con {s.con:.0f} t/m² con ella. Compáralo con lo que aguanta tu piso.")
        if s.perp > sp:
            st.warning(f"El poste puede aplastar la solera: {s.perp:.0f} > {sp:.0f} kg/cm².")
    for t in cq.avisos(c, r, sp):
        st.warning(t)
    dibujo.mostrar(Sostenimiento(sec["ancho"], sec["alto"], tipo=sec["tipo"], radio=sec["radio"], techo=sec["techo"], madera_pulg=pulg,
                                 madera_esp=a, madera_geom=c, h_carga=h_carga, titulo="Cuadro ajustado a la sección"), "madera")
    st.caption("La carga usa todo el ancho excavado. La parte que cae sobre el sombrero lo flexiona; la de los hombros baja por los postes. "
               f"Aplastamiento en la espiga: {r.aplastamiento:.0f} kg/cm² perpendicular a la fibra.")
    madera_ui.union(c, r, d.tau_madera, sp, 0.0 if d.metodo_poste == cq.METODOS[1] else d.k_hastial * r.q * c.largo_poste / 2)
    madera_ui.practica(c, pulg, a)


def _ajustado(sec):
    """Cuadro que se acomoda al tipo de galería."""
    st.caption(f"{sec['tipo']} · {sec['ancho']:.2f} × {sec['alto']:.2f} m. El cuadro se ajusta a esa forma y se verifica con sus medidas reales.")
    gamma, alfa, a, modo, d, kw = _datos()
    cc = st.columns(2)
    gal = (cc[0].number_input("Ancho del equipo con holgura (m; 0 = no revisar)", 0.0, 6.0, 0.0, 0.1),
           cc[1].number_input("Alto del equipo con holgura (m; 0 = no revisar)", 0.0, 6.0, 0.0, 0.1))
    pres = alfa * sec["ancho"] * gamma
    kw |= dict(radio=sec["radio"], techo=sec["techo"], modo=modo, holgura=d.holgura_madera, galibo=gal, ang_max=d.angulo_max,
               **madera_ui.armado(d))
    m = cq.disenar(sec["tipo"], sec["ancho"], sec["alto"], pres, a, diametros=range(4, 17), **kw)
    if m is None:
        st.error("Ningún cuadro cabe en esta sección.")
        return
    pulg = st.slider("Diámetro a verificar (pulgadas)", 4, 16, m[0],
                     help="Arranca en el menor que cumple. El cuadro se vuelve a ajustar con cada diámetro.")
    m2 = cq.disenar(sec["tipo"], sec["ancho"], sec["alto"], pres, a, diametros=[pulg], **kw)
    if m2 is None:
        st.error(f'Un cuadro de Ø {pulg}" no cabe en esta sección.')
        return
    _resultado(m2[1], m2[2], d, sec, pulg, a, alfa * sec["ancho"])


def _por_luz():
    """Parte de la luz libre y calcula la excavación, como se replantea en mina."""
    st.caption("Escribe lo que debe quedar libre entre postes. La app calcula cuánto hay que excavar para que entren el cuadro, el encribado y el encostillado.")
    cc = st.columns(3)
    A = cc[0].number_input("Ancho libre en el piso (m)", 1.0, 6.0, 2.1, 0.1)
    H = cc[1].number_input("Alto libre (m)", 1.5, 6.0, 2.4, 0.1)
    ang = cc[2].number_input("Inclinación de los postes (°)", 0.0, 10.0, cq.ANG_MAX, 1.0)
    cc = st.columns(2)
    enc = cc[0].number_input("Espesor del encribado (m)", 0.0, 1.0, 0.35, 0.05)
    enr = cc[1].number_input("Espesor del encostillado (m)", 0.0, 0.3, 0.075, 0.005, format="%.3f")
    gamma, alfa, a, _, d, kw = _datos(False)

    def probar(pulg):
        c, sec = cq.para_luz(A, H, pulg * md.PULG / 100, ang, enc, enr)
        cq.completar(c, **madera_ui.armado(d))
        return c, sec, cq.verificar(c, alfa * sec["ancho"] * gamma, sec["ancho"], a, **kw)
    pulg = st.slider("Diámetro a verificar (pulgadas)", 4, 16, next((p for p in range(4, 17) if probar(p)[2].ok), 16))
    c, sec, r = probar(pulg)
    if c.libre_techo < 0.4:
        st.error("Con esa inclinación los postes casi se juntan arriba. Baja el ángulo o ensancha el piso.")
        return
    st.info(f"Hay que excavar {sec['ancho']:.2f} m en el piso, {sec['techo']:.2f} m en el techo y {sec['alto']:.2f} m de alto: "
            f"{c.area_excavada:.1f} m², contra {A * H:.1f} m² de {A:.2f} × {H:.2f} m.")
    _resultado(c, r, d, sec, pulg, a, alfa * sec["ancho"])


def _chimeneas():
    """Cuadros square-set con las medidas estándar de MARSA."""
    st.caption("Medidas estándar de MARSA para chimeneas enmaderadas. El chute queda de 1.00 × 1.30 m de luz y el camino, de 1.20 × 1.30 m.")
    cc = st.columns(3)
    rmr = cc[0].number_input("RMR89 de las cajas", 0, 100, min(o_ejemplo("rmr", 45, 1), o_ejemplo("rmr", 45, 2)), key="chm_rmr", disabled=fijo())
    doble = cc[1].selectbox("Compartimientos", ["Chute", "Chute y camino"], help="MARSA pide dos compartimientos desde 20 m de longitud.") != "Chute"
    largo = cc[2].number_input("Longitud de la chimenea (m)", 1.0, 200.0, 20.0, 1.0)
    cc = st.columns(4)
    lado = cc[0].number_input("Madera (pulgadas)", 5.0, 12.0, 8.0, 1.0)
    redondo = cc[1].selectbox("Sección", ["Cuadrada", "Redonda"]) == "Redonda"
    pres = cc[2].number_input("Presión de las cajas (t/m²)", 0.1, 100.0, round(float(st.session_state.presion_labor), 2), 0.5, key="chm_p")
    adm = cc[3].selectbox("Esfuerzos admisibles", list(cq.ADMISIBLES), key="chm_adm")
    if rmr > 60:
        st.info("Con RMR mayor que 60 MARSA no enmadera con cuadros: separa los compartimientos con puntales en línea cada 1.28 m, en patilla y entablados.")
    if largo > 20 and not doble:
        st.warning("Con más de 20 m, MARSA pide un compartimiento para el camino del personal.")
    s = cm.square_set(rmr, doble)
    n = math.ceil(largo / s.paso - 1e-9)
    metric_row([("Excavar (m)", f"{s.seccion[0]:.1f} × {s.seccion[1]:.1f}"), ("Altura libre del poste", f"{s.luz_poste:.2f} m"),
                ("Cuadros", f"{n}"), ("Maderas de 3 m", f"{n * len(s.barras)}")])
    sig, tau, *_ = cq.admisibles(adm)
    for e in cm.verificar(s, pres, lado * md.PULG, redondo):
        u = max(e.sigma / sig, e.tau / tau)
        veredicto(u <= 1, f"{e.pieza}: {u:.0%} de lo admisible (flexión {e.sigma:.0f}, corte {e.tau:.0f} kg/cm²)")
    if lado != 8:
        st.warning("Las medidas de corte son para madera de 8 pulgadas. Con otra, ajusta las espigas y la sección excavada.")
    ver(dibujo3d.chimenea(s, lado * md.PULG), "v3_chimenea")
    st.dataframe([{"Pieza": a, "Por cuadro": b, "Luz (m)": f"{c:.2f}", "Cortar a (m)": f"{d:.2f}"} for a, b, c, d in s.piezas], hide_index=True, width="stretch")
    st.markdown("**Cómo cortar cada madera de 3 m:** " + "; ".join(" + ".join(f"{x:.2f}" for x in b) for b in s.barras) + ".")
    st.caption("Un cuadro usa " + f"{len(s.barras)} maderas y sobran {sum(3 - sum(b) for b in s.barras):.2f} m. Cada pieza se revisa como viga simple y del lado "
               "seguro: cada familia toma sola la carga de su franja. No se revisa el golpe del mineral en el chute.")


def _castillos():
    st.caption("Curva de carga y acortamiento de Barczak y Gearhart (1993), ajustada con ensayos a escala real de castillos cuadrados.")
    cc = st.columns(3)
    esp = cc[0].selectbox("Madera", list(mp.ESPECIES))
    n = cc[1].selectbox("Piezas por capa", [2, 3, 4], format_func=lambda k: f"{k} × {k}")
    vuelo = cc[2].toggle("Puntas sobresalidas medio ancho", value=True, help="Suben la resistencia entre 10 y 15 %.")
    cc = st.columns(4)
    H = cc[0].number_input("Altura (m)", 0.3, 5.0, 2.0, 0.1)
    L = cc[1].number_input("Largo de pieza (cm)", 50.0, 250.0, 90.0, 5.0)
    W = cc[2].number_input("Ancho (cm)", 8.0, 40.0, 15.0, 1.0)
    T = cc[3].number_input("Espesor (cm)", 8.0, 40.0, 15.0, 1.0)
    cc = st.columns(3)
    pres = cc[0].number_input("Presión de la roca (t/m²)", 0.1, 100.0, round(float(st.session_state.presion_labor), 2), 0.5)
    area = cc[1].number_input("Área por castillo (m²)", 0.5, 50.0, 4.0, 0.5)
    conv = cc[2].number_input("Convergencia admisible (mm)", 5.0, 500.0, 60.0, 5.0)
    if L - (2 if vuelo else 1) * W < 10:
        st.error("Las piezas son muy cortas para ese ancho.")
        return
    if H > mp.ALTO_MAX:
        st.error(f"El modelo se ensayó con castillos de 1.27 a 2.79 m y no sirve para {H:.1f} m: daría resistencias falsas. Baja la altura a {mp.ALTO_MAX:.1f} m o menos, o usa otro sostenimiento.")
        return
    c = mp.castillo(H, L, W, T, n, *mp.ESPECIES[esp], vuelo)
    Q, F = pres * area, c.fuerza(conv)
    x = c.acortamiento(Q)
    metric_row([("Carga", f"{Q:.0f} t"), (f"Resistencia a {conv:.0f} mm", f"{F:.0f} t"), ("Acortamiento con la carga", f"{x:.0f} mm" if x else "> 20 %"),
                ("Aspecto", f"{c.ar:.1f}")])
    veredicto(F >= Q, f"Toma {F:.0f} t antes de {conv:.0f} mm" if F >= Q else f"A {conv:.0f} mm solo toma {F:.0f} t: usa más piezas por capa, piezas más anchas o más castillos")
    for t in mp.avisos_castillo(c):
        st.warning(t)
    xs = [i * .2 * H * 1000 / 60 for i in range(61)]
    f = go.Figure([go.Scatter(x=xs, y=[mp.castillo(H, L, W, T, k, *mp.ESPECIES[esp], vuelo).fuerza(v) for v in xs], name=f"{k} × {k}",
                              line=dict(width=4 if k == n else 2)) for k in (2, 3, 4)])
    f.add_hline(y=Q, line_dash="dash", line_color="#e05a47", annotation_text="Carga")
    f.update_layout(xaxis_title="Acortamiento (mm)", yaxis_title="Carga (t)", height=380, margin=dict(t=20))
    st.plotly_chart(f, width="stretch", key="castillo")
    st.caption("El modelo acierta dentro de 10 % hasta 20 % de deformación. Con acortamiento fijo, la madera pierde 30 % de la carga en una hora y 50 % en dos días. "
               "Con carga fija sigue cediendo hasta cerca del doble. El castillo no controla el levantamiento del piso. La dureza del eucalipto es estimada: solo afecta "
               "el tramo largo de la curva.")


def _libro():
    cc = st.columns(3)
    lc = cc[0].number_input("Ancho Lc (m)", 1.0, 6.0, 2.4, 0.1)
    ly = cc[1].number_input("Altura del poste Ly (m)", 1.0, 6.0, 2.4, 0.1)
    a = cc[2].number_input("Espaciamiento a (m)", 0.3, 3.0, 1.0, 0.1)
    cc = st.columns(3)
    gamma = cc[0].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
    modo = cc[1].radio("Factor α", ["Directo", "Desde RMR (Cuadro 14)"])
    if modo == "Directo":
        alfa = cc[2].number_input("α (factor de Biron)", 0.1, 3.0, 0.70, 0.05)
    else:
        rmr = cc[2].number_input("RMR89 ajustado", 0, 100, o_ejemplo("rmr89a", 30), disabled=fijo())
        alfa = ci.alfa_cuadro14(rmr)
    cc = st.columns(3)
    ssf = cc[0].number_input("σ adm. flexión (kg/cm²)", 50.0, 600.0, 280.0)
    tad = cc[1].number_input("τ adm. corte (kg/cm²)", 5.0, 100.0, 30.0)
    k = cc[2].selectbox("K longitud efectiva", [0.5, 0.7, 1.0, 2.0], index=2)

    base = md.cuadro_madera(alfa, lc, ly, gamma, a, ssf, tad, k)
    metric_row([("qt (kg/m)", f"{base.qt_kg_m:,.0f}"), ("Reacción Va (kg)", f"{base.va:,.0f}"),
                ("Mu (kg·m)", f"{base.mu / 100:,.0f}"), ("Ø requerido", f"{base.dc_req:.1f} cm")])
    sugerido = md.diametro_comercial(base.dc_req)
    pulg = st.slider("Diámetro a verificar (pulgadas)", 4, 16, min(max(sugerido, 4), 16))
    r = md.cuadro_madera(alfa, lc, ly, gamma, a, ssf, tad, k, d_usado_cm=pulg * md.PULG)
    metric_row([("τ con destaje (kg/cm²)", f"{r.tau:.1f}"), ("λ", f"{r.lam:.1f}"), ("ω", f"{r.omega:.2f}"),
                ("σ tensión / compresión", f"{r.sigma_tension:.0f} / {r.sigma_compresion:.0f}")])
    veredicto(r.corte_ok, f"Corte en el destaje: {r.tau:.1f} ≤ {tad:.0f} kg/cm²" if r.corte_ok
              else f"Falla por corte en el destaje ({r.tau:.1f} > {tad:.0f} kg/cm²)")
    veredicto(r.poste_ok, f'Poste Ø {pulg}" resiste flexión + flambeo' if r.poste_ok
              else f'Poste Ø {pulg}" falla: aumentar el diámetro o reducir el espaciamiento')
    ver(dibujo3d.cuadros(lc, ly, a, pulg, alfa * lc), "v3_cuadros")
    st.caption("ω se toma de la tabla con λ (filas = decenas, columnas = unidades) e interpolando. "
               "El ejemplo 12 entra a la tabla con el radio de giro como columna (ω = 1.44); con λ = 42 sale ω ≈ 1.39.")
