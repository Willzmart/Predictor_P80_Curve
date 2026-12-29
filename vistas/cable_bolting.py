import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import cable_bolting as cb
from calculos import dibujo3d
from vistas.dibujo import ver
from vistas.dibujo import metric_row, veredicto


def render():
    ss = st.session_state
    st.title("Cable bolting")
    t1, t2, t3 = st.tabs(["Tajeos (block muerto)", "Intersecciones", "Lechada"])

    with t1:
        n, s = ss.get("mathews_corona", (4.3, 6.8))
        st.caption(f"Corona desde Mathews: N = {n:.2f}, S = {s:.2f}. Lee la longitud y el espaciamiento en los "
                   "gráficos de Hutchinson y Diederichs (Fig. 88 y 89 del libro) y verifica aquí el block muerto.")
        tipo = st.selectbox("Cable", list(cb.CABLES))
        cab = cb.CABLES[tipo]
        cc = st.columns(3)
        lc = cc[0].number_input("Longitud del cable (m)", 2.0, 30.0, 9.0, 0.5)
        e = cc[1].number_input("Espaciamiento E (m)", 0.5, 4.0, 1.5, 0.1)
        g = cc[2].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
        cc = st.columns(2)
        n_c = cc[0].number_input("Cables por taladro", 1, 6, 3)
        fs_min = cc[1].number_input("FS mínimo", 1.0, 3.0, 1.5, 0.1)
        r = cb.block_muerto(e, lc, g, cab["fluencia"], cab["rotura"], int(n_c), fs_min)
        metric_row([("Block muerto (t)", f"{r.block:.1f}"), ("Cables requeridos", f"{r.cables_req:.2f}"),
                    ("FS a la fluencia", f"{r.fs_fluencia:.2f}"), ("FS a la rotura", f"{r.fs_rotura:.2f}")])
        veredicto(r.fs_fluencia >= fs_min, f"FS {r.fs_fluencia:.2f} {'≥' if r.fs_fluencia >= fs_min else '<'} {fs_min}: "
                  + ("diseño aceptable" if r.fs_fluencia >= fs_min else "reducir E o agregar cables"))
        ver(dibujo3d.cables(e, lc), "v3_cables")
        st.caption(f"Cable: fluencia {cab['fluencia']} t, rotura {cab['rotura']} t. Block muerto = E²·Lc·γ (ec. 98).")

    with t2:
        cc = st.columns(3)
        span = cc[0].number_input("Span (m)", 2.0, 30.0, 9.7, 0.1)
        g2 = cc[1].number_input("γ (t/m³) ", 1.5, 5.0, o_ejemplo("gamma", 2.6), 0.05, disabled=fijo())
        rmr = cc[2].number_input("RMR76", 0, 100, o_ejemplo("rmr76a", 44), disabled=fijo(), help="La altura suelta es la de Unal (1983), anterior al RMR89. Lleva el ajuste por orientación de la labor.")
        tipo2 = st.selectbox("Cable ", list(cb.CABLES))
        cab2 = cb.CABLES[tipo2]
        cc = st.columns(3)
        e2 = cc[0].number_input("Espaciamiento propuesto (m)", 0.5, 4.0, 1.2, 0.1)
        n2 = cc[1].number_input("Cables por taladro ", 1, 6, 2)
        fs2 = cc[2].number_input("FS ", 1.0, 3.0, 1.5, 0.1)
        it = cb.interseccion(span, g2, rmr, cab2["fluencia"], fs2)
        metric_row([("Área (m²)", f"{it.area:.1f}"), ("Peso de la bóveda (t)", f"{it.peso:.0f}"),
                    ("Cable en corona (m)", f"{it.lc_corona:.2f}"), ("Cable en hastiales (m)", f"{it.lc_hastial:.2f}")])
        r2 = cb.block_muerto(e2, it.ht, g2, cab2["fluencia"], cab2["rotura"], int(n2))
        metric_row([("ht Unal (m)", f"{it.ht:.2f}"), ("Block por taladro (t)", f"{r2.block:.2f}"),
                    ("FS fluencia", f"{r2.fs_fluencia:.2f}" if it.ht > 0 else "—"), ("E ec. 102 (m)", f"{it.e_ec102:.2f}")])
        veredicto(r2.fs_fluencia >= fs2, f"FS = {r2.fs_fluencia:.2f}" if it.ht > 0 else "Con RMR 100 Unal no da carga que sostener")
        if it.lc_corona < it.ht:
            st.warning("El cable de la corona es más corto que la altura de perturbación: alargarlo.")
        ver(dibujo3d.interseccion(span, it.lc_corona, it.lc_hastial, e2), "v3_inter",
            "Se dibuja un cruce en cruz de 4 m de alto como referencia; el span es la diagonal entre esquinas.")

    with t3:
        cc = st.columns(2)
        ac = cc[0].slider("Relación a/c", 0.30, 0.80, 0.375, 0.005)
        bolsa = cc[1].number_input("Bolsa de cemento (kg)", 20.0, 50.0, 42.5)
        metric_row([("Agua por bolsa (L)", f"{cb.agua_por_bolsa(ac, bolsa):.2f}"),
                    ("f'c esperado (MPa)", cb.resistencia_lechada(ac))])
        if not 0.35 <= ac <= 0.40:
            st.warning("El rango óptimo del libro es a/c 0.35 a 0.40.")
