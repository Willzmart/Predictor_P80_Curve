import pandas as pd
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import cargas as c
from calculos import pernos as p
from calculos import dibujo3d
from calculos.dibujo import Sostenimiento
from vistas.dibujo import ver
from vistas.dibujo import metric_row, num


def render():
    ss = st.session_state
    st.title("Cargas sobre la excavación")
    t1, t2, t3 = st.tabs(["Tensiones in situ", "Carga por clasificación", "Zona plástica (Martin)"])

    # ---------------------------------------------- Tensiones
    with t1:
        col1, col2 = st.columns(2)
        z = col1.number_input("Profundidad Z (m)", 1.0, 5000.0, o_ejemplo("prof", 1000.0), 50.0, disabled=fijo())
        gamma = col2.number_input("Peso específico γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
        metodo_k = st.selectbox("¿Cómo obtengo K = σh/σv?", [
            "Valor conocido", "Poisson: K = ν/(1-ν)", "Sheorey (1994)",
            "Detonación de taladros (Berrocal)"])

        sv = c.tension_vertical(gamma, z)
        if metodo_k == "Valor conocido":
            k = num("K", o_ejemplo("k", 1.5), min_value=0.05, max_value=5.0, step=0.1, disabled=fijo())
        elif metodo_k.startswith("Poisson"):
            nu = num("Relación de Poisson ν", 0.25, min_value=0.01, max_value=0.49, step=0.01)
            k = c.k_poisson(nu)
        elif metodo_k.startswith("Sheorey"):
            eh = num("Módulo de deformación horizontal Eh (GPa)", 30, min_value=1.0, step=5.0)
            k = c.k_sheorey(eh, z)
        else:
            cc = st.columns(3)
            D = cc[0].number_input("Eje sub vertical D (m)", 0.01, 10.0, 0.98)
            d = cc[1].number_input("Eje sub horizontal d (m)", 0.01, 10.0, 0.48)
            alfa = cc[2].number_input("Ángulo α (°)", 0.0, 90.0, 74.0)
            dt = c.metodo_detonacion_taladros(d, D, alfa, gamma, z)
            k, sv = dt.k, dt.sigma_v
            st.caption(f"Factor de ajuste FA = {dt.fa:.3f} aplicado a σv.")

        s1, s2, direc = c.tensiones_principales(sv, k)
        metric_row([("K", f"{k:.2f}"), ("σv (MPa)", f"{sv:.2f}"), ("σh (MPa)", f"{k * sv:.2f}")])
        st.info(f"σ1 = {s1:.2f} MPa ({direc}) · σ2 = {s2:.2f} MPa")

        st.subheader("Problemas por tensiones (Barton et al., 1974)")
        sci = st.number_input("Resistencia a compresión de roca intacta σci (MPa)", 1.0, 400.0, o_ejemplo("ucs", 170.0), disabled=fijo())
        r, clase, desc = c.clase_tensiones(sci, s1)
        (st.error if clase in "DE" else st.warning if clase == "C" else st.success)(
            f"σci/σ1 = {r:.2f} → Clase {clase}: {desc}")

        if st.button("Usar σ1 y σ2 en la zona plástica", width="stretch"):
            ss.sigma_1, ss.sigma_2 = s1, s2
            ss.sigma_ci = sci
            st.toast("Tensiones guardadas")

    # ---------------------------------------------- Clasificación
    with t2:
        col1, col2, col3 = st.columns(3)
        ancho = col1.number_input("Ancho de la labor (m)", 1.0, 30.0, 4.0, 0.5)
        gamma2 = col2.number_input("γ (t/m³) ", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
        esp = col3.number_input("Espaciamiento del soporte a (m)", 0.3, 5.0, 1.0, 0.1)

        entrada = st.radio("Dato geomecánico disponible", ["RMR", "Q", "Ambos"], horizontal=True)
        rmr = q = None
        if entrada in ("RMR", "Ambos"):
            rmr = st.slider("RMR76 con ajuste por orientación", 0, 100, o_ejemplo("rmr76a", 49), disabled=fijo())
        if entrada in ("Q", "Ambos"):
            q = st.number_input("Q de Barton", 0.001, 1000.0, o_ejemplo("q", 1.75), format="%.3f", disabled=fijo())
        if q is None:
            q = c.q_desde_rmr(o_ejemplo("rmr76", rmr))
            st.caption(f"Q estimado desde el RMR76 básico: e^((RMR76-44)/9) = {q:.2f}")
        if rmr is None:
            st.caption("Sin RMR: Eveling usa α según la calidad de roca elegida.")

        cj = st.columns(2)
        jn = cj[0].selectbox("Jn (familias de juntas)", [0.5, 1, 2, 3, 4, 6, 9, 12, 15, 20], index=6)
        jr = cj[1].selectbox("Jr (rugosidad)", [0.5, 1, 1.5, 2, 3, 4], index=4)
        exp_libro = st.toggle("Barton con Q^(+1/3), como en el libro", value=False,
                              help="La expresión original de Barton et al. (1974) es "
                                   "Pr = 2·Jn^0.5·Q^(-1/3)/(3·Jr). El ejemplo 3 del libro usa +1/3.")

        if rmr is not None:
            alfa_ev = c.alfa_desde_rmr(rmr)
        else:
            alfa_ev = {"Buena": 0.25, "Regular": 0.5, "Mala": 1.0, "Muy mala": 2.0}[
                st.selectbox("Calidad de roca (Eveling)", ["Buena", "Regular", "Mala", "Muy mala"], 1)]

        ev, pt = c.eveling(alfa_ev, ancho, gamma2, esp)
        filas = [ev]
        if rmr is not None:
            filas.append(c.unal_rmr(rmr, ancho, gamma2, esp))
        filas.append(c.barton_q(q, jn, jr, esp, exponente_libro=exp_libro))

        df = pd.DataFrame([{
            "Método": f.metodo,
            "Altura h (m)": None if f.altura is None else round(f.altura, 2),
            "Presión (t/m²)": round(f.presion, 2),
            "Carga lineal (t/m)": round(f.carga_lineal, 2)} for f in filas])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f"Eveling: α = {alfa_ev:.2f} · Peso total de la zona perturbada Pt = {pt:.2f} t "
                   f"· Calidad según Q: {c.clase_q(q)}")
        st.bar_chart(df.set_index("Método")["Presión (t/m²)"], horizontal=True)

        elegido = st.selectbox("Carga que paso al diseño de pernos", df["Método"])
        hq = next(f for f in filas if f.metodo == elegido).presion / gamma2
        ver(dibujo3d.labor(Sostenimiento(ancho, ancho, h_carga=hq)), "v3_carga",
            f"Altura de roca equivalente a la carga elegida: {hq:.2f} m. El alto de la labor se dibuja igual al ancho.")
        if st.button("Usar esta carga", width="stretch"):
            fila = next(f for f in filas if f.metodo == elegido)
            ss.peso_t_m = fila.presion * ancho  # t por metro de avance
            st.toast(f"Peso a sostener = {ss.peso_t_m:.2f} t/m")

    # ---------------------------------------------- Martin
    with t3:
        st.caption("Martin et al. (1998): sección con bóveda semicircular de radio B/2.")
        col1, col2 = st.columns(2)
        s1m = col1.number_input("σ1 (MPa)", 0.1, 200.0, float(ss.sigma_1))
        s2m = col2.number_input("σ2 (MPa)", 0.0, 200.0, float(ss.sigma_2))
        if s2m > s1m:
            st.warning("σ2 es mayor que σ1: se intercambian, porque σ1 es siempre el mayor.")
            s1m, s2m = s2m, s1m
        sci_m = col1.number_input("σci (MPa)", 1.0, 400.0, o_ejemplo("ucs", 110.0) if fijo() else float(ss.get("sigma_ci", 110.0)), disabled=fijo())
        gamma_m = col2.number_input("γ (t/m³)  ", 1.5, 5.0, o_ejemplo("gamma", 2.7), 0.05, disabled=fijo())
        b = col1.number_input("Ancho B (m)", 1.0, 30.0, 4.0, 0.5)
        h = col2.number_input("Altura H (m)", 1.0, 30.0, 4.0, 0.5)
        try:
            m = c.martin_zona_plastica(s1m, s2m, sci_m, b, h, gamma_m)
        except ValueError as e:
            st.error(str(e))
            return
        metric_row([("σmax (MPa)", f"{m.sigma_max:.1f}"), ("a (m)", f"{m.a:.2f}"), ("Rf (m)", f"{m.rf:.2f}")])
        metric_row([("Sobreexcavación (m)", f"{m.sobreexcavacion:.2f}"),
                    ("Peso (t/m)", f"{m.peso_por_metro:.2f}"),
                    ("Perno mínimo (m)", f"{m.long_min_perno:.2f}")])
        ver(dibujo3d.labor(Sostenimiento(b, h, rf=m.rf, a_eq=m.a)), "v3_martin")
        if st.button("Usar peso y longitud en el diseño de pernos", width="stretch"):
            ss.peso_t_m = m.peso_por_metro
            ss.long_min_perno = m.long_min_perno
            st.toast("Guardado para el módulo de pernos")
