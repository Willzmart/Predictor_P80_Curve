import pandas as pd
import streamlit as st

from calculos import vibraciones as v
from comun import macizo
from comun.macizo import fijo, o_ejemplo
from comun.memoria import tabla
from nucleo import dano
from nucleo import evidencia as ev
from calculos import dibujo3d
from vistas.dibujo import ver
from vistas.dibujo import metric_row


def render():
    ss = st.session_state
    st.title("Vibraciones y carga operante máxima")
    t1, t2, t3, t4 = st.tabs(["Velocidad crítica", "Ley de atenuación", "Carga operante máxima", "Campo cercano"])

    with t1:
        modo = st.radio("σci", ["Martillo Schmidt", "Dato de laboratorio"], horizontal=True, index=int(macizo.definido()))
        cc = st.columns(2)
        if modo == "Martillo Schmidt":
            ir = cc[0].number_input("Índice de rebote IR", 5.0, 80.0, 24.63, 0.01)
            g = cc[1].number_input("γ (kN/m³)", 15.0, 40.0, 26.46, 0.01)
            sci = v.sigma_ci_schmidt(ir, g)
        else:
            sci = cc[0].number_input("σci (MPa)", 1.0, 400.0, o_ejemplo("ucs", 143.0), disabled=fijo())
        cc = st.columns(3)
        rmr = cc[0].number_input("RMR89 básico", 0, 100, o_ejemplo("rmr", 40), disabled=fijo(), help="Con tu macizo definido, el Q y el GSI vienen de ahí. El ejemplo del libro usa el mismo RMR en las dos correlaciones.")
        q_txt = cc[1].text_input("Q (vacío = desde RMR)", f"{macizo.actual()['q']:.3f}" if macizo.definido() else "", disabled=fijo())
        gsi_txt = cc[2].text_input("GSI (vacío = RMR − 5)", str(macizo.actual()["gsi"]) if macizo.definido() else "", disabled=fijo())
        dd = st.slider("Factor de daño D", 0.0, 1.0, 0.0, 0.1)
        try:
            q = float(q_txt) if q_txt.strip() else None
            gsi = float(gsi_txt) if gsi_txt.strip() else None
        except ValueError:
            st.warning("Q o GSI no son números: se estiman desde el RMR.")
            q = gsi = None
        r = v.vcrit_desde_campo(sci, rmr, q, gsi, dd)
        metric_row([("σci (MPa)", f"{r.sigma_ci:.2f}"), ("Q", f"{r.q:.2f}"), ("Vp (m/s)", f"{r.vp:.0f}")])
        metric_row([("GSI", f"{r.gsi:.0f}"), ("Erm (MPa)", f"{r.erm:,.0f}"), ("Ei (GPa)", f"{r.ei:.2f}")])
        st.metric("Velocidad crítica Vcrit (mm/s)", f"{r.vcrit:.1f}")
        st.dataframe(pd.DataFrame([{"Nivel": f"{f}·Vcrit", "VPP (mm/s)": round(f * r.vcrit), "Efecto": t}
                                   for f, t in v.CRITERIO_DANO]), hide_index=True, width="stretch")
        if st.button("Usar Vcrit en la carga operante", width="stretch"):
            ss.vcrit = r.vcrit
            st.toast(f"Vcrit = {r.vcrit:.0f} mm/s")

    with t2:
        st.caption("Pega o edita tus registros: VPP (mm/s), carga por retardo Q' (kg) y distancia d (m).")
        df0 = pd.DataFrame(v.DATA_EJEMPLO_14, columns=["VPP (mm/s)", "Q' (kg)", "d (m)"])
        df = tabla("vib", lambda: df0, num_rows="dynamic", width="stretch")
        df = df.dropna()
        df = df[(df["VPP (mm/s)"] > 0) & (df["Q' (kg)"] > 0) & (df["d (m)"] > 0)]
        if len(df) >= 3:
            dr = [v.distancia_reducida(d, q) for q, d in zip(df["Q' (kg)"], df["d (m)"])]
            aj = v.ajustar_atenuacion(list(df["VPP (mm/s)"]), dr)
            metric_row([("K", f"{aj.k:.1f}"), ("α", f"{aj.alfa:.3f}"), ("R²", f"{aj.r2:.3f}"), ("Registros", aj.n)])
            graf = pd.DataFrame({"DR": dr, "VPP medida": df["VPP (mm/s)"].values})
            graf["VPP ajustada"] = [aj.k * x ** aj.alfa for x in dr]
            st.scatter_chart(graf.sort_values("DR"), x="DR", y=["VPP medida", "VPP ajustada"])
            st.caption("Ajuste potencial por mínimos cuadrados en log-log. Con los 17 registros del ejemplo 14 "
                       "resulta K ≈ 1171 y α ≈ −1.65; el libro reporta K = 861.94 y α = −1.539.")
            if st.button("Usar K y α en la carga operante", width="stretch"):
                ss.k_vib, ss.alfa_vib = aj.k, aj.alfa
                st.toast("K y α guardados")
            dv = dano.ajuste_devine(df.to_numpy(float))
            if dv:
                st.markdown("**La misma data con raíz cuadrada** (la forma que usa el secuenciamiento de la malla)")
                metric_row([("K", f"{dv['K']:.1f}"), ("β", f"{dv['beta']:.3f}"), ("R²", f"{dv['r2']:.3f}"),
                            ("Rango (m)", f"{dv['dmin']:.0f}–{dv['dmax']:.0f}")])
                if st.button("Usar en la malla (carga máxima por retardo)", width="stretch"):
                    ss.devine = dict(K=dv["K"], beta=dv["beta"])
                    st.toast("Ley enviada al secuenciamiento")
                st.caption("Vale dentro del rango de distancias medido. A menos de unos 3 m la distancia escalada deja de servir: usa «Campo cercano».")
        else:
            st.info("Se necesitan al menos 3 registros.")
        with st.expander("Ley publicada para abanicos en tajeo, si todavía no tienes registros"):
            L = ev.LEY_ABANICO
            st.write(f"VPP = {L['K']} · (R/√Q)^(−{L['beta']}), con 17 voladuras en la mina Rampura Agucha (mineral con σci de 35 MPa, taladros de 102 mm).")
            cc = st.columns(2)
            ra = cc[0].number_input("Distancia R (m)", 1.0, 500.0, 40.0, key="ab_r")
            qa = cc[1].number_input("Carga por retardo Q (kg)", 0.1, 1000.0, 50.0, key="ab_q")
            st.metric("VPP estimada (mm/s)", f"{L['K'] * (ra / qa ** .5) ** -L['beta']:.1f}")
            if not (L["rmin"] <= ra <= L["rmax"] and L["qmin"] <= qa <= L["qmax"]):
                st.warning(f"Fuera de lo medido: {L['rmin']:.0f} a {L['rmax']:.0f} m y {L['qmin']:.0f} a {L['qmax']:.0f} kg por retardo.")
            st.caption("Vishwakarma y otros (ISEE). Es de otra mina: reemplázala con tus mediciones.")
            if st.button("Usar en la malla como referencia", width="stretch"):
                ss.devine = dict(K=L["K"], beta=L["beta"])
                st.toast("Ley enviada al secuenciamiento")

    with t3:
        cc = st.columns(3)
        vc = cc[0].number_input("Vcrit (mm/s)", 1.0, 10000.0, float(ss.get("vcrit", 559.64)))
        k = cc[1].number_input("K", 1.0, 10000.0, float(ss.get("k_vib", 861.94)))
        alfa = cc[2].number_input("α (negativo)", -5.0, -0.1, float(ss.get("alfa_vib", -1.539)), 0.001, format="%.3f")
        cc = st.columns(2)
        d = cc[0].number_input("Distancia d (m)", 0.1, 50.0, 2.0, 0.1,
                               help="En frentes: mitad del ancho de la labor (arranque al hastial).")
        fac = cc[1].slider("Factor sobre Vcrit", 0.25, 1.4, 1.0, 0.05)
        q = v.carga_operante_maxima(vc * fac, d, k, alfa)
        st.metric("Carga operante máxima Q'max (kg por retardo)", f"{q:.2f}")
        if q < .05:
            st.error("Con ese límite y esa distancia casi no se puede disparar nada. Revisa Vcrit.")
        filas = []
        for qq in [max(round(q * f, 2), .001) for f in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)]:
            vp = v.vpp(k, alfa, d, qq)
            filas.append({"Q' (kg)": qq, "DR": round(v.distancia_reducida(d, qq), 3), "VPP (mm/s)": round(vp, 1),
                          "¿≤ Vcrit?": "✅" if vp <= vc * fac + 1e-6 else "❌"})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        ss.qmax = q
        ver(dibujo3d.superficie_vpp(k, alfa, vc * fac, d, q), "v3_vpp", "La superficie se corta en 4 veces el límite.")

    with t4:
        st.caption("Calibra K y α de Holmberg–Persson con geófonos cerca de los taladros: PPV, carga lineal, longitud de la carga y "
                   "distancia perpendicular, con el geófono frente al centro de la carga. La tabla empieza vacía.")
        col = ["VPP (mm/s)", "Carga lineal (kg/m)", "Longitud de carga (m)", "Distancia (m)"]
        dc = tabla("hp", lambda: pd.DataFrame(columns=col, dtype=float), num_rows="dynamic", width="stretch",
                   column_config={c: st.column_config.NumberColumn(min_value=0.0) for c in col}).dropna()
        a = dano.ajuste_campo_cercano(dc.to_numpy(float))
        m = macizo.datos()
        st.write(f"En uso en toda la app: **K = {m['hp_k']:.0f}**, **α = {m['hp_a']:.2f}**.")
        if a is None:
            st.info("Se necesitan al menos 3 registros con distancias o cargas distintas.")
        else:
            metric_row([("K", f"{a['K']:.0f}"), ("α", f"{a['alpha']:.3f}"), ("R²", f"{a['r2']:.3f}"), ("Registros", a["n"])])
            ok = 50 <= a["K"] <= 2000 and 0.3 <= a["alpha"] <= 1.5
            st.caption(f"Válido entre {a['rmin']:.2f} y {a['rmax']:.2f} m del taladro."
                       + ("" if ok else " El ajuste sale del rango que admite la app (K 50–2000, α 0.3–1.5): revisa los registros."))
            if st.button("Usar en la malla y en el daño", width="stretch", disabled=not ok):
                macizo.poner(hp_k=a["K"], hp_a=a["alpha"])
                st.rerun()
