import pandas as pd
import streamlit as st

from comun.macizo import fijo, o_ejemplo
from calculos import cimbras as ci
from calculos.dibujo import Sostenimiento
from vistas import dibujo
from vistas.dibujo import metric_row, veredicto


def render():
    ss = st.session_state
    st.title("Cimbras")
    t1, t2 = st.tabs(["Cimbras rígidas H (Biron)", "Cimbras cedentes Omega"])

    with t1:
        st.caption("Arco semicircular de radio r sobre hastiales rectos de altura h'. "
                   "Carga del techo por Eveling: qt = α·La·γ·a.")
        cc = st.columns(3)
        la = cc[0].number_input("Ancho La (m)", 1.0, 15.0, 3.2, 0.1)
        r = cc[1].number_input("Radio del arco r (m)", 0.5, 8.0, la / 2, 0.05)
        h = cc[2].number_input("Altura del hastial h' (m)", 0.1, 10.0, 1.5, 0.1)
        cc = st.columns(3)
        modo = cc[0].radio("Carga", ["Desde RMR (Cuadro 14)", "Presión directa"])
        gamma = cc[1].number_input("γ (t/m³)", 1.5, 5.0, o_ejemplo("gamma", 2.5), 0.05, disabled=fijo())
        a = cc[2].number_input("Espaciamiento a (m)", 0.3, 3.0, 1.0, 0.1)
        if modo.startswith("Desde"):
            rmr = st.slider("RMR89 ajustado", 0, 100, o_ejemplo("rmr89a", 30), disabled=fijo())
            alfa = ci.alfa_cuadro14(rmr)
            p = alfa * la * gamma
            st.caption(f"α = {alfa} (Cuadro N°14) → presión = {p:.2f} t/m²")
        else:
            p = st.number_input("Presión sobre la cimbra (t/m²)", 0.1, 100.0, float(ss.get("presion_labor", 8.0)))
        acero = st.selectbox("Acero", list(ci.ACEROS_CIMBRA))
        sigma_sf = ci.ACEROS_CIMBRA[acero]

        b = ci.biron(p * a, r, h, sigma_sf)
        metric_row([("qt (t/m)", f"{b.qt:.2f}"), ("Ay = By (t)", f"{b.ay:.2f}"),
                    ("M ec.32 (t·m)", f"{b.m_ec32:.2f}"), ("N = qt·r (t)", f"{b.n_ec34:.2f}")])
        metric_row([("S solo flexión (cm³)", f"{b.s_solo_flexion:.0f}"),
                    ("S con ec. 37 (cm³)", f"{b.s_ec37:.0f}"),
                    ("|M| máx. (t·m)", f"{b.m_max_abs:.2f}"), ("|N| máx. (t)", f"{b.n_max_abs:.2f}")])

        tabla = pd.DataFrame(b.tabla, columns=["Ángulo (°)", "Momento (t·m)", "Normal (t)"])
        st.line_chart(tabla.set_index("Ángulo (°)"))
        with st.expander("Tabla de momentos y normales (Cuadro N°15)"):
            st.dataframe(tabla.round(3), hide_index=True, width="stretch")

        st.subheader("Selección de perfil")
        filas = ci.verificar_perfiles(b, sigma_sf)
        df = pd.DataFrame([{
            "Perfil": f["perfil"], "lb/pie": f["peso"], "F (cm²)": f["F"], "S (cm³)": f["S"],
            "σ (kg/cm²)": round(f["esfuerzo"]), "Uso": f"{f['uso']:.0%}",
            "Cumple (N + M)": "✅" if f["cumple"] else "❌",
            "Cumple (libro, solo M)": "✅" if f["cumple_libro"] else "❌"} for f in filas])
        st.dataframe(df, hide_index=True, width="stretch")
        ok = next((f for f in filas if f["cumple"]), None)
        libro = next((f for f in filas if f["cumple_libro"]), None)
        if ok:
            veredicto(True, f"Perfil más liviano que cumple con fuerza normal + momento: {ok['perfil']}")
        else:
            veredicto(False, "Ningún perfil de la lista cumple: reducir espaciamiento o usar acero de resistencia 52.")
        if libro and (not ok or libro["perfil"] != ok["perfil"]):
            st.info(f"Con el criterio del libro (S ≥ M/σsf, sin la fuerza normal) saldría {libro['perfil']}. "
                    "La ec. 35 del propio libro suma N/F + M/S; la app verifica con ambos términos.")
        st.caption("Perfiles 4H13 y 6H20: Cuadro N°12 del libro. El resto: propiedades AISC de referencia.")
        perfil = (ok or (filas[-1] if filas else None))
        if perfil:
            with st.expander("Ver la cimbra dibujada", expanded=False):
                dibujo.mostrar(Sostenimiento(2 * r, h + r, cimbra=perfil["perfil"].split(" ")[0], cimbra_esp=a,
                                             h_carga=p / gamma, titulo=f"Cimbra {perfil['perfil']} @ {a:.2f} m"), "cimbra")

    with t2:
        st.caption("Criterio de convergencia (minas alemanas), ec. 38 a 40.")
        cc = st.columns(2)
        hp = cc[0].number_input("Profundidad H (m)", 10.0, 5000.0, o_ejemplo("prof", 370.0), 10.0, disabled=fijo())
        m = cc[1].number_input("Espesor del manto / zona disturbada m (m)", 0.5, 50.0, 10.0, 0.5)
        kt = ci.KT[cc[0].selectbox("Relleno de las nervaduras (Kt)", list(ci.KT), index=1)]
        kf = ci.KF[cc[1].selectbox("Roca del techo (Kf)", list(ci.KF), index=3)]
        o = ci.omega(hp, m, kt, kf)
        metric_row([("Convergencia K (%)", f"{o.k:.1f}"), ("Hinchazón K' (%)", f"{o.k_prima:.1f}"),
                    ("Cierre lados Y (%)", f"{o.y:.1f}"), ("K'/K", f"{o.relacion:.2f}" if o.k > 0 else "—")])
        if o.k <= 0:
            st.info("Con esta profundidad y esta roca la fórmula no da convergencia: la cimbra cedente no hace falta por este criterio.")
        else:
            st.success(f"Perfil recomendado: {o.recomendacion}")
        st.dataframe(pd.DataFrame(ci.OMEGAS).T.rename(columns={"peso": "kg/m", "S": "Sección (cm²)", "Sxx": "Sxx (cm³)"}),
                     width="stretch")
        st.caption("La ec. 38 se imprime con 0.666·H; con 0.066·H se obtiene el 81.12 % del ejemplo 7, por eso la app usa 0.066.")
