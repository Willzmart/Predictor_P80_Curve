import pandas as pd
import streamlit as st

from calculos import shotcrete as sh
from calculos import dibujo3d
from vistas.dibujo import ver
from vistas.dibujo import metric_row, veredicto


def render():
    st.title("Shotcrete vía húmeda")
    t1, t2 = st.tabs(["Diseño de mezcla (ACI)", "Cuantía de refuerzo"])

    with t1:
        cc = st.columns(3)
        fc = cc[0].number_input("f'c (kg/cm²)", 100.0, 600.0, 240.0, 10.0)
        slump = cc[1].selectbox("Slump (pulg)", sh.SLUMP, index=2)
        tmn = cc[2].selectbox("TMN (pulg)", sh.TMN, index=1)
        cc = st.columns(3)
        pe_c = cc[0].number_input("Pe cemento (g/cm³)", 2.5, 3.3, 2.92, 0.01)
        pe_a = cc[1].number_input("Pe agregado (g/cm³)", 2.0, 3.2, 2.63, 0.01)
        bolsa = cc[2].number_input("Bolsa de cemento (kg)", 20.0, 50.0, 42.5, 0.5)
        cc = st.columns(3)
        hum = cc[0].number_input("Humedad (%)", 0.0, 20.0, 4.1, 0.1)
        absor = cc[1].number_input("Absorción (%)", 0.0, 10.0, 1.3, 0.1)
        aire = cc[2].toggle("Con aire incorporado")
        cc = st.columns(2)
        usar_ds = cc[0].toggle("Tengo la desviación estándar (> 30 testigos)")
        ds = cc[1].number_input("DS (kg/cm²)", 1.0, 100.0, 25.0) if usar_ds else None
        cc = st.columns(2)
        adit = cc[0].number_input("Aditivo acelerante (% del cemento)", 0.0, 10.0, 2.0, 0.5)
        dens_ad = cc[1].number_input("Densidad del aditivo (kg/L)", 0.8, 2.0, 1.38, 0.01)

        d = sh.diseno_aci(fc, slump, tmn, pe_c, pe_a, hum, absor, aire, ds, bolsa, adit, dens_ad)
        metric_row([("f'cr (kg/cm²)", f"{d.fcr:.0f}"), ("a/c", f"{d.a_c:.4f}"),
                    ("Agua de diseño (L)", f"{d.agua:.0f}"), ("Aire (%)", f"{d.aire_pct}")])
        st.subheader("Dosificación por m³ (en mina)")
        st.dataframe(pd.DataFrame([
            ["Cemento", f"{d.cemento_kg:.1f} kg", f"{d.bolsas:.2f} bolsas"],
            ["Agregado global (seco)", f"{d.agregado_seco:.1f} kg", f"húmedo: {d.agregado_humedo:.1f} kg"],
            ["Agua efectiva", f"{d.agua_efectiva:.1f} L", f"aporte del agregado: {d.aporte_agua:.1f} L"],
            ["Aditivo acelerante", f"{d.aditivo_kg:.2f} kg", f"{d.aditivo_l:.2f} L"],
        ], columns=["Material", "Cantidad", "Detalle"]), hide_index=True, width="stretch")
        st.info(f"Proporción por bolsa: 1 : {d.prop_agregado:.2f} : {d.agua_por_bolsa:.1f} L de agua "
                f"→ {bolsa:.1f} kg de cemento, {d.prop_agregado * bolsa:.1f} kg de agregado, "
                f"{d.agua_por_bolsa:.1f} L de agua.")

    with t2:
        cc = st.columns(2)
        fc2 = cc[0].number_input("f'c del shotcrete (kg/cm²)", 100.0, 600.0, 210.0, 10.0)
        fy = cc[1].number_input("fy del refuerzo (kg/cm²)", 2000.0, 8000.0, 4200.0, 100.0)
        rb = sh.cuantia_balanceada(fc2, fy)
        metric_row([("β1", f"{sh.beta1(fc2):.2f}"), ("ρ balanceada", f"{rb:.4f}"), ("ρ bal. (%)", f"{rb * 100:.2f} %")])
        st.caption("Con más acero que la cuantía balanceada la falla es frágil; con menos, dúctil.")

        st.subheader("Malla electrosoldada")
        cc = st.columns(2)
        fym = cc[0].number_input("fy de la malla (kg/cm²)", 2000.0, 8000.0, 5000.0, 100.0)
        e = cc[1].number_input("Espesor del shotcrete (cm)", 3.0, 30.0, 7.62, 0.5)
        dd = cc[0].number_input("Peralte efectivo d (cm)", 1.0, 30.0, 7.0, 0.5)
        dal = cc[1].number_input("Ø del alambre (mm)", 2.0, 12.0, 4.88, 0.01)
        n = st.number_input("Alambres por metro", 2, 40, 11)
        m = sh.cuantia_malla(fc2, fym, dd, dal, int(n))
        metric_row([("As mínimo (cm²/m)", f"{m.a_min:.2f}"), ("As real (cm²/m)", f"{m.a_real:.2f}"),
                    ("As máximo (cm²/m)", f"{m.a_max:.2f}")])
        veredicto(m.cumple, m.estado)
        if dd >= e:
            st.warning("El peralte efectivo debe ser menor que el espesor.")
        ver(dibujo3d.panel(e, dd, dal, int(n)), "v3_panel", "Un metro cuadrado de shotcrete; el vertical está a la misma escala.")
