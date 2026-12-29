import pandas as pd
import streamlit as st

from comun.macizo import actual, fijo, o_ejemplo, sigma_t
from calculos import taladros_largos as tl
from calculos import dibujo3d
from vistas.dibujo import ver
from vistas.dibujo import metric_row


def render():
    ss = st.session_state
    st.title("Taladros largos en vetas angostas")
    t1, t2, t3, t4 = st.tabs(["Slot", "Secuencia de salida", "Burden y espaciamiento", "Carga (LCOU) y Kuz-Ram"])

    with t1:
        cc = st.columns(3)
        phi1 = cc[0].number_input("Ø producción (mm)", 38.0, 165.0, 64.0) / 1000
        phi2 = cc[1].number_input("Ø rimadora (pulg)", 3.0, 12.0, 6.0, 0.5) * tl.PULG
        n_al = cc[2].number_input("Taladros de alivio", 1, 20, 8)
        cc = st.columns(3)
        lt = cc[0].number_input("Longitud del taladro (m)", 2.0, 40.0, 10.0, 0.5)
        rho = cc[1].number_input("Densidad de roca (t/m³)", 1.5, 5.0, 2.6, 0.05)
        rws = cc[2].number_input("RWS (% ANFO)", 50.0, 200.0, 110.0, 5.0) / 100
        cc = st.columns(3)
        rmr = cc[0].number_input("RMR89 básico", 0, 100, o_ejemplo("rmr", 55), disabled=fijo())
        rqd = cc[1].number_input("RQD (%)", 0.0, 100.0, o_ejemplo("rqd", 55.6), disabled=fijo())
        desv = cc[2].number_input("Desviación (mm/m)", 0.0, 50.0, 10.0) / 1000
        emb = cc[0].number_input("Error de emboquille (mm)", 0.0, 100.0, 20.0) / 1000
        b1_txt = cc[1].text_input("Burden 1ra sección (vacío = 1.5·Ø3)", "")
        try:
            b1 = float(b1_txt) if b1_txt.strip() else None
        except ValueError:
            b1 = None
        try:
            s = tl.diseno_slot(phi1, phi2, int(n_al), lt, rho, rmr, rqd, rws, desv, emb, b1=b1)
        except ValueError as e:
            s = None
            st.error(str(e))
        if s:
            metric_row([("Avance con 1 alivio (m)", f"{s.l_un_alivio:.2f}"), ("Ø equivalente (m)", f"{s.phi3:.3f}"),
                        ("Avance con Ø3 (m)", f"{s.l_equivalente:.2f}"), ("Error de perforación (m)", f"{s.ep:.2f}")])
            metric_row([("CE Ashby (kg/m³)", f"{s.ce:.3f}"), ("c sueca", f"{s.c:.3f}"),
                        ("q1 (kg/m)", f"{s.q1:.2f}"), ("Carga/taladro (kg)", f"{s.carga_taladro:.1f}")])
            st.dataframe(pd.DataFrame([{"Sección": x.n, "Abertura Ah (m)": round(x.abertura, 2),
                                        "Burden B (m)": round(x.burden, 2), "Burden práctico B' (m)": round(x.practico, 2)}
                                       for x in s.secciones]), hide_index=True, width="stretch")
            ver(dibujo3d.slot(s, phi1, phi2, int(n_al), lt), "v3_slot", "La posición de los alivios es ilustrativa. Los taladros usan el burden práctico B'.")
            if s.l_equivalente < lt:
                st.info(f"Con {n_al} alivios el avance teórico es {s.l_equivalente:.1f} m; el resto se compensa "
                        "con la secuencia de salida (pestaña siguiente).")
            st.caption("Taco = 10·Ø1. La carga se calcula con B y la malla se marca con B' = B − Ep. "
                       "El ejemplo 15 escribe √6 alivios pero su Ø3 = 0.43 m corresponde a 8.")
            ss.ce_tl = s.ce

    with t2:
        cc = st.columns(3)
        rmr2 = cc[0].number_input("RMR89 básico ", 0, 100, o_ejemplo("rmr", 55), disabled=fijo())
        lt2 = cc[1].number_input("Longitud (m) ", 1.0, 40.0, 10.0, 0.5)
        n = cc[2].number_input("Taladros del arranque", 1, 12, 5)
        cc = st.columns(2)
        serie = cc[0].radio("Serie Exanel", ["LP", "MS"], horizontal=True)
        cons = cc[1].toggle("Conservador (número superior)", value=True)
        sec = tl.secuencia_arranque(rmr2, lt2, int(n), serie, cons)
        st.metric("Tiempo mínimo entre taladros (ms)", f"{lt2 * tl.ms_por_metro(rmr2):.0f}")
        st.dataframe(pd.DataFrame([{"Taladro": f["taladro"], "Tiempo objetivo (ms)": f["objetivo_ms"],
                                    f"Exanel {serie} N°": f["numero"], "Retardo (ms)": f["retardo_ms"]} for f in sec]),
                     hide_index=True, width="stretch")
        st.caption("Cuadro N°32 (ms/m por RMR) y Cuadro N°33 (Exanel). Cada taladro sale al menos el tiempo "
                   "mínimo después del anterior. Recomendación del libro: 3 cebos de la misma numeración por taladro.")

    with t3:
        st.subheader("Konya")
        cc = st.columns(3)
        di = cc[0].number_input("Ø de la carga (pulg)", 1.0, 8.0, 2.5, 0.1)
        rhoe = cc[1].number_input("ρ explosivo (g/cm³)", 0.5, 1.6, 0.85, 0.01)
        rhor = cc[2].number_input("ρ roca (g/cm³)", 1.5, 5.0, 2.6, 0.05)
        bk = tl.burden_konya(di, rhoe, rhor)
        metric_row([("Burden (m)", f"{bk:.2f}"), ("Espaciamiento 1.25B (m)", f"{1.25 * bk:.2f}"),
                    ("Taco roca competente (m)", f"{bk:.2f}")])
        st.subheader("Pearse")
        cc = st.columns(4)
        kv = cc[0].number_input("Kv", 0.7, 1.0, 0.8, 0.05)
        dmm = cc[1].number_input("Ø perforación (mm)", 30.0, 200.0, 64.0)
        pd_ = cc[2].number_input("Presión de detonación (kg/cm²)", 1000.0, 300000.0, 50000.0, 1000.0)
        rt = cc[3].number_input("Resistencia a tracción (kg/cm²)", 0.0, 600.0, round(sigma_t(actual()) * 10.197, 1) if fijo() else 100.0, disabled=fijo())
        st.metric("Burden Pearse (m)", f"{tl.burden_pearse(kv, dmm, pd_, rt):.2f}")
        st.subheader("Langefors")
        cc = st.columns(4)
        prp = cc[0].number_input("PRP", 1.0, 1.4, 1.0, 0.05)
        c = cc[1].number_input("c", 0.2, 1.0, 0.4, 0.05)
        f = cc[2].selectbox("Fijación f'", [1.0, 0.9, 0.85])
        sb = cc[3].number_input("S/B", 0.8, 2.0, 1.25, 0.05)
        bl, cp = tl.burden_langefors(dmm, rhoe, prp, c, f, sb)
        metric_row([("Burden máximo (m)", f"{bl:.2f}"), ("c' subterráneo", f"{cp:.2f}")])
        st.caption("Puntos de partida: el burden se ajusta a la carga operante máxima de la roca.")

    with t4:
        cc = st.columns(3)
        qmax = cc[0].number_input("Q'max por retardo (kg)", 0.1, 100.0, float(round(ss.get("qmax", 2.02), 2)))
        lt3 = cc[1].number_input("Longitud del taladro (m)  ", 1.0, 40.0, 10.0, 0.5)
        taco = cc[2].number_input("Taco (m)", 0.0, 5.0, 0.64, 0.01)
        tipo = st.radio("Explosivo", ["Cartuchos (emulsión)", "ANFO"], horizontal=True)
        if tipo.startswith("Cart"):
            cc = st.columns(2)
            pc = cc[0].number_input("Peso por cartucho (kg)", 0.05, 5.0, 0.27, 0.01)
            lc = cc[1].number_input("Longitud del cartucho (cm)", 5.0, 100.0, 30.48) / 100
            r = tl.lcou_cartuchos(qmax, pc, lc, lt3, taco)
            st.metric("Cartuchos por tramo", r.cartuchos)
            rws_pct = 100.0
        else:
            dt = st.number_input("Ø del tubo / taladro (cm)", 2.0, 15.0, 5.1)
            r = tl.lcou_anfo(qmax, dt, lt3, taco)
            rws_pct = 110.0
        metric_row([("LCOU libre (m)", f"{r.lcou_libre:.2f}"), ("LCOU confinado (m)", f"{r.lcou:.2f}"),
                    ("Tramos + DECK 0.30 m", r.tramos), ("Carga del taladro (kg)", f"{r.carga_taladro:.1f}")])
        st.caption("Cada tramo de LCOU lleva su propio detonador con un retardo distinto.")
        st.subheader("Fragmentación (Kuz-Ram)")
        cc = st.columns(3)
        ce = cc[0].number_input("CE / Kt (kg/m³)", 0.05, 3.0, min(max(float(round(ss.get("ce_tl", 0.35), 3)), 0.05), 3.0))
        qe = cc[1].number_input("Qe = q1·Lc (kg)", 0.1, 500.0, min(max(float(round(r.q_lineal * max(lt3 - taco, 0.0), 1)), 0.1), 500.0))
        rws_in = cc[2].number_input("RWS (%)", 50.0, 200.0, rws_pct)
        a = tl.factor_roca_a(ce)
        x = tl.kuz_ram(a, ce, qe, rws_in)
        objetivo = st.number_input("Tamaño máximo aceptado por la operación (cm)", 1.0, 200.0, 20.0)
        metric_row([("Factor de roca A", f"{a:.2f}"), ("Tamaño medio X50 (cm)", f"{x:.2f}")])
        (st.success if x <= objetivo else st.warning)(
            f"X50 = {x:.1f} cm {'≤' if x <= objetivo else '>'} {objetivo:.0f} cm de la operación")
        st.caption(f"Usa Kt^(−0.8), la forma de Kuznetsov: más explosivo da fragmentos más chicos. El libro imprime Kt^(+0.8), con lo que saldría {tl.kuz_ram(a, ce, qe, rws_in, True):.1f} cm. "
                   "X50 es el tamaño medio: la mitad de la roca queda más gruesa." + (" Con menos de 0.1 kg/m³ el factor A no es válido." if ce < .1 else ""))
