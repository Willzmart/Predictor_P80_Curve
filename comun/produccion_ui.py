"""Agua en los taladros, control de carga por retardo, retardos del arranque, calculadoras del libro y paso de la geometría a «Tajeo y labores»."""
import pandas as pd
import streamlit as st

from calculos import dibujo3d
from calculos import taladros_largos as tl
from comun.macizo import actual, fijo, o_ejemplo, sigma_t
from core.common import AGUA_MALLA, explosivo_apto, problemas_agua
from vistas.dibujo import metric_row, ver

ss = st.session_state


# ================================================================ AGUA
def agua(labor, cost):
    """Pregunta por el agua antes de elegir explosivos. Devuelve el estado que usa `apto` en cada selector."""
    with st.sidebar.expander("Agua en los taladros", expanded=False):
        cond = st.selectbox("Cómo están los taladros", AGUA_MALLA, key="ag_cond", help="Míralo después de soplarlos: seco, paredes mojadas, agua que se queda en el fondo o agua que sale o corre.")
        k = AGUA_MALLA.index(cond)
        A = dict(cond=cond, k=k, hw=0.0, cambiar=False, cambios=[], avisos=[], seco=dict(cost))
        if k == 2:
            A["hw"] = st.number_input("Agua en el fondo del taladro (m)", 0.1, 60.0, 1.0, 0.1, key="ag_hw")
        if k > 1:
            A["cambiar"] = st.toggle("Cambiar automáticamente al explosivo apto", True, key="ag_auto", help="La malla se calcula con el explosivo que resiste el agua. Apágalo para ver la malla con el que elegiste.")
            p = st.number_input("Explosivo resistente (US$/kg)", 0.0, 50.0, float(cost["exp"]), 0.1, key=f"ag_us{cost['exp']}", help="Se usa solo si la app cambia el explosivo. Pon tu precio: la emulsión suele costar más que el ANFO.")
            A["precio"] = p
    ss["agua_malla"] = [cond, A["hw"]]
    return A


def apto(ex, A, cost, abajo, principal=True):
    """El explosivo que se usa en la malla con esa agua."""
    P = problemas_agua(ex, A["cond"], abajo)
    if not P:
        return ex
    if A["cambiar"] and any(g for _, g in P):
        n = explosivo_apto(ex)
        A["cambios"].append((ex, n))
        if principal:
            cost["exp"] = A["precio"]
        st.caption(f"Por el agua, la malla usa **{n.name}** (ρ = {n.rho:.2f} g/cm³).")
        return n
    A["avisos"] += [t for t, _ in P]
    return ex


def _fila(nombre, ex, r):
    S = r.summary
    f = {"Caso": nombre, "Explosivo": ex, "Taladros": len(r.holes), "Perforación (m)": round(float(r.holes.L.sum())), "Explosivo (kg)": round(float(r.holes.kg.sum())), "Factor de carga (kg/m³)": round(S["Factor de carga (kg/m³)"], 2)}
    for a, b in (("Costo por metro de avance (US$/m)", "Costo (US$/m)"), ("Costo por tonelada (US$/t)", "Costo (US$/t)")):
        if a in S and "Costo (US$/m)" not in f:
            f[b] = round(S[a], 2)
    return f


def comparar(A, res, correr, cost, labor):
    """Bajo los avisos: qué cambió por el agua, comparación con el caso seco y cómo cargar."""
    if not A["k"]:
        return
    for t in dict.fromkeys(A["avisos"]):
        st.error(t) if A["k"] > 1 else st.warning(t)
    with st.expander(f"Agua en los taladros: {A['cond'].lower()}", expanded=bool(A["cambios"])):
        if A["cambios"]:
            try:
                s, w = correr({id(n): v for v, n in A["cambios"]}, A["seco"]), correr({}, cost)
                T = pd.DataFrame([_fila("Seco", " y ".join(dict.fromkeys(v.name for v, _ in A["cambios"])), s), _fila("Con agua", " y ".join(dict.fromkeys(n.name for _, n in A["cambios"])), w)])
                st.dataframe(T, hide_index=True, width="stretch")
                if abs(cost["exp"] - A["seco"]["exp"]) < 1e-9:
                    st.warning(f"Los dos casos usan {cost['exp']:.2f} US$/kg. Pon el precio real del explosivo resistente en «Agua en los taladros» antes de comparar costos.")
                st.caption("Las dos mallas salen del mismo criterio y las mismas dimensiones; solo cambia el explosivo. Taladros, metros y kilos son de toda la malla dibujada, sin el ajuste por juntas. "
                           "Cambiar el producto sin recalcular la malla la deja sobrecargada.")
            except Exception as x:  # noqa: BLE001
                st.caption(f"No se pudo calcular el caso seco para comparar: {x}")
        elif res.p.get("kg_fondo"):
            st.markdown(f"**Carga combinada:** {res.p['kg_fondo']:.0f} kg de explosivo resistente en el fondo y el resto con el de la malla. Bombea el agua que quede arriba de la emulsión antes de echar el ANFO: "
                        "al cargar, la emulsión empuja el agua hacia arriba.")
        for t in consejos(A["k"], A["abajo"], A["arriba"], labor):
            st.markdown("- " + t)


def consejos(k, abajo, arriba, labor):
    o = ["Limpia cada taladro con aire antes de cargar. En la mina Westmin, al cargar emulsión sin limpiar, los taladros no rompieron hasta el fondo por el lodo (Thorpe, 1994)."]
    if k == 1:
        return o + ["Con ANFO, carga y dispara en el mismo turno: el agua lo degrada con las horas."]
    if abajo:
        o += ["No pongas el cebo donde se mezclan agua y explosivo. Con 150 mm de agua y el cebo al fondo, ninguna mezcla con 40 % o menos de emulsión detonó; con 50 % sí (Schettler y Brashear, 1996).",
              "Sujeta los cebos: tienden a flotar sobre la emulsión que sube (Thorpe, 1994).", "Llena desde el fondo, con la manguera dentro de la emulsión, para sacar el agua y no atraparla."]
    if arriba:
        o += ["En taladros hacia arriba usa una emulsión hecha para quedarse en el taladro y un tubo de purga hasta el fondo. Si el tubo se tapa, el aire comprimido bota la carga (Thorpe, 1994).",
              "Si el agua chorrea, desvíala con un taladro de drenaje cercano antes de cargar, y carga ese taladro al final."]
    if labor == "Avance":
        o += ["Emulsión bombeable en vez de cartuchos: en Atacama Kozan (galería de 5 × 4 m, taladros de 3.8 m) la carga bajó de 76 a 43 min y el avance subió de 88 a 94 %. Las primeras pegas dieron 83 %, "
              "mientras el personal aprendía (Segura y otros, 2026). Compararon contra ANFO, no contra cartuchos."]
    if k == 3:
        o += ["Reduce el tiempo entre cargar y disparar, y revisa en la ficha técnica las horas de resistencia al agua de tu producto."]
    return o


# ================================================================ CONTROLES DEL LIBRO QUE USA LA MALLA
def lcou(res, ex, D_mm):
    """Longitud de carga por taladro que respeta la carga máxima por retardo."""
    h = res.holes[res.holes.grupo >= 0]
    with st.expander("Largo de carga por retardo (LCOU)"):
        c = st.columns(3)
        q0 = float(round(ss.get("qmax", 0) or 0, 2))
        Q = c[0].number_input("Carga máxima por retardo (kg)", 0.1, 2000.0, q0 if q0 >= .1 else 25.0, help="Viene de «Vibraciones» si ya la calculaste ahí.")
        L = c[1].number_input("Largo del taladro (m)", 1.0, 100.0, float(round(min(max(h.L.max(), 1.), 100.), 1)))
        T = c[2].number_input("Taco de boca (m)", 0.0, 20.0, float(round(min(h.Lt.median(), 20.), 2)))
        try:
            r = tl.lcou_anfo(Q, D_mm / 10, L, T, rho=ex.rho) if ex.granel or ex.w_cart <= 0 else tl.lcou_cartuchos(Q, ex.w_cart, ex.L_cart, L, T)
        except (ZeroDivisionError, ValueError) as x:
            return st.caption(f"No se puede calcular con estos datos: {x}")
        hoy = max((s1 - s0) * q for v in h.cargas for s0, s1, q in v) if len(h) else 0.0
        metric_row([("Largo de cada carga (m)", f"{min(r.lcou, L - T):.2f}"), ("Cargas por taladro", r.tramos), ("Carga del taladro (kg)", f"{r.carga_taladro:.1f}"), ("Hoy, la carga más grande (kg)", f"{hoy:.1f}")])
        if q0 < .1 and Q == 25.0:
            st.caption("25 kg es solo un número de partida: calcula tu límite en «Vibraciones» o escríbelo aquí para comparar.")
        elif hoy > Q * 1.02:
            st.warning(f"Tu malla tiene cargas de {hoy:.0f} kg y el límite es {Q:.0f} kg. Apaga «Carga continua en toda la longitud del taladro» en «Parámetros del esquema» y pon {Q:.0f} kg como carga máxima por sección.")
        else:
            st.success("Ninguna carga de la malla pasa el límite por retardo.")
        st.caption("Cada carga lleva su propio detonador, con 0.30 m de taco intermedio. Descuenta 20 % de largo porque el explosivo se compacta (libro).")


def exanel(res, rock):
    """Retardos no eléctricos para el arranque del slot, con la regla del libro."""
    c = res.holes[res.holes.zona.isin(["Slot: arranque", "Arranque"])]
    if c.empty:
        return
    with st.expander("Arranque del slot con detonadores Exanel"):
        st.caption("Para quien no tiene detonadores electrónicos: cada taladro sale después de que la roca del anterior dejó el hueco, según el RMR (libro, cuadros 32 y 33).")
        k = st.columns(3)
        carga = max(max((b for _, b, _ in v), default=1.) - min((a for a, _, _ in v), default=0.) for v in c.cargas)
        L = k[0].number_input("Largo que rompe (m)", 0.5, 40.0, float(round(min(max(carga, .5), 40.), 1)), 0.1, help="Por tramos, el alto del tramo; si es un solo disparo, todo el taladro.")
        s = k[1].radio("Serie", ["LP", "MS"], horizontal=True, key="ex_ser")
        con = k[2].toggle("Número superior (conservador)", True, key="ex_con")
        F = tl.secuencia_arranque(rock.RMR, L, len(c), s, con)
        st.dataframe(pd.DataFrame([{"Taladro": int(i), "Tiempo objetivo (ms)": f["objetivo_ms"], f"Exanel {s} N°": f["numero"], "Retardo (ms)": f["retardo_ms"]} for i, f in zip(c.id, F)]), hide_index=True, width="stretch")
        tope = (tl.EXANEL_LP if s == "LP" else tl.EXANEL_MS)[-1]
        if F[-1]["objetivo_ms"] > tope:
            st.warning(f"La serie {s} termina en {tope} ms y el arranque pide {F[-1]['objetivo_ms']:.0f} ms. " + ("Prueba la serie LP." if s == "MS" else "Dispara por tramos más cortos o usa detonadores electrónicos."))
        st.caption(f"Con RMR {rock.RMR:.0f} el libro pide {tl.ms_por_metro(rock.RMR)} ms por metro.")


# ================================================================ GEOMETRÍA PARA «TAJEO Y LABORES»
def pasar_tajeo(metodo, po, buz=None, dd=None):
    """Guarda el tajeo diseñado para que el sostenimiento parta de las mismas medidas."""
    d = po.drill
    ss["tajeo_malla"] = dict(metodo=metodo, pot=float(po.veta_m or po.width), minado=float(po.width), buz=float(buz) if buz is not None else None, dd=float(dd) % 360 if dd is not None else None, L=float(po.length), H=float(po.height),
                             gal=[d.kind, float(d.width), float(d.height)] if d is not None and not d.full_width else None)


# ================================================================ CALCULADORAS DEL LIBRO
def libro():
    """Las cuatro calculadoras del libro, para repetir sus ejercicios paso a paso. No cambian la malla."""
    ss = st.session_state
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
