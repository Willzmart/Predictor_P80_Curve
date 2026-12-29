"""Estabilidad y sostenimiento de taludes de superficie."""
import math

import pandas as pd
import streamlit as st

from calculos import FIRMA
from comun import macizo, sup
from superficie import diseno as D
from superficie import graficos_vt as G
from superficie import motor as M
from superficie import taludes as T
from superficie.diseno import fx, gr
from superficie.motor import N

ss = st.session_state
S, R = sup.datos()
campo = sup.campo


def fs(v):
    return "> 10" if v > 10 else fx(v, 2) if math.isfinite(v) else "—"


st.title("Sostenimiento de taludes", anchor=False)
sup.avisos()
st.caption("Para bancos, interrampas y taludes de tajo, cantera o carretera. Es distinto del sostenimiento subterráneo: aquí manda la cuña o el plano que sale por la cara, el agua y la voladura final.")

# ================================================================ DATOS
with st.container(border=True):
    c = st.columns(3)
    esc = c[0].radio("Escala", ["Banco", "Interrampa", "Global"], horizontal=True)
    conse = c[1].radio("Consecuencia de una falla", ["Baja", "Media", "Alta"], index=1, horizontal=True)
    campo(c[2], "az", "Azimut hacia donde mira el talud (°)")
    bancos = None
    if esc == "Banco":
        c = st.columns(2)
        campo(c[0], "Ht", "Altura del talud (m)")
        campo(c[1], "tal", "Ángulo del talud (°)")
        H, tal = float(S["Ht"]), float(S["tal"])
    elif esc == "Interrampa":
        c = st.columns(4)
        hb = c[0].number_input("Altura de banco (m)", 2., 60., float(S["H"]), .5)
        cb = c[1].number_input("Ángulo de cara (°)", 30., 89., float(S["tal"]), 1.)
        bb = c[2].number_input("Berma (m)", .5, 60., float(round(T.berma(hb), 1)), .5)
        nb = int(c[3].number_input("Bancos", 2, 30, 4))
        H, tal, bancos = nb * hb, T.angulo_interrampa(hb, cb, bb, nb), (nb, hb, bb, cb)
        st.caption(f"Altura {fx(H, 0)} m y {fx(tal)}° de pie a cresta. El cálculo usa el talud medio; las cuñas de cada banco se revisan con la escala Banco.")
    else:
        c = st.columns(2)
        H = c[0].number_input("Altura global (m)", 20., 1500., 120., 5.)
        tal = c[1].number_input("Ángulo global (°)", 20., 80., 45., 1.)
    c = st.columns(3)
    agua = c[0].slider("Agua en las discontinuidades (%)", 0, 100, 25, 5, help="0: seco. 100: grietas llenas hasta la coronación.") / 100
    kh = c[1].number_input("Coeficiente sísmico horizontal", 0., .5, 0., .01, help="Con un valor mayor que 0 se compara contra el FS dinámico.")
    grieta = c[2].toggle("Grieta de tracción en la coronación", value=True, help="Se usa solo si resulta más desfavorable.")
    fe, fd = T.CRITERIO[esc][conse]
    meta = (fd or 1.0) if kh > 0 else fe
    FSo = st.number_input("FS objetivo", 1., 3., float(meta), .05, help="Propuesta: valores típicos de Wesseloo y Read (2009), extremo alto del rango. Súbelo si el talud es permanente o hay infraestructura.")
    sup.roca(st, ("ucs", "gamma", "rmr", "gsi", "mi"))
g = S["sg"] * 9.81

P = [p.con(c=p.c or 0) for p in D.planos_talud(S, R)]
dano = 0.
if R.ok and not R.aux and R.p.pared:
    dano = float(M.campo(R.p, R.hs, "d").pen[1])
with st.expander("Resistencia de juntas y estructuras", expanded=not P):
    c = st.columns(3)
    campo(c[0], "phj", "Fricción de las familias (°)")
    campo(c[1], "cj", "Cohesión de las familias (kPa)")
    Lm = c[2].number_input("Largo máximo de cuña (m)", 1., 3000., float(round(2 * H, 1)), 1., help="Limita la cuña por la persistencia de las juntas o el ancho del talud.")
    if P:
        st.dataframe(pd.DataFrame([{"Estructura": p.n, "Buz./Dir.": f"{p.d:.0f}/{p.a:03.0f}", "φ (°)": p.phi, "c (kPa)": p.c} for p in P]), hide_index=True, width="stretch")
    else:
        st.info("Todavía no hay familias ni fallas. Regístralas en Estructuras, dentro de «Voladura de superficie». Se forma una familia con al menos 3 datos parecidos.")
    st.page_link(ss._pags["superficie"], label="Registrar discontinuidades", icon=":material/add_circle:")
Mx = T.mecanismos(P, S["az"], tal, H, g, agua, grieta, kh, FSo, 10., Lm)
num = [m for m in Mx if m.tipo != "Vuelco"]

t1, t2, t3, t4, t5, t6 = st.tabs(["Mecanismos", "Macizo (circular)", "SMR", "Sostenimiento", "Bermas", "Reporte"])


def nombre(m):
    return f"{m.tipo} {m.n}"


# ================================================================ CIRCULAR (se calcula primero porque lo usan otras pestañas)
with t2:
    st.caption("Rotura por el macizo: rocas muy fracturadas, alteradas o suelos. En roca buena casi siempre mandan las estructuras.")
    m0 = st.radio("Resistencia del macizo", ["Hoek–Brown (GSI)", "c y φ conocidos"], horizontal=True)
    c = st.columns(4)
    if m0.startswith("Hoek"):
        mi = macizo.superficie()["mi"]
        Dd = c[0].number_input("Factor de daño D", 0., 1., .7 if esc == "Banco" else 1., .05, help="Hoek 2002 sugiere 0.7 con buena voladura controlada y 1.0 con voladura de producción.")
        gsi = S["gsi"] or 50
        hb_ = T.hoek_brown(S["ucs"], gsi, mi, Dd, g, H)
        co, ph = hb_.c, hb_.phi
        if S["gsi"] is None:
            st.warning("No hay GSI: se usa 50 como ejemplo. Escribe el tuyo en Macizo rocoso antes de usar este resultado.")
        st.caption(f"σci {fx(S['ucs'], 0)} MPa, GSI {fx(gsi, 0)} y mi {fx(mi, 0)}. Equivalente para {fx(H, 0)} m: c = {fx(co, 0)} kPa, φ = {fx(ph)}° (σ3max {fx(hb_.s3, 2)} MPa).")
    else:
        co = c[0].number_input("c del macizo (kPa)", 0., 20000., 50., 5.)
        ph = c[1].number_input("φ del macizo (°)", 1., 65., 32., 1.)
    ru = min(agua * 9.81 / g, .6)
    cir = T.circular(H, tal, g, co, ph, ru, kh)
    (st.success if cir.FS >= FSo else st.error)(f"FS circular **{fs(cir.FS)}** (Bishop simplificado), objetivo {fx(FSo, 2)}.")
    st.plotly_chart(G.seccion_circular(H, tal, cir), width="stretch", key="tl_cir")
    st.caption(f"El agua entra como ru = {fx(ru, 2)}, equivalente al {agua * 100:.0f} % de presión hidrostática. Es una simplificación: con piezómetros se usa la superficie freática real.")

# ================================================================ MECANISMOS
with t1:
    if not P:
        st.info("Sin estructuras no se pueden revisar planos, cuñas ni vuelco. El análisis circular sí está disponible.")
    elif not Mx:
        st.success(f"Con {gr(round(tal, 1))}° y tus estructuras no se forman planos, cuñas ni vuelcos que salgan por la cara.")
    else:
        st.dataframe(pd.DataFrame([{"Mecanismo": nombre(m), "FS": fs(m.FS), "Cumple": "—" if m.tipo == "Vuelco" else "✅" if m.FS >= FSo else "❌",
                                    "Peso": "—" if m.tipo == "Vuelco" else f"{fx(m.W, 0)} kN" + ("/m" if m.tipo == "Plana" else ""),
                                    "Fuerza de anclaje": "—" if m.tipo == "Vuelco" else "no basta con anclajes" if m["T"] is None else "no requiere" if m["T"] <= 0 else f"{fx(m['T'], 0)} kN" + ("/m" if m.tipo == "Plana" else ""),
                                    "Detalle": "Solo se revisa si es posible" if m.tipo == "Vuelco" else "con grieta de tracción" if m.grieta else "sin grieta" if m.tipo == "Plana" else f"desliza {m.r.modo}, {fx(m.G.V)} m³"}
                                   for m in Mx]), hide_index=True, width="stretch")
        mm = Mx[st.selectbox("Ver en 3D", range(len(Mx)), format_func=lambda i: nombre(Mx[i]))]
        sup.ver3d(G.talud(H, tal, S["az"], mm, dano=dano if esc == "Banco" else 0, bancos=bancos), "tl_mec", "La escala es real.")
        if mm.tipo == "Cuña" and mm.G.k < 1:
            st.caption(f"La cuña se limitó a {fx(mm.G.largo)} m de largo, así que solo sube {fx(mm.G.h)} m desde el pie.")
        if any(m.tipo == "Vuelco" for m in Mx):
            st.warning("El vuelco es geométricamente posible, pero aquí no se calcula su FS ni su fuerza de anclaje: requiere el espesor de los bloques y un análisis de Goodman y Bray.")
    st.caption("Hoek y Bray para planos y equilibrio límite 3D para cuñas. Supone juntas continuas, coronación horizontal y cohesión solo donde la indicaste.")

# ================================================================ SMR
with t3:
    c = st.columns(2)
    c[0].metric("RMR89 básico", "—" if S["rmr"] is None else fx(S["rmr"], 0), help="Viene de Macizo rocoso. Va sin ajuste por orientación: el SMR lo ajusta aquí.")
    i4 = 0 if R.ok and not R.aux and R.pc else 1 if R.ok and not R.aux and R.buf else 2
    k4 = c[1].selectbox("Método de excavación", list(T.F4), index=i4, help="Parte del diseño de voladura actual: precorte, buffer o producción.")
    if S["rmr"] is None:
        st.info("Escribe el RMR89 básico en Macizo rocoso para calcular el SMR.")
        SM = []
    elif not P:
        v = S["rmr"] + T.F4[k4]
        st.info(f"Sin estructuras el ajuste por orientación es 0: SMR ≈ {fx(v, 0)}.")
        SM = []
    else:
        SM = sorted((T.smr(S["rmr"], p, S["az"], tal, T.F4[k4]) for p in P), key=lambda q: q.smr)
        st.dataframe(pd.DataFrame([{"Estructura": q.n, "Tipo": q.tipo, "F1": q.f1, "F2": q.f2, "F3": q.f3, "SMR": round(q.smr, 1), "Clase": q.clase, "Calidad": q.calidad} for q in SM]), hide_index=True, width="stretch")
        q = SM[0]
        (st.success if q.smr >= 61 else st.warning if q.smr >= 41 else st.error)(f"Manda {q.n}: SMR **{fx(q.smr, 0)}**, clase {q.clase} ({q.calidad.lower()}).")
        st.markdown(f"**Medidas que sugiere la clase:** {q.medidas}.")
    st.caption("Romana (1985), valores discretos. No clasifica cuñas ni agua a presión: es una guía inicial que se confirma con los FS de las otras pestañas.")

# ================================================================ SOSTENIMIENTO
with t4:
    c = st.columns(3)
    tipo = c[0].selectbox("Anclaje", [*T.ACEROS, "Cable de torones 15.2 mm"], index=2)
    nt = int(c[1].number_input("Torones por taladro", 1, 12, 2)) if tipo.startswith("Cable") else 1
    uso = c[2].number_input("Carga de trabajo (% de la fluencia)", 30, 80, 60, 5) / 100
    cap = T.capacidad(tipo, nt, uso)
    c = st.columns(4)
    eta = c[0].number_input("Inclinación bajo la horizontal (°)", 0., 45., 10., 1.)
    dp = c[1].number_input("Ø de perforación (mm)", 32., 200., 100. if tipo.startswith("Cable") else 64., 1.)
    tau = c[2].number_input("Adherencia última (MPa)", .1, 5., float(round(T.tau_roca(S["ucs"]), 2)), .1, help="Inicial: 10 % de la UCS, con tope de 4 MPa. Confírmala con pruebas de arrancamiento.")
    fb = c[3].number_input("FS del bulbo", 1.5, 4., 2., .1)
    Lb = T.bulbo(cap, dp, tau, fb, 3. if tipo.startswith("Cable") else 1.)      # mínimos constructivos
    Mx = T.mecanismos(P, S["az"], tal, H, g, agua, grieta, kh, FSo, eta, Lm)
    num = [m for m in Mx if m.tipo != "Vuelco"]
    dn = c[0].toggle(f"Anclar tras la zona dañada ({fx(dano)} m)", value=True, help="Viene del análisis de Holmberg–Persson del diseño de voladura.") * dano if dano else 0.
    dem = max([m["T"] / m.area for m in num if m["T"]] or [0.])
    impos = [m for m in num if m["T"] is None]
    s0 = T.malla(dem, cap)
    aut = min(4., s0) if dem > 0 else 3.
    sp = c[1].number_input("Malla sobre la cara (m)", .5, 8., float(max(.5, math.floor(aut * 4) / 4)), .25, help="Cuadrada. El valor inicial cumple la demanda de planos y cuñas; ciérrala si la rotura circular lo pide.")

    def distancia(y):
        return max([T.a_plano(y, m, tal, S["az"], eta) for m in num if m.FS < FSo] or [0.])

    fil = []
    for y in T.filas(H, tal, sp):
        lib = max(distancia(y), dn)
        fil.append((y, lib, math.ceil(2 * (lib + Lb)) / 2))
    Lmax = max(q[2] for q in fil)
    anc = N(filas=fil, s=sp, eta=eta)

    def con(m, T_m2):
        if m.tipo == "Plana":
            return T.plana(m.k.d, m.k.phi, m.k.c, H, tal, g, agua, m.grieta, kh, T_m2 * m.area, eta).FS
        return T.cuna(m.G, *m.p, g, S["az"], agua, kh, T_m2 * m.area, eta).FS

    def cir_con(L):
        return T.circular(H, tal, g, co, ph, ru, kh, N(filas=[q[0] for q in fil], T=cap, L=L, tau=math.pi * dp * tau / fb, sh=sp, eta=eta, dano=dn))
    ca = cir_con(Lmax)
    q = cap / sp ** 2
    c = st.columns(4)
    c[0].metric("Carga por anclaje", f"{fx(cap, 0)} kN")
    c[1].metric("Bulbo", f"{fx(Lb)} m")
    c[2].metric("Largo", f"{fx(min(f[2] for f in fil))} a {fx(Lmax)} m")
    c[3].metric("Anclajes por 100 m²", fx(100 / sp ** 2))
    if impos:
        st.error(f"Los anclajes no pueden estabilizar {', '.join(nombre(m) for m in impos)} con estos datos. Tiende el talud, drena o cambia la inclinación.")
    if s0 < 1:
        st.warning(f"La demanda pide una malla de {fx(s0, 2)} m, poco práctica. Conviene un anclaje de mayor capacidad, tender el talud o drenar.")
    fila = [{"Mecanismo": nombre(m), "FS sin soporte": fs(m.FS), "FS con soporte": fs(con(m, q)), "Cumple": "✅" if con(m, q) >= FSo - 5e-3 else "❌"} for m in num]
    fila.append({"Mecanismo": "Circular (macizo)", "FS sin soporte": fs(cir.FS), "FS con soporte": fs(ca.FS), "Cumple": "✅" if ca.FS >= FSo - 5e-3 else "❌"})
    st.dataframe(pd.DataFrame(fila), hide_index=True, width="stretch")
    todo = all(x["Cumple"] == "✅" for x in fila)
    sin = [m for m in num if m.FS < FSo] or cir.FS < FSo
    if not sin:
        st.success("Ningún mecanismo calculado exige anclajes para el FS objetivo. Queda el control de bloques sueltos, bermas y drenaje.")
    elif todo:
        st.success(f"{tipo}{f' × {nt}' if nt > 1 else ''}, malla {fx(sp, 2)} × {fx(sp, 2)} m, {len(fil)} fila(s), largo hasta {fx(Lmax)} m: cumple FS {fx(FSo, 2)}.")
    if Lmax > 12 and tipo in T.ACEROS:
        st.warning("Hay anclajes de más de 12 m: en barra necesitan acoples. Suele convenir cable.")
    sup.ver3d(G.talud(H, tal, S["az"], next((m for m in num if m.FS < FSo), None), anc, dn if esc != "Global" else 0, bancos,
                      ca if not [m for m in num if m.FS < FSo] and cir.FS < FSo else None), "tl_anc", "El tramo grueso es el bulbo, siempre detrás de la rotura y de la roca dañada.")
    st.dataframe(pd.DataFrame([{"Fila": i + 1, "Altura (m)": round(y, 1), "Tramo libre (m)": round(a, 1), "Largo (m)": L} for i, (y, a, L) in enumerate(fil)]), hide_index=True, width="stretch")

    st.subheader("¿Qué conviene más?", anchor=False)
    st.caption("El FS más bajo entre todos los mecanismos calculados, con cada medida por separado.")

    def peor(ag, an, T_m2=0.):
        L = [m.FS if not T_m2 else (T.plana(m.k.d, m.k.phi, m.k.c, H, an, g, ag, m.grieta, kh, T_m2 * m.area, eta).FS if m.tipo == "Plana" else T.cuna(m.G, *m.p, g, S["az"], ag, kh, T_m2 * m.area, eta).FS)
             for m in T.mecanismos(P, S["az"], an, H, g, ag, grieta, kh, FSo, eta, Lm) if m.tipo != "Vuelco"]
        r = min(ag * 9.81 / g, .6)
        x = T.circular(H, an, g, co, ph, r, kh, None if not T_m2 else N(filas=[f[0] for f in fil], T=cap, L=Lmax, tau=math.pi * dp * tau / fb, sh=sp, eta=eta, dano=dn))
        return min([*L, x.FS])
    ops = [("Como está", peor(agua, tal))]
    if agua > 0:
        ops += [("Drenar a la mitad", peor(agua / 2, tal)), ("Drenar por completo", peor(0, tal))]
    ops += [(f"Tender 5° (a {gr(round(tal - 5, 1))}°)", peor(agua, tal - 5))]
    tend = next(((k, v) for k in range(6, int(tal) - 19, 2) for v in [peor(agua, tal - k)] if v >= FSo), None)
    if tend:
        ops += [(f"Tender hasta {gr(round(tal - tend[0], 1))}°", tend[1])]
    ops += [("Anclajes de esta página", peor(agua, tal, q))]
    if agua > 0:
        ops += [("Anclajes y drenar a la mitad", peor(agua / 2, tal, q))]
    st.dataframe(pd.DataFrame([{"Medida": a, "FS mínimo": fs(v), "Cumple": "✅" if v >= FSo - 5e-3 else "❌"} for a, v in ops]), hide_index=True, width="stretch")

    if ops and num and next(v for n_, v in ops if n_.startswith("Tender 5°")) <= ops[0][1] + .02:
        st.caption("Tender un poco puede no ayudar, e incluso bajar el FS: el bloque pesa menos, pero el agua empuja igual. El cambio llega cuando el talud queda más tendido que la estructura y esta deja de salir por la cara.")

    st.subheader("Control de la superficie", anchor=False)
    c = st.columns(3)
    es = c[0].number_input("Espesor de shotcrete (cm)", 3., 30., 7.5, .5)
    fc = c[1].number_input("f'c (MPa)", 15., 60., 25., 1.)
    pl = c[2].number_input("Placa (cm)", 10., 40., 20., 1.)
    bl = g * sp ** 3 / 6                                          # pirámide de base s×s y altura s/2
    vp, va = bl / (4 * (pl + es) / 100 * es / 100) / 1000, .75 * .33 * math.sqrt(fc)
    st.write(f"Entre anclajes puede soltarse una pirámide de roca de unos **{fx(bl, 0)} kN**. El punzonamiento en la placa es {fx(vp, 2)} MPa y el admisible {fx(va, 2)} MPa: "
             + ("el shotcrete lo resiste." if vp <= va else "el espesor no basta; sube el espesor o cierra la malla.") + " Para malla metálica, elige una con capacidad certificada mayor que esa carga.")
    st.caption("Pirámide de base igual a la malla y altura igual a la mitad de su lado: es una hipótesis mía para dar un orden de magnitud. El corte usa 0.33·√f'c con factor 0.75, como en ACI 318. Deja drenes a través del shotcrete.")

# ================================================================ BERMAS
with t5:
    if esc == "Interrampa":
        h, ca_, b, n = hb, cb, bb, nb
        st.caption("Usa la geometría de arriba.")
    else:
        c = st.columns(4)
        h = c[0].number_input("Altura entre bermas (m)", 2., 60., float(S["H"]), .5)
        ca_ = c[1].number_input("Ángulo de cara de banco (°)", 30., 89., float(S["tal"]), 1.)
        b = c[2].number_input("Ancho de berma (m)", .5, 60., float(round(T.berma(h), 1)), .5)
        n = int(c[3].number_input("Número de bancos", 2, 30, 4))
    w = T.berma(h)
    (st.success if b >= w - 1e-9 else st.error)(f"Berma de {fx(b)} m; el criterio pide al menos **{fx(w)} m** (0.2·H + 4.5).")
    c = st.columns(2)
    c[0].metric("Ángulo interrampa, de pie a pie", f"{fx(T.angulo_interrampa(h, ca_, b))}°")
    c[1].metric(f"De pie a cresta, {n} bancos", f"{fx(T.angulo_interrampa(h, ca_, b, n))}°")
    st.plotly_chart(G.bermas(h, ca_, b, n), width="stretch", key="tl_ber")
    if dano > .05:
        st.warning(f"La voladura actual daña unos {fx(dano)} m detrás de la pared. La cresta puede perder parte de ese ancho: mide la berma efectiva, no la de diseño.")
    st.caption("Criterio de Ritchie modificado. Retiene rocas sueltas, no el derrame de una cuña grande.")

# ================================================================ REPORTE
with t6:
    L = [f"# Sostenimiento de talud: {S['id']}", "", f"- Escala {esc.lower()}, consecuencia {conse.lower()}, FS objetivo {fx(FSo, 2)}",
         f"- Altura {fx(H)} m, ángulo {fx(tal)}°, mira hacia {fx(S['az'], 0)}°, densidad {fx(S['sg'], 2)} t/m³",
         f"- Agua {agua * 100:.0f} %, coeficiente sísmico {fx(kh, 2)}, daño por voladura {fx(dano)} m", "",
         "## Mecanismos", "| Mecanismo | FS sin soporte | FS con soporte | Cumple |", "|---|---|---|---|"]
    L += [f"| {x['Mecanismo']} | {x['FS sin soporte']} | {x['FS con soporte']} | {'Sí' if x['Cumple'] == '✅' else 'No'} |" for x in fila]
    L += [f"| {nombre(m)} | posible, sin calcular | — | — |" for m in Mx if m.tipo == "Vuelco"]
    L += ["", "## Sostenimiento", f"- {tipo}{f' × {nt}' if nt > 1 else ''}, {fx(cap, 0)} kN de trabajo, malla {fx(sp, 2)} × {fx(sp, 2)} m, {fx(eta, 0)}° bajo la horizontal",
          f"- Taladro de {fx(dp, 0)} mm, adherencia última {fx(tau, 2)} MPa, bulbo {fx(Lb)} m con FS {fx(fb)}", "", "| Fila | Altura (m) | Largo (m) |", "|---|---|---|"]
    L += [f"| {i + 1} | {fx(y)} | {fx(l)} |" for i, (y, _, l) in enumerate(fil)]
    L += ["", "## Medidas comparadas", "| Medida | FS mínimo |", "|---|---|", *(f"| {a} | {fs(v)} |" for a, v in ops)]
    if SM:
        L += ["", "## SMR", *(f"- {x.n}: {fx(x.smr, 0)}, clase {x.clase} ({x.tipo.lower()})" for x in SM)]
    L += ["", f"Circular sin soporte: FS {fs(cir.FS)}, c = {fx(co, 0)} kPa, φ = {fx(ph)}°.", "", "Prediseño académico. Debe revisarlo un ingeniero geotécnico responsable.", "", FIRMA]
    tx = "\n".join(L)
    st.download_button("Descargar reporte (.md)", tx.encode("utf-8"), "talud.md", "text/markdown", type="primary")
    st.markdown(tx.replace("# Sost", "### Sost", 1).replace("\n## ", "\n#### "))
st.caption("Prediseño académico: todo sostenimiento de taludes debe revisarlo un ingeniero geotécnico responsable y confirmarse con ensayos y monitoreo.")
