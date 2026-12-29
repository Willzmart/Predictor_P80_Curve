"""Fallas y juntas en chimenea, pique, slot y producción. El frente de avance usa frente_ui y juntas_ui."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import estructuras as es
from comun import macizo as mz
from core import energy as en
from core import viz
from core.produccion import LARGOS, PROD_METHODS
from nucleo import frente, juntas, vistas3d
from superficie.graficos import FAMILIAS
from vistas.dibujo import ver as ver3d

ss = st.session_state
COL_F = vistas3d.COL_F
EJES = {
    "Chimenea": "**x** e **y** son los de la sección y **z** corre por el eje, hacia arriba: 0 en el frente de la pega o, con taladros largos, en el nivel inferior.",
    "Pique": "**x** e **y** son los de la sección y **z** es la cota: 0 en el fondo actual y negativa hacia abajo.",
    "Slot": "**x** e **y** son los de la sección y **z** corre por el eje: 0 en el nivel inferior.",
    "Producción": "**x** es el avance desde la cara libre, **y** el ancho (positivo a la izquierda mirando hacia +x) y **z** la altura. Son los ejes de la vista 3D.",
}
RUMBO = {"Chimenea": "rumbo_ch", "Pique": "rumbo_pq", "Slot": "rumbo_sl", "Producción": "rumbo_pr"}


def clave(labor, res):
    return "Slot" if labor == "Producción" and res.scene3d.get("kind") == "vertical" else labor


def marco(res, k):
    r = mz.valor(RUMBO[k])
    if k != "Producción":
        return frente.Marco(r, "vertical", (0, 1), res.scene3d.get("tilt") or 0.0)
    if res.view2d.get("kind") == "plan":
        return frente.Marco(r, "produccion", (0, 1))
    kz = res.p.get("kz_ring", 1.0)
    return frente.Marco(r, "produccion", (1, 2), corte=math.sqrt(max(kz * kz - 1, 0.0)))


# ------------------------------------------------------------------ fallas: posición propia de cada labor
def _pos(k):
    return ss.setdefault("fal_pos", {}).setdefault(k, {})


def fallas(k):
    """Fallas que el usuario ya ubicó en esta labor. La orientación es la del mapeo; la posición es de cada labor."""
    p, o = _pos(k), []
    for f in es.fallas():
        v = p.get(f["n"])
        if isinstance(v, (list, tuple)) and len(v) == 4 and v[0]:
            o.append(dict(f, x=float(v[1] or 0), y=float(v[2] or 0), z=float(v[3] or 0)))
    return o


def _guardar(k, n, i, w):
    v = list(_pos(k).get(n) or [False, 0.0, 0.0, 0.0])
    v[i] = ss[w]
    _pos(k)[n] = v


def _ubicar(k):
    st.markdown("**Por dónde pasa cada falla en esta labor**")
    st.caption("La orientación, el espesor y el relleno vienen de «Discontinuidades y fallas». Marca las que cruzan aquí y da un punto del plano. " + EJES[k])
    for f in es.fallas():
        v = _pos(k).get(f["n"]) or [False, 0.0, 0.0, 0.0]
        c = st.columns([2.2, 1, 1, 1], vertical_alignment="bottom")
        w = [f"w_fp_{k}_{f['n']}_{i}" for i in range(4)]
        ss[w[0]] = bool(v[0])
        c[0].checkbox(f"{f['n']} · {f['d']:.0f}/{f['a']:03.0f} · {f['e']:.2f} m", key=w[0], on_change=_guardar, args=(k, f["n"], 0, w[0]))
        for i, e in enumerate("xyz", 1):
            ss[w[i]] = float(v[i] or 0)
            c[i].number_input(f"{e} (m)", -500.0, 500.0, step=0.5, key=w[i], disabled=not v[0], on_change=_guardar, args=(k, f["n"], i, w[i]))


# ------------------------------------------------------------------ juntas
def _interior(res):
    """Taladros cuya malla se cierra."""
    H = res.holes
    return H[H.zona.isin(["Destroza", "Primera fila", "Producción", "Cámara slot"])]


def _consumo(res):
    H = en.blast_holes(res, "voladura")
    return float(H.kg[H.id.isin(_interior(res).id)].sum()) / res.summary["Volumen roto (m³)"]


def _contorno(res, k):
    if res.holes.zona.isin(["Contorno", "Slot: contorno"]).any() and k != "Producción":
        return res.view2d["outline"]
    if res.holes.zona.str.startswith("Recorte").any():
        o, z = np.array(res.view2d["outline"], float), set(res.holes.zona)
        a, b = o.min(0), o.max(0)
        t = [((a[0], b[1]), (b[0], b[1]))] if "Recorte de techo" in z else []
        return t + ([((a[0], a[1]), (a[0], b[1])), ((b[0], a[1]), (b[0], b[1]))] if "Recorte de hastiales" in z else [])
    return None


def _reparto(cont, c):
    if not cont:
        return []
    if not isinstance(cont[0][0], tuple):
        return juntas.reparto(cont, c)
    o, T = {}, sum(math.dist(*s) for s in cont)                    # solo los bordes con recorte
    for s in cont:
        for f, _, g in juntas.reparto(s, c):
            l, m = o.get(f, (0.0, 90.0))
            o[f] = (l + math.dist(*s) / T, min(g, m))
    return [(f, l, g) for f, (l, g) in sorted(o.items())]


def _paredes(res, k, o):
    if k != "Producción":
        return ()
    d = math.radians(o.dip_deg) if res.metodo in PROD_METHODS[:2] else math.pi / 2
    if res.metodo == LARGOS:
        from core.produccion import veta
        c, t, _, _ = veta(o)
        n = np.array([-t, 1.0, -c])
        return [("las cajas o paredes", n / np.linalg.norm(n))]
    P = [("las cajas o paredes", np.array([0.0, math.sin(d), -o.dip_side * math.cos(d)]))]
    return P + ([("el techo", np.array([0.0, 0.0, 1.0]))] if res.metodo in (PROD_METHODS[2], *PROD_METHODS[5:8]) else [])


def _firma(res):
    H = res.holes
    return len(H), round(float(H.kg.sum()), 4), round(float((H.X0 + 2 * H.Y0 + 3 * H.Z0).sum()), 4)


def disenar(labor, res0, correr, op, bloque=0.5):
    """res0: malla sin juntas. Devuelve la malla con los factores aprobados, o res0 si no se han aprobado."""
    ss["_jo"], fam, k = None, es.familias(), clave(labor, res0)
    if not fam:
        return res0
    m, q = marco(res0, k), _interior(res0)
    S0 = float(q.S.mean()) if len(q) else None
    crater = len(q) == 0 and (res0.holes.zona == "Cráter").any()
    with st.sidebar.expander("Juntas del mapeo", expanded=bool(ss.get(f"fam_on_{k}"))):
        on = st.toggle("Diseñar la malla con las familias", value=False, key=f"fam_on_{k}", help="Las familias se registran en «Discontinuidades y fallas».")
        Mx = st.number_input("Bloque máximo admisible (m)", 0.1, 3.0, float(min(max(round(bloque, 2), 0.1), 3.0)), 0.05, key=f"jo_mx_{k}_{round(bloque, 2)}",
                             help="El mayor bloque que acepta tu limpieza o el echadero. En chimeneas parte de la dimensión mínima entre la relación de atasco.")
        cont = _contorno(res0, k)
        slot = k == "Producción" and (res0.holes.zona == "Slot: contorno").any()
        pas = juntas.PASOS
        if cont or slot:
            st.caption("Factor del contorno según el ángulo entre la junta y la pared")
            c = st.columns(3)
            pas = tuple((u, c[i].number_input(f"< {u:.0f}°", 0.5, 1.0, v, 0.05, key=f"jo_f{i}_{k}")) for i, (u, v) in enumerate(juntas.PASOS))
        p = juntas.proponer_en(fam, m, S0, Mx, None, _paredes(res0, k, op), pas)
        fa = 1.0
        if S0:
            fa = st.number_input("Malla interior (burden y espaciamiento)", 0.5, 1.0, float(p.f_ayudas), 0.05, key=f"jo_fa_{k}_{p.f_ayudas}")
    C = juntas.cierre(fam, m, fa, pas)
    R = _reparto(cont, C)
    r20 = sum(f for _, f, g in R if g < 20)
    if r20 > 0:
        p.avisos.insert(0, f"En {100 * r20:.0f} % del contorno hay juntas a menos de 20° de la pared: la rotura tiende a seguirlas aunque cierres los taladros. "
                           "Espera sobrerotura ahí.")
    k_ = dict(juntas=C)
    Rs = []
    if slot:
        ms = frente.Marco(m.rumbo, "produccion", (0, 1))
        k_["juntas_slot"] = juntas.cierre(fam, ms, 1.0, pas, transponer=True)
        zs = res0.holes[res0.holes.zona == "Slot: contorno"]
        x0, x1, y0, y1 = zs.X0.min(), zs.X0.max(), zs.Y0.min(), zs.Y0.max()
        if k_["juntas_slot"].trazas and not op.slot.kind.startswith("Circ"):
            Rs = juntas.reparto([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], juntas.cierre(fam, ms, 1.0, pas))
    con = correr(**k_)
    if fa < 1:                                                     # conservar el kg/m³ de los taladros interiores
        k_["juntas"] = juntas.igualar_consumo(C, _consumo(res0), _consumo(con))
        con = correr(**k_)
    d = ss["_jo"] = dict(k=k, p=p, fa=fa, on=on, base=res0, con=con, S0=S0, Mx=Mx, R=R, Rs=Rs, m=m, cambia=_firma(con) != _firma(res0), crater=crater, cont=bool(cont),
                         slot=slot, kd=juntas.konya_kd(fam, m.rumbo) if k == "Producción" and str(getattr(op, "criterion", "")).startswith("Konya") else None)
    if not (on and d["cambia"]):
        if on:
            res0.warnings += [a for a in p.avisos if a not in res0.warnings]
        return res0
    con.warnings += [a for a in p.avisos if a not in con.warnings]
    return con


def _aplicar(k):
    ss[f"fam_on_{k}"] = True


def anuncio(labor, res):
    d, k = ss.get("_jo"), clave(labor, res)
    if d is None:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.info("Esta malla no toma en cuenta las juntas. Registra tu mapeo tipo Dips y la malla las usará.")
        c2.page_link(ss._pags["disc"], label="Mapear juntas", icon=":material/layers:")
    else:
        ej = " Ojo: son las familias de ejemplo, no las tuyas." if ss.get("fam_ejemplo") else ""
        if d["on"] and d["cambia"]:
            (st.warning if ej else st.success)("Malla diseñada con las familias de juntas." + ej)
        elif d["cambia"]:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.info("Tus familias de juntas piden cambios en la malla. Compara el efecto en «Juntas en la malla» y decide." + ej)
            c2.button("Aplicar a la malla", on_click=_aplicar, args=(k,), width="stretch")
    n = len(es.fallas())
    if n and not fallas(k):
        st.info(f"Tienes {n} falla(s) registrada(s) y ninguna ubicada en esta labor. Si alguna pasa por aquí, ubícala en la pestaña «Fallas».")


def indices_lilly(labor, res):
    d, k = ss.get("_jo"), clave(labor, res)
    if not d or not d["on"]:
        return 1, 1
    a, b = juntas.lilly(es.familias(), d["m"].rumbo, d["Mx"])
    return {10: 0, 20: 1, 50: 2}.get(a, 1), {20: 0, 30: 1, 40: 2}.get(b, 1) if k == "Producción" else 1


def _lineas(H, m, esc=1.0):
    """Taladros contenidos en el plano del dibujo (abanicos): segmentos [(u, v), (u, v)]."""
    i, j = m.plano
    e = "XYZ"
    return [((r[f"{e[i]}0"], r[f"{e[j]}0"] * esc), (r[f"{e[i]}0"] + r[f"u{'xyz'[i]}"] * r.L, (r[f"{e[j]}0"] + r[f"u{'xyz'[j]}"] * r.L) * esc)) for _, r in H.iterrows()]


def _seg(f, S, col, nom, w=2):
    x, y = [], []
    for a, b in S:
        x += [a[0], b[0], None]
        y += [a[1], b[1], None]
    if x:
        f.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=w), name=nom, hoverinfo="skip"))


def _etiquetas(k, m):
    return ("Avance x (m)", "Ancho y (m)") if k == "Producción" and m.plano == (0, 1) else ("Ancho y (m)", "Altura z (m)") if k == "Producción" else ("x (m)", "y (m)")


def _planta(res, d, titulo):
    m, H, ol = d["m"], res.holes, np.array(res.view2d["outline"], float)
    f = go.Figure()
    f.add_trace(go.Scatter(x=ol[:, 0], y=ol[:, 1], mode="lines", fill="toself", fillcolor="#f3eee8", line=dict(color="#333", width=2.5), hoverinfo="skip", showlegend=False))
    for i, (n, L) in enumerate(juntas.trazas([tuple(p) for p in ol], d["p"].familias)):
        _seg(f, [(s[0], s[-1]) for s in L], FAMILIAS[i % len(FAMILIAS)], f"Familia {n}", 1.1)
    if res.p.get("view_filter"):
        _seg(f, _lineas(H[(H.zona == res.p["view_filter"]) & (H.grupo >= 0)], m, res.p.get("kz_ring", 1.0)), "#1f77b4", "Taladros del anillo")
    else:
        for z in res.zone_order:
            q = H[H.zona == z]
            f.add_trace(go.Scatter(x=q.x, y=q.y, mode="markers", marker=dict(size=7, color=res.zone_colors[z], line=dict(color="white", width=1)), name=z, text=q.id,
                                   customdata=q.kg, hovertemplate="T%{text}: %{customdata:.2f} kg<extra></extra>"))
    a, b = _etiquetas(d["k"], m)
    f.update_xaxes(title=a, constrain="domain")
    f.update_yaxes(title=b, scaleanchor="x")
    f.update_layout(title=titulo, height=440, plot_bgcolor="white", margin=dict(l=5, r=5, t=40, b=5), legend=dict(orientation="h", y=-.2, font=dict(size=10)))
    return f


def _filas(res):
    H, S, q = res.holes, res.summary, _interior(res)
    c = H[H.zona.isin(frente.CONTORNO)]
    o = {"Taladros de la malla": (len(H), 0), "Burden interior (m)": (q.B.mean() if len(q) else np.nan, 2), "Espaciamiento interior (m)": (q.S.mean() if len(q) else np.nan, 2),
         "Espaciamiento medio del contorno (m)": (c.S.mean() if len(c) else np.nan, 2), "Volumen por voladura (m³)": (S["Volumen roto (m³)"], 1),
         "Explosivo por voladura (kg)": (S["Explosivo total (kg)"], 1), "Factor de carga (kg/m³)": (S["Factor de carga (kg/m³)"], 2),
         "Perforación por voladura (m)": (S["Perforación total (m)"], 1)}
    if "Avance por pega (m)" in S:
        o["Avance por pega (m)"] = (S["Avance por pega (m)"], 2)
    if "Costo total por disparo (US$)" in S:
        o["Costo por voladura (US$)"] = (S["Costo total por disparo (US$)"], 0)
        o["Costo (US$/t)"] = (S["Costo por tonelada (US$/t)"], 2)
    return o


def _tabla_reparto(R):
    return pd.DataFrame([{"Factor": k, "Parte del contorno (%)": round(100 * f), "Ángulo mínimo con la junta (°)": round(g)} for k, f, g in R])


def pestana_juntas(labor, res):
    d, k = ss.get("_jo"), clave(labor, res)
    if d is None:
        st.info("Todavía no hay familias. Pega tu mapeo (buzamiento, dirección y, si lo tienes, espaciamiento) en «Discontinuidades y fallas».")
        st.page_link(ss._pags["disc"], label="Mapear juntas", icon=":material/add_circle:")
        return
    p = d["p"]
    if ss.get("fam_ejemplo"):
        st.warning("Estas familias salen de los datos de ejemplo. Carga tu mapeo antes de decidir.")
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    mz.campo(c1, RUMBO[k], suf="_j")
    c2.page_link(ss._pags["disc"], label="Editar el mapeo", icon=":material/layers:")
    st.markdown("**Qué encuentra cada familia en la sección**")
    st.dataframe(pd.DataFrame([{"Familia": a["nombre"], "Espaciamiento (m)": a["s"], "Separación en la sección (m)": None if not a["traza"] else round(a["traza"], 2),
                                "Nota": "casi perpendicular a los taladros" if a["paralela"] else ""} for a in p.familias]), hide_index=True, width="stretch")
    for a in p.avisos:
        st.warning(a)
    st.markdown("**Propuesta y por qué**")
    if d["crater"]:
        st.info("El espaciamiento de esta malla lo fija el cráter (Livingston), así que las juntas no lo cambian: solo se avisa lo que conviene revisar.")
    elif p.Js is None:
        st.write("**Malla interior:** sin cambio, falta el espaciamiento de las juntas.")
    elif p.f_ayudas < 1:
        st.write(f"**Malla interior × {p.f_ayudas:.2f}:** hay juntas cada {p.Js:.2f} m, más grandes que el bloque admisible ({d['Mx']:.2f} m) y más juntas que los taladros "
                 f"({d['S0']:.2f} m). La carga por taladro baja con el volumen que rompe.")
    elif d["S0"]:
        st.write(f"**Malla interior:** sin cambio, juntas cada {p.Js:.2f} m: " + ("los bloques naturales ya son menores que el admisible." if p.Js < d["Mx"] else "más separadas que los taladros."))
    else:
        st.write("**Malla interior:** esta malla no tiene taladros de destroza que cerrar.")
    if d["R"]:
        st.write("**Contorno:** el espaciamiento y la carga se multiplican por el factor de cada tramo.")
        st.dataframe(_tabla_reparto(d["R"]), hide_index=True, width="stretch")
    elif d["Rs"]:
        st.write("**Contorno de la chimenea slot:**")
        st.dataframe(_tabla_reparto(d["Rs"]), hide_index=True, width="stretch")
    elif not d["slot"]:
        st.caption("Esta malla no tiene taladros de contorno: el ángulo de las juntas con la pared solo genera avisos.")
    if d["slot"]:
        st.caption("En el slot solo cambia el contorno; su cuele y su ensanche quedan igual.")
    if d["kd"]:
        st.caption(f"Con el criterio de Konya, la familia principal corresponde a Kd = {d['kd']:.2f}. Compáralo con el que elegiste en la barra lateral; no se cambia solo.")
    if not d["cambia"]:
        st.success("Con estas familias la malla no necesita cambios.")
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(_planta(d["base"], d, "Sin juntas"), width="stretch", key="jo_a")
        c2.plotly_chart(_planta(d["con"], d, "Con juntas"), width="stretch", key="jo_b")
        x, y = _filas(d["base"]), _filas(d["con"])
        ok = lambda v: v == v
        st.dataframe(pd.DataFrame([{"Dato": n, "Sin juntas": f"{v:,.{e}f}" if ok(v) else "—", "Con juntas": f"{y[n][0]:,.{e}f}" if ok(y[n][0]) else "—",
                                    "Cambio": f"{y[n][0] - v:+,.{e}f}" if ok(v) and ok(y[n][0]) else "—"} for n, (v, e) in x.items()]), hide_index=True, width="stretch")
        st.caption("Comparación antes de los ajustes por fallas, que se aplican después. Las trazas son un esquema: muestran dirección y separación, no la posición real de cada junta.")
        if d["on"]:
            st.success("La malla ya usa estos factores. Para volver atrás, desactiva «Diseñar la malla con las familias» en la barra lateral.")
        else:
            st.button("Aplicar a la malla", on_click=_aplicar, args=(k,), type="primary", key="jo_ap")
    st.caption("El efecto del ángulo viene de Worsey (1981), que es precorte en taludes y no da factores. 0.90, 0.80 y 0.70 son una propuesta mía, y usarlos en esta labor es una "
               "extrapolación: ajústalos con tus disparos. Singh (2000) confirma los umbrales (perjudica por debajo de 60° y con menos de 15° el contorno controlado casi no mejora), pero tampoco publica factores. El RMR y el RQD ya entran en la constante de roca, así que la cantidad de juntas no se cuenta dos veces.")


# ------------------------------------------------------------------ fallas en la malla
def fallas_en_3d(f, labor, res):
    k = clave(labor, res)
    F = fallas(k)
    if F:
        vistas3d.planos_en_malla(f, F, marco(res, k), *vistas3d.cajon(res.holes, .6), op=.3)


def _pegas(res, k, F, m):
    """En qué pega corta cada falla el eje de la chimenea o del pique."""
    adv, L = res.scene3d.get("advance") or 1.0, res.scene3d.get("length")
    for f in frente.planos(F, m):
        z = frente.en_el_eje(f)
        if z is None:
            st.warning(f"{f['n']} corre casi paralela al eje: puede acompañar a la labor en varias pegas.")
            continue
        s = -z if k == "Pique" else z
        if s < 0 or (L and s > L):
            st.caption(f"{f['n']} corta el eje en z = {z:.1f} m, fuera del tramo por excavar.")
        elif L is None and s > float(res.holes.L.max()):
            st.info(f"{f['n']} corta el eje a {s:.1f} m, más allá de esta pega: llegaría al centro cerca de la pega {int(s // adv) + 1}. En esta solo puede tocar los taladros de un lado.")
        else:
            st.info(f"{f['n']} corta el eje en z = {z:.1f} m, cerca de la pega {int(s // adv) + 1}." +
                    (" El ajuste solo vale para la pega dibujada." if L else ""))


def _corte(res, k, m, F, pos, ch, mapa, caja):
    (u0, v0), (u1, v1) = caja
    f, H, (i, j), e = go.Figure(), res.holes, m.plano, "xyz"
    if mapa is not None:
        us, vs, V, tit, esc, rango = mapa
        f.add_trace(go.Heatmap(x=us, y=vs, z=V, colorscale=esc, zmin=rango[0], zmax=rango[1], colorbar=dict(title=tit, thickness=12),
                               hovertemplate=f"{e[i]} %{{x:.2f}} · {e[j]} %{{y:.2f}}<br>%{{z:.3g}}<extra></extra>"))
    ol = np.array(res.view2d["outline"], float)
    f.add_trace(go.Scatter(x=ol[:, 0], y=ol[:, 1] / (res.p.get("kz_ring", 1.0) if m.plano == (1, 2) else 1), mode="lines", line=dict(color="#333", width=2.5), name="Sección", hoverinfo="skip"))
    if res.p.get("view_filter"):                                     # abanico: los taladros están en el plano del anillo
        g = H[H.grupo >= 0]
        x = g.groupby("grupo").X0.median()
        q = g[g.grupo == (x - pos).abs().idxmin()]
        for w, nom, col in ((~q.id.isin(ch), "Taladros del anillo más cercano", "#5b6770"), (q.id.isin(ch), "Con aviso o ajuste", "#e8590c")):
            _seg(f, _lineas(q[w], m), col, nom, 2.5)
    else:
        n = m.n
        t = (pos - H[f"{'XYZ'[n]}0"]) / H[f"u{e[n]}"].where(H[f"u{e[n]}"].abs() > .02)
        s = (t >= -1e-6) & (t <= H.L + 1e-6)
        U, V_ = H[f"{'XYZ'[i]}0"] + H[f"u{e[i]}"] * t, H[f"{'XYZ'[j]}0"] + H[f"u{e[j]}"] * t
        for w, nom, col in ((s & ~H.id.isin(ch), "Taladros", "#5b6770"), (s & H.id.isin(ch), "Con aviso o ajuste", "#e8590c")):
            if w.any():
                f.add_trace(go.Scatter(x=U[w], y=V_[w], mode="markers+text" if len(H) < 90 else "markers", text=H.id[w].astype(str), textposition="top center", textfont=dict(size=10),
                                       marker=dict(size=8, color=col, line=dict(color="white", width=1)), name=nom, hovertemplate="T%{text}<extra></extra>"))
    for q, a in enumerate(frente.planos(F, m)):
        t = frente.traza(a, pos, u0, u1, v0, v1, m)
        if t is not None:
            w = max(float(np.hypot(*m.en_plano(a["nv"]))), .05)
            f.add_trace(go.Scatter(x=[p[0] for p in t], y=[p[1] for p in t], mode="lines", name=f"{a['n']} ({a['e'] / w:.2f} m en el plano)", line=dict(color=COL_F[q % len(COL_F)], width=4)))
    a, b = _etiquetas(k, m)
    f.update_xaxes(range=[u0, u1], title=a, constrain="domain")
    f.update_yaxes(range=[v0, v1], title=b, scaleanchor="x")
    f.update_layout(height=560, plot_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-.14))
    return f


def pestana_fallas(labor, res, rock, emap, e0, aj, reglas_ui):
    k = clave(labor, res)
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    mz.campo(c1, RUMBO[k])
    c2.page_link(ss._pags["disc"], label="Mapear familias y agregar fallas", icon=":material/add_circle:")
    if not es.fallas():
        st.info("Todavía no hay fallas. Agrégalas en «Discontinuidades y fallas» y vuelve aquí para ubicarlas en esta labor.")
        return
    _ubicar(k)
    F, m = fallas(k), marco(res, k)
    if not F:
        return
    reglas_ui()
    if aj:
        c = st.columns(3)
        c[0].metric("Taladros con aviso o ajuste", len(aj["tabla"]))
        c[1].metric("Explosivo de la malla", f"{aj['kg1']:,.1f} kg", f"{aj['kg1'] - aj['kg0']:+,.1f} kg", delta_color="off")
        c[2].metric("Taladros guía", aj["guias"])
        if not ss.get("rg_activas", True):
            st.warning("Los ajustes no se están aplicando: la malla sale con la carga original.")
            for a in aj["avisos"]:
                st.warning(a)
    if m.tipo == "vertical":
        _pegas(res, k, F, m)
    ch = set(aj["tabla"]["Taladro"]) if aj and len(aj["tabla"]) else set()
    a, b = vistas3d.cajon(res.holes, .6)
    (i, j), n = m.plano, m.n
    fr = en.plane_frame(res)
    c1, c2 = st.columns([1.6, 1])
    ver = c1.radio("Mostrar", ["Vista 3D", "Posición de las fallas", "Energía que llega (kg/t)", "Energía perdida por las fallas (%)", "PPV con las fallas (mm/s)"],
                   horizontal=True, key=f"fo_ver_{k}")
    lo, hi = round(fr["lo"], 1), round(fr["hi"], 1)
    pos = c2.slider(f"Corte en {'xyz'[n]} (m)", lo, max(hi, lo + .1), min(max(round(fr["default"], 1), lo), max(hi, lo + .1)), 0.1, key=f"fo_pos_{k}_{res.metodo}_{lo}_{hi}")
    if ver == "Vista 3D":
        f = viz.view_3d(res, "Fanel", "Fondo", True, False, False)
        vistas3d.cargas_ajustadas(f, res.holes, ch, m.giro)
        vistas3d.planos_en_malla(f, F, m, a, b)
        ver3d(f, "fo_3d")
    else:
        ol = np.array(res.view2d["outline"], float)
        kz = res.p.get("kz_ring", 1.0) if m.plano == (1, 2) else 1.0
        u0, u1 = min(a[i], ol[:, 0].min() - .6), max(b[i], ol[:, 0].max() + .6)
        v0, v1 = min(a[j], ol[:, 1].min() / kz - .6), max(b[j], ol[:, 1].max() / kz + .6)
        mapa = None
        if ver != "Posición de las fallas":
            seg = en.segments(res, emap, e0, en.blast_holes(res, "voladura"))
            us, vs = np.linspace(u0, u1, 80), np.linspace(v0, v1, 80)
            U, V = np.meshgrid(us, vs)
            P = np.zeros((U.size, 3))
            P[:, i], P[:, j], P[:, n] = U.ravel(), V.ravel(), pos + m.corte * V.ravel()
            pl, mc = frente.planos(F, m), mz.datos()
            if ver.startswith("PPV"):
                mapa = (us, vs, frente.campo(P, seg, pl, "v", K=mc["hp_k"], alpha=mc["hp_a"]).reshape(U.shape), "mm/s", "YlOrRd", (0, 6 * rock.ppv_crit))
            else:
                E = frente.campo(P, seg, pl, "e", rho=rock.rho)
                if ver.startswith("Energía perdida"):
                    E0 = frente.campo(P, seg, [], "e", rho=rock.rho)
                    mapa = (us, vs, (100 * (1 - E / np.maximum(E0, 1e-12))).reshape(U.shape), "%", "Purples", (0, 100))
                else:
                    mapa = (us, vs, E.reshape(U.shape), "kg/t", "YlOrRd", (0, max(float(np.percentile(E, 95)), 1e-6)))
        st.plotly_chart(_corte(res, k, m, F, pos, ch, mapa, ((u0, v0), (u1, v1))), width="stretch", key="fo_fig")
    st.caption("La energía que pasa usa la tabla 17.2 del manual: una falla cerrada absorbe 10 %, una abierta menos de 0.5 mm 30 %, una de 0.5 a 1 mm 60 % y una con panizo 90 %. "
               "La PPV baja con la raíz. Es una aproximación, no una simulación de onda." + (" El mapa es de una voladura." if k == "Producción" else ""))
    if aj and len(aj["tabla"]):
        st.dataframe(aj["tabla"], hide_index=True, width="stretch")
