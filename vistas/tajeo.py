"""Tajeo con sus labores: cuñas, juntas, fallas y el sostenimiento que se propone, en una sola vista."""
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from calculos import FIRMA
from calculos import altos_esfuerzos as ae
from calculos import dibujo3d, tajeo as tj
from comun import estructuras, labor_ui, macizo, memoria
from core.sections import GALLERY_TYPES
from nucleo import escena as E
from nucleo import evidencia as ev
from vistas.dibujo import metric_row, veredicto
from vistas.dibujo import ver

COLS = ["Labor", "x (m)", "y (m)", "z (m)", "Azimut (°)", "Pendiente (%)", "Largo (m)", "Ancho (m)", "Alto (m)"]
FAM = [dict(nombre="F1", dip=70., dipdir=40., phi=31., persistencia=4., espaciamiento=.6), dict(nombre="F2", dip=55., dipdir=215., phi=27., persistencia=6., espaciamiento=.8),
       dict(nombre="F3", dip=20., dipdir=130., phi=35., persistencia=2., espaciamiento=1.2)]
FAL = [dict(n="Falla A", d=78., a=95., e=.4, r=3, phi=20., x=6.5, y=-4., z=2.), dict(n="Falla B", d=60., a=330., e=.15, r=2, phi=25., x=0., y=24., z=5.)]
CAPAS = ["Cuñas", "Cuñas estables", "Fallas", "Juntas", "Sostenimiento"]
labor_ui.EJES["Tajeo"] = ("**x** crece hacia la caja techo, **y** sigue el rumbo de la veta desde el inicio del tajeo y **z** es la altura sobre el nivel inferior. "
                          "La posición inicial supone que mapeaste la falla en el arranque de la primera labor de la tabla.")


def _de_malla():
    """El tajeo que diseñaste en «Malla y voladura», si lo hay y quieres usarlo."""
    ss = st.session_state
    T = ss.get("tajeo_malla")
    if not T:
        return {}
    usar = st.toggle("Partir del tajeo diseñado en Producción", True, help="Trae la potencia, el buzamiento, el largo, el alto y la galería de «Malla y voladura». Puedes cambiar cualquier valor aquí; si cambias la malla, los campos se actualizan.")
    if usar:
        st.caption(f"De la malla: {T['pot']:.1f} m de potencia, {T['L']:.0f} m de largo y {T['H']:.0f} m de alto" + (f", con {T['buz']:.0f}° de buzamiento." if T.get("buz") else "."))
        st.page_link(ss._pags["malla"], label="Cambiar en Malla y voladura", icon=":material/grid_on:")
    return T if usar else {}


def _veta(T):
    lim = lambda k, a, b, d: float(min(max(T.get(k) or d, a), b))
    with st.expander("1 · Veta y tajeo", expanded=True):
        cc = st.columns(3)
        met = cc[0].selectbox("Método de minado", tj.METODOS, help="Con ingreso de personal se sostienen la corona y las cajas con pernos. Sin ingreso, solo con cables desde las galerías.")
        cam = met == tj.METODOS[2]
        dd = cc[1].number_input("Dirección de avance del tajeo (°)" if cam else "Dirección de buzamiento de la veta (°)", 0., 360., float(T["dd"]) if T.get("dd") is not None and not cam else float(macizo.valor("rumbo") + (0 if cam else 90)) % 360, 5.,
                                help="Azimut. El rumbo de la veta es 90° menos.")
        buz = 90. if cam else cc[2].number_input("Buzamiento de la veta (°)", 35., 90., lim("buz", 35, 90, 65.), 1.)
        cc = st.columns(4)
        pot = cc[0].number_input("Ancho de la cámara (m)" if cam else "Potencia de minado (m)", .8, 40., 6. if cam else lim("pot", .8, 40, 3.), .1, help="Perpendicular a las cajas.")
        L = cc[1].number_input("Largo (m)" if cam else "Longitud en el rumbo (m)", 3., 200., lim("L", 3, 200, 30.), 1.)
        H = cc[2].number_input("Alto abierto (m)", 2., 120., lim("H", 2, 120, 40.) if met == tj.METODOS[0] else 4., .5, help="Vertical, sin contar lo ya rellenado.")
        rel = cc[3].number_input("Relleno debajo (m)", 0., 200., 10., .5) if met == tj.METODOS[1] else 0.
    return met, (dd % 360 if cam else (dd - 90) % 360), buz, pot, L, H, rel


def _labores(met, rumbo, buz, pot, L, H, rel, T):
    M = st.session_state.get("malla") or {}
    if T.get("gal"):
        M = dict(tipo=T["gal"][0], ancho=T["gal"][1], alto=T["gal"][2])
    with st.expander("2 · Labores", expanded=False):
        cc = st.columns(4)
        tipo = cc[0].selectbox("Tipo de galería", GALLERY_TYPES, index=GALLERY_TYPES.index(M["tipo"]) if M.get("tipo") in GALLERY_TYPES else 1)
        A = cc[1].number_input("Ancho de las labores (m)", 1., 10., min(max(float(M.get("ancho", 3.5)), 1.), 10.), .1)
        B = cc[2].number_input("Alto de las labores (m)", 1., 10., min(max(float(M.get("alto", 3.5)), 1.), 10.), .1)
        n = cc[3].number_input("Subniveles intermedios", 0, 8, 0) if met == tj.METODOS[0] else 0
        base = tj.labores_base(met, L, H, pot, buz, rel, rumbo, A, B, 15., int(n))
        st.caption("Labores típicas del método, para empezar. Edita, borra o agrega filas. **x, y, z** es el centro del piso donde empieza la labor: x hacia la caja techo, y en el rumbo "
                   "desde el inicio del tajeo, z sobre el nivel inferior.")
        num = st.column_config.NumberColumn
        df = memoria.tabla("tj_lab", lambda: pd.DataFrame(base, columns=COLS).astype({c: float for c in COLS[1:]}).round(2), (base, tipo), num_rows="dynamic", hide_index=True, width="stretch",
                           column_config={"Largo (m)": num(min_value=1., max_value=500., default=20.), "Ancho (m)": num(min_value=1., max_value=12., default=A),
                                          "Alto (m)": num(min_value=1., max_value=12., default=B), "Azimut (°)": num(min_value=0., max_value=360., default=rumbo),
                                          "Pendiente (%)": num(min_value=-100., max_value=100., default=0.), "x (m)": num(default=0.), "y (m)": num(default=0.), "z (m)": num(default=0.)})
    o, v = [], set()
    for i, q in enumerate(df.itertuples(index=False)):
        if any(pd.isna(x) for x in q[1:]) or q[6] < 1 or q[7] < .5 or q[8] < .5:
            continue
        s = str(q[0]).strip() if isinstance(q[0], str) and q[0].strip() else f"Labor {i + 1}"
        while s in v or s == "Tajeo":
            s += "'"
        v.add(s)
        o.append([s, *map(float, q[1:])])
    if len(o) > 12:
        st.warning("Se usan las primeras 12 labores.")
    return tipo, o[:12]


def _estructuras(ls, rumbo):
    ss = st.session_state
    with st.expander("3 · Discontinuidades y fallas", expanded=True):
        ej = st.toggle("Usar un ejemplo de juntas y fallas", value=False, help="Tres familias y dos fallas inventadas, solo para probar. No cambia tus datos.")
        fams = [dict(f, dipdir=(f["dipdir"] + rumbo - 90) % 360) for f in FAM] if ej else estructuras.familias()
        fal = [dict(f, a=(f["a"] + rumbo - 90) % 360) for f in FAL] if ej else estructuras.fallas()
        if ej:
            st.warning("Estás viendo juntas y fallas inventadas.")
        else:
            if ss.get("fam_ejemplo") and fams:
                st.warning("Las familias son las del mapeo de ejemplo. Carga tu mapeo antes de decidir.")
            if not fams and not fal:
                st.info("Todavía no hay juntas ni fallas: sin ellas no se forman cuñas. Regístralas, o activa el ejemplo para ver cómo funciona.")
            st.page_link(ss._pags["disc"], label="Mapear juntas y agregar fallas", icon=":material/layers:")
        if fams:
            st.dataframe([{"Familia": f["nombre"], "Buz./Dir.": f"{f['dip']:.0f}/{f['dipdir']:03.0f}", "φ (°)": f["phi"], "Cohesión (kPa)": f.get("c", 0.), "Persistencia (m)": f.get("persistencia"),
                           "Espaciamiento (m)": f.get("espaciamiento")} for f in fams], hide_index=True, width="stretch")
        pers = 5.
        if any(not f.get("persistencia") for f in fams):
            pers = st.number_input("Persistencia de las familias sin ese dato (m)", .5, 50., 5., .5, help="Limita el tamaño de la cuña. Sin este límite saldrían cuñas tan grandes como la caja.")
        if fal and not ej:
            P, l = labor_ui._pos("Tajeo"), ls[0] if ls else None
            for f in fal:
                if f["n"] not in P:
                    q = l.o + l.r * f["x"] + l.d * f["y"] + tj.Z * f["z"] if l else np.array([f["x"], f["y"], f["z"]])
                    P[f["n"]] = [True, *(round(float(x), 2) for x in q)]
            labor_ui._ubicar("Tajeo")
            fal = labor_ui.fallas("Tajeo")
        elif fal:
            st.dataframe([{"Falla": f["n"], "Buz./Dir.": f"{f['d']:.0f}/{f['a']:03.0f}", "Espesor (m)": f["e"], "Relleno": estructuras.REL[f["r"]], "Punto (x, y, z)": f"{f['x']:g}, {f['y']:g}, {f['z']:g}"}
                          for f in fal], hide_index=True, width="stretch")
    return fams, fal, pers


def _macizo(t, coh=False):
    m = dict(macizo.datos())
    with st.expander("4 · Macizo, agua, esfuerzos y sostenimiento", expanded=True):
        macizo.resumen(st, m, ("ucs", "gamma", "rmr", "rqd", "q", "jn", "jr"), "Mineral" if m["cajas"] else "Roca")
        if m["cajas"] and any(c.nombre == "Caja techo" for c in t.caras):
            m["por_cara"] = {n: macizo.actual(i) for i, n in ((1, "Caja techo"), (2, "Caja piso"))}
            for n, q in m["por_cara"].items():
                st.markdown(f"**{n}:** {macizo.texto(q, ('ucs', 'gamma', 'rmr', 'rqd', 'q'))}")
        cc = st.columns(3)
        m["prof"], m["k"] = macizo.campo(cc[0], "prof"), macizo.campo(cc[1], "k")
        m["ja"] = cc[2].number_input("Ja (alteración)", .75, 20., 1., .25, help="Solo se usa en el N′ del gráfico de estabilidad del tajeo.")
        o = SimpleNamespace()
        st.markdown("**Agua, esfuerzos, cohesión y sacudidas en las cuñas**")
        m["amb"] = macizo.ambiente(st, m, "_taj", coh)
        m["vecino"] = st.toggle("Contar lo que el tajeo les hace a las labores vecinas", value=True, help="Calcula los esfuerzos que el tajeo deja en cada labor. Quitan confinamiento a las cuñas y, donde concentran, alargan los pernos.")
        st.markdown("**Sostenimiento**")
        cc = st.columns(2)
        o.fs = cc[0].number_input("Factor de seguridad", 1., 3., 1.5, .1)
        o.smax = cc[1].number_input("Espaciamiento máximo de pernos (m)", .8, 2., 1.5, .1)
        cc = st.columns(4)
        o.perno = cc[0].selectbox("Perno", tj.PERNOS)
        o.cxt = cc[1].selectbox("Cables por taladro", [1, 2])
        sh = m["k"] * m["gamma"] * m["prof"] * 9.81 / 1000
        o.s_corona = cc[2].number_input("σ1 inducido en la corona (MPa)", 0., 500., round(1.85 * sh, 1), 1.,
                                        help="Al inicio 1.85·σh, la proporción del ejemplo 17 del libro. Cámbialo por el de tu modelo numérico.")
        o.dilucion = cc[3].selectbox("Dilución que aceptas", [q[0] for q in ev.DILUCION], index=1, help="Solo para taladros largos.")
    return m, o


def _tabla(R, o):
    """Propuesta editable. Al cambiar un valor se recalcula el FS de esa superficie."""
    G = [g for g in R.G if g.pide]
    base = [[g.elem, g.sup, g.sol.sis if g.sol else "Cables", g.sol.s if g.sol else 1.5, g.sol.L if g.sol else 15.] for g in G]
    c = ["Elemento", "Superficie", "Sistema", "Espaciamiento (m)", "Largo (m)"]
    st.caption("La app propone el patrón con menos metros perforados que cumple. Cambia sistema, espaciamiento o largo y el FS se recalcula abajo.")
    df = memoria.tabla("tj_sol", lambda: pd.DataFrame(base, columns=c), base, hide_index=True, width="stretch", disabled=c[:2],
                       column_config={"Sistema": st.column_config.SelectboxColumn(options=["Pernos", "Cables"], required=True),
                                      c[3]: st.column_config.NumberColumn(min_value=.5, max_value=4., step=.1, required=True), c[4]: st.column_config.NumberColumn(min_value=1., max_value=25., step=.1, required=True)})
    for g, b, q in zip(G, base, df.itertuples(index=False)):
        if any(pd.isna(x) for x in q[2:]):
            q = b
        fs, que = tj.evaluar(g, q[2], float(q[3]), float(q[4]), o)
        g.sol = SimpleNamespace(sis=q[2], s=float(q[3]), L=float(q[4]), fs=fs, que=que)


def _x(v):
    return "∞" if v is None or math.isinf(v) else f"{v:.2f}"


def _filas(t, R, o):
    F = []
    for g in R.G:
        if not g.pide:
            continue
        T = tj.anclajes(t, g)
        g.n, g.m = len(T), len(T) * g.sol.L
        F.append({"": "✅" if g.sol.fs >= o.fs - 1e-6 else "❌", "Elemento": g.elem, "Superficie": g.sup, "Sostenimiento": f"{g.sol.sis} {g.sol.L:g} m, {g.sol.s:g} × {g.sol.s:g} m", "FS": _x(g.sol.fs), "Manda": g.sol.que,
                  "Shotcrete (cm)": g.sh or None, "Malla": "sí" if g.malla else "no", "Cimbras": "cada 1.2 m" if g.cimbra and g.l else "no", "Cantidad": g.n, "Metros": round(g.m)})
    for g in R.G:
        if f := getattr(g, "fila", None):
            n = len(tj.anclajes(t, g))
            F.append({"": "✅" if f.ok else "❌", "Elemento": g.elem, "Superficie": g.sup, "Sostenimiento": f"Cables {f.L:g} m desde las galerías, abanicos de {f.n} cada {f.s:g} m", "FS": f"{o.fs:.2f} o más" if f.ok else "no alcanza",
                      "Manda": f"losa hasta {g.losa[0]}" if g.losa else "cuñas y altura libre", "Shotcrete (cm)": None, "Malla": "no", "Cimbras": "no", "Cantidad": n, "Metros": round(n * f.L)})
    return F


def _caja(t, g, o):
    """Lectura de la caja techo en taladros largos."""
    st.markdown("**Caja techo**")
    H = g.Hi
    ok = g.libre <= g.hmax + .05
    metric_row([("N′ (Potvin)", f"{g.N:.1f}"), ("Radio hidráulico (m)", f"{g.rh:.1f}"), ("Dilución sin cables", g.dil), ("Radio máximo (m)", f"{min(g.rhmax, 99):.1f}")])
    L = []
    if g.sT is not None:
        L.append(f"La caja está relajada: el esfuerzo a lo largo de la pared es de {g.sT:.0f} MPa (tracción). El factor A baja a {g.A:.2f} (Diederichs y Kaiser, 1999) y con él N′.")
        st.info(L[-1])
    if g.tramos_nec == 1:
        L.append(f"Por su tamaño, la caja cumple la dilución {o.dilucion} que aceptas" + (", pero hay cuñas o una losa que pueden caer." if g.fila else " sin cables."))
        veredicto(True, L[-1])
    elif ok and g.fila:
        L.append(f"Con filas de cables cada {g.libre:.0f} m la altura libre queda dentro del límite de {g.hmax:.0f} m.")
        veredicto(True, L[-1])
    else:
        op = []
        if g.hmax >= 8:
            op.append(f"pon filas de cables cada {g.hmax:.0f} m como máximo, medidos en la inclinación: {max(g.tramos_nec - len(g.niv) + 1, 1)} subnivel(es) intermedio(s) más")
        if math.isfinite(g.Lmax) and g.Lmax >= 5:
            op.append(f"reduce la longitud del tajeo a {g.Lmax:.0f} m")
        op = op or ["cambia a corte y relleno, o reduce a la vez la altura y la longitud"]
        L.append(f"La caja techo tiene {g.libre:.0f} m libres y el límite es {g.hmax:.0f} m. Para llegar a la dilución {o.dilucion}: " + "; o bien ".join(op) + ".")
        veredicto(False, L[-1])
    if g.fila:
        f = g.fila
        L.append(f"Cables desde cada galería en veta: abanicos de {f.n} cables de {f.L:g} m cada {f.s:g} m.")
        (st.success if f.ok else st.error)(L[-1] + ("" if f.ok else " Es demasiado para perforar o el cable no pasa la roca suelta: la caja no se sostiene solo con cables."))
        if f.lejos:
            k, d = f.lejos
            L.append(f"La cuña mayor de la caja, de {k.peso:.1f} t, está a {d:.0f} m de la galería más cercana: los cables de {f.L:g} m no la alcanzan. Agrega un subnivel cerca o cuéntala como dilución.")
            st.warning(L[-1])
    if g.losa:
        L.append(f"{g.losa[0]} corre casi paralela a la caja, a {g.losa[1]:.1f} m en promedio. La losa entre ambas puede caer completa: si no se puede cablear, deja un pilar o mina ese tramo por separado.")
        st.warning(L[-1])
    st.caption("Límites de dilución de Suorineni y otros (2016), leídos de una figura. Supone que cada fila de cables actúa como apoyo y divide la altura de la caja: es una hipótesis de "
               f"prediseño. Altura de la caja en la inclinación: {H:.0f} m.")
    return L


def render():
    st.title("Tajeo y labores")
    st.caption("Dibuja el tajeo con sus labores, corta todo con tus juntas y fallas, busca las cuñas y propone el sostenimiento de cada parte.")
    T = _de_malla()
    met, rumbo, buz, pot, L, H, rel = _veta(T)
    t = tj.tajeo(met, L, H, pot, buz, rel)
    tipo, filas = _labores(met, rumbo, buz, pot, L, H, rel, T)
    ls = [tj.labor(*q, tipo, rumbo, t) for q in filas]
    fams, fal, pers = _estructuras(ls, rumbo)
    m, o = _macizo(t, any(f.get("c") for f in fams + fal))
    J = tj.planos(fams, fal, rumbo, pers)
    R = tj.analizar(t, ls, J, m, o)
    malas = [k for _, k in tj.principales(R, o.fs) if k.fs < o.fs]

    st.header("Resultado")
    metric_row([("Cuñas que necesitan sostenimiento", len(malas)), ("La más pesada (t)", f"{max((k.peso for k in malas), default=0):.1f}"),
                ("Cruces de falla con labores", sum(len(v) for v in R.cruces.values())), ("Intersecciones", len(R.nudos))])
    zona3d = st.container()                                       # se dibuja al final, con el sostenimiento que quede en la tabla

    if R.vecinos:
        st.subheader("Lo que el tajeo les hace a las labores")
        A = {n: tj.lectura(v, m["ucs"]) for n, v in R.vecinos.items()}
        st.dataframe([{"": "⚠️" if A[n][1] else "✅", "Labor": n, "Distancia mínima (m)": round(v.d, 1), "σθ máx sin tajeo (MPa)": round(v.base.tmax, 1), "σθ máx (MPa)": round(v.carga.tmax, 1), "σθ mín (MPa)": round(v.relaja.tmin, 1),
                       "Zona rota (m)": round(v.carga.rota, 2), "Lectura": A[n][0][0].upper() + A[n][0][1:]} for n, v in R.vecinos.items()], hide_index=True, width="stretch")
        st.caption("En el peor punto de cada labor, a medio ancho o más del tajeo. σθ negativo es tracción: ahí las juntas se abren y los pernos de fricción pierden agarre. Es un cálculo elástico: "
                   "donde la roca ya se rompió, el esfuerzo real es menor. El relleno no devuelve los esfuerzos.")
        if any(x > ae.SL_INICIO for x in (v.carga.tmax / m["ucs"] for n, v in R.vecinos.items() if A[n][1])):
            st.page_link(st.session_state._pags["dinamico"], label="Hay esfuerzos altos: revisar en Sostenimiento dinámico", icon=":material/electric_bolt:")

    st.subheader("Sostenimiento propuesto")
    _tabla(R, o)
    F = _filas(t, R, o)
    st.dataframe(F, hide_index=True, width="stretch")
    if o.din:
        st.caption(f"Con {o.din[0]} ({o.din[1]:.2f} g) se pide FS {o.amb.fs_din:.2f}. Donde manda, la columna FS lo muestra en la escala del estático: {o.fs:g} equivale a {o.amb.fs_din:.2f} con la sacudida.")
    mal = [f for f in F if f[""] == "❌" and "abanicos" not in f["Sostenimiento"]]
    if mal:
        st.error("No cumplen: " + "; ".join(f"{f['Elemento']}, {f['Superficie'].lower()}" for f in mal) + ". Cierra el patrón, alarga el anclaje, o reduce la luz.")
    notas = []
    if any(g.pide and g.l and g.sol.sis == "Pernos" and g.sol.L > g.l.alto - .3 for g in R.G):
        notas.append("Hay pernos más largos que el alto de la labor: van empalmados, o se cambian por cables.")
    if t.ingreso and (z := ev.zona_luz(macizo.rmr("rmr76", m), t.w)) != "estable":
        notas.append(f"La corona del tajeo tiene {t.w:.1f} m de luz. Con RMR76 {macizo.rmr('rmr76', m):.0f} cae en la zona {z} de Pakalnis: sostén antes de que entre el personal.")
    for q in notas:
        st.warning(q)
    caja = next((g for g in R.G if g.elem == "Tajeo" and g.sup == "Caja techo"), None)
    txt = _caja(t, caja, o) if caja and not t.ingreso else []
    otras = [k for g in R.G if g.elem == "Tajeo" and not g.pide and g is not caja for k in g.cunas if k.fs < o.fs]
    if otras:
        k = max(otras, key=lambda k: k.peso)
        st.info(f"En la caja piso y los laterales no entra personal ni llega el sostenimiento: la cuña mayor, de {k.peso:.1f} t, puede caer al tajeo como dilución.")
    cr = [(n, a, b, j, q) for n, v in R.cruces.items() for a, b, j, q in v]
    if cr:
        st.markdown("**Fallas en las labores**")
        st.dataframe([{"Labor": n, "Falla": j.n, "Desde (m)": round(a, 1), "Hasta (m)": round(b, 1), "Ángulo con el eje (°)": round(q), "Lectura": "Acompaña a la labor: cambia el trazo o refuerza todo el tramo" if q < 20 else "La cruza: refuerza solo ese tramo"}
                      for n, a, b, j, q in cr], hide_index=True, width="stretch")
    for i in R.nudos:
        st.markdown(f"**Intersección {i.n}:** luz de {i.span:.1f} m, bloque de {i.peso:.0f} t. {i.nc} cables de {i.L:g} m antes de abrir el cruce (FS {i.fs:.2f}).")

    with zona3d:
        cc = st.columns([1, 2])
        solo = cc[0].selectbox("Ver", ["Todo", "Tajeo"] + [l.nombre for l in ls if l.tramos])
        capas = cc[1].multiselect("Capas", CAPAS, default=["Cuñas", "Fallas", "Juntas", "Sostenimiento"])
        l = next((q for q in ls if q.nombre == solo), None)
        with st.container():                                       # siempre presente, para no perder la pestaña al cambiar de labor
            pos = _posicion(l, R, o) if l else None
        a, b = st.tabs(["Vista 3D", "Sección"])
        with a:
            ver(dibujo3d.tajeo_labores(t, ls, J, R, o.fs, capas, None if solo == "Todo" else solo, vent=pos and (pos - 8, pos + 8)), "v3_tajeo_lab",
                "Rojo: cuña que se cae o desliza sin sostenimiento. Toca una cuña para ver su peso y su modo de falla.")
        with b:
            _seccion(t, ls, J, R, o, capas, solo, l, pos)

    W = [(g, k) for g, k in tj.principales(R, o.fs)]
    if W:
        with st.expander(f"Cuñas encontradas ({len(W)})"):
            st.dataframe([{"Elemento": k.elem, "Superficie": k.cara, "Planos": " + ".join(k.planos), "Peso (t)": round(k.peso, 2), "Altura (m)": round(k.alt, 2), "Modo": k.modo,
                           "FS seco": _x(k.casos[0]), "FS con agua": _x(k.casos[1]), "FS con agua y esfuerzos": _x(k.casos[2]), "FS de diseño": _x(k.est), **({f"FS con {k.din[0]}": _x(k.sac)} if k.din else {}), **({"Cohesión (t)": round(sum(k.coh), 1)} if any(k.coh or ()) else {}), "Agua media (kPa)": round(1000 * sum(k.u) / 3), "Fuerza que pide (t)": "no alcanza" if k.f is None else round(k.f, 1)} for _, k in sorted(W, key=lambda q: q[1].fs)], hide_index=True, width="stretch")
            st.caption("La que manda en cada superficie. Las que solo usan familias pueden estar en cualquier punto y se dibujan en el centro; las que usan una falla están donde la falla corta la excavación.")
    st.download_button("Descargar reporte (.md)", _reporte(t, ls, J, R, F, m, o, txt + notas, W, rumbo).encode("utf-8"), "tajeo_y_labores.md", "text/markdown", width="stretch")
    st.caption("Cuñas: equilibrio límite con fricción, cohesión si la registraste, agua en las caras y esfuerzos de una elipse elástica del tamaño de cada excavación, con la relajación de Bray. El tajeo entra en las labores como otra elipse, en deformación plana. Techos: la mayor carga entre Unal y Barton. Hastiales: solo cuñas y un patrón mínimo. Shotcrete, malla y cimbras: "
               "mínimos de Bieniawski (1989), hechos para túneles de 10 m. En zona de falla abierta Q se divide entre 2.5 (5 a menos de 50 m), por el SRF de Barton. No incluye el efecto de un tajeo sobre otro ni el de una labor sobre otra.")


def _posicion(l, R, o):
    """Punto de la labor que se mira. Empieza en su cuña más pesada, o a la mitad del primer tramo."""
    W = [k for _, k in tj.principales(R, o.fs) if k.fs < o.fs and k.elem == l.nombre]
    d = float((max(W, key=lambda k: k.peso).P.mean(0) - l.o) @ l.d) if W else sum(l.tramos[0]) / 2
    return st.slider("Posición a lo largo de la labor (m)", 0., float(l.L), round(min(max(d, 0.), l.L), 1), .5, help="Empieza en la cuña más pesada. La vista 3D muestra 8 m a cada lado y la sección corta justo ahí.")


def _seccion(t, ls, J, R, o, capas, solo, l, pos):
    if l is None:
        W = [k for _, k in tj.principales(R, o.fs) if k.fs < o.fs and 0 < k.P[:, 1].mean() < t.L]
        y0 = float(max(W, key=lambda k: k.peso).P[:, 1].mean()) if W else t.L / 2
        y = st.slider("Corte a lo largo del rumbo, y (m)", -20., float(t.L + 20), round(min(max(y0, -20), t.L + 20), 1), .5)
        n, r, p = np.array([0., 1, 0]), np.array([1., 0, 0]), np.array([0., y, 0])
        X = np.array([c for q in t.caras for c in q.P] + ([] if solo == "Tajeo" else [tj.punto(q, a, x, h) for q in ls for a in (0, q.L) for x in (-q.ancho / 2, q.ancho / 2) for h in (0, q.alto)]))
        v = (X[:, 0].min() - 6, X[:, 0].max() + 8, X[:, 2].min() - 3, X[:, 2].max() + 6)
        st.caption("Corte vertical perpendicular al rumbo de la veta. La caja techo queda a la derecha.")
    else:
        h = np.array([l.d[0], l.d[1], 0.])
        n, r, p = h / np.linalg.norm(h), l.r, tj.punto(l, pos)
        k = max(l.ancho, l.alto)
        v = (-k * 1.7, k * 1.7, p[2] - k * .4, p[2] + l.alto + k * 1.2)
        st.caption("Corte perpendicular a la labor, mirando hacia donde avanza.")
    st.plotly_chart(dibujo3d.corte_tajeo(t, ls, J, R, o.fs, p, n, r, v, capas), width="stretch", key="tj_corte", config=E.CFG)


def _reporte(t, ls, J, R, F, m, o, txt, W, rumbo):
    s = ["# Tajeo y labores", "", f"- Método: {t.metodo}. Longitud {t.L:g} m, alto abierto {t.H:g} m, potencia {t.pot:g} m, buzamiento {t.buz:.0f}°, rumbo {rumbo:.0f}°.",
         f"- RMR89 {m['rmr']:.0f}, RMR76 {macizo.rmr('rmr76', m):.0f}, Q {m['q']:.2f}, profundidad {m['prof']:.0f} m. FS pedido {o.fs:g}. Perno: {o.perno}.", "", "## Discontinuidades", ""]
    s += [f"- {j.n}: {j.dip:.0f}/{j.dir:03.0f}, φ {j.phi:.0f}°" + (f", espesor {j.e:g} m, pasa por ({j.p[0]:g}, {j.p[1]:g}, {j.p[2]:g})" if j.D is not None else f", persistencia {j.pers:g} m") for j in J] or ["- Ninguna registrada."]
    s += ["", "## Cuñas", "", f"Agua: {m['amb'].agua.lower()}" + (f", {m['amb'].hw:.0f} m sobre la corona" if m["amb"].hw else f", {m['amb'].p_kpa:.0f} kPa" if m["amb"].p_kpa else "") + f". Esfuerzos: {m['amb'].confina.lower()} (σv {m['amb'].sv:.1f} MPa, K {m['amb'].k:.1f}, kn/ks {m['amb'].kn_ks:.0f}). Sacudidas: " + (", ".join(f"{q[0]} {q[1]:.2f} g" for q in m["amb"].sacudidas) + f", FS pedido {m['amb'].fs_din:.2f}" if m["amb"].sacudidas else "ninguna") + ".", "",
          "| Elemento | Superficie | Planos | Peso (t) | Modo | FS seco | FS con agua | FS con agua y esfuerzos | FS de diseño | FS con sacudida |", "|---|---|---|---|---|---|---|---|---|---|"]
    s += [f"| {k.elem} | {k.cara} | {' + '.join(k.planos)} | {k.peso:.1f} | {k.modo} | {' | '.join(_x(v) for v in k.casos)} | {_x(k.est)} | {_x(k.sac) if k.din else '—'} |" for _, k in W]
    if R.vecinos:
        s += ["", "## Efecto del tajeo en las labores", ""] + [f"- {n}: a {v.d:.1f} m; {tj.lectura(v, m['ucs'])[0]}. Zona rota {v.rota0:.2f} → {v.carga.rota:.2f} m." for n, v in R.vecinos.items()]
    s += ["", "## Sostenimiento", "", "| Elemento | Superficie | Sostenimiento | FS | Manda | Shotcrete (cm) | Malla | Cimbras | Cantidad | Metros |", "|---|---|---|---|---|---|---|---|---|---|"]
    s += [f"| {f['Elemento']} | {f['Superficie']} | {f['Sostenimiento']} | {f['FS']} {'cumple' if f[''] == '✅' else 'NO CUMPLE'} | {f['Manda']} | {f['Shotcrete (cm)'] or '—'} | {f['Malla']} | {f['Cimbras']} | {f['Cantidad']} | {f['Metros']} |" for f in F]
    s += [""] + [f"- Intersección {i.n}: {i.nc} cables de {i.L:g} m (FS {i.fs:.2f})." for i in R.nudos] + [f"- {q}" for q in txt]
    return "\n".join(s + ["", "Prediseño académico: debe revisarlo un ingeniero responsable.", "", FIRMA])
