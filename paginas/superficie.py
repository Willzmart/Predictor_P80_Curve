"""Voladura de superficie: una página de RumiRurak."""
import math

import numpy as np
import pandas as pd
import streamlit as st

from comun import ml_ui, sup
from core import fragmentation as fr
from superficie import diseno as D
from superficie import graficos as G
from superficie import graficos3d as G3
from superficie import motor as M
from superficie.diseno import fm, fx, gr, pl

ss = st.session_state
sup.sincronizar()                                                 # la roca viene de «Macizo rocoso»
S = ss.S                                                          # entradas: única fuente de verdad; los widgets solo la reflejan

EXPL = {k: e.n for k, e in M.EXP.items()}
OPC = dict(
    col=EXPL, fon={"": "Ninguno", **EXPL}, rmd={10: "Friable", 20: "En bloques", 50: "Masivo"},
    jps={10: "Menos de 0.1 m", 20: "0.1 a 1 m", 50: "Más de 1 m"},
    jpo={10: "Horizontal", 20: "Buza hacia la cara libre", 30: "Rumbo normal al frente", 40: "Buza hacia el macizo"},
    tres={True: "Tresbolillo", False: "Cuadrada o rectangular"}, maq={i: m.n for i, m in enumerate(M.MAQ)},
    adPre={False: "Continua y desacoplada", True: "Al fondo con cámara de aire"},
    adp={"": "Sin cámara de aire", "sup": "Arriba, bajo el taco", "med": "Intermedia", "fon": "Al fondo"},
    sal={"v": "En V, al centro", "lat": "Lateral, desde un extremo", "fila": "Fila por fila, instantánea"},
    nor={"us": "USBM RI 8507, vivienda", "d1": "DIN 4150-3, industrial", "d2": "DIN 4150-3, vivienda", "d3": "DIN 4150-3, sensible"},
    oR={0: "Granito", 1: "Mármol", 2: "Caliza marmórea"}, qe={0: "Descubierto", 1: "Semienterrado", 2: "Enterrado"},
    qf={0: "Gelatinoso", 1: "Menos potente"}, agua={"": "Secos", "hum": "Húmedos (paredes mojadas)", "est": "Con agua estancada", "flu": "Con agua que fluye"})
VACIO = dict(cara="Como el taladro", b1="Igual a B", gp="Todos", angPre="Igual al talud", lpre="Hasta el pie", vpen="Sin medir")
ENTERO = {"nf", "nt", "gp"}
RUTAS = ["Ruta A — Kuz-Ram", "Ruta B — Modelo ML híbrido"]
ANCHO = 156                                                       # dos campos por línea en un celular


# ---------------------------------------------------------------- piezas de interfaz
def _cambio(k):
    v = ss[f"w_{k}"]
    if v is None and k not in VACIO:
        return                                                    # campo borrado: se conserva el valor anterior
    D.fijar(S, k, v)


def campo(k, etiqueta, ancho=ANCHO, **kw):
    """Un campo ligado a S[k]: lista, casilla, texto o número según el tipo de dato."""
    w, v = f"w_{k}", S[k]
    com = dict(key=w, on_change=_cambio, args=(k,), **kw)
    if k in OPC:
        ss[w] = v
        st.selectbox(etiqueta, list(OPC[k]), format_func=OPC[k].get, width=max(ancho, 220), **com)
    elif isinstance(D.DEF[k], bool):
        ss[w] = v
        st.checkbox(etiqueta, **com)
    elif isinstance(D.DEF[k], str):
        ss[w] = v
        st.text_input(etiqueta, max_chars=80, **com)
    else:
        a, b = D.LIM[k]
        t = int if k in ENTERO else float
        ss[w] = None if v is None else t(v)
        if v is not None:
            a, b = min(a, v), max(b, v)
        paso = 1 if t is int else .01 if b - a <= 1 else .1 if b - a <= 40 else 1.
        st.number_input(etiqueta, t(a), t(b), value=None, step=t(paso), format="%d" if t is int else "%.6g", placeholder=VACIO.get(k), width=ancho, **com)


def fila(*campos, **kw):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        for k, e in campos:
            campo(k, e, **kw)


def tabla(pares):
    if pares:
        t = [(a, b.replace(" ", "\u00a0") if len(b) < 20 else b) for a, b in pares]
        st.markdown("| | |\n|:--|--:|\n" + "\n".join(f"| {a} | **{b}** |" for a, b in t))


def avisos(lista):
    for grave, caja in ((True, st.warning), (False, st.info)):
        t = [a for a, g in lista if g == grave]
        if t:
            caja("\n".join(f"- {a}" for a in t) if len(t) > 1 else t[0])


def figura(f, clave):
    st.plotly_chart(f, key=clave, config=G.CFG, width="stretch")


def modo(clave, ops, inicial=0):
    """Selector de vista que recuerda lo elegido al cambiar de sección o de página."""
    m = ss.setdefault("vista_sup", {})
    v = m.get(clave) if m.get(clave) in ops else ops[inicial]
    m[clave] = st.segmented_control("Vista", ops, default=v, key=f"ed_v_{clave}", label_visibility="collapsed") or v
    return m[clave]


def en3d(f, clave, v=1, nota=""):
    st.plotly_chart(f, key=clave, config=G3.E.CFG, width="stretch")
    st.caption("Arrastra para girar, pellizca o usa la rueda para acercar, y toca la leyenda para ocultar elementos." +
               (f" La vertical está ampliada {fx(v)} veces." if v > 1.2 else "") + (" " + nota if nota else ""))


def editor(nombre, firma, filas, columnas, config, **kw):
    """Tabla editable. La base se rehace solo si cambia la firma, para no perder lo que se está escribiendo."""
    ed = ss.setdefault("ed", {})
    if nombre not in ed or ed[nombre][0] != (firma, ss.v):
        ed[nombre] = ((firma, ss.v), pd.DataFrame(filas, columns=columnas), ss.get("ned", 0))
        ss.ned = ss.get("ned", 0) + 1
    _, base, n = ed[nombre]
    return st.data_editor(base, key=f"ed_{nombre}_{n}", column_config=config, hide_index=True, width="stretch", **kw)


def reemplazar(T, msg=""):
    """Cambia todo el diseño (abrir, nuevo) y rehace las tablas editables."""
    S.clear()
    S.update(T)
    ss.v += 1
    ss.na += 1                                                    # vacía el selector de archivo
    ss.msg = msg


# ---------------------------------------------------------------- archivos
def _abrir():
    f = ss.get(f"archivo_{ss.na}")
    if f is None:
        return
    try:
        T = D.abrir(f.getvalue().decode("utf-8-sig"))
        otra = sup.adoptar(T)
        reemplazar(T, "Diseño abierto." + (" Su roca quedó guardada en Macizo rocoso como roca propia de superficie." if otra else ""))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        ss.msg = f"No se pudo abrir: {e}" if "RumiRurak" in str(e) else "No se pudo abrir: el archivo no es un diseño válido."


with st.sidebar:
    st.header("Archivo")
    st.file_uploader("Abrir un diseño guardado (JSON)", type="json", key=f"archivo_{ss.na}", on_change=_abrir,
                     help="Sirve el JSON de esta app y el de la app para celular.")
    st.button("Empezar un diseño nuevo", on_click=lambda: reemplazar(D.nuevo(), "Diseño nuevo."), width="stretch")
    st.caption("La app no guarda nada en el servidor. Antes de cerrar, descarga el JSON desde Resumen.")

# ---------------------------------------------------------------- encabezado
R = D.calcular(S)
I = D.INF[S["mod"]]
st.title("Voladura de superficie", anchor=False)


def _modulo():
    D.cambiar_modulo(S, ss.w_mod)


ss.w_mod = S["mod"]
st.selectbox("¿Qué vas a volar?", list(D.INF), format_func=lambda k: f"{D.INF[k].g}: {D.INF[k].n}", key="w_mod", on_change=_modulo)
st.caption(f"{I.d}. {I.r}.")
if ss.msg:
    st.toast(ss.msg)
    ss.msg = ""


def kpis(lista):
    with st.container(horizontal=True):
        for a, b, *d in lista:
            st.metric(a, b, d[0] if d else None, delta_color="inverse" if d else "normal", width=ANCHO)


# ---------------------------------------------------------------- módulos sin malla
if R.aux:
    a = D.auxiliares(S)
    kpis(a.kpi)
    if S["mod"] == "orna":
        fila(("oR", "Roca"), ("oA", "Ancho del corte (m)"), ("oH", "Alto del corte (m)"), ("oD", "Diámetro del taladro (mm)"),
             ("od", "Ø del ánima del cordón (mm)"), ("orho", "Densidad de la carga (g/cm³)"), ("oPE", "Presión específica (MPa)"))
    else:
        fila(("qa", "Largo del bolo (m)"), ("qb", "Ancho (m)"), ("qc", "Alto (m)"), ("qe", "Condición"), ("qf", "Explosivo"))
    avisos(a.avisos)
    f3, nota3 = G3.bloque(S)
    en3d(f3, "g3_blo", nota=nota3)
    tabla(a.tabla)
    st.caption(a.nota)
    st.stop()

if R.ok:
    lim = f"sobre {fx(R.lim)}" if R.ppv > R.lim else None
    kpis([("P80 (Kuz-Ram)" if ss.get("sup_ruta") == RUTAS[1] else "P80", f"{fx(R.k.p80, 0)} cm") if R.kz else ("Más de 3 t", "50 %" if S["ucs"] >= 100 else "30 %") if S["mod"] == "escollera" else ("Consumo", f"{fx(R.kgm3, 2)} kg/m³"),
          ("Factor de carga", f"{fx(R.t.fc, 2)} kg/t"), (f"PPV a {fx(S['dist'], 0)} m (mm/s)", fx(R.ppv), *([lim] if lim else [])), ("Costo PyV", f"{fx(R.ust, 2)} US\\$/t")])
else:
    st.error("El taco no deja espacio para la carga, o no hay filas que volar. Baja el taco o revisa altura, pasadura y diámetro en Diseño.")

SEC = ["Diseño", "Estructuras", "Salida", "Análisis", "Campo", "Resumen"]
sec = st.segmented_control("Sección", SEC, default="Diseño", key="sec", label_visibility="collapsed") or "Diseño"
if ss.get("sec_prev") != sec:                                     # al volver a una sección, sus tablas parten de S
    ss.sec_prev, ss.v = sec, ss.v + 1
if not R.ok and sec not in ("Diseño", "Estructuras"):
    st.stop()


# ================================================================ DISEÑO
def contorno_ui():
    if I.cara:
        st.subheader("Talud, buffer y precorte", anchor=False)
        fila(("cara", "Ángulo de la cara libre (°)"), ("b1", "Cresta a la fila 1 (m)"))
        y = M.burden_fila1(R.p)
        st.caption(f"Burden real de la fila 1: {fm(y.cresta)} m en la cresta y {fm(y.pie)} m al pie." if (S["cara"] or 0) > 0 or (S["b1"] or 0) > 0 else
                   "Sin dato, la cara se toma paralela al taladro. Mídela para ver el burden real al pie.")
    if I.pared:
        campo("pared", "Hay talud final detrás de la última fila")
        if S["pared"]:
            fila(("ang", "Ángulo del talud final (°)"), ("dbp", "Última fila al precorte, al pie (× B)"))
            if I.pared != "pre":
                campo("buf", "Fila buffer: la última línea de taladros va amortiguada")
                if S["buf"]:
                    fila(("bfB", "Burden del buffer (× B)"), ("bfS", "Espaciamiento del buffer (× S)"), ("bfQ", "Consumo del buffer (× producción)"))
                    campo("bufA", "Dejar aire sobre la carga del buffer, con tapón")
            campo("pre", "Línea de precorte sobre el talud")
            if S["pre"]:
                fila(("angPre", "Ángulo del precorte, 0 a 90 (°)"), ("lpre", "Largo del taladro (m)"), ("Dp", "Ø del precorte (mm)"), ("sPre", "Espaciamiento (× Ø)"),
                     ("adel", "Adelanto a la producción (ms)"), ("gp", "Taladros de precorte por retardo"), ("adPre", "Carga del precorte"))
                st.caption("El ángulo se mide desde la horizontal: 90° es vertical y 0° es horizontal. El corte siempre pasa por el pie del talud; a 0° se perfora desde el pie de la cara libre.")
            if R.ok:
                tabla(D.resumen_contorno(S, R))


def _inc(i):
    v = ss[f"w_inc_{i}"]
    if i == "b":
        S["incB"] = v
    else:
        a = list(S["incs"] or [])
        S["incs"] = [v if k == i else a[k] if k < len(a) else None for k in range(max(len(a), i + 1))]


def _iguales():
    S["incs"], S["incB"] = [], None


def inclinacion_ui():
    if not (I.cara and S["nf"] > 1 and R.ok):
        return
    st.subheader("Inclinación por fila", anchor=False)
    st.caption("Grados desde la vertical. Vacío usa la inclinación general. El burden de diseño se mantiene al nivel del piso.")
    n = R.nr - (1 if R.buf else 0)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        for i in [*range(n), *(["b"] if R.buf else [])]:
            v = S["incB"] if i == "b" else S["incs"][i] if i < len(S["incs"]) else None
            ss[f"w_inc_{i}"] = None if v is None else float(v)
            st.number_input(f"Fila {n + 1}, buffer (°)" if i == "b" else f"Fila {i + 1} (°)", 0., 50., value=None, step=1., format="%.6g", key=f"w_inc_{i}", placeholder=gr(S["inc"]),
                            on_change=_inc, args=(i,), width=ANCHO)
    with st.container(horizontal=True):
        if R.p.pared:
            st.button("Repartir hasta el talud", on_click=D.repartir, args=(S, R))
        st.button("Todas iguales", on_click=_iguales)
    st.markdown("| A la fila anterior | Ángulo | Arriba | Al piso |\n|:--|--:|--:|--:|\n"
                + "\n".join(f"| {a} | {gr(b)}° | {fm(c)} m | {fm(d)} m |" for a, b, c, d in D.distancias_filas(S, R)))


def _metodo():
    if ss.w_met:
        D.usar(S, ss.w_met)


def _p80():
    q = D.buscar_p80(S, R)
    ss.msg = (f"Malla de {fx(q.B)} × {fx(q.S)} m, la más abierta que cumple {fx(S['obj'], 0)} cm según Kuz-Ram." if q else
              "Ninguna malla entre 18 y 40 diámetros llega a ese P80 con este explosivo. Prueba otro diámetro o explosivo.")


def _con_agua(comb):
    T = D.con_agua(S, comb)
    for k in ("col", "fon", "B", "S", "T", "J", "lf", "met", "nt", "nf", "fcol"):
        S[k] = T[k]


def agua_ui():
    """Qué cambia en la malla si los taladros tienen agua."""
    grave = any(g for _, g in D.agua_mal(S, R))
    with st.expander("Diseño con agua", expanded=grave):
        if grave:
            casos = [("Tu diseño", S), ("Todo con explosivo resistente", D.con_agua(S))]
            comb = S["agua"] == "est" and "lf" not in (I.oc or []) and "fon" not in (I.oc or [])
            if comb:
                C_ = D.con_agua(S, True)
                comb = not any(g for _, g in D.agua_mal(C_, D.calcular(C_)))      # en taladros cortos el agua llega al ANFO
                if comb:
                    casos.append(("Emulsión en el agua, tu explosivo arriba", C_))
            T = [f for f in (D.fila_agua(n, x) for n, x in casos) if f]
            st.dataframe(pd.DataFrame(T), hide_index=True, width="stretch")
            st.caption("Usa tus precios de «Resumen»: el de columna para ANFO y mezclas ligeras, y el de fondo para emulsión. El costo no incluye accesorios ni bombeo.")
            if len(T) > 1 and T[1]["Energía (MJ/m³)"] < .85 * T[0]["Energía (MJ/m³)"]:
                st.warning(f"Con el explosivo resistente la regla abre la malla y la energía baja de {T[0]['Energía (MJ/m³)']} a {T[1]['Energía (MJ/m³)']} MJ/m³. El ahorro de esta tabla puede ser roca más gruesa: revisa el P80 y cierra la malla si hace falta.")
            with st.container(horizontal=True):
                st.button("Usar explosivo resistente", on_click=_con_agua, args=(False,), type="primary")
                if comb:
                    st.button("Usar carga combinada", on_click=_con_agua, args=(True,))
            if comb:
                st.caption("La carga combinada pide bombear el agua que la emulsión empuja hacia arriba antes de echar el ANFO. La malla se queda con el explosivo de columna, que es el que cubre más taladro. La fila buffer se carga toda con el del fondo.")
        else:
            st.success("Los explosivos que tocan el agua la resisten.")
        o = ["Bombea el agua cuando puedas. Si cargas mezcla desde arriba sobre agua, se forma una zona mezclada que ocupa buena parte de la columna; con manguera desde el fondo, la emulsión saca el agua.",
             "Pon el cebo fuera de esa zona mezclada. Con 50 % o más de emulsión, el cebo al fondo sí detonó (Schettler y Brashear, 1996; tubos de 150 mm, con menos confinamiento que en roca).",
             "Mide el agua de cada taladro y anótala en «Control de taladros»: la app avisa taladro por taladro."]
        for t in o:
            st.markdown("- " + t)


def seccion_diseno():
    if R.ok:
        if modo("dis", ["Vista 3D", "Sección"]) == "Vista 3D":
            f, v = G3.banco(S, R)
            en3d(f, "g3_ban", v, "El grosor de los taladros está exagerado.")
        else:
            f, v = G.seccion(S, R)
            figura(f, "g_sec")
        st.caption(f"{fx(R.t.L)} m por taladro{' en promedio' if R.t.prom else ''}. Toca un taladro para ver su carga. Su ancho está exagerado"
                   + (f" y la escala vertical está ampliada {fx(v)} veces." if v > 1.2 else "."))
        avisos(D.avisos_diseno(S, R))
        tabla(D.resumen_modulo(S, R))
        if R.p.filas is not None:
            with st.expander("Ver las filas una por una"):
                st.dataframe(pd.DataFrame([{"Fila": i + 1, "Corte (m)": fm(a.H), "B (m)": fm(a.B), "S (m)": fm(a.S), "J (m)": fm(a.J), "Taco (m)": fm(a["T"]),
                                            "kg/taladro": fx(next(h for h in R.hs if h.r == i).t.Q), "Taladros": a.nt} for i, a in enumerate(R.p.filas)]), hide_index=True, width="stretch")
    st.subheader("Taladro y explosivo", anchor=False)
    ver = [("D", "Diámetro (mm)"), ("H", {"rampa": "Profundidad del nuevo nivel (m)", "zanja": "Profundidad (m)", "cimen": "Profundidad (m)", "nivel": "Altura en la primera fila (m)",
                                          "prevol": "Altura de tongada (m)"}.get(S["mod"], "Altura de banco (m)")), ("inc", "Inclinación desde vertical (°)"), ("col", "Explosivo de columna"), ("fon", "Explosivo de fondo")]
    oc = I.oc or []
    fila(*[c for c in ver if c[0] not in oc])
    fila(("agua", "Agua en los taladros"), *([("hw", "Agua en el fondo (m)")] if S["agua"] == "est" else []))
    ss["agua_sup"] = S["agua"]
    if S["agua"] and R.ok:
        agua_ui()
    ET = dict(Cc="Cazo de la excavadora (m³)", redB="Burden reducido, m/(kg/m)½", pend="Pendiente de la rampa (%)", anc="Ancho de la rampa (m)", hmin="Corte mínimo a volar (m)", AZ="Ancho de la zanja (m)",
              lgz="Largo de la voladura (m)", Hf="Altura en la última fila (m)", Lz="Largo de las zapateras (m)", maq="Equipo que arranca después")
    if I.f:
        fila(*[(k, ET[k]) for k in I.f])

    st.subheader("Malla de diseño", anchor=False)
    st.caption("Calculada con la regla del manual para este trabajo. Puedes editarla." if S["met"] == "manual" else f"Calculada con {D.METODOS[S['met']]}." if S["met"] else "Editada a mano.")
    ver = [("B", "Burden a la profundidad final (m)" if S["mod"] == "rampa" else "Burden B (m)"), ("S", "Espaciamiento S (m)"), ("T", "Taco T (m)"),
           ("J", "Pasadura J, negativa (m)" if S["mod"] == "desp" else "Pasadura J (m)"), ("lf", "Carga de fondo (m)"), *([("fcol", "Acoplamiento de columna (0 a 1)")] if I.fc else []),
           ("nf", {"cimen": "Filas a cada lado del cuele", "zanja": "Avances a lo largo"}.get(S["mod"], "Filas")), ("nt", "Taladros por fila"), ("tres", "Disposición")]
    fila(*[c for c in ver if c[0] not in oc])
    if S["met"] != "manual" and S["mod"] != "rampa":
        st.button("Volver a la regla del manual", on_click=D.usar, args=(S, "manual"))
    if I.met:
        x = M.mallas(D.parametros(S))
        ss.w_met = S["met"] if S["met"] in x else None
        st.radio("Burden según cada método: elige uno para usar su malla", list(x), format_func=lambda k: f"{D.METODOS[k]}: {fx(x[k].B)} m", key="w_met", on_change=_metodo, index=None)
        if S["D"] > 172:
            st.caption("Langefors nació para diámetros pequeños; a este diámetro sobreestima.")
    if I.obj and R.ok:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            campo("obj", "P80 objetivo (cm)")
            st.button("Buscar malla", on_click=_p80)
    if R.ok:
        contorno_ui()
        inclinacion_ui()
        if I.aire:
            st.subheader("Cámara de aire en los taladros", anchor=False)
            fila(("adp", "Posición en producción"), *([("ad", "Largo de la cámara (m)")] if S["adp"] else []), *([("pt", "Tapón (US$/unidad)")] if R.tap else []))
            t = R.hs[0].t
            if S["adp"] and t.aire:
                q = t.ad * t.qc
                st.caption(f"Cámara de {fm(t.aire.a)} a {fm(t.aire.b)} m. Quita {fx(q, 0)} kg por taladro, {fx(100 * q / (t.Q0 or t.Q + q), 0)} % de la carga. "
                           "Kuz-Ram solo ve menos explosivo, así que muestra un P80 más grueso; el efecto real del aire se mide con pruebas.")
            else:
                st.caption("El aire reemplaza parte de la columna, nunca la carga de fondo.")

    st.subheader("Voladura y roca", anchor=False)
    campo("id", "Código de la voladura")
    sup.roca(st, ("ucs", "gamma", "vp", "e", "st", "hd", "rmr", "gsi"))
    if R.ok:
        t, d = R.t, lambda v: fx(v, 1 if v < 20 else 0)
        st.subheader("Carga por taladro" + (", en promedio" if t.prom else " de producción"), anchor=False)
        tabla([*([(f"Fondo, {R.p.fon.n}", f"{d(t.Qf)} kg, a {fx(t.qf)} kg/m")] if t.lf else []), (f"Columna, {R.p.col.n}", f"{d(t.Qc)} kg, a {fx(t.qc)} kg/m"), ("Total", f"{d(t.Q)} kg"),
               ("Consumo específico", f"{fx(R.kgm3, 3)} kg/m³"), ("Factor de energía", f"{fx(t.fe, 2)} MJ/t"), ("Rendimiento de arranque", f"{fx(t.ra)} m³/m")])


# ================================================================ ESTRUCTURAS
def _ejemplo():
    D.ejemplo_estructuras(S)
    ss.v += 1


def _limpiar():
    S["jun"], S["fal"] = [], []
    ss.v += 1


def _cerrar():
    ss.msg = D.cerrar_malla(S, R)


def seccion_estructuras():
    n = len(S["jun"])
    st.subheader("Discontinuidades y fallas", anchor=False)
    if n or S["fal"]:
        st.caption(f"{pl(n, 'junta')} en {pl(len(R.fam.out), 'familia')} y {pl(len(S['fal']), 'falla')}. Polos en red equiárea, hemisferio inferior. Las fallas no entran en las familias.")
        st.button("Quitar todo", on_click=_limpiar)
    else:
        st.caption("Registra lo que mapeaste en el banco. Con eso la app corrige la volabilidad, reparte la carga y revisa el talud.")
        st.button("Cargar un ejemplo", type="primary", on_click=_ejemplo)
    figura(G.estereograma(S, R), "g_est")
    fila(("az", "Azimut de salida, hacia la cara libre (°)"), ("cono", "Radio para agrupar familias (°)"))
    if R.fam.out:
        st.markdown("| Familia | Buz./dir. | Datos | Fisher K | Espac. |\n|:--|:--|--:|--:|--:|\n" + "\n".join(
            f"| {f.n} | {fx(f.d, 0)}/{fx(f.a, 0)} | {f.N} | {fx(f.K, 0)} | {fx(f.s) + ' m' if f.s > 0 else '—'} |" for f in R.fam.out))

    def num(t, a, b, **k):
        return st.column_config.NumberColumn(t, min_value=a, max_value=b, format="%.6g", **k)
    st.markdown("**Juntas y estratos.** Escribe en la última fila o pega desde Excel o Dips.")
    df = editor("jun", 0, [(j["d"], j["a"], j["s"] or None, j["ap"] or None) for j in S["jun"]], ["d", "a", "s", "ap"], dict(
        d=num("Buzamiento (°)", 0, 90), a=num("Dirección (°)", 0, 360), s=num("Espaciamiento (m)", 0, 50), ap=num("Abertura (mm)", 0, 1000)), num_rows="dynamic", height=250)
    J = D.limpiar_juntas(df.values.tolist())
    st.markdown("**Fallas.** Ubica un punto de la traza en la cresta: metros detrás de la cara libre y metros desde el primer taladro de la fila 1.")
    rel = [a[0] for a in M.ABS]
    dk = editor("fal", 0, [(f["n"], f["d"], f["a"], f["e"], f["x"], f["y"], rel[f["r"]], f["phi"]) for f in S["fal"]], ["n", "d", "a", "e", "x", "y", "r", "phi"], dict(
        n=st.column_config.TextColumn("Nombre", max_chars=16), d=num("Buzamiento (°)", 0, 90), a=num("Dirección (°)", 0, 360), e=num("Espesor (m)", .01, 20), x=num("Detrás de la cara (m)", -100, 1000),
        y=num("A lo largo (m)", -100, 1000), r=st.column_config.SelectboxColumn("Relleno", options=rel, default=rel[3]), phi=num("Fricción (°)", 1, 79, default=20)), num_rows="dynamic")
    K = D.limpiar_fallas([dict(f, r=rel.index(f["r"]) if f["r"] in rel else 3) for f in dk.to_dict("records")])
    mal = len(df.dropna(how="all")) - len(J), len(dk.dropna(subset=["d", "a", "e", "x", "y"], how="all")) - len(K)
    if sum(mal):
        st.caption(f"Sin usar todavía: {pl(mal[0], 'junta')} y {pl(mal[1], 'falla')} con datos incompletos o fuera de rango.")
    if J != S["jun"] or K != S["fal"]:
        S["jun"], S["fal"] = J, K
        st.rerun()

    st.subheader("Volabilidad (Lilly)", anchor=False)
    li = R.li or {}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        for a, b in dict(rmd="Tipo de macizo, RMD", jps="Separación de juntas, JPS", jpo="Orientación, JPO").items():
            campo(a, b, disabled=li.get(a) is not None, help="Sale de las familias de arriba." if li.get(a) is not None else None)
    if R.ok:
        st.subheader("Efecto en la malla", anchor=False)
        if modo("mac", ["Vista 3D", "Planta"]) == "Vista 3D":
            f, v = G3.macizo(S, R)
            en3d(f, "g3_mac", v, "Las familias no tienen posición propia: se muestra un plano de cada una repartido a lo largo del frente." if R.fam.out else "")
        else:
            figura(G.planta(S, R, "fallas"), "g_plf")
        avisos(D.avisos_macizo(S, R))
        campo("autoL", "Pasar las familias a la volabilidad (RMD, JPS, JPO)")
        campo("corta", "Retirar explosivo donde el taladro cruza una falla")
        campo("mover", "Correr las bocas que caen dentro de una falla")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            campo("mar", "Margen inerte a cada lado (m)")
            campo("Mb", "Bloque máximo admisible (m)")
            if I.obj:
                st.button("Cerrar la malla a las juntas", on_click=_cerrar)
        cr = [h for h in R.hs if h.fa]
        if cr:
            with st.expander(f"Ver los {len(cr)} taladros que cruzan fallas"):
                st.dataframe(pd.DataFrame([dict(Taladro=h.id, Falla="; ".join(f.n + (", paralela" if f.ras else f" a {fx(f.t)} m") for f in h.fa),
                                                Carga="; ".join(f"{fx(a)} a {fx(b)} m" for a, b in D.tramos(h)) or "sin carga", kg=fx(h.t.Q, 0)) for h in cr]), hide_index=True, width="stretch")

    st.subheader("Estabilidad y sostenimiento del talud", anchor=False)
    P = D.planos_talud(S, R)
    k = M.cinematica(P, S["az"], S["tal"], S["Ht"], S["sg"] * 9.81, S["cap"], S["fso"])
    o = [(f"Plano en {q.n}", fx(q.FS, 2), "No requiere para el FS objetivo" if not q["T"] else f"{fx(q['T'], 0)} kN por metro de talud: un perno cada {fx(q.m2)} m²"
          + (". No es práctico: conviene tender el talud" if q.m2 < 1 else "") + ", anclado detrás del plano") for q in k.plano]
    o += [(f"Cuña {q.n}", fx(q.FS, 2), f"Línea {fx(q.pl, 0)}/{fx(q.tr, 0)}: dimensionar en un programa de cuñas" if q.FS < S["fso"] else "Cumple solo con fricción") for q in k.cuna[:8]]
    o += [(f"Vuelco en {q.n}", "—", "Pernos que cosan los bloques y control de agua") for q in k.vuelco]
    st.write("Agrega juntas o fallas para revisar el talud." if not P else f"Con el talud a {fx(S['tal'], 0)}° estas estructuras no forman planos, cuñas ni vuelco posibles." if not o else
             f"Con el talud a {fx(S['tal'], 0)}° son geométricamente posibles: " + ", ".join(pl(len(k[a]), b) for a, b in (("plano", "plano"), ("cuna", "cuña"), ("vuelco", "vuelco")) if k[a]) + ".")
    fila(("tal", "Ángulo del talud (°)"), ("Ht", "Altura del talud (m)"), ("phj", "Fricción de juntas (°)"), ("cj", "Cohesión de juntas (kPa)"), ("cap", "Capacidad por perno (kN)"), ("fso", "FS objetivo"))
    if o:
        st.markdown("| Mecanismo | FS | Sostenimiento |\n|:--|--:|:--|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in o))
    st.page_link(ss._pags["taludes"], label="Diseñar el sostenimiento completo del talud (agua, sismo, cuñas, circular)", icon=":material/arrow_forward:")
    st.caption("Prefactibilidad: supone juntas continuas, talud seco y sin grieta de tracción. La cuña se evalúa solo con fricción y no se dimensiona su sostenimiento.")


# ================================================================ SALIDA
def _ley():
    d = []
    for l in (ss.get("reg") or "").splitlines():
        v = [D._num(x) for x in l.replace(";", " ").split()]
        if len(v) >= 3 and all(x > 0 for x in v[:3]):
            d.append(v[:3])
    q = M.ajuste(d)
    if not q or q.n <= 0:
        ss.msg = "Necesito al menos 3 registros válidos con distancias escaladas distintas, donde la PPV baje al alejarse."
        return
    S["Kv"], S["nv"] = M.r(q.K95, 1), M.r(q.n, 3)
    ss.msg = f"{q.N} registros: K medio {fx(q.K, 0)}, n {fx(q.n, 2)}, R² {fx(q.r2, 2)}. Se usa K = {fx(q.K95, 0)}, la recta desplazada 1.645 desviaciones hacia el lado seguro."


def seccion_salida():
    q = R.sq
    st.subheader("Secuencia de salida", anchor=False)
    st.write(f"{len(R.hs)} taladros en {fx(q.fin, 0)} ms." + (f" Antes salen {len(R.pc)} de precorte con {fx(q.mp, 0)} kg por retardo." if R.pc else "")
             + f" En la ventana de 8 ms más cargada salen {q.n} taladros con **{fx(q.mic, 0)} kg**.")
    if modo("sal", ["Vista 3D", "Planta"]) == "Vista 3D":
        f, v = G3.salida(S, R)
        en3d(f, "g3_sal", v, "Los números son los milisegundos de salida.")
    else:
        figura(G.planta(S, R), "g_pla")
    fila(("trb", "Entre taladros (ms)"), ("trf", "Entre filas (ms)"), ("sal", "Salida"))
    st.button("Usar tiempos del manual", on_click=D.tiempos_manual, args=(S,))
    avisos(D.avisos_secuencia(S, R))
    st.subheader("Vibración en el punto a proteger", anchor=False)
    (st.warning if R.ppv > R.lim else st.success)(f"**{fx(R.ppv)} mm/s** a {fx(S['dist'], 0)} m, {'sobre' if R.ppv > R.lim else 'bajo'} el límite de {fx(R.lim)} mm/s. "
                                                  f"Carga máxima por retardo para cumplir: **{fx(R.wm, 0)} kg**.")
    fila(("dist", "Distancia (m)"), ("Kv", "K del sitio"), ("nv", "n del sitio"), ("frec", "Frecuencia (Hz)"), ("nor", "Límite"))
    ds = [math.floor(S["dist"] * f + .5) or 1 for f in (.4, .7, 1, 1.5, 2.5)]
    st.markdown("| Distancia | Carga máxima por retardo | PPV de este diseño |\n|--:|--:|--:|\n"
                + "\n".join(f"| {fx(d, 0)} m | {fx(M.wmax(d, R.lim, S['Kv'], S['nv']), 0)} kg | {fx(M.ppv(d, q.mic, S['Kv'], S['nv']))} mm/s |" for d in ds))
    with st.expander("Ajustar K y n con tus registros"):
        st.text_area("Una fila por registro: distancia (m), carga por retardo (kg), PPV (mm/s)", key="reg", placeholder="250 480 21,5")
        st.button("Ajustar ley", on_click=_ley)
    st.page_link(ss._pags["vibsup"], label="Varios puntos, onda elemental y onda aérea", icon=":material/arrow_forward:")
    st.subheader("Proyecciones", anchor=False)
    st.write(f"En una voladura bien controlada el alcance estimado es de **{fx(R.proy.banco, 0)} m**. Si hay bocazo o efecto cráter puede llegar a **{fx(R.proy.crater, 0)} m** "
             f"(fragmentos de {fx(R.proy.roca * 100, 0)} cm). No es el radio de evacuación.")


# ================================================================ ANÁLISIS
def vista_volumen(tipo, corte, plano):
    if modo("vol" + tipo, ["Vista 3D", "Sección"]) != "Vista 3D":
        return plano()
    firma = repr({k: v for k, v in S.items() if k not in ("med", "por")})
    c = ss.setdefault("_vol3", {})
    if c.get(tipo, (None,))[0] != firma:
        with st.spinner("Calculando el volumen…"):
            c[tipo] = (firma, G3.volumen(S, R, tipo, corte))
    f, v, parcial, hay = c[tipo][1]
    n = f"Se calcularon los {G3.MAX_TAL} taladros del centro del frente." if parcial else ""
    if not hay:
        n += " Ninguna zona del volumen alcanza estos niveles."
    en3d(f, f"g3_vol{tipo}", v, n)


def fragmentacion_ml(finos, xf):
    B, SB, dm = R.p.B, R.p.S / R.p.B, S["D"] / 1000
    c = st.columns(3)
    lim = (c[0].number_input("Burden mínimo a evaluar (m)", .2, 20., round(max(18 * dm, .2), 1), .1, key="ml_bmin"), c[1].number_input("Burden máximo a evaluar (m)", .3, 25., round(max(40 * dm, 1.2 * B), 1), .1, key="ml_bmax"))
    with c[2]:
        campo("obj", "P80 objetivo (cm)")
    if lim[1] <= lim[0]:
        st.error("El burden máximo debe ser mayor que el mínimo.")
        return
    r = ml_ui.ruta("superficie", D.variables_ml(S, R), lambda b, s: D.variables_ml(S, R, b, s), B, SB, float(S["obj"]), lim, (1., 1.6), D.DemoML(), ["B", "S", "d_mm", "Hb", "Lt", "Kt", "UCS", "Vp", "rho_r", "VOD"], finos, xf,
                   "Usa un modelo entrenado con **voladuras de banco**: no sirve uno de avance o producción subterránea.")
    if not r:
        return
    f, x = G.kuzram(R, finos=finos), 10 ** np.linspace(-1, math.log10(300), 140)
    f.update_traces(fill="none", selector=dict(fill="tozeroy"))
    f.add_scatter(x=x, y=fr.passing_model(r["curva"], x), mode="lines", line=dict(color="#c8553d", width=4), hovertemplate="%{x:.1f} cm: pasa %{y:.0f} %<extra>Modelo ML</extra>", showlegend=False)
    f.add_scatter(x=[r["p80"]], y=[80], mode="markers+text", marker=dict(size=12, color="#c8553d"), text=[f"ML {fx(r['p80'], 0)} cm"], textposition="bottom right", hoverinfo="skip", showlegend=False)
    figura(f, "g_ml")
    st.caption(f"Roja, tu modelo; verde azulada, Kuz-Ram (P80 {fx(R.k.p80, 0)} cm); azul punteada, xP-frag (P80 {fx(100 * R.xp.p80, 0)} cm). Si el modelo se aparta mucho de las otras dos, revisa las unidades antes de creerle.")
    q = r["optimo"]
    if q and st.button("Usar esta malla", type="primary", key="w_ml_usar"):
        S.update(B=round(q["B"], 1), S=round(q["S"], 1), met="")
        ss.v += 1
        ss.msg = f"Malla de {fx(S['B'])} × {fx(S['S'])} m según el modelo ML" + (" de demostración" if r["demo"] else "") + "."
        st.rerun()


def seccion_analisis():
    k, g = R.k, R.gr
    bajo_n = "La uniformidad de Kuz-Ram salió en su mínimo, 0.4: esta malla queda fuera de lo que el modelo representa y la curva es poco confiable, sobre todo en los finos. Revisa burden, diámetro y largo de carga."
    if g:
        c = st.columns([2, 1], vertical_alignment="bottom")
        finos = c[0].toggle("Modelo de finos (Lownds, 1996)", True, key="an_finos", help="Kuz-Ram suele quedarse corto en finos. Bajo el P40 la curva sigue una ley de potencia de exponente 2/3. No cambia el P50 ni el P80. Apágalo en roca masiva: ahí daría finos de más.")
        xf = c[1].number_input("Contar como fino bajo (cm)", .1, 50., 1., .1, key="an_xf")
        ver = g.pasa if finos else g.pasa0
        if not (R.kz and ss.get("sup_ruta") == RUTAS[1]):
            kpis([("P20", f"{fx(M.tamano(ver, .2))} cm"), (f"Finos bajo {fx(xf)} cm", f"{fx(100 * float(ver(xf)))} %"), ("P20 sin modelo de finos", f"{fx(M.tamano(g.pasa0, .2))} cm")])
    if R.kz:
        ruta = st.radio("Estimación del P80", RUTAS, horizontal=True, key="sup_ruta")
    if R.kz and ruta == RUTAS[1]:
        fragmentacion_ml(finos, xf)
    elif R.kz:
        st.subheader(f"El 80 % pasa {fx(k.p80, 0)} cm y la mitad pasa {fx(k.x50, 0)} cm", anchor=False)
        figura(G.kuzram(R, finos=finos), "g_kr")
        if finos:
            st.caption("Punteada, Kuz-Ram sin finos. Sobre diez curvas medidas en bancos y tajeos, Kuz-Ram da un P20 25 % más grueso en promedio y con este modelo el promedio queda centrado. "
                       "El error de cada voladura sigue siendo de un factor de 1.3, incluso conociendo el P50 y el P80.")
        st.caption(f"Kuz-Ram: factor de roca {fx(k.A)} ({f'dureza de Cunningham, {fx(M.dureza(R.p))}, con tu módulo y tu σci' if S['hf'] else f'0.12 × BI {fx(R.bi, 0)}, con la dureza de Mohs'}), uniformidad {fx(k.n, 2)}, sobre 100 cm queda {fx((1 - float(k.pasa(100))) * 100)} %. "
                   "Compáralo con tu análisis de imágenes o tu modelo de P80 y corrige el factor de roca.")
        if k.n <= .4:
            st.caption(bajo_n)
        q = R.xp
        st.caption(f"Línea azul, xP-frag (Sanchidrián y Ouchterlony, 2017): P20 {fx(100 * q.p20, 0)}, P50 {fx(100 * q.x50, 0)} y P80 {fx(100 * q.p80, 0)} cm. Se ajustó con 169 voladuras tamizadas y su error típico es de 20 %, contra 60 % de Kuz-Ram. "
                   f"Usa la resistencia y el módulo de la roca, {'juntas cada ' + fx(R.sj, 2) + ' m' if R.sj else 'roca sin juntas'} y {fx(R.dtl, 0)} ms entre taladros. No usa el largo del taco. Ya incluye los finos hasta el P5; solo debajo sigue la ley de Lownds.")
        c = st.columns([1, 2])
        lb = 1.45 / max(sum(1 / f.s for f in R.fam.out if f.s and f.s > 0) / 3, 1e-9) if any(f.s for f in R.fam.out) else 1.
        xb = c[0].number_input("Bloque natural medio (m)", .05, 10., float(round(min(max(lb, .05), 10.), 2)), .05, key="an_xb", help="Tamaño medio de los bloques que separan las juntas en la cara. Si mapeaste familias, se estima con su separación.")
        hu, fuera = M.hudaverdi(R.p.B, R.p.S, R.p.H, R.p.D / 1000, R.p.T, R.t.CE * R.t.MJ / R.t.Q / 3.8, xb, R.p.E)
        if fuera:
            c[1].caption(f"Hudaverdi y otros (2012) no aplica a este diseño: queda fuera de su rango en {', '.join(fuera)}. Se ajustó con roca de E entre 9.5 y 32 GPa.")
        else:
            c[1].metric("P50, Hudaverdi y otros (2012)", f"{fx(100 * hu, 0)} cm", help="Ecuación estadística de 62 voladuras con ANFO en seis minas. En otras 42 voladuras, casi todas de las mismas canteras, 73 % quedó dentro de ±30 %.")
        st.caption(f"Estos modelos suponen el cebo cerca del fondo. A media columna, el P50 de Kuz-Ram pasaría de {fx(k.x50, 0)} a {fx(.923 * k.x50, 0)} cm y el P80 de {fx(k.p80, 0)} a {fx(.891 * k.p80, 0)} cm. "
                   "Es un ajuste empírico del tajo Kevitsa (Chi y otros, 2024): 10 voladuras contra 27, con cargas y explosivos no del todo iguales.")
    else:
        if g:
            st.subheader(f"El 80 % pasa {fx(g.p80, 0)} cm y la mitad pasa {fx(g.x50, 0)} cm", anchor=False)
            figura(G.kuzram(R, finos=finos), "g_kr")
        if S["mod"] == "prevol" and k.n <= .4:
            st.caption(bajo_n)
        st.info(dict(escollera="Curva de la tabla 20.10 de López Jimeno, no de Kuz-Ram: la fila sale instantánea y desacoplada. Los tamaños son el lado del cubo del mismo peso y la ley de Lownds reparte los finos, los de menos de 50 kg. "
                               "La tabla no dice cuánto hay entre 200 kg y 1 t, y el bloque mayor se supone de 10 t.",
                     rampa=(f"Kuz-Ram fila por fila, mezclado por volumen: el P80 va de {fx(min(g.filas), 0)} a {fx(max(g.filas), 0)} cm entre filas." + (f" En {g.fuera} de {len(g.filas)} filas la uniformidad cae a su mínimo, 0.4, y su curva es poco confiable, en finos y en bloques. " if g.fuera else " ") if S["mod"] == "rampa" and g else "") + "Tómalo como orientación: las filas someras rompen como cráter y Kuz-Ram no representa eso.",
                     prevol="Curva solo orientativa: la prevoladura abre fracturas, pero no desplaza ni termina de romper la roca. El tamaño final lo da el arranque con el equipo.")[S["mod"]])
    fila(("W", "Desviación de perforación (m)"), ("fA", "Corrección del factor de roca"))
    campo("hf", "Dureza según el módulo y la resistencia (Cunningham, 1987)", help="Es la que usa la malla subterránea: E/3 con E menor de 50 GPa y σci/5 desde ahí. Apagada, usa la dureza de Mohs del manual, que en roca dura daba un "
          "P50 demasiado fino: en Kevitsa, 0.62 veces el medido contra 0.87 con esta.")
    e, d = M.campo(R.p, R.hs, "e"), M.campo(R.p, R.hs, "d")
    st.subheader(f"{fx(e.bajo * 100, 0)} % del banco recibe menos de lo que pide Lilly", anchor=False)
    vista_volumen("e", e, lambda: figura(G.energia(S, R, e), "g_en"))
    st.caption(f"Lilly pide {fx(e.req, 2)} kg/t para BI {fx(R.bi, 0)}; el diseño entrega {fx(e.med, 2)} kg/t. El mapa de Kleine se escala para que su mediana sea ese factor."
               + (f" Sin las fallas serían {fx(e.bajo0 * 100, 0)} %: la diferencia es la sombra de energía detrás de ellas." if R.p.F else ""))
    st.subheader(f"Nuevas fracturas entran {'más de ' if d.borde[1] else ''}{fx(d.pen[1])} m {'en la pared final' if R.p.pared else 'detrás de la última fila'}", anchor=False)
    vista_volumen("d", d, lambda: figura(G.dano(S, R, d), "g_da"))
    q = [M.radio_dano(R.p, R.t, m) for m in (.25, 1, 4)] if R.t.segs else [0, 0, 0]
    st.caption(f"PPV crítica {fx(d.pc, 0)} mm/s. Un taladro de producción extiende fracturas hasta {fx(q[0])} m, crea nuevas hasta {fx(q[1])} m y fractura intensamente hasta {fx(q[2])} m. "
               "No descuenta el efecto del precorte." + (" El halo se reduce al cruzar una falla, pero los gases pueden abrirla: revísala después del disparo." if R.p.F else ""))
    fila(("Kh", "K de Holmberg–Persson"), ("ah", "α de Holmberg–Persson"))


# ================================================================ CAMPO
def _borrar_med():
    S["med"] = {}
    ss.v += 1


def seccion_campo():
    st.subheader("Control de taladros", anchor=False)
    res = st.empty()
    ops = {i: f"Fila {i + 1}" + (", buffer" if R.buf and i == R.nr - 1 else "") for i in range(R.nr)}
    if R.pc:
        ops[R.nr] = "Precorte"
    with st.container(horizontal=True, vertical_alignment="bottom"):
        f = st.selectbox("Fila", list(ops), format_func=ops.get, width=ANCHO)
        campo("tol", "Tolerancia de longitud (m)")
    hs = [h for h in R.todos if h.r == f]
    firma = (f, tuple(round(h.t.L, 2) for h in hs))
    df = editor("med", firma, [(h.id, round(h.t.L, 2), (S["med"].get(h.id) or {}).get("l") or None, (S["med"].get(h.id) or {}).get("w") or None, bool((S["med"].get(h.id) or {}).get("c"))) for h in hs],
                ["id", "L", "l", "w", "c"], dict(
        id=st.column_config.TextColumn("Taladro", disabled=True), L=st.column_config.NumberColumn("Diseño (m)", disabled=True, format="%.1f"),
        l=st.column_config.NumberColumn("Medida (m)", min_value=0., max_value=100., format="%.6g"), w=st.column_config.NumberColumn("Agua (m)", min_value=0., max_value=100., format="%.6g"),
        c=st.column_config.CheckboxColumn("Cargado")))
    for q in df.to_dict("records"):
        l, w = (0 if pd.isna(q[k]) else float(q[k]) for k in "lw")
        if l or w or q["c"]:
            S["med"][q["id"]] = dict(l=l, w=w, c=bool(q["c"]))
        else:
            S["med"].pop(q["id"], None)
    c = {h.id: M.control(h, R.p, D.medida(S, h)) for h in R.todos}
    m = [D.medida(S, h) for h in R.todos]
    res.markdown(f"**{sum(1 for x in m if (x.l or 0) > 0)} de {len(R.todos)}** taladros medidos, {sum(1 for x in m if x.c)} cargados, {sum(1 for x in c.values() if x.av)} con observación. "
                 f"Carga total según lo medido: **{fx(sum(x.kg for x in c.values()), 0)} kg**.")
    st.markdown("**Qué cargar en esta fila**")
    st.dataframe(pd.DataFrame([{"Taladro": h.id, "kg": fx(c[h.id].kg, 1 if h.t.Q < 20 else 0), "Indicación": ". ".join(c[h.id].av + D.instrucciones(h)) or "Según diseño"} for h in hs]),
                 hide_index=True, width="stretch")
    if S["med"]:
        st.button("Borrar todas las mediciones", on_click=_borrar_med)


# ================================================================ RESUMEN
def seccion_resumen():
    c, q = R.co, R.pre or M.N(m=0, n=0, kg=0)
    st.subheader(f"US\\$ {fx(R.ust, 2)} por tonelada, {fx(R.ton, 0)} t voladas", anchor=False)
    st.caption("Precios de ejemplo en dólares: cámbialos por los de tu operación.")
    o = [("Perforación", f"{fx(R.m + q.m, 0)} m", c.per), (R.p.col.n, f"{fx(R.Qc, 0)} kg", c.col), *([(f"{R.p.fon.n} (fondo)", f"{fx(R.Qf, 0)} kg", c.fon)] if R.Qf else []),
         *([("Precorte", f"{fx(q.kg, 0)} kg", c.pre)] if R.pre else []), *([("Tapones", f"{R.tap} und", c.tap)] if R.tap else []), ("Iniciación", f"{R.nc + q.n} cargas", c.ini)]
    st.markdown("| Partida | Cantidad | US\\$ |\n|:--|--:|--:|\n" + "\n".join(f"| {a} | {b} | {fx(v, 0)} |" for a, b, v in o) + f"\n| **Total** | **{fx(R.V, 0)} m³** | **{fx(c.tot, 0)}** |")
    fila(("pD", "Perforación (US$/m)"), ("pc", "Explosivo de columna (US$/kg)"), ("pf", "Explosivo de fondo (US$/kg)"), ("pi", "Iniciación (US$/taladro)"))
    st.subheader("Pedido para almacén", anchor=False)
    tabla([(a["insumo"], f"{fx(a['cantidad'], 0)} {a['unidad']}") for a in D.pedido(R)])
    st.subheader("Tiempo de perforación", anchor=False)
    st.write(f"**{fx(R.hp)} horas** de una perforadora, a {fx(R.vp)} m/h {'medidos' if S['vpen'] else 'estimados con Bauer (rotativa con triconos)'}." if math.isfinite(R.hp) else
             "Escribe la penetración medida. La fórmula de Bauer solo vale para rotativa, desde 165 mm y con roca de 103 a 345 MPa.")
    fila(("vpen", "Penetración medida (m/h)"), ("emp", "Empuje (klb/pulg)"), ("rpm", "Rotación (rpm)"), ("tm", "Maniobra por taladro (min)"), ("ut", "Utilización (%)"))
    st.subheader("Guardar y conectar", anchor=False)
    st.caption("El JSON guarda todo el diseño y se vuelve a abrir desde el menú lateral. Tus otras apps pueden leer de él el macizo, los taladros y el pedido.")
    n = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in S["id"]) or "voladura"
    rep = D.reporte(S, R)
    with st.container(horizontal=True):
        st.download_button("Descargar JSON", D.a_json(S, R), f"{n}.json", "application/json", type="primary")
        st.download_button("Descargar taladros (CSV)", D.a_csv(S, R), f"{n}_taladros.csv", "text/csv")
        st.download_button("Descargar reporte", rep, f"{n}_reporte.txt", "text/plain")
    with st.expander("Ver el reporte"):
        st.code(rep, language=None, wrap_lines=True)
    with st.expander("Qué usa cada cálculo"):
        tabla_ref = "\n".join(f"| {a} | {b} |" for a, b in D.REFERENCIAS)
        st.markdown("| Cálculo | Fuente y criterio |\n|:--|:--|\n" + tabla_ref)
    st.caption("Herramienta de prediseño. No fija el radio de evacuación ni reemplaza el estándar de voladura de la mina, el reglamento vigente ni la aprobación del responsable autorizado.")


dict(zip(SEC, (seccion_diseno, seccion_estructuras, seccion_salida, seccion_analisis, seccion_campo, seccion_resumen)))[sec]()
