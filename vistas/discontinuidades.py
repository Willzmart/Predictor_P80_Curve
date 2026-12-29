import io

import pandas as pd
import streamlit as st

from calculos import clasificacion as cl
from calculos import estructural as es
from calculos.cunas import barton_bandis
from calculos.dibujo_estructural import estereograma
from calculos.labor import DatosLabor, buscar_cunas, dibujo_cunas
from comun import estructuras, macizo
from comun.memoria import tabla as tabla_viva
from calculos.dibujo import Sostenimiento, contorno
from nucleo import vistas3d
from vistas.dibujo import ver
from vistas.dibujo import metric_row, mostrar

COLS = ["Buzamiento (°)", "Dir. buzamiento (°)", "Persistencia (m)", "Abertura (mm)", "Espaciamiento (m)"]


def _ejemplo() -> pd.DataFrame:
    """Los datos sintéticos de siempre, con un espaciamiento también sintético por familia (40, 30 y 20 filas)."""
    d = pd.DataFrame(es.datos_ejemplo(), columns=COLS[:4])
    d[COLS[4]] = [round(([.6] * 40 + [.8] * 30 + [.5] * 20)[i] * (.85 + .1 * (i % 4)), 2) for i in range(len(d))]
    return d

COH = "Cohesión (kPa)"
RELLENOS = ["Ninguno", "Duro < 5 mm", "Duro > 5 mm", "Blando < 5 mm", "Blando > 5 mm"]


def _datos() -> pd.DataFrame:
    ss = st.session_state
    if "disc_df" not in ss:
        ss.disc_df = _ejemplo()
    st.caption("Una fila por discontinuidad medida en el mapeo. Puedes editar, pegar desde Excel o cargar un CSV. "
               "Los datos iniciales son sintéticos (3 familias) para probar la app.")
    c1, c2, c3 = st.columns(3)
    formato = c1.radio("Formato de orientación", ["Buz./Dir. buz.", "Rumbo/Buz. (mano derecha)"])
    arch = c2.file_uploader("Cargar CSV", type=["csv", "txt"])
    if c3.button("Vaciar tabla", width="stretch"):
        ss.disc_df = pd.DataFrame(columns=COLS, dtype=float)
        ss.disc_v = ss.get("disc_v", 0) + 1
    if c3.button("Datos de ejemplo", width="stretch"):
        ss.disc_df = _ejemplo()
        ss.disc_v = ss.get("disc_v", 0) + 1
    if arch is not None and ss.get("disc_arch") != arch.file_id:
        ss.disc_arch = arch.file_id
        try:
            raw = pd.read_csv(io.StringIO(arch.getvalue().decode("utf-8", "ignore")), sep=None, engine="python")
            raw = raw.iloc[:, :5]
            for _ in range(5 - raw.shape[1]):
                raw[f"extra{_}"] = None
            raw.columns = COLS
            ss.disc_df = raw.apply(pd.to_numeric, errors="coerce")
            ss.disc_v = ss.get("disc_v", 0) + 1
            st.success(f"{len(raw)} registros cargados. Columnas esperadas: buzamiento, dirección (o rumbo), "
                       "persistencia (m), abertura (mm), espaciamiento (m).")
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer el archivo: {e}")
    v = ss.get("_tablas", {}).get("disc")                       # proyectos guardados antes de tener esta columna
    if v is not None and COLS[4] not in v.get("ultimo", v["base"]):
        v["ultimo"] = v.get("ultimo", v["base"]).assign(**{COLS[4]: float("nan")})
        v["base"], v["visita"] = v["ultimo"], -1
    rot = "Rumbo (°)" if formato.startswith("Rumbo") else COLS[1]
    df = tabla_viva("disc", lambda: ss.disc_df, ss.get("disc_v", 0), num_rows="dynamic", width="stretch",
                    column_config={c: st.column_config.NumberColumn(rot if c == COLS[1] else c, min_value=0.0) for c in COLS})
    ej = _ejemplo()
    ss.fam_ejemplo = len(df) == len(ej) and bool((df[COLS[:2]].to_numpy(float) == ej[COLS[:2]].to_numpy(float)).all())
    if formato.startswith("Rumbo"):
        df["Dir. buzamiento (°)"] = df["Dir. buzamiento (°)"].apply(lambda r: es.rumbo_a_dipdir(r) if pd.notna(r) else r)
    df = df.dropna(subset=COLS[:2])
    df = df[(df[COLS[0]] >= 0) & (df[COLS[0]] <= 90)]
    return df


def render():
    ss = st.session_state
    st.title("Discontinuidades y fallas")
    st.caption("Lo que registres aquí se usa en la malla (taladros, carga y energía frente a cada falla) y en el sostenimiento.")
    c1, c2 = st.columns(2)
    rumbo = macizo.campo(c1, "rumbo")
    n_fam = c2.slider("Número de familias", 1, 6, 3, key="n_fam")
    t0, t6, t1, t2, t3, t4, t5 = st.tabs(["Fallas", "Vista 3D", "Mapeo", "Estereograma", "Familias", "Orientación vs. labor", "Cuñas"])
    with t0:
        F = estructuras.editor_fallas()
        if F:
            filas = []
            for f in F:
                cal, pts, txt = es.ajuste_orientacion_rmr(f["d"], f["a"], rumbo)
                filas.append({"Falla": f["n"], "Buz./Dir.": f"{f['d']:.0f}/{f['a']:03.0f}", "Condición": cal, "Ajuste RMR": pts, "Motivo": txt})
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        st.page_link(ss._pags["malla"], label="Ver las fallas en la malla", icon=":material/arrow_forward:")

    with t1:
        df = _datos()
        metric_row([("Discontinuidades", len(df)),
                    ("Persistencia mediana (m)", f"{df[COLS[2]].median():.1f}" if df[COLS[2]].notna().any() else "—"),
                    ("Abertura mediana (mm)", f"{df[COLS[3]].median():.2f}" if df[COLS[3]].notna().any() else "—")])
    M = ss.get("malla") or dict(ancho=4.0, alto=4.0)

    def en3d(fam):
        with t6:
            if ss.get("fam_ejemplo") and fam:
                st.warning("Las familias son las del mapeo de ejemplo.")
            Lv = st.slider("Tramo a mostrar (m)", 3.0, 30.0, max(8.0, min(30.0, max([f["y"] + 3 for f in F], default=8.0))), 1.0)
            ver(vistas3d.estructuras(contorno(Sostenimiento(M["ancho"], M["alto"], tipo=M.get("tipo"), radio=M.get("radio"), techo=M.get("techo")), 30), F, fam, rumbo, Lv), "v3_estr",
                "Las fallas van en su posición; de cada familia se muestra un plano medio, repartido a lo largo de la labor.")
    if len(df) < 3:
        ss.familias, ss.fam_frente = [], []   # sin mapeo no quedan familias de antes en la malla
        en3d([])
        st.warning("Ingresa al menos 3 discontinuidades.")
        return
    dips, dds = df[COLS[0]].tolist(), df[COLS[1]].tolist()
    pers = pd.to_numeric(df[COLS[2]], errors="coerce").tolist()
    abert = pd.to_numeric(df[COLS[3]], errors="coerce").tolist()
    esp = pd.to_numeric(df[COLS[4]], errors="coerce").tolist()

    fams, etiq = es.identificar_familias(dips, dds, n_fam)
    for j, f in enumerate(fams):
        f.persistencia = es.resumen_familia(etiq, pers, j)
        f.abertura = es.resumen_familia(etiq, abert, j)
        f.espaciamiento = es.resumen_familia(etiq, esp, j)

    with t2:
        c1, c2, c3 = st.columns(3)
        red = c1.radio("Red", ["equiarea", "equiangulo"], format_func=lambda r: "Equiárea (Schmidt)" if r == "equiarea"
                       else "Equiángulo (Wulff)", horizontal=True)
        cont = c2.toggle("Contornos de densidad", value=True)
        ver_f = c3.toggle("Planos medios de familias", value=True)
        st.plotly_chart(estereograma(dips, dds, etiq, fams if ver_f else None, rumbo, red, cont),
                        width="stretch")
        st.caption("Polos de las discontinuidades en el hemisferio inferior. La línea discontinua es el eje de la labor.")

    with t3:
        st.caption("Familias por agrupamiento automático de polos (k-medias). Revisa el estereograma y ajusta el número "
                   "de familias arriba. La fricción sugerida depende de la abertura y del relleno.")
        filas = []
        for f in fams:
            filas.append({"Familia": f.nombre, "Buz. (°)": f.dip, "Dir. buz. (°)": f.dipdir, "N": f.n,
                          "K Fisher": round(float(f.k_fisher), 1), "Cono 95 % (°)": round(f.cono_95, 1),
                          "Persistencia (m)": None if f.persistencia is None else round(f.persistencia, 1),
                          "Abertura (mm)": None if f.abertura is None else round(f.abertura, 2),
                          "Espaciamiento (m)": None if f.espaciamiento is None else round(f.espaciamiento, 2),
                          "Relleno": "Ninguno", "φ (°)": None, COH: 0.0})
        tabla = pd.DataFrame(filas)
        for i, f in enumerate(fams):
            tabla.loc[i, "φ (°)"] = es.phi_sugerido(f.abertura or 0.0)[0]
        tabla["Espaciamiento (m)"] = pd.to_numeric(tabla["Espaciamiento (m)"])
        base = tabla
        v = ss.get("_tablas", {}).get("fam")                    # proyectos guardados antes de tener esta columna
        if v is not None and COH not in v.get("ultimo", v["base"]):
            v["base"] = v["ultimo"] = v.get("ultimo", v["base"]).assign(**{COH: 0.0})
            v["visita"] = -1
        tabla = tabla_viva("fam", lambda: base, (n_fam, dips, dds, [str(x) for x in pers + abert + esp]), width="stretch", hide_index=True,
                               disabled=["Familia", "N", "K Fisher", "Cono 95 % (°)"],
                               column_config={"Relleno": st.column_config.SelectboxColumn("Relleno", options=RELLENOS), COH: st.column_config.NumberColumn(min_value=0.0, max_value=5000.0)})
        for i, f in enumerate(fams):
            f.dip, f.dipdir = float(tabla.loc[i, "Buz. (°)"]), float(tabla.loc[i, "Dir. buz. (°)"])
            f.persistencia = tabla.loc[i, "Persistencia (m)"]
            f.abertura = tabla.loc[i, "Abertura (mm)"]
            f.espaciamiento = tabla.loc[i, "Espaciamiento (m)"]
            f.relleno = tabla.loc[i, "Relleno"] or "Ninguno"
            sug, txt = es.phi_sugerido(0.0 if pd.isna(f.abertura) else f.abertura, f.relleno)
            f.phi = float(tabla.loc[i, "φ (°)"]) if pd.notna(tabla.loc[i, "φ (°)"]) else sug
            f.phi_nota = txt
            f.c = float(tabla.loc[i, COH]) if pd.notna(tabla.loc[i, COH]) else 0.0
        for f in fams:
            if pd.notna(f.abertura) and (f.abertura > 5 or f.relleno.startswith("Blando")):
                st.warning(f"{f.nombre}: abierta o con relleno blando → {f.phi_nota}. Revisa el φ usado.")
        ss.familias = fams
        ss.fam_frente = [dict(nombre=f.nombre, n=int(f.n), espaciamiento=float(f.espaciamiento) if pd.notna(f.espaciamiento) and f.espaciamiento > 0 else None, dip=f.dip, dipdir=f.dipdir, phi=float(f.phi), c=f.c, relleno=f.relleno,
                              persistencia=None if pd.isna(f.persistencia) else float(f.persistencia),
                              abertura=None if pd.isna(f.abertura) else float(f.abertura)) for f in fams]
        st.caption("Fricción sugerida (editable): cerrada 35°, 0.1–1 mm 31°, 1–5 mm 27°, > 5 mm o relleno blando ≤ 18°. "
                   "Es una regla práctica: reemplázala con ensayos de corte o con Barton-Bandis. El espaciamiento es el perpendicular "
                   "entre juntas de la misma familia: lo usa la malla de perforación. La cohesión empieza en 0: ponla solo si la mediste, "
                   "porque la voladura y el tiempo la destruyen.")
        with st.expander("Estimar φ y cohesión con Barton–Bandis"):
            c = st.columns(4)
            jrc = c[0].number_input("JRC", 0.0, 20.0, 8.0, 1.0, help="Rugosidad: 0 a 2 en una junta pulida y plana, 18 a 20 en una muy rugosa.")
            jcs = c[1].number_input("JCS (MPa)", 1.0, 400.0, float(macizo.actual()["ucs"]), 5.0, help="Resistencia de la pared de la junta, con martillo Schmidt. En una junta sana es σci; alterada baja a la cuarta parte.")
            pr = c[2].number_input("φ residual (°)", 10.0, 45.0, 28.0, 1.0)
            sn = c[3].number_input("Presión normal (MPa)", 0.01, 50.0, 0.1, 0.05, format="%.2f", help="La que habrá en la junta. En una cuña con poco confinamiento es de unas décimas de MPa.")
            fi, co = barton_bandis(jrc, jcs, pr, sn)
            metric_row([("φ (°)", f"{fi:.1f}"), ("Cohesión aparente (kPa)", f"{co:.0f}")])
            st.caption("Es la recta tangente a la envolvente en esa presión; el ángulo total se limita a 70°. Copia los valores a la tabla. La cohesión aparente viene de la rugosidad: "
                       "en cuñas que caen libres no existe, así que ahí deja 0.")

        en3d(ss.fam_frente)
        st.subheader("Condición de juntas para el RMR")
        pp = [f.persistencia for f in fams if pd.notna(f.persistencia)]
        aa = [f.abertura for f in fams if pd.notna(f.abertura)]
        if pp and aa:
            # la familia más continua y más abierta controla (criterio conservador)
            kp, ka = es.clave_persistencia(max(pp)), es.clave_apertura(max(aa))
            metric_row([("Persistencia → RMR", f"{kp} ({cl.PERSISTENCIA[kp]} pts)"),
                        ("Abertura → RMR", f"{ka} ({cl.APERTURA[ka]} pts)")])
            if st.button("Usar en la pestaña RMR89 de la clasificación", width="stretch"):
                ss.juntas_rmr = dict(persistencia=kp, apertura=ka)
                st.toast("Persistencia y abertura enviadas al RMR89")

    with t4:
        st.caption("Ajuste del RMR89 por orientación de las juntas respecto a la labor (Bieniawski, 1989).")
        filas = []
        peor = (None, 1)
        for f in fams:
            cal, pts, txt = es.ajuste_orientacion_rmr(f.dip, f.dipdir, rumbo)
            filas.append({"Familia": f.nombre, "Buz./Dir.": f"{f.dip:.0f}/{f.dipdir:03.0f}", "Condición": cal,
                          "Ajuste": pts, "Motivo": txt})
            if pts < peor[1]:
                peor = (cal, pts)
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        st.info(f"Familia más desfavorable: ajuste {peor[1]} ({peor[0]}).")
        if st.button("Usar este ajuste en el RMR89", width="stretch"):
            ss.juntas_rmr = {**ss.get("juntas_rmr", {}), "orientacion": peor[0]}
            st.toast("Ajuste por orientación enviado")

    with t5:
        _cunas(M, rumbo)


def _cunas(M, rumbo):
    """Solo para ver las cuñas que forman las juntas y fallas; el sostenimiento se diseña en su módulo."""
    ss = st.session_state
    fam, fal = estructuras.familias(), estructuras.fallas()
    st.caption("La cuña más pesada que forman tus familias y fallas en el techo y en cada hastial, con su peso y la forma en que se movería. La persistencia limita su tamaño.")
    if len(fam) + len(fal) < 3:
        st.warning("Hacen falta al menos tres familias o fallas para formar cuñas.")
        return
    if ss.get("fam_ejemplo") and fam:
        st.warning("Las familias son las del mapeo de ejemplo.")
    c1, c2, c3 = st.columns(3)
    d = DatosLabor(rumbo=rumbo, familias=fam, fallas=fal, gamma_t=macizo.actual()["gamma"], tipo=M.get("tipo") or DatosLabor.tipo, radio=M.get("radio"), techo=M.get("techo"))
    d.ancho = c1.number_input("Ancho (m)", 0.8, 30.0, float(M["ancho"]), 0.1, key="cu_a")
    d.alto = c2.number_input("Alto (m)", 1.0, 30.0, float(M["alto"]), 0.1, key="cu_h")
    if any(not f.get("persistencia") for f in fam):
        d.persistencia = c3.number_input("Persistencia de las familias sin ese dato (m)", 0.5, 50.0, 5.0, 0.5, key="cu_pers")
    T = buscar_cunas(d)
    W = [max((k for k in T if k.cara == n), key=lambda k: k.peso) for n in ("Techo", "Hastial derecho", "Hastial izquierdo") if any(k.cara == n for k in T)]
    if not W:
        st.info("Con estos planos y este rumbo no se forman cuñas en el techo ni en los hastiales.")
        return
    st.dataframe([{"Superficie": k.cara, "Planos": " + ".join(k.planos), "Peso (t)": round(k.peso, 2), "Altura (m)": round(k.alt, 2), "Área en la pared (m²)": round(k.area, 2), "Volumen (m³)": round(k.vol, 2),
                   "Cómo se mueve por su peso": k.modo} for k in W], hide_index=True, width="stretch")
    mostrar(Sostenimiento(d.ancho, d.alto, tipo=d.tipo, radio=d.radio, techo=d.techo, titulo="Cuñas en la labor", cunas=dibujo_cunas(W, False)), "cunas")
    st.info("Aquí solo se ven las cuñas. El sostenimiento, con el agua y los esfuerzos in situ, se diseña en Sostenimiento.")
    a, b = st.columns(2)
    a.page_link(ss._pags["labor"], label="Sostener las cuñas en Diseño de la labor", icon=":material/arrow_forward:")
    b.page_link(ss._pags["tajeo"], label="Sostener las cuñas en Tajeo y labores (3D)", icon=":material/arrow_forward:")
