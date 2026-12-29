from dataclasses import replace
from datetime import date

import pandas as pd
import streamlit as st

from calculos import FIRMA
from calculos import cimbras as ci
from calculos import cunas as cu
from calculos import tajeo as tj
from calculos import pernos as p
from calculos.dibujo import Sostenimiento
from calculos.labor import ANGOSTA, CRITERIOS, USO_PLEGABLE, ZONAS, DatosLabor, criticas, dibujo_cunas, disenar_labor
from comun import estructuras, macizo, madera_ui
from calculos import cuadros as cq
from calculos import madera_practica as mp
from nucleo.dano import seccion_excavada
from vistas import dibujo
from vistas.dibujo import metric_row


def _formulario() -> DatosLabor:
    d = DatosLabor()
    M = st.session_state.get("malla")
    d.nombre = st.text_input("Nombre de la labor", "Rampa 452-NE")
    with st.expander("1 · Geometría y ubicación", expanded=True):
        origen = "Escribir a mano"
        if M:
            origen = st.radio("Sección que se sostiene", ["Excavada (proyecto + sobrerotura)", "De proyecto", origen], horizontal=True,
                              help="Las dos primeras vienen de la malla de perforación.")
        else:
            st.caption("Si antes diseñas la malla en «Malla y voladura», la sección y la zona dañada llegan solas.")
        cc = st.columns(3)
        if origen == "Escribir a mano":
            sec = madera_ui.elegir("lab_")
        elif origen == "De proyecto":
            sec = madera_ui.de_malla(M)
        else:
            med = cc[0].number_input("Sobrerotura medida (m; 0 = solo la estimada)", 0.0, 2.0, 0.0, 0.05,
                                     help="Por lado. Se usa la mayor entre la medida y la estimada con la voladura.")
            sec = madera_ui.ampliar(madera_ui.de_malla(M), *seccion_excavada(M["ancho"], M["alto"], M["rotura"], med))
        for k, v in sec.items():
            setattr(d, k, v)
        if origen != "Escribir a mano":
            st.caption(f"Tipo de galería: {d.tipo}.")
            cc[1].metric("Ancho × alto (m)", f"{d.ancho:.2f} × {d.alto:.2f}")
            dn = max(M["dano"][z] for z in ("Techo", "Hastial derecho", "Hastial izquierdo"))
            if st.toggle(f"Anclar los pernos fuera de la zona dañada ({dn:.2f} m)", value=True):
                d.dano = dn
        d.longitud = cc[2].number_input("Longitud (m)", 1.0, 10000.0, 100.0, 10.0)
        cc = st.columns(2)
        d.profundidad = macizo.campo(cc[0], "prof")
        d.k = macizo.campo(cc[1], "k")
    with st.expander("2 · Geomecánica", expanded=True):
        macizo.elegir_donde(st, "_labor")
        m = macizo.actual()
        d.rmr, d.q, d.sigma_ci, d.jn, d.jr, d.gamma_t = m["rmr"], m["q"], m["ucs"], m["jn"], m["jr"], m["gamma"]
        d.rmr, d.rmr76, d.rmr76a = (macizo.rmr(k, m) for k in ("rmr89a", "rmr76", "rmr76a"))
        macizo.resumen(st, m, ("ucs", "gamma", "rmr", "q", "jn", "jr"))
        st.caption(f"Unal usa RMR76 {d.rmr76a}; pernos de fricción, RMR76 básico {d.rmr76}; Eveling y los cuadros, RMR89 {d.rmr}. Ajuste por orientación: {m['rmr_aj']}.")
        macizo.aviso_q(m)
        d.criterio_carga = st.selectbox("Carga de diseño", CRITERIOS)
    with st.expander("3 · Cuñas: agua, esfuerzos, voladura, sismo y tajeo vecino", expanded=True):
        _vecino(d, m)
        _cunas(d, m)
    with st.expander("4 · Opciones de sostenimiento"):
        cc = st.columns(2)
        d.perno_helicoidal_mm = cc[0].selectbox("Perno helicoidal Ø (mm)", [19, 22, 25])
        d.acero_helicoidal = cc[1].selectbox("Acero del helicoidal", list(p.ACEROS_HELICOIDAL), index=1)
        d.perno_friccion = cc[0].selectbox("Perno de fricción", list(p.PERNOS_FRICCION))
        d.fs_pernos = cc[1].number_input("FS pernos", 1.0, 5.0, 2.0, 0.1)
        d.zona_pernos = cc[0].selectbox("Los pernos van en", ZONAS, help="Fija el espacio para meter el perno. En los hastiales lo limita el ancho; en el techo, el alto.")
        d.holgura_perno = cc[1].number_input("Holgura para maniobrar el perno (m)", 0.0, 0.5, 0.10, 0.05)
        d.helicoidal_acoplado = st.toggle("El helicoidal se puede colocar en tramos con cople")
        d.espaciamiento_cimbras = cc[0].number_input("Espaciamiento cimbras (m)", 0.3, 3.0, 1.0, 0.1)
        d.acero_cimbra = cc[1].selectbox("Acero de cimbras", list(ci.ACEROS_CIMBRA))
        d.espaciamiento_cuadros = cc[0].number_input("Espaciamiento cuadros de madera (m)", 0.3, 3.0, 1.0, 0.1)
        d.fc_shotcrete = cc[1].number_input("f'c shotcrete (kg/cm²)", 100.0, 600.0, 210.0, 10.0)
        d.adh_shotcrete = cc[1].number_input("Adherencia del shotcrete a la roca (MPa)", 0.0, 3.0, 0.5, 0.1,
                                             help="Para las cuñas: se adhiere en una banda del perímetro de 3 cm, o de 5 cm si pasa de 1 MPa. A 28 días, 0.5 en superficie sin limpiar y 1.0 en superficie limpia (Barrett y McCreath, 1995). Baja mucho en roca sucia, foliada o con filtraciones.")
        d.corte_shotcrete = cu.EDAD[cc[0].selectbox("Edad del shotcrete cuando toma la carga", list(cu.EDAD), index=1, help="Fija su resistencia a corte directo: 1, 2, 6 y 8 MPa (Barrett y McCreath, 1995). Con pocas horas la adherencia también es menor: bájala.")]
        d.espesor_shotcrete_cm = cc[0].number_input("Espesor shotcrete (cm)", 3.0, 30.0, 7.62, 0.5)
        d.espaciamiento_arcos = cc[1].number_input("Espaciamiento arcos noruegos (m)", 0.3, 3.0, 1.0, 0.1)
        st.markdown("**Pernos plegables (labores angostas)**")
        st.caption("Se doblan para entrar y se enderezan dentro del taladro. Usan la misma carga, el mismo FS y el mismo largo mínimo que los demás pernos.")
        cc = st.columns(2)
        d.plegable = cc[0].selectbox("Evaluarlos", USO_PLEGABLE)
        if d.plegable != USO_PLEGABLE[2]:
            cat = [q for q in p.PLEGABLES if q.tipo != "rigido"]
            q = cc[1].selectbox("Tipo de perno plegable", [None, *cat], format_func=lambda x: x.nombre if x else "Automático (el más simple que cumple)")
            d.taladro_plegable_mm = cc[0].number_input("Diámetro del taladro (mm)", 23.0, 64.0, 28.0, 1.0, key="lab_pl_dt")
            d.perforadora = cc[1].number_input("Largo de perforadora y apoyo (m)", 0.2, 2.5, 0.70, 0.05, key="lab_pl_per", help="Supuesto. Mide tu equipo: fija cuántos barrenos necesita cada taladro.")
            if q:
                cap = cc[0].number_input("Capacidad en el punto más débil (kN)", 10.0, 800.0, float(q.capacidad_kN), 1.0, key=f"lab_pl_cap_{q.nombre}", help=q.fuente + ". Usa la del certificado de tu proveedor.")
                d.pernos_plegables = (replace(q, capacidad_kN=cap),)
        st.markdown("**Cuadros de madera**")
        cc = st.columns(2)
        d.tipo_cuadro = cc[0].selectbox("Forma del cuadro", cq.MODOS, help="Automático elige el de mayor sección libre.")
        madera_ui.campos(cc, d)
        st.caption(mp.aviso_espaciamiento(d.rmr, d.espaciamiento_cuadros))
        d.galibo = (cc[0].number_input("Ancho del equipo con holgura (m; 0 = no revisar)", 0.0, 6.0, 0.0, 0.1),
                    cc[1].number_input("Alto del equipo con holgura (m; 0 = no revisar)", 0.0, 6.0, 0.0, 0.1))
    return d


def _vecino(d, m):
    """Tajeo abierto cerca de la labor: cambia los esfuerzos que le llegan."""
    d.rumbo = macizo.campo(st, "rumbo", suf="_lab")
    if not st.toggle("Hay un tajeo vecino", value=False, help="Calcula los esfuerzos que el tajeo deja en la labor y los usa en la zona rota, los pernos y las cuñas. Para varias labores a la vez usa «Tajeo y labores (3D)»."):
        return
    c = st.columns(3)
    piso = c[0].selectbox("La labor está en la", ["Caja piso", "Caja techo"], key="lab_v_caja") == "Caja piso"
    D = c[1].number_input("Distancia a la caja del tajeo (m)", 1.0, 200.0, 15.0, 1.0, key="lab_v_d", help="Horizontal, desde la pared de la labor.")
    z = c[2].number_input("Altura del piso sobre la base del tajeo (m)", -100.0, 300.0, 0.0, 1.0, key="lab_v_z")
    c = st.columns(4)
    dd = c[0].number_input("Dirección de buzamiento de la veta (°)", 0.0, 360.0, (d.rumbo + 90) % 360, 5.0, key="lab_v_dd")
    buz = c[1].number_input("Buzamiento de la veta (°)", 35.0, 90.0, 65.0, 1.0, key="lab_v_b")
    pot = c[2].number_input("Potencia minada (m)", 0.8, 40.0, 3.0, 0.1, key="lab_v_p")
    H = c[3].number_input("Alto minado (m)", 2.0, 400.0, 40.0, 1.0, key="lab_v_h", help="Vertical, con lo ya rellenado: el relleno no devuelve los esfuerzos.")
    L = c[0].number_input("Largo minado en el rumbo (m)", 3.0, 500.0, 30.0, 1.0, key="lab_v_l")
    d.vecino = tj.junto_a(tj.tajeo(tj.METODOS[0], L, H, pot, buz), piso, D, z, d.ancho, d.alto, d.rumbo, dd - 90, m["gamma"] * 9.81 * d.profundidad / 1000, d.k, m["nu"])


def _cunas(d, m):
    """Juntas y fallas del macizo que forman cuñas en la labor."""
    ss = st.session_state
    fams, fal = estructuras.familias(), estructuras.fallas()
    if st.toggle("Revisar las cuñas en todas las opciones de sostenimiento", value=True):
        d.familias, d.fallas = fams, fal
        if len(fams) + len(fal) < 3:
            st.info("Hacen falta al menos tres familias o fallas para formar cuñas. Sin ellas solo se usa la carga del macizo.")
        elif ss.get("fam_ejemplo") and fams:
            st.warning("Las familias son las del mapeo de ejemplo, no las tuyas. Carga tu mapeo antes de decidir.")
        if fams or fal:
            st.caption("Entran: " + ", ".join([f"{f['nombre']} ({f['dip']:.0f}/{f['dipdir']:03.0f})" for f in fams] + [f"{f['n']} ({f['d']:.0f}/{f['a']:03.0f}, falla)" for f in fal]) + ".")
        cc = st.columns(2)
        d.fs_cunas = cc[0].number_input("FS de las cuñas", 1.0, 3.0, 1.5, 0.1, help="1.5 es un valor inicial. Súbelo si la labor es permanente, pasa mucho personal o las juntas están poco mapeadas.")
        if any(not f.get("persistencia") for f in fams):
            d.persistencia = cc[1].number_input("Persistencia de las familias sin ese dato (m)", 0.5, 50.0, 5.0, 0.5, help="Limita el tamaño de la cuña.")
        d.ambiente = macizo.ambiente(st, dict(m, prof=d.profundidad, k=d.k), "_lab", any(f.get("c") for f in fams + fal), d.dano)
    st.page_link(ss._pags["disc"], label="Mapear juntas, agregar fallas y ver las cuñas", icon=":material/layers:")


def _x(v):
    return "∞" if v == float("inf") else f"{v:.2f}"


def _tabla_cunas(W, req):
    return [{"Superficie": k.cara, "Planos": " + ".join(k.planos), "Peso (t)": round(k.peso, 2), "Altura (m)": round(k.alt, 2), "Modo": k.modo, "FS seco": _x(k.casos[0]), "FS con agua": _x(k.casos[1]),
             "FS con agua y esfuerzos": _x(k.casos[2]), "FS de diseño": _x(k.est),
             **({f"FS con {k.din[0]}": _x(k.sac)} if k.din else {}), **({"Cohesión (t)": round(sum(k.coh), 1)} if any(k.coh or ()) else {}),
             "Agua media (kPa)": round(1000 * sum(k.u) / 3), "Fuerza que pide (t)": "no alcanza" if k.f is None else round(k.f, 1)} for k in W]


def _mostrar_cunas(d, r):
    if not d.ambiente or len(d.familias) + len(d.fallas) < 3:
        return
    st.subheader("Cuñas en la labor")
    W, n = criticas(r.cunas), sum(k.f is None or k.f > 0 for k in r.cunas)
    if not W:
        st.info("Con estos planos y este rumbo no se forman cuñas en el techo ni en los hastiales.")
        return
    (st.warning if n else st.success)(f"{n} de {len(r.cunas)} cuñas posibles necesitan sostenimiento para llegar a FS {d.fs_cunas:.1f}" + (f", y a {d.ambiente.fs_din:.2f} con {d.sacudida[0]}." if d.sacudida else ".") if n else f"Las {len(r.cunas)} cuñas posibles son estables con FS {d.fs_cunas:.1f} o más.")
    st.dataframe(_tabla_cunas(W, d.fs_cunas), hide_index=True, width="stretch")
    st.caption("La que manda en cada superficie. Las que solo usan familias pueden salir en cualquier punto de la labor; las que usan una falla, solo donde la falla la corta. "
               "El FS de diseño cuenta el agua, y los esfuerzos según lo que elegiste arriba." + (" Con la sacudida no se cuenta el confinamiento." if d.sacudida else ""))


def _firma_malla():
    M = st.session_state.get("malla") or {}
    return M.get("ancho"), M.get("alto")


def _reporte(d: DatosLabor, r) -> str:
    lin = [f"# Diseño de sostenimiento - {d.nombre}", f"Fecha: {date.today():%d/%m/%Y}", "",
           "## Datos",
           f"- Sección {d.tipo.split(' (')[0].lower()} {d.ancho:.2f} × {d.alto:.2f} m, longitud {d.longitud:.0f} m, profundidad {d.profundidad:.0f} m",
           f"- γ = {d.gamma_t} t/m³, K = {d.k}, RMR89 ajustado = {d.rmr}, RMR76 ajustado = {d.rmr76a}, Q = {r.q:.2f}, σci = {d.sigma_ci} MPa", "",
           "## Tensiones",
           f"- σv = {r.sigma_v:.2f} MPa, σ1 = {r.sigma_1:.2f} MPa ({r.direccion_s1}), σ2 = {r.sigma_2:.2f} MPa",
           f"- σci/σ1 = {r.clase_tension[0]:.2f} → clase {r.clase_tension[1]}: {r.clase_tension[2]}", "",
           "## Cargas (t/m²)"]
    lin += [f"- {k}: {v:.2f}" for k, v in r.cargas.items()]
    lin += [f"- **Carga de diseño: {r.presion_diseno:.2f} t/m² ({r.criterio_usado}) → {r.peso_por_metro:.2f} t/m**",
            f"- Zona dañada por la voladura: {d.dano:.2f} m" if d.dano else "- Zona dañada por la voladura: no considerada",
            f"- Longitud mínima de perno: {r.lp_min:.2f} m",
            f"- Pernos en: {d.zona_pernos.lower()}. Espacio libre {r.espacio:.2f} m; recto entra hasta {r.recto_max:.2f} m", "", "## Alternativas",
            "| Sistema | Diseño | Detalle | Cumple | Nota |", "|---|---|---|---|---|"]
    lin += [f"| {o.sistema} | {o.diseno} | {o.detalle} | {'No' if not o.cumple else 'Con complemento' if o.aviso else 'Sí'} | {' · '.join(t for t in (o.nota, o.aviso) if t)} |" for o in r.opciones]
    if r.vecino:
        lin += ["", "## Tajeo vecino", f"- La labor {r.vecino.texto}. σ1 = {r.sigma_1:.1f} MPa {r.direccion_s1}, σ2 = {r.sigma_2:.1f} MPa. Zona rota de Martin: {r.vecino.rota0:.2f} → {r.vecino.rota:.2f} m."]
    if r.cunas:
        e = d.ambiente
        lin += ["", "## Cuñas", f"- FS pedido {d.fs_cunas:.1f}. Rumbo {d.rumbo:.0f}°. Agua: {e.agua.lower()}" + (f", {e.hw:.0f} m sobre la corona" if e.hw else f", {e.p_kpa:.0f} kPa" if e.p_kpa else "")
                + f". Esfuerzos: {e.confina.lower()} (σv {e.sv:.1f} MPa, K {e.k:.1f}, kn/ks {e.kn_ks:.0f}). Sacudidas: " + (", ".join(f"{q[0]} {q[1]:.2f} g" for q in e.sacudidas) + f", FS pedido {e.fs_din:.2f}" if e.sacudidas else "ninguna") + ".", "",
                "| Superficie | Planos | Peso (t) | Modo | FS seco | FS con agua | FS con agua y esfuerzos | FS de diseño | FS con sacudida | Fuerza (t) |", "|---|---|---|---|---|---|---|---|---|---|"]
        lin += [f"| {q['Superficie']} | {q['Planos']} | {q['Peso (t)']} | {q['Modo']} | {q['FS seco']} | {q['FS con agua']} | {q['FS con agua y esfuerzos']} | {q['FS de diseño']} | {next((v for n, v in q.items() if n.startswith('FS con ') and n[7:].split(' y ')[0] != 'agua'), '—')} | {q['Fuerza que pide (t)']} |"
                for q in _tabla_cunas(criticas(r.cunas), d.fs_cunas)]
    lin += ["", "Prototipo académico: el diseño debe revisarlo un ingeniero geomecánico.", "", FIRMA]
    return "\n".join(lin)


def render():
    ss = st.session_state
    st.title("Diseño de sostenimiento de la labor")
    st.caption("Ingresa la labor una vez: la app calcula tensiones y cargas y verifica cada sistema del libro "
               "con la misma carga de diseño.")
    d = _formulario()
    try:
        r = disenar_labor(d)
    except ValueError as e:
        st.error(str(e))
        return

    st.header("Resultados")
    metric_row([("σ1 (MPa)", f"{r.sigma_1:.1f}"), ("σ2 (MPa)", f"{r.sigma_2:.1f}"),
                ("σci/σ1", f"{r.clase_tension[0]:.2f}"), ("Clase", r.clase_tension[1])])
    clase = r.clase_tension[1]
    (st.error if clase in "DE" else st.warning if clase == "C" else st.info)(r.clase_tension[2])
    if clase in "DE":
        st.warning("Riesgo de estallido de roca: las alternativas de abajo son estáticas y no bastan.")
        st.page_link(ss._pags["dinamico"], label="Verificar en Sostenimiento dinámico", icon=":material/electric_bolt:")

    if r.vecino:
        b, q = r.vecino.base, r.vecino.carga
        (st.warning if r.vecino.alerta else st.info)(f"**Tajeo vecino:** la labor {r.vecino.texto}." if r.vecino.alerta else "**Tajeo vecino:** cambia poco los esfuerzos de la labor.")
        metric_row([("σθ máx sin tajeo (MPa)", f"{b.tmax:.1f}"), ("σθ máx con tajeo (MPa)", f"{q.tmax:.1f}"), ("σθ mín con tajeo (MPa)", f"{q.tmin:.1f}"), ("Zona rota (m)", f"{r.vecino.rota:.2f}")])
        if q.tmin < 0:
            st.caption("En la parte relajada los pernos de fricción y los cables sin placa pierden agarre (Kaiser y otros, 2001; Diederichs y Kaiser, 1999): usa pernos cementados con placa y no cuentes el confinamiento.")

    df_c = pd.DataFrame({"Presión (t/m²)": r.cargas}).round(2)
    st.bar_chart(df_c, horizontal=True)
    metric_row([("Carga de diseño (t/m²)", f"{r.presion_diseno:.2f}"), ("Peso a sostener (t/m)", f"{r.peso_por_metro:.2f}"),
                ("Altura cargada (m)", f"{r.h_carga:.2f}"), ("Perno mínimo (m)", f"{r.lp_min:.2f}")])
    if r.lp_min > r.lp_carga + 1e-9:
        st.info(f"La cuña más alta que hay que sujetar alarga el perno de {r.lp_carga:.2f} a {r.lp_min:.2f} m.")
    elif d.dano > r.h_carga:
        st.info(f"La zona dañada por la voladura ({d.dano:.2f} m) manda en la longitud del perno: {r.lp_min:.2f} m en vez de "
                f"{r.h_carga + 1:.2f} m.")
    st.caption(f"Criterio: {r.criterio_usado}. Martin: sobreexcavación {r.martin.sobreexcavacion:.2f} m "
               f"(σmax = {r.martin.sigma_max:.1f} MPa).")

    if r.nota_criterio:
        st.warning(r.nota_criterio)
    if d.ancho <= ANGOSTA and r.h_carga > d.ancho:
        st.warning(f"La carga equivale a {r.h_carga:.1f} m de roca sobre una labor de {d.ancho:.1f} m de ancho. "
                   + ("Barton no toma en cuenta el ancho, así que en labores angostas suele salir muy conservador. " if r.criterio_usado.startswith("Barton") else "")
                   + "Compárala con Unal o Eveling, que sí dependen del ancho, antes de aceptar un perno tan largo.")

    _mostrar_cunas(d, r)
    st.subheader("Alternativas de sostenimiento")
    if r.cunas:
        st.caption("✅ cumple con la carga del macizo y con las cuñas · ⚠️ cumple con la carga, pero necesita un complemento para las cuñas · ❌ no cumple.")
    for o in r.opciones:
        with st.container(border=True):
            st.markdown(f"**{'❌' if not o.cumple else '⚠️' if o.aviso else '✅'} {o.sistema}** · {o.diseno}")
            st.caption(o.detalle + (f"  \n_{o.nota}_" if o.nota else ""))
            if o.aviso and o.cumple:
                st.warning(o.aviso + ".")

    if any(o.sistema == "Pernos plegables" for o in r.opciones):
        st.caption(f"Espacio libre frente al taladro: {r.espacio:.2f} m; recto entra hasta {r.recto_max:.2f} m. Aquí el perno sostiene el peso de la roca suelta del techo, como los demás. "
                   "Si la caja techo es una losa que puede deslizar, revísala en el detalle, donde la carga depende del buzamiento.")
        if st.button("Ver el detalle del perno plegable y la caja techo", icon=":material/build:"):
            ss.pleg_labor = dict(ancho=d.ancho, alto=d.alto, zona=r.lp_carga - 1, nombre=d.nombre, malla=_firma_malla())
            st.switch_page(ss._pags["plegables"])

    if r.perfiles:
        with st.expander("Detalle de perfiles de cimbra"):
            st.dataframe(pd.DataFrame([{
                "Perfil": f["perfil"], "σ (kg/cm²)": round(f["esfuerzo"]), "Uso": f"{f['uso']:.0%}",
                "Cumple": "✅" if f["cumple"] else "❌"} for f in r.perfiles]), hide_index=True, width="stretch")

    st.subheader("Visualización del sostenimiento")
    viables = [o for o in r.opciones if o.cumple and o.dibujo]
    if viables:
        etiquetas = [f"{o.sistema} · {o.diseno}" for o in viables]
        por_defecto = [etiquetas[0]] + [e for e in etiquetas if e.startswith("Shotcrete")][:1]
        elegidos = st.multiselect("Sistemas a dibujar (puedes combinarlos)", etiquetas, default=por_defecto)
        c1, c2, c3 = st.columns(3)
        desde = c1.number_input("Pernos desde el piso (m)", 0.0, 3.0, 1.0, 0.1)
        ver_carga = c2.toggle("Mostrar roca cargada", value=True)
        ver_martin = c3.toggle("Mostrar zona plástica", value=True)
        W = criticas(r.cunas)
        ver_cunas = st.toggle("Mostrar las cuñas", value=True) if W else False
        s = Sostenimiento(d.ancho, d.alto, tipo=d.tipo, radio=d.radio, techo=d.techo, pernos_desde_piso=desde, titulo=d.nombre, solo_techo=d.zona_pernos == ZONAS[1],
                          h_carga=r.h_carga if ver_carga else None,
                          rf=r.martin.rf if ver_martin else None, a_eq=r.martin.a)
        s.cunas = dibujo_cunas(W) if ver_cunas else []
        for o in viables:
            if f"{o.sistema} · {o.diseno}" in elegidos:
                for k, v in o.dibujo.items():
                    setattr(s, k, v)
        dibujo.mostrar(s, "labor")
    else:
        st.info("Ninguna alternativa cumple con la carga de diseño: no hay sostenimiento que dibujar.")

    cc = st.columns(2)
    if cc[0].button("Enviar la carga a los otros módulos", width="stretch"):
        ss.peso_t_m = r.peso_por_metro
        ss.long_min_perno = r.lp_min
        ss.presion_labor = r.presion_diseno
        ss.sigma_1, ss.sigma_2 = r.sigma_1, r.sigma_2
        st.toast("Carga, longitud mínima y tensiones enviadas")
    cc[1].download_button("Descargar reporte (.md)", _reporte(d, r).encode("utf-8"),
                          file_name=f"diseno_{d.nombre.replace(' ', '_')}.md", mime="text/markdown",
                          width="stretch")
    if r.cunas:
        st.caption("Cuñas: equilibrio límite con fricción y, si la registraste, cohesión detrás de la zona dañada. El agua empuja cada cara y baja la fricción. Los esfuerzos salen de una elipse elástica del tamaño "
                   "de la labor, con la relajación de Bray; el tajeo vecino es otra elipse, en deformación plana. La sacudida es una fuerza equivalente en la dirección más desfavorable. Los pernos son pasivos y "
                   "perpendiculares a la superficie.")
    st.caption("El libro diseña cada elemento por separado; aquí se comparan todos con la misma carga. "
               "La decisión final (costo, ciclo de minado, disponibilidad) es del ingeniero.")
