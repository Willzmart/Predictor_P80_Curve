"""Macizo rocoso: el único lugar donde se escribe la roca. Lo leen la voladura subterránea y de superficie, las vibraciones, el
sostenimiento, los taludes y los elementos finitos.

Dominios: "" la roca de la labor (el mineral si hay cajas), "ct_" caja techo, "cp_" caja piso y "su_" superficie. Las cajas y la
roca de superficie solo se usan si se activan; si no, todo sale de la primera.
"""
import math

import streamlit as st

# clave: (valor inicial, mínimo, máximo, paso, etiqueta, ayuda)
CAMPOS = dict(
    rmr=(50, 5, 100, 1, "RMR89 básico", "Suma de los cinco parámetros de Bieniawski (1989), sin el ajuste por orientación. La app calcula sola el RMR76 y el ajustado para las fórmulas que los piden."),
    rmr_aj=(0, -12, 0, 1, "Ajuste por orientación de la labor", "De 0 (muy favorable) a −12 (muy desfavorable), Bieniawski (1989) para túneles. Solo entra en la carga y las clases del sostenimiento; nunca en taludes."),
    v76=(0, 0, 1, 1, "Mi mapeo está en RMR76", None),
    gsi=(45, 5, 100, 1, "GSI", None),
    rqd=(55, 1, 100, 1, "RQD (%)", None),
    ucs=(75.0, 1.0, 400.0, 5.0, "σci (MPa)", "Resistencia a compresión de la roca intacta."),
    gamma=(2.75, 1.5, 5.0, 0.01, "Densidad (t/m³)", None),
    q=(1.12, 0.001, 1000.0, 0.1, "Q de Barton", None),
    e=(35.0, 1.0, 200.0, 1.0, "E (GPa)", None),
    st=(0.0, 0.0, 40.0, 0.5, "σt tracción (MPa; 0 = σci/10)", "Se usa en la VPP crítica y en varios criterios de burden."),
    nu=(0.25, 0.05, 0.45, 0.01, "Poisson ν", None),
    vp=(0.0, 0.0, 7000.0, 50.0, "Vp medida (m/s; 0 = estimar con Q)", None),
    k=(1.0, 0.1, 5.0, 0.1, "K = σh/σv", None),
    prof=(500.0, 10.0, 5000.0, 10.0, "Profundidad (m)", None),
    rumbo=(90.0, 0.0, 359.9, 5.0, "Rumbo de avance de la labor (°)", "Azimut hacia donde avanza la labor."),
    # los de abajo siguen al rumbo de avance hasta que se escriben
    rumbo_ch=(None, 0.0, 359.9, 5.0, "Azimut del lado y de la sección (°)", "Azimut hacia donde apunta el eje y del dibujo. En una chimenea inclinada es hacia donde sube."),
    rumbo_pq=(None, 0.0, 359.9, 5.0, "Azimut del lado y del pique (°)", "Azimut hacia donde apunta el eje y del dibujo."),
    rumbo_sl=(None, 0.0, 359.9, 5.0, "Azimut del lado y de la sección (°)", "Azimut hacia donde apunta el eje y del dibujo. En un slot inclinado es hacia donde sube."),
    rumbo_pr=(None, 0.0, 359.9, 5.0, "Azimut del eje x del tajeo (°)", "Azimut hacia donde progresa la explotación desde la cara libre (el slot, el frente o el corte inicial)."),
    f_dano=(1.0, 0.05, 2.0, 0.05, "Factor del umbral de daño",
            "Multiplica la VPP crítica. Úsalo si tu monitoreo muestra daño antes o después de lo teórico."),
    f_rot=(4.0, 1.0, 10.0, 0.5, "Factor del umbral de rotura", "4 veces la VPP crítica (McKenzie): fracturamiento intenso. En Val-d'Or la sobrerotura empezó antes, entre 2.5 y 3.2 veces."),
    f_ext=(0.25, 0.05, 1.0, 0.05, "Factor de extensión de grietas",
           "Desde esta fracción de la VPP crítica se abren y alargan las grietas que ya existen. Medido: 0.21 a 0.29 en Val-d'Or (Andrieux, McKenzie y otros, 1994) y 0.31 en Kidd Creek."),
    hp_k=(700.0, 50.0, 2000.0, 10.0, "K (Holmberg–Persson)",
          "K = 700 y α = 0.7 son de roca dura sueca. La plantilla del curso usa K = 470 y α = 0.94. Calíbralos."),
    hp_a=(0.7, 0.3, 1.5, 0.01, "α (Holmberg–Persson)", None),
    jsf=(0.0, 0.0, 1.0, 0.05, "JSF (0 = según el RMR89)", "Factor de juntas de Carpio, Tabla 01: 1.0 con RMR mayor de 60, 0.9 hasta 40, 0.8 hasta 20 y 0.7 por debajo."),
    hd=(5.0, 1.0, 10.0, 0.5, "Dureza de Mohs", "Entra en el índice de volabilidad (BI) de la voladura de superficie. El P80 usa el módulo y la resistencia, salvo que lo cambies en Análisis."),
    mi=(15.0, 1.0, 40.0, 1.0, "mi (Hoek–Brown)", "Constante de la roca intacta. Orientativo: lutita 6, caliza 10, andesita 25, granito 32. Se usa en taludes."),
    # agua y esfuerzos en las juntas: cuñas de «Diseño de la labor» y «Tajeo y labores (3D)»
    agua=(0, 0, 3, 1, "Agua en las juntas", None),
    hw=(20.0, 0.0, 2000.0, 5.0, "Agua sobre la corona (m)", "Altura de la columna de agua del macizo medida desde la corona, con un piezómetro o el nivel freático."),
    p_junta=(50.0, 0.0, 20000.0, 10.0, "Presión media en las juntas (kPa)", "La que midas con piezómetros a la profundidad de la cuña. 10 kPa ≈ 1 m de agua."),
    confina=(0, 0, 2, 1, "Esfuerzos in situ en el FS", None),
    kn_ks=(10.0, 1.0, 100.0, 1.0, "Rigidez de las juntas kn/ks", "Cuánto confinamiento pierde la junta antes de deslizar (Bray). Con más kn/ks se pierde más. Bandis y otros (1983) midieron de 7 a 37 con 0.25 MPa y de 5 a 16 con 1 MPa. 100 da casi la cota inferior; mídelo con ensayos de corte."),
    # cohesión y sacudidas de las cuñas
    prof_c=(0.5, 0.0, 10.0, 0.1, "Zona dañada, sin cohesión (m)", "Desde la pared: ahí la voladura abre las juntas y su cohesión no se cuenta."),
    sac_v=(0, 0, 1, 1, "Voladura cercana", None), sac_p=(0, 0, 1, 1, "Sismo", None), sac_e=(0, 0, 1, 1, "Evento sísmico", None),
    vd=(15.0, 1.0, 500.0, 1.0, "Distancia a la voladura (m)", "Del taladro más cercano a la cuña."),
    vq=(20.0, 0.1, 5000.0, 1.0, "Carga por retardo (kg)", None),
    vk=(1725.0, 10.0, 10000.0, 25.0, "K de vibración", "VPP = K·(D/√W)^−β. 1725 es el valor por defecto de la ISEE; Yugo y Shin (2015) midieron de 1357 a 2429 en una mina de sulfuros. Calíbralo con tus registros en «Vibraciones»."),
    vb=(1.6, 0.5, 3.0, 0.05, "β de vibración", None),
    pga=(0.25, 0.01, 1.5, 0.01, "Aceleración máxima en superficie (g)", "Del estudio de peligro sísmico o del factor de zona de la norma E.030. A más de 30 m de profundidad llega el 70 % (Hashash y otros, 2001)."),
    ml=(1.5, -2.0, 5.0, 0.1, "Magnitud del evento", None), rd=(30.0, 1.0, 1000.0, 5.0, "Distancia al evento (m)", None),
    d_adm=(10.0, 1.0, 300.0, 1.0, "Desplazamiento tolerable (mm)", "Lo que la cuña puede moverse sin perder el sostenimiento. 10 mm es de una barra cementada (Cai y Kaiser, 2018); con pernos dinámicos llega a 100 o 200."),
    fs_din=(1.1, 1.0, 2.0, 0.05, "FS con sacudida", "Menor que el estático porque la carga dura un instante. 1.1 es un valor inicial."),
    cajas=(0, 0, 1, 1, "Cajas distintas del mineral", None),
    donde=(0, 0, 2, 1, "La labor se excava en", None),
    su_propia=(0, 0, 1, 1, "La superficie está en otra roca", None),
)
_DOM = {  # valores iniciales de cada dominio; rango, paso, etiqueta y ayuda son los del campo principal
    "ct_": dict(rmr=40, gsi=35, rqd=40, ucs=45.0, gamma=2.70, q=0.37, e=20.0, st=0.0, nu=0.25, vp=0.0, jsf=0.0),
    "cp_": dict(rmr=55, gsi=50, rqd=65, ucs=80.0, gamma=2.70, q=1.95, e=35.0, st=0.0, nu=0.25, vp=0.0, jsf=0.0),
    "su_": dict(rmr=None, gsi=None, rqd=75, ucs=110.0, gamma=2.60, e=50.0, st=0.0, nu=0.25, vp=4500.0, hd=5.0, mi=15.0)}
CAMPOS |= {p + k: (v, *CAMPOS[k][1:]) for p, d in _DOM.items() for k, v in d.items()}
CAMPOS |= dict(su_ucs=(110.0, 1.0, 500.0, 5.0, *CAMPOS["ucs"][4:]), su_gamma=(2.6, 1.0, 6.0, 0.01, *CAMPOS["gamma"][4:]), su_e=(50.0, 1.0, 200.0, 1.0, *CAMPOS["e"][4:]),
               su_st=(0.0, 0.0, 50.0, 0.5, *CAMPOS["st"][4:]), su_vp=(4500.0, 300.0, 9000.0, 50.0, "Vp medida (m/s)", None))
ENTEROS = ("rmr", "gsi", "rqd")
RMR = ("rmr", "ct_rmr", "cp_rmr", "su_rmr")        # siempre se guarda el RMR89 básico
DONDE = ("Mineral", "Caja techo", "Caja piso")
JN = [0.5, 1, 2, 3, 4, 6, 9, 12, 15, 20]
JR = [0.5, 1, 1.5, 2, 3, 4]


def datos():
    ss = st.session_state
    if "f_ext" not in ss.get("macizo", ()):
        ss.macizo = {k: c[0] for k, c in CAMPOS.items() if c[0] is not None} | dict(jn=9, jr=3) | ss.get("macizo", {})
    return ss.macizo


def actual(donde=None):
    """Datos de la roca donde se excava la labor: los del macizo, con las propiedades de la caja si la labor va en ella."""
    m = datos()
    i = (m["donde"] if donde is None else donde) if m["cajas"] else 0
    p = ("", "ct_", "cp_")[i]
    return {**m, **{k: m[p + k] for k in _DOM[p]}} if p else m


def superficie():
    """Roca del tajo, la cantera o el talud: la misma de la labor o la propia, si se activó."""
    m = datos()
    if not m["su_propia"]:
        return m | dict(vp=float(round(vp(m))), st=sigma_t(m))
    o = {**m, **{k: m.get("su_" + k) for k in _DOM["su_"]}}
    return o | dict(st=sigma_t(o))


def separar_superficie():
    """Al activar la roca propia de superficie, parte de los datos de la labor."""
    m = datos()
    if m["su_propia"]:
        return
    o = superficie() | dict(st=m["st"])                       # 0 sigue a σci
    poner(su_propia=1, **{"su_" + k: o[k] for k in _DOM["su_"]})


def rmr(k="rmr", m=None):
    """RMR en la versión que pide cada fórmula: "rmr" 89 básico, "rmr76" 76 básico, "rmr89a" y "rmr76a" con el ajuste por orientación de la labor."""
    m = m or actual()
    if m["rmr"] is None or k == "rmr":
        return m["rmr"]
    return max(m["rmr"] + (m.get("rmr_aj", 0) if k.endswith("a") else 0) - (5 if "76" in k else 0), 0)


def valor(k):
    m = datos()
    return m["rumbo"] if k.startswith("rumbo") and m.get(k) is None else m.get(k)


def definido():
    """True cuando el usuario ya puso sus datos (antes de eso los módulos del libro muestran sus ejemplos)."""
    return bool(st.session_state.get("macizo_propio"))


def o_ejemplo(k, ejemplo, donde=None):
    """Dato del macizo si ya se definió; si no, el del ejemplo del libro."""
    if not definido():
        st.session_state["_ejemplo"] = True                    # app.py avisa que la página muestra un ejemplo
        return ejemplo
    st.session_state["_del_macizo"] = True                     # app.py pone el enlace para editarlos
    m = actual(donde)
    return type(ejemplo)(rmr(k, m) if k.startswith("rmr") else m[k])


def fijo():
    """Para `disabled`: con el macizo ya definido, los módulos solo lo leen."""
    return definido()


def poner(**kw):
    m = datos()
    for k, v in kw.items():
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            continue
        if k in CAMPOS:
            d, a, b = CAMPOS[k][:3]
            v = min(max(v, a), b)
            v = int(round(v)) if isinstance(d, int) or k.split("_")[-1] in ENTEROS else float(v)
        elif k == "jn":
            v = min(JN, key=lambda x: abs(x - v))
        elif k == "jr":
            v = min(JR, key=lambda x: abs(x - v))
        else:
            continue
        m[k] = v
    st.session_state.macizo_propio = True


def _cambio(k, w):
    v = st.session_state.get(w)
    if v is not None:
        poner(**{k: v + 5 if k in RMR and datos()["v76"] else v})


def campo(cont, k, etiqueta=None, suf="", **kw):
    """Campo ligado al macizo compartido: lo que se cambia aquí cambia en toda la app."""
    ss, m = st.session_state, datos()
    v76 = k in RMR and m["v76"]
    w = f"mz_{k}{suf}" + ("_76" if v76 else "")               # suf: el mismo dato mostrado dos veces en una página
    ss[w] = valor(k) if not v76 or valor(k) is None else max(valor(k) - 5, 0)
    com = dict(key=w, on_change=_cambio, args=(k, w), **kw)
    if k in ("jn", "jr"):
        ops = JN if k == "jn" else JR
        return cont.selectbox(etiqueta or k.capitalize(), ops, **com)
    d, a, b, paso, lab, ayuda = CAMPOS[k]
    if v76:
        a, b, lab, ayuda = 0, 95, "RMR76 básico", "Suma de los cinco parámetros de Bieniawski (1976), sin el ajuste por orientación. La app guarda RMR89 = RMR76 + 5."
    com.setdefault("help", ayuda)
    if k.endswith("q"):
        com["format"] = "%.3f"
    if d is None and not k.startswith("rumbo"):
        com.update(value=None, placeholder="Sin dato")
    return cont.number_input(etiqueta or lab, a, b, step=paso, **com)


def interruptor(cont, k, etiqueta, **kw):
    w = f"mz_{k}"
    st.session_state[w] = bool(datos()[k])
    return cont.toggle(etiqueta, key=w, on_change=_cambio, args=(k, w), **kw)


def elegir_donde(cont, suf=""):
    """Roca en la que se excava la labor. Solo aparece si las cajas son distintas del mineral."""
    if not datos()["cajas"]:
        return "Mineral"
    w = f"mz_donde{suf}"
    st.session_state[w] = datos()["donde"]
    return DONDE[cont.selectbox("La labor se excava en", range(3), format_func=DONDE.__getitem__, key=w, on_change=_cambio, args=("donde", w),
                                help="Avances, chimeneas y piques usan la roca donde se excavan; por ejemplo, una rampa en la caja piso. Vale también para su sostenimiento.")]


def _num(v, d=0):
    return "sin dato" if v is None else f"{v:.{d}f}"


def texto(m, claves=("ucs", "gamma", "e", "st", "rmr", "gsi", "rqd", "q")):
    f = dict(ucs=lambda: f"σci {_num(m['ucs'])} MPa", gamma=lambda: f"{_num(m['gamma'], 2)} t/m³", e=lambda: f"E {_num(m['e'])} GPa", st=lambda: f"σt {_num(sigma_t(m), 1)} MPa",
             nu=lambda: f"ν {_num(m['nu'], 2)}", vp=lambda: f"Vp {_num(vp(m))} m/s", rmr=lambda: f"RMR89 {_num(m['rmr'])}", gsi=lambda: f"GSI {_num(m['gsi'])}",
             rqd=lambda: f"RQD {_num(m['rqd'])} %", q=lambda: f"Q {_num(m['q'], 2)}", jsf=lambda: f"JSF {jsf(m):g}", jn=lambda: f"Jn {m['jn']:g}", jr=lambda: f"Jr {m['jr']:g}",
             hd=lambda: f"Mohs {_num(m['hd'], 1)}", mi=lambda: f"mi {_num(m['mi'])}")
    return " · ".join(f[k]() for k in claves)


def enlace(cont=st, etiqueta="Editar en Macizo rocoso"):
    cont.page_link(st.session_state._pags["macizo"], label=etiqueta, icon=":material/landscape:")


def resumen(cont, m, claves=("ucs", "gamma", "e", "st", "rmr", "gsi", "rqd", "q"), titulo="Roca"):
    """La roca en uso, solo para leer, con el enlace para cambiarla."""
    cont.markdown(f"**{titulo}:** {texto(m, claves)}")
    if not definido():
        cont.caption("Son valores iniciales de ejemplo, no los de tu mina.")
    enlace(cont)


def sigma_t(m=None):
    m = m or datos()
    return m["st"] or round(m["ucs"] / 10, 1)


def vp(m=None):
    m = m or datos()
    return m["vp"] or 3500 + 1000 * math.log10(max(m["q"], 1e-3))


def jsf(m=None):
    m = m or datos()
    r = m["rmr"]
    return m["jsf"] or (1.0 if r > 60 else 0.9 if r > 40 else 0.8 if r > 20 else 0.7)


def ppv_critica(m=None):
    """σt·Vp/E en mm/s."""
    m = m or datos()
    return sigma_t(m) * vp(m) / m["e"]


def aviso_q(m=None):
    m = m or datos()
    est = 9 * math.log(max(m["q"], 1e-3)) + 44
    if abs(est + 5 - m["rmr"]) > 15:
        st.warning(f"RMR89 = {m['rmr']} y Q = {m['q']:.2f} no concuerdan: ese Q equivale a un RMR89 de {est + 5:.0f}. Revisa si falta actualizar uno.")


def ambiente(cont, m, suf="", coh=False, dano=None):
    """Agua, esfuerzos in situ, cohesión y sacudidas para las cuñas. Lo que se escribe aquí vale para la labor y el tajeo.
    coh: alguna junta tiene cohesión. dano: zona dañada de la malla, si se conoce."""
    from calculos import altos_esfuerzos as ae
    from calculos import cunas as cu
    ss, d = st.session_state, datos()
    def elegir(c, k, ops, ayuda):
        w = f"mz_{k}{suf}"
        ss[w] = ops[int(d[k])]
        return c.selectbox(CAMPOS[k][4], ops, key=w, on_change=lambda: poner(**{k: ops.index(ss[w])}), help=ayuda)
    c = cont.columns(2)
    a = elegir(c[0], "agua", cu.AGUA, "«Drena»: la presión es cero en la pared y crece hacia adentro, como un flujo radial hacia la excavación. «Sin drenaje»: toda la columna de agua en la junta; "
               "es el caso extremo, con juntas selladas o la labor recién abierta.")
    hw = p = 0.0
    if a in cu.AGUA[1:3]:
        hw = campo(c[1], "hw", suf=suf)
    elif a == cu.AGUA[3]:
        p = campo(c[1], "p_junta", suf=suf)
    c = cont.columns(2)
    f = elegir(c[0], "confina", cu.CONFINA, "El confinamiento sujeta la cuña por fricción, pero la voladura y el tiempo lo relajan. En el techo lo prudente es sostener todo el peso.")
    r = campo(c[1], "kn_ks", suf=suf)
    sv = m["gamma"] * 9.81 * m["prof"] / 1000
    cont.caption(f"σv = {sv:.1f} MPa y σh = {m['k'] * sv:.1f} MPa, con la profundidad y el K de la labor. La app usa el mismo σh en todas las direcciones.")
    pc = 0.0
    if coh:
        pc = max(float(campo(cont, "prof_c", suf=suf)), dano or 0.0)
        cont.caption(f"La cohesión de las juntas solo cuenta a más de {pc:.2f} m de la pared.")
    cont.markdown("**Voladura y sismo**")
    c = cont.columns(3)
    v = interruptor(c[0], "sac_v", "Voladura cercana", help="Otro frente o tajeo que se dispara cerca de la labor ya sostenida.")
    p_ = interruptor(c[1], "sac_p", "Sismo de la zona")
    e = interruptor(c[2], "sac_e", "Evento sísmico de la mina")
    S, L = [], []
    if v or e:
        c = cont.columns(2)
        dt = campo(c[0], "d_adm", suf=suf)
    if v or p_ or e:
        fd = campo(cont if not (v or e) else c[1], "fs_din", suf=suf)
    if v:
        c = cont.columns(4)
        D, W, H, B = (campo(q, x, suf=suf) for q, x in zip(c, ("vd", "vq", "vk", "vb")))
        x = cu.vpp(H, D, W, B)
        S.append(("voladura cercana", cu.a_pulso(x, dt)))
        L.append(f"Voladura: VPP {x:.0f} mm/s, equivale a {S[-1][1]:.2f} g.")
    if p_:
        x = campo(cont, "pga", suf=suf)
        S.append(("sismo", cu.pga_prof(x, m["prof"])))
        L.append(f"Sismo: {S[-1][1]:.2f} g a {m['prof']:.0f} m de profundidad." + (" En 192 casos revisados por Sharma y Judd (1991), con menos de 0.15 g en superficie el daño fue poco frecuente." if x < .15 else ""))
    if e:
        c = cont.columns(2)
        x = 1000 * ae.estallido(campo(c[0], "ml", suf=suf), campo(c[1], "rd", suf=suf), 1, 0, 0).ppv
        S.append(("evento sísmico", cu.a_pulso(x, dt)))
        L.append(f"Evento: VPP {x:.0f} mm/s, equivale a {S[-1][1]:.2f} g.")
    if L:
        cont.caption(" ".join(L) + (" Con 10 mm y FS estático 1.5 se tolera hasta unos 270 mm/s, parecido a los 250 mm/s sin daño que midieron Yugo y Shin (2015)." if v else "")
                     + (" Es por disparo: si se repite, revisa el movimiento acumulado." if v else ""))
        if max(q[1] for q in S) > 1:
            cont.warning("Es una sacudida fuerte para pernos rígidos. Revisa también «Sostenimiento dinámico», que compara energía y desplazamiento.")
            cont.page_link(ss._pags["dinamico"], label="Ir a Sostenimiento dinámico", icon=":material/electric_bolt:")
    return cu.Ambiente(agua=a, hw=float(hw), p_kpa=float(p), sv=sv, k=float(m["k"]), nu=float(m["nu"]), kn_ks=float(r), confina=f,
                       prof_c=pc, sacudidas=tuple(S), fs_din=float(fd) if S else 1.1)
