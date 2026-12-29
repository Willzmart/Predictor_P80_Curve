"""Diseño integrado del sostenimiento de una labor.

Junta los métodos del libro en un solo flujo:
datos de la labor -> tensiones -> carga de diseño -> verificación de cada
alternativa (pernos, cimbras, cuadros de madera, shotcrete con malla).
El libro diseña cada elemento por separado; aquí se evalúan todos con la
misma carga para compararlos. La elección final es del ingeniero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from . import cargas as c
from . import arcos_noruegos as an
from . import cimbras as ci
from . import cuadros as cq
from . import cunas as cun
from . import madera_practica as mp
from . import pernos as p
from . import shotcrete as sh
from . import tajeo as tj
from .altos_esfuerzos import SL_INICIO
from nucleo import evidencia as ev


@dataclass
class DatosLabor:
    nombre: str = "Labor"
    ancho: float = 4.0          # m
    alto: float = 4.0           # m
    tipo: str = cq.GALLERY_TYPES[1]  # tipo de galería, el de las mallas de voladura
    radio: float | None = None  # m, solo baúl
    techo: float | None = None  # m, solo trapezoidal
    longitud: float = 100.0     # m
    profundidad: float = 500.0  # m
    gamma_t: float = 2.7        # t/m3
    rmr: float = 45.0           # RMR89, con ajuste por orientación
    rmr76: float | None = None  # básico; None = el mismo rmr, como en los ejemplos del libro
    rmr76a: float | None = None # con ajuste por orientación
    q: float | None = None      # si None se estima desde RMR
    jn: float = 9.0
    jr: float = 3.0
    k: float = 1.0
    sigma_ci: float = 100.0     # MPa
    criterio_carga: str = "La mayor (conservador)"
    fs_pernos: float = 2.0
    zona_pernos: str = "Techo y hastiales"  # ZONAS: fija el espacio libre para meter el perno
    holgura_perno: float = 0.10             # m, para maniobrar
    helicoidal_acoplado: bool = False       # barra en tramos con cople: no la limita el espacio libre
    # perno plegable (labores angostas)
    plegable: str = "Solo si el recto no entra"   # USO_PLEGABLE
    pernos_plegables: tuple | None = None         # pernos.Plegable que se evalúan; None = los del catálogo
    taladro_plegable_mm: float = 28.0
    perforadora: float = 0.70               # m, perforadora y apoyo
    # pernos
    perno_helicoidal_mm: float = 19.0
    acero_helicoidal: str = "Grado 75 (ASTM A615)"
    perno_friccion: str = "Split Set (taladro 35 mm)"
    # cimbras
    espaciamiento_cimbras: float = 1.0
    acero_cimbra: str = "Resistencia 37 (fy 2400, σsf 1400)"
    # madera
    espaciamiento_cuadros: float = 1.0
    sigma_madera: float = 280.0
    tau_madera: float = 30.0
    sigma_c_madera: float | None = None     # compresión paralela; None = la de flexión (libro)
    sigma_perp_madera: float | None = None  # solo para avisar del aplastamiento
    tipo_cuadro: str = cq.MODOS[0]
    ensamble: str | None = None             # ensambles.TIPOS; None = solo el corte del libro
    solera: bool = False
    cojo: int = 0
    holgura_madera: float = 0.05            # m, bloqueo contra la roca
    galibo: tuple = (0.0, 0.0)              # ancho y alto del equipo, m
    k_hastial: float | None = None          # σh/σv sobre los postes; None = Sheorey con RMR y profundidad
    metodo_poste: str = cq.METODOS[0]
    apoyo_encribado: str = cq.APOYOS[0]
    angulo_max: float = cq.ANG_MAX
    patilla: float = 0.30
    # arcos noruegos
    espaciamiento_arcos: float = 1.0
    fc_arcos: float = 1.7        # factor de carga: E.060 usa 1.7 para empujes de terreno
    # shotcrete
    fc_shotcrete: float = 210.0
    espesor_shotcrete_cm: float = 7.62
    fy_malla: float = 5000.0
    alambre_mm: float = 4.88
    alambres_por_m: int = 11
    # voladura
    dano: float = 0.0           # m de roca dañada que el perno debe atravesar
    # cuñas: juntas y fallas del macizo, agua y esfuerzos
    familias: list = field(default_factory=list)
    fallas: list = field(default_factory=list)
    rumbo: float = 0.0
    persistencia: float = 5.0   # m, de las familias sin ese dato
    fs_cunas: float = 1.5
    ambiente: cun.Ambiente | None = None
    adh_shotcrete: float = 0.5  # MPa, Barrett y McCreath (1995)
    corte_shotcrete: float = 2.0
    vecino: tuple | None = None # esfuerzos 3 × 3 que deja un tajeo vecino, en ejes de la labor (tajeo.junto_a)

    @property
    def sacudida(self):
        """(nombre, a en g) de la sacudida que más pide, o None."""
        return max(self.ambiente.sacudidas, key=lambda q: q[1], default=None) if self.ambiente else None

    @property
    def fs_carga(self):
        """FS de los pernos ante la carga del macizo: el pedido, o el que hace falta para llegar al FS con sacudida."""
        s = self.sacudida
        return max(self.fs_pernos, self.ambiente.fs_din * (1 + s[1])) if s else self.fs_pernos


ZONAS = ["Techo y hastiales", "Solo techo"]
USO_PLEGABLE = ["Solo si el recto no entra", "Siempre", "No evaluar"]
ANGOSTA = 3.0        # m de ancho; hasta aquí se limita la malla de todos los pernos
MALLA_MAX = 1.5      # m; además, la mitad del largo del perno (Li, 2017)
CRITERIOS = ["La mayor (conservador)", "Unal (RMR)", "Eveling (Cuadro 14)", "Barton (Q)", "Martin (zona plástica)"]


@dataclass
class Opcion:
    sistema: str
    diseno: str
    detalle: str
    cumple: bool
    nota: str = ""
    dibujo: dict = field(default_factory=dict)
    aviso: str = ""        # cumple con la carga del macizo, pero no con todas las cuñas


@dataclass
class ResultadoLabor:
    sigma_v: float
    sigma_1: float
    sigma_2: float
    direccion_s1: str
    clase_tension: tuple
    q: float
    cargas: dict           # método -> presión t/m2
    presion_diseno: float  # t/m2
    criterio_usado: str
    martin: c.ResultadoMartin
    peso_por_metro: float  # t/m (presión · ancho)
    nota_criterio: str = ""
    h_carga: float = 0.0   # m, altura equivalente de roca cargada
    lp_min: float = 0.0    # m
    espacio: float = 0.0   # m, luz libre frente al taladro
    recto_max: float = 0.0 # m, perno recto más largo que entra
    opciones: list = field(default_factory=list)
    cunas: list = field(default_factory=list)      # todas, con su fuerza pedida
    lp_carga: float = 0.0                          # m, largo mínimo solo por la carga y la zona dañada
    presion_marco: float = 0.0                     # t/m² con que se verifican cimbras, cuadros y arcos
    vecino: object = None                          # tajeo.lectura y las secciones con y sin tajeo
    biron: ci.ResultadoBiron | None = None
    perfiles: list = field(default_factory=list)
    cuadro: object = None      # cuadros.Cuadro y su verificación
    cuadro_v: object = None


def buscar_cunas(d: DatosLabor) -> list:
    """Cuñas del techo y los hastiales con el mismo motor de «Tajeo y labores (3D)». Las familias pueden formar cuña en cualquier punto;
    las fallas, solo donde cortan la labor. y = 0 es el frente mapeado y la labor se extiende a ambos lados."""
    J = tj.planos(d.familias, d.fallas, d.rumbo, d.persistencia)
    if len(J) < 3:
        return []
    l = tj.labor(d.nombre, 0., -d.longitud / 2, 0., d.rumbo, 0., d.longitud, d.ancho, d.alto, d.tipo, d.rumbo, radio=d.radio, techo=d.techo)
    if d.vecino:                                   # el tajeo solo puede quitar confinamiento: también se revisa sin él
        for c_ in l.caras:
            c_.hueco = [c_.hueco[0], replace(c_.hueco[0], S=d.vecino)]
    return [k for c_ in l.caras for k in tj.cunas(c_, J, d.gamma_t, d.fs_cunas, d.ambiente)]


def criticas(W: list) -> list:
    """La cuña que manda en cada superficie; si todas son estables, la más pesada."""
    o = []
    for n in ("Techo", "Hastial derecho", "Hastial izquierdo"):
        w = [k for k in W if k.cara == n]
        mal = [k for k in w if k.f is None or k.f > 0]
        if w:
            o.append(mal[0] if mal else max(w, key=lambda k: k.peso))
    return o


COLOR = {"Techo": "#d62f2f", "Hastial derecho": "#e08a2e", "Hastial izquierdo": "#8e44ad"}


def dibujo_cunas(W, veredicto=True):
    """Las cuñas listas para la vista 3D y la sección, centradas en y = 0. Con `veredicto`, en verde las que no piden sostenimiento."""
    o = []
    for k in W:
        mal = not veredicto or k.f is None or k.f > 0
        V, T = tj.solido(k)
        V = V - tj.np.array([0., k.P[:, 1].mean(), 0.])
        o.append(dict(V=V, T=T, alt=k.alt, color=COLOR[k.cara] if mal else "#3a9a57", nombre=f"Cuña, {k.cara.lower()}: {k.peso:.1f} t" + ("" if mal else " (estable)"),
                      texto=f"{k.cara}<br>{' + '.join(k.planos)}<br>{k.peso:.1f} t, {k.alt:.1f} m de alto<br>{k.modo}"))
    return o


def _pide(k):
    return "más de lo que se puede sostener" if k.f is None else f"{k.f:.1f} t"


def _nombre(k):
    return f"{k.cara.lower()} ({' + '.join(k.planos)}, {k.peso:.1f} t" + (f"; empuje con agua {k.empuje:.1f} t)" if k.empuje > 1.05 * k.peso else ")")


def disenar_labor(d: DatosLabor) -> ResultadoLabor:
    # 1. Tensiones
    sv = c.tension_vertical(d.gamma_t, d.profundidad)
    s1, s2, direc = c.tensiones_principales(sv, d.k)
    vec = None
    if d.vecino:
        b, q = tj.seccion(cun.virgen(sv, d.k), tj.np.array([1., 0., 0.])), tj.seccion(d.vecino, tj.np.array([1., 0., 0.]))
        s1, s2, direc = q.s1, q.s2, f"a {q.ang:.0f}° de la horizontal"
        vec = SimpleNamespace(base=b, carga=q, relaja=q)
        vec.texto, vec.alerta = tj.lectura(vec, d.sigma_ci)
    clase = c.clase_tensiones(d.sigma_ci, max(s1, 1e-6))

    # 2. Cargas
    r76 = d.rmr if d.rmr76 is None else d.rmr76
    q = d.q if d.q else c.q_desde_rmr(r76)
    martin = c.martin_zona_plastica(s1, s2, d.sigma_ci, d.ancho, d.alto, d.gamma_t)
    cargas = {
        "Unal (RMR)": c.unal_rmr(d.rmr if d.rmr76a is None else d.rmr76a, d.ancho, d.gamma_t).presion,
        "Eveling (Cuadro 14)": ci.alfa_cuadro14(d.rmr) * d.ancho * d.gamma_t,
        "Barton (Q)": c.barton_q(q, d.jn, d.jr).presion,
        "Martin (zona plástica)": martin.sobreexcavacion * d.gamma_t,
    }
    if d.criterio_carga == CRITERIOS[0]:
        usado = max(cargas, key=cargas.get)
    else:
        usado = d.criterio_carga
    nota_criterio = ""
    if cargas[usado] <= 1e-6:                    # p. ej. Martin sin zona plástica, o Unal con RMR 100
        otro = max(cargas, key=cargas.get)
        nota_criterio = f"«{usado}» no da carga en este caso. Se diseña con «{otro}», la mayor de las demás."
        usado = otro
    pres = cargas[usado]
    w = pres * d.ancho  # t por metro de avance
    # Longitud mínima de perno: altura de la zona que genera la carga + 1 m de
    # anclaje (criterio del libro con Martin, Lp = Sexc + 1, aplicado a la
    # altura equivalente h = presión/γ del método usado).
    h_carga = pres / d.gamma_t
    rota = 0.0
    if vec:                                      # zona rota que agrega el tajeo
        vec.rota = max(martin.sobreexcavacion, 0.0)
        vec.rota0 = max(c.martin_zona_plastica(vec.base.s1, vec.base.s2, d.sigma_ci, d.ancho, d.alto, d.gamma_t).sobreexcavacion, 0.0)
        rota = vec.rota if vec.rota > vec.rota0 + 1e-6 else 0.0
    lp_min = max(h_carga, d.dano, rota) + 1.0

    res = ResultadoLabor(sv, s1, s2, direc, clase, q, cargas, pres, usado, martin, w, h_carga=h_carga, lp_min=lp_min)
    res.nota_criterio, res.vecino = nota_criterio, vec
    res.espacio = d.alto if d.zona_pernos == ZONAS[1] else min(d.ancho, d.alto)
    res.recto_max = max(res.espacio - d.holgura_perno, 0.0)

    # 2b. Cuñas: el perno que las sujeta debe pasar el ápice y anclar 1 m
    res.cunas, res.lp_carga = buscar_cunas(d), lp_min
    ped = _por_sostener(res, d)
    lp_min = res.lp_min = max([lp_min] + [k.alt + 1.0 for k in ped])
    pres_macizo = pres
    colgadas = [k for k in res.cunas if k.cara == "Techo" and (k.f is None or k.f > 0)]
    marco = lambda esp: max([pres_macizo] + [cun.presion_marco(k, tj.np.array([0., 1., 0.]), d.ancho, esp) for k in colgadas])

    # 3a. Pernos helicoidales
    fy = p.ACEROS_HELICOIDAL[d.acero_helicoidal]
    helic = p.perno_helicoidal(d.perno_helicoidal_mm, fy, 200, p.diametro_taladro_recomendado(d.perno_helicoidal_mm, True), 285)
    _agregar_pernos(res, f"Perno helicoidal {d.perno_helicoidal_mm:.0f} mm {d.acero_helicoidal.split(' (')[0]}",
                    helic.capacidad_kg / 1000, w, d, lp_min, 0.1 * 285 * 3.1416 * p.diametro_taladro_recomendado(d.perno_helicoidal_mm, True) / 10 * 100 / 1000,
                    acoplado=d.helicoidal_acoplado)

    # 3b. Pernos de fricción
    fr = p.perno_tubular(**p.PERNOS_FRICCION[d.perno_friccion])
    adh, _ = ev.adherencia("Split Set 39 mm" if d.perno_friccion.startswith("Split") else "Inflable tipo Swellex", d.rmr if d.rmr76 is None else d.rmr76)
    _agregar_pernos(res, d.perno_friccion.split(" (")[0], fr.capacidad_kg / 1000, w, d, lp_min, adh, 3.0 if d.perno_friccion.startswith("Split") else 6.0)

    # 3b'. Pernos plegables: misma carga, mismo FS y misma malla que los rectos
    recto = any(o.sistema == "Pernos" and o.cumple for o in res.opciones)
    if d.plegable == USO_PLEGABLE[1] or d.plegable == USO_PLEGABLE[0] and lp_min + 0.1 > res.recto_max:
        _agregar_plegable(res, w, d, lp_min, recto)

    # 3c. Cimbras H (Biron)
    r = d.ancho / 2
    h_hast = d.alto - r
    aprox = "" if d.tipo.startswith("Medio") else "Se calcula con bóveda semicircular; en esta sección es una aproximación"
    sigma_sf = ci.ACEROS_CIMBRA[d.acero_cimbra]
    pres = res.presion_marco = marco(d.espaciamiento_cimbras)
    if h_hast > 0:
        b = ci.biron(pres * d.espaciamiento_cimbras, r, h_hast, sigma_sf)
        perfiles = ci.verificar_perfiles(b, sigma_sf)
        res.biron, res.perfiles = b, perfiles
        ok = [f for f in perfiles if f["cumple"]]
        libro = next((f for f in perfiles if f["cumple_libro"]), None)
        nota = f"Criterio del libro (solo flexión): {libro['perfil'].split(' ')[0]}" if libro else ""
        nota = " · ".join(t for t in (nota, aprox) if t)
        if ok:
            f = ok[0]
            res.opciones.append(Opcion("Cimbras H", f"{f['perfil']} @ {d.espaciamiento_cimbras:.2f} m",
                                       f"σ = {f['esfuerzo']:.0f} kg/cm² ({f['uso']:.0%} del permisible)", True, nota,
                                       dibujo=dict(cimbra=f['perfil'].split(' ')[0], cimbra_esp=d.espaciamiento_cimbras)))
        else:
            res.opciones.append(Opcion("Cimbras H", "Ningún perfil de la lista",
                                       f"S requerido ≈ {b.s_ec37:.0f} cm³", False,
                                       "Reducir espaciamiento o usar acero de resistencia 52"))
    else:
        res.opciones.append(Opcion("Cimbras H", "—", "La altura debe ser ≥ ancho/2", False))

    # 3d. Cuadros de madera
    pres = marco(d.espaciamiento_cuadros)
    m = cq.disenar(d.tipo, d.ancho, d.alto, pres, d.espaciamiento_cuadros, d.radio, d.techo, modo=d.tipo_cuadro,
                   holgura=d.holgura_madera, galibo=d.galibo, sigma=d.sigma_madera, tau=d.tau_madera,
                   sigma_c=d.sigma_c_madera, metodo=d.metodo_poste, apoyo=d.apoyo_encribado, ang_max=d.angulo_max,
                   patilla=d.patilla, ensamble=d.ensamble, espiga=.05 if d.ensamble else .04, solera=d.solera, cojo=d.cojo, k_lat=mp.k_hastial(r76, d.profundidad) if d.k_hastial is None else d.k_hastial)
    if m is None:
        res.opciones.append(Opcion("Cuadros de madera", "—", "Ningún cuadro cabe en la sección", False))
    else:
        pulg, cu, v, cumple = m
        res.cuadro, res.cuadro_v = cu, v
        nota = ("Usual en labores pequeñas" if d.ancho <= 3 else "Labor ancha: revisar la viabilidad") if cumple else \
            "Reducir espaciamiento o cambiar de sistema"
        res.opciones.append(Opcion(
            "Cuadros de madera", f'Cuadro {cu.tipo} Ø {pulg}" @ {d.espaciamiento_cuadros:.2f} m' if cumple else f'Ni con Ø {pulg}"',
            f"Sombrero {cu.largo_sombrero:.2f} m, postes {cu.largo_poste:.2f} m" + (f" a {cu.angulo:.0f}°" if cu.angulo > .5 else "") +
            f" · sección libre {cu.libre_techo:.2f}/{cu.libre_piso:.2f} × {cu.libre_alto:.2f} m · uso poste {v.uso_poste:.0%}, "
            f"sombrero {v.uso_sombrero:.0%}, corte {max(v.uso_corte, v.uso_ensamble):.0%}",
            cumple and cu.galibo_ok is not False, " · ".join([nota] + cq.avisos(cu, v, d.sigma_perp_madera)),
            dibujo=dict(madera_pulg=pulg, madera_esp=d.espaciamiento_cuadros, madera_geom=cu) if cumple else {}))

    # 3e. Arco noruego (sección mínima que resiste el |M| máximo de Biron)
    pres = marco(d.espaciamiento_arcos)
    if h_hast > 0:
        bn = ci.biron(pres * d.espaciamiento_arcos, r, h_hast, sigma_sf)
        mu = d.fc_arcos * bn.m_max_abs
        arco = None
        for hh in range(23, 61, 2):
            dd = an.peralte_efectivo(hh, 4.0, 0.95, 1.59)
            sec = an.diseno_seccion(mu, 28, dd)
            if not sec.doble and sec.mn >= mu - 1e-6:
                arco = (hh, sec)
                break
        if arco:
            hh, sec = arco
            n = an.n_varillas(sec.as_traccion, '5/8"')
            res.opciones.append(Opcion("Arco noruego", f"Sección 28 × {hh} cm @ {d.espaciamiento_arcos:.2f} m",
                                       f"Mu = {d.fc_arcos:.1f}·M = {mu:.2f} t·m · {n} Ø 5/8\" en tracción (As {sec.as_traccion:.2f} cm²)", True,
                                       "Para roca mala a muy mala; reemplaza a las cimbras" + (f" · {aprox}" if aprox else ""),
                                       dibujo=dict(arco_cm=hh, arco_esp=d.espaciamiento_arcos)))
        else:
            res.opciones.append(Opcion("Arco noruego", "Ni con 28 × 59 cm", f"Mu = {mu:.2f} t·m", False,
                                       "Reducir espaciamiento o ensanchar la sección"))

    # 3f. Shotcrete con malla (verificación de cuantía)
    dm = sh.cuantia_malla(d.fc_shotcrete, d.fy_malla, max(d.espesor_shotcrete_cm - 0.62, 1.0),
                          d.alambre_mm, d.alambres_por_m)
    res.opciones.append(Opcion("Shotcrete + malla", f"f'c {d.fc_shotcrete:.0f} kg/cm², e = {d.espesor_shotcrete_cm:.1f} cm",
                               f"As = {dm.a_real:.2f} cm² (mín {dm.a_min:.2f}, máx {dm.a_max:.2f})", dm.cumple,
                               "Complemento de los pernos. El espesor lo define geomecánica; el libro solo verifica la cuantía.",
                               dibujo=dict(shotcrete_cm=d.espesor_shotcrete_cm, malla=True)))
    _avisos_cunas(res, d, pres_macizo)
    if d.sacudida:
        for o in res.opciones:
            if o.cumple and not o.sistema.startswith(("Pernos", "Shotcrete")):
                o.nota = " · ".join(t for t in (o.nota, f"Verificado solo con carga estática, no con {d.sacudida[0]}") if t)
    return res


def _por_sostener(res, d):
    """Cuñas que deben sujetar los pernos, según dónde van."""
    return [k for k in res.cunas if (k.f is None or k.f > 0) and (k.cara == "Techo" or d.zona_pernos != ZONAS[1])]


def _avisos_cunas(res, d, pres):
    """Lo que cada sistema no resuelve de las cuñas."""
    mal = [k for k in res.cunas if k.f is None or k.f > 0]
    lat = [k for k in mal if k.cara != "Techo"]
    if not mal:
        return
    peor = lambda W: max(W, key=lambda k: math.inf if k.f is None else k.f)
    for o in res.opciones:
        if o.sistema.startswith("Pernos"):
            if d.zona_pernos == ZONAS[1] and lat and o.cumple:
                o.aviso = f"No sujeta la cuña del {_nombre(peor(lat))}: pon pernos también en los hastiales"
        elif o.sistema.startswith("Shotcrete"):
            t = [(k, *cun.shotcrete(k, d.espesor_shotcrete_cm, d.adh_shotcrete, d.corte_shotcrete)) for k in mal]
            no = [q for q in t if q[0].f is None or q[1] < q[0].f]
            if no:
                k, c_, por = max(no, key=lambda q: (math.inf if q[0].f is None else q[0].f) / max(q[1], 1e-9))
                o.aviso = f"Solo no sujeta la cuña del {_nombre(k)}: retiene {c_:.1f} t por {por} en su perímetro y pide {_pide(k)}. Úsalo con pernos"
            else:
                o.nota += " Retiene por su perímetro todas las cuñas encontradas."
        elif o.cumple:
            if lat:
                o.aviso = f"Resiste el techo, pero no está verificado para el empuje de la cuña del {_nombre(peor(lat))}, que pide {_pide(peor(lat))}: agrega pernos en los hastiales"
            p_ = max(cun.presion_marco(k, tj.np.array([0., 1., 0.]), d.ancho, 1.) for k in mal if k.cara == "Techo") if any(k.cara == "Techo" for k in mal) else 0
            if p_ > pres:
                o.nota = " · ".join(t for t in (o.nota, "Manda la cuña del techo, no la carga del macizo") if t)


def _sujeta(res, d, cap, s, dudas=None):
    """La primera cuña que un patrón s × s no lleva al FS pedido, o None. cap(h): t por perno si la roca suelta llega a h metros.
    Una cuña más chica que la malla no recibe perno: la retiene la malla electrosoldada, hasta 1.9 t."""
    for k in _por_sostener(res, d):
        n = math.floor(k.area / (s * s) + 1e-9)
        if n:
            if cun.fs(k, n * cap(k.alt))[1] < d.fs_cunas - 1e-6:
                return k
        elif max(k.empuje * d.fs_cunas, (k.empuje + k.peso * k.din[1]) * d.ambiente.fs_din if k.din else 0) > tj.MALLA_T:
            return k
        elif dudas is not None:
            dudas.append(k)
    return None


def _ajustar(res, d, cap, s):
    """Cierra la malla s de 5 en 5 cm hasta sujetar las cuñas. Devuelve (malla, cuña que manda, cuñas que quedan entre pernos)."""
    q = _sujeta(res, d, cap, s)
    manda, s0 = q, s
    while q is not None:
        s = round(math.floor(s / .05 - 1e-6) * .05, 2)
        if s < .5:
            return 0.0, q, []
        manda, q = q, _sujeta(res, d, cap, s)
    libres = []
    _sujeta(res, d, cap, s, libres)
    return s, manda if s < s0 else None, libres


LARGOS = (1.5, 1.8, 2.1, 2.4, 3.0, 3.6, 4.2, 6.0)


def _malla(w: float, cap: float, d: DatosLabor, largo: float):
    """Malla por carga (Ejemplo 5 del libro) y la que se coloca: en labores angostas no pasa de la mitad del
    largo ni de 1.5 m, porque con tan poco peso la carga sola pediría un perno cada 2 m o más.
    Devuelve (malla que pide la carga, malla a colocar, pernos por metro, total)."""
    m = p.diseno_malla(w, cap, d.fs_carga, d.ancho, d.longitud)
    tope = min(largo / 2, MALLA_MAX) if d.ancho <= ANGOSTA else math.inf
    if m.espaciamiento <= tope:
        return m.espaciamiento, m.espaciamiento, m.pernos_por_m, m.total
    n = d.ancho / tope ** 2
    return m.espaciamiento, tope, n, math.ceil(n * d.longitud)


def _agregar_pernos(res: ResultadoLabor, nombre: str, acero: float, w: float, d: DatosLabor, lp_min: float, adh: float,
                   largo_max: float = 6.0, acoplado: bool = False):
    """acero: capacidad del acero (t); adh: adherencia (t por metro anclado fuera de la zona suelta). Manda la menor.
    Toma el perno más corto con malla de 0.8 m o más entre los que entran rectos en la labor; si ninguno llega, el más largo."""
    zona, pide = res.lp_carga - 1.0, lp_min + 0.1
    if pide > largo_max:
        res.opciones.append(Opcion("Pernos", nombre, f"Se necesitan {pide:.1f} m para anclar 1 m fuera de la zona suelta", False,
                                   f"No se fabrican de más de {largo_max:.1f} m: usa pernos cementados o cables"))
        return
    sirven = [L for L in LARGOS if pide <= L <= largo_max]
    largos = [L for L in sirven if acoplado or L <= res.recto_max + 1e-9]
    if not largos:
        res.opciones.append(Opcion("Pernos", nombre, f"El más corto que sirve es de {sirven[0]:.1f} m y recto solo entra hasta {res.recto_max:.1f} m", False,
                                   "No entra recto en la labor: usa un perno plegable" + (" o una barra helicoidal acoplada" if "helicoidal" in nombre else "")))
        return
    for long_com in largos:
        ancl = long_com - 0.1 - zona             # 10 cm quedan fuera para platina y tuerca
        cap = min(acero, adh * ancl)
        pedida, malla, por_m, total = _malla(w, cap, d, long_com)
        malla, k, libres = _ajustar(res, d, lambda h: min(acero, adh * max(long_com - 0.1 - h, 0)), malla)
        if k is not None:
            pedida = malla
        if pedida >= 0.8:
            break
    if not malla:
        res.opciones.append(Opcion("Pernos", nombre, f"Ni a cada 0.5 m sujeta la cuña del {_nombre(k)}, que pide {_pide(k)}", False,
                                   "Drena la zona si el agua manda; si no, usa cables o pernos de más capacidad"))
        return
    if k is not None:
        por_m = d.ancho / malla ** 2
        total = math.ceil(por_m * d.longitud)
    practico = pedida >= 0.8
    manda = "acero" if acero <= adh * ancl else f"adherencia: {adh:.1f} t/m en {ancl:.1f} m anclados"
    nota = "" if practico else "Malla más cerrada que 0.8 m: poco práctica, combinar con otro sistema"
    if malla < pedida:
        nota = _nota_malla(pedida)
    nota = _nota_cuna(res, k, libres, nota, d)
    if long_com > res.recto_max + 1e-9:
        nota = (nota + " · " if nota else "") + (f"No entra recto: colócalo en {math.ceil(long_com / res.recto_max)} tramos, con coples que resistan lo mismo que la barra "
                                                "y quepan en el taladro")
    res.opciones.append(Opcion(
        "Pernos", f"{nombre} L = {long_com:.1f} m, malla {malla:.2f} × {malla:.2f} m",
        f"{por_m:.2f} pernos/m · {total:,} pernos en {d.longitud:.0f} m · cap. {cap:.1f} t ({manda})",
        practico, nota,
        dibujo=dict(pernos_long=long_com, pernos_esp=malla, pernos_nombre=nombre, pernos_dobleces=())))


def _nota_cuna(res, k, libres, nota, d):
    o = [nota] if nota else []
    if k is not None:
        o.append(f"Manda la cuña del {_nombre(k)}")
    elif res.lp_min > res.lp_carga + 1e-9:
        o.append("El largo lo fija la cuña más alta y la malla, la carga del macizo")
    elif _por_sostener(res, d):
        o.append("Manda la carga del macizo; también sujeta las cuñas")
    if d.fs_carga > d.fs_pernos + 1e-9:
        o.append(f"La malla se cierra por {d.sacudida[0]}: la carga del macizo pide FS {d.fs_carga:.1f} en vez de {d.fs_pernos:.1f}")
    if libres:
        o.append(f"{len(libres)} cuña{'s' if len(libres) > 1 else ''} menor{'es' if len(libres) > 1 else ''} que la malla de pernos: hace falta malla electrosoldada")
    return " · ".join(o)


def _nota_malla(pedida):
    return f"Por carga bastaría {pedida:.2f} m; se limita a la mitad del largo del perno y a {MALLA_MAX:.1f} m"


def _agregar_plegable(res: ResultadoLabor, w: float, d: DatosLabor, lp_min: float, recto: bool):
    """Pernos que se doblan para entrar, con la secuencia de los demás: mismo largo mínimo (zona suelta + 1 m), capacidad = la menor
    entre el acero en su punto más débil y la adherencia, y malla con la misma carga y el mismo FS. Queda el más simple que cumple."""
    zona, pide, cab, cat = res.lp_carga - 1.0, lp_min + 0.1, 0.10, d.pernos_plegables or p.PLEGABLES
    cat = [q for q in cat if q.tipo != "rigido"]
    sis, rel = "Pernos plegables", res.martin.sigma_max / d.sigma_ci
    if rel > SL_INICIO:
        res.opciones.append(Opcion(sis, "No aplicable", f"σmax/σci = {rel:.2f}, mayor que {SL_INICIO:.2f}: puede haber estallidos", False,
                                   "El diseño es estático y no hay ensayos de impacto de pernos con muesca. Revisa «Sostenimiento dinámico»"))
        return
    util = res.espacio - d.perforadora
    if util < 0.30 - 1e-9:
        res.opciones.append(Opcion(sis, "—", f"La perforadora ({d.perforadora:.2f} m) no deja sitio para el barreno en {res.espacio:.2f} m", False,
                                   "Prueba con pernos solo en el techo, un equipo más corto o cuadros de madera"))
        return
    ops, alcance = [], 0.0
    for q in cat:
        if d.taladro_plegable_mm <= q.diametro_mm:
            continue
        lmax = p.largo_maximo(q, res.espacio, d.holgura_perno)
        alcance = max(alcance, min(lmax, p.LARGOS_PIES[-1] * p.PIE))
        adh = 0.1 * 285 * math.pi * d.taladro_plegable_mm / 10 * 100 / 1000      # t/m, como el helicoidal: 0.1·f'c con f'c = 285 kg/cm²
        ult = None
        for n in p.LARGOS_PIES:
            L = n * p.PIE
            if not pide - 1e-9 <= L <= lmax + 1e-9:
                continue
            ancl, acero = L - cab - zona, q.capacidad_kN / p.G
            cap = min(acero, adh * ancl)
            pedida, malla, por_m, total = _malla(w, cap, d, L)
            malla, k, libres = _ajustar(res, d, lambda h: min(acero, adh * max(L - cab - h, 0)), malla)
            if k is not None:
                pedida, por_m = malla, d.ancho / malla ** 2 if malla else 0.0
                total = math.ceil(por_m * d.longitud)
            ult = (q, n, L, ancl, cap, acero <= adh * ancl, pedida, malla, por_m, total, k, libres)
            if pedida >= 0.8:
                break
        if ult:
            ops.append(ult)
    if not ops:
        muy = d.taladro_plegable_mm <= min(q.diametro_mm for q in cat)
        res.opciones.append(Opcion(sis, "Ninguno llega", "El taladro es más delgado que los pernos" if muy else
                                   f"Se necesitan {pide:.1f} m y el plegable más largo que entra es de {alcance:.1f} m", False,
                                   "Agranda el taladro" if muy else "Revisa la carga de diseño, amplía la labor o usa cuadros de madera"))
        return
    if not any(o[7] for o in ops):
        k = ops[0][10]
        res.opciones.append(Opcion(sis, "Ninguno alcanza", f"Ni a cada 0.5 m sujetan la cuña del {_nombre(k)}, que pide {_pide(k)}", False,
                                   "Drena la zona si el agua manda; si no, amplía la labor para usar cables o pernos de más capacidad"))
        return
    q, n, L, ancl, cap, manda, pedida, malla, por_m, total, k, libres = min(ops, key=lambda o: (
        o[6] < 0.8, *((("doblable", "cordon").index(o[0].tipo), o[0].dobleces, o[2], round(o[8], 3), -o[4]) if o[6] >= 0.8 else (-o[6],))))
    dob = p.posicion_dobleces(L, res.recto_max, q.dobleces, zona, cab) if q.tipo == "doblable" else []
    barr = math.ceil((L - cab) / util - 1e-9)
    nota = ["Una barra recta entra y cumple: no hace falta doblar"] if recto else []
    if pedida < 0.8:
        nota.append("Malla más cerrada que 0.8 m: poco práctica, combinar con otro sistema")
    if malla < pedida:
        nota.append(_nota_malla(pedida))
    if t := _nota_cuna(res, k, libres, "", d):
        nota.append(t)
    if dob:
        nota.append("Pide el doblez a " + " y ".join(f"{x:.2f} m" for x in dob) + " de la cabeza y pruébalo a 90° antes de usarlo")
    if barr > 1:
        nota.append(f"El taladro necesita {barr} barrenos sucesivos o acoplados")
    res.opciones.append(Opcion(
        sis, f"{q.nombre} L = {n} pies ({L:.2f} m), malla {malla:.2f} × {malla:.2f} m",
        f"{por_m:.2f} pernos/m · {total:,} pernos en {d.longitud:.0f} m · cap. {cap:.1f} t "
        f"({'acero en su punto más débil' if manda else f'adherencia en {ancl:.1f} m anclados'}) · entra hasta {p.largo_maximo(q, res.espacio, d.holgura_perno):.1f} m",
        pedida >= 0.8, " · ".join(nota),
        dibujo=dict(pernos_long=L, pernos_esp=malla, pernos_nombre=q.nombre, pernos_dobleces=tuple(dob))))
