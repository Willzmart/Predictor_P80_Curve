"""Cap. 3.1 - Sostenimiento con pernos de anclaje.

Unidades del libro: diámetros en cm (entradas en mm), esfuerzos en kg/cm2,
fuerzas en kg; capacidades en t (1 t = 1000 kg).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MPA_A_KGCM2 = 10.1972

# Aceros de pernos helicoidales (fy en kg/cm2)
ACEROS_HELICOIDAL = {
    "Grado 60 (ASTM A615)": 4200.0,
    "Grado 75 (ASTM A615)": 5270.0,
}

# Pernos de fricción: diámetro instalado (mm), espesor (mm), fy (kg/cm2)
PERNOS_FRICCION = {
    "Split Set (taladro 35 mm)": dict(d_ext_mm=35.0, t_mm=2.4, fy=4180.84),
    "Hydrabolt": dict(d_ext_mm=42.0, t_mm=2.0, fy=4200.0),
    "Swellex Pm12": dict(d_ext_mm=41.0, t_mm=2.0, fy=4200.0),
    "Swellex Pm16 / Pm24 (54 mm)": dict(d_ext_mm=54.0, t_mm=2.0, fy=4200.0),
}

G_ACERO_KGCM2 = 805_563.0  # 79 GPa


def area_circulo_cm2(d_mm: float) -> float:
    d = d_mm / 10.0
    return math.pi * d ** 2 / 4.0


# ---------------------------------------------------------------- helicoidal
@dataclass
class ResultadoHelicoidal:
    area: float         # cm2
    capacidad_kg: float  # T1 = A fy
    tau_min: float      # kg/cm2, ec. (24)
    tau_lechada: float  # kg/cm2 = 0.1 f'c
    long_desarrollo: float  # cm, ec. (25)
    adherencia_ok: bool


def perno_helicoidal(dp_mm: float, fy: float, lp_cm: float, d_taladro_mm: float,
                     fc: float) -> ResultadoHelicoidal:
    a1 = area_circulo_cm2(dp_mm)
    t1 = a1 * fy
    tau_min = (dp_mm / 10.0) * fy / (4.0 * lp_cm)
    tau_l = 0.1 * fc
    ld = t1 / (math.pi * (d_taladro_mm / 10.0) * tau_l)
    return ResultadoHelicoidal(a1, t1, tau_min, tau_l, ld, tau_l >= tau_min)


def diametro_taladro_recomendado(dp_mm: float, lechada: bool) -> float:
    """3.1.2: +15 mm con cartuchos de cemento/resina, +18 mm con lechada."""
    return dp_mm + (18.0 if lechada else 15.0)


@dataclass
class ResultadoLechada:
    volumen_taladro_l: float
    agua_por_bolsa_l: float
    volumen_mezcla_bolsa_l: float
    taladros_por_bolsa: float


def lechada(d_taladro_mm: float, dp_mm: float, lp_cm: float, a_c: float = 0.305,
            peso_bolsa: float = 42.5, densidad_cemento: float = 3.1,
            factor_llenado: float = 1.25, factor_perdidas: float = 0.80) -> ResultadoLechada:
    """3.1.3 y 3.1.4: volumen por taladro y rendimiento por bolsa."""
    v_cm3 = (area_circulo_cm2(d_taladro_mm) - area_circulo_cm2(dp_mm)) * lp_cm * factor_llenado
    v_l = v_cm3 / 1000.0
    agua = peso_bolsa * a_c
    vm = (agua + peso_bolsa / densidad_cemento) * factor_perdidas
    return ResultadoLechada(v_l, agua, vm, vm / v_l)


# ---------------------------------------------------------------- fricción
@dataclass
class ResultadoFriccion:
    area: float         # cm2
    capacidad_kg: float
    capacidad_por_cm2: float  # t/cm2


def perno_tubular(d_ext_mm: float, t_mm: float, fy: float) -> ResultadoFriccion:
    """3.1.6 - 3.1.8: área neta de acero del tubo y T1 = A fy."""
    a = area_circulo_cm2(d_ext_mm) - area_circulo_cm2(d_ext_mm - 2 * t_mm)
    cap = a * fy
    return ResultadoFriccion(a, cap, cap / 1000.0 / a)


def fuerza_friccion_t(d_taladro_mm: float, l_m: float, q_mpa: float,
                      phi_deg: float, i_deg: float) -> float:
    """Ec. (26) Hakansson & Li (1997): F = 2 pi Ri L q tan(phi + i)  -> t."""
    ri = d_taladro_mm / 2000.0
    f_mn = 2 * math.pi * ri * l_m * q_mpa * math.tan(math.radians(phi_deg + i_deg))
    return f_mn * 1000.0 / 9.81


# ---------------------------------------------------------------- torsión
@dataclass
class ResultadoTorsion:
    j: float             # cm4
    tau_max: float       # kg/cm2
    p_max_kg: float
    angulo_falla_deg: float
    angulo_actual_deg: float | None
    estable: bool | None


def torsion_perno(d_ext_mm: float, fy: float, lp_cm: float, t_mm: float | None = None,
                  peso_bloque_kg: float | None = None, factor_corte: float = 0.53,
                  g: float = G_ACERO_KGCM2) -> ResultadoTorsion:
    """Ec. (26-a) a (26-d). t_mm=None -> perno macizo."""
    c2 = d_ext_mm / 20.0
    if t_mm:
        c1 = c2 - t_mm / 10.0
        j = math.pi * (c2 ** 4 - c1 ** 4) / 2.0
    else:
        j = math.pi * c2 ** 4 / 2.0
    tau = 0.5 * fy
    pmax = factor_corte * tau * j / c2 ** 2

    def ang(p):
        return math.degrees(p * c2 * lp_cm / (j * g))

    if peso_bloque_kg is None:
        return ResultadoTorsion(j, tau, pmax, ang(pmax), None, None)
    return ResultadoTorsion(j, tau, pmax, ang(pmax), ang(peso_bloque_kg), peso_bloque_kg <= pmax)


# ---------------------------------------------------------------- malla
@dataclass
class ResultadoMalla:
    pernos_por_m: float
    pernos_por_m_redondeado: int
    densidad: float      # pernos/m2
    espaciamiento: float  # m (malla cuadrada)
    total: int
    fs_real: float


def diseno_malla(peso_t_por_m: float, capacidad_t: float, fs: float,
                 ancho_sostener: float, longitud: float) -> ResultadoMalla:
    """Ejemplo 5: FS = N * C / W -> N pernos/m; densidad y malla cuadrada."""
    n = fs * peso_t_por_m / capacidad_t
    n_red = math.ceil(n)
    dens = n / ancho_sostener
    esp = math.sqrt(1.0 / dens) if dens > 0 else float("inf")
    total = math.ceil(n * longitud)
    fs_real = n_red * capacidad_t / peso_t_por_m if peso_t_por_m > 0 else float("inf")
    return ResultadoMalla(n, n_red, dens, esp, total, fs_real)


# ================================================================ pernos plegables para labores angostas (estático)
G = 9.81
PIE = 0.3048
LARGOS_PIES = (3, 4, 5, 6, 7, 8, 9, 10, 12)
TRAMO_MIN = 0.30     # m, tramo recto más corto junto a un doblez
ANCLAJE_MIN = 0.30   # m, anclaje mínimo tras la zona suelta
RAZON_CORDON = 1.42  # Fuller y O'Grady (1993): cordón de 3.2 m puesto en una labor de 2.25 m


@dataclass(frozen=True)
class Plegable:
    nombre: str
    tipo: str            # rigido | doblable | cordon
    dobleces: int
    diametro_mm: float
    capacidad_kN: float  # rotura en el punto más débil
    fuente: str


_JEN = "Catálogo Jennmar: carga mínima de rotura"
PLEGABLES = (
    Plegable("Barra helicoidal rígida 22 mm", "rigido", 0, 22, round(area_circulo_cm2(22) * ACEROS_HELICOIDAL["Grado 60 (ASTM A615)"] * G / 1000), "Capacidad de «Pernos de anclaje», grado 60"),
    Plegable("Doblable sin muesca 3/4 pulg. G40", "doblable", 1, 19, 137.0, _JEN),
    Plegable("Doblable 1 muesca 3/4 pulg. G40", "doblable", 1, 19, 102.3, _JEN + " en la muesca"),
    Plegable("Doblable 1 muesca 3/4 pulg. G60", "doblable", 1, 19, 144.5, _JEN + " en la muesca"),
    Plegable("Doblable 2 muescas 3/4 pulg. G60", "doblable", 2, 19, 144.5, _JEN + " en la muesca"),
    Plegable("Cordón flexible 22.9 mm (FSR)", "cordon", 0, 22.9, 343.0, "Barratt (1997): el cordón rompe con más de 50 t, pero las placas ceden desde 35 t"),
)


def fuerza_requerida(superficie: str, gamma_t: float, espesor: float, buz: float = 90.0, phi: float = 30.0) -> float:
    """kN/m² de perno para el equilibrio límite (FS = 1). Techo: peso muerto. Caja u hastial: losa de ese espesor pegada a la
    caja y perno perpendicular a ella, T = W (cos β + sen β / tan φ). No cuenta el corte del perno."""
    w = gamma_t * G * espesor
    if superficie == "techo":
        return w
    b, f = math.radians(buz), math.radians(phi)
    return w * (math.cos(b) + math.sin(b) / math.tan(f))


def adherencia_kn(anclaje: float, dt_mm: float, tau_mpa: float, fs: float) -> float:
    return math.pi * dt_mm * anclaje * tau_mpa / fs


def largo_maximo(q: Plegable, espacio: float, margen: float, razon: float = RAZON_CORDON) -> float:
    """Una barra con n dobleces tiene n + 1 tramos y cada uno debe caber en el espacio libre."""
    c = espacio - margen
    if c <= 0:
        return 0.0
    return max(razon * espacio, c) if q.tipo == "cordon" else (q.dobleces + 1) * c


def posicion_dobleces(largo: float, c: float, n: int, suelta: float, cabeza: float) -> list[float]:
    """Distancia de cada doblez a la cabeza. Con uno, lo más lejos posible del borde de la roca suelta, donde más trabaja el perno."""
    if n != 1:
        return [largo * (i + 1) / (n + 1) for i in range(n)]
    lo, hi = max(largo - c, TRAMO_MIN), min(c, largo - TRAMO_MIN)
    return [lo if abs(lo - suelta - cabeza) >= abs(hi - suelta - cabeza) else hi]


@dataclass
class DisenoPlegable:
    perno: Plegable
    pies: int | None
    largo: float | None
    largo_max: float
    cumple: bool = False
    anclaje: float = 0.0
    capacidad: float = 0.0
    controla: str = ""
    dobleces: list | None = None
    fila: int = 0
    sep_fila: float = 0.0
    sep_avance: float = 0.0
    fs: float = 0.0
    por_m: float = 0.0
    barrenos: int | None = None
    motivo: str = ""


def disenar_plegable(q: Plegable, superficie: str, espacio: float, dimension: float, gamma_t: float, suelta: float, buz=90.0, phi=30.0, fs=2.0,
                     dt_mm=28.0, tau_mpa=2.8, fs_adh=1.5, margen=0.10, cabeza=0.10, razon=RAZON_CORDON, sep_max=1.5, sep_min=0.6,
                     perforadora=0.70, anclaje_min=ANCLAJE_MIN) -> DisenoPlegable:
    """El largo comercial más corto que cumple. espacio: luz libre frente al taladro; dimension: ancho del techo o alto de la caja.
    Espaciamiento ≤ mitad del largo (Li, 2017, ec. 7)."""
    if min(espacio, dimension, gamma_t, suelta, fs, tau_mpa) <= 0:
        raise ValueError("Las dimensiones, la densidad y los factores deben ser mayores que cero.")
    lmax = largo_maximo(q, espacio, margen, razon)
    if dt_mm <= q.diametro_mm:
        return DisenoPlegable(q, None, None, lmax, motivo=f"No cabe en un taladro de {dt_mm:.0f} mm.")
    p, util = fuerza_requerida(superficie, gamma_t, suelta, buz, phi), espacio - perforadora
    if util < 0.30:
        return DisenoPlegable(q, None, None, lmax, motivo="La perforadora no deja espacio para el barreno en esa dirección.")
    n_ = [n for n in LARGOS_PIES if n * PIE <= lmax + 1e-9]
    if not n_:
        return DisenoPlegable(q, None, None, lmax, motivo="Ningún largo comercial entra en ese espacio.")
    n_ = [n for n in n_ if n * PIE - cabeza - suelta >= anclaje_min - 1e-9]
    if not n_:
        return DisenoPlegable(q, None, None, lmax, motivo=f"Lo que entra (hasta {lmax:.2f} m) no ancla {anclaje_min:.2f} m detrás de la roca suelta.")
    ops = []
    for n in n_:
        d = DisenoPlegable(q, n, n * PIE, lmax)
        d.anclaje = d.largo - cabeza - suelta
        adh = adherencia_kn(d.anclaje, dt_mm, tau_mpa, fs_adh)
        d.capacidad, d.controla = min(q.capacidad_kN, adh), "adherencia" if adh < q.capacidad_kN else "acero"
        s = min(math.sqrt(d.capacidad / fs / p), d.largo / 2, sep_max)
        d.fila = max(1, math.ceil(dimension / s - 1e-9))
        d.sep_fila, d.sep_avance = dimension / d.fila, round(math.floor(s / .05 + 1e-9) * .05, 2)
        if d.sep_avance > 0:
            d.fs, d.por_m = d.capacidad / (p * d.sep_fila * d.sep_avance), d.fila / d.sep_avance
        d.barrenos = math.ceil((d.largo - cabeza) / util - 1e-9)
        d.cumple = d.sep_avance >= sep_min - 1e-9 and d.fs >= fs - 1e-6
        if not d.cumple:
            d.motivo = f"Exige filas cada {d.sep_avance:.2f} m, menos que lo práctico ({sep_min:.2f} m)."
        d.dobleces = posicion_dobleces(d.largo, espacio - margen, q.dobleces, suelta, cabeza) if q.tipo == "doblable" else []
        ops.append(d)
    return min(ops, key=lambda d: (not d.cumple, d.largo if d.cumple else -d.sep_avance))


def recomendar_plegable(ds: list[DisenoPlegable]) -> DisenoPlegable | None:
    """La barra rígida si cumple, porque no tiene punto débil; luego el doblable más simple; luego el cordón."""
    ok = [d for d in ds if d.cumple]
    return min(ok, key=lambda d: (("rigido", "doblable", "cordon").index(d.perno.tipo), d.perno.dobleces, d.largo, round(d.por_m, 3), -d.fs)) if ok else None
