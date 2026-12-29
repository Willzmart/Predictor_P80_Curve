"""Cap. 1 - Tensiones in situ y cargas sobre excavaciones subterráneas.

Unidades:
    peso específico gamma_t en t/m3 (2.7 t/m3 típico)
    tensiones en MPa, cargas en t, presiones en t/m2
    G = 9.81: 1 t = 9.81 kN (el libro redondea a 10 kN).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81  # kN por tonelada-fuerza


# ---------------------------------------------------------------- 1.1 - 1.4
def tension_vertical(gamma_t: float, z: float) -> float:
    """Ec. (1) sigma_v = gamma_r * Z  -> MPa."""
    return gamma_t * G * z / 1000.0


def k_poisson(nu: float) -> float:
    """Ec. (3) K = v / (1 - v)."""
    return nu / (1.0 - nu)


def k_sheorey(eh_gpa: float, z: float) -> float:
    """Ec. (4) Sheorey (1994): K = 0.25 + 7 Eh (0.001 + 1/Z)."""
    return 0.25 + 7.0 * eh_gpa * (0.001 + 1.0 / z)


@dataclass
class ResultadoDT:
    k: float
    fa: float
    sigma_v: float
    sigma_h: float


def metodo_detonacion_taladros(d_menor: float, d_mayor: float, alfa_deg: float,
                               gamma_t: float, z: float) -> ResultadoDT:
    """Ec. (5) y (6): método de detonación de taladros (Berrocal)."""
    k = d_menor / d_mayor
    fa = 0.0055 * alfa_deg + 0.499
    sv = tension_vertical(gamma_t, z) * fa
    return ResultadoDT(k=k, fa=fa, sigma_v=sv, sigma_h=k * sv)


def tensiones_principales(sigma_v: float, k: float) -> tuple[float, float, str]:
    """Ordena sigma_v y sigma_h = K*sigma_v. Devuelve (s1, s2, dirección de s1)."""
    sh = k * sigma_v
    if sh >= sigma_v:
        return sh, sigma_v, "horizontal"
    return sigma_v, sh, "vertical"


# Cuadro N°04: problemas por tensiones en roca competente (Barton et al. 1974)
CUADRO_BARTON_TENSIONES = [
    (200.0, "A", "Tensión baja, cerca de la superficie"),
    (10.0, "B", "Tensión media"),
    (5.0, "C", "Tensiones elevadas: favorable para la corona, puede ser desfavorable para las paredes"),
    (2.5, "D", "Estallido de roca moderado (roca masiva)"),
    (0.0, "E", "Estallido de roca intenso (roca masiva)"),
]


def clase_tensiones(sigma_ci: float, sigma_1: float) -> tuple[float, str, str]:
    """Relación sigma_ci/sigma_1 y clase del Cuadro N°04."""
    r = sigma_ci / sigma_1
    for limite, clase, desc in CUADRO_BARTON_TENSIONES:
        if r > limite:
            return r, clase, desc
    return r, "E", CUADRO_BARTON_TENSIONES[-1][2]


# ---------------------------------------------------------------- 1.5 cargas
@dataclass
class ResultadoCarga:
    metodo: str
    altura: float | None  # m
    presion: float        # t/m2
    carga_lineal: float   # t/m (presión * espaciamiento)


def alfa_desde_rmr(rmr: float) -> float:
    """Ec. (15) alfa = (100 - RMR)/100 (correlación Unal - Eveling)."""
    return (100.0 - rmr) / 100.0


def eveling(alfa: float, ancho: float, gamma_t: float, espaciamiento: float = 1.0):
    """Ec. (7)-(10). Devuelve ResultadoCarga y peso total Pt (t)."""
    h = alfa * ancho
    sigma = gamma_t * h
    pt = alfa * ancho ** 2 * espaciamiento * gamma_t
    return ResultadoCarga("Eveling", h, sigma, sigma * espaciamiento), pt


def unal_rmr(rmr: float, ancho: float, gamma_t: float, espaciamiento: float = 1.0) -> ResultadoCarga:
    """Ec. (11)-(12) Unal (1983)."""
    ht = (100.0 - rmr) / 100.0 * ancho
    p = ht * gamma_t
    return ResultadoCarga("Unal (RMR)", ht, p, p * espaciamiento)


def q_desde_rmr(rmr: float) -> float:
    """Ec. (16) Q = e^((RMR - 44)/9)."""
    return math.exp((rmr - 44.0) / 9.0)


def barton_q(q: float, jn: float, jr: float, espaciamiento: float = 1.0,
             exponente_libro: bool = False) -> ResultadoCarga:
    """Ec. (13) Barton et al. (1974): Pr = 2 Jn^0.5 Q^(-1/3) / (3 Jr)  [kg/cm2].

    El libro escribe Q^(1/3); la expresión original de Barton usa Q^(-1/3)
    (a peor roca, mayor presión). exponente_libro=True reproduce el libro.
    """
    exp = 1.0 / 3.0 if exponente_libro else -1.0 / 3.0
    pr_kgcm2 = 2.0 * math.sqrt(jn) * q ** exp / (3.0 * jr)
    p = pr_kgcm2 * 10.0  # kg/cm2 -> t/m2
    return ResultadoCarga("Barton (Q)", None, p, p * espaciamiento)


def clase_q(q: float) -> str:
    tabla = [(0.01, "Excepcionalmente mala"), (0.1, "Extremadamente mala"), (1, "Muy mala"),
             (4, "Mala"), (10, "Media"), (40, "Buena"), (100, "Muy buena"),
             (400, "Extremadamente buena")]
    for lim, txt in tabla:
        if q < lim:
            return txt
    return "Excepcionalmente buena"


# ---------------------------------------------------------------- 1.5.5 Martin
def radio_equivalente(ancho: float, alto: float) -> float:
    """Sección con bóveda semicircular (r = B/2) sobre hastiales rectos.

    pi a^2 = pi r^2 / 2 + B * h_hastial  (como en los ejemplos 4 y 5).
    """
    r = ancho / 2.0
    h_hastial = alto - r
    if h_hastial < 0:
        raise ValueError("La altura debe ser al menos la mitad del ancho (bóveda semicircular).")
    area = math.pi * r ** 2 / 2.0 + ancho * h_hastial
    return math.sqrt(area / math.pi)


@dataclass
class ResultadoMartin:
    sigma_max: float   # MPa
    a: float           # m
    rf: float          # m
    sobreexcavacion: float  # m
    peso_por_metro: float   # t/m
    long_min_perno: float   # m


def martin_zona_plastica(sigma_1: float, sigma_2: float, sigma_ci: float,
                         ancho: float, alto: float, gamma_t: float) -> ResultadoMartin:
    """Ec. (17)-(18) Martin et al. (1998) + peso y longitud mínima de perno."""
    smax = 3.0 * sigma_1 - sigma_2
    a = radio_equivalente(ancho, alto)
    rf = a * (0.49 + 1.25 * smax / sigma_ci)
    sexc = max(rf - a, 0.0)
    w = gamma_t * ancho * sexc * 1.0
    return ResultadoMartin(smax, a, rf, sexc, w, sexc + 1.0)
