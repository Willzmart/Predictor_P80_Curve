"""Cap. 5 - Velocidad crítica de la roca y carga operante máxima."""
from __future__ import annotations

import math
from dataclasses import dataclass


def sigma_ci_schmidt(ir: float, gamma_kn: float) -> float:
    """Ec. (64) σci (MPa) desde el rebote del martillo Schmidt y γ (kN/m3)."""
    return 10 ** (0.00088 * ir * gamma_kn + 1.01)


def vp_desde_q(q: float) -> float:
    """Ec. (65) NGI (1994): Vp = 3500 + 1000 log10(Q)  [m/s]."""
    return 3500 + 1000 * math.log10(q)


def erm_hoek(gsi: float, d: float = 0.0) -> float:
    """Ec. (66) Hoek y Diederichs (2006): Erm en MPa."""
    return 100_000 * (1 - d / 2) / (1 + math.exp((75 + 25 * d - gsi) / 11))


def relacion_erm_ei(gsi: float, d: float = 0.0) -> float:
    """Ec. (67): Erm/Ei."""
    return 0.02 + (1 - d / 2) / (1 + math.exp((60 + 15 * d - gsi) / 11))


@dataclass
class ResultadoVcrit:
    sigma_ci: float  # MPa
    q: float
    vp: float        # m/s
    gsi: float
    erm: float       # MPa
    ei: float        # GPa
    vcrit: float     # mm/s


def velocidad_critica(sigma_ci: float, vp: float, ei_gpa: float) -> float:
    """Ec. (63) Forsyth (1993): Vcrit = 0.1 σci Vp / Ei  [mm/s]."""
    return 0.1 * sigma_ci * vp / ei_gpa


def vcrit_desde_campo(sigma_ci: float, rmr: float, q: float | None = None,
                      gsi: float | None = None, d: float = 0.0) -> ResultadoVcrit:
    """Flujo del ejemplo 14: Q (o e^((RMR-44)/9)), GSI = RMR - 5, Erm, Ei, Vcrit."""
    q = q if q else math.exp((rmr - 44) / 9)
    gsi = gsi if gsi is not None else rmr - 5
    vp = vp_desde_q(q)
    erm = erm_hoek(gsi, d)
    ei = erm / relacion_erm_ei(gsi, d) / 1000
    return ResultadoVcrit(sigma_ci, q, vp, gsi, erm, ei, velocidad_critica(sigma_ci, vp, ei))


# Cuadro N°29
CRITERIO_DANO = [
    (0.25, "Leve propagación de fracturas preexistentes"),
    (1.0, "Límite recomendado (sin daño nuevo)"),
    (1.4, "Se generan nuevas fracturas (límite superior)"),
    (4.0, "Fracturamiento intenso"),
]


def distancia_reducida(d: float, q_kg: float) -> float:
    """Ec. (69) DR = d / Q'^(1/3)."""
    return d / q_kg ** (1 / 3)


def vpp(k: float, alfa: float, d: float, q_kg: float) -> float:
    """Ec. (70) VPP = K · DR^α  (α negativo, como lo reporta el libro)."""
    return k * distancia_reducida(d, q_kg) ** alfa


def carga_operante_maxima(vlim: float, d: float, k: float, alfa: float) -> float:
    """Despeje de la ec. (70): Q'max = d³ (Vlim/K)^(-3/α)  [kg]."""
    return d ** 3 * (vlim / k) ** (-3 / alfa)


@dataclass
class AjusteAtenuacion:
    k: float
    alfa: float
    r2: float
    n: int


def ajustar_atenuacion(vpp_mm_s: list[float], dr: list[float]) -> AjusteAtenuacion:
    """Regresión potencial VPP = K·DR^α por mínimos cuadrados en log-log."""
    xs = [math.log(x) for x in dr]
    ys = [math.log(y) for y in vpp_mm_s]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    alfa = sxy / sxx
    lnk = my - alfa * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (lnk + alfa * x)) ** 2 for x, y in zip(xs, ys))
    return AjusteAtenuacion(math.exp(lnk), alfa, 1 - ss_res / ss_tot, n)


# Cuadro N°30 - data vibrográfica de la Rampa Marina Fabiana (ejemplo 14)
DATA_EJEMPLO_14 = [
    (13.2, 12.2, 42), (9.1, 12.2, 42), (14.6, 12.2, 32.1), (51.8, 9.2, 13), (30.9, 9.2, 16.4),
    (6.4, 6.5, 51.7), (39.2, 11.3, 17.6), (35.8, 11.3, 18), (8.5, 5.7, 28.3), (20.0, 5.7, 24.5),
    (6.4, 8.1, 32.4), (54.8, 12.1, 14.4), (22.2, 11, 21.1), (31.2, 7.6, 16.4), (98.6, 11.1, 13.5),
    (26.8, 9.4, 23.5), (30.9, 9.4, 21.7),
]  # (VPP mm/s, Q' kg, d m)
