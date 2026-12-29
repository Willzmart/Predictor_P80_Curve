"""Cap. 3.4 - Cuadros de madera, puntales y Jack Pot (eucalipto)."""
from __future__ import annotations

import math
from dataclasses import dataclass

PULG = 2.54

# Cuadro N°25: factor de flambeo ω. Fila = decenas de λ, columna = unidades de λ.
# Se corrigieron erratas evidentes de la tabla impresa (1,18; l.32; 1.51->1.53;
# 51.9->5.19; 5.51->5.58; 11.45->11.48; 10.I5->10.15).
_OMEGA = [
    [1.00, 1.01, 1.01, 1.02, 1.03, 1.03, 1.04, 1.05, 1.06, 1.06],
    [1.07, 1.08, 1.09, 1.09, 1.10, 1.11, 1.12, 1.13, 1.14, 1.15],
    [1.15, 1.16, 1.17, 1.18, 1.19, 1.20, 1.21, 1.23, 1.23, 1.24],
    [1.25, 1.26, 1.27, 1.29, 1.29, 1.30, 1.32, 1.33, 1.34, 1.35],
    [1.36, 1.38, 1.39, 1.40, 1.42, 1.43, 1.44, 1.46, 1.47, 1.49],
    [1.50, 1.52, 1.53, 1.55, 1.56, 1.58, 1.60, 1.61, 1.63, 1.65],
    [1.67, 1.69, 1.70, 1.72, 1.74, 1.76, 1.79, 1.81, 1.83, 1.85],
    [1.87, 1.90, 1.92, 1.95, 1.97, 2.00, 2.03, 2.05, 2.08, 2.11],
    [2.14, 2.17, 2.21, 2.24, 2.27, 2.31, 2.34, 2.38, 2.42, 2.46],
    [2.50, 2.54, 2.58, 2.63, 2.68, 2.73, 2.78, 2.83, 2.88, 2.94],
    [3.00, 3.07, 3.14, 3.21, 3.28, 3.35, 3.43, 3.50, 3.57, 3.65],
    [3.73, 3.81, 3.89, 3.97, 4.05, 4.13, 4.21, 4.29, 4.38, 4.46],
    [4.55, 4.64, 4.73, 4.82, 4.91, 5.00, 5.09, 5.19, 5.28, 5.38],
    [5.48, 5.58, 5.67, 5.77, 5.88, 5.98, 6.08, 6.19, 6.29, 6.40],
    [6.51, 6.62, 6.73, 6.84, 6.95, 7.07, 7.18, 7.30, 7.41, 7.53],
    [7.65, 7.77, 7.90, 8.02, 8.14, 8.27, 8.39, 8.52, 8.65, 8.78],
    [8.91, 9.04, 9.18, 9.31, 9.45, 9.58, 9.72, 9.86, 10.00, 10.15],
    [10.29, 10.43, 10.58, 10.73, 10.88, 11.03, 11.18, 11.33, 11.48, 11.64],
    [11.80, 11.95, 12.11, 12.27, 12.44, 12.60, 12.76, 12.93, 13.09, 13.26],
    [13.43, 13.61, 13.78, 13.95, 14.12, 14.30, 14.48, 14.66, 14.84, 15.03],
    [15.20, 15.38, 15.57, 15.76, 15.95, 16.14, 16.33, 16.52, 16.71, 16.91],
    [17.11, 17.31, 17.51, 17.71, 17.92, 18.12, 18.33, 18.53, 18.74, 18.95],
    [19.17, 19.38, 19.60, 19.81, 20.03, 20.25, 20.47, 20.69, 20.92, 21.14],
]
OMEGA = [v for fila in _OMEGA for v in fila]  # índice = λ entero (0..229)
LAMBDA_MAX = len(OMEGA) - 1

JACK_POTS_MM = [140, 160, 175, 190, 220, 260]


def factor_flambeo(lam: float) -> float:
    """ω interpolado linealmente entre valores enteros de λ."""
    if lam >= LAMBDA_MAX:
        return OMEGA[-1]
    i = int(lam)
    return OMEGA[i] + (OMEGA[i + 1] - OMEGA[i]) * (lam - i)


# ---------------------------------------------------------------- cuadros
@dataclass
class ResultadoCuadro:
    qt_kg_m: float
    va: float          # kg
    mu: float          # kg·cm
    dc_req: float      # cm
    dc_usado: float    # cm
    tau: float         # kg/cm2 (con 75 % de área por destaje)
    corte_ok: bool
    lam: float
    omega: float
    sigma_tension: float
    sigma_compresion: float
    poste_ok: bool


def cuadro_madera(alfa: float, lc_m: float, ly_m: float, gamma_t: float, a_m: float,
                  sigma_sf: float = 280.0, tau_adm: float = 30.0, k_long: float = 1.0,
                  d_usado_cm: float | None = None) -> ResultadoCuadro:
    """Ec. (47)-(55). Si d_usado_cm es None se usa el diámetro requerido."""
    qt = alfa * lc_m * gamma_t * a_m * 1000  # kg/m
    va = qt * lc_m / 2
    mu = qt * lc_m ** 2 / 8 * 100  # kg·cm
    dc = (32 * mu / (math.pi * sigma_sf)) ** (1 / 3)
    d = d_usado_cm or dc
    area = math.pi * d ** 2 / 4
    tau = va / (0.75 * area)
    r = d / 4
    lam = k_long * ly_m * 100 / r
    w = factor_flambeo(lam)
    s = math.pi * d ** 3 / 32
    st = w * va / area + mu / s
    sc = w * va / area - mu / s
    return ResultadoCuadro(qt, va, mu, dc, d, tau, tau <= tau_adm, lam, w, st, sc,
                           max(abs(st), abs(sc)) <= sigma_sf)


def diametro_comercial(d_cm: float) -> int:
    """Pulgadas enteras por encima del diámetro requerido."""
    return math.ceil(d_cm / PULG - 1e-9)


# ---------------------------------------------------------------- puntales
@dataclass
class ResultadoPuntal:
    ht: float
    p_bloque: float    # t
    p_axial: float     # t (P cos θ)
    p_tangencial: float
    lam: float
    omega: float
    sigma: float       # kg/cm2
    fs: float
    p_max: float       # t
    inflado_mpa: float
    jack_pot: int | None


def puntal(rmr: float, espaciamiento_m: float, gamma_t: float, buzamiento_deg: float,
           altura_cm: float, d_cm: float, sigma_cm: float = 206.0, k_long: float = 1.0) -> ResultadoPuntal:
    """Block muerto: P = E²·ht·γ con ht = (100-RMR)/100·E (Unal con La = E)."""
    ht = (100 - rmr) / 100 * espaciamiento_m
    p = espaciamiento_m ** 2 * ht * gamma_t
    th = math.radians(buzamiento_deg)
    pa, pt = p * math.cos(th), p * math.sin(th)
    area = math.pi * d_cm ** 2 / 4
    lam = k_long * altura_cm / (d_cm / 4)
    w = factor_flambeo(lam)
    sigma = w * pa * 1000 / area
    pmax = sigma_cm * area / w / 1000
    inflado = pmax * 1000 / area / 10.197
    jp = next((j for j in JACK_POTS_MM if j >= d_cm * 10), None)
    return ResultadoPuntal(ht, p, pa, pt, lam, w, sigma, sigma_cm / sigma if sigma > 1e-6 else math.inf, pmax, inflado, jp)
