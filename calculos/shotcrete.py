"""Cap. 3.3 - Shotcrete vía húmeda: diseño ACI (agregado global), aditivo y cuantía."""
from __future__ import annotations

import math
from dataclasses import dataclass

TMN = ["3/8", "1/2", "3/4", "1", "1 1/2", "2", "3"]
SLUMP = ["1-2", "3-4", "6-7"]

# Cuadro N°21 (ACI 211): agua (L/m3) [slump][tmn]
AGUA_SIN_AIRE = {
    "1-2": [207, 199, 190, 179, 166, 154, 130],
    "3-4": [228, 216, 205, 193, 181, 169, 145],
    "6-7": [243, 228, 216, 202, 190, 178, 160],
}
AGUA_CON_AIRE = {
    "1-2": [181, 175, 168, 160, 150, 142, 122],
    "3-4": [202, 193, 184, 175, 165, 157, 133],
    "6-7": [216, 205, 197, 184, 174, 166, 154],
}
# Cuadro N°22: aire atrapado (%)
AIRE = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.3]
# ACI 211.1: aire total recomendado con aire incorporado, exposición moderada (%)
AIRE_INCORPORADO = [6.0, 5.5, 5.0, 4.5, 4.5, 4.0, 3.5]
# Cuadro N°23: f'cr -> a/c
AC_SIN_AIRE = [(150, 0.80), (200, 0.70), (250, 0.62), (300, 0.55), (350, 0.48), (400, 0.43), (450, 0.38)]
AC_CON_AIRE = [(150, 0.71), (200, 0.61), (250, 0.53), (300, 0.46), (350, 0.40)]


def fcr_sin_datos(fc: float) -> float:
    """Cuadro N°20: sin desviación estándar."""
    if fc < 210:
        return fc + 70
    if fc <= 350:
        return fc + 84
    return fc + 98


def fcr_con_ds(fc: float, ds: float) -> float:
    """f'cr = máx(f'c + 1.34 DS, f'c + 2.33 DS)  (como lo plantea el libro)."""
    return max(fc + 1.34 * ds, fc + 2.33 * ds)


def interpolar(tabla, x):
    xs = [t[0] for t in tabla]
    if x <= xs[0]:
        return tabla[0][1]
    if x >= xs[-1]:
        return tabla[-1][1]
    for (x0, y0), (x1, y1) in zip(tabla, tabla[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@dataclass
class DisenoMezcla:
    fcr: float
    agua: float
    aire_pct: float
    a_c: float
    cemento_kg: float
    bolsas: float
    vol_pasta: float
    agregado_seco: float
    agregado_humedo: float
    aporte_agua: float
    agua_efectiva: float
    prop_agregado: float   # kg agregado / kg cemento
    agua_por_bolsa: float  # L/bolsa
    aditivo_kg: float
    aditivo_l: float


def diseno_aci(fc: float, slump: str, tmn: str, pe_cemento: float, pe_agregado: float,
               humedad: float, absorcion: float, con_aire: bool = False,
               ds: float | None = None, peso_bolsa: float = 42.5,
               aditivo_pct: float = 0.0, densidad_aditivo: float = 1.38) -> DisenoMezcla:
    """3.3.5 - 3.3.6. pe en g/cm3, humedad/absorción en %."""
    fcr = fcr_con_ds(fc, ds) if ds else fcr_sin_datos(fc)
    i = TMN.index(tmn)
    agua = (AGUA_CON_AIRE if con_aire else AGUA_SIN_AIRE)[slump][i]
    aire = (AIRE_INCORPORADO if con_aire else AIRE)[i]
    ac = interpolar(AC_CON_AIRE if con_aire else AC_SIN_AIRE, fcr)
    c = agua / ac
    v_pasta = c / (pe_cemento * 1000) + agua / 1000 + aire / 100
    ag = (1 - v_pasta) * pe_agregado * 1000
    ag_h = ag * (1 + humedad / 100)
    aporte = ag * (humedad - absorcion) / 100
    agua_ef = agua - aporte
    bolsas = c / peso_bolsa
    adit = aditivo_pct / 100 * c
    return DisenoMezcla(fcr, agua, aire, ac, c, bolsas, v_pasta, ag, ag_h, aporte, agua_ef,
                        ag / c, agua_ef / bolsas, adit, adit / densidad_aditivo)


# ---------------------------------------------------------------- cuantía
EU = 0.003
EY = 0.002
GAMMA = 0.85


def beta1(fc: float) -> float:
    return min(max(1.05 - fc / 1400, 0.65), 0.85)


def cuantia_balanceada(fc: float, fy: float) -> float:
    """Ec. (44)."""
    return GAMMA * beta1(fc) * fc / fy * EU / (EU + EY)


@dataclass
class ResultadoMalla:
    a_max: float
    a_min: float
    a_real: float
    cumple: bool
    estado: str


def cuantia_malla(fc: float, fy: float, d_cm: float, d_alambre_mm: float,
                  alambres_por_m: int, b_cm: float = 100.0) -> ResultadoMalla:
    """Ec. (45)-(46) y área real de la malla por metro."""
    amax = 0.75 * cuantia_balanceada(fc, fy) * b_cm * d_cm
    amin = 0.7 * math.sqrt(fc) / fy * b_cm * d_cm
    areal = alambres_por_m * math.pi * (d_alambre_mm / 10) ** 2 / 4
    if areal < amin:
        est = "Acero menor al mínimo"
    elif areal > amax:
        est = "Sobre-reforzado: falla frágil"
    else:
        est = "Falla dúctil (entre mínimo y máximo)"
    return ResultadoMalla(amax, amin, areal, amin <= areal <= amax, est)
