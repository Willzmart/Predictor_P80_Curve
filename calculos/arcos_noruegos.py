"""Cap. 9 - Arcos noruegos (arco ligero, tradicional y marco reticulado).

Diseño por resistencia (E.060 / ACI 318). Unidades: cm, kg/cm2, t·m.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Varillas corrugadas grado 60 en Perú: diámetro (cm), área (cm2)
VARILLAS = {
    '3/8"': (0.95, 0.71),
    '1/2"': (1.27, 1.29),
    '5/8"': (1.59, 1.99),
    '3/4"': (1.91, 2.85),
    '1"': (2.54, 5.10),
}

# Cuadro N°40: traslape tipo A (cm)
TRASLAPE_A = {'3/8"': 30, '1/2"': 32, '5/8"': 40, '3/4"': 54, '1"': 97}

ES = 2_000_000.0
PHI_FLEXION = 0.9


def beta1(fc: float) -> float:
    return min(max(1.05 - fc / 1400, 0.65), 0.85)


def peralte_efectivo(h: float, recubrimiento: float, d_estribo: float, d_varilla: float) -> float:
    return h - (recubrimiento + d_estribo + d_varilla / 2)


@dataclass
class ResultadoArco:
    b: float
    d: float
    mu: float            # t·m
    rho_req: float | None
    rho_max: float
    rho_min: float
    as_req: float | None
    as_max: float
    as_min: float
    doble: bool          # requiere acero en compresión
    as_traccion: float   # cm2 de diseño en tracción
    as_compresion: float
    a: float             # bloque de compresiones (cm)
    mn: float            # φMn (t·m)
    fs_comp: float | None  # esfuerzo en el acero de compresión
    cumple: bool


def diseno_seccion(mu_tm: float, b: float, d: float, fc: float = 210, fy: float = 4200,
                   d_prima: float = 5.0) -> ResultadoArco:
    """Ec. (100)-(116)."""
    mu = mu_tm * 1e5  # kg·cm
    b1 = beta1(fc)
    rho_max = 0.31875 * b1 * fc / fy
    rho_min = max(0.7 * math.sqrt(fc) / fy, 14 / fy)
    as_max, as_min = rho_max * b * d, rho_min * b * d
    disc = 1 - 2 * mu / (0.85 * PHI_FLEXION * fc * b * d ** 2)
    rho_req = 0.85 * fc / fy * (1 - math.sqrt(disc)) if disc >= 0 else None
    as_req = rho_req * b * d if rho_req is not None else None

    if as_req is not None and as_req <= as_max:
        as_t = max(as_req, as_min)
        a = as_t * fy / (0.85 * fc * b)
        mn = PHI_FLEXION * as_t * fy * (d - a / 2) / 1e5
        return ResultadoArco(b, d, mu_tm, rho_req, rho_max, rho_min, as_req, as_max, as_min,
                             False, as_t, as_min, a, mn, None, mn >= mu_tm - 1e-6)

    # Doblemente reforzado
    as1 = as_max
    a = as1 * fy / (0.85 * fc * b)
    mn1 = as1 * fy * (d - a / 2)
    mn2 = max(mu / PHI_FLEXION - mn1, 0.0)
    as2 = mn2 / (fy * (d - d_prima))
    c = a / b1
    fs = min(6000 * (1 - d_prima / c), fy)
    as_c = as2 * fy / fs if fs > 0 else float("inf")
    mn = PHI_FLEXION * (mn1 + mn2) / 1e5
    return ResultadoArco(b, d, mu_tm, rho_req, rho_max, rho_min, as_req, as_max, as_min,
                         True, as1 + as2, as_c, a, mn, fs, fs > 0)


def n_varillas(area: float, varilla: str) -> int:
    return max(math.ceil(area / VARILLAS[varilla][1] - 1e-9), 1)


@dataclass
class Zapata:
    ld: float
    l_doblez: float
    altura_k: float
    ancho_m: float


def zapata(db_cm: float, fc: float, fy: float = 4200, ancho_columna: float = 28) -> Zapata:
    """Ec. (95)-(99) del cap. 9 (numeración del libro)."""
    ld = max(db_cm * 0.075 * fy / math.sqrt(fc), db_cm * 0.0044 * fy)
    return Zapata(ld, 12 * db_cm, ld + db_cm, 2 * 12 * db_cm + ancho_columna)


@dataclass
class Estribos:
    zona_conf: float  # longitud (cm)
    s_conf: float     # espaciamiento máximo en zona de confinamiento
    s_central: float
    s_practico: float


def estribos(h: float, db_long_min: float, db_estribo: float) -> Estribos:
    """ACI 318-19 según el libro: zona 2h; s ≤ min(h/4, 8db, 24dbe, 30); central ≤ h/2."""
    s_conf = min(h / 4, 8 * db_long_min, 24 * db_estribo, 30)
    return Estribos(2 * h, s_conf, h / 2, min(10, s_conf))
