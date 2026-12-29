"""Cap. 3.2 - Cimbras rígidas H (Biron, 1987) y cedentes Omega.

Unidades: cargas en t, longitudes en m, módulo de sección S en cm3,
área F en cm2, esfuerzos permisibles en kg/cm2 (1 kg/cm2 = 10 t/m2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Perfiles: área F (cm2), módulo de sección Sx (cm3), peso (lb/pie)
# 4H13 y 6H20: Cuadro N°12 del libro. El resto: tablas AISC (referencia).
PERFILES_H = {
    "4H13 (W4x13)": dict(F=24.3, S=88.2, peso=13),
    "6H15 (W6x15)": dict(F=28.6, S=159.3, peso=15),
    "5H16 (W5x16)": dict(F=30.4, S=139.5, peso=16),
    "5H19 (W5x19)": dict(F=35.9, S=167.2, peso=19),
    "6H20 (W6x20)": dict(F=37.5, S=216.7, peso=20),
    "8H24 (W8x24)": dict(F=45.7, S=342.5, peso=24),
    "6H25 (W6x25)": dict(F=47.4, S=273.7, peso=25),
    "8H31 (W8x31)": dict(F=58.9, S=450.6, peso=31),
}

# Esfuerzo permisible (kg/cm2) - sección 3.2.1 d)
ACEROS_CIMBRA = {
    "Resistencia 37 (fy 2400, σsf 1400)": 1400.0,
    "Resistencia 52 (fy 3600, σsf 2100)": 2100.0,
}

# Cuadro N°14: RMR -> alfa (para cimbras)
def alfa_cuadro14(rmr: float) -> float:
    if rmr > 40:
        return 0.25
    if rmr > 30:
        return 0.50
    if rmr >= 20:
        return 1.0
    return 1.5


@dataclass
class ResultadoBiron:
    qt: float          # t/m
    ay: float          # t
    m_ec32: float      # t·m, ec. (32) usada en la ec. (35)
    n_ec34: float      # t, ec. (34) = qt·r
    tabla: list        # [(ángulo°, M t·m, N t)]
    m_max_abs: float
    n_max_abs: float
    s_solo_flexion: float  # cm3 (como el libro: M/σsf)
    s_ec37: float          # cm3 (ec. 37 completa con F = 0.149 S + 9.78)


def biron(qt: float, r: float, h: float, sigma_sf_kgcm2: float) -> ResultadoBiron:
    """Ec. (27)-(37). h = h' (altura del hastial recto), r = radio del arco."""
    den = 0.666 * h ** 3 + math.pi * r * h ** 2 + 4 * r ** 2 * h + 1.57 * r ** 3
    ay = (0.78 * h + 0.666 * r) * qt * r ** 3 / den

    tabla = []
    for deg in range(0, 91, 5):
        a = math.radians(deg)
        m = 0.5 * qt * r ** 2 * math.sin(a) ** 2 - ay * (h + r * math.sin(a))
        n = -qt * r * math.cos(a) ** 2 - ay * math.sin(a)
        tabla.append((deg, m, n))

    m32 = ay * (h + 0.5 * ay / qt)
    n34 = qt * r
    sigma = sigma_sf_kgcm2 * 10.0  # t/m2
    s_flex = m32 / sigma * 1e6  # m3 -> cm3

    # Ec. (37): N/(0.149 S + 9.78)·1e4 + M/S·1e6 = sigma, S en cm3 -> cuadrática
    a_ = 0.149 * sigma
    b_ = 9.78 * sigma - n34 * 1e4 - 0.149 * m32 * 1e6
    c_ = -9.78 * m32 * 1e6
    s37 = (-b_ + math.sqrt(b_ ** 2 - 4 * a_ * c_)) / (2 * a_)

    return ResultadoBiron(qt, ay, m32, n34, tabla,
                          max(abs(t[1]) for t in tabla), max(abs(t[2]) for t in tabla),
                          s_flex, s37)


def esfuerzo_perfil(res: ResultadoBiron, F_cm2: float, S_cm3: float) -> float:
    """Ec. (35) con el área y módulo reales del perfil -> kg/cm2."""
    sigma_tm2 = res.n_ec34 / (F_cm2 * 1e-4) + res.m_ec32 / (S_cm3 * 1e-6)
    return sigma_tm2 / 10.0


def verificar_perfiles(res: ResultadoBiron, sigma_sf: float) -> list[dict]:
    filas = []
    for nombre, p in PERFILES_H.items():
        s = esfuerzo_perfil(res, p["F"], p["S"])
        filas.append(dict(perfil=nombre, peso=p["peso"], F=p["F"], S=p["S"],
                          esfuerzo=s, uso=s / sigma_sf, cumple=s <= sigma_sf,
                          cumple_libro=p["S"] >= res.s_solo_flexion))
    return sorted(filas, key=lambda f: f["peso"])


# ---------------------------------------------------------------- Omega
OMEGAS = {
    "Ω N-16.5": dict(peso=16.5, S=21, Sxx=40),
    "Ω N-21": dict(peso=21, S=27, Sxx=61),
    "Ω N-29": dict(peso=29, S=37, Sxx=94),
    "Ω N-36": dict(peso=36, S=46, Sxx=136),
}
KT = {"Material solidificado (anhidrita, concreto fluido)": 1, "Cuñas de madera": 2, "Relleno a mano": 3}
KF = {"Arenisca": 1, "Lutita arenosa": 2, "Lutita": 3, "Roca muy deformada": 4,
      "Carbón": 5, "Carbón + lutita + roca deformada": 6}


@dataclass
class ResultadoOmega:
    k: float        # convergencia final %
    k_prima: float  # hinchazón del piso %
    y: float        # cierre de los lados %
    relacion: float
    recomendacion: str


def omega(h_prof: float, m: float, kt: float, kf: float) -> ResultadoOmega:
    """Ec. (38)-(40). Se usa 0.066·H (el libro imprime 0.666, errata:
    con 0.066 se obtiene el 81.12 % de su ejemplo 7)."""
    k = -78 + 0.066 * h_prof + 4.3 * m * kt + 7.7 * math.sqrt(10 * kf)
    kp = -58 + 0.039 * h_prof + 3.7 * m * kt + 6.6 * math.sqrt(10 * kf)
    y = 3.5 + 0.23 * k
    rel = kp / k if k else float("inf")
    rec = "Ω N-36 (30 a 36 kg/m)" if rel > 0.7 else "Ω N-29 (26 a 29 kg/m)"
    return ResultadoOmega(k, kp, y, rel, rec)
