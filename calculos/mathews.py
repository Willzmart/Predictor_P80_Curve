"""Cap. 7 - Método gráfico de estabilidad de Mathews."""
from __future__ import annotations

import math
from dataclasses import dataclass


def qc(rqd: float, jn: float, jr: float, ja: float) -> float:
    """Ec. (96) Q modificado (Jw = SRF = 1)."""
    return rqd / jn * jr / ja


def factor_a(sigma_c: float, sigma_1: float) -> float:
    """Factor de esfuerzos A (Fig. 79): 0.1 si σc/σ1 ≤ 2, 1.0 si ≥ 10, lineal entre ambos."""
    if sigma_1 <= 0:
        return 1.0
    r = sigma_c / sigma_1
    if r <= 2:
        return 0.1
    if r >= 10:
        return 1.0
    return 0.1125 * r - 0.125


# Curva del factor B (Fig. 79) digitalizada: diferencia angular (°) -> B
_B_PUNTOS = [(0, 0.5), (10, 0.3), (20, 0.2), (30, 0.3), (45, 0.5), (60, 0.8), (90, 1.0)]


def factor_b(angulo: float) -> float:
    """Factor B por la diferencia angular entre la junta crítica y la pared.

    Lectura aproximada de la curva (0°→0.5, 20°→0.2, 90°→1.0); simétrica respecto a 90°.
    """
    a = abs(angulo) % 180
    if a > 90:
        a = 180 - a
    for (x0, y0), (x1, y1) in zip(_B_PUNTOS, _B_PUNTOS[1:]):
        if x0 <= a <= x1:
            return y0 + (y1 - y0) * (a - x0) / (x1 - x0)
    return 1.0


def factor_c(buz_superficie: float) -> float:
    """C = 8 - 7 cos(buzamiento de la superficie respecto a la horizontal)."""
    return 8 - 7 * math.cos(math.radians(buz_superficie))


def radio_hidraulico(a: float, b: float) -> float:
    """S = área / perímetro de una superficie rectangular a × b."""
    return a * b / (2 * (a + b))


@dataclass
class Superficie:
    nombre: str
    dim1: float
    dim2: float
    sigma_1: float   # esfuerzo inducido (MPa)
    angulo_b: float  # diferencia angular junta-superficie (°)
    buz: float       # buzamiento de la superficie (°)
    a_manual: float | None = None
    b_manual: float | None = None

    def calcular(self, qc_: float, sigma_c: float) -> dict:
        a = self.a_manual if self.a_manual is not None else factor_a(sigma_c, self.sigma_1)
        b = self.b_manual if self.b_manual is not None else factor_b(self.angulo_b)
        c = factor_c(self.buz)
        n = qc_ * a * b * c
        s = radio_hidraulico(self.dim1, self.dim2)
        return dict(superficie=self.nombre, A=a, B=b, C=c, N=n, S=s)


def tajeo_rectangular(ancho: float, largo: float, alto: float, buz_veta: float,
                      sigma_v: float, k: float, sigma_c: float, qc_: float,
                      inducidos: dict[str, float], buz_junta: float = 0.0) -> list[dict]:
    """Corona, caja techo, caja piso y laterales de un tajeo (como el ejemplo 17).

    inducidos: esfuerzo inducido σ1 (MPa) por superficie, leído de los gráficos o
    de un modelo numérico (Examine2D, RS2).
    """
    sup = [
        Superficie("Corona", ancho, largo, inducidos["Corona"], buz_junta - 0, 0),
        Superficie("Caja techo", largo, alto, inducidos["Caja techo"], 180 - buz_veta - buz_junta, buz_veta),
        Superficie("Caja piso", largo, alto, inducidos["Caja piso"], buz_veta - buz_junta, 90),
        Superficie("Laterales", alto, ancho, inducidos["Laterales"], 90 - buz_junta, 90),
    ]
    return [s.calcular(qc_, sigma_c) for s in sup]
