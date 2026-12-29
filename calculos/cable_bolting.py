"""Cap. 8 - Sostenimiento con cable bolting."""
from __future__ import annotations

import math
from dataclasses import dataclass

# Cuadro N°35 y figura N°84. Capacidades en t.
CABLES = {
    "Liso 5/8\" 7 hilos (ASTM A416-270)": dict(fluencia=23.9, rotura=26.5, area_mm2=140, peso=1.10),
    "Doble cable (double strand)": dict(fluencia=40.0, rotura=50.0, area_mm2=280, peso=2.20),
}

# Cuadro N°38: a/c -> f'c a 28 días (MPa), rango
LECHADA_AC = [(0.3, "60-70"), (0.4, "50-60"), (0.5, "40-50"), (0.6, "30-40"), (0.7, "20-30"), (0.8, "10-20")]


def agua_por_bolsa(ac: float, bolsa: float = 42.5) -> float:
    """Ejemplos 18 y 19: litros de agua por bolsa."""
    return ac * bolsa


def resistencia_lechada(ac: float) -> str:
    for lim, txt in LECHADA_AC:
        if ac <= lim + 1e-9:
            return txt
    return "< 10"


@dataclass
class ResultadoBlock:
    block: float        # t por taladro
    cables_req: float
    cables: int
    fs_fluencia: float
    fs_rotura: float


def block_muerto(e: float, altura: float, gamma: float, fluencia: float, rotura: float,
                 cables: int | None = None, fs_min: float = 1.5) -> ResultadoBlock:
    """Ec. (98): block muerto = E²·h·γ; cables por taladro y factores de seguridad."""
    w = e ** 2 * altura * gamma
    req = w / fluencia
    n = cables or max(math.ceil(req * fs_min), 1)
    return ResultadoBlock(w, req, n, n * fluencia / w if w > 0 else math.inf, n * rotura / w if w > 0 else math.inf)


@dataclass
class ResultadoInterseccion:
    area: float
    peso: float
    lc_corona: float
    lc_hastial: float
    ht: float
    e_ec102: float


def interseccion(span: float, gamma: float, rmr: float, fluencia: float, fs: float = 1.5) -> ResultadoInterseccion:
    """Ec. (99)-(102) e intersecciones en T, Y o cruz (ejemplo 20)."""
    area = math.pi * (span / 2) ** 2 + 1
    peso = math.pi / 3 * ((span + 0.5) / 2) ** 2 * (span / 2) * gamma
    lc_c = 0.7 * span ** 0.7 + 2
    lc_h = 0.67 * span ** 0.67
    ht = (100 - rmr) / 100 * span
    e = 24 * fluencia * lc_c / (fs * math.pi / 3 * (span + 0.5) ** 2 * span * gamma)
    return ResultadoInterseccion(area, peso, lc_c, lc_h, ht, e)
