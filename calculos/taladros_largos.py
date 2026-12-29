"""Cap. 6 - Voladura de taladros largos (Bench and Fill) en vetas angostas."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

PULG = 0.0254


# ---------------------------------------------------------------- Slot
def avance_holmberg(phi2_m: float) -> float:
    """Ec. (71) L = 0.15 + 34.1 Ø2 - 39.4 Ø2²  (m)."""
    return 0.15 + 34.1 * phi2_m - 39.4 * phi2_m ** 2


def diametro_equivalente(phi2_m: float, n_alivios: int) -> float:
    """Ec. (72)."""
    return phi2_m * math.sqrt(n_alivios)


def consumo_especifico_ashby(rho_r: float, rmr: float, rqd: float) -> float:
    """Ec. (75) Ashby: CE = 0.56 ρr tan(5 + RMR/2) / ((115 - RQD)/3.3)^(1/3)."""
    return 0.56 * rho_r * math.tan(math.radians(5 + rmr / 2)) / ((115 - rqd) / 3.3) ** (1 / 3)


def constante_sueca(ce: float) -> float:
    """Ec. (76) c = 0.8784 CE + 0.0052."""
    return 0.8784 * ce + 0.0052


@dataclass
class Seccion:
    n: int
    burden: float     # B (m) para el cálculo de la carga
    practico: float   # B' = B - Ep (m) para marcar la malla
    abertura: float   # Ah (m) de la abertura que enfrenta


@dataclass
class ResultadoSlot:
    l_un_alivio: float
    phi3: float
    l_equivalente: float
    ep: float
    ce: float
    c: float
    q1: float           # kg/m
    taco: float
    long_carga: float
    carga_taladro: float  # kg
    secciones: list = field(default_factory=list)


def diseno_slot(phi1_m: float, phi2_m: float, n_alivios: int, l_tal: float, rho_r: float,
                rmr: float, rqd: float, rws: float, desv_m_m: float = 0.01,
                emboquille_m: float = 0.02, eficiencia: float = 0.95,
                b1: float | None = None) -> ResultadoSlot:
    """Holmberg (1982) con las modificaciones del libro (ec. 71-87).

    rws = potencia relativa en peso referida al ANFO (ANFO = 1.0, el libro usa 1.1).
    b1 permite fijar el burden de la 1ra sección (el libro redondea 1.5·Ø3 = 0.65 a 0.60).
    """
    phi3 = diametro_equivalente(phi2_m, n_alivios)
    ep = desv_m_m * l_tal + emboquille_m
    b1 = b1 if b1 else 1.5 * phi3
    ce = consumo_especifico_ashby(rho_r, rmr, rqd)
    c = constante_sueca(ce)
    q1 = 55 * phi1_m * (b1 / phi3) ** 1.5 * (b1 - phi3 / 2) * (c / 0.4) / rws
    taco = 10 * phi1_m
    lc = l_tal - taco
    secs = [Seccion(1, b1, b1 - ep, phi3)]
    if b1 <= phi3 / 2:
        raise ValueError(f"El burden de la primera sección ({b1:.2f} m) debe ser mayor que medio diámetro equivalente ({phi3 / 2:.2f} m).")
    if l_tal <= taco:
        raise ValueError("El taladro es más corto que su taco.")
    if b1 - ep <= 0.05:
        raise ValueError(f"El error de perforación ({ep:.2f} m) se come el burden de la primera sección ({b1:.2f} m). Baja la desviación, acorta el taladro o aumenta el alivio.")
    ah = math.sqrt(2) * (b1 - ep)
    for n in (2, 3, 4):
        b = 8.8e-2 * math.sqrt(ah * q1 * rws / (phi1_m * c))
        if b - ep <= 0.05:
            raise ValueError(f"El error de perforación ({ep:.2f} m) se come el burden de la sección {n} ({b:.2f} m). Baja la desviación o acorta el taladro.")
        secs.append(Seccion(n, b, b - ep, ah))
        ah = math.sqrt(2) * (ah / 2 + (b - ep))
    return ResultadoSlot(avance_holmberg(phi2_m) * eficiencia, phi3, avance_holmberg(phi3), ep,
                         ce, c, q1, taco, lc, q1 * lc, secs)


# ---------------------------------------------------------------- secuencia
# Cuadro N°32: ms por metro de taladro según RMR
def ms_por_metro(rmr: float) -> int:
    if rmr <= 20:
        return 10
    if rmr <= 40:
        return 20
    if rmr <= 60:
        return 25
    if rmr <= 80:
        return 35
    return 40


# Cuadro N°33: Exanel periodo corto (MS) y periodo largo (LP), ms
EXANEL_MS = [25, 50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200]
EXANEL_LP = [100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1800, 2400, 3000, 3800, 4600, 5500,
             6400, 7400, 8500, 9600]


def secuencia_arranque(rmr: float, l_tal: float, n_taladros: int = 5, serie: str = "LP",
                       conservador: bool = True) -> list[dict]:
    """Ejemplo 16: cada taladro sale al menos Tt = L·(ms/m) después del anterior.

    conservador=True toma el número inmediato superior; False el más cercano.
    """
    tabla = EXANEL_LP if serie == "LP" else EXANEL_MS
    tt = l_tal * ms_por_metro(rmr)
    filas, previo = [], None
    for i in range(1, n_taladros + 1):
        objetivo = tabla[0] if previo is None else previo + tt
        if conservador or previo is None:
            idx = next((j for j, t in enumerate(tabla) if t >= objetivo), len(tabla) - 1)
        else:
            idx = min(range(len(tabla)), key=lambda j: abs(tabla[j] - objetivo))
        filas.append(dict(taladro=i, objetivo_ms=objetivo, numero=idx + 1, retardo_ms=tabla[idx]))
        previo = tabla[idx]
    return filas


# ---------------------------------------------------------------- burden
def burden_konya(di_pulg: float, rho_e: float, rho_r: float) -> float:
    """Ec. (88): B (pies) = 3.15 di (ρe/ρr)^0.33 -> devuelve metros."""
    return 3.15 * di_pulg * (rho_e / rho_r) ** 0.33 * 0.3048


def burden_pearse(kv: float, d_mm: float, pd: float, rt: float) -> float:
    """Ec. (92): B = Kv·10⁻³·D·(PD/RT)^0.5  (m)."""
    return kv * 1e-3 * d_mm * math.sqrt(pd / rt)


def burden_langefors(d_mm: float, rho_e: float, prp: float, c: float, f: float, s_b: float,
                     iter_c: bool = True) -> tuple[float, float]:
    """Ec. (93) con c' corregido para subterráneo. Devuelve (B, c')."""
    b = d_mm / 33 * math.sqrt(rho_e * prp / ((c + 0.75) * f * s_b))
    cp = c + 0.75
    if iter_c and b < 1.4:
        for _ in range(20):
            cp = 0.07 / b + c
            b = d_mm / 33 * math.sqrt(rho_e * prp / (cp * f * s_b))
    return b, cp


# ---------------------------------------------------------------- Kuz-Ram
def factor_roca_a(ce: float) -> float:
    """Ec. (95). Bajo 0.1 kg/m³ el polinomio cae a cero y pierde sentido: se corta ahí."""
    ce = max(ce, 0.1)
    return 96.667 * ce ** 3 - 138.5 * ce ** 2 + 75.883 * ce - 4.41


def kuz_ram(a: float, kt: float, qe: float, rws_pct: float, exponente_libro: bool = False) -> float:
    """Ec. (94) tamaño medio X (cm). Kuznetsov usa (V/Q)^0.8 = Kt^(-0.8): con más explosivo, fragmentos más chicos.
    El libro imprime Kt^(+0.8); exponente_libro=True reproduce su ejemplo."""
    return a * kt ** (0.8 if exponente_libro else -0.8) * qe ** (1 / 6) * (115 / rws_pct) ** (19 / 30)


# ---------------------------------------------------------------- LCOU
@dataclass
class ResultadoLCOU:
    cartuchos: int | None
    lcou_libre: float   # m
    lcou: float         # m (confinado)
    tramos: int
    carga_taladro: float  # kg
    q_lineal: float       # kg/m


def lcou_cartuchos(qmax: float, peso_cart: float, long_cart_m: float, l_tal: float, taco: float,
                   deck: float = 0.30, confinamiento: float = 0.20) -> ResultadoLCOU:
    n = max(int(qmax / peso_cart), 1)
    libre = n * long_cart_m
    lc = libre * (1 - confinamiento)
    tramos = max(int((l_tal - taco + deck) // (lc + deck)), 1)
    return ResultadoLCOU(n, libre, lc, tramos, tramos * n * peso_cart, n * peso_cart / lc)


def lcou_anfo(qmax: float, d_tubo_cm: float, l_tal: float, taco: float, rho: float = 0.8,
              deck: float = 0.30, confinamiento: float = 0.20) -> ResultadoLCOU:
    libre = qmax * 1000 / (rho * math.pi * d_tubo_cm ** 2 / 4) / 100
    lc = libre * (1 - confinamiento)
    tramos = max(int((l_tal - taco + deck) // (lc + deck)), 1)
    return ResultadoLCOU(None, libre, lc, tramos, tramos * qmax, qmax / lc)
