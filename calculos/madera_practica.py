"""Datos de práctica para cuadros y castillos de madera: empuje de hastial, vida útil, costo y woodpacks.

Todo sale de publicaciones con su límite de uso; los costos y duraciones son de una sola mina cada uno.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .cargas import k_sheorey

FUENTES = {
    "Chalhuane": "Huillca (2025), Rediseño del sostenimiento con cuadros de madera en la galería 595-NV-1495, tesis UNSAAC",
    "La Shole": "Otiniano (2024), Ventajas técnico-económicas del estado de la madera, tesis UNT",
    "IC 6691": "Gardner y Vanderburg, Square-Set System of Mining, USBM IC 6691 (1933), reimpreso por SME",
    "Wilhelm": "Wilhelm, Timber Supported System: Introduction, SME",
    "Barczak 1993": "Barczak y Gearhart (1993), Engineering Methods for the Design and Employment of Wood Cribs, 12th ICGCM",
    "RI 9168": "Barczak y Tasillo (1988), Factors Affecting Strength and Stability of Wood Cribbing, USBM RI 9168",
    "Dolinar": "Dolinar (2010), Ground and Standing Support Interaction in Tailgates, 29th ICGCM",
}


# ---------------------------------------------------------------- empuje de los hastiales
def eh_rmr(rmr):
    """Módulo de deformación (GPa): Serafim y Pereira hasta RMR 50, Bieniawski por encima."""
    return 10 ** ((rmr - 10) / 40) if rmr <= 50 else 2 * rmr - 100 if rmr > 55 else 10.0


def k_hastial(rmr, prof):
    """K = σh/σv con Sheorey, como lo usa la tesis de Chalhuane para cargar los postes."""
    return k_sheorey(eh_rmr(rmr), prof)


# ---------------------------------------------------------------- terreno y espaciamiento (MARSA, págs. 13 a 16)
PIE = 0.3048
# RMR mínimo, terreno, espaciamiento en pies, forma del cuadro
TERRENOS = [(81, "Compacto", None, "No necesita cuadros"), (61, "Fracturado", (5, 6), "Recto"), (41, "Quebrado", (3, 4), "Recto"),
            (21, "Molido", (2, 3), "Cónico, con solera si el piso es débil"),
            (0, "Panizado", None, "Cónico con solera y estructura flexible")]


def terreno(rmr):
    """(terreno, (mínimo, máximo) en m o None, forma del cuadro)."""
    _, n, e, f = next(t for t in TERRENOS if rmr >= t[0] or t[0] == 0)
    return n, tuple(x * PIE for x in e) if e else None, f


def aviso_espaciamiento(rmr, a):
    n, e, f = terreno(rmr)
    if e is None:
        return f"RMR89 {rmr:.0f}, terreno {n.lower()}. {f}." + ("" if rmr > 80 else " MARSA no da un espaciamiento para este terreno: acércalos más que en el molido.")
    fuera = "" if a <= e[1] + .005 else f" Los {a:.2f} m elegidos lo superan."
    return f"RMR89 {rmr:.0f}, terreno {n.lower()}: MARSA pone cuadros cada {e[0]:.2f} a {e[1]:.2f} m. Forma: {f[0].lower() + f[1:]}.{fuera}"


def avisos_puntal(alto_cm, d_cm, buz):
    """Reglas de MARSA para puntales de seguridad (págs. 34 a 36)."""
    o = []
    if alto_cm > 12 * d_cm:
        o.append(f"El puntal mide {alto_cm / d_cm:.0f} diámetros. MARSA admite de 10 a 12: con {alto_cm / 100:.2f} m hace falta Ø {math.ceil(alto_cm / 12 / 2.54)}\" o más.")
    if buz > 5:
        o.append(f"Adelanta la cabeza del puntal {alto_cm / 12:.0f} cm sobre la normal a la caja techo (1 pulgada por pie, de 5 a 10°).")
    return o


# ---------------------------------------------------------------- vida útil (La Shole, tabla 25), meses
VIDA = {("Con corteza", "Húmedo"): 10, ("Con corteza", "Seco"): 20, ("Sin corteza", "Húmedo"): 16, ("Sin corteza", "Seco"): 14}


def reposiciones(vida, plazo):
    """Veces que hay que cambiar el cuadro durante el plazo (meses)."""
    return max(math.ceil(plazo / vida - 1e-9) - 1, 0)


# ---------------------------------------------------------------- costo (Chalhuane, tablas 10 a 15)
TC = 294.04 / 78.83                                  # S/ por US$ implícito en la tabla 10
MANO = round((402.75 + 5.37 + 16.40) / 2.5, 1)       # S/ por cuadro: cuadrilla, herramientas y EPP a 2.5 cuadros por guardia
OTROS = 33.33                                        # S/ por cuadro: examen médico, viáticos y alimentación
ENCRIBADO, ENREJADO = 16.61, 15.45                   # US$ por encribado (uno cada dos cuadros) y por enrejado (uno por cuadro)
PUNTALES = {5: 29.0, 6: 33.0, 8: 47.0, 9: 56.0}      # S/ por puntal de 3 m


def precio_puntal(pulg):
    """S/ por puntal de 3 m: ajuste a + b·Ø² de los cuatro precios de la tesis. Sobre 9" es extrapolación."""
    return 16.6 + 0.483 * pulg ** 2


@dataclass
class Costo:
    madera: float     # US$ por cuadro
    cuadro: float     # US$ por cuadro
    metro: float      # US$ por metro de labor, con encribado y enrejado


def costo(pulg, largos, esp, puntal=None, mano=MANO, otros=OTROS, utilidad=0.10, tc=TC, encribado=ENCRIBADO, enrejado=ENREJADO):
    """largos: metros de cada pieza del cuadro. Cada pieza sale de un puntal de 3 m; si es más larga se cobra en proporción."""
    p = puntal or precio_puntal(pulg)
    m = sum(p * max(1.0, L / 3) for L in largos)
    cu = ((mano + m) * (1 + utilidad) + otros) / tc
    return Costo(m / tc, cu, (cu + encribado / 2 + enrejado) / esp)


# ---------------------------------------------------------------- castillos (woodpacks): Barczak y Gearhart (1993)
# especie: (compresión perpendicular psi, dureza lb)
_ESPECIES = {"Yellow Birch": (723, 1020), "Rock Elm": (1012, 1130), "Black Locust": (1886, 1635), "Black Maple": (997, 1010),
             "Red Maple": (686, 825), "Northern Red Oak": (987, 1145), "Pin Oak": (1179, 1290), "White Oak": (1109, 1210),
             "Yellow Poplar": (470, 490)}
PSI = 14.2233  # psi por kg/cm²


def dureza_estimada(psi):
    """Recta entre resistencia y dureza de las nueve maderas duras de la tabla 1. Es estimación, no dato del eucalipto."""
    xs, ys = zip(*_ESPECIES.values())
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in _ESPECIES.values()) / sum((x - mx) ** 2 for x in xs)
    return my + b * (psi - mx)


EUCALIPTO = 48.93 * PSI   # tabla 2 de Otiniano (dato de Rivera, 2018)
ESPECIES = {"Eucalipto (dureza estimada)": (EUCALIPTO, dureza_estimada(EUCALIPTO))} | _ESPECIES


@dataclass
class Castillo:
    A: float            # kips
    Kp: float           # kips/in
    ht: float
    pct: float
    ar: float           # relación de aspecto
    arf: float
    oh: float
    capas: int
    altura: float       # in

    def fuerza(self, mm):
        """Carga en t con un acortamiento en mm."""
        x = mm / 25.4
        return (self.A * self.oh * self.pct * (1 - math.exp(-self.ht * x)) + self.pct * self.arf * self.Kp * x) * 0.453592

    def acortamiento(self, t):
        """mm con los que toma la carga t; None si no la alcanza con 20 % de deformación, límite del modelo."""
        a, b = 0.0, 0.20 * self.altura * 25.4
        if self.fuerza(b) < t:
            return None
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if self.fuerza(m) < t else (a, m)
        return b


def castillo(altura_m, largo_cm, ancho_cm, espesor_cm, n, psi, dureza, vuelo=True):
    """n × n piezas por capa. `espesor` es la dimensión vertical de la pieza; con vuelo, sobresale medio ancho."""
    H, L, W, T = altura_m * 39.3701, largo_cm / 2.54, ancho_cm / 2.54, espesor_cm / 2.54
    con = n * n
    capas = max(round(H / T), 1)
    Ep = 4.63 * dureza - 1060 if vuelo else 4.45 * dureza - 1400
    ar = H / (L - 2 * (W / 2 if vuelo else 0) - W)
    return Castillo(psi * W * W * con / 1000, Ep * W * W / T / 1000 * con / capas, 1.62 - 0.0117 * H, 0.9 if W * n / L >= .55 else 1.0,
                    ar, 2.41 - 0.33 * ar if ar >= 4.3 else 1.0, 1.0 if vuelo else 0.9, capas, H)


ALTO_MAX = 110 * 0.0254 * 1.1                 # m: 10 % sobre lo ensayado; más arriba la correlación cae a cero y no sirve


def avisos_castillo(c):
    o = []
    if not 2.5 <= c.ar <= 5:
        o.append(f"Relación de aspecto {c.ar:.1f}: se recomienda entre 2.5 y 5. " +
                 ("Usa piezas más largas para que no pandee." if c.ar > 5 else "Gasta más madera de la necesaria."))
    if not 50 <= c.altura <= 110:
        o.append("La altura está fuera del rango ensayado (1.27 a 2.79 m): el resultado es una extrapolación.")
    return o


# ---------------------------------------------------------------- cuadros de chimenea (square-set) de MARSA
CHUTE, CAMINO, FONDO = 1.00, 1.20, 1.30     # m de luz
JUNTA = 0.10                                 # m entre poste y poste, dentro del nudo
BARRA = 3.00                                 # m, largo comercial
# Largo total que hay que cortar menos la luz (págs. 30 a 33): espigas en ambos extremos; los tirantes entran 4 cm por lado.
ESPIGA_POSTE, ESPIGA_SOMBRERO, ENTRADA_TIRANTE = 0.05, 0.16, 0.04


@dataclass
class SquareSet:
    doble: bool
    seccion: tuple          # m, ancho × fondo de la excavación
    luz_poste: float
    paso: float             # m de chimenea por cuadro
    piezas: list            # (nombre, cantidad, luz o largo nominal, largo de corte)
    barras: list            # piezas que salen de cada madera de 3 m


def barras(largos, L=BARRA):
    """Reparte los cortes en maderas de L metros, de mayor a menor."""
    o = []
    for x in sorted(largos, reverse=True):
        b = next((b for b in o if sum(b) + x <= L + 1e-9), None)
        if b is None:
            o.append([x])
        else:
            b.append(x)
    return o


def square_set(rmr, doble=False):
    """Con RMR hasta 40 el poste baja de 1.28 a 1.00 m de luz para flexionarse menos."""
    h = 1.00 if rmr <= 40 else 1.28
    p = [("Poste", 6 if doble else 4, h, h + 2 * ESPIGA_POSTE), ("Sombrero", 3 if doble else 2, FONDO, FONDO + 2 * ESPIGA_SOMBRERO),
         ("Tirante del chute", 2, CHUTE, CHUTE + 2 * ENTRADA_TIRANTE)]
    if doble:
        p.append(("Tirante del camino", 2, CAMINO, CAMINO + 2 * ENTRADA_TIRANTE))
    return SquareSet(doble, (2.80, 1.70) if doble else (1.40, 1.70), h, h + JUNTA, p, barras([c for _, n, _, c in p for _ in range(n)]))


@dataclass
class Esfuerzo:
    pieza: str
    carga: float      # kg/m
    mu: float         # kg·cm
    sigma: float
    tau: float


def verificar(s, presion, lado_cm, redondo=False):
    """Piezas como vigas simplemente apoyadas bajo la presión de las cajas (t/m²).

    Del lado seguro, cada familia toma sola toda la franja que le corresponde: las horizontales un paso completo y los postes media pared
    a cada lado."""
    w = lado_cm
    S, A = (math.pi * w ** 3 / 32, .75 * math.pi * w * w / 4) if redondo else (w ** 3 / 6, w * w / 1.5)
    casos = [("Sombrero", s.paso, FONDO), ("Tirante", s.paso, CAMINO if s.doble else CHUTE),
             ("Poste", (CHUTE + CAMINO) / 2 if s.doble else FONDO / 2, s.luz_poste)]
    o = []
    for n, franja, L in casos:
        q = presion * franja * 1000
        m = q * L * L / 8 * 100
        o.append(Esfuerzo(n, q, m, m / S, q * L / 2 / A))
    return o
