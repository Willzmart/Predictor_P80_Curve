"""Cap. 4 - Sostenimiento en zonas de altos esfuerzos (estallido de rocas)."""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81

# Cuadro N°26: intensidad del daño por energía cinética total (kJ/m2)
INTENSIDAD = [(5, "Bajo"), (10, "Moderado"), (25, "Alta"), (50, "Muy alta")]

# Cuadros N°27 y N°28: energía de diseño (kJ/m2), rango (mín, máx)
ELEMENTOS_ENERGIA = {
    "Shotcrete con malla reforzada": (6, 6),
    "Shotcrete con fibra de acero": (1, 2),
    "Perno cementado / resina 22 mm": (2, 5),
    "Perno cementado / resina 19 mm": (1, 4),
    "Perno mecánico 16 mm (2 m)": (2, 4),
    "Barra cementada 16 mm": (4, 10),
    "Cable bolt 16 mm": (2, 6),
    "Split Set": (5, 15),
    "Yielding Swellex": (8, 12),
    "Yielding Super Swellex": (18, 25),
}


def intensidad_dano(ekt_kj: float) -> str:
    for lim, txt in INTENSIDAD:
        if ekt_kj < lim:
            return txt
    return "Extremo"


def energia_deformacion(s1: float, s2: float, s3: float, e_mpa: float, nu: float) -> float:
    """Ec. (56) energía de deformación por unidad de volumen (MJ/m3 = MPa).

    Se usa la forma elástica estándar 1/(2E); el libro imprime 1/E.
    """
    return (s1 ** 2 + s2 ** 2 + s3 ** 2 - 2 * nu * (s1 * s2 + s3 * s1 + s2 * s3)) / (2 * e_mpa)


@dataclass
class ResultadoEstallido:
    r0: float       # m
    ppv: float      # m/s
    ek: float       # kJ (componente cinética)
    eg: float       # kJ (componente gravitatoria)
    ekt: float      # kJ/m²
    intensidad: str
    demanda: float  # kJ/m² (FS · Ekt)


# q según la ubicación del bloque (Gráfico N°57)
Q_UBICACION = {"Techo (corona)": 1.0, "Hastial": 0.0, "Piso": -1.0}


def estallido(ml: float, r: float, masa_kg: float, di: float, q: float,
              ci: float = 0.4, phi: float = 0.53, fs: float = 2.0, area: float = 1.0) -> ResultadoEstallido:
    """Ec. (57)-(61). area (m²): superficie que cubre la masa; la energía se compara por metro cuadrado, como la capacidad.
    En el piso la gravedad frena el bloque: si la energía cinética no alcanza para levantarlo di, la demanda es cero."""
    r0 = phi * 10 ** (0.333 * (ml + 1.5))
    ppv = ci * math.sqrt(10 ** (ml + 1.5)) / (r + r0)
    ek = 0.5 * masa_kg * ppv ** 2 / 1000
    eg = q * masa_kg * G * di / 1000
    ekt = max(ek + eg, 0.0) / area
    return ResultadoEstallido(r0, ppv, ek, eg, ekt, intensidad_dano(ekt), fs * ekt)


def capacidad_sistema(elementos: dict[str, float]) -> float:
    """Suma de energías de diseño de los elementos elegidos (kJ/m2)."""
    return sum(elementos.values())


# ================================================================ Sostenimiento dinámico basado en deformación
# Fuentes: KM22 Kaiser y Malovichko (2022, RaSiM10) · KMo22 Kaiser y Moss (2022, JRMGE 14) · CK22 Cai y Kaiser (2022, RaSiM10)
#          CK18 Cai y Kaiser (2018, Rockburst Support Reference Book, vol. 1) · MH19 Morissette y Hadjigeorgiou (2019, JRMGE 11)
# Unidades: m, s, t, kN, kJ/m². El desplazamiento es el de la cabeza del perno.

SL_INICIO = 0.51 / 1.37          # σθ/σci desde el que hay profundidad de falla (KM22)
FS_MIN = dict(d=1.5, l=1.5, e=2.25)   # KMo22: FSE = FSD²
MPDL = 0.20                      # m, máximo práctico en la cabeza del perno (CK18: 150 a 200 mm)
MPESL = 50.0                     # kJ/m², máximo práctico de un sistema nuevo (CK18, 5.3.6)
EXPO = 2.1                       # Ek ∝ d^2.1 (KM22)
ANCLA = 0.8                      # m detrás de la zona rota: con 1.5 m de falla un perno de 2.4 m ya no ancla (CK22)

LABORES = {
    "Galería, crucero, rampa o subnivel": ("Techo", "Hastial"),
    "Labor en veta angosta": ("Techo", "Hastial"),
    "Intersección": ("Techo", "Hastial"),
    "Labor junto a un tajeo (taladros largos, VCR, abanicos)": ("Techo", "Hastial"),
    "Corona de corte y relleno": ("Techo",),
    "Pared de pilar (cámaras y pilares)": ("Hastial",),
    "Chimenea o pique": ("Pared",),
}

# CK18, tabla 4-2, carga directa en la placa: carga media (kN, o kN por metro anclado) y desplazamiento último (mm)
TENDONES = {
    "Barra helicoidal 22 mm, cementada hasta la boca": dict(f=175, d=(10, 20)),
    "Barra helicoidal 22 mm, sin cementar cerca de la boca": dict(f=200, d=(15, 40)),
    "Barra roscada 19.5 mm, desadherida 1.6 m": dict(f=165, d=(60, 90)),
    "Perno de cono modificado (MCB) 17.3 mm": dict(f=115, d=(200, 200)),
    "Perno de cono 22 mm": dict(f=200, d=(200, 200)),
    "D-bolt 20 mm": dict(f=190, d=(50, 75)),
    "D-bolt 22 mm": dict(f=220, d=(50, 75)),
    "Split Set 39 mm": dict(f=25, d=(100, 200), por_m=True),
    "Split Set 46 mm": dict(f=32, d=(150, 200), por_m=True),
    "Swellex Mn12": dict(f=60, d=(100, 200), por_m=True),
    "Swellex Mn24": dict(f=100, d=(100, 200), por_m=True),
    "Cable 15.2 mm cementado": dict(f=235, d=(20, 40), cable=True),
    "Cable 15.2 mm, desadherido 4 m": dict(f=195, d=(150, 175), cable=True),
}

# CK18, tablas 4-4 y 4-5: carga de punzonamiento (kN) y energía a 100 y 200 mm de deflexión central (kJ/m²)
RETENCION = {
    "Malla electrosoldada moderada": ((10, 25), (.5, 1), (3, 5)),
    "Malla electrosoldada pesada": ((25, 40), (1, 2), (5, 8)),
    "Malla con cintas pesadas": ((25, 40), (3, 6), (10, 15)),
    "Shotcrete con malla (hasta 100 mm)": ((15, 40), (5, 10), (10, 15)),
    "Shotcrete con malla y cintas": ((40, 80), (10, 15), (15, 25)),
    "Shotcrete con malla, malla con cintas encima y placas grandes": ((80, 120), (10, 15), (15, 25)),
    "Doble capa de alta resistencia (El Teniente)": ((180, 180), (5, 7), (9, 13)),
    "Shotcrete con fibra": ((5, 10), (1, 2), (1, 3)),
}

# MH19, tablas 3 y 4: (zona, luz mín, luz máx, σ1/σci mín, máx, refuerzo, superficie, kN/m², kJ/m², umbral en mm/s)
SUDBURY = [
    ("Techo", 7, 99, .2, .4, "Barras y cables", "Malla", 300, "19", 150), ("Techo", 7, 99, .2, .4, "Barras y cables", "Shotcrete con malla", 300, "19", 725),
    ("Techo", 7, 99, .4, .5, "Barras y cables", "Shotcrete con malla", 300, "19", 350), ("Techo", 7, 99, .4, .5, "Barras, cables y MCB", "Shotcrete con malla", 380, "35", 725),
    ("Techo", 5, 7, .3, .4, "Barras", "Malla", 180, "15", 70), ("Techo", 5, 7, .3, .4, "Barras", "Shotcrete con malla", 180, "15", 170),
    ("Techo", 5, 7, .4, .6, "Barras", "Malla", 180, "15", 40), ("Techo", 5, 7, .4, .6, "Barras", "Shotcrete con malla", 180, "15", 135),
    ("Techo", 5, 7, .4, .6, "Barras y MCB", "Malla", 270, "31–36", 420), ("Techo", 5, 7, .4, .6, "Barras y MCB", "Shotcrete con malla", 270, "31–36", 725),
    ("Techo", 0, 5, .4, .6, "Barras", "Malla", 180, "15", 65),
    ("Hastial", 0, 99, .2, .4, "Split Set 35/39", "Malla, con o sin shotcrete", "96–110", "5–8", 170), ("Hastial", 0, 99, .2, .4, "Split Set 46", "Malla, con o sin shotcrete", 156, "12", 500),
    ("Hastial", 0, 99, .2, .4, "Split Set 39 y Swellex Mn12", "Malla sobre shotcrete con fibra", 168, "16", 725), ("Hastial", 0, 99, .2, .4, "Split Set 46 y MCB", "Shotcrete con malla", "230–240", "26–28", 725),
    ("Hastial", 0, 99, .4, .6, "Split Set 35/39", "Malla", "96–110", "5–8", 50), ("Hastial", 0, 99, .4, .6, "Split Set 35/39", "Shotcrete con malla", "96–110", "5–8", 100),
    ("Hastial", 0, 99, .4, .6, "Split Set 46", "Malla", 156, "12", 90), ("Hastial", 0, 99, .4, .6, "Split Set 46", "Shotcrete con malla", 156, "12", 300),
    ("Hastial", 0, 99, .4, .6, "Split Set 46 y MCB o cables", "Malla, con o sin shotcrete", "228–270", "16–28", 400),
]


def ppv_hedley(mn: float, r: float) -> float:
    """Hedley (1992), la ley con la que MH19 obtuvo sus umbrales. mm/s, magnitud de Nuttli (cerca de ML + 0.5)."""
    return 4000 * (10 ** (mn / 3) / r) ** 1.6


def sudbury(zona: str, luz: float, s1_ucs: float):
    return [q for q in SUDBURY if q[0] == zona and q[1] <= luz < q[2] and q[3] <= s1_ucs < q[4]]


def radio_equivalente(ancho: float, alto: float) -> float:
    return math.sqrt(ancho * alto / math.pi)


def esfuerzo_contorno(labor: str, sv: float, k: float, factor: float = 1.0, extraccion: float = 0.0) -> dict[str, float]:
    """σθ (MPa) por zona, elástico. Galerías: Kirsch, 3σh − σv en el techo y 3σv − σh en el hastial. `factor` multiplica por el
    efecto de un tajeo vecino. Pilar: área tributaria. Corona de corte y relleno: factor·σh. Excavación vertical: σh igual en
    todas las direcciones, 2σh."""
    sh = k * sv
    if labor.startswith("Pared de pilar"):
        return {"Hastial": factor * sv / (1 - extraccion)}
    if labor.startswith("Corona"):
        return {"Techo": factor * sh}
    if labor.startswith("Chimenea"):
        return {"Pared": 2 * sh * factor}
    return {"Techo": max(3 * sh - sv, 0.0) * factor, "Hastial": max(3 * sv - sh, 0.0) * factor}


def profundidad_falla(sl: float, a: float) -> float:
    """Extremo de la profundidad de falla por descostramiento, df = a (1.37 SL − 0.51) (KM22)."""
    return max(a * (1.37 * sl - 0.51), 0.0)


def valores_iniciales(sl: float) -> tuple[float, float]:
    """Roca ya fracturada y profundidad del estallido (m) cuando no hay datos de la mina, para secciones usuales (KM22)."""
    if sl < SL_INICIO:
        return 0.0, 0.0
    return (0.5, 1.0) if sl >= 0.8 else (0.3, 0.5)


@dataclass
class Demanda:
    d0: float        # m, deformación previa
    dd: float        # m, durante el evento
    v: float         # m/s
    ek: float        # kJ/m², del estallido por deformación
    ee: float        # kJ/m², del evento lejano
    eg: float        # kJ/m², peso que baja con el soporte (solo techo)
    prof: float      # m de roca rota que se debe atravesar
    carga: float     # kN/m², peso colgado (solo techo)

    @property
    def e(self):
        return self.ek + self.ee + self.eg

    def ruta(self, u):
        """Punto (desplazamiento, energía) al multiplicar el evento por u."""
        return self.d0 + u * self.dd, u ** EXPO * (self.ek + self.ee) + u * self.eg


def demanda(db: float, dsb: float, bf: float, tr: float, gamma: float, techo: bool, d0: float = 0.0, lados: int = 1, pgv: float = 0.0,
            d_ev: float = 0.0, fraccion: float = 0.5, prof: float | None = None) -> Demanda:
    """db: roca ya fracturada (m). dsb: profundidad del estallido (m). bf: esponjamiento lineal. tr: duración (s). pgv en m/s.
    KM22: δ = dsb·bf, v = δ/tr y Ek = ½ m v² con m = γ (db + fracción·dsb). KMo22: el evento lejano suma ½ γ (db + dsb) PGV²."""
    d = dsb * bf / lados
    v = d / tr if d > 0 else 0.0
    dd = d + d_ev
    m = gamma * (db + fraccion * dsb)
    p = max(db + dsb, prof or 0.0)
    return Demanda(d0, dd, v, .5 * m * v ** 2, .5 * gamma * (db + dsb) * pgv ** 2, m * G * dd if techo else 0.0, p, gamma * G * p if techo else 0.0)


@dataclass
class Tendon:
    nombre: str
    f: float         # kN por perno, carga media
    dmax: float      # m, en la cabeza
    n: float         # pernos por m²
    di: float = 0.0  # m de deformación que ya había al instalarlo

    @property
    def fin(self):
        return self.di + self.dmax


def tendon(nombre: str, largo: float, esp: float, prof: float, punz: float, luz: float, di: float = 0.0, reparto: float = 0.25, bajo: bool = False):
    """(Tendon o None, motivo). Exige anclaje detrás de la roca rota, que entre en la labor y que la superficie resista la carga
    de la placa; si no, ese perno no llega a disipar energía (CK18, 4.6.3). reparto: parte de la deformación que toma el perno
    dentro de la roca (KMo22 usa 25 %)."""
    t = TENDONES[nombre]
    anc = largo - 0.1 - prof
    if not t.get("cable") and largo > luz - 0.1:
        return None, f"{nombre}: de {largo:.1f} m no entra recto en {luz:.1f} m libres."
    if anc < ANCLA - 1e-9:
        return None, f"{nombre}: necesita {prof + 0.1 + ANCLA:.1f} m de largo para anclar detrás de {prof:.1f} m de roca rota."
    f = t["f"] * (anc if t.get("por_m") else 1)
    if punz < f - 1e-9:
        return None, f"{nombre}: su carga de {f:.0f} kN perfora la superficie, que resiste {punz:.0f} kN. No llega a trabajar."
    d = (t["d"][0] if bajo else sum(t["d"]) / 2) / 1000
    if t.get("por_m"):
        d = min(d, anc / 2)
    elif t["d"][0] < 200:
        d /= 1 - reparto
    return Tendon(nombre, f, min(d, MPDL), 1 / esp ** 2, di), ""


@dataclass
class Superficie:
    e: float = 0.0       # kJ/m²
    dmax: float = MPDL   # m


def superficie(nombre: str, factor: float = 0.7, bajo: bool = False) -> Superficie:
    """CK18, ec. 5-3 y 5-4: (0.5 a 0.9) · ½ (E100 + E200)."""
    _, a, b = RETENCION[nombre]
    x, y = (a[0], b[0]) if bajo else (sum(a) / 2, sum(b) / 2)
    return Superficie(factor * (x + y) / 2)


def remanente(ts: list[Tendon], s: Superficie, d: float) -> float:
    """Energía que le queda al sistema (kJ/m²) cuando la cabeza ya se movió d. Sin pernos vivos la superficie cae (KMo22, 3.2.3)."""
    vivos = [t for t in ts if d < t.fin]
    if not vivos:
        return 0.0
    return sum(t.n * t.f * (t.fin - max(d, t.di)) for t in vivos) + s.e * max(1 - (d / s.dmax) ** 2, 0.0)


def carga(ts: list[Tendon], d: float) -> float:
    """kN/m² que sostienen los pernos con la cabeza en d."""
    return sum(t.n * t.f for t in ts if t.di <= d + 1e-12 and d < t.fin)


@dataclass
class Verificacion:
    fsd: float
    fse: float
    fsl: float
    cumple: bool
    d_falla: float
    e_falla: float
    fallas: list


def verificar(D: Demanda, ts: list[Tendon], s: Superficie, fs=FS_MIN) -> Verificacion:
    """Prolonga la ruta de demanda hasta que toca la capacidad remanente. Los FS son los de ese punto (KMo22, fig. 14)."""
    ts = [t for t in ts if t.di <= D.d0 + 1e-9]              # lo que todavía no se instaló no trabaja en este evento
    fl = []
    if D.dd <= 0 and D.e <= 0:
        u, d, e, fse = math.inf, D.d0, 0.0, math.inf
    else:
        def pasa(u):
            d, e = D.ruta(u)
            c = remanente(ts, s, d)
            return c > 0 and e < c
        if not pasa(0.0):
            u = 0.0
        else:
            a, b = 0.0, 0.0
            while b < 60 and pasa(b):
                a, b = b, b + 0.01
            if b < 60:
                for _ in range(40):
                    c = (a + b) / 2
                    a, b = (c, b) if pasa(c) else (a, c)
            u = a
        d, e = D.ruta(u)
        fse = e / D.e if D.e else math.inf
    fsl = carga(ts, D.d0 + D.dd) / D.carga if D.carga else math.inf
    if u < fs["d"] - 1e-6:
        fl.append("desplazamiento")
    if fse < fs["e"] - 1e-6:
        fl.append("energía")
    if fsl < fs["l"] - 1e-6:
        fl.append("carga")
    if D.e > MPESL:
        fl.append("límite práctico")
    return Verificacion(u, fse, fsl, not fl, d, e, fl)


def convergencia_limite(D: Demanda, ts, s, fs=FS_MIN):
    """Mayor deformación previa (m) con la que el sistema todavía cumple: antes de llegar ahí hay que reforzar (KMo22, 3.3.1)."""
    from dataclasses import replace
    o = None
    for i in range(0, 201):
        x = i / 1000
        if verificar(replace(D, d0=x), [replace(t, di=0.0) for t in ts if t.di <= D.d0 + 1e-9], s, fs).cumple:
            o = x
        elif o is not None:
            break
    return o


SISTEMAS = {
    "Split Set 46 mm": [("Split Set 46 mm", 1)],
    "Barra helicoidal": [("Barra helicoidal 22 mm, sin cementar cerca de la boca", 1)],
    "Barra roscada desadherida": [("Barra roscada 19.5 mm, desadherida 1.6 m", 1)],
    "MCB": [("Perno de cono modificado (MCB) 17.3 mm", 1)],
    "Barra helicoidal y MCB alternados": [("Barra helicoidal 22 mm, sin cementar cerca de la boca", 2), ("Perno de cono modificado (MCB) 17.3 mm", 2)],
    "MCB y cable desadherido": [("Perno de cono modificado (MCB) 17.3 mm", 1), ("Cable 15.2 mm, desadherido 4 m", 2)],
    "Swellex Mn24": [("Swellex Mn24", 1)],
}


def comparar(zonas, largo: float, largo_cable: float, punz: float, sup: Superficie, reparto=.25, bajo=False, fs=FS_MIN):
    """Para cada sistema, el mayor espaciamiento (1.5 a 0.8 m) que cumple en todas las zonas. zonas: [(nombre, Demanda, luz)]."""
    o = []
    for nom, comp in SISTEMAS.items():
        r, motivo = None, ""
        for i in range(15, 7, -1):
            e, ok, peor = i / 10, True, None
            for z, D, luz in zonas:
                q = [tendon(t, largo_cable if TENDONES[t].get("cable") else largo, e * math.sqrt(k), D.prof, punz, luz, 0.0, reparto, bajo) for t, k in comp]
                falta = [m for t, m in q if t is None]
                v = verificar(D, [t for t, _ in q if t], sup, fs)
                if falta or not v.cumple:
                    ok, motivo = False, falta[0] if falta else f"{z}: no alcanza en {', '.join(v.fallas)} ni a 0.8 m."
                    break
                peor = v if peor is None or v.fsd < peor.fsd else peor
            if ok:
                r = (e, peor)
                break
        o.append(dict(sistema=nom, esp=r[0] if r else None, fsd=r[1].fsd if r else None, fse=r[1].fse if r else None, motivo="" if r else motivo,
                      pernos=sum(1 / (r[0] ** 2 * k) for _, k in comp) if r else None))
    return o
