"""Cuadro de madera ajustado al tipo de galería (los mismos que usan las mallas de voladura).

El libro diseña un cuadro recto de ancho Lc y poste Ly (ejemplo 12). Aquí se busca el cuadro de tres piezas
más grande que cabe dentro del contorno excavado y se verifica con sus medidas reales:
  · recto: postes verticales;   · cónico: postes inclinados con el pie abierto.
Si el sombrero mide todo el ancho y los postes son verticales, el cálculo es el del libro.
`para_luz` hace lo inverso: parte de la luz libre que se necesita y da la excavación, como en la tesis de Chalhuane.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from core.sections import GALLERY_TYPES, build_section

from . import ensambles as en
from .madera import PULG, factor_flambeo

MODOS = ["Automático", "Recto (postes verticales)", "Cónico (postes inclinados)"]
ANG_MAX = 4.0      # grados: postes a 86° en Chalhuane. MARSA: 5° (7'×8') a 7° (8'×8'). INGEMMET: un diámetro por metro, cerca de 10°
CONTACTO = 0.6     # parte del poste que apoya: espiga de 12 × 16 cm en un poste de 8" (Chalhuane)
METODOS = ["El mayor de los dos", "Momento del sombrero (ejemplo 12)", "Empuje del hastial K·σv (Chalhuane)"]
APOYOS = ["Repartido (libro)", "Sobre los postes", "Al centro (mal topeado)"]
PATILLA_CAJA = 0.20  # m que el sombrero del cuadro cojo entra en la caja (criterio propio)
MORTERO = 0.05     # m, espiga del poste en la solera (MARSA: 2")
VACIO_ALTO = 0.6   # m, relleno sobre el sombrero desde el que se avisa (criterio propio)

# Esfuerzos admisibles kg/cm²: flexión, corte, compresión paralela, compresión perpendicular
LIBRO = "Libro (σ 280, τ 30)"
ADMISIBLES = {LIBRO: (280.0, 30.0, 280.0, 48.9), "E.010 grupo A": (210.0, 15.0, 145.0, 40.0),
              "E.010 grupo B": (150.0, 12.0, 110.0, 28.0), "E.010 grupo C": (100.0, 8.0, 80.0, 15.0)}
# Dixon y Hogan, citados por Otiniano: sobre 20 % de humedad la compresión baja de 500 a 250 kg/cm². IC 6691: verde ≈ mitad de seca.
ESTADOS = {"Seca": 1.0, "Húmeda o verde (> 20 %)": 0.5}


def admisibles(nombre, estado="Seca"):
    """(flexión, corte, compresión, perpendicular). La E.010 ya trae sus reducciones: el estado solo baja los del libro."""
    f = ESTADOS[estado] if nombre == LIBRO else 1.0
    return tuple(v * f for v in ADMISIBLES[nombre])


@dataclass
class Cuadro:
    d: float            # m, diámetro
    ws: float           # m, medio largo del sombrero
    wp: float           # m, medio ancho exterior en el pie de los postes
    zp: float           # m, altura a la que apoya el sombrero
    angulo: float       # grados respecto de la vertical
    luz: float          # m, entre ejes de poste bajo el sombrero
    largo_poste: float  # m
    libre_alto: float
    libre_piso: float
    libre_techo: float
    area_libre: float
    area_excavada: float
    vacio: Polygon = field(repr=False)   # entre sombrero y roca
    vacio_corona: float = 0.0
    contorno: Polygon | None = field(default=None, repr=False)
    galibo_ok: bool | None = None
    patilla: float = 0.30      # m bajo el piso
    apoyo: str = APOYOS[0]
    espiga: float = 0.04       # m que la cabeza del poste entra en el sombrero
    solera: bool = False
    cojo: int = 0              # lado sin poste: -1 izquierdo, 1 derecho; el sombrero entra en una patilla de la caja

    @property
    def tipo(self):
        return "cónico" if self.angulo > 0.5 else "recto"

    @property
    def largo_sombrero(self):
        return self.ws + self._extremo

    @property
    def _extremo(self):
        """Medio sombrero del lado sin poste: llega a la caja y entra PATILLA_CAJA."""
        return _medio_ancho(self.contorno, self.zp + self.d / 2) + PATILLA_CAJA if self.cojo else self.ws

    @property
    def n_postes(self):
        return 1 if self.cojo else 2

    @property
    def largo_solera(self):
        return 2 * self.wp

    @property
    def largos(self):
        """Piezas a cortar (m): postes con espiga y patilla (o mortero, si hay solera), sombrero y solera."""
        pie = MORTERO if self.solera else self.patilla
        return [self.largo_poste + pie + self.espiga] * self.n_postes + [self.largo_sombrero] + [self.largo_solera] * self.solera

    def medio_libre(self, z):
        return (self.libre_piso + (self.libre_techo - self.libre_piso) * z / self.zp) / 2


@dataclass
class Verificacion:
    q: float            # kg/m sobre el sombrero
    v: float            # kg, reacción vertical por poste
    n: float            # kg, axial del poste
    h: float            # kg, empuje horizontal en el pie y en el destaje
    mu: float           # kg·cm, sombrero
    mu_hastial: float   # kg·cm, empuje del hastial en el poste
    mu_poste: float     # kg·cm, el usado en el poste
    tau: float
    lam: float
    omega: float
    sigma_poste: float  # flexo-compresión, kg/cm²
    uso_poste: float
    uso_sombrero: float
    uso_corte: float
    aplastamiento: float  # kg/cm², sombrero sobre poste (perpendicular a la fibra)
    ensamble: object = None   # ensambles.Ensamble; si está, su corte también decide

    @property
    def uso_ensamble(self):
        return self.ensamble.uso_corte if self.ensamble else 0.0

    @property
    def ok(self):
        return max(self.uso_poste, self.uso_sombrero, self.uso_corte, self.uso_ensamble) <= 1 + 1e-9

    @property
    def gobierna(self):
        u = {"poste (flexión + pandeo)": self.uso_poste, "sombrero (flexión)": self.uso_sombrero, "corte en el destaje": max(self.uso_corte, self.uso_ensamble)}
        return max(u, key=u.get)


def _medio_ancho(pol, z):
    c = LineString([(-50, z), (50, z)]).intersection(pol)
    return 0.0 if c.is_empty else c.bounds[2]


def ajustar(tipo, ancho, alto, d, radio=None, techo=None, modo=MODOS[0], holgura=0.05, ang_max=ANG_MAX, galibo=(0, 0)):
    """El cuadro de mayor sección libre que cabe en la galería. None si no cabe.

    holgura: espacio para bloqueo y cuñas contra la roca. galibo: (ancho, alto) del equipo; si hay cuadros que lo dejan
    pasar, se elige entre ellos."""
    s = build_section(tipo, ancho, alto, radio, techo)
    pol, H = s.polygon, s.height
    # Se prolongan los hastiales bajo el piso para que la holgura no lo levante.
    adentro = Polygon(pol.exterior.coords).buffer(-holgura, join_style=2) if holgura > 0 else pol
    w0 = _medio_ancho(pol, 1e-6) - holgura
    t_max = 0.0 if modo == MODOS[1] else math.tan(math.radians(ang_max))
    mejor = None
    for top in np.arange(max(0.8, d + 0.5), H - holgura + 1e-9, 0.01):
        zp = top - d
        ws = min(_medio_ancho(adentro, min(top, H - holgura) - 1e-6), _medio_ancho(adentro, max(zp, holgura + 1e-6)))
        wp = min(w0, ws + zp * t_max)
        ws = min(ws, wp)
        ang = math.atan2(wp - ws, zp)
        b = d / math.cos(ang)
        lt, lp = 2 * (ws - b), 2 * (wp - b)
        if lt < 0.4:
            continue
        area = (lt + lp) / 2 * zp
        pasa = None
        if galibo[0] > 0 and galibo[1] > 0:
            pasa = bool(zp >= galibo[1] and lp + (lt - lp) * galibo[1] / zp >= galibo[0])
        clave = (bool(pasa), area)
        if mejor is None or clave > mejor[0]:
            mejor = clave, (ws, wp, zp, ang, b, lt, lp, area, pasa)
    if mejor is None:
        return None
    ws, wp, zp, ang, b, lt, lp, area, pasa = mejor[1]
    vacio = pol.intersection(box(-ancho, zp + d, ancho, H + 1))
    return Cuadro(d, ws, wp, zp, math.degrees(ang), 2 * ws - b, zp / math.cos(ang), zp, lp, lt, area, s.area, vacio,
                  H - zp - d, pol, pasa)


def verificar(c, presion, ancho, esp, sigma=280.0, tau=30.0, sigma_c=None, k_long=1.0, k_lat=0.0, metodo=METODOS[0],
              ensamble=None):
    """Carga y esfuerzos con las medidas reales del cuadro.

    presion (t/m²) actúa sobre todo el ancho excavado: el tramo sobre el sombrero lo flexiona y el de los hombros
    baja directo a los postes. k_lat: σh/σv de la roca suelta, que empuja los postes como viga simplemente apoyada.
    ensamble: tipo de unión (ensambles.TIPOS); None usa solo el corte del libro."""
    r = _esfuerzos(c.luz, c.largo_poste, c.angulo, c.d, presion, ancho, esp, sigma, tau, sigma_c, k_long, k_lat, metodo, c.apoyo)
    if ensamble:
        r.ensamble = en.revisar(ensamble, c.d * 100, r.v, tau, 0.0 if metodo == METODOS[1] else k_lat * r.q * c.largo_poste / 2, r.h)
        r.aplastamiento = r.ensamble.perp
    return r


def completar(c, apoyo=APOYOS[0], patilla=0.30, espiga=0.04, solera=False, cojo=0):
    """Agrega al cuadro ajustado cómo se apoya. En el cojo la luz llega hasta la caja."""
    c.apoyo, c.patilla, c.espiga, c.solera, c.cojo = apoyo, patilla, espiga, solera, cojo
    if cojo:
        c.luz = c.ws - c.d / math.cos(math.radians(c.angulo)) / 2 + _medio_ancho(c.contorno, c.zp + c.d / 2)
    return c


@dataclass
class Solera:
    sin: float        # t/m² bajo cada poste, sin solera
    con: float        # t/m² bajo la solera
    uso: float        # flexión entre postes con el piso empujando parejo
    perp: float       # kg/cm², poste sobre solera


def revisar_solera(c, r, sigma=280.0):
    """Solera del mismo diámetro: reparte la carga de los postes y se flexiona hacia arriba (MARSA, pág. 11)."""
    d = c.d * 100
    A, S, q = math.pi * d * d / 4, math.pi * d ** 3 / 32, 2 * r.v / c.largo_solera
    luz = 2 * c.wp - c.d / math.cos(math.radians(c.angulo))
    return Solera(r.v / A * 10, q / c.d / 1000, q * luz ** 2 / 8 * 100 / S / sigma, r.v / (CONTACTO * A))


def _esfuerzos(luz, largo, angulo, d_m, presion, ancho, esp, sigma=280.0, tau=30.0, sigma_c=None, k_long=1.0, k_lat=0.0,
               metodo=METODOS[0], apoyo=APOYOS[0]):
    d, sigma_c, th = d_m * 100, sigma_c or sigma, math.radians(angulo)
    q = presion * esp * 1000
    v = q * ancho / 2
    n, h = v / math.cos(th), v * math.tan(th)
    P = q * luz
    mu = 100 * {APOYOS[0]: P * luz / 8, APOYOS[1]: P / 2 * min(0.15, luz / 4), APOYOS[2]: P * luz / 4}[apoyo]
    mlat = k_lat * q * largo ** 2 / 8 * 100
    mp = {METODOS[0]: max(mu, mlat), METODOS[1]: mu, METODOS[2]: mlat}[metodo]
    A, S = math.pi * d ** 2 / 4, math.pi * d ** 3 / 32
    lam = k_long * largo * 100 / (d / 4)
    w = factor_flambeo(lam)
    # Si λ sale de la tabla el poste no se acepta.
    esbelto = 9.0 if lam > 229 else 0.0
    return Verificacion(q, v, n, h, mu, mlat, mp, v / (0.75 * A), lam, w, w * n / A + mp / S,
                        w * n / A / sigma_c + mp / S / sigma + esbelto, mu / S / sigma + h / A / sigma_c,
                        v / (0.75 * A) / tau, v / (CONTACTO * A))


def disenar(tipo, ancho, alto, presion, esp, radio=None, techo=None, diametros=range(6, 15), modo=MODOS[0], holgura=0.05,
            galibo=(0, 0), sigma=280.0, tau=30.0, sigma_c=None, k_long=1.0, k_lat=0.0, metodo=METODOS[0], apoyo=APOYOS[0],
            ang_max=ANG_MAX, patilla=0.30, ensamble=None, espiga=0.04, solera=False, cojo=0):
    """Menor diámetro (pulg) cuyo cuadro cabe y resiste: (pulg, cuadro, verificación, cumple). El cuadro se reajusta con cada diámetro."""
    ult = None
    for pulg in diametros:
        c = ajustar(tipo, ancho, alto, pulg * PULG / 100, radio, techo, modo, holgura, ang_max, galibo)
        if c is None:
            continue
        completar(c, apoyo, patilla, espiga, solera, cojo)
        r = verificar(c, presion, ancho, esp, sigma, tau, sigma_c, k_long, k_lat, metodo, ensamble)
        ult = pulg, c, r, r.ok
        if r.ok:
            break
    return ult


def para_luz(ancho_piso, alto, d, angulo=0.0, encribado=0.35, enrejado=0.075):
    """Cuadro que deja libre `ancho_piso` × `alto` y la excavación trapezoidal que pide: (cuadro, sección).

    encribado y enrejado: espesores de madera sobre el sombrero y detrás de los postes."""
    t, b = math.tan(math.radians(angulo)), d / math.cos(math.radians(angulo))
    wp = ancho_piso / 2 + b
    ws = wp - alto * t
    H = alto + d + encribado
    sec = dict(tipo="Trapezoidal", ancho=2 * (wp + enrejado), alto=H, radio=None, techo=2 * (ws + enrejado))
    s = build_section(sec["tipo"], sec["ancho"], H, None, sec["techo"])
    lt = 2 * (ws - b)
    c = Cuadro(d, ws, wp, alto, angulo, 2 * ws - b, alto / math.cos(math.radians(angulo)), alto, ancho_piso, lt,
               (lt + ancho_piso) / 2 * alto, s.area, s.polygon.intersection(box(-50, alto + d, 50, H + 1)), encribado, s.polygon)
    return c, sec


# ---------------------------------------------------------------- piezas para dibujar
def _poste(c, lado):
    b = c.d / math.cos(math.radians(c.angulo))
    return [(lado * x, z) for x, z in ((c.wp, 0), (c.ws, c.zp), (c.ws - b, c.zp), (c.wp - b, 0))]


def piezas(c):
    """Piezas del cuadro en coordenadas de la sección, con los nombres de mina: postes, patillas, sombrero, topes,
    encostillado detrás de los postes y encribado sobre el sombrero (largueros, travesaños y rajado)."""
    z1, dr = c.zp + c.d, 0.15
    b = c.d / math.cos(math.radians(c.angulo))
    t = math.tan(math.radians(c.angulo))
    lados = [s for s in (-1, 1) if s != c.cojo]
    i0, i1 = (c._extremo if c.cojo == s else c.ws for s in (-1, 1))
    p = dict(postes=[_poste(c, s) for s in lados], sombrero=[(-i0, c.zp), (i1, c.zp), (i1, z1), (-i0, z1)],
             solera=[(-c.wp, -c.d), (c.wp, -c.d), (c.wp, 0), (-c.wp, 0)] if c.solera else [],
             patillas=[[(s * x, z) for x, z in ((c.wp, 0), (c.wp - b, 0), (c.wp - b + c.patilla * t, -c.patilla), (c.wp + c.patilla * t, -c.patilla))]
                       for s in lados] if c.patilla > 0 and not c.solera else [],
             topes=[], costillas=[], rollizos=[], travesanos=[], dr=dr)
    fuera = lambda z: c.wp + (c.ws - c.wp) * min(z, c.zp) / c.zp

    def pieza(lista, x0, x1, z, h):
        for s in lados:
            q = Polygon([(s * u, v) for u, v in ((x0, z - h / 2), (x1, z - h / 2), (x1, z + h / 2), (x0, z + h / 2))]).intersection(c.contorno)
            q = q.difference(Polygon(_poste(c, s)))
            if q.geom_type == "Polygon" and q.area > 1e-4:
                lista.append(list(q.exterior.coords)[:-1])

    # Topes en las uniones (IC 6691: bloquear a la altura del sombrero) y uno a media altura si el poste queda lejos de la roca.
    z = c.zp + c.d / 2
    pieza(p["topes"], c.ws, _medio_ancho(c.contorno, z) + .1, z, min(.15, c.d))
    if _medio_ancho(c.contorno, c.zp / 2) - fuera(c.zp / 2) > .25:
        pieza(p["topes"], fuera(c.zp / 2), _medio_ancho(c.contorno, c.zp / 2) + .1, c.zp / 2, .15)
    # MARSA: redondos de 4" a 5" separados 3" a 4"; INGEMMET: cada 15 cm.
    for z in np.arange(.12, c.zp - .06, .205):
        g = min(_medio_ancho(c.contorno, z) - fuera(z), .075)
        if g > .02 and abs(z - c.zp / 2) > .14:
            pieza(p["costillas"], fuera(z), fuera(z) + g, z, .115)
    # Encribado: largueros, travesaño y rajado, alternados hasta la roca.
    libre = lambda x, z: c.contorno.contains(Point(x, z).buffer(dr / 2 * .98))
    xe, filas = c.ws - max(c.d / 2, dr / 2), max(int((c.vacio_corona + .01) // dr), 0)
    for i in range(filas):
        z = z1 + (i + .5) * dr
        if i % 2:
            w = min(_medio_ancho(c.contorno, z + dr / 2 - 1e-6), c.ws) - .02
            if w > .1:
                p["travesanos"].append([(-w, z - dr / 2), (w, z - dr / 2), (w, z + dr / 2), (-w, z + dr / 2)])
            continue
        if i == 0 and filas > 1:
            n = max(math.ceil(2 * xe / .6), 1)
            xs = {APOYOS[1]: [-xe, xe], APOYOS[2]: [0.0]}.get(c.apoyo) or list(np.linspace(-xe, xe, n + 1))
        else:
            n = int((c.ws - dr / 2) // dr)
            xs = [k * dr for k in range(-n, n + 1)]
        p["rollizos"] += [(float(x), z) for x in xs if libre(x, z)]
    return p


def avisos(c, r, sigma_perp=None):
    """Lo que el ingeniero debe revisar del cuadro ajustado."""
    o = []
    if c.galibo_ok is False:
        o.append("El equipo no pasa por la sección libre del cuadro.")
    if c.apoyo == APOYOS[2]:
        o.append("El encribado carga al centro del sombrero y duplica la flexión: topea sobre los postes.")
    if c.vacio_corona > VACIO_ALTO:
        o.append(f"Entre el sombrero y la corona quedan {c.vacio_corona:.2f} m ({c.vacio.area:.1f} m³ por metro de labor): hay que "
                 "encribarlos y topearlos para que el cuadro tome carga antes de que la roca se afloje.")
    if c.cojo:
        o.append("Cuadro cojo: solo sirve si la caja sin poste es competente. Ahí el sombrero entra en una patilla.")
    e = r.ensamble
    if e and e.tope > (sigma_perp or 48.9):
        o.append("La unión sin resalte no sujeta la cabeza del poste contra el empuje del hastial." if math.isinf(e.tope) else
                 f"El hastial empuja la cabeza del poste con {e.empuje / 1000:.1f} t y el resalte del sombrero se aplastaría ({e.tope:.0f} kg/cm²): "
                 "inclina más los postes, acerca los cuadros o pon un puntal entre postes bajo el sombrero.")
    if c.angulo > 0.5:
        o.append(f"Los postes inclinados {c.angulo:.0f}° empujan {r.h / 1000:.1f} t hacia afuera en el pie: necesitan patilla en roca firme.")
    if _medio_ancho(c.contorno, 1e-6) < 0.85 * c.contorno.bounds[2]:
        o.append("La galería se cierra hacia el piso y eso angosta el cuadro: conviene ensanchar el pie de los hastiales donde van los postes.")
    if sigma_perp and r.aplastamiento > sigma_perp:
        o.append(f"El sombrero puede aplastarse sobre la espiga del poste: {r.aplastamiento:.0f} > {sigma_perp:.0f} kg/cm² perpendicular a la fibra.")
    return o
