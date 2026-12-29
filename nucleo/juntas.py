"""Familias de juntas en el diseño de la malla: avance, chimenea, pique, slot y producción.

De dónde sale cada criterio
- Contorno: Worsey (1981), precorte en roca con discontinuidades. La sobrerotura crece al bajar el ángulo entre la junta y la línea de
  taladros de 90° a 20°, y por debajo de 20° crece bruscamente. La frecuencia de juntas no mostró efecto importante, por eso aquí solo
  cuenta el ángulo. La tesis no da factores: los de `PASOS` son una propuesta por validar en campo.
- Carga del contorno: se reduce igual que el espaciamiento, para mantener los kg por m² de pared.
- Ayudas: manual de López Jimeno, cap. 18. Si las juntas están más separadas que el bloque admisible, pero más juntas que los taladros,
  quedan bloques sin taladro: lo que ayuda es cerrar la malla, no subir la carga. Por eso la carga por taladro baja con el volumen que rompe (factor al cuadrado).
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from nucleo.frente import marco

PASOS = ((20.0, 0.70), (45.0, 0.80), (60.0, 0.90))                # ángulo menor que → factor
F_MIN = 0.70
T_MIN = math.sin(math.radians(20))                                # a menos de 20° de ser paralela al frente, no deja traza útil
LADOS = {"corona": "Corona", "izq": "Hastial izquierdo", "der": "Hastial derecho"}


@dataclass
class Propuesta:
    familias: list           # por familia: ángulos con cada lado, separación de trazas, paralela al frente
    factor: dict             # lado → factor de espaciamiento y carga
    angulo: dict             # lado → (ángulo mínimo, familia)
    f_ayudas: float
    Js: float | None         # separación media de las trazas en el frente (m)
    avisos: list


@dataclass(frozen=True)
class Cierre:
    """Factores aprobados que recibe el motor de cada labor: fa cierra la malla interior y fc(nx, ny) el contorno."""
    fa: float = 1.0
    fq: float = 1.0                           # carga lineal de los taladros interiores (la fija `igualar_consumo`)
    trazas: tuple = ()                        # normales de las trazas en el plano de la sección
    pasos: tuple = PASOS

    def angulo(self, nx, ny):
        """Menor ángulo entre una junta y la pared cuya normal es (nx, ny)."""
        d = math.hypot(nx, ny) or 1.0
        return min((math.degrees(math.acos(min(1.0, abs(a * nx + b * ny) / d))) for a, b in self.trazas), default=None)

    def fc(self, nx, ny):
        return factor(self.angulo(nx, ny), self.pasos)


def cierre(fams, m, fa=1.0, pasos=PASOS, transponer=False):
    """transponer: la sección tiene los ejes cambiados (la chimenea slot dentro del tajeo)."""
    v = [marco(m).en_plano(marco(m).normal(f["dip"], f["dipdir"])) for f in fams]
    v = [(x[1], x[0]) if transponer else (x[0], x[1]) for x in v if math.hypot(*x) >= T_MIN]
    return Cierre(fa, fa * fa, tuple((float(a / math.hypot(a, b)), float(b / math.hypot(a, b))) for a, b in v), tuple(pasos))


def igualar_consumo(c, k0, k1):
    """k0, k1: kg/m³ de los taladros interiores antes y después de cerrar. Al redondear filas y columnas cada taladro no rompe exactamente
    fa² del volumen; se corrige la carga para conservar k0, sin pasar nunca de la carga original."""
    return replace(c, fq=min(1.0, c.fq * k0 / k1)) if c.fa < 1 and k0 > 0 and k1 > 0 else c


def analizar(fams, rumbo):
    o, k = [], marco(rumbo)
    for f in fams:
        n = k.normal(f["dip"], f["dipdir"])
        m = k.en_plano(n)
        t = math.hypot(*m)
        a = dict(nombre=f["nombre"], paralela=t < T_MIN, n=n, m=m, s=f.get("espaciamiento"), traza=None, corona=None, izq=None, der=None)
        if t >= T_MIN:
            inc = math.degrees(math.atan2(abs(m[0]), abs(m[1])))   # inclinación de la traza en el frente
            a.update(corona=inc, izq=90 - inc, der=90 - inc, traza=a["s"] / t if a["s"] else None)
        o.append(a)
    return o


def factor(ang, pasos=PASOS):
    return 1.0 if ang is None else next((f for u, f in pasos if ang < u), 1.0)


def proponer(fams, rumbo, S_ayudas, bloque_max):
    A, fac, ang, av = analizar(fams, rumbo), {}, {}, []
    for k in LADOS:
        v = [(a[k], a["nombre"]) for a in A if a[k] is not None]
        ang[k] = min(v) if v else (None, None)
        fac[k] = factor(ang[k][0])
    for k, n in LADOS.items():
        if ang[k][0] is not None and ang[k][0] < 20:
            av.append(f"{n}: {ang[k][1]} forma {ang[k][0]:.0f}° con el contorno. Con menos de 20° la rotura tiende a seguir la junta aunque cierres "
                      "los taladros: espera sobrerotura y revisa el sostenimiento.")
    for a in A:
        if a["paralela"]:
            av.append(f"{a['nombre']} es casi paralela al frente: puede cortar el avance del disparo o dejar tiros soplados en esa junta.")
    Js, fa = _ayudas(A, S_ayudas, bloque_max)
    return Propuesta(A, fac, ang, fa, Js, av)


def _ayudas(A, S, bloque_max):
    tr = [a["traza"] for a in A if a["traza"]]
    Js = sum(tr) / len(tr) if tr else None
    return Js, round(max(Js / S, F_MIN), 2) if Js and S and bloque_max <= Js < S else 1.0


def reparto(contorno, c):
    """Fracción del perímetro con cada factor: [(factor, fracción, ángulo mínimo)], del más exigente al menor."""
    o, T = {}, 0.0
    for a, b in zip(contorno, contorno[1:]):
        d = math.dist(a, b)
        if d < 1e-9:
            continue
        g = c.angulo((b[1] - a[1]) / d, (a[0] - b[0]) / d)
        k = factor(g, c.pasos)
        l, m = o.get(k, (0.0, 90.0))
        o[k], T = (l + d, min(m, 90.0 if g is None else g)), T + d
    return [(k, l / T, m) for k, (l, m) in sorted(o.items())]


def proponer_en(fams, m, S, bloque_max, contorno=None, paredes=(), pasos=PASOS):
    """Propuesta para una labor que no es el frente de avance.

    S: espaciamiento interior (None si lo fija el cráter); contorno: polígono con taladros de contorno; paredes: [(nombre, normal 3D)]
    que quedan en pie sin taladros de recorte."""
    A, av = analizar(fams, m), []
    c = cierre(fams, m, pasos=pasos)
    R = reparto(contorno, c) if contorno is not None else []
    p = sum(f for k, f, g in R if g < 20)
    if p > 0:
        av.append(f"En {100 * p:.0f} % del contorno hay juntas a menos de 20° de la pared: la rotura tiende a seguirlas aunque cierres los taladros. "
                  "Espera sobrerotura ahí.")
    for a in A:
        if a["paralela"]:
            av.append(f"{a['nombre']} es casi perpendicular a los taladros: puede cortar el avance o soplar los tiros en esa junta.")
        for n, w in paredes:
            g = math.degrees(math.acos(min(1.0, abs(float(np.dot(a["n"], w))) / float(np.linalg.norm(w)))))
            if g < 20:
                av.append(f"{a['nombre']} está a {g:.0f}° de {n}: puede desprenderse en placas al quedar expuesta.")
    Js, fa = _ayudas(A, S, bloque_max)
    return Propuesta(A, {k: f for k, f, _ in R}, {k: (g, None) for k, _, g in R}, fa, Js, av)


def konya_kd(fams, rumbo):
    """Kd de Konya (tabla 6.3) para la familia con más datos: buza hacia la cara libre (1.18), hacia el macizo (0.95) u otra (1.0)."""
    if not fams:
        return None
    p = max(fams, key=lambda f: f.get("n") or 0)
    c = math.cos(math.radians(p["dipdir"] - rumbo))
    return 1.0 if abs(c) < .5 or p["dip"] > 85 or p["dip"] < 10 else .95 if c > 0 else 1.18


def lilly(fams, rumbo, bloque_max):
    """(JPS, JPA) de Lilly con las familias. JPA según la familia con más datos. None si falta el dato."""
    s = [f["espaciamiento"] for f in fams if f.get("espaciamiento")]
    jps = None if not s else 10 if sum(s) / len(s) < .1 else 20 if sum(s) / len(s) <= bloque_max else 50
    if not fams:
        return jps, None
    p = max(fams, key=lambda f: f.get("n") or 0)
    c = math.cos(math.radians(p["dipdir"] - rumbo))               # +1: buza hacia el macizo; −1: hacia la labor ya abierta
    return jps, 30 if abs(c) < .5 or p["dip"] > 85 else 40 if c > 0 else 20


def trazas(contorno, A, rumbo=None):
    """Segmentos de las trazas de cada familia dentro de la sección, para dibujar. Sin espaciamiento se usan 0.6 m."""
    from shapely.geometry import LineString, Polygon
    P, o = Polygon(contorno), []
    c = np.array(P.centroid.coords[0])
    D = math.hypot(P.bounds[2] - P.bounds[0], P.bounds[3] - P.bounds[1])
    for a in A:
        L = []
        if not a["paralela"]:
            m = np.array(a["m"], float)
            m /= np.linalg.norm(m)
            d, s = np.array([-m[1], m[0]]), max(a["traza"] or .6, .1, D / 60)
            for i in range(-int(D / s) - 1, int(D / s) + 2):
                q = c + m * i * s
                x = P.intersection(LineString([q - d * D, q + d * D]))
                for g in getattr(x, "geoms", [x]):
                    if g.geom_type == "LineString" and g.length > .02:
                        L.append(list(g.coords))
        o.append((a["nombre"], L))
    return o
