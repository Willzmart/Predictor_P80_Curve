"""Análisis estructural de discontinuidades (tipo Dips).

Convención: x = Este, y = Norte, z = Arriba. Planos por buzamiento (dip) y
dirección de buzamiento (dip direction). Hemisferio inferior.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- vectores
def normal_plano(dip: float, dipdir: float) -> np.ndarray:
    """Normal unitaria hacia arriba."""
    d, a = math.radians(dip), math.radians(dipdir)
    return np.array([math.sin(d) * math.sin(a), math.sin(d) * math.cos(a), math.cos(d)])


def polo(dip: float, dipdir: float) -> np.ndarray:
    """Polo (normal) apuntando hacia abajo: hemisferio inferior."""
    return -normal_plano(dip, dipdir)


def plano_desde_normal(n: np.ndarray) -> tuple[float, float]:
    n = np.asarray(n, float)
    if n[2] < 0:
        n = -n
    n = n / np.linalg.norm(n)
    dip = math.degrees(math.acos(min(max(n[2], -1), 1)))
    dipdir = math.degrees(math.atan2(n[0], n[1])) % 360
    return dip, dipdir


def rumbo_a_dipdir(rumbo: float) -> float:
    """Regla de la mano derecha: dirección de buzamiento = rumbo + 90."""
    return (rumbo + 90) % 360


def linea_a_vector(trend: float, plunge: float) -> np.ndarray:
    t, p = math.radians(trend), math.radians(plunge)
    return np.array([math.cos(p) * math.sin(t), math.cos(p) * math.cos(t), -math.sin(p)])


# ---------------------------------------------------------------- proyección
def proyectar(v: np.ndarray, red: str = "equiarea") -> tuple[float, float]:
    """Vector -> (x, y) en el estereograma unitario (hemisferio inferior)."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    if v[2] > 0:
        v = -v
    theta = math.acos(min(max(-v[2], -1), 1))  # ángulo desde la vertical hacia abajo
    r = math.sqrt(2) * math.sin(theta / 2) if red == "equiarea" else math.tan(theta / 2)
    h = math.hypot(v[0], v[1])
    if h < 1e-12:
        return 0.0, 0.0
    return r * v[0] / h, r * v[1] / h


def circulo_mayor(dip: float, dipdir: float, n: int = 90, red: str = "equiarea"):
    a, d = math.radians(dipdir), math.radians(dip)
    rumbo = np.array([math.sin(a - math.pi / 2), math.cos(a - math.pi / 2), 0.0])
    buz = np.array([math.sin(a) * math.cos(d), math.cos(a) * math.cos(d), -math.sin(d)])
    pts = [proyectar(math.cos(t) * rumbo + math.sin(t) * buz, red) for t in np.linspace(0, math.pi, n)]
    return [p[0] for p in pts], [p[1] for p in pts]


def densidad(polos: np.ndarray, red: str = "equiarea", n: int = 81, k: float = 100.0):
    """Densidad de polos con núcleo de Fisher (en % de concentración, como Dips)."""
    xs = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    # inversa de la proyección
    if red == "equiarea":
        theta = 2 * np.arcsin(np.clip(R / math.sqrt(2), 0, 1))
    else:
        theta = 2 * np.arctan(R)
    az = np.arctan2(X, Y)
    vx, vy, vz = np.sin(theta) * np.sin(az), np.sin(theta) * np.cos(az), -np.cos(theta)
    G = np.stack([vx.ravel(), vy.ravel(), vz.ravel()], axis=1)
    P = np.asarray(polos)
    dots = np.abs(G @ P.T)  # datos axiales
    w = np.exp(k * (dots - 1)).sum(axis=1)
    norm = w.max() if w.max() > 0 else 1
    Z = (w / norm * 100).reshape(X.shape)
    Z[R > (1.0 if red == "equiarea" else 1.0)] = np.nan
    return xs, xs, Z


# ---------------------------------------------------------------- familias
@dataclass
class Familia:
    nombre: str
    dip: float
    dipdir: float
    n: int
    k_fisher: float
    cono_95: float  # grados


def media_fisher(vecs: np.ndarray) -> tuple[np.ndarray, float, float]:
    v = np.array(vecs, float)
    ref = v[0]
    v = np.array([x if x @ ref >= 0 else -x for x in v])
    s = v.sum(axis=0)
    r = np.linalg.norm(s)
    n = len(v)
    m = s / r
    k = (n - 1) / (n - r) if n - r > 1e-9 else 1e4
    a95 = math.degrees(math.acos(max(min(1 - (n - r) / r * (20 ** (1 / (n - 1)) - 1), 1), -1))) if n > 1 else 0.0
    return m, k, a95


def identificar_familias(dips, dipdirs, n_familias: int, semilla: int = 1, iteraciones: int = 50):
    """k-medias axial sobre los polos. Devuelve (familias, etiqueta por dato)."""
    P = np.array([polo(d, a) for d, a in zip(dips, dipdirs)])
    n = len(P)
    n_familias = max(1, min(n_familias, n))
    rng = random.Random(semilla)
    # inicialización: punto de mayor densidad y luego los más alejados
    dots = np.abs(P @ P.T)
    centros = [P[int(np.argmax((dots > math.cos(math.radians(15))).sum(axis=1)))]]
    while len(centros) < n_familias:
        sim = np.max(np.abs(P @ np.array(centros).T), axis=1)
        centros.append(P[int(np.argmin(sim))])
    C = np.array(centros)
    etiquetas = np.zeros(n, int)
    for _ in range(iteraciones):
        nuevas = np.argmax(np.abs(P @ C.T), axis=1)
        for j in range(len(C)):
            sel = P[nuevas == j]
            if len(sel):
                C[j] = media_fisher(sel)[0]
            else:
                C[j] = P[rng.randrange(n)]
        if np.array_equal(nuevas, etiquetas):
            break
        etiquetas = nuevas
    fams = []
    for j in range(len(C)):
        sel = P[etiquetas == j]
        if not len(sel):
            continue
        m, k, a95 = media_fisher(sel)
        dip, dd = plano_desde_normal(m)
        fams.append((len(sel), Familia("", round(dip, 1), round(dd, 1), len(sel), k, a95), j))
    fams.sort(key=lambda t: -t[0])
    remap = {}
    salida = []
    for i, (_, f, j) in enumerate(fams):
        f.nombre = f"F{i + 1}"
        remap[j] = i
        salida.append(f)
    return salida, [remap[int(e)] for e in etiquetas]


def datos_ejemplo(semilla: int = 7, n: int = 90):
    """Tres familias sintéticas con dispersión de Fisher (solo para probar la app).

    Devuelve (buzamiento, dirección, persistencia m, abertura mm).
    """
    rng = np.random.default_rng(semilla)
    medias = [(70, 40, 40, 4.0, 0.5), (55, 215, 30, 6.0, 2.0), (20, 130, 20, 2.0, 0.1)]
    out = []
    for dip, dd, cnt, pers, ab in medias:
        m = normal_plano(dip, dd)
        for _ in range(cnt * n // 90):
            v = m + rng.normal(0, 0.12, 3)
            d, a = plano_desde_normal(v)
            out.append((round(d), round(a), round(float(rng.lognormal(math.log(pers), 0.35)), 1),
                        round(float(rng.lognormal(math.log(ab), 0.4)), 2)))
    return out


# ---------------------------------------------------------------- orientación vs labor
def ajuste_orientacion_rmr(dip: float, dipdir: float, rumbo_avance: float) -> tuple[str, int, str]:
    """Bieniawski (1989), túneles. rumbo_avance = dirección (azimut) en que avanza la labor."""
    if dip < 20:
        return "Regular", -5, "Buzamiento 0–20°, sin importar el rumbo"
    strike = (dipdir - 90) % 360
    ang = abs((strike - rumbo_avance + 90) % 180 - 90)  # 0 = paralelo, 90 = perpendicular
    if ang <= 30:
        if dip >= 45:
            return "Muy desfavorable", -12, f"Rumbo paralelo al eje ({ang:.0f}°), buzamiento {dip:.0f}°"
        return "Regular", -5, f"Rumbo paralelo al eje ({ang:.0f}°), buzamiento {dip:.0f}°"
    if ang >= 60:
        a_favor = math.cos(math.radians(dipdir - rumbo_avance)) > 0
        sentido = "a favor del buzamiento" if a_favor else "contra el buzamiento"
        if a_favor:
            return ("Muy favorable", 0, f"Rumbo perpendicular, avance {sentido}") if dip >= 45 else \
                ("Favorable", -2, f"Rumbo perpendicular, avance {sentido}")
        return ("Regular", -5, f"Rumbo perpendicular, avance {sentido}") if dip >= 45 else \
            ("Desfavorable", -10, f"Rumbo perpendicular, avance {sentido}")
    return "Regular", -5, f"Rumbo oblicuo al eje ({ang:.0f}°): caso intermedio"


# ---------------------------------------------------------------- condición de las juntas
def clave_persistencia(m: float) -> str:
    """Clave de la tabla RMR89 para una persistencia en metros."""
    if m < 1:
        return "< 1 m"
    if m < 3:
        return "1 – 3 m"
    if m < 10:
        return "3 – 10 m"
    if m <= 20:
        return "10 – 20 m"
    return "> 20 m"


def clave_apertura(mm: float) -> str:
    if mm <= 0:
        return "Cerrada"
    if mm < 0.1:
        return "< 0.1 mm"
    if mm <= 1:
        return "0.1 – 1 mm"
    if mm <= 5:
        return "1 – 5 mm"
    return "> 5 mm"


def phi_sugerido(abertura_mm: float, relleno: str = "Ninguno", phi_base: float = 35.0) -> tuple[float, str]:
    """Regla práctica para un primer valor de fricción (reemplazar con ensayos o Barton-Bandis).

    Juntas abiertas o con relleno blando pierden la trabazón de la rugosidad:
    el contacto pasa a ser roca-relleno y se acerca a la fricción residual.
    """
    if relleno.startswith("Blando") or abertura_mm > 5:
        return min(phi_base, 18.0), "Abierta > 5 mm o relleno blando: fricción del relleno (~15–20°)"
    if abertura_mm > 1 or relleno.startswith("Duro > 5"):
        return phi_base - 8, "Abertura 1–5 mm: contacto parcial entre paredes"
    if abertura_mm > 0.1:
        return phi_base - 4, "Abertura 0.1–1 mm: contacto casi completo"
    return phi_base, "Cerrada: contacto pleno roca-roca"


def resumen_familia(etiquetas: list, valores: list, j: int) -> float | None:
    """Mediana de una propiedad (persistencia o abertura) para la familia j."""
    v = sorted(x for e, x in zip(etiquetas, valores) if e == j and x is not None and not math.isnan(x))
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
