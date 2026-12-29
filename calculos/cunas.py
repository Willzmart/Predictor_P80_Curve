"""Equilibrio de cuñas de roca con agua y esfuerzos in situ. Lo usan «Diseño de la labor» y «Tajeo y labores (3D)».

Fuerzas activas: peso y empuje del agua, normal a cada cara. El modo sale de ellas (Goodman y Shi). El sostenimiento es pasivo, como en
Unwedge: FS = (fricción + sostenimiento en la dirección del movimiento) / fuerza activa en esa dirección.

Esfuerzos in situ: solución elástica de un hueco elíptico con las medidas de la excavación, en deformación plana (Muskhelishvili). Se
promedia la presión normal efectiva sobre cada cara (la tracción cuenta como cero) y se reduce por la relajación que sufre la junta
antes de deslizar (Bray; Crawford, 1982; Sofianos y otros, 1999; Nomikos y otros, 2002). El confinamiento nunca baja el FS que daría la
gravedad sola. Un tajeo vecino entra como otro esfuerzo lejano (Hueco.S) y solo puede quitar confinamiento.

Cohesión: c por el área de cada cara que queda detrás de la zona dañada por la voladura; solo en las caras en contacto y, si la cuña cae
libre, su parte cortante. Sacudida: fuerza W·a en la dirección más desfavorable. Para un pulso (voladura o evento de la mina) a = v²/(2·d·g):
la resistencia que sobra tiene que frenar la cuña, lanzada a la velocidad de la roca, dentro del desplazamiento que tolera el
sostenimiento. En la sacudida no se cuenta el confinamiento.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

GRAV = np.array([0.0, 0.0, -1.0])
T_MPA = 1000 / 9.81          # t/m² en 1 MPa
AGUA = ["Seca", "Drena hacia la excavación", "Sin drenaje", "Presión medida"]
CONFINA = ["Contarlos en hastiales; techo con peso muerto", "Contarlos en todas las superficies", "No contarlos, solo mostrarlos"]
_n = 5
_BAR = np.array([(i + 1 / 3 + q, j + 1 / 3 + q, 0) for i in range(_n) for j in range(_n - i) for q in ((0, 1 / 3) if i + j < _n - 1 else (0,))]) / _n
_BAR[:, 2] = 1 - _BAR[:, 0] - _BAR[:, 1]                       # centros de 25 triángulos iguales


@dataclass(frozen=True)
class Ambiente:
    """Agua y esfuerzos del macizo. sv = 0 deja fuera los esfuerzos."""
    agua: str = AGUA[0]
    hw: float = 0.0          # m de agua sobre la corona
    p_kpa: float = 0.0       # presión media medida
    sv: float = 0.0          # MPa
    k: float = 1.0
    nu: float = 0.25
    kn_ks: float = 10.0      # rigidez normal / de corte de las juntas
    confina: str = CONFINA[0]
    prof_c: float = 0.0      # m desde la pared donde la voladura rompe la cohesión
    sacudidas: tuple = ()    # ((nombre, a en g), ...)
    fs_din: float = 1.1      # FS que se pide con la sacudida


@dataclass(frozen=True)
class Hueco:
    """Sección de la excavación: centro, eje a, eje b, eje largo y semiejes de la elipse."""
    o: tuple
    a: tuple
    b: tuple
    ra: float
    rb: float
    zt: float = 0.0          # cota de la corona, desde donde se mide la columna de agua
    S: tuple | None = None   # esfuerzos lejanos 3 × 3 (MPa) si no son los vírgenes, p. ej. junto a un tajeo


# ================================================================ esfuerzos
def elipse(x, y, ra, rb, sx, sy, txy=0.0):
    """σx, σy, τxy alrededor de un hueco elíptico libre de carga, con esos esfuerzos lejanos (compresión positiva)."""
    z = np.asarray(x, float) + 1j * np.asarray(y, float)
    R, m = (ra + rb) / 2, (ra - rb) / (ra + rb)
    w = z / R
    r = np.sqrt(w * w - 4 * m + 0j)
    t = np.where(np.abs(w + r) >= np.abs(w - r), w + r, w - r) / 2
    t = np.where(np.abs(t) < 1, t / np.maximum(np.abs(t), 1e-12), t)       # un punto dentro del hueco se lleva al borde
    z = R * (t + m / t)
    S1 = S2 = 0
    c, d = (sx + sy) / 2, math.hypot((sx - sy) / 2, txy)
    al = math.atan2(txy, (sx - sy) / 2) / 2 if d > 0 else 0.0
    for p, q in ((c + d, al), (c - d, al + math.pi / 2)):
        e = np.exp(2j * q)
        k, g = 2 * e - m, 1 - m * e + m * m
        z1, z2 = R * (1 - m / t**2), 2 * R * m / t**3
        f1, f2 = p * R / 4 * (1 - k / t**2), p * R / 2 * k / t**3
        D = t**3 - m * t
        ps = -p * R / 2 * (np.conj(e) + (2 * g * t * D - (g * t * t - e) * (3 * t * t - m)) / D**2)
        S1 = S1 + 4 * (f1 / z1).real
        S2 = S2 + 2 * (np.conj(z) * (f2 * z1 - f1 * z2) / z1**2 + ps) / z1
    return (S1 - S2.real) / 2, (S1 + S2.real) / 2, S2.imag / 2


def virgen(sv, k):
    """El horizontal vale k·σv en todas las direcciones."""
    return np.diag([k * sv, k * sv, sv])


def _plano(X, h: Hueco, S, nu):
    a, b = np.array(h.a), np.array(h.b)
    c = np.cross(a, b)
    g = lambda u, v: float(u @ S @ v)
    d = np.asarray(X) - np.array(h.o)
    sa, sb, t = elipse(d @ a, d @ b, h.ra, h.rb, g(a, a), g(b, b), g(a, b))
    return a, b, c, sa, sb, g(c, c) + nu * (sa + sb - g(a, a) - g(b, b)), t, g(a, c), g(b, c)


def sigma_n(X, n, h: Hueco, sv, k, nu):
    """Esfuerzo normal (MPa) sobre planos de normal n en los puntos X."""
    a, b, c, sa, sb, sc, t, ac, bc = _plano(X, h, virgen(sv, k) if h.S is None else np.array(h.S), nu)
    na, nb, nc = n @ a, n @ b, n @ c
    return sa * na**2 + sb * nb**2 + sc * nc**2 + 2 * (t * na * nb + ac * na * nc + bc * nb * nc)


def campo(X, h: Hueco, S, nu=0.25):
    """Esfuerzos 3 × 3 (MPa) en el punto X junto al hueco h, con S lejos de él."""
    a, b, c, sa, sb, sc, t, ac, bc = _plano(np.asarray(X, float), h, S, nu)
    B = np.array([a, b, c])
    return B.T @ np.array([[sa, t, ac], [t, sb, bc], [ac, bc, sc]], float) @ B


# ================================================================ agua
def presion_agua(dist, z, h: Hueco, e: Ambiente):
    """Presión (MPa) en puntos a `dist` metros dentro de la roca y cota z."""
    dist = np.asarray(dist, float)
    if e.agua == AGUA[3]:
        return np.full(dist.shape, e.p_kpa / 1000)
    if e.agua == AGUA[0] or e.hw <= 0:
        return np.zeros(dist.shape)
    H = np.maximum(e.hw + h.zt - np.asarray(z, float), 0.0)
    if e.agua == AGUA[2]:
        return H * 9.81e-3
    a = (h.ra + h.rb) / 2                                      # flujo radial hacia el hueco (Goodman y otros, 1965): cero en la pared
    f = np.log1p(np.maximum(dist, 0) / a) / np.log(np.maximum(2 * H / a, math.e))
    return H * np.minimum(f, 1.0) * 9.81e-3


# ================================================================ equilibrio
def modos(ne, A):
    """[(nombre, dirección, caras en contacto)] de los movimientos posibles con la fuerza activa A."""
    g = float(np.linalg.norm(A))
    if g < 1e-9:
        return []
    r = A / g
    d = [float(r @ n) for n in ne]
    if all(x < 1e-9 for x in d):
        return [("Caída libre" if r[2] < -.9 else "Expulsión", r, ())]
    o, I = [], range(len(ne))
    for i in I:
        s = r - d[i] * ne[i]
        if d[i] > 0 and np.linalg.norm(s) > 1e-9:
            s = s / np.linalg.norm(s)
            if all(float(s @ ne[j]) < 1e-9 for j in I if j != i):
                o.append((f"Deslizamiento en J{i + 1}", s, (i,)))
    for i, j in combinations(I, 2):
        s = np.cross(ne[i], ne[j])
        if np.linalg.norm(s) < 1e-9:
            continue
        s = s / np.linalg.norm(s) * (1 if s @ r >= 0 else -1)
        if any(float(s @ ne[q]) > 1e-9 for q in I if q not in (i, j)):
            continue
        N = _normales(ne, A, s, (i, j))
        if min(N) >= -1e-9:
            o.append((f"Deslizamiento en J{i + 1}–J{j + 1}", s, (i, j)))
    return o


def _normales(ne, F, s, c):
    if len(c) == 1:
        return [float(F @ ne[c[0]])]
    a, b = ne[c[0]], ne[c[1]]
    d, x, y = float(a @ b), float(F @ a), float(F @ b)
    q = max(1 - d * d, 1e-12)
    return [(x - d * y) / q, (y - d * x) / q]


def relajacion(a, phi, kn_ks):
    """Parte de la presión normal que conserva la junta al empezar a deslizar (Bray). a: ángulo entre la cara y el movimiento."""
    c, s, cf, sf = math.cos(a), math.sin(a), math.cos(phi), math.sin(phi)
    d = (c * cf + kn_ks * s * sf) * c
    return min(max(cf * (c * c + kn_ks * s * s) / d, 0.0), 1.0) if d > 1e-12 else 0.0


def factor(ne, area, phis, W, U=None, P=None, sn=None, kn_ks=10.0, coh=None, M=None):
    """(modo, FS sin confinamiento, FS con él). Fuerzas en t; sn: presión normal efectiva media de cada cara, en t/m², o una
    lista de ellas. U: empuje del agua. P: fuerza del sostenimiento sobre la cuña. coh: cohesión por área de cada cara, en t.
    M: los modos de W + U, si ya se conocen."""
    A = W + (0 if U is None else U)
    P = np.zeros(3) if P is None else P
    M = modos(ne, A) if M is None else M
    if not M:
        return "Estable (sin fuerza neta)" if np.linalg.norm(A) < 1e-9 else "Estable (sin modo cinemático)", math.inf, math.inf
    tf = [math.tan(math.radians(p)) for p in phis]
    mejor = None
    for nom, s, c in M:
        T = float(A @ s)
        if T <= 1e-12:
            x = y = math.inf
        else:
            ap = -float(P @ s)
            C = 0.0 if coh is None else sum(coh[i] for i in c) if c else sum(q * math.sqrt(max(1 - float(n @ s) ** 2, 0)) for q, n in zip(coh, ne))
            R = lambda F: C + (sum(max(float(N), 0) * tf[i] for N, i in zip(_normales(ne, F, s, c), c)) if c else 0.0)
            x = max((ap + R(A + P)) / T, R(A) / T, -float(P @ A) / float(A @ A))
            y = x
            if sn is not None:
                y = math.inf
                for e in sn if isinstance(sn[0], (list, tuple)) else [sn]:                 # varios estados de esfuerzo: el peor
                    J = Q = 0.0
                    for i, n in enumerate(ne):
                        th = math.asin(min(abs(float(n @ s)), 1.0))
                        N = e[i] * area[i] * relajacion(th, math.radians(phis[i]), kn_ks)
                        J += N * tf[i] * math.cos(th)
                        Q -= N * float(n @ s)
                    y = min(y, max(x, (ap + J + C) / (T + Q) if T + Q > 1e-12 else math.inf))
        if mejor is None or x < mejor[1]:
            mejor = (nom, x, y)
    return mejor


def cargar(k, w, h, e: Ambiente):
    """Deja en la cuña k (vértices k.P, ápice k.ap, normales k.ne, peso k.peso) sus áreas, el empuje del agua y la presión sobre cada cara.
    h: uno o varios Hueco; con varios se toma la menor presión, porque cada uno supone la excavación infinita en su eje largo. Los que traen
    esfuerzos propios (S) son otros estados posibles y decide el de menor FS."""
    hs = h if isinstance(h, (list, tuple)) else [h]
    pr, ot = [q for q in hs if q.S is None] or hs[:1], [q for q in hs if q.S is not None]
    k.w, k.kn_ks, k.caras, k.u, k.sn, k.U = np.asarray(w, float), e.kn_ks, [], [], None, np.zeros(3)
    k.coh, cs = None, getattr(k, "cs", None)                       # cs: kPa de cada plano
    sn, so = [], [[] for _ in ot]
    for (i, j), n in zip(((0, 2), (0, 1), (1, 2)), k.ne):          # el plano q pasa por las trazas del vértice q
        V = np.array([k.P[i], k.P[j], k.ap])
        a = float(np.linalg.norm(np.cross(V[1] - V[0], V[2] - V[0]))) / 2
        X = _BAR @ V
        u = presion_agua((X - k.P[0]) @ k.w, X[:, 2], hs[0], e)
        k.caras.append(a)
        if cs and any(cs):
            q = cs[len(k.caras) - 1] / 9.81 * a * float(((X - k.P[0]) @ k.w > e.prof_c).mean())
            k.coh = (k.coh or []) + [q]
        k.u.append(float(u.mean()))
        k.U = k.U - n * float(u.mean()) * a * T_MPA
        if e.sv > 0:
            pn = lambda q: float(np.maximum(sigma_n(X, n, q, e.sv, e.k, e.nu) - u, 0).mean()) * T_MPA
            sn.append(min(pn(q) for q in pr))
            for o, q in zip(so, ot):
                o.append(pn(q))
    if e.sv > 0:
        k.sn = [sn] + so
    k.A = k.peso * GRAV + k.U
    k.empuje = float(np.linalg.norm(k.A))                          # t que empujan la cuña: peso y agua
    k.cuelga = max(-float(k.A @ k.w), 0.0) if k.w[2] > .95 else 0.0  # t que cuelgan de un techo
    k.modos = {}
    k.din, k.esc, k.dirs = max(e.sacudidas, key=lambda q: q[1], default=None), 1.0, []
    if k.din:
        for r in (-k.w, GRAV, *(q[1] for q in modos(k.ne, k.A))):
            if all(float(r @ q) < .999 for q in k.dirs):
                k.dirs.append(r)
    k.cuenta = 2 if e.confina == CONFINA[1] else 1 if e.confina == CONFINA[0] and k.w[2] <= .95 else 0
    return k


def _fs(k, f, i=None):
    """i: número de la dirección de la sacudida; None es el caso estático."""
    E = None if i is None else k.peso * k.din[1] * k.dirs[i]
    A = k.A if E is None else k.A + E
    if i not in k.modos:
        k.modos[i] = modos(k.ne, A)
    m, x, y = factor(k.ne, k.caras, k.phis, k.peso * GRAV, k.U if E is None else k.U + E, f * k.w, k.sn if E is None else None, k.kn_ks, k.coh, k.modos[i])
    cu = max(-float(A @ k.w), 0.0) if k.w[2] > .95 else 0.0
    if cu > 1e-9 and f > 0:                                        # el techo carga todo lo que cuelga, menos la cohesión
        c = sum(q * math.sqrt(max(1 - float(n @ k.w) ** 2, 0)) for q, n in zip(k.coh, k.ne)) if k.coh else 0.0
        x = min(x, (f + c) / cu)
    elif cu > 1e-9 and m == "Expulsión" and not k.coh:
        x = 0.0
    if E is not None:
        return m, x
    return m, max(x, y) if k.cuenta == 2 or k.cuenta and m.startswith("Desliza") else x      # lo que cuelga se sostiene por su peso


def estatico(k, f=0.0):
    """(modo, FS) con una fuerza f (t) hacia la roca. En el techo el sostenimiento carga todo lo que cuelga, salvo que se cuente el confinamiento."""
    return _fs(k, f)


def sacudida(k, f=0.0):
    """FS con la fuerza W·a en la dirección que más daña: hacia la excavación, hacia abajo o por donde deslizaría."""
    if not k.din:
        return math.inf
    return min(_fs(k, f, i)[1] for i in range(len(k.dirs)))


def fs(k, f=0.0):
    """(modo, FS que decide): el estático o, si manda la sacudida, el suyo llevado a la escala del estático (k.esc = FS pedido / FS pedido con sacudida)."""
    m, x = _fs(k, f)
    return m, min(x, sacudida(k, f) * k.esc) if k.din else x


def casos(k):
    """FS sin sostenimiento: seco, con agua y con agua y esfuerzos."""
    a = factor(k.ne, k.caras, k.phis, k.peso * GRAV, coh=k.coh)[1]
    _, b, c = factor(k.ne, k.caras, k.phis, k.peso * GRAV, k.U, None, k.sn, k.kn_ks, k.coh)
    return a, b, c


def fuerza(k, req):
    """Fuerza mínima (t) para llegar al FS pedido; None si no se logra empujando contra la superficie."""
    if fs(k)[1] >= req:
        return 0.0
    ok = lambda f: fs(k, f)[1] >= req - 1e-9
    tope = 40 * max(k.empuje, 1e-3) * (1 + (k.din[1] if k.din else 0))
    a, b = 0.0, max(k.empuje * .05, 1e-3)
    while not ok(b):
        a, b = b, b * 1.5
        if b > tope:
            return None
    for _ in range(22):
        m = (a + b) / 2
        a, b = (a, m) if ok(m) else (m, b)
    return b


# ================================================================ sacudidas
G_ = 9.81
PROF_PGA = ((6, 1.0), (15, .9), (30, .8), (math.inf, .7))          # Hashash y otros (2001), tabla 4: parte de la PGA de superficie que llega


def vpp(H, D, W, b=1.6):
    """mm/s. H = 1725 es el valor por defecto de la ISEE que usan Yugo y Shin (2015); midieron de 1357 a 2429 en su mina."""
    return H * (D / math.sqrt(W)) ** -b


def a_pulso(v_mms, d_mm):
    """Aceleración (g) con la que hay que frenar una cuña lanzada a v dentro de d."""
    return (v_mms / 1000) ** 2 / (2 * d_mm / 1000 * G_)


def pga_prof(pga, prof):
    return pga * next(f for z, f in PROF_PGA if prof <= z)


def barton_bandis(jrc, jcs, phi_r, sn):
    """φ (°) y c (kPa) de la recta tangente a la envolvente de Barton y Bandis en σn (MPa)."""
    p = min(math.radians(phi_r + jrc * math.log10(jcs / sn)), math.radians(70))
    t = math.tan(p) - (jrc / math.log(10) * math.pi / 180 / math.cos(p) ** 2 if p < math.radians(70) - 1e-9 else 0)
    return math.degrees(math.atan(t)), 1000 * sn * (math.tan(p) - t)


# ================================================================ shotcrete y marcos
EDAD = {"8 horas": 1.0, "1 día": 2.0, "7 días": 6.0, "28 días": 8.0}     # corte directo, MPa: Barrett y McCreath (1995), tabla 3


def shotcrete(k, e_cm, adh=0.5, corte=2.0, banda=None):
    """t que retiene el shotcrete en el perímetro de la cuña (Barrett y McCreath, 1995): la menor entre la adherencia en una banda (3 cm; 5 cm
    si pasa de 1 MPa) y el corte directo del espesor. adh y corte en MPa."""
    p = sum(float(np.linalg.norm(k.P[i] - k.P[(i + 1) % 3])) for i in range(3))
    a, c = adh * (banda or (.05 if adh > 1 else .03)) * p * T_MPA, corte * e_cm / 100 * p * T_MPA
    return (a, "adherencia") if a <= c else (c, "corte")


def presion_marco(k, eje, ancho, esp):
    """t/m² que un marco cada `esp` metros recibe de una cuña de techo. En el ápice la cuña pesa el triple de su promedio por metro."""
    L = max(float(np.ptp(k.P @ np.asarray(eje, float))), .1)
    return min(3 * k.cuelga / L, k.cuelga / esp) / ancho
