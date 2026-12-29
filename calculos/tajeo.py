"""Tajeo con sus labores: cuñas que forman las juntas y las fallas en cada superficie, y el sostenimiento que piden.

Ejes: x = horizontal hacia la caja techo (dirección de buzamiento de la veta), y = rumbo de la veta, z = arriba.
Origen: pie de la caja piso, en el inicio del tajeo.

Cuñas. Tres planos y una superficie forman un tetraedro. Las familias pueden estar en cualquier sitio: se busca la cuña más grande
que cabe en la superficie, limitada por la persistencia. Una falla tiene posición: la cuña que la usa debe apoyarse en ella, así que
solo aparece donde la falla corta la excavación. La fricción, la cohesión, el agua, los esfuerzos y la sacudida entran por calculos/cunas.py.

Labores vecinas. El tajeo cambia los esfuerzos que llegan a cada labor: se calculan con la elipse del tajeo minado (el relleno no los
devuelve) y son los esfuerzos lejanos de la labor. Solo quitan confinamiento a las cuñas; donde concentran, alargan la zona rota de Martin.

Criterios propios (no salen de una norma): margen de 1 m a cada lado de una falla, losa entre una falla casi paralela y la caja
(menos de 25° y 10 m), carga de la caja techo γ·h·cos(buz) con ingreso de personal y la fila de cables como apoyo que divide la
altura libre de la caja.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace as N

import numpy as np

from calculos import cable_bolting as cb
from calculos import cargas as cg
from calculos import pernos as pe
from calculos.clasificacion import rmr76
from calculos import cunas as cu
from calculos.dibujo import Sostenimiento, contorno
from nucleo import evidencia as ev
from nucleo.frente import normal_labor

METODOS = ["Taladros largos (sin ingreso)", "Corte y relleno (con ingreso)", "Cámara (con ingreso)"]
LARGOS = (1.5, 1.8, 2.1, 2.4, 3.0, 3.6)
LARGOS_CABLE = (4., 5., 6., 8., 10., 12., 15.)
PERNOS = ["Helicoidal 19 mm grado 75", "Helicoidal 22 mm grado 75", "Split Set 39 mm", "Split Set 46 mm", "Inflable tipo Swellex"]
CABLE = 23.9            # t de fluencia, Cuadro N°35
ANC_CABLE = 2.0         # m de cable detrás de la roca suelta
MALLA_T = 1.9           # t que retiene la electrosoldada 4×4 calibre 9
MARGEN = 1.0            # m a cada lado de una falla
Z = np.array([0., 0., 1.])


# ================================================================ geometría
def tajeo(metodo, L, H, potencia, buz, relleno=0.0):
    """Sección inclinada de la veta entre z = relleno y z = relleno + H."""
    b = math.radians(90 if metodo == METODOS[2] else buz)
    w, c = potencia / math.sin(b), 1 / math.tan(b) if b < math.pi / 2 - 1e-9 else 0.0
    f = lambda z, d: np.array([-z * c + d, 0., z])
    z0, z1 = relleno, relleno + H
    S = np.array([f(z0, 0), f(z0, w), f(z1, w), f(z1, 0)])
    n = np.array([math.sin(b), 0., math.cos(b)])
    y = np.array([0., L, 0.])
    cam = metodo == METODOS[2]
    k = [("Corona", [S[3], S[2], S[2] + y, S[3] + y], Z, "techo"),
         ("Hastial derecho" if cam else "Caja techo", [S[1], S[1] + y, S[2] + y, S[2]], n, "pared"),
         ("Hastial izquierdo" if cam else "Caja piso", [S[0], S[0] + y, S[3] + y, S[3]], -n, "pared"),
         ("Lateral inicial", list(S), np.array([0., -1, 0]), "lateral"), ("Lateral final", list(S + y), np.array([0., 1, 0]), "lateral")]
    T = lambda v: tuple(float(x) for x in v)
    m, u = S.mean(0) + y / 2, np.array([-math.cos(b), 0., math.sin(b)])
    tr = cu.Hueco(T(m), T(n), T(u), potencia / 2, H / math.sin(b) / 2, z1)                       # sección a través del rumbo
    lo = cu.Hueco(T(m), T(n), (0., 1., 0.), potencia / 2, L / 2, z1)                             # sección a lo largo, para tajeos cortos y altos
    pl = cu.Hueco(T(m), (1., 0., 0.), (0., 1., 0.), w / 2, L / 2, z1)
    hu = {"techo": [tr], "pared": [tr, lo], "lateral": [pl]}
    q = m - u * (z0 / math.sin(b) / 2)                                                           # con lo ya rellenado: el relleno no devuelve los esfuerzos
    vac = [replace(tr, o=T(q), rb=z1 / math.sin(b) / 2), replace(lo, o=T(q))]
    return N(vac=vac, metodo=metodo, L=L, H=H, pot=potencia, buz=math.degrees(b), z0=z0, z1=z1, w=w, cot=c, S=S, ingreso=metodo != METODOS[0],
             caras=[cara("Tajeo", a, P, q, r, hueco=hu[r]) for a, P, q, r in k])


def inducido(t, S, X, nu=.25):
    """Esfuerzos 3 × 3 en X con el tajeo abierto. Deformación plana a través del rumbo o a lo largo, según el lado más corto; más allá de los
    extremos, la sección que sí los tiene. En una esquina, la que menos cambia los esfuerzos."""
    X, (tr, lo) = np.asarray(X, float), t.vac
    v = float((X - np.array(tr.o)) @ np.array(tr.b))
    a, b = -1e-6 <= X[1] <= t.L + 1e-6, abs(v) <= tr.rb
    if a and b:
        return cu.campo(X, tr if tr.rb <= lo.rb else lo, S, nu)
    if a or b:
        return cu.campo(X, tr if a else lo, S, nu)
    return min((cu.campo(X, h, S, nu) for h in (tr, lo)), key=lambda q: float(np.linalg.norm(q - S)))


def distancia(t, X):
    """m desde X hasta el tajeo minado."""
    P = np.array([[0., 0.], [t.w, 0.], [t.w - t.z1 * t.cot, t.z1], [-t.z1 * t.cot, t.z1]])
    p, d = np.array([X[0], X[2]]), math.inf
    for i in range(4):
        u = P[(i + 1) % 4] - P[i]
        d = min(d, float(np.linalg.norm(p - P[i] - u * min(max((p - P[i]) @ u / (u @ u), 0), 1))))
    x = X[0] + X[2] * t.cot
    if 0 < x < t.w and 0 < X[2] < t.z1:
        d = 0.
    return math.hypot(d, max(-X[1], X[1] - t.L, 0))


def seccion(S, r):
    """σ1, σ2 y ángulo de σ1 con la horizontal, en la sección de una labor con lado r. Con ellos, σθ máx y mín de un hueco circular."""
    S = np.asarray(S)
    w, V = np.linalg.eigh(np.array([[r @ S @ r, r @ S @ Z], [r @ S @ Z, Z @ S @ Z]]))
    a = math.degrees(math.atan2(abs(V[1, 1]), abs(V[0, 1])))
    return N(s1=float(w[1]), s2=float(w[0]), ang=0. if w[1] - w[0] < 1e-6 * max(abs(w[1]), 1e-9) else a, tmax=float(3 * w[1] - w[0]), tmin=float(3 * w[0] - w[1]))


def vecindad(l, t, sv, k, nu, ucs, gamma):
    """Lo que el tajeo le hace a una labor: esfuerzos en puntos de su eje a un ancho o más del vacío, y los dos peores."""
    S, o = cu.virgen(sv, k), []
    b = seccion(S, l.r)
    mar = lambda q: max(cg.martin_zona_plastica(q.s1, q.s2, ucs, l.ancho, max(l.alto, l.ancho / 2), gamma).sobreexcavacion, 0.)
    for a, c in l.tramos:
        for x in np.linspace(a, c, 9):
            p = punto(l, x, 0, l.alto / 2)
            d = distancia(t, p) - l.ancho / 2
            if d < l.ancho * .5:
                continue
            q = seccion(S_ := inducido(t, S, p, nu), l.r)
            q.S, q.d, q.x, q.rota = tuple(map(tuple, S_)), d, float(x), mar(q)
            o.append(q)
    if not o:
        return None
    return N(base=b, rota0=mar(b), P=o, carga=max(o, key=lambda q: q.tmax), relaja=min(o, key=lambda q: q.tmin), d=min(q.d for q in o))


def junto_a(t, piso, D, z, ancho, alto, rumbo_labor, rumbo_veta, sv, k, nu=.25):
    """Esfuerzos (3 × 3, ejes de la labor: derecha, avance, arriba) de una labor a D metros de la caja del tajeo t, con el piso a z de su base."""
    h, a = z + alto / 2, math.radians(rumbo_labor - rumbo_veta)
    X = np.array([-h * t.cot + (-D - ancho / 2 if piso else t.w + D + ancho / 2), t.L / 2, h])
    d = np.array([math.sin(a), math.cos(a), 0.])
    B = np.array([[d[1], -d[0], 0.], d, Z])
    return tuple(map(tuple, B @ inducido(t, cu.virgen(sv, k), X, nu) @ B.T))


def lectura(v, ucs):
    """(texto, alerta) de lo que el tajeo le hace a la labor."""
    a, b = v.carga, v.relaja
    o = []
    if a.tmax > 1.1 * v.base.tmax:
        o.append(f"se sobrecarga: σθ sube de {v.base.tmax:.0f} a {a.tmax:.0f} MPa ({a.tmax / ucs:.2f}·σci)")
    if b.tmin < 0 <= v.base.tmin or b.tmin < min(.5 * v.base.tmin, v.base.tmin - .5):
        o.append("se relaja: " + (f"parte del contorno queda en tracción ({b.tmin:.0f} MPa)" if b.tmin < 0 else f"σθ mínimo baja de {v.base.tmin:.0f} a {b.tmin:.0f} MPa") + " y las juntas se abren")
    return ("; ".join(o) or "cambio pequeño"), bool(o)


def dentro(t, X):
    X = np.atleast_2d(X)
    u = X[:, 0] + X[:, 2] * t.cot
    return (X[:, 1] > 1e-6) & (X[:, 1] < t.L - 1e-6) & (X[:, 2] > t.z0 - 1e-6) & (X[:, 2] < t.z1 - 1e-6) & (u > 0) & (u < t.w)


def cara(elem, nombre, P, w, rol, arco=None, tramo=None, hueco=None):
    """Superficie plana convexa; w apunta a la roca. hueco: secciones de la excavación para los esfuerzos y el agua."""
    P = np.asarray(P, float)
    e1 = P[1] - P[0]
    if rol == "techo" and elem != "Tajeo":
        e1 = P[3] - P[0]
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(w, e1)
    o = P.mean(0)
    Q = np.c_[(P - o) @ e1, (P - o) @ e2]
    A, b = [], []
    for i in range(len(Q)):
        d = Q[(i + 1) % len(Q)] - Q[i]
        m = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if m @ Q[i] < 0:
            m = -m
        A.append(m)
        b.append(m @ Q[i])
    lados = [np.linalg.norm(P[(i + 1) % len(P)] - P[i]) for i in range(len(P))]
    return N(elem=elem, nombre=nombre, P=P, w=np.asarray(w, float), rol=rol, hueco=hueco, o=o, e1=e1, e2=e2, A=np.array(A), b=np.array(b), arco=arco,
             tramo=tramo, dims=(lados[0], lados[1]), area=abs(sum(Q[i - 1][0] * Q[i][1] - Q[i][0] * Q[i - 1][1] for i in range(len(Q)))) / 2)


def labor(nombre, x, y, z, azimut, pendiente, largo, ancho, alto, tipo, rumbo, t=None, radio=None, techo=None):
    """Labor recta de sección constante. El azimut es geográfico; `rumbo` es el del eje y."""
    a, p = math.radians(azimut - rumbo), pendiente / 100
    h = np.array([math.sin(a), math.cos(a), 0.])
    d = (h + p * Z) / math.hypot(1, p)
    r = np.array([h[1], -h[0], 0.])
    s = Sostenimiento(ancho, alto, tipo=tipo, radio=(radio or min(1.25, ancho / 3, alto / 2)) if tipo and tipo.startswith("Baúl") else None,
                      techo=(techo or .8 * ancho) if tipo and tipo.startswith("Trapez") else None)
    C = np.array(contorno(s, 24), float)
    if len(C) > 26:
        i = np.unique(np.r_[0, 1, np.linspace(1, len(C) - 2, 24).round().astype(int), len(C) - 1])
        C = C[i]
    top = C[:, 1].max()
    m = np.abs(C[:, 0]) >= .97 * np.abs(C[:, 0]).max()
    hast = max(float(C[m, 1].max()), .35 * top)
    l = N(nombre=nombre, o=np.array([x, y, z], float), d=d, r=r, L=largo, ancho=float(np.ptp(C[:, 0])), alto=float(top), hast=hast, C=C, sec=s)
    l.tramos = _libres(l, t) if t is not None else [(0., largo)]
    l.caras = [c for q in l.tramos for c in _caras_labor(l, *q)]
    return l


def punto(l, t, x=0., z=0.):
    return l.o + l.d * t + l.r * x + Z * z


def _libres(l, t):
    """Tramos de la labor que quedan fuera del tajeo abierto."""
    T = np.linspace(0, l.L, max(int(l.L * 4), 8) + 1)
    f = ~dentro(t, np.array([punto(l, q, 0, l.alto * .5) for q in T]))
    o, i = [], 0
    while i < len(T):
        if f[i]:
            j = i
            while j + 1 < len(T) and f[j + 1]:
                j += 1
            if T[j] - T[i] >= 1.0:
                o.append((float(T[i]), float(T[j])))
            i = j
        i += 1
    return o


def _caras_labor(l, a, b):
    m, z = l.ancho / 2, l.alto
    q = lambda t, x, h: punto(l, t, x, h)
    x, y = l.C[:, 0], l.C[:, 1]
    k = (y > 1e-6) | (np.abs(x) < m * .5)
    xs, i = np.unique(x[k], return_index=True)
    arco = (xs, z - y[k][i])
    H = [cu.Hueco(tuple(q((a + b) / 2, 0, z / 2)), tuple(l.r), (0., 0., 1.), m, z / 2, float(q((a + b) / 2, 0, z)[2]))]
    return [cara(l.nombre, "Techo", [q(a, -m, z), q(a, m, z), q(b, m, z), q(b, -m, z)], Z, "techo", arco, (a, b), H),
            cara(l.nombre, "Hastial derecho", [q(a, m, 0), q(b, m, 0), q(b, m, l.hast), q(a, m, l.hast)], l.r, "pared", None, (a, b), H),
            cara(l.nombre, "Hastial izquierdo", [q(a, -m, 0), q(b, -m, 0), q(b, -m, l.hast), q(a, -m, l.hast)], -l.r, "pared", None, (a, b), H)]


def labores_base(metodo, L, H, potencia, buz, relleno, rumbo, ancho, alto, dist=15., subniveles=0):
    """Labores típicas de cada método, para empezar. Filas [nombre, x, y, z, azimut, pendiente, largo, ancho, alto]."""
    t = tajeo(metodo, L, H, potencia, buz, relleno)
    eje = lambda z, h=alto: float(-(z + h / 2) * t.cot + t.w / 2)
    az, cr = rumbo % 360, (rumbo + 90) % 360
    if metodo == METODOS[2]:
        return [["Acceso", t.w / 2, -20., 0., az, 0., 20., ancho, alto]]
    if metodo == METODOS[1]:
        z = relleno
        return [["Galería inferior", eje(0), -10., 0., az, 0., 10., ancho, alto], ["Acceso al tajeo", -z * t.cot - dist, L / 2, z, cr, 0., dist, ancho, alto],
                ["By-pass", -z * t.cot - dist, 0., z, az, 0., L, ancho, alto]]
    o = [["Galería inferior", eje(0), -10., 0., az, 0., L + 20, ancho, alto]]
    for i in range(subniveles):
        z = (H - alto) * (i + 1) / (subniveles + 1)
        o.append([f"Subnivel {i + 1}", eje(z), -10., z, az, 0., L + 20, ancho, alto])
    return o + [["Galería superior", eje(H - alto), -10., H - alto, az, 0., L + 20, ancho, alto], ["By-pass", -dist, -10., 0., az, 0., L + 20, ancho, alto],
                ["Crucero", -dist, L / 2, 0., cr, 0., dist, ancho, alto]]


# ================================================================ planos y cuñas
def planos(fams, fallas, rumbo, pers=5.0):
    """Familias (sin posición) y fallas (con un punto) en los ejes del tajeo."""
    o = [N(n=f["nombre"], v=normal_labor(f["dip"], f["dipdir"], rumbo), D=None, phi=float(f["phi"]), c=float(f.get("c") or 0), pers=f.get("persistencia") or pers,
           s=f.get("espaciamiento"), dip=f["dip"], dir=f["dipdir"]) for f in fams]
    ya = {j.n for j in o}
    for f in fallas:
        v = normal_labor(f["d"], f["a"], rumbo)
        o.append(N(n=f"Falla {f['n']}" if f["n"] in ya else f["n"], v=v, D=float(v @ np.array([f["x"], f["y"], f["z"]], float)), phi=float(f["phi"]), c=float(f.get("c") or 0), pers=None, e=float(f["e"]), r=int(f["r"]),
                   dip=f["d"], dir=f["a"], p=np.array([f["x"], f["y"], f["z"]], float)))
    return o


_ELEG = {k: list(combinations(range(4), k)) for k in (1, 2, 3)}


def _cuna(c, J):
    """La cuña más grande de los tres planos J que cabe en la cara c, o None."""
    M = np.array([j.v for j in J])
    if abs(np.linalg.det(M)) < .03:
        return None
    B = np.array([c.e1, c.e2, c.w])
    K = M @ B.T                                                     # normales en ejes de la cara
    t = np.hypot(K[:, 0], K[:, 1])
    if t.min() < .08:
        return None
    V = np.zeros((3, 2))
    ds = np.array([0., 0., 1.])
    for q, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        A = K[[i, j], :2]
        if abs(np.linalg.det(A)) < 1e-3:
            return None
        V[q] = np.linalg.solve(A, ds[[i, j]])
    V -= V.mean(0)                                                  # el vértice q está en el plano q
    X = np.linalg.solve(K, (K[:, :2] * V).sum(1))
    if X[2] < 0:
        V, X = -V, -X
    if X[2] < 1e-6:
        return None
    Hk = (c.A @ V.T).max(1)
    F = [i for i in range(3) if J[i].D is not None]                 # fallas: su plano ya está fijo
    E = [np.r_[K[i, :2], K[i, :2] @ V[i]] for i in F]
    d = [J[i].D - J[i].v @ c.o for i in F]
    R, g = np.c_[c.A, Hk], c.b
    if len(F) == 3:
        S = np.array(E)
        if abs(np.linalg.det(S)) < 1e-9:
            return None
        cand = [np.linalg.solve(S, d)]
    else:
        idx = _ELEG[3 - len(F)]
        S = np.array([[*E, *R[list(i)]] for i in idx])
        y = np.array([[*d, *g[list(i)]] for i in idx])
        k = np.abs(np.linalg.det(S)) > 1e-9
        if not k.any():
            return None
        cand = np.linalg.solve(S[k], y[k][..., None])[..., 0]
    cand = np.array(cand)
    cand = cand[(cand @ R.T <= g + 1e-6).all(1) & (cand[:, 2] > 1e-4)]
    if not len(cand):
        return None
    s = cand[:, 2].max()
    p = cand[cand[:, 2] > s - 1e-6][:, :2].mean(0)
    P2, ap = p + s * V, np.r_[p + s * X[:2], s * X[2]]
    P3, a3 = c.o + P2 @ B[:2], c.o + ap @ B
    # persistencia: la mayor arista de cada cara formada por una familia
    esc = 1.0
    for i, (u, v) in enumerate(((0, 2), (0, 1), (1, 2))):
        if J[i].pers:
            m = max(np.linalg.norm(P3[u] - P3[v]), np.linalg.norm(P3[u] - a3), np.linalg.norm(P3[v] - a3))
            esc = min(esc, J[i].pers / m)
    if esc < 1 and len(F) < 3:
        if not F:
            q = P3.mean(0)
        elif len(F) == 1:                                           # se achica sin separarse de la falla
            u, v = ((0, 2), (0, 1), (1, 2))[F[0]]
            q = (P3[u] + P3[v]) / 2
        else:
            q = P3[{(0, 1): 0, (1, 2): 1, (0, 2): 2}[tuple(F)]]
        P3, a3 = q + (P3 - q) * esc, q + (a3 - q) * esc
    return P3, a3


def _caida(c, P):
    """Cuánto baja la bóveda respecto del techo plano en cada punto."""
    if c.arco is None:
        return np.zeros(len(P))
    r = (c.P[1] - c.P[0]) / np.linalg.norm(c.P[1] - c.P[0])
    return np.interp((P - c.o) @ r, *c.arco)


_BAR = np.array([(i + 1 / 3 + q, j + 1 / 3 + q, 0) for i in range(8) for j in range(8 - i) for q in ((0, 1 / 3) if i + j < 7 else (0,))]) / 8
_BAR[:, 2] = 1 - _BAR[:, 0] - _BAR[:, 1]


def cunas(c, J, gamma, req, amb=None):
    """Cuñas de una cara, de la que pide más fuerza a la que pide menos. amb: agua y esfuerzos (cunas.Ambiente)."""
    amb = amb or cu.Ambiente()
    o = []
    D = [float(np.abs((c.P - c.o) @ j.v).max()) for j in J]
    J = [j for j, m in zip(J, D) if j.D is None or abs(j.D - j.v @ c.o) <= m + 1e-9]       # fallas que cortan la cara
    for T in combinations(J, 3):
        g = _cuna(c, T)
        if g is None:
            continue
        P, a = g
        A = float(np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))) / 2
        h = float((a - c.o) @ c.w)
        v = A * h / 3 + A * float(_caida(c, _BAR @ P).mean())
        if v * gamma < .05:
            continue
        q, ne = (P.sum(0) + a) / 4, []
        for i in range(3):
            n = T[i].v
            ne.append(n if n @ (P[i] - q) > 0 else -n)
        k = N(elem=c.elem, cara=c.nombre, w=c.w, P=P, ap=a, area=A, alt=h, vol=v, peso=v * gamma, planos=[j.n for j in T], phis=[j.phi for j in T], cs=[j.c for j in T], ne=ne,
              falla=any(j.D is not None for j in T), tramo=c.tramo, c=c, fs=0.0)
        cu.cargar(k, c.w, c.hueco, amb)
        k.esc = req / amb.fs_din
        k.modo, k.fs = cu.fs(k)
        k.est, k.sac, k.casos = cu.estatico(k)[1], cu.sacudida(k), cu.casos(k)
        k.modo = re.sub(r"J([123])", lambda q: T[int(q[1]) - 1].n, k.modo)
        k.f = cu.fuerza(k, req)
        o.append(k)
    return sorted(o, key=lambda k: (k.f is not None, -(k.f or 0), -k.peso))


# ================================================================ fallas que cruzan una labor
def cruces(l, J):
    """Tramos de la labor afectados por cada falla: (t0, t1, falla, ángulo con el eje)."""
    o = []
    for j in J:
        if j.D is None:
            continue
        k, a = float(j.v @ l.d), math.degrees(math.asin(min(abs(float(j.v @ l.d)), 1)))
        q = np.array([j.D - j.v @ punto(l, 0, x, z) for x, z in l.C])
        for t0, t1 in l.tramos:
            if abs(k) < .17:                                        # menos de 10°: acompaña a la labor
                m = q - k * (t0 + t1) / 2
                if m.min() - MARGEN <= 0 <= m.max() + MARGEN:
                    o.append((t0, t1, j, a))
                continue
            m = j.e / 2 / abs(k) + MARGEN
            a0, a1 = max(float((q / k).min()) - m, t0), min(float((q / k).max()) + m, t1)
            if a1 - a0 > .2:
                o.append((a0, a1, j, a))
    return o


def srf_falla(j, prof):
    """Reducción de Q por zona débil (Barton, 1974): 1 si está cerrada, 2.5 en profundidad y 5 a menos de 50 m."""
    return 1.0 if j.r == 0 else 5.0 if prof < 50 else 2.5


def intersecciones(ls, t):
    o = []
    for a, b in combinations(ls, 2):
        A, B = a.d[:2], -b.d[:2]
        S = np.stack([A, B], 1)
        if abs(np.linalg.det(S)) < .34:                             # menos de 20° entre ejes
            continue
        u, v = np.linalg.solve(S, (b.o - a.o)[:2])
        m = (a.ancho + b.ancho) / 2
        if not (-m <= u <= a.L + m and -m <= v <= b.L + m):
            continue
        p, q = punto(a, u), punto(b, v)
        if abs(p[2] - q[2]) > max(a.alto, b.alto) * .5 or dentro(t, p + Z)[0]:
            continue
        o.append(N(n=f"{a.nombre} – {b.nombre}", p=p, z=max(p[2] + a.alto, q[2] + b.alto), span=math.hypot(a.ancho, b.ancho), r=max(a.ancho, b.ancho) / 2))
    return o


# ================================================================ sistemas
def capacidad(perno, L, h, rmr, manual=None):
    """t de un perno de largo L cuando la roca suelta llega a h; 0 si no queda anclaje."""
    a = L - h
    if a < .5:
        return 0.0
    if perno.startswith("Helicoidal"):
        T = pe.perno_helicoidal(19 if "19" in perno else 22, 5270, 200, 38, 285).capacidad_kg / 1000
        return T if a >= .99 else T * a                             # cementado: 1 m desarrolla el acero
    T = pe.perno_tubular(**(dict(d_ext_mm=39., t_mm=2.4, fy=4180.84) if "39" in perno else dict(d_ext_mm=46., t_mm=2.4, fy=4180.84) if "46" in perno else
                            pe.PERNOS_FRICCION["Swellex Pm12"])).capacidad_kg / 1000
    q = ev.adherencia(perno, max(rmr, 25))[0]
    return min(T, q * a)


def evaluar(g, sis, s, L, o):
    """FS del patrón s × s de largo L para las cuñas y la carga del grupo g."""
    cable = sis == "Cables"
    cap = (lambda h: CABLE * o.cxt if L - h >= ANC_CABLE - 1e-6 else 0.0) if cable else (lambda h: capacidad(o.perno, L, h, g.rmr))
    fs, que = math.inf, "patrón mínimo"
    if g.p > 0:
        v = cap(g.h) / (s * s * g.p)
        w = v * o.fs / o.amb.fs_din / (1 + o.din[1]) if o.din else v
        if min(v, w) < fs:
            fs, que = min(v, w), g.motivo + (f" con {o.din[0]}" if w < v else "")
    for c in g.cunas:
        if c.fs >= o.fs:
            continue
        n = math.floor(c.area / (s * s) + 1e-9)
        if not n and getattr(g, "sin_gente", False):
            continue                                                # cae entre los cables como dilución
        if n:
            v = cu.fs(c, n * cap(c.alt))[1]
        else:                                                       # cabe entre pernos: la sujeta la malla
            v = min(MALLA_T / c.empuje, MALLA_T / (c.empuje + c.peso * c.din[1]) * c.esc if c.din else math.inf) if o.malla_ok(g) else 0.0
        if v < fs:
            fs, que = v, f"cuña {' + '.join(c.planos)} de {c.peso:.1f} t" + (f" con {c.din[0]}" if c.din and v < (cu.estatico(c, n * cap(c.alt))[1] if n else MALLA_T / c.empuje) - 1e-9 else "")
    return fs, que


def disenar(g, o, cable=None):
    """El patrón con menos metros perforados por m² que cumple. Prueba pernos cada 1 m o más, luego cables y al final pernos más juntos."""
    if cable is None:
        a = _busca(g, o, "Pernos")
        if a and a.s >= 1:
            return a
        return _busca(g, o, "Cables") or a
    return _busca(g, o, "Cables" if cable else "Pernos")


def _busca(g, o, sis):
    op = []
    if sis == "Pernos":
        smax = min(o.smax, g.smax)
        for L in LARGOS:
            if L < g.lmin:
                continue
            for s in [x for x in (2.0, 1.8, 1.5, 1.4, 1.2, 1.0, .9, .8) if x <= smax + 1e-9]:
                f, q = evaluar(g, "Pernos", s, L, o)
                if f >= o.fs - 1e-6:
                    op.append((L / s / s, "Pernos", s, L, f, q))
                    break
    else:
        for L in LARGOS_CABLE:
            for s in (3.0, 2.5, 2.0, 1.8, 1.5, 1.2, 1.0):
                f, q = evaluar(g, "Cables", s, L, o)
                if f >= o.fs - 1e-6:
                    op.append((L / s / s, "Cables", s, L, f, q))
                    break
    if not op:
        return None
    _, sis, s, L, f, q = min(op, key=lambda v: (v[0], v[3]))
    return N(sis=sis, s=s, L=L, fs=f, que=q)


def superficie(rmr):
    """RMR89 → (shotcrete cm, malla, cimbra) mínimos de Bieniawski (1989). Su tabla es para un túnel de 10 m: en labores menores es conservadora."""
    return (0, False, False) if rmr > 60 else (5, True, False) if rmr > 40 else (10, True, False) if rmr > 20 else (15, True, True)


def _carga(rmr, q, luz, m):
    """RMR76. La mayor entre Unal y Barton: (t/m², altura suelta, nombre)."""
    a, b = cg.unal_rmr(rmr, luz, m["gamma"]).presion, cg.barton_q(q, m["jn"], m["jr"]).presion
    return max((a, a / m["gamma"], "carga de Unal"), (b, b / m["gamma"], "carga de Barton"))


def analizar(t, ls, J, m, o):
    """Grupos de superficie con sus cuñas, cargas y sostenimiento propuesto."""
    G, cz, ve = [], {}, {}
    o.malla_ok = lambda g: g.malla
    o.amb = m.get("amb") or cu.Ambiente()
    o.din = max(o.amb.sacudidas, key=lambda q: q[1], default=None)
    for l in ls:
        v = vecindad(l, t, o.amb.sv, o.amb.k, o.amb.nu, m["ucs"], m["gamma"]) if o.amb.sv > 0 and m.get("vecino", True) and l.tramos else None
        if v:                                                       # el tajeo solo puede quitar confinamiento: el caso virgen también se revisa
            ve[l.nombre] = v
            for c in l.caras:
                c.hueco = c.hueco[:1] + [replace(c.hueco[0], S=q.S) for q in v.P if c.tramo[0] - 1e-6 <= q.x <= c.tramo[1] + 1e-6]
        Z_ = cz[l.nombre] = cruces(l, J)
        por = {}
        for c in l.caras:
            por.setdefault(c.nombre, []).append((c, cunas(c, J, m["gamma"], o.fs, m.get("amb"))))
        lt = sum(b - a for a, b in l.tramos)
        for zona in (False, True):
            if zona and not [z for z in Z_ if z[2].r > 0 or z[2].e >= .3]:
                continue
            K = max([srf_falla(z[2], m["prof"]) for z in Z_], default=1.) if zona else 1.
            q, rmr, aj = m["q"] / K, max(m["rmr"] - 9 * math.log(K), 5.), m.get("rmr_aj", 0)      # RMR89 básico
            sh, ma, ci = superficie(rmr + aj)
            if zona and any(z[2].e >= 1 and z[2].r == 3 for z in Z_):
                ci = True
            tr = _unir([(a, b) for a, b, j, _ in Z_ if j.r > 0 or j.e >= .3]) if zona else _resta(l.tramos, _unir([(a, b) for a, b, j, _ in Z_ if j.r > 0 or j.e >= .3]))
            if not tr:
                continue
            for nom in ("Techo", "Hastiales"):
                W = [w for k, v in por.items() if (k == "Techo") == (nom == "Techo") for _, w in v]
                W = [k for w in W for k in w if k.falla == zona or (zona and not k.falla)]
                p, h, mot = _carga(rmr76(rmr, aj), q, l.ancho, m) if nom == "Techo" else (0., 0., "")
                lmin, z_ = 1.8, v and v.carga
                if v and z_.rota > max(1.05 * v.rota0, v.rota0 + .1) and (z_.ang <= 60 if nom == "Techo" else z_.ang >= 30):
                    lmin = max(lmin, z_.rota + 1.)
                    if nom == "Techo" and m["gamma"] * z_.rota > p:
                        p, h, mot = m["gamma"] * z_.rota, max(h, z_.rota), "zona rota por el tajeo vecino (Martin)"
                G.append(N(elem=l.nombre, sup=nom + (" en zona de falla" if zona else ""), base=nom, zona=zona, tramos=tr, l=l, rmr=rmr76(rmr), q=q, p=p, h=h, motivo=mot, cunas=W,
                           smax=1.2 if zona else 9., lmin=lmin, sh=sh, malla=ma or any(0 < k.area < 1.5 and k.fs < o.fs for k in W), cimbra=ci,
                           area=sum(b - a for a, b in tr) * _ancho(l, nom), cable=None, pide=True))
    # ---- tajeo
    G += _tajeo(t, ls, J, m, o)
    for g in G:
        g.sol = disenar(g, o, g.cable) if g.pide else None
    return N(G=G, vecinos=ve, cruces=cz, nudos=[_nudo(i, m, o) for i in intersecciones(ls, t)])


def _unir(I):
    o = []
    for a, b in sorted(I):
        if o and a <= o[-1][1] + .5:
            o[-1] = (o[-1][0], max(o[-1][1], b))
        else:
            o.append((a, b))
    return o


def _resta(T, I):
    for a, b in I:
        T = [q for u, v in T for q in ((u, min(v, a)), (max(u, b), v)) if q[1] - q[0] > .3]
    return T


def _ancho(l, nom):
    """Perímetro que se sostiene: techo sobre los hastiales, u hastiales desde 1 m del piso."""
    if nom != "Techo":
        return 2 * max(l.hast - 1., .3)
    C = l.C[l.C[:, 1] >= l.hast - 1e-6]
    return float(np.hypot(*np.diff(C, axis=0).T).sum()) if len(C) > 1 else l.ancho


def _nudo(i, m, o):
    r = cb.interseccion(i.span, m["gamma"], rmr76(m["rmr"], m.get("rmr_aj", 0)), CABLE, o.fs)
    i.peso, i.L = r.peso, float(math.ceil(max(r.lc_corona, i.span / 2 + ANC_CABLE)))
    i.nc = max(math.ceil(r.peso * max(o.fs, o.amb.fs_din * (1 + o.din[1]) if o.din else 0) / CABLE), 4)
    i.fs = i.nc * CABLE / r.peso
    return i


def _tajeo(t, ls, J, m, o):
    G, fam = [], [j for j in J if j.D is None]
    sv = cg.tension_vertical(m["gamma"], m["prof"])
    sup = {}
    for c in t.caras:
        r = m | (m.get("por_cara") or {}).get(c.nombre, {})             # cada caja con su propia roca
        qp = r["rqd"] / m["jn"] * m["jr"] / m["ja"]
        W = cunas(c, J, m["gamma"], o.fs, m.get("amb"))
        n = "Laterales" if c.rol == "lateral" else c.nombre
        if n in sup:
            sup[n].cunas += W
            continue
        p = h = 0.
        mot = ""
        a, b = c.dims
        rh = a * b / (2 * (a + b))
        g = N(elem="Tajeo", sup=n, base=n, zona=False, tramos=None, l=None, cara=c, rmr=rmr76(r["rmr"]), q=r["q"], cunas=W, smax=9., lmin=1.8, sh=0, malla=False, cimbra=False,
              area=c.area, cable=None, pide=True, rh=rh, notas=[], losa=None)
        # Mathews con N' de Potvin
        dip = 0. if n == "Corona" else t.buz if n in ("Caja techo", "Hastial derecho") else 90.
        A = {"Corona": o.s_corona}.get(n, sv)
        from calculos import mathews as mt
        B = min([ev.factor_b_potvin(math.degrees(math.acos(min(abs(float(j.v @ c.w)), 1)))) for j in fam], default=1.)
        g.A, g.B, g.C, g.sT = mt.factor_a(r["ucs"], A), B, ev.factor_c_potvin(dip), None
        if o.amb.sv > 0 and n in ("Caja techo", "Caja piso", "Hastial derecho", "Hastial izquierdo"):
            sT = min(float(np.array(h_.b) @ cu.campo(np.array(h_.o) + np.array(h_.a) * h_.ra * math.copysign(1, float(c.w @ np.array(h_.a))), h_, cu.virgen(o.amb.sv, o.amb.k), o.amb.nu)
                           @ np.array(h_.b)) for h_ in t.vac)       # paredes relajadas en la inclinación o en el rumbo: Diederichs y Kaiser (1999), ec. 30
            if sT < 0:
                g.sT, g.A = sT, min(g.A, .9 * math.exp(11 * sT / r["ucs"]))
        g.N = qp * g.A * g.B * g.C
        g.dil, g.rhmax = ev.dilucion(g.N, rh), ev.rh_para(g.N, o.dilucion)
        # losa entre la caja y una falla casi paralela
        if n in ("Caja techo", "Corona", "Hastial derecho", "Hastial izquierdo"):
            for j in J:
                if j.D is None or abs(float(j.v @ c.w)) < math.cos(math.radians(25)):
                    continue
                k = float(j.v @ c.w)
                d = np.array([(j.D - j.v @ P) / k for P in c.P])
                x = d[(d > 0) & (d < 10)]
                if len(x) and (g.losa is None or x.mean() < g.losa[1]):
                    g.losa = (j.n, float(x.mean()), float(x.max()))
        if n == "Corona":
            p, h, mot = _carga(rmr76(r["rmr"]), r["q"], t.w, m)
        elif n in ("Caja techo",) and t.ingreso:
            h = (100 - rmr76(r["rmr"])) / 100 * (b if c.dims[0] == t.L else min(a, b))
            p, mot = m["gamma"] * h * math.cos(math.radians(t.buz)), "roca suelta de la caja techo"
        if g.losa:
            ps = m["gamma"] * g.losa[1] * max(float(c.w[2]), .15) + float(cu.presion_agua(g.losa[1], c.o[2], c.hueco[0], m.get("amb") or cu.Ambiente())) * cu.T_MPA
            if ps > p or g.losa[2] > h:
                p, h, mot = max(p, ps), max(h, g.losa[2]), f"losa hasta la falla {g.losa[0]}"
        g.p, g.h, g.motivo = p, h, mot
        if t.ingreso:
            g.sh, g.malla, _ = superficie(r["rmr"])
            g.malla = g.malla or any(0 < k.area < 1.5 and k.fs < o.fs for k in W)
            g.pide = n != "Laterales" or any(k.fs < o.fs for k in W)
        else:
            g.pide, g.cable, g.sin_gente = n == "Corona", True, True
        sup[n] = g
        G.append(g)
    for g in G:
        g.cunas.sort(key=lambda k: (k.f is not None, -(k.f or 0), -k.peso))
    if not t.ingreso:
        _filas(t, ls, sup.get("Caja techo"), o)
    return G


def _filas(t, ls, g, o):
    """Taladros largos: cables de la caja techo desde las galerías en veta."""
    c = g.cara
    Hi = t.H / math.sin(math.radians(t.buz))
    r = g.rhmax
    g.hmax = math.inf if t.L <= 2 * r else 2 * r * t.L / (t.L - 2 * r)
    g.Lmax = math.inf if Hi <= 2 * r else 2 * r * Hi / (Hi - 2 * r)
    g.Hi = Hi
    en = [l for l in ls if abs(l.d[1]) > .97 and dentro(t, punto(l, l.L / 2, 0, l.alto / 2))[0]]
    niv = sorted({round(l.o[2] + l.alto * .6, 2) for l in en})
    g.niv = niv
    zs = np.r_[t.z0, niv, t.z1]
    g.libre = float(np.diff(np.unique(zs)).max()) / math.sin(math.radians(t.buz))
    g.tramos_nec = 1 if math.isinf(g.hmax) else math.ceil(Hi / g.hmax - 1e-9)
    ped = [k for k in g.cunas if k.f is None or k.f > 0]
    g.fila = None
    g.rh_ef = t.L * g.libre / (2 * (t.L + g.libre))
    if g.tramos_nec == 1 and not ped and not g.losa:
        return
    h = max([k.alt for k in ped] + [g.losa[2] if g.losa else 0., 0.])
    L = next((x for x in LARGOS_CABLE if x >= max(h + ANC_CABLE, 6.)), LARGOS_CABLE[-1])
    for s in (2.0, 1.5):
        n = 3
        for k in ped:                                               # cuñas centradas en la fila
            an = max(math.floor(np.ptp((k.P - c.o) @ c.e1) / s), 1)
            n = max(n, math.ceil((k.f if k.f is not None else 3 * k.empuje) / (an * CABLE * o.cxt)))
        if g.losa:                                                  # la fila alcanza un largo de cable hacia cada lado
            n = max(n, math.ceil(max(o.fs, o.amb.fs_din * (1 + o.din[1]) if o.din else 0) * g.p * s * min(g.libre, 2 * L) / (CABLE * o.cxt)))
        if n <= 6:
            break
    g.fila = N(s=s, n=n, L=L, ok=n <= 6 and L >= h + ANC_CABLE, lejos=None)
    if ped and niv:                                                 # la cuña mayor puede quedar fuera del alcance de las filas
        k = max(ped, key=lambda k: k.peso)
        d = min(abs(k.P[:, 2].mean() - z) for z in niv) / math.sin(math.radians(t.buz))
        g.fila.lejos = (k, d) if d > L else None


# ================================================================ colocación
def anclajes_labor(g, s, L):
    """[(boca, punta)] del techo o de los hastiales de una labor en sus tramos."""
    l, o = g.l, []
    C = l.C
    if g.base == "Techo":
        i = np.where(C[:, 1] >= l.hast - 1e-6)[0]
        Q = C[i[0]:i[-1] + 1]
        if len(Q) < 2:
            Q = np.array([[-l.ancho / 2, l.alto], [l.ancho / 2, l.alto]])
        a = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        def en(u):
            u = min(max(u, 1e-3), a[-1] - 1e-3)
            k = int(np.searchsorted(a, u)) - 1
            f = (u - a[k]) / (a[k + 1] - a[k])
            d = Q[k + 1] - Q[k]
            return Q[k] + d * f, np.array([-d[1], d[0]]) / np.hypot(*d)
        filas = lambda off: [en(u) for u in _centrado(a[-1], s, off)]
    else:
        def filas(off):
            zz = [z + off for z in np.arange(1.0, max(l.hast, 1.01) + 1e-9, s) if z + off <= max(l.hast, 1.01)]
            r = []
            for z in zz:
                for q in (-1, 1):
                    P = C[:len(C) // 2 + 1] if q < 0 else C[len(C) // 2:][::-1]
                    k = np.argsort(P[:, 1])
                    r.append((np.array([np.interp(z, P[k, 1], P[k, 0]), z]), np.array([q, 0.])))
            return r
    for a0, b0 in g.tramos:
        for k, t in enumerate(_centrado(b0 - a0, s)):
            for p, n in filas(s / 2 if k % 2 and g.base == "Techo" else 0.):
                b = punto(l, a0 + t, *p)
                o.append((b, b + (l.r * n[0] + Z * n[1]) * L))
    return o


def _centrado(L, s, off=0.):
    n = max(int(math.floor(L / s + 1e-9)), 1)
    u = L / 2 + (np.arange(n) - (n - 1) / 2) * s + off
    return u[(u > 0) & (u < L)] if L > s else np.array([L / 2])


def anclajes_cara(c, s, L):
    """Patrón en una cara plana del tajeo."""
    Q = np.c_[(c.P - c.o) @ c.e1, (c.P - c.o) @ c.e2]
    a, b = Q.min(0), Q.max(0)
    o = []
    for k, u in enumerate(a[0] + _centrado(b[0] - a[0], s)):
        for v in a[1] + _centrado(b[1] - a[1], s):
            if (c.A @ [u, v] <= c.b + 1e-9).all():
                p = c.o + u * c.e1 + v * c.e2
                o.append((p, p + c.w * L))
    return o


def anclajes_fila(t, g):
    """Abanicos de cables hacia la caja techo desde cada galería en veta."""
    o, f, w = [], g.fila, g.cara.w
    u = np.array([-math.cos(math.radians(t.buz)), 0, math.sin(math.radians(t.buz))])
    ang = np.radians(np.linspace(-35, 35, min(f.n, 7)))
    for z in g.niv:
        for y in _centrado(t.L, f.s):
            p = np.array([-z * t.cot + t.w, y, z])
            o += [(p, p + (w * math.cos(a) + u * math.sin(a)) * f.L) for a in ang]
    return o


def anclajes_nudo(i):
    k = [(0., 0.)] if i.nc % 2 else []
    m = i.nc - len(k)
    k += [(i.r * .7 * math.cos(2 * math.pi * q / m + .4), i.r * .7 * math.sin(2 * math.pi * q / m + .4)) for q in range(m)]
    return [(np.array([i.p[0] + a, i.p[1] + b, i.z]), np.array([i.p[0] + a, i.p[1] + b, i.z + i.L])) for a, b in k]


# ================================================================ trazas
def segmentos(Ps, v, c):
    """Cortes de los polígonos convexos Ps con los planos v·X = c (lista de constantes)."""
    o, c = [], np.atleast_1d(np.asarray(c, float))
    for P in Ps:
        P = np.asarray(P, float)
        s = P @ v
        q = c[(c > s.min() + 1e-9) & (c < s.max() - 1e-9)]
        for k in q:
            X = [P[i] + (P[(i + 1) % len(P)] - P[i]) * (k - s[i]) / (s[(i + 1) % len(P)] - s[i]) for i in range(len(P)) if (s[i] - k) * (s[(i + 1) % len(P)] - k) < 0]
            if len(X) >= 2:
                o.append((X[0], X[1]))
    return o


def paneles(l, a, b):
    """La superficie de la labor entre a y b, en cuadriláteros."""
    return [[punto(l, a, *l.C[i]), punto(l, a, *l.C[i + 1]), punto(l, b, *l.C[i + 1]), punto(l, b, *l.C[i])] for i in range(len(l.C) - 1)]


def trazas(Ps, j, maximo=22):
    """Trazas de una familia con su espaciamiento, o la de una falla. Devuelve (segmentos, espaciamiento dibujado)."""
    if j.D is not None:
        return segmentos(Ps, j.v, [j.D]), None
    s = np.concatenate([np.asarray(P) @ j.v for P in Ps])
    e = max(j.s or 1.0, (s.max() - s.min()) / maximo)
    return segmentos(Ps, j.v, np.arange(math.ceil(s.min() / e), math.floor(s.max() / e) + 1) * e + 1e-4), e


# ================================================================ lo que se muestra
def principales(R, req):
    """La cuña que manda en cada superficie; si todas son estables, la más pesada."""
    o, v = [], set()
    for g in R.G:
        por = {}
        for k in g.cunas:
            por.setdefault((k.elem, k.cara, k.tramo), []).append(k)
        for q, W in por.items():
            mal = [k for k in W if k.fs < req]
            k = mal[0] if mal else max(W, key=lambda k: k.peso)
            i = (*q, *k.planos)
            if i not in v:
                v.add(i)
                o.append((g, k))
    return o


def solido(k):
    """Vértices y triángulos de la cuña. En los techos en bóveda llega hasta el arco."""
    P, a = k.P, k.ap
    if k.c.arco is None:
        return np.r_[P, a[None]], [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    n, V, T = 8, [], []
    baja = lambda q: q - Z * _caida(k.c, q)[:, None]
    B = [((n - i - j) * P[0] + i * P[1] + j * P[2]) / n for i in range(n + 1) for j in range(n + 1 - i)]
    ix = {}
    for i in range(n + 1):
        for j in range(n + 1 - i):
            ix[i, j] = len(ix)
    V = list(baja(np.array(B)))
    for i in range(n):
        for j in range(n - i):
            T.append((ix[i, j], ix[i + 1, j], ix[i, j + 1]))
            if i + j < n - 1:
                T.append((ix[i + 1, j], ix[i + 1, j + 1], ix[i, j + 1]))
    m = len(V)
    V.append(a)
    for u, w in ((0, 1), (1, 2), (2, 0)):
        E = np.array([P[u] + (P[w] - P[u]) * q / n for q in range(n + 1)])
        b = len(V)
        V += list(E) + list(baja(E))
        for q in range(n):
            T += [(b + q, b + q + 1, m), (b + q, b + q + 1, b + n + 1 + q), (b + q + 1, b + n + 2 + q, b + n + 1 + q)]
    return np.array(V), T


def bordes(k):
    V = k.P - Z * (_caida(k.c, k.P)[:, None])
    o = [(V[i], V[(i + 1) % 3]) for i in range(3)] if k.c.arco is None else []
    if k.c.arco is not None:
        for i in range(3):
            E = np.array([k.P[i] + (k.P[(i + 1) % 3] - k.P[i]) * q / 8 for q in range(9)])
            E = E - Z * _caida(k.c, E)[:, None]
            o += list(zip(E[:-1], E[1:]))
    return o + [(p, k.ap) for p in V]


def anclajes(t, g):
    """[(boca, punta)] del sostenimiento elegido para el grupo."""
    if getattr(g, "fila", None):
        return anclajes_fila(t, g)
    if not g.sol:
        return []
    return anclajes_labor(g, g.sol.s, g.sol.L) if g.l else anclajes_cara(g.cara, g.sol.s, g.sol.L)
