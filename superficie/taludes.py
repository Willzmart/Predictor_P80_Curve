"""Estabilidad y sostenimiento de taludes. Sin Streamlit. Unidades: m, kN, kPa, grados. Vectores [Este, Norte, Arriba].

El talud tiene altura H, buza `tal` hacia el azimut `az` y su coronación es horizontal. La fuerza de los anclajes actúa como carga activa:
reduce la fuerza que desliza y aumenta la normal, igual que en el módulo de voladura.
"""
import math

import numpy as np

from superficie.motor import N, deg, dif_az, normal, rad

GW = 9.81
# FS estático, FS dinámico, según Wesseloo y Read (en Read y Stacey 2009). Se toma el extremo alto de cada rango.
CRITERIO = {"Banco": {k: (1.1, None) for k in ("Baja", "Media", "Alta")},
            "Interrampa": {"Baja": (1.2, 1.0), "Media": (1.2, 1.0), "Alta": (1.3, 1.1)},
            "Global": {"Baja": (1.3, 1.0), "Media": (1.3, 1.05), "Alta": (1.5, 1.1)}}


# ---------------------------------------------------------------- rotura plana
def plana(d, phi, c, H, tal, g, agua=0., grieta=False, kh=0., T=0., eta=10.):
    """Hoek y Bray por metro de talud. agua = fracción de la altura del plano (o de la grieta) con agua. T en kN/m."""
    s, f, tp = rad(d), rad(tal), math.tan(rad(phi))
    r = math.sqrt(math.tan(s) / math.tan(f)) if d < tal else 1.
    z = H * (1 - r) if grieta else 0.
    b = H * (math.sqrt(1 / math.tan(s) / math.tan(f)) - 1 / math.tan(f)) if grieta else 0.
    A = (H - z) / math.sin(s)
    W = .5 * g * H * H * ((1 - (z / H) ** 2) / math.tan(s) - 1 / math.tan(f))
    if grieta:
        zw = agua * z
        U, V = .5 * GW * zw * A, .5 * GW * zw ** 2
    else:                                                         # sin grieta: presión triangular, máxima a media altura y nula al pie
        hw = agua * H
        U, V = .25 * GW * hw ** 2 / math.sin(s), 0.
    e = s + rad(eta)
    Nn = W * (math.cos(s) - kh * math.sin(s)) - U - V * math.sin(s) + T * math.sin(e)
    S = W * (math.sin(s) + kh * math.cos(s)) + V * math.cos(s) - T * math.cos(e)
    R = c * A + max(Nn, 0) * tp
    return N(FS=R / S if S > 1e-9 else math.inf, W=W, A=A, U=U, V=V, z=z, b=b, S=S, R=R)


# ---------------------------------------------------------------- cuña
def geometria_cuna(u, v, H, tal, az, largo=math.inf):
    """Tetraedro que forman dos planos, la cara y la coronación, con la línea de intersección saliendo por el pie."""
    n1, n2, nf = normal(u.d, u.a), normal(v.d, v.a), normal(tal, az)
    l = np.cross(n1, n2)
    if np.linalg.norm(l) < .15:
        return None
    l = l / np.linalg.norm(l)
    l = -l if l[2] > 0 else l
    if l[2] > -.05:
        return None
    a, b = np.cross(n1, nf), np.cross(n2, nf)
    if min(abs(a[2]), abs(b[2])) < 1e-3:
        return None
    A, B, C = a * H / a[2], b * H / b[2], l * H / l[2]
    o = np.array([math.sin(rad(az)), math.cos(rad(az)), 0])
    if C @ o >= -H / math.tan(rad(tal)) - 1e-6:                   # la línea no queda detrás de la cara
        return None
    k = min(1., largo / max(np.linalg.norm(A - B), 1e-9))
    A, B, C = A * k, B * k, C * k
    vol = abs(np.dot(A, np.cross(B, C))) / 6
    cen = (A + B + C) / 4
    m1, m2 = n1 * np.sign(cen @ n1), n2 * np.sign(cen @ n2)       # normales hacia el bloque
    if m1[2] < -1e-9 and m2[2] < -1e-9:
        return None
    return N(A=A, B=B, C=C, l=l, V=vol, h=H * k, n1=m1, n2=m2, A1=np.linalg.norm(np.cross(A, C)) / 2, A2=np.linalg.norm(np.cross(B, C)) / 2,
             cara=np.linalg.norm(np.cross(A, B)) / 2, k=k, largo=float(np.linalg.norm(A - B)), pl=deg(math.asin(-l[2])),
             tr=(deg(math.atan2(l[0], l[1])) + 360) % 360)


def cuna(G, u, v, g, az, agua=0., kh=0., T=0., eta=10.):
    """Equilibrio límite 3D de la cuña. T = fuerza total de anclaje (kN), hacia el macizo y `eta` bajo la horizontal."""
    o = np.array([math.sin(rad(az)), math.cos(rad(az)), 0])
    F = np.array([0, 0, -G.V * g]) + o * kh * G.V * g + T * (-o * math.cos(rad(eta)) - np.array([0, 0, math.sin(rad(eta))]))
    p = GW * agua * G.h / 6                                       # presión media de Hoek y Bray para fisuras llenas
    U1, U2 = p * G.A1, p * G.A2
    t1, t2 = math.tan(rad(u.phi)), math.tan(rad(v.phi))
    X = np.linalg.solve(np.c_[G.n1, G.n2, -G.l], -F)
    N1, N2, S = X[0] - U1, X[1] - U2, X[2]
    modo = "por la intersección"
    if N1 >= 0 and N2 >= 0:
        R = u.c * G.A1 + N1 * t1 + v.c * G.A2 + N2 * t2
    else:
        F2 = F + U1 * G.n1 + U2 * G.n2
        ops = []
        for q, n, a, t in ((v, G.n2, G.A2, t2), (u, G.n1, G.A1, t1)):
            Nn = -F2 @ n
            s = F2 + Nn * n                                       # componente que desliza sobre ese plano
            otro = G.n1 if q is v else G.n2
            if Nn > 0 and s @ otro >= -1e-9 and s[2] < 0:         # desliza hacia abajo y se separa del otro plano
                ops.append((q.c * a + Nn * t, float(np.linalg.norm(s)), f"sobre {q.n}"))
        if not ops:
            if F2 @ G.n1 >= 0 and F2 @ G.n2 >= 0:                 # la resultante despega el bloque de los dos planos
                return N(FS=0., S=float(np.linalg.norm(F2)), modo="separación por agua", N1=N1, N2=N2)
            return N(FS=math.inf, S=0., modo="sin movimiento posible", N1=N1, N2=N2)
        R, S, modo = min(ops, key=lambda q: q[0] / max(q[1], 1e-9))
    return N(FS=R / S if S > 1e-9 else math.inf, S=S, R=R, modo=modo, N1=N1, N2=N2)


def fuerza(f, FSo, T0=1.):
    """Menor T con f(T) ≥ FSo. None si los anclajes no pueden lograrlo."""
    if f(0.) >= FSo:
        return 0.
    b = T0
    for _ in range(40):
        if f(b) >= FSo:
            break
        b *= 1.7
    else:
        return None
    a = 0.
    for _ in range(60):
        m = (a + b) / 2
        a, b = (a, m) if f(m) >= FSo else (m, b)
    return b


def mecanismos(P, az, tal, H, g, agua=0., grieta=False, kh=0., FSo=1.2, eta=10., largo=None):
    """Planos, cuñas y vuelcos posibles, con su FS y la fuerza de anclaje para llegar a FSo. El más desfavorable va primero."""
    o, L = [], largo or 2 * H
    for k in P:
        if dif_az(k.a, az) <= 20 and 5 < k.d < tal:
            a = dict(d=k.d, phi=k.phi, c=k.c or 0, H=H, tal=tal, g=g, agua=agua, kh=kh, eta=eta)
            q = [plana(**a, grieta=x) for x in ((False, True) if grieta else (False,))]
            con = grieta and q[1].FS < q[0].FS
            r = q[1] if con else q[0]
            T = fuerza(lambda t: plana(**a, grieta=con, T=t).FS, FSo, max(r.W * .1, 1))
            o.append(N(tipo="Plana", n=k.n, FS=r.FS, W=r.W, T=T, area=H / math.sin(rad(tal)), grieta=con, z=r.z, r=r, k=k, u="por metro"))
        if dif_az(k.a, az + 180) <= 30 and 90 - k.d + k.phi <= tal:
            o.append(N(tipo="Vuelco", n=k.n, FS=math.nan, T=math.nan, k=k))
    for i, u in enumerate(P):
        for v in P[i + 1:]:
            G = geometria_cuna(u, v, H, tal, az, L)
            if G is None or math.cos(rad(dif_az(G.tr, az))) <= 0:
                continue
            u_, v_ = u.con(c=u.c or 0), v.con(c=v.c or 0)
            r = cuna(G, u_, v_, g, az, agua, kh, 0, eta)
            T = fuerza(lambda t: cuna(G, u_, v_, g, az, agua, kh, t, eta).FS, FSo, max(G.V * g * .1, 1))
            o.append(N(tipo="Cuña", n=f"{u.n} y {v.n}", FS=r.FS, W=G.V * g, T=T, area=G.cara, G=G, r=r, u="total", p=(u_, v_)))
    return sorted(o, key=lambda q: q.FS if math.isfinite(q.FS) else 1e9)


# ---------------------------------------------------------------- rotura circular
def hoek_brown(ucs, gsi, mi, D, g, H):
    """Hoek, Carranza-Torres y Corkum 2002, con σ3max para taludes. ucs en MPa; devuelve c en kPa y φ en grados."""
    mb, s = mi * math.exp((gsi - 100) / (28 - 14 * D)), math.exp((gsi - 100) / (9 - 3 * D))
    a = .5 + (math.exp(-gsi / 15) - math.exp(-20 / 3)) / 6
    k = (1 + a) * (2 + a)
    cm = ucs * (mb + 4 * s - a * (mb - 8 * s)) * (mb / 4 + s) ** (a - 1) / (2 * k)
    s3 = .72 * cm * (cm / (g * H / 1000)) ** -.91
    n = s3 / ucs
    q = 6 * a * mb * (s + mb * n) ** (a - 1)
    phi = deg(math.asin(q / (2 * k + q)))
    c = ucs * ((1 + 2 * a) * s + (1 - a) * mb * n) * (s + mb * n) ** (a - 1) / (k * math.sqrt(1 + q / k))
    return N(mb=mb, s=s, a=a, cm=cm, s3=s3, c=c * 1000, phi=phi)


def _circulos(H, tal, n):
    xt = H / math.tan(rad(tal))
    x0 = np.r_[0., -.15 * H, -.4 * H] if tal < 53 else np.r_[0.]
    x1 = xt + H * np.geomspace(.03, 2.2, n)
    h = np.linspace(.02, .55, n)                                  # flecha del arco respecto de la cuerda
    X0, X1, F = (q.ravel() for q in np.meshgrid(x0, x1, h, indexing="ij"))
    return X0, X1, F


def _bishop(X0, X1, F, H, tal, g, c, phi, ru, kh, ns=40, anc=None):
    """FS de Bishop simplificado para arcos definidos por salida (X0, 0), entrada (X1, H) y flecha relativa F."""
    Lc = np.hypot(X1 - X0, H)
    f = F * Lc
    Rr = (Lc ** 2 / 4 + f ** 2) / (2 * f)
    ux, uy = (X1 - X0) / Lc, H / Lc
    cx, cy = (X0 + X1) / 2 - uy * (Rr - f), H / 2 + ux * (Rr - f)
    ok = (cy >= H - 1e-9) & (Rr - f > -1e-9)
    t = (np.arange(ns) + .5) / ns
    x = X0[:, None] + (X1 - X0)[:, None] * t
    b = ((X1 - X0) / ns)[:, None]
    yb = cy[:, None] - np.sqrt(np.maximum(Rr[:, None] ** 2 - (x - cx[:, None]) ** 2, 0))
    yt = np.clip(x * math.tan(rad(tal)), 0, H)
    h = np.maximum(yt - yb, 0)
    W, sa = g * b * h, (x - cx[:, None]) / Rr[:, None]
    ca = np.sqrt(np.maximum(1 - sa ** 2, 1e-6))
    D = (W * sa).sum(1) + kh * (W * (cy[:, None] - (yt + yb) / 2)).sum(1) / Rr
    ok &= D > 1e-6
    tp = math.tan(rad(phi))
    X, E = (c * b + W * (1 - ru) * tp) * (h > 0), 0.
    if anc is not None:                                           # filas de anclaje: fuerza por metro donde cruzan el arco
        E = _anclajes_circulo(anc, cx, cy, Rr, H, tal, tp)
    FS = np.ones(len(X0)) * 1.2
    D = np.where(ok, D, 1)
    for _ in range(60):
        m = np.maximum(ca + sa * tp / FS[:, None], .2)
        nu = ((X / m).sum(1) + E) / D
        if np.nanmax(np.abs(nu - FS)) < 1e-5:
            break
        FS = np.maximum(nu, .05)
    return np.where(ok, nu, np.inf), cx, cy, Rr


def _anclajes_circulo(a, cx, cy, Rr, H, tal, tp):
    e, d = 0., np.array([math.cos(rad(a.eta)), -math.sin(rad(a.eta))])
    for y in a.filas:
        p = np.array([y / math.tan(rad(tal)), y])
        qx, qy = p[0] - cx, p[1] - cy
        B, C = qx * d[0] + qy * d[1], qx ** 2 + qy ** 2 - Rr ** 2
        s = -B + np.sqrt(np.maximum(B ** 2 - C, 0))
        dentro = C < 0
        px = p[0] + d[0] * s
        al = np.arcsin(np.clip((px - cx) / Rr, -1, 1))
        libre = np.maximum(a.L - np.maximum(s, a.dano), 0)        # solo adhiere más allá del arco y de la zona dañada
        T = np.minimum(a.T, libre * a.tau) / a.sh * dentro
        e = e + T * (np.cos(al + rad(a.eta)) + np.sin(al + rad(a.eta)) * tp)
    return e


def circular(H, tal, g, c, phi, ru=0., kh=0., anc=None, n=16):
    """Círculo crítico por búsqueda en dos pasos."""
    X0, X1, F = _circulos(H, tal, n)
    FS, *_ = _bishop(X0, X1, F, H, tal, g, c, phi, ru, kh, 25, anc)
    i = int(np.argmin(FS))
    x0, x1, f = X0[i], X1[i], F[i]
    dx, df = .25 * H, .06
    xt = H / math.tan(rad(tal))
    for _ in range(4):
        a, b = np.meshgrid(np.maximum(x1 + np.linspace(-dx, dx, 13), xt + .01 * H), np.clip(f + np.linspace(-df, df, 13), .01, .6))
        a, b = np.r_[x1, a.ravel()], np.r_[f, b.ravel()]
        FS, cx, cy, Rr = _bishop(np.full(len(a), x0), a, b, H, tal, g, c, phi, ru, kh, 50, anc)
        i = int(np.argmin(FS))
        x1, f, dx, df = a[i], b[i], dx / 3, df / 3
    return N(FS=float(FS[i]), cx=float(cx[i]), cy=float(cy[i]), R=float(Rr[i]), x0=float(x0), x1=float(x1))


# ---------------------------------------------------------------- SMR
CLASES = [
    (91, "Ia", "Muy buena", "Ninguno"), (81, "Ib", "Muy buena", "Ninguno; desatado"),
    (71, "IIa", "Buena", "Ninguno o cuneta al pie o barrera; pernos puntuales"),
    (61, "IIb", "Buena", "Cuneta al pie o barrera; mallas; pernos puntuales o sistemáticos"),
    (51, "IIIa", "Regular", "Cuneta al pie y mallas; pernos puntuales o sistemáticos; shotcrete puntual"),
    (41, "IIIb", "Regular", "Pernos sistemáticos y anclajes; shotcrete sistemático; muro al pie o concreto dental; cuneta y mallas"),
    (31, "IVa", "Mala", "Anclajes; shotcrete sistemático; muro al pie; drenaje; o reexcavar"),
    (21, "IVb", "Mala", "Shotcrete reforzado; muro al pie; drenaje profundo; reexcavar"),
    (-99, "V", "Muy mala", "Reexcavar o muro de gravedad o anclado")]
F4 = {"Precorte (+10)": 10, "Voladura suave o buffer (+8)": 8, "Voladura normal o excavación mecánica (0)": 0, "Voladura deficiente (−8)": -8,
      "Talud natural (+15)": 15}


def _tramo(v, cortes, vals):
    return vals[next((i for i, c in enumerate(cortes) if v < c), len(cortes))]


def smr(rmr, k, az, tal, f4):
    """Romana 1985, el peor entre rotura plana y vuelco para una discontinuidad."""
    o = []
    A = dif_az(k.a, az)
    f1 = _tramo(A, (5, 10, 20, 30.0001), (1, .85, .7, .4, .15))
    f2 = _tramo(k.d, (20, 30, 35, 45), (.15, .4, .7, .85, 1))
    c = k.d - tal
    f3 = 0 if c > 10 else -6 if c > 0 else -25 if c == 0 else -50 if c >= -10 else -60
    o.append(N(tipo="Plana", f1=f1, f2=f2, f3=f3))
    A = dif_az(k.a, az + 180)
    f1, s = _tramo(A, (5, 10, 20, 30.0001), (1, .85, .7, .4, .15)), k.d + tal
    o.append(N(tipo="Vuelco", f1=f1, f2=1, f3=0 if s < 110 else -6 if s <= 120 else -25))
    q = min(o, key=lambda x: x.f1 * x.f2 * x.f3)
    v = rmr + q.f1 * q.f2 * q.f3 + f4
    cl = next(x for x in CLASES if v >= x[0] - .5)
    return q.con(n=k.n, smr=v, clase=cl[1], calidad=cl[2], medidas=cl[3])


# ---------------------------------------------------------------- anclajes
ACEROS = {"Barra 19 mm, grado 75": (19, 517), "Barra 22 mm, grado 75": (22, 517), "Barra 25 mm, grado 75": (25, 517), "Barra 32 mm, grado 75": (32, 517)}
TORON = 140 * 1.670                                               # kN de fluencia de un torón de 15.2 mm (140 mm², fy 1670 MPa)


def capacidad(nombre, toron=1, uso=.6):
    """Carga de trabajo (kN): fracción `uso` de la fluencia."""
    if nombre in ACEROS:
        d, fy = ACEROS[nombre]
        return uso * math.pi * d * d / 4 * fy / 1000
    return uso * TORON * toron


def tau_roca(ucs):
    """Adherencia última lechada–roca: 10 % de la UCS, con tope de 4 MPa. Punto de partida: debe validarse con arrancamiento."""
    return min(ucs / 10, 4.)


def bulbo(T, diam_mm, tau_mpa, fs=2., minimo=1.):
    """Largo del bulbo (m), con un mínimo constructivo."""
    return max(T * fs / (math.pi * diam_mm / 1000 * tau_mpa * 1000), minimo)


def malla(T_m2, cap, smax=4.):
    """Espaciamiento cuadrado sobre la cara para una demanda en kN/m²."""
    return min(math.sqrt(cap / T_m2), smax) if T_m2 > 0 else math.inf


def a_plano(y, m, tal, az, eta):
    """Distancia por el anclaje desde la cara, a la altura y, hasta la superficie de rotura del mecanismo m."""
    x = y / math.tan(rad(tal))                                    # hacia el macizo
    if m.tipo == "Plana":
        s = rad(m.k.d)
        # punto (x + t cosη, y − t senη) sobre y = x tanψ
        return max((y - x * math.tan(s)) / (math.cos(rad(eta)) * math.tan(s) + math.sin(rad(eta))), 0)
    o = np.array([math.sin(rad(az)), math.cos(rad(az)), 0])
    d = -o * math.cos(rad(eta)) - np.array([0, 0, math.sin(rad(eta))])
    G = m.G
    f = y / G.h if G.h else 0
    if not 0 < f < 1:
        return 0.
    o = 0.
    for k in np.linspace(.05, .95, 19):                           # el tramo más largo a lo ancho de la cuña a esa altura
        p = (G.A * k + G.B * (1 - k)) * f
        t = [q for q in (-(p @ n) / (d @ n) for n in (G.n1, G.n2) if abs(d @ n) > 1e-9) if q > 0]
        o = max(o, min(t) if t else 0.)
    return o


def filas(H, tal, s):
    """Alturas de las filas, con separación s medida sobre la cara."""
    dy = s * math.sin(rad(tal))
    n = max(1, int(math.floor((H - .3) / dy)))
    return [(H - (n - 1) * dy) / 2 + i * dy for i in range(n)]


# ---------------------------------------------------------------- bermas
def berma(Hb):
    """Ritchie modificado: ancho mínimo de la berma de retención."""
    return .2 * Hb + 4.5


def angulo_interrampa(Hb, cara, b, n=None):
    """De pie a pie (n = None) o de pie a cresta con n bancos."""
    h = Hb / math.tan(rad(cara))
    return deg(math.atan(Hb / (h + b))) if not n else deg(math.atan(n * Hb / (n * h + (n - 1) * b)))
