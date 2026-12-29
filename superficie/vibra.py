"""Vibraciones y onda aérea de voladuras de superficie. Sin Streamlit. Distancias en m, cargas en kg, PPV en mm/s."""
import math

import numpy as np

from superficie import motor as M
from superficie.motor import N

FT, LB = .3048, .45359237
NORMAS = {
    "us": "USBM RI 8507 (vivienda)", "os": "OSMRE 30 CFR 816.67 (por distancia)", "d1": "DIN 4150-3 (industrial)", "d2": "DIN 4150-3 (vivienda)",
    "d3": "DIN 4150-3 (sensible)", "ta": "Talud: sin fracturar roca intacta (Bauer y Calder)", "pr": "Límite propio"}
# Bauer y Calder 1971
DANO_TALUD = [(250, "Sin fractura de la roca intacta"), (635, "Descostre leve por tracción"), (2540, "Tracción fuerte y algo de grietas radiales"),
              (math.inf, "Rotura completa del macizo")]
# 30 CFR 816.67(d): distancia en pies, PPV en pulg/s y distancia escalada en pie/lb^0.5
OSM = [(300, 1.25, 50), (5000, 1.00, 55), (math.inf, .75, 65)]


def osm(D):
    """Límite de PPV (mm/s) y distancia escalada mínima sin sismógrafo (m/kg^0.5) para la distancia D (m)."""
    _, v, d = next(f for f in OSM if D / FT <= f[0])
    return v * 25.4, d * FT / math.sqrt(LB)


def limite(norma, f, D, propio=None):
    if norma == "os":
        return osm(D)[0]
    if norma == "ta":
        return 250.
    if norma == "pr":
        return propio if propio and propio > 0 else math.nan
    return M.limite(norma, f)


def efecto_talud(v):
    return next(t for u, t in DANO_TALUD if v <= u)


# ---------------------------------------------------------------- geometría en planta (X = a lo largo del frente, Y = hacia la cara libre)
def planta(R):
    return np.array([(h.y, -h.x) for h in R.todos], float), np.array([h.t.Q for h in R.todos], float), np.array([h.ms for h in R.todos], float)


def ubicar(R, D, az, az_salida):
    """Punto en la dirección `az` cuyo taladro más próximo está a D metros."""
    P, _, _ = planta(R)
    c, g = P.mean(0), math.radians(az - az_salida)
    u = np.array([math.sin(g), math.cos(g)])
    a, b = 0., D + 2 * np.linalg.norm(P - c, axis=1).max() + 1
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if np.linalg.norm(P - c - u * m, axis=1).min() < D else (a, m)
    return c + u * b


# ---------------------------------------------------------------- ley de atenuación
def ajuste(reg, exp=.5):
    """reg: [(distancia, kg, ppv)]. Devuelve K medio, n, R², K al 95 % y el rango de distancias escaladas."""
    d = np.array([r for r in reg if all(np.isfinite(r)) and min(r) > 0], float).reshape(-1, 3)
    if len(d) < 3:
        return None
    sd = d[:, 0] / d[:, 1] ** exp
    q = M.ajuste(np.c_[sd, np.ones(len(d)), d[:, 2]])
    return None if not q or q.n <= 0 else q.con(sd=sd, v=d[:, 2], lo=float(sd.min()), hi=float(sd.max()), exp=exp)


def aire(D, Q, Ka=20., a=1.45):
    """Sobrepresión en dB(L): P = Ka·(D/Q^⅓)^−a en kPa, con referencia de 20 µPa (forma de AS 2187.2)."""
    P = Ka * (D / Q ** (1 / 3)) ** -a
    return 20 * math.log10(P * 1000 / 20e-6)


def q_aire(D, dB, Ka=20., a=1.45):
    P = 20e-6 * 10 ** (dB / 20) / 1000
    return (D * (P / Ka) ** (1 / a)) ** 3


# ---------------------------------------------------------------- onda elemental y superposición
DT = 1.0                                                          # ms


def semilla(f=15., ciclos=2.5):
    """Onda elemental sintética: seno amortiguado, normalizado a pico 1."""
    t = np.arange(0, 1000 * 5 * ciclos / f, DT) / 1000
    v = np.sin(2 * math.pi * f * t) * np.exp(-t * f / ciclos * 2)
    return v / np.abs(v).max()


def semilla_registro(t, v):
    """Onda medida de un solo taladro, remuestreada a 1 ms, sin desplazamiento de cero y con pico 1."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    k = np.isfinite(t) & np.isfinite(v)
    t, v = t[k], v[k]
    if len(t) < 8 or np.any(np.diff(t) <= 0):
        raise ValueError("La onda necesita al menos 8 filas con el tiempo creciente.")
    v = v - np.median(v)
    w = np.interp(np.arange(t[0], t[-1] + DT / 2, DT), t, v)
    if not np.abs(w).max() > 0:
        raise ValueError("La onda no tiene variación.")
    if len(w) > 5000:
        raise ValueError("La onda dura más de 5 s: recórtala o revisa que el tiempo esté en ms.")
    return w / np.abs(w).max()


def _llegadas(R, p, K, n, cs, ms=None):
    P, Q, t = planta(R)
    r = np.maximum(np.hypot(*(P - p).T), 1.)
    k = Q > 0
    A = K * (r[k] / np.sqrt(Q[k])) ** -n
    return A, (t if ms is None else ms)[k], r[k] / cs * 1000


def onda(A, t, w):
    """Suma lineal de ondas iguales con amplitud A y llegada t (ms)."""
    t = t - t.min()
    m = int(math.ceil(t.max() / DT)) + 2
    i = np.floor(t / DT).astype(int)
    g = t / DT - i
    x = np.bincount(i, A * (1 - g), m) + np.bincount(i + 1, A * g, m)
    k = m + len(w) - 1
    N2 = 1 << (k - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, N2) * np.fft.rfft(w, N2), N2)[:k]


def simular(R, p, K, n, w, cs=2500., disp=1.5, veces=60, azar=1, ms=None):
    """Superposición con dispersión de los detonadores (% del tiempo nominal, desviación estándar)."""
    A, t, viaje = _llegadas(R, p, K, n, cs, ms)
    g, pk = np.random.default_rng(azar), []
    base = onda(A, t + viaje, w)
    for _ in range(veces):
        pk.append(np.abs(onda(A, np.maximum(t * (1 + disp / 100 * g.standard_normal(len(t))), 0) + viaje, w)).max())
    F = np.abs(np.fft.rfft(base, 8192))
    fr = np.fft.rfftfreq(8192, DT / 1000)
    k = int(np.searchsorted(fr, 2.))
    return N(onda=base, pico=float(np.abs(base).max()), p50=float(np.percentile(pk, 50)), p90=float(np.percentile(pk, 90)), uno=float(A.max()),
             fdom=float(fr[k:][F[k:].argmax()]), fr=fr[k:], F=F[k:])                # bajo 2 Hz es artefacto de la onda sintética


def barrido(R, p, K, n, w, trbs, trfs, cs=2500., disp=1.5, veces=6):
    """PPV (percentil 90 aproximado: media + 1.28 desviaciones) para cada par de retardos."""
    Z, q = np.zeros((len(trfs), len(trbs))), R.p
    for j, a in enumerate(trbs):
        for i, b in enumerate(trfs):
            hs, pc = [h.con() for h in R.hs], [h.con() for h in R.pc]
            M.tiempos(hs, q.con(trb=float(a), trf=float(b)), pc)
            ms = np.array([h.ms for h in hs + pc], float)
            A, t, v = _llegadas(R, p, K, n, cs, ms)
            g = np.random.default_rng(7)
            x = [np.abs(onda(A, np.maximum(t * (1 + disp / 100 * g.standard_normal(len(t))), 0) + v, w)).max() for _ in range(veces)]
            Z[i, j] = np.mean(x) + 1.28 * np.std(x)
    return Z


def radios_dano(R):
    """Radio (m) hasta el que un taladro de producción supera cada umbral de Bauer y Calder, con Holmberg–Persson."""
    p, pc = R.p, R.p.st * R.p.vp / R.p.E
    return [(u, M.radio_dano(p, R.t, u / pc)) for u, _ in DANO_TALUD[:-1]] if R.t.segs else []


# ---------------------------------------------------------------- onda elemental a partir de una voladura completa
def leer_registro(tb):
    """Tabla con tiempo (ms) y una o más componentes (mm/s) → (paso de 1 ms, matriz componente × tiempo), sin desplazamiento de cero."""
    d = np.asarray(tb, float)
    d = d[np.isfinite(d[:, :2]).all(1)]
    if len(d) < 16 or np.any(np.diff(d[:, 0]) <= 0):
        raise ValueError("el registro necesita al menos 16 filas con el tiempo creciente")
    t = np.arange(d[0, 0], d[-1, 0], DT)
    if len(t) > 30000:
        raise ValueError("el registro dura más de 30 s; revisa que el tiempo esté en ms")
    v = np.array([np.interp(t, d[:, 0], np.nan_to_num(d[:, c])) for c in range(1, min(d.shape[1], 4))])
    return v - np.median(v, 1, keepdims=True)


def _peine(A, t, m):
    x = t - t.min()
    i = np.floor(x / DT).astype(int)
    g = x / DT - i
    return np.bincount(i, A * (1 - g), m)[:m] + np.bincount(i + 1, A * g, m)[:m]


def extraer(R, est, n, cs=2500., dur=400., reg=.002):
    """Onda de un solo taladro a partir de voladuras completas, por mínimos cuadrados: la onda de `dur` ms que, sumada con los tiempos,
    cargas y distancias del diseño, mejor reproduce los registros (ecuaciones de Toeplitz con una regularización `reg`).

    est: [N(v=matriz componente × tiempo, xy=posición)]. Las llegadas llevan amplitud (D/√Q)^−n, así que la amplitud de la onda es la K de un
    solo taladro. Busca sola el desfase de cada equipo. Devuelve también la comprobación: la onda sumada otra vez contra cada registro."""
    from scipy.linalg import solve_toeplitz
    k, nc = int(dur / DT), min(e.v.shape[0] for e in est)
    X = []
    for e in est:
        A, t, v = _llegadas(R, e.xy, 1., n, cs)
        t = t + v
        m = int(t.max() - t.min()) + 3
        L = m + e.v.shape[1] + 2 * k
        N2 = 1 << (L - 1).bit_length()
        c = np.fft.rfft(_peine(A, t, m), N2)
        V = np.fft.rfft(e.v[:nc], N2, 1)
        ac = np.fft.irfft(np.abs(c) ** 2, N2)[:k]
        X.append(N(c=c, N2=N2, ac=ac, x=np.fft.irfft(V * c.conj(), N2, 1), nt=e.v.shape[1], m=m))

    def corte(q, lag):
        return np.take(q.x, np.arange(lag, lag + k), axis=1, mode="wrap")

    def resolver(q, lag):
        ac = q.ac.copy()
        ac[0] *= 1 + reg
        b = corte(q, lag)
        s = solve_toeplitz(ac, b.T).T
        return s, float((s * b).sum())
    for q in X:                                                  # desfase propio: el que explica más energía del registro
        lags = range(-k // 2, max(1, q.nt), 8)
        l0 = max(lags, key=lambda i: resolver(q, i)[1])
        q.lag = max(range(l0 - 8, l0 + 9, 2), key=lambda i: resolver(q, i)[1])
    ref = resolver(X[0], X[0].lag)[0]
    for q in X[1:]:                                              # la misma onda en todos: se corrige la diferencia de inicio
        s = resolver(q, q.lag)[0]
        x = sum(np.correlate(a, b, "full") for a, b in zip(s, ref))
        d = int(np.argmax(x)) - (k - 1)
        q.lag = max(range(q.lag + d - 6, q.lag + d + 7), key=lambda i: float((corte(q, i) * ref).sum()))
    ac, B = sum(q.ac for q in X), sum(corte(q, q.lag) for q in X)
    ac = ac.copy()
    ac[0] *= 1 + reg
    s = solve_toeplitz(ac, B.T).T
    pvs = np.sqrt((s ** 2).sum(0))
    o = N(w=s / pvs.max(), K=float(pvs.max()), comp=[])
    for e, q in zip(est, X):
        y = np.fft.irfft(np.fft.rfft(s, q.N2, 1) * q.c, q.N2, 1)
        y = np.take(y, np.arange(-q.lag, -q.lag + q.nt), axis=1, mode="wrap")
        v = e.v[:nc]
        o.comp.append(N(v=v, y=y, r=float((v * y).sum() / math.sqrt((v ** 2).sum() * (y ** 2).sum())), pv=float(np.sqrt((v ** 2).sum(0)).max()), py=float(np.sqrt((y ** 2).sum(0)).max())))
    return o


def mapa_ppv(R, K, n, w, lado, cs=2500., m=41):
    """Pico de la suma de ondas en una cuadrícula en planta. w: onda (o componentes × tiempo) con pico 1."""
    W = np.atleast_2d(w)
    P, _, _ = planta(R)
    c = P.mean(0)
    x, y = np.linspace(c[0] - lado, c[0] + lado, m), np.linspace(c[1] - lado, c[1] + lado, m)
    Z = np.full((m, m), np.nan)
    for i, b in enumerate(y):
        for j, a in enumerate(x):
            q = np.array([a, b])
            if np.hypot(*(P - q).T).min() < 5:
                continue
            A, t, v = _llegadas(R, q, K, n, cs)
            Z[i, j] = np.sqrt(sum(onda(A, t + v, s) ** 2 for s in W)).max()
    return x, y, Z


def deformacion_muro(v, altura, f, amp=1.2):
    """Deformación de corte global de un edificio (microdeformaciones): desplazamiento del último piso, PPV·amp/(2πf), entre la altura (Dowding y otros, 2015). v en mm/s."""
    return v * amp / (2 * math.pi * f) / (altura * 1000) * 1e6
