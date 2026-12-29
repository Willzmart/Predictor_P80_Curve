"""Zona dañada alrededor de la labor con la PPV de Holmberg–Persson, para pasarla al sostenimiento."""
import math

import numpy as np
from shapely.geometry import Polygon

from core import energy as en


def perfil(contorno, seg, y, umbrales, K, alpha, n=72, rmax=6.0, paso=0.05):
    """Penetración (m) de cada umbral de PPV, medida hacia afuera desde el contorno de proyecto en la sección y.

    No descuenta el efecto de las fallas (resultado del lado seguro) y usa la envolvente de los taladros."""
    pol = Polygon(contorno)
    ring = pol.exterior
    s = (np.arange(n) + 0.5) * ring.length / n
    P = np.array([ring.interpolate(v).coords[0] for v in s])
    T = np.array([ring.interpolate((v + 0.01) % ring.length).coords[0] for v in s]) - \
        np.array([ring.interpolate((v - 0.01) % ring.length).coords[0] for v in s])
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.c_[T[:, 1], -T[:, 0]] * (1 if ring.is_ccw else -1)
    r = np.arange(0, rmax + 1e-9, paso)
    X = P[:, None, :] + N[:, None, :] * r[None, :, None]
    Q = np.c_[X[..., 0].ravel(), np.full(X[..., 0].size, y), X[..., 1].ravel()]
    V = en.hp_ppv(Q, seg, K, alpha).reshape(n, len(r)) if len(seg["L"]) else np.zeros((n, len(r)))
    pen = [np.array([r[np.nonzero(v >= u)[0][-1]] if (v >= u).any() else 0.0 for v in V]) for u in umbrales]
    zona = np.where(N[:, 1] > 0.5, "Techo", np.where(N[:, 1] < -0.5, "Piso", np.where(N[:, 0] > 0, "Hastial derecho",
                                                                                     "Hastial izquierdo")))
    return dict(P=P, N=N, pen=pen, zona=zona, tope=rmax)


def resumen(pf, i):
    """Penetración máxima del umbral i por zona."""
    return {z: float(pf["pen"][i][pf["zona"] == z].max()) if (pf["zona"] == z).any() else 0.0
            for z in ("Techo", "Hastial derecho", "Hastial izquierdo", "Piso")}


def seccion_excavada(ancho, alto, rot, medida=0.0):
    """Sección que debe sostenerse: proyecto + sobrerotura (la mayor entre la estimada y la medida en campo)."""
    m = lambda z: max(rot.get(z, 0.0), medida)
    return ancho + m("Hastial derecho") + m("Hastial izquierdo"), alto + m("Techo")


def ajuste_campo_cercano(reg):
    """K y α de Holmberg–Persson desde registros (ppv mm/s, carga lineal kg/m, longitud m, distancia perpendicular m).

    Regresión log–log de la PPV contra q/R·2·atan(L/2R), con el geófono frente al centro de la carga."""
    d = np.array([r for r in reg if all(np.isfinite(r)) and min(r) > 0], float).reshape(-1, 4)
    if len(d) < 3:
        return None
    v, q, L, R = d.T
    X, Y = np.log(q / R * 2 * np.arctan(L / (2 * R))), np.log(v)
    sxx = ((X - X.mean()) ** 2).sum()
    if sxx < 1e-9:
        return None
    a = float(((X - X.mean()) * (Y - Y.mean())).sum() / sxx)
    b = float(Y.mean() - a * X.mean())
    st = float(((Y - Y.mean()) ** 2).sum())
    r2 = 1 - float(((Y - b - a * X) ** 2).sum()) / st if st > 0 else 1.0
    return dict(K=math.exp(b), alpha=a, r2=r2, n=len(d), rmin=float(R.min()), rmax=float(R.max()))


def ajuste_devine(reg, exp=0.5):
    """K y β de PPV = K·(D/Q^exp)^(−β) desde (ppv, carga kg, distancia m)."""
    d = np.array([r for r in reg if all(np.isfinite(r)) and min(r) > 0], float).reshape(-1, 3)
    if len(d) < 3:
        return None
    v, q, D = d.T
    X, Y = np.log(D / q ** exp), np.log(v)
    sxx = ((X - X.mean()) ** 2).sum()
    if sxx < 1e-9:
        return None
    b = float(((X - X.mean()) * (Y - Y.mean())).sum() / sxx)
    a = float(Y.mean() - b * X.mean())
    st = float(((Y - Y.mean()) ** 2).sum())
    return dict(K=math.exp(a), beta=-b, r2=1 - float(((Y - a - b * X) ** 2).sum()) / st if st > 0 else 1.0, n=len(d),
                dmin=float(D.min()), dmax=float(D.max()))


# ---------------------------------------------------------------- daño empírico de una columna: Holmberg–Persson, Heelan y energía
def columna(d_mm, dc_mm, rho, vod, L, en=3.8):
    """Taladro de d_mm con carga de diámetro dc_mm: kg/m y presión en la pared (Pa), con la expansión isotérmica de NIOSH."""
    from nucleo import fem
    ro, dc = rho * 1000, min(dc_mm, d_mm)
    pb = fem.presion_taladro(ro, vod, (dc / d_mm) ** 2)
    return dict(d=d_mm / 1000, q=ro * math.pi * (dc / 1000) ** 2 / 4, pb=pb, vod=vod, L=L, en=en)


def triturado(c, E, nu, ucs):
    """Radio triturado (m) de Esen, Onederra y Bilgin (2003): rc = 0.812·r0·CZI^0.219, con 92 ensayos en concreto. E dinámico en Pa, ucs en Pa."""
    czi = c["pb"] ** 3 / (E / (1 + nu) * ucs ** 2)
    return c["d"] / 2 * max(1., .812 * czi ** .219)


def hp_columna(c, r, z, K, a):
    """PPV (mm/s) en el punto a r metros del eje y a la altura z desde el fondo de la carga."""
    r = np.maximum(r, c["d"] / 2)
    return K * np.maximum(c["q"] / r * (np.arctan((c["L"] - z) / r) + np.arctan(z / r)), 1e-12) ** a


def energia_columna(c, r, z, rho_r):
    """Kleine: MJ/t alrededor de la carga."""
    r = np.maximum(r, c["d"] / 2)
    A, B = -z, c["L"] - z
    return .75 / math.pi * c["q"] * c["en"] / rho_r / r ** 2 * (B / np.hypot(r, B) - A / np.hypot(r, A))


def heelan(c, r, z, cp, cs, mu, subida=.1, n=6):
    """PPV (mm/s) con la solución de Heelan (1953) para un cilindro corto, sumada a lo largo de la carga con la VOD (cebo al fondo).

    Presión p(t) = Pb·(e·b/n)ⁿ·tⁿ·e^(−bt), con subida = n/b en ms. Ondas P y S de campo lejano:
        vP = a²·dL·(1 − 2·(cs/cp)²·cos²φ)·p̈(t − R/cp)/(4·μ·cp·R)        vS = a²·dL·sen 2φ·p̈(t − R/cs)/(4·μ·cs·R)"""
    r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
    f = r.shape
    r, z = np.maximum(r.ravel(), c["d"] / 2), z.ravel()
    tr, a = subida / 1000, c["d"] / 2
    b = n / tr
    m = max(4, min(60, int(math.ceil(c["L"] / min(.25, cs * tr / 3)))))
    dL = c["L"] / m
    dt = tr / 24
    x = np.arange(0, int(6 * tr / dt)) * dt
    pp = c["pb"] * (math.e * b / n) ** n * np.exp(-b * x) * (n * (n - 1) * x ** (n - 2) - 2 * n * b * x ** (n - 1) + b * b * x ** n)
    pp = np.r_[0, pp, 0].astype(np.float32)                      # índice 0 y último: fuera del pulso
    zi = (np.arange(m) + .5) * dL
    R = np.hypot(r[:, None], z[:, None] - zi)
    co, se = (z[:, None] - zi) / R, r[:, None] / R
    tp, ts = zi / c["vod"] + R / cp, zi / c["vod"] + R / cs
    t0, t1 = tp.min(1), ts.max(1) + 5 * tr
    nt = int(min(1000, max(120, math.ceil((t1 - t0).max() / (tr / 9)))))     # al menos 9 muestras por tiempo de subida
    s = np.linspace(0, 1, nt)
    vr, vz = (np.zeros((len(r), nt), np.float32) for _ in range(2))
    k0 = a * a * dL / (4 * mu)
    for i in range(m):
        t = t0[:, None] + (t1 - t0)[:, None] * s
        for ll, v, amp, dr, dz in ((tp[:, i], cp, 1 - 2 * (cs / cp) ** 2 * co[:, i] ** 2, se[:, i], co[:, i]), (ts[:, i], cs, 2 * se[:, i] * co[:, i], co[:, i], -se[:, i])):
            j = np.clip(((t - ll[:, None]) / dt).astype(np.int64) + 1, 0, len(pp) - 1)
            g = pp[j] * (k0 * amp / (v * R[:, i]))[:, None].astype(np.float32)
            vr += g * dr[:, None].astype(np.float32)
            vz += g * dz[:, None].astype(np.float32)
    return np.sqrt((vr ** 2 + vz ** 2).max(1)).reshape(f) * 1000


def alcance(f, u, r0, r1=60.):
    """Mayor distancia a la que f(r) sigue sobre u."""
    x = np.geomspace(max(r0, .02), r1, 240)
    k = np.nonzero(f(x) >= u)[0]
    return float(x[k[-1]]) if len(k) else 0.
