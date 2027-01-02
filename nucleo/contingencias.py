"""Contingencias de la malla subterránea: barreno atorado (taladro sin explosivo) y tiro cortado (taladro con explosivo).

Barreno atorado: se busca un taladro de reemplazo que no toque el barreno ni los taladros vecinos y se mide qué parte de la roca queda lejos de una carga.
Tiro cortado: nunca se proponen taladros nuevos. El RSSO (DS 024-2016-EM, art. 234) manda hacer detonar la carga fallada en el mismo taladro y prohíbe
perforar en sus vecindades; aquí solo se estima la roca que quedó, el burden real y el daño al dispararlo.

Fuentes: Navarro y otros (2019), desviación en frentes; Qiu y otros (2026), desviación en taladros largos y distancia al vacío (ecs. 4 a 7);
Katsabanis y Ghorbani (1995), falla de cargas y detonadores por el disparo vecino."""
import math

import numpy as np
from shapely import contains_xy
from shapely.geometry import MultiPoint, Point, Polygon

from core import energy as en

DESV_FRENTE = 0.05        # m/m, Navarro: 0.05 ± 0.02 en horizontal, 0.07 ± 0.03 en vertical, 0.11 ± 0.03 en 3D (5 taladros)
DESV_LARGO = 0.013        # m/m, Qiu: pico en 1.3 % con 110 mm (78 taladros) y 0.8 % con 165 mm (21 taladros)
K_SIMP, K_DESENS = 150 / 40, 330 / 40          # Katsabanis, granito con cargas de 40 mm: distancia / diámetro de la carga


# ---------------------------------------------------------------- geometría
def eje(r):
    return np.array([r["X0"], r["Y0"], r["Z0"]], float), np.array([r["ux"], r["uy"], r["uz"]], float)


def a_segmento(P, a, u, L):
    """Distancia de los puntos P (n,3) al tramo que sale de a, con dirección u y longitud L."""
    d = P - a
    s = np.clip(d @ u, 0, max(L, 0))
    return np.linalg.norm(d - s[:, None] * u, axis=1)


def _tramo(r):
    c = r["cargas"]
    return (min(x[0] for x in c), max(x[1] for x in c)) if len(c) else None


def muestra(res, holes, n=90, i0=None):
    """Puntos del plano de trabajo (cerca del fondo en frentes) dentro de la sección, y el área de cada uno.

    i0: taladro que interesa; en producción el plano pasa por su propio anillo o fila."""
    fr = en.plane_frame(res)
    pos = 0.85 * float(holes.L.median()) if res.labor == "Avance" else fr["default"]
    if i0 is not None and res.labor == "Producción" and fr["normal"] == 0:
        r = holes[holes.id == i0].iloc[0]
        pos = float(r.X0 + r.ux * r.L / 2)
    uu, vv, P = en.plane_grid(res, fr, pos, nx=n, margin=0.0)
    i, j = fr["axes"]
    ol = res.view2d.get("outline")
    if ol and fr["axes"] == en._view_axes(res) and res.labor != "Producción":
        pol = Polygon(ol)
    else:                                                              # producción: lo que encierran las cargas
        E = []
        for r in holes.to_dict("records"):
            t = _tramo(r)
            if t:
                a, u = eje(r)
                E += [tuple((a + u * s)[[i, j]]) for s in t]
        pol = MultiPoint(E).convex_hull
    m = contains_xy(pol, P[:, i], P[:, j])
    return dict(P=P[m], uu=uu, vv=vv, m=m, da=float((uu[1] - uu[0]) * (vv[1] - vv[0])), ejes=(i, j), pos=pos, pol=pol)


def reparto(M, holes):
    """A qué taladro cargado le toca cada punto (el más cercano). Devuelve índice, distancia y área (m²) por id."""
    rs = [r for r in holes.to_dict("records") if r["kg"] > 0 and len(r["cargas"])]
    D = []
    for r in rs:
        a, u = eje(r)
        s0, s1 = _tramo(r)
        D.append(a_segmento(M["P"], a + u * s0, u, s1 - s0))
    D, ids = np.array(D), np.array([r["id"] for r in rs])
    k = D.argmin(0)
    return dict(de=ids[k], d=D.min(0), area={int(v): float((ids[k] == v).sum() * M["da"]) for v in ids})


# ---------------------------------------------------------------- distancia al vacío del cuele
def limites_vacio(D, d, rc, K=1.5):
    """Distancia mínima y máxima (m, entre centros) del taladro del cuele a su vacío. Qiu y otros (2026), ecs. 4 y 5. D vacío, d cargado, rc radio triturado."""
    return D / 2 + 2 * rc, math.pi * (D ** 2 + d ** 2) * (K + 1) / (4 * (D + d) * (K - 1))


def al_vacio(res, r, frac=0.85):
    """Distancia al vacío más cercano a la profundidad frac·L y su diámetro (m)."""
    if res.relief is None or not len(res.relief):
        return None
    a, u = eje(r)
    p = (a + u * frac * r["L"])[None, :]
    return min((float(a_segmento(p, *eje(v), v["L"])[0]), v["d_mm"] / 1000) for v in res.relief.to_dict("records"))


# ---------------------------------------------------------------- barreno atorado
def reemplazo(res, i, prof, desv, hueco=0.05, rmax=None, M=None, rango=None):
    """Mejor taladro de reemplazo para el taladro i, con el barreno atorado hasta prof (m). None si ninguno cabe.

    Separación exigida a cada profundidad s: suma de radios + hueco + desv·s, contra el barreno y contra los vecinos y vacíos.
    rango: distancia mínima y máxima al vacío (m) para un taladro del arranque; si algún sitio la cumple, se elige entre esos."""
    H = res.holes
    r = H[H.id == i].iloc[0].to_dict()
    a, u = eje(r)
    L, R = r["L"], r["d_mm"] / 2000
    B = r["B"] if r["B"] == r["B"] else (res.frag or {}).get("B", 0.8)
    rmax = rmax or max(0.3, min(1.0, 0.8 * B)) + desv * L
    t = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = t - (t @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    frente = res.labor == "Avance"
    sec = [0, 2] if frente else [0, 1]
    pol = Polygon(res.view2d["outline"]) if frente or (res.labor in ("Chimenea", "Pique") and res.view2d.get("outline")) else None
    if pol is not None and not frente and not pol.contains(Point(a[sec])):
        pol = None                                                     # labor inclinada: la sección no está en planta
    fuera0 = pol.exterior.distance(Point((a + u * L)[sec])) * (not pol.contains(Point((a + u * L)[sec]))) if pol is not None else 0
    s = np.linspace(0, L, 25)
    otros = [(*eje(v), v["L"], v["d_mm"] / 2000) for v in H[H.id != i].to_dict("records")]
    if res.relief is not None and len(res.relief):
        otros += [(*eje(v), v["L"], v["d_mm"] / 2000) for v in res.relief.to_dict("records")]
    c0, c1 = _tramo(r) or (0.0, L)
    sc = np.linspace(c0, c1, 9)
    out = []
    for q in np.arange(2 * R + hueco, rmax + 1e-9, 0.025):
        for th in np.radians(np.arange(0, 360, 15)):
            o = q * (math.cos(th) * e1 + math.sin(th) * e2)
            for tipo in ("paralelo", "mismo fondo"):
                b = a + o
                if frente and abs(u[1]) > 1e-6:
                    b = b - u * (b[1] / u[1])                          # la boca queda en el plano del frente
                if not frente and abs(u[2]) > 0.5:
                    b = b - u * ((b[2] - a[2]) / u[2])                 # y aquí, a la cota de la boca original
                if pol is not None and not pol.contains(Point(b[sec])):
                    continue
                if tipo == "paralelo":
                    w, Ln = u, L
                else:
                    w = a + u * L - b
                    Ln = float(np.linalg.norm(w))
                    w = w / Ln
                X = b + w * np.linspace(0, Ln, 25)[:, None]
                if pol is not None:
                    f = Point(X[-1][sec])
                    if not pol.contains(f) and pol.exterior.distance(f) > fuera0 + 0.02:
                        continue                                       # no debe salir más que el taladro original
                if (a_segmento(X, a, u, prof) < 2 * R + hueco + desv * s).any():
                    continue
                if any((a_segmento(X, *v[:3]) < R + v[3] + hueco + desv * s).any() for v in otros):
                    continue
                mov = float(a_segmento(b + w * (sc * Ln / L)[:, None], a, u, L).mean())
                out.append((mov, tipo, b, w, Ln, o))
    if not out:
        return None
    out.sort(key=lambda x: x[0])
    if rango:
        va = [x for x in out if rango[0] <= al_vacio(res, dict(r, X0=x[2][0], Y0=x[2][1], Z0=x[2][2], ux=x[3][0], uy=x[3][1], uz=x[3][2], L=x[4]))[0] <= rango[1]]
        out = va or out
    M = M or muestra(res, H, i0=i)
    mejor = None
    for mov, tipo, b, w, Ln, o in out[:10]:                            # entre los que menos se alejan, el que deja la roca mejor repartida
        n = mover(r, b, w, Ln)
        T = reparto(M, _con(H, i, n))
        k = (round(max(T["d"]), 3), mov)
        if mejor is None or k < mejor[0]:
            mejor = (k, dict(tipo=tipo, fila=n, mov=mov, boca=float(np.linalg.norm(b - a))))
    return mejor[1]


def mover(r, b, w, L):
    n = dict(r)
    dL = L - r["L"]
    # la vista 2D (x, y) se mueve lo mismo que la boca
    n.update(X0=b[0], Y0=b[1], Z0=b[2], ux=w[0], uy=w[1], uz=w[2], L=L)
    n["_d"] = (b[0] - r["X0"], b[1] - r["Y0"], b[2] - r["Z0"])
    if abs(dL) > 1e-6:                                                 # solo cambia la longitud cargada del fondo
        c = [list(x) for x in r["cargas"]]
        if c:
            c[-1][1] = max(c[-1][0] + 0.02, c[-1][1] + dL)
        n["cargas"] = [tuple(x) for x in c]
        _kilos(n, r)
    return n


def corto(r, libre):
    """El mismo taladro cargado solo hasta la profundidad libre. None si no queda espacio para taco y 30 cm de carga."""
    if libre < r["Lt"] + 0.30:
        return None
    n = dict(r, L=float(libre))
    n["cargas"] = [(a, min(b, libre), q) for a, b, q in r["cargas"] if min(b, libre) - a > 0.02]
    if not n["cargas"]:
        return None
    _kilos(n, r)
    return n


def _kilos(n, r):
    n["kg"] = float(sum((b - a) * q for a, b, q in n["cargas"]))
    n["n_cart"] = int(max(1, round(r["n_cart"] * n["kg"] / r["kg"]))) if r["kg"] > 0 and r["n_cart"] else r["n_cart"]
    n["primer_s"] = max(b for _, b, _ in n["cargas"]) - 0.12


def _con(H, i, fila):
    """La malla con el taladro i cambiado por fila, o sin él si fila es None."""
    if fila is None:
        return H[H.id != i].reset_index(drop=True)
    H = H.copy()
    k = H.index[H.id == i][0]
    for c in ("X0", "Y0", "Z0", "ux", "uy", "uz", "L", "kg", "n_cart", "primer_s"):
        H[c] = H[c].astype(float) if c != "n_cart" else H[c]
        H.at[k, c] = fila[c]
    H.at[k, "cargas"] = list(fila["cargas"])
    if "x" in fila:
        H.at[k, "x"], H.at[k, "y"] = float(fila["x"]), float(fila["y"])
    return H


def evaluar(M, T0, H1, i):
    """Cómo queda la roca frente al diseño: el taladro más recargado, cuánto crece su área y la mayor distancia a una carga."""
    T = reparto(M, H1)
    z = T0["de"] == i                                                  # solo la roca que atendía el taladro perdido
    toc = {int(v) for v in np.unique(T["de"][z])}
    raz = {v: T["area"][v] / max(T0["area"].get(v, 0) or T0["area"][i], 1e-6) for v in toc}
    v = max(raz, key=raz.get) if raz else i
    return dict(peor=v, razon=float(raz.get(v, 1.0)), area=T["area"].get(v, 0.0), dmax=float(T["d"][z].max()) if z.any() else 0.0,
                dmax0=float(T0["d"][z].max()) if z.any() else 0.0, T=T, afectados=sorted(toc - {i}))


# ---------------------------------------------------------------- tiro cortado
def d_carga(q, rho, d_mm):
    """Diámetro de la carga (m) a partir de los kg/m y la densidad (t/m³)."""
    return min(math.sqrt(4 * q / (math.pi * rho * 1000)), d_mm / 1000)


def expuestos(holes, rho, t=None):
    """Cargas tan juntas que el disparo de una puede hacer fallar a la otra (Katsabanis y Ghorbani, 1995).

    t: {id: ms}; con tiempos solo se cuenta la vecina que sale antes. El escalado con el diámetro es un supuesto: ensayaron solo 40 mm."""
    F = []
    for r in holes.to_dict("records"):
        if r["kg"] <= 0 or not len(r["cargas"]):
            continue
        a, u = eje(r)
        s0, s1 = _tramo(r)
        F.append((r["id"], a + u * s0, u, s1 - s0, max(d_carga(q, rho.get(r["explosivo"].split(" + ")[0], 1.1), r["d_mm"]) for *_, q in r["cargas"])))
    out = []
    for i, a, u, L, _ in F:
        P = a + u * np.linspace(0, L, 15)[:, None]
        m = None
        for j, b, w, Lj, dj in F:
            if j == i or (t and not t.get(j, 0) < t.get(i, 0)):
                continue
            d = float(a_segmento(P, b, w, Lj).min())
            if d < K_DESENS * dj and (m is None or d / dj < m[1] / m[2]):
                m = (j, d, dj)
        if m:
            out.append(dict(id=int(i), vecino=int(m[0]), d=m[1], simpatica=m[1] < K_SIMP * m[2], limite=K_DESENS * m[2]))
    return out


def espesor(res):
    """Espesor de roca (m) que corresponde al plano de trabajo."""
    if res.labor == "Avance":
        return float(res.p.get("adv") or res.summary["Avance por disparo (m)"])
    if res.labor == "Producción" and en.plane_frame(res)["normal"] == 0:
        return float((res.frag or {}).get("B") or res.holes.B.median())
    return float(res.holes.L.median())


def fallado(res, ids, M=None):
    """Roca que quedó sin romper alrededor de los taladros fallados y burden hacia el hueco que abrieron los vecinos."""
    H = en.blast_holes(res, "voladura")
    H = H if set(ids) <= set(H.id) else res.holes
    M = M or muestra(res, H, i0=ids[0])
    T = reparto(M, H)
    z = np.isin(T["de"], list(ids))
    e = espesor(res)
    o = dict(M=M, T=T, z=z, area=float(z.sum() * M["da"]), esp=e, vol=float(z.sum() * M["da"] * e), burden={})
    for i in ids:
        r = H[H.id == i].iloc[0].to_dict()
        t = _tramo(r)
        if not t or z.all():
            continue
        a, u = eje(r)
        o["burden"][int(i)] = float(a_segmento(M["P"][~z], a + u * t[0], u, t[1] - t[0]).min())
    return o


def dependientes(parent, ids_orden, ids):
    """Taladros que rompían hacia los fallados, según el árbol de alivio (parent: índice del predecesor, −1 si sale a la cara libre)."""
    k = {v: n for n, v in enumerate(ids_orden)}
    malos, n0 = {k[i] for i in ids if i in k}, -1
    base = set(malos)
    while len(malos) != n0:
        n0 = len(malos)
        malos |= {n for n, p in enumerate(parent) if p in malos}
    return [int(ids_orden[n]) for n in sorted(malos - base)]


def proyeccion_max(D_mm):
    """Alcance máximo de Lundborg a cielo abierto, por cráter: 260·d^(2/3) m, d en pulgadas. Es un techo, no una distancia de guardia."""
    return 260 * (D_mm / 25.4) ** (2 / 3)
