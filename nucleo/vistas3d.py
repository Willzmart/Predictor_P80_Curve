"""Vistas 3D de fallas, familias y daño en la labor. Ejes: x = derecha mirando el frente, y = avance, z = altura."""
import numpy as np

from nucleo import dano, escena as E, frente

COL_F = ["#8a3ffc", "#d02670", "#005d5d", "#9f1853", "#002d9c", "#b28600"]
COL_J = ["#0077b6", "#d1495b", "#2a9d4a", "#8e5bbf", "#c77d0a", "#4a6670"]


def agregar_fallas(f, fallas, rumbo, a, b, op=.35):
    for i, k in enumerate(frente.planos(fallas, rumbo)):
        E.plano(f, k["nv"], k["p"], a, b, COL_F[i % len(COL_F)], op, f"{k['n']} {k['d']:.0f}/{k['a']:03.0f}", k["e"], texto=f"{k['n']}: {k['e']:.2f} m de espesor")


def planos_en_malla(f, fallas, m, a, b, op=.35):
    """Fallas sobre la vista 3D general de cualquier labor; si la chimenea es inclinada, giran con la escena."""
    from core.viz import _tilt_fig
    g = E.nueva(id="tmp")
    agregar_fallas(g, fallas, m, a, b, op)
    if m.giro:
        _tilt_fig(g, m.giro)
    f.add_traces(list(g.data))


def cajon(holes, margen=1.0):
    P = np.array([(r.X0 + r.ux * s, r.Y0 + r.uy * s, r.Z0 + r.uz * s) for _, r in holes.iterrows() for s in (0, r.L)])
    return tuple(P.min(0) - margen), tuple(P.max(0) + margen)


def cargas_ajustadas(f, H, cambia, giro=0.0):
    """Resalta los taladros con aviso o ajuste."""
    from core.viz import _tilt_fig
    g = E.nueva(id="tmp")
    T = [tuple((r.X0 + r.ux * s, r.Y0 + r.uy * s, r.Z0 + r.uz * s) for s in (a, b)) for _, r in H[H.id.isin(cambia)].iterrows() for a, b, _ in r.cargas]
    if T:
        E.tramos(g, T, "#e8590c", 7, "Carga con aviso o ajuste")
        if giro:
            _tilt_fig(g, giro)
        f.add_traces(list(g.data))


def _limites(ol, L, m=1.2):
    return (ol[:, 0].min() - m, 0, ol[:, 1].min() - m), (ol[:, 0].max() + m, L, ol[:, 1].max() + m)


def estructuras(contorno, fallas, familias, rumbo, L):
    """Labor con las fallas en su lugar y un plano por familia."""
    ol = np.array(contorno, float)
    f = E.nueva(580, "x (m), derecha", "Avance (m)", "Altura (m)", (1.2, -1.9, .8), id="estr")
    E.franja(f, [(x, 0, z) for x, z in ol], [(x, L, z) for x, z in ol], "#b9ada0", .45, "Labor")
    for y in (0, L):
        E.linea(f, [(x, y, z) for x, z in ol], "#333", 4)
    a, b = _limites(ol, L)
    agregar_fallas(f, fallas, rumbo, a, b, .5)
    c = ol.mean(0)
    for i, q in enumerate(familias):
        E.plano(f, frente.normal_labor(q["dip"], q["dipdir"], rumbo), (c[0], L * (i + .5) / len(familias), c[1]), a, b, COL_J[i % len(COL_J)], .22,
                f"{q['nombre']} {q['dip']:.0f}/{q['dipdir']:03.0f}")
    return f


def _marco(f, res):
    ol = np.array(res.view2d["outline"], float)
    L = float(res.holes.L.max())
    E.poligono(f, [(x, 0, z) for x, z in ol[:-1]] if np.allclose(ol[0], ol[-1]) else [(x, 0, z) for x, z in ol], "#c9b79c", .25, "Frente")
    E.linea(f, [(x, 0, z) for x, z in np.r_[ol, ol[:1]]], "#333", 5)
    E.linea(f, [(x, L, z) for x, z in np.r_[ol, ol[:1]]], "#777", 3, raya="dash")
    return ol, L


def _cargas(f, H, cambia):
    def p(r, s):
        return r.X0 + r.ux * s, r.Y0 + r.uy * s, r.Z0 + r.uz * s
    taco, ok, aj = [], [], []
    for _, r in H.iterrows():
        l = 0
        for a, b, _q in sorted(r.cargas):
            if a - l > .01:
                taco.append((p(r, l), p(r, a)))
            (aj if r.id in cambia else ok).append((p(r, a), p(r, b)))
            l = b
        if r.L - l > .01:
            taco.append((p(r, l), p(r, r.L)))
    E.tramos(f, taco, "#cbbba9", 6, "Taco o material inerte")
    E.tramos(f, ok, "#12908a", 8, "Carga")
    E.tramos(f, aj, "#e8590c", 8, "Carga con aviso o ajuste")
    E.puntos(f, [p(r, 0) for _, r in H.iterrows()], "#111", 3, None, [f"T{r.id} · {r.zona}<br>{r.kg:.2f} kg" for _, r in H.iterrows()])


def malla_con_fallas(res, fallas, rumbo, cambia):
    f = E.nueva(600, "x (m), derecha", "Avance (m)", "Altura (m)", (1.1, -1.9, .7), id="mfal")
    ol, L = _marco(f, res)
    _cargas(f, res.holes, cambia)
    agregar_fallas(f, fallas, rumbo, *_limites(ol, L, .6))
    return f


def dano3d(res, seg, umbrales, K, alpha, n=9):
    """Envolvente de daño y de rotura a lo largo del disparo."""
    f = E.nueva(600, "x (m), derecha", "Avance (m)", "Altura (m)", (1.2, -1.8, .8), id="dano")
    ol, L = _marco(f, res)
    A, Pn = [], []
    for y in np.linspace(0, L, n):
        q = dano.perfil(res.view2d["outline"], seg, y, umbrales, K, alpha, n=60, paso=.1)
        Pn.append(q["pen"])
        A.append([[(p[0], y, p[1]) for p in q["P"] + q["N"] * e[:, None]] for e in q["pen"]])
    for k, col, op, nom in ((0, "#f5a623", .22, "Zona dañada"), (1, "#c0281c", .55, "Rotura")):
        V = np.array([a[k] for a in A])                           # (secciones, puntos, 3)
        m = V.shape[1]
        T = [t for i in range(n - 1) for j in range(m) for t in ((i * m + j, i * m + (j + 1) % m, (i + 1) * m + j),
                                                                 (i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j))]
        z = np.array([q[k] for q in Pn]).ravel() > 0
        T = [t for t in T if any(z[i] for i in t)]                # donde no llega el umbral no se dibuja
        E.malla(f, V.reshape(-1, 3), T, col, op, nom)
    E.franja(f, [(x, 0, z) for x, z in ol], [(x, L, z) for x, z in ol], "#7d8b96", .35, "Contorno de proyecto")
    return f
