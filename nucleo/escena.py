"""Piezas para armar vistas 3D con Plotly. Todas las medidas en metros y a escala real."""
import math

import numpy as np
import plotly.graph_objects as go

CFG = dict(displaylogo=False, scrollZoom=True, modeBarButtonsToRemove=["resetCameraLastSave3d", "hoverClosest3d"])


def nueva(alto=560, x="x (m)", y="y (m)", z="z (m)", ojo=(1.5, -1.7, 0.9), titulo=None, id="v"):
    f = go.Figure()
    eje = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#e3e3e3", zeroline=False, showspikes=False)
    f.update_layout(height=alto, margin=dict(l=0, r=0, t=34 if titulo else 6, b=0), title=titulo, uirevision=id,       # la cámara no se
                    legend=dict(orientation="h", y=-0.02, yanchor="top", x=0, font=dict(size=11)),                     # mueve al recalcular
                    scene=dict(aspectmode="data", dragmode="orbit", camera=dict(eye=dict(x=ojo[0], y=ojo[1], z=ojo[2])),
                               xaxis=dict(eje, title=x), yaxis=dict(eje, title=y), zaxis=dict(eje, title=z)))
    return f


def malla(f, V, T, color, op=1.0, nombre=None, leyenda=True, texto=None, **kw):
    V, T = np.asarray(V, float).reshape(-1, 3), np.asarray(T, int).reshape(-1, 3)
    if not len(T):
        return
    f.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2], color=color, opacity=op, flatshading=True,
                          name=nombre, showlegend=bool(nombre and leyenda), hoverinfo="text" if texto else "skip", text=texto,
                          lighting=dict(ambient=0.65, diffuse=0.6, specular=0.08), **kw))


def franja(f, A, B, color, op=0.4, nombre=None, **kw):
    """Superficie reglada entre dos polilíneas con igual número de puntos."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    n = len(A)
    T = [t for i in range(n - 1) for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))]
    malla(f, np.r_[A, B], T, color, op, nombre, **kw)


def poligono(f, P, color, op=0.4, nombre=None, borde=None, **kw):
    """Polígono plano convexo."""
    P = np.asarray(P, float)
    malla(f, P, [(0, i, i + 1) for i in range(1, len(P) - 1)], color, op, nombre, **kw)
    if borde:
        linea(f, np.r_[P, P[:1]], borde, 3)


def linea(f, P, color, ancho=3, nombre=None, raya="solid"):
    P = np.asarray(P, float)
    f.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines", line=dict(color=color, width=ancho, dash=raya), name=nombre,
                             showlegend=bool(nombre), hoverinfo="skip"))


def tramos(f, L, color, ancho=6, nombre=None):
    """Muchos segmentos [(p, q), …] en una sola traza."""
    if not L:
        return
    X = [[], [], []]
    for p, q in L:
        for k in range(3):
            X[k] += [float(p[k]), float(q[k]), None]
    f.add_trace(go.Scatter3d(x=X[0], y=X[1], z=X[2], mode="lines", line=dict(color=color, width=ancho), name=nombre, showlegend=bool(nombre),
                             hoverinfo="skip"))


def puntos(f, P, color, tam=4, nombre=None, texto=None, simbolo="circle"):
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P):
        f.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", marker=dict(size=tam, color=color, symbol=simbolo), name=nombre,
                                 showlegend=bool(nombre), text=texto, hoverinfo="text" if texto else "skip"))


def vigas(f, caminos, ancho, alto, color, nombre=None, lados=4, op=1.0):
    """Barras sólidas a lo largo de polilíneas planas o rectas. lados = 4: sección rectangular; más: redonda (Ø = ancho).

    `ancho` se mide perpendicular al plano de la polilínea y `alto` dentro de él."""
    V, T = [], []
    for C in caminos:
        C = np.asarray(C, float)
        d = np.gradient(C, axis=0) if len(C) > 2 else np.repeat((C[1] - C[0])[None], 2, 0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        n = np.zeros(3)
        for i in range(1, len(C) - 1):
            n = np.cross(C[i] - C[0], C[-1] - C[i])
            if np.linalg.norm(n) > 1e-6:
                break
        if np.linalg.norm(n) < 1e-6:
            n = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < 0.9 else (0, 1, 0))
        n /= np.linalg.norm(n)
        if lados == 4:
            sec = [(-ancho / 2, -alto / 2), (ancho / 2, -alto / 2), (ancho / 2, alto / 2), (-ancho / 2, alto / 2)]
        else:
            sec = [(ancho / 2 * math.cos(2 * math.pi * k / lados), ancho / 2 * math.sin(2 * math.pi * k / lados)) for k in range(lados)]
        b, m = len(V), len(sec)
        for p, t in zip(C, d):
            e = np.cross(t, n)
            V += [p + n * u + e * v for u, v in sec]
        for i in range(len(C) - 1):
            for k in range(m):
                q, r = b + i * m + k, b + i * m + (k + 1) % m
                T += [(q, r, q + m), (r, r + m, q + m)]
        for s in (b, b + (len(C) - 1) * m):
            T += [(s, s + k, s + k + 1) for k in range(1, m - 1)]
    malla(f, V, T, color, op, nombre)


def caja(f, a, b, color, op=0.3, nombre=None, borde=None, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    V = np.array([[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    malla(f, V, [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)],
          color, op, nombre, **kw)
    if borde:
        tramos(f, [(V[i], V[j]) for i, j in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))], borde, 3)


def corte_caja(n, p, a, b):
    """Vértices ordenados de la intersección del plano n·(X − p) = 0 con la caja [a, b]."""
    n, p, a, b = (np.asarray(v, float) for v in (n, p, a, b))
    n = n / np.linalg.norm(n)
    V = np.array([[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    s, P = (V - p) @ n, []
    for i, j in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)):
        if s[i] * s[j] < 0:
            P.append(V[i] + (V[j] - V[i]) * s[i] / (s[i] - s[j]))
    P += [V[i] for i in range(8) if abs(s[i]) < 1e-9]
    if len(P) < 3:
        return None
    P = np.array(P)
    c, u = P.mean(0), np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    return P[np.argsort(np.arctan2((P - c) @ w, (P - c) @ u))]


def plano(f, n, p, a, b, color, op=0.35, nombre=None, espesor=0.0, texto=None):
    """Plano (o zona de cierto espesor) recortado a una caja. Devuelve True si la toca."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    hay = False
    for k, d in enumerate((-espesor / 2, espesor / 2) if espesor > 0.02 else (0.0,)):
        P = corte_caja(n, np.asarray(p, float) + n * d, a, b)
        if P is not None:
            poligono(f, P, color, op, None if hay else nombre, borde=color, texto=texto)
            hay = True
    return hay


def encuadrar(f, mayor=1.5, diagonal=1.95):
    """Fija la escala real y un tamaño en pantalla parejo, sea la pieza larga, plana o cúbica."""
    if f.layout.scene.aspectmode != "data":
        return f
    lim = []
    for c in "xyz":
        v = [np.array([q for q in getattr(t, c) if q is not None], float) for t in f.data if getattr(t, c, None) is not None]
        v = [q[np.isfinite(q)] for q in v]
        v = [q for q in v if len(q)]
        lim.append((min(q.min() for q in v), max(q.max() for q in v)))
    d = np.array([max(b - a, 1e-3) for a, b in lim])
    m = d * .02
    d = d + 2 * m
    r = d * min(mayor / d.max(), diagonal / np.linalg.norm(d))
    f.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(zip("xyz", r.tolist())),
                               **{f"{c}axis": dict(range=[a - k, b + k]) for c, (a, b), k in zip("xyz", lim, m)}))
    return f
