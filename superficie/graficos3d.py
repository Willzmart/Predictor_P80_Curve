"""Vistas 3D de superficie. Reciben S y R y devuelven go.Figure.

Ejes de la vista: X = a lo largo del frente, Y = hacia la cara libre (la cresta en 0), Z = arriba. El motor trabaja con x hacia atrás
de la cresta y z hacia abajo; aquí se cambian de signo para que la vista no salga en espejo."""
import math

import numpy as np
import plotly.graph_objects as go

from nucleo import escena as E
from nucleo import frente
from superficie import motor as M
from superficie.diseno import fm, fx
from superficie.graficos import COL, FALLA, FAMILIAS, FON, ROCA, ROJO, TACO, _color_ms, _nota
from superficie.motor import N

GRIS = "#b9bec2"


def V(x, y, z):
    """Del motor (atrás, a lo largo, profundidad) a la vista."""
    return y, -x, -z


def _p(h, l):
    return V(h.x + h.hx * l, h.y, h.z0 + h.hz * l)


def _limites(R):
    p, hs = R.p, R.hs
    pf, w = M.perfil(p, hs), M.pared(p, hs) if p.pared else None
    y1, mar = max(h.y for h in hs), p.S * .6
    x0 = (pf.xf if pf.libre else min(h.x + min(0, h.hx * h.t.L) for h in hs)) - p.B * (1.3 if pf.libre else .7)
    x1 = max(max(h.x for h in hs) + p.B * .8, w.cr + p.B * 1.2 if w else 0)
    zb = max(max(h.z0 + h.t.L * h.hz for h in hs), pf.zm) + max(.6, pf.zm * .1)
    return N(pf=pf, w=w, y0=-mar, y1=y1 + mar, x0=x0, x1=x1, zb=zb)


def _banco(f, R, L, op=.22):
    """Terreno de la voladura: cresta, cara libre, piso, costados y talud final."""
    pf, w = L.pf, L.w
    xs = sorted({0. if pf.libre else L.x0, L.x1, *[h.x for h in pf.f if (0 if pf.libre else L.x0) < h.x < L.x1]})
    arriba = [(x, float(pf.top(x))) for x in xs]
    perfil = ([(L.x0, pf.zf), (pf.xf, pf.zf), (0, pf.z0)] if pf.libre else []) + [q for q in arriba if not pf.libre or q[0] > 0]
    A, B = ([V(x, y, z) for x, z in perfil] for y in (L.y0, L.y1))
    E.franja(f, A, B, ROCA, op, "Terreno")
    for P in (A, B):
        E.linea(f, P, "#5a2a1b", 4)
    for i in range(len(perfil)):
        E.linea(f, [A[i], B[i]], "#5a2a1b", 2)
    for y, P in ((L.y0, A), (L.y1, B)):                           # costados del bloque
        E.franja(f, P, [V(x, y, L.zb) for x, _ in perfil], ROCA, op * .55)
    # piso de diseño: solo el de la voladura (hasta el pie del talud si lo hay)
    x2 = w.x(R.p.H) if w else max(h.x for h in pf.f)
    xp = sorted({pf.xf if pf.libre else L.x0, x2, *[h.x for h in pf.f if (pf.xf if pf.libre else L.x0) < h.x < x2]})
    q = [(x, float(pf.piso(x))) for x in xp]
    E.franja(f, *[[V(x, y, z) for x, z in q] for y in (L.y0, L.y1)], "#6f8fa6", .35, "Piso de diseño")
    if w:
        E.poligono(f, [V(w.cr, L.y0, 0), V(w.cr, L.y1, 0), V(w.x(R.p.H), L.y1, R.p.H), V(w.x(R.p.H), L.y0, R.p.H)], "#3f7f6b", .4, "Talud final",
                   borde="#2c5c4d")


def _fallas(f, R, L):
    for k in R.p.F:
        n = np.array([k.ny, -k.nx, -k.nz])                        # normal en los ejes de la vista
        E.plano(f, n, V(k.x, k.y, 0), (L.y0, -L.x1, -L.zb), (L.y1, -L.x0, 0), "#e0b400", .22, k.n, k.e, texto=f"{k.n}: zona de {fx(k.e, 2)} m")


def _figura(S, R, L, alto=500, ojo=(1.15, 1.4, .85), id="sup"):
    f = E.nueva(alto, "A lo largo del frente (m)", "Desde la cresta (m)", "Cota (m)", ojo, id=id)
    a, b = L.x0, L.x1
    paso = next((q for q in (1, 2, 5, 10, 20, 50) if (b - a) / q <= 7), 100)
    t = [k * paso for k in range(math.ceil(a / paso), math.floor(b / paso) + 1)]
    v = max(1, min(5, (b - a) / L.zb * .4)) if S["mod"] == "rampa" else 1     # la rampa es muy tendida: se amplía la vertical
    D = np.array([L.y1 - L.y0, b - a, L.zb * v])
    f.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(zip("xyz", (D * min(1.45 / D.max(), 1.75 / np.linalg.norm(D))).tolist())),
                               xaxis_range=[L.y0, L.y1], yaxis=dict(range=[-b, -a], tickvals=[-k for k in t], ticktext=[str(k) for k in t]),
                               zaxis_range=[-L.zb, max(.02 * L.zb, .05)]))
    return f, v


def _cargas(f, hs, ancho):
    g = {k: [] for k in ("Taco o material inerte", "Columna", "Fondo", "Precorte", "Cámara de aire")}
    for h in hs:
        a = h.t.aire
        q = sorted([(s.a, s.b, {"f": "Fondo", "p": "Precorte"}.get(s.k, "Columna")) for s in h.t.segs] + ([(a.a, a.b, "Cámara de aire")] if a else []))
        l = 0
        for u, v, n in q:
            if u - l > .01:
                g["Taco o material inerte"].append((_p(h, l), _p(h, u)))
            g[n].append((_p(h, u), _p(h, v)))
            l = max(l, v)
        if h.t.L - l > .01:
            g["Taco o material inerte"].append((_p(h, l), _p(h, h.t.L)))
    col = {"Taco o material inerte": TACO, "Columna": COL, "Fondo": FON, "Precorte": "#4a6fd1", "Cámara de aire": "#9fd8ea"}
    for n, L in g.items():
        E.tramos(f, L, col[n], ancho if n != "Precorte" else max(2, ancho - 4), n)


def banco(S, R):
    """Banco con los taladros cargados, las fallas y el talud final."""
    L = _limites(R)
    f, v = _figura(S, R, L)
    _banco(f, R, L)
    n = len(R.todos)
    _cargas(f, R.todos, 9 if n <= 80 else 6 if n <= 250 else 3)
    E.puntos(f, [_p(h, 0) for h in R.todos], ["#111" if not h.fa else ROJO for h in R.todos], 3.5 if n <= 250 else 2, "Bocas", [_nota(h) for h in R.todos])
    _fallas(f, R, L)
    return f, v


def macizo(S, R):
    """Banco con las fallas en su lugar y un plano por familia, para ver cómo cortan la voladura."""
    L = _limites(R)
    f, v = _figura(S, R, L, id="mac")
    _banco(f, R, L, .16)
    c = [("Sin falla", GRIS, [h for h in R.hs if not h.fa]), ("Cruza una falla", "#f0a24a", [h for h in R.hs if h.fa and not h.t.cortes]),
         ("Se le retira carga", ROJO, [h for h in R.hs if h.t.cortes])]
    for n, col, hs in c:
        E.tramos(f, [(_p(h, 0), _p(h, h.t.L)) for h in hs], col, 6, n if hs else None)
    E.puntos(f, [_p(h, 0) for h in R.hs], "#111", 3, None, [_nota(h) for h in R.hs])
    _fallas(f, R, L)
    k = len(R.fam.out)
    for i, q in enumerate(R.fam.out):                             # las familias no tienen posición: se reparten a lo largo del frente
        g = M.local(N(n=q.n, e=0, x=0, y=0, r=0, d=q.d, a=q.a, phi=0), S["az"])
        E.plano(f, (g.ny, -g.nx, -g.nz), V((L.x0 + L.x1) / 2, L.y0 + (L.y1 - L.y0) * (i + .5) / k, L.zb / 2), (L.y0, -L.x1, -L.zb), (L.y1, -L.x0, 0),
                FAMILIAS[i % len(FAMILIAS)], .25, f"{q.n} {q.d:.0f}/{q.a:.0f}")
    return f, v


def salida(S, R):
    """Secuencia animada: cada taladro se enciende en su tiempo."""
    L = _limites(R)
    f, v = _figura(S, R, L, id="sal")
    _banco(f, R, L, .16)
    fin, hs = R.sq.fin or 1, R.todos
    X = [[], [], []]
    for h in hs:
        for k, (a, b) in enumerate(zip(_p(h, 0), _p(h, h.t.L))):
            X[k] += [a, b, None]

    def datos(t=None):
        c = [_color_ms(h.ms / fin) if t is None or h.ms <= t + .01 else GRIS for h in hs]
        return c, [q for q in c for _ in range(3)]
    c, c3 = datos()
    nb, anc = len(f.data), 9 if len(hs) <= 80 else 5
    f.add_trace(go.Scatter3d(x=X[0], y=X[1], z=X[2], mode="lines", line=dict(color=c3, width=anc), showlegend=False, hoverinfo="skip"))
    P = np.array([_p(h, 0) for h in hs])
    poc = len(hs) <= 60
    f.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers+text" if poc else "markers", marker=dict(size=5 if poc else 3, color=c),
                             text=[f"{h.ms:.0f}" for h in hs] if poc else None, textposition="top center", textfont=dict(size=10),
                             hovertext=[_nota(h) for h in hs], hoverinfo="text", showlegend=False))
    ts = sorted({h.ms for h in hs})
    ts = [ts[round(i * (len(ts) - 1) / 29)] for i in range(30)] if len(ts) > 30 else ts
    fr = []
    for t in ts:
        a, b = datos(t)
        fr.append(go.Frame(name=f"{t:.0f}", traces=[nb, nb + 1], data=[go.Scatter3d(line=dict(color=b, width=anc)), go.Scatter3d(marker=dict(color=a))]))
    f.frames = fr
    op = dict(mode="immediate", transition=dict(duration=0))
    f.update_layout(margin_b=70, showlegend=False, updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="top", showactive=False, buttons=[
        dict(label="▶ Reproducir", method="animate", args=[None, dict(op, frame=dict(duration=180, redraw=True), fromcurrent=False)]),
        dict(label="Todo", method="animate", args=[[f"{ts[-1]:.0f}"], dict(op, frame=dict(duration=0, redraw=True))])])])
    return f, v


def _seg(hs, tipo, D):
    """Cargas en el formato de core.energy, en los ejes del motor."""
    q = [(h, i, s) for i, h in enumerate(hs) for s in h.t.segs if s.b - s.a > 1e-3 and s.q > 0]
    return dict(a=np.array([(h.x + h.hx * s.a, h.y, h.z0 + h.hz * s.a) for h, _, s in q], float).reshape(-1, 3),
                u=np.array([(h.hx, 0, h.hz) for h, _, _ in q], float).reshape(-1, 3), L=np.array([s.b - s.a for *_, s in q]),
                q=np.array([s.q for *_, s in q]), e=np.ones(len(q)), id=np.array([i for _, i, _ in q]),
                r=np.array([.5 if tipo == "v" else D / 2000 for _ in q]))      # el mapa 2D usa el mismo tope de 0,5 m en la PPV


def _planos(F):
    return [dict(nv=np.array([k.nx, k.ny, k.nz]), p=np.array([k.x, k.y, 0.]), ab=k.ab) for k in F]


def valores(R, P, tipo):
    """PPV ('v') o energía sin escalar ('e') en puntos (x, y, z) del motor, con las fallas."""
    p = R.p
    return frente.campo(P, _seg(R.hs, tipo, p.D), _planos(p.F), tipo, rho=p.sg, K=p.Kh, alpha=p.ah)


MAX_TAL = 90


def _parte(R, L):
    """Con muchos taladros se calcula solo una franja central del frente."""
    if len(R.hs) <= MAX_TAL:
        return R.hs, L.y0, L.y1
    ym = M.medio(R.hs).y
    d = sorted(R.hs, key=lambda h: abs(h.y - ym))[:MAX_TAL]
    return d, max(L.y0, min(h.y for h in d)), min(L.y1, max(h.y for h in d))


def volumen(S, R, tipo, corte=None, n=(30, 34, 24)):
    """Isosuperficies de daño (tipo 'd') o de energía (tipo 'e'). `corte` es el resultado de motor.campo para usar su misma escala."""
    L, p = _limites(R), R.p
    hs, ya, yb = _parte(R, L)
    f, v = _figura(S, R, L, id="vol" + tipo)
    _banco(f, R, L, .12)
    x0, x1 = L.x0, L.x1 + (p.B if tipo == "d" else 0)
    xs, ys, zs = np.linspace(x0, x1, n[1]), np.linspace(ya, yb, n[0]), np.linspace(0, L.zb, n[2])
    Y, X, Z = np.meshgrid(ys, xs, zs, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    fuera = (P[:, 0] < L.pf.cara(P[:, 2])) | (P[:, 2] < L.pf.top(P[:, 0]))
    Q = R.con(hs=hs)
    c = np.zeros(len(P))
    c[~fuera] = valores(Q, P[~fuera], "v" if tipo == "d" else "e")
    if tipo == "d":
        pc = p.st * p.vp / p.E
        niv = [(pc, "#f28c32", .28, "Fracturas nuevas"), (4 * pc, "#be1928", .75, "Fractura intensa")]
    else:
        c *= escala(Q, corte)
        niv = [(corte.req, "#2f9e6e", .3, "Recibe lo que pide Lilly"), (3 * corte.req, "#c0392b", .7, "Más de 3 veces lo pedido")]
    hay = []
    for u, col, op, nom in niv:
        if not (c >= u).any():
            continue
        hay.append(nom)
        # el logaritmo hace más pareja la interpolación entre nodos
        f.add_trace(go.Isosurface(x=P[:, 1], y=-P[:, 0], z=-P[:, 2], value=np.log(np.maximum(c, u * 1e-3) / u), isomin=0, isomax=12, surface_count=1,
                                  opacity=op, colorscale=[[0, col], [1, col]], showscale=False, name=nom, showlegend=True, hoverinfo="skip",
                                  caps=dict(x_show=True, y_show=True, z_show=True)))
    E.tramos(f, [(_p(h, s.a), _p(h, s.b)) for h in hs for s in h.t.segs], "#141414", 4, "Cargas")
    _fallas(f, R, L)
    if x1 > L.x1:
        f.update_layout(scene_yaxis_range=[-x1, -x0])
    return f, v, len(hs) < len(R.hs), hay


def escala(R, corte):
    """Factor que lleva la energía de Kleine a la escala del mapa 2D (su mediana es el factor de carga)."""
    X, Z = np.meshgrid(corte.xs, corte.zs)
    m = np.isfinite(corte.a) & (Z < R.p.H)
    i = np.flatnonzero(m)
    i = i[:: max(1, len(i) // 400)]
    P = np.c_[X.ravel()[i], np.full(len(i), corte.y0), Z.ravel()[i]]
    return float(np.median(corte.a.ravel()[i] / np.maximum(valores(R, P, "e"), 1e-12)))


def bloque(S):
    """Taqueo: bolo con sus taladros. Roca ornamental: plano de corte con sus taladros."""
    s = N(S)
    if s.mod == "orna":
        e = M.berta(s.oPE, s.orho, s.od / 1000, s.oRT, s.oD / 1000)
        n = math.floor(s.oA / e) + 1
        f = E.nueva(480, "Ancho del corte (m)", "", "Alto (m)", (.5, -2.1, .5), id="orna")
        g = min(s.oA, s.oH) * .6
        E.caja(f, (0, 0, 0), (s.oA, g, s.oH), GRIS, .45, "Bloque a separar", "#555")
        E.poligono(f, [(0, 0, 0), (s.oA, 0, 0), (s.oA, 0, s.oH), (0, 0, s.oH)], ROJO, .18, "Plano de corte")
        x = (s.oA - (n - 1) * e) / 2 + np.arange(n) * e
        E.vigas(f, [[(u, 0, 0), (u, 0, s.oH)] for u in x], s.oD / 1000, 0, "#222", f"{n} taladros cada {fx(e * 100, 0)} cm", 10)
        return f, "El fondo del bloque es ilustrativo: el cálculo solo usa el plano de corte."
    v = M.taqueo(s.qa, s.qb, s.qc, int(s.qe), int(s.qf))
    d = np.array([s.qa, s.qb, s.qc], float)
    k = int(np.argmax(d))
    o = [i for i in range(3) if i != k]
    if d[o[0]] < d[o[1]]:
        o = o[::-1]
    f = E.nueva(460, "Largo (m)", "Ancho (m)", "Alto (m)", id="taq")
    E.caja(f, (0, 0, 0), d, "#a08c7d", .4, "Bolo", "#555")
    A, B = [], []
    for t in ((.5,) if v.n == 1 else (1 / 3, 2 / 3)):
        a = np.zeros(3)
        a[o[0]], a[o[1]], a[k] = d[o[0]] * t, d[o[1]] / 2, d[k]
        b, c = a.copy(), a.copy()
        b[k] -= v.L[0]
        c[k] -= v.L[1]
        A.append((a, b))
        B.append((b, c))
    E.tramos(f, A, "#111", 9, f"Longitud mínima {fm(v.L[0])} m")
    E.tramos(f, B, ROJO, 5, f"Hasta {fm(v.L[1])} m")
    return f, "El bolo se dibuja como un bloque recto con tus medidas. Los taladros van paralelos a la dimensión mayor."


__all__ = ["banco", "macizo", "salida", "volumen", "bloque", "FALLA"]
