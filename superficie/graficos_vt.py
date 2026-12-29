"""Figuras de vibraciones y de taludes."""
import math

import numpy as np
import plotly.graph_objects as go

from nucleo import escena as E
from superficie import motor as M
from superficie import taludes as T
from superficie import vibra as V
from superficie.motor import normal, rad

AC, ROJO, VERDE = "#00757c", "#c8102e", "#2a9d4a"


def _f(alto=360, **kw):
    f = go.Figure()
    f.update_layout(height=alto, margin=dict(l=8, r=8, t=30, b=8), plot_bgcolor="white", legend=dict(orientation="h", y=-.22, x=0), separators=", ", **kw)
    f.update_xaxes(gridcolor="#eee", zeroline=False)
    f.update_yaxes(gridcolor="#eee", zeroline=False)
    return f


def ley(q, ppv_diseno=None):
    f, u = _f(), "D/√Q (m/kg^½)" if q.exp == .5 else "D/∛Q (m/kg^⅓)"
    x = np.geomspace(q.lo * .7, q.hi * 1.4, 50)
    f.add_scatter(x=q.sd, y=q.v, mode="markers", name="Registros", marker=dict(size=9, color=AC))
    f.add_scatter(x=x, y=q.K * x ** -q.n, mode="lines", name="Media", line=dict(color=AC, width=2))
    f.add_scatter(x=x, y=q.K95 * x ** -q.n, mode="lines", name="95 % de confianza", line=dict(color=ROJO, width=2, dash="dash"))
    f.update_xaxes(type="log", title=f"Distancia escalada {u}")
    f.update_yaxes(type="log", title="PPV (mm/s)")
    return f


def ondas(s, lim):
    f = _f(320)
    t = np.arange(len(s.onda)) * V.DT
    f.add_scatter(x=t, y=s.onda, mode="lines", line=dict(color=AC, width=1.5), showlegend=False)
    if math.isfinite(lim):
        for y in (lim, -lim):
            f.add_hline(y=y, line=dict(color=ROJO, dash="dash", width=1.5))
    f.update_xaxes(title="Tiempo desde la primera llegada (ms)")
    f.update_yaxes(title="Velocidad (mm/s)")
    return f


def espectro(s):
    f, k = _f(260), s.fr <= 100
    f.add_scatter(x=s.fr[k], y=s.F[k] / s.F.max(), mode="lines", fill="tozeroy", line=dict(color=AC), showlegend=False)
    f.add_vline(x=s.fdom, line=dict(color=ROJO, dash="dash"), annotation_text=f"{s.fdom:.0f} Hz")
    f.update_xaxes(title="Frecuencia (Hz)")
    f.update_yaxes(title="Amplitud relativa")
    return f


def mapa_retardos(trbs, trfs, Z, actual, zona):
    """Z relativo al diseño actual (1 = igual)."""
    f = _f(400)
    f.add_heatmap(x=trbs, y=trfs, z=100 * Z, colorscale="RdYlGn_r", zmid=100, colorbar=dict(title="%", thickness=12),
                  hovertemplate="Entre taladros %{x} ms<br>Entre filas %{y} ms<br>%{z:.0f} % de la vibración actual<extra></extra>")
    f.add_scatter(x=[actual[0]], y=[actual[1]], mode="markers", marker=dict(symbol="x", size=13, color="black"), name="Diseño actual")
    x0, x1 = zona
    xs = np.linspace(x0, x1, 10)
    f.add_scatter(x=np.r_[xs, xs[::-1]], y=np.r_[2 * xs, 3 * xs[::-1]], mode="lines", line=dict(color="#111", width=2, dash="dot"), name="Zona del manual")
    f.update_xaxes(title="Entre taladros (ms)", range=[trbs[0] - 2, trbs[-1] + 2])
    f.update_yaxes(title="Entre filas (ms)", range=[trfs[0] - 5, trfs[-1] + 5])
    return f


def aire(D, Q, lim, Ka, a):
    f, x = _f(300), np.geomspace(50, 3000, 60)
    f.add_scatter(x=x, y=[V.aire(d, Q, Ka, a) for d in x], mode="lines", line=dict(color=AC, width=3), showlegend=False)
    f.add_hline(y=lim, line=dict(color=ROJO, dash="dash"), annotation_text=f"Límite {lim:.0f} dB")
    f.add_scatter(x=[D], y=[V.aire(D, Q, Ka, a)], mode="markers", marker=dict(size=11, color=ROJO), showlegend=False)
    f.update_xaxes(type="log", title="Distancia (m)")
    f.update_yaxes(title="Sobrepresión (dB)")
    return f


def mapa3d(R, K, n, Q, pts):
    """PPV del terreno como superficie, con los puntos a proteger. pts: [(nombre, xy, ppv, límite)]."""
    P, _, _ = V.planta(R)
    c = P.mean(0)
    L = max([np.linalg.norm(p - c) for _, p, _, _ in pts] + [60.]) * 1.2
    g = np.linspace(-L, L, 70)
    X, Y = np.meshgrid(c[0] + g, c[1] + g)
    d = np.full(X.shape, np.inf)
    for a, b in P[:: max(1, len(P) // 60)]:
        d = np.minimum(d, np.hypot(X - a, Y - b))
    v = K * (np.maximum(d, 5) / math.sqrt(Q)) ** -n
    lim = [q[3] for q in pts if math.isfinite(q[3])] or [50.]
    lo, hi = min([q[2] for q in pts] + [min(lim) / 4]) * .5, max(max(lim) * 6, 100)
    Z = np.log10(np.clip(v, lo, hi))
    f = E.nueva(560, "A lo largo del frente (m)", "Hacia la cara libre (m)", "PPV (mm/s, escala log)", (-1.1, 1.5, 1.0), id="vib3")
    tk = [t for t in (1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500) if lo <= t <= hi]
    f.add_trace(go.Surface(x=X[0], y=Y[:, 0], z=Z, customdata=v, colorscale="Turbo", opacity=.8, colorbar=dict(title="mm/s", tickvals=np.log10(tk), ticktext=tk, thickness=12, len=.7),
                           contours=dict(z=dict(show=True, start=math.log10(lo), end=math.log10(hi), size=.15, color="white", width=1)),
                           hovertemplate="%{customdata:.1f} mm/s<extra></extra>"))
    for nom, p, ppv, li in pts:
        ok = not math.isfinite(li) or ppv <= li
        z = math.log10(min(max(ppv, lo), hi))
        E.tramos(f, [((*p, math.log10(lo)), (*p, z + .25))], VERDE if ok else ROJO, 7)
        f.add_trace(go.Scatter3d(x=[p[0]], y=[p[1]], z=[z + .25], mode="markers+text", text=[nom], textposition="top center", showlegend=False,
                                 marker=dict(size=6, color=VERDE if ok else ROJO), hovertext=[f"{nom}: {ppv:.1f} mm/s, límite {li:.1f}"], hoverinfo="text"))
    top = math.log10(hi) + .05
    E.puntos(f, [(*p, top) for p in P[:: max(1, len(P) // 200)]], "#111", 2.5, "Taladros")
    D = np.array([1.5, 1.5, .7])
    f.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(zip("xyz", D.tolist())), zaxis=dict(tickvals=np.log10(tk), ticktext=tk)))
    return f


# ---------------------------------------------------------------- taludes
def _ejes(az):
    o = np.array([math.sin(rad(az)), math.cos(rad(az)), 0])
    return np.array([[-o[1], o[0], 0], o, [0, 0, 1.]]) * np.array([[-1], [1], [1]])      # X a lo largo, Y hacia el tajo, Z arriba


def talud(H, tal, az, m=None, anc=None, dano=0., bancos=None, cir=None):
    """Talud con el mecanismo elegido (plana, cuña o vuelco), los anclajes y la zona dañada."""
    J, xc = _ejes(az), -H / math.tan(rad(tal))
    An = max(1.6 * H, m.G.largo * 1.35 if m is not None and m.G is not None else 0)
    a, atras = An / 2, xc - max(.7 * H, -(J @ m.G.C)[1] + xc if m is not None and m.G is not None else 0)
    if cir is not None:
        atras = min(atras, -cir.x1 - .15 * H)
    f = E.nueva(600, "A lo largo (m)", "Hacia el tajo (m)", "Altura (m)", (1.25, 1.45, .7), id="talud")
    per = [(.5 * H, 0), (0, 0), (xc, H), (atras, H)]
    if bancos:
        n, hb, w, b = bancos
        per, y = [(.5 * H, 0), (0, 0)], 0.
        for i in range(n):
            y -= hb / math.tan(rad(b))
            per.append((y, hb * (i + 1)))
            if i < n - 1:
                y -= w
                per.append((y, hb * (i + 1)))
        per.append((min(atras, y - 1), H))
    lado = [[(x, y, z) for y, z in per] for x in (-a, a)]
    E.franja(f, *lado, "#a9826a", .30 if m is not None or cir is not None else .6, "Talud")
    for L in lado:
        E.linea(f, L, "#5a3a2b", 4)
    for i in range(len(per)):
        E.linea(f, [lado[0][i], lado[1][i]], "#5a3a2b", 2)
    if dano > .05:
        s, c = math.sin(rad(tal)), math.cos(rad(tal))
        q = [(-dano * s, -dano * c), (xc - dano * s, H - dano * c)]
        E.poligono(f, [(-a, *q[0]), (a, *q[0]), (a, *q[1]), (-a, *q[1])], "#f5a623", .25, f"Zona dañada por la voladura ({dano:.1f} m)")
    if m is not None and m.tipo == "Plana":
        t, z = math.tan(rad(m.k.d)), m.z if m.grieta else 0
        y1 = -(H - z) / t
        A, B = [(-a, 0, 0), (-a, y1, H - z)] + ([(-a, y1, H)] if z else []), [(a, 0, 0), (a, y1, H - z)] + ([(a, y1, H)] if z else [])
        E.franja(f, A, B, ROJO, .45, f"Plano {m.n}" + (" con grieta de tracción" if z else ""))
        for x in (-a, a):
            E.poligono(f, [(x, 0, 0), (x, xc, H), (x, y1, H)] + ([(x, y1, H - z)] if z else []), ROJO, .22)
        E.poligono(f, [(-a, 0, 0), (a, 0, 0), (a, xc, H), (-a, xc, H)], ROJO, .12)
    elif m is not None and m.tipo == "Cuña":
        A, B, C = (J @ q for q in (m.G.A, m.G.B, m.G.C))
        O = np.zeros(3)
        E.malla(f, [O, A, B, C], [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], ROJO, .6, f"Cuña {m.n}: {m.G.V:.0f} m³")
        E.tramos(f, [(O, A), (O, B), (O, C), (A, B), (A, C), (B, C)], "#5e0a17", 5)
    elif m is not None:
        n = J @ normal(m.k.d, m.k.a)
        for i in range(6):
            E.plano(f, n, (0, xc * .1 - i * H * .13, H * .5), (-a, atras, 0), (a, 0, H), "#8e44ad", .18, f"Bloques de {m.n} (separación ilustrativa)" if not i else None)
    if cir is not None:
        x = np.linspace(cir.x0, cir.x1, 40)
        y = cir.cy - np.sqrt(np.maximum(cir.R ** 2 - (x - cir.cx) ** 2, 0))
        E.franja(f, [(-a * .8, -u, v) for u, v in zip(x, y)], [(a * .8, -u, v) for u, v in zip(x, y)], "#7b3fa0", .5, f"Círculo crítico, FS {cir.FS:.2f}")
    if anc:
        nx = max(1, int(An * .96 / anc.s))
        d = np.array([0, -math.cos(rad(anc.eta)), -math.sin(rad(anc.eta))])
        L1, L2, bocas = [], [], []
        for j, (y, lib, L) in enumerate(anc.filas):
            for i in range(nx):
                p = np.array([(i - (nx - 1) / 2) * anc.s, -y / math.tan(rad(tal)), y])
                L1.append((p, p + d * lib))
                L2.append((p + d * lib, p + d * L))
                bocas.append(p)
        E.tramos(f, L1, "#1f6fb2", 5, "Tramo libre")
        E.tramos(f, L2, "#0b3c66", 9, "Bulbo anclado")
        E.puntos(f, bocas, "#111", 3, simbolo="square")
    return f


def seccion_circular(H, tal, c, anc=None):
    f, xt = _f(400), H / math.tan(rad(tal))
    x = np.linspace(c.x0, c.x1, 80)
    y = c.cy - np.sqrt(np.maximum(c.R ** 2 - (x - c.cx) ** 2, 0))
    f.add_scatter(x=[-.5 * H, 0, xt, c.x1 + .4 * H, c.x1 + .4 * H, -.5 * H], y=[0, 0, H, H, -.4 * H, -.4 * H], fill="toself", fillcolor="#d9c7b8", line=dict(color="#5a3a2b", width=2), showlegend=False, hoverinfo="skip")
    s = np.clip(x * math.tan(rad(tal)), 0, H)
    f.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[y, s[::-1]], fill="toself", fillcolor="rgba(200,16,46,.25)", line=dict(color=ROJO, width=2), name=f"Masa del círculo crítico, FS {c.FS:.2f}", hoverinfo="skip")
    if anc:
        for y0, lib, L in anc.filas:
            x0 = y0 / math.tan(rad(tal))
            f.add_scatter(x=[x0, x0 + L * math.cos(rad(anc.eta))], y=[y0, y0 - L * math.sin(rad(anc.eta))], mode="lines", line=dict(color="#0b3c66", width=3), showlegend=False)
    f.update_yaxes(scaleanchor="x", title="Altura (m)")
    f.update_xaxes(title="Desde el pie (m)")
    return f


def bermas(Hb, cara, b, n):
    f, x, y, P = _f(340), 0., 0., [(-1.5 * Hb, 0), (0, 0)]
    for i in range(n):
        x += Hb / math.tan(rad(cara))
        y += Hb
        P.append((x, y))
        if i < n - 1:
            x += b
            P.append((x, y))
    P += [(x + 1.5 * Hb, y), (x + 1.5 * Hb, -.3 * Hb), (-1.5 * Hb, -.3 * Hb)]
    f.add_scatter(x=[p[0] for p in P], y=[p[1] for p in P], fill="toself", fillcolor="#d9c7b8", line=dict(color="#5a3a2b", width=2), showlegend=False, hoverinfo="skip")
    f.add_scatter(x=[0, x], y=[0, y], mode="lines", line=dict(color=ROJO, dash="dash", width=2), name=f"Interrampa {T.angulo_interrampa(Hb, cara, b, n):.1f}° de pie a cresta")
    f.update_yaxes(scaleanchor="x", title="Altura (m)")
    f.update_xaxes(title="m")
    return f



def comprobacion(c, comps=("1", "2", "3")):
    """Registro medido y suma de la onda extraída, por componente."""
    from plotly.subplots import make_subplots
    n = len(c.v)
    f = make_subplots(n, 1, shared_xaxes=True, vertical_spacing=.04)
    t = np.arange(c.v.shape[1])
    for i in range(n):
        f.add_scatter(x=t, y=c.v[i], name="Registro", line=dict(color="#7a868e", width=1.5), showlegend=i == 0, row=i + 1, col=1)
        f.add_scatter(x=t, y=c.y[i], name="Onda extraída, sumada otra vez", line=dict(color=ROJO, width=1.5), showlegend=i == 0, row=i + 1, col=1)
        f.update_yaxes(title="mm/s", row=i + 1, col=1)
    f.update_xaxes(title="Tiempo (ms)", row=n, col=1)
    f.update_layout(height=150 + 130 * n, margin=dict(l=8, r=8, t=30, b=8), plot_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0))
    return f


def onda_unitaria(w, K):
    f = _f(260)
    for i, s in enumerate(np.atleast_2d(w)):
        f.add_scatter(x=np.arange(len(s)), y=s * K, name=f"Componente {i + 1}", line=dict(color=[AC, ROJO, VERDE][i % 3], width=2))
    f.update_xaxes(title="Tiempo (ms)")
    f.update_yaxes(title="mm/s a D/√Q = 1")
    return f


def mapa_planta(x, y, Z, R, pts):
    """Curvas de igual PPV en planta, con los taladros y los puntos a proteger."""
    P, _, _ = V.planta(R)
    f = _f(560)
    z = np.log10(Z)
    a, b = math.floor(np.nanmin(z) * 4) / 4, math.ceil(np.nanpercentile(z, 98) * 4) / 4
    tk = [v for v in (.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if a <= math.log10(v) <= b]
    f.add_contour(x=x, y=y, z=z, customdata=Z, contours=dict(start=a, end=b, size=.125), colorscale="Turbo", line=dict(width=.5), connectgaps=False,
                  colorbar=dict(title="mm/s", thickness=12, tickvals=[math.log10(v) for v in tk], ticktext=[f"{v:g}" for v in tk]), hovertemplate="%{customdata:.1f} mm/s<extra></extra>")
    f.add_scatter(x=P[:, 0], y=P[:, 1], mode="markers", marker=dict(size=4, color="#111"), name="Taladros", hoverinfo="skip")
    q = [p for p in pts if abs(p.xy[0]) <= x[-1] + 1 and x[0] <= p.xy[0] <= x[-1] and y[0] <= p.xy[1] <= y[-1]]
    if q:
        f.add_scatter(x=[p.xy[0] for p in q], y=[p.xy[1] for p in q], mode="markers+text", text=[p.n for p in q], textposition="top center", marker=dict(size=11, color="white", line=dict(color="#111", width=2)), name="Puntos a proteger")
    f.update_yaxes(scaleanchor="x", title="Hacia la cara libre (m)")
    f.update_xaxes(title="A lo largo del frente (m)")
    return f


__all__ = ["M"]
