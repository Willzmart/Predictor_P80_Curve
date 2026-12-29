"""Figuras de Plotly. Reciben S (entradas) y R (resultados) y devuelven go.Figure."""
import math

import numpy as np
import plotly.graph_objects as go

from superficie import motor as M
from superficie.diseno import fm, fx, gr, instrucciones

COL, FON, TACO, AIRE, FALLA = "#12b5ab", "#ffd34d", "#dccabf", "#eef9fb", "#ffe600"
ROCA, CIELO, AC, ROJO = "#a94f35", "#cfe8ee", "#00757c", "#c8102e"
FAMILIAS = ["#0077b6", "#d1495b", "#2a9d4a", "#8e5bbf", "#c77d0a", "#4a6670"]
CFG = dict(displaylogo=False, scrollZoom=False, modeBarButtonsToRemove=["select2d", "lasso2d", "autoScale2d"])


def _base(alto, **kw):
    f = go.Figure()
    f.update_layout(height=alto, margin=dict(l=8, r=8, t=26, b=8), dragmode=False, hoverlabel=dict(align="left"),
                    legend=dict(orientation="h", y=-.12, x=0), separators=", ", **kw)
    return f


def _cerca(hs, f, y):
    return min((h for h in hs if h.r == f), key=lambda h: abs(h.y - y))


def _pt(h, l):
    return h.x + h.hx * l, h.z0 + h.hz * l


def _nota(h):
    return "<br>".join([f"<b>{h.id}</b>{', buffer' if h.buf else ''}", f"{fx(h.t.L)} m · {fx(h.t.Q, 1 if h.t.Q < 20 else 0)} kg", f"Sale a {fx(h.ms, 0)} ms", *instrucciones(h)])


def _trazo(f, h, a, b, color, ancho, nombre=None, texto=None):
    n = 9 if texto else 2                                         # puntos intermedios para que el toque encuentre el taladro
    p = [_pt(h, a + (b - a) * i / (n - 1)) for i in range(n)]
    f.add_scatter(x=[q[0] for q in p], y=[q[1] for q in p], mode="lines", line=dict(color=color, width=ancho), name=nombre, showlegend=False,
                  hoverinfo="text" if texto else "skip", text=texto)


def _terreno(f, pf, x0, x1, zb, relleno=True):
    xs = sorted({x0, x1, *[h.x for h in pf.f if x0 < h.x < x1]})
    cara = [(x0, pf.zf), (pf.xf, pf.zf), (0, pf.z0)] if pf.libre else []
    if pf.libre:
        xs = [x for x in xs if x > 0]
    b = cara + [(x, float(pf.top(x))) for x in xs]
    if relleno:
        c = b + [(x1, zb), (x0, zb)]
        f.add_scatter(x=[q[0] for q in c], y=[q[1] for q in c], mode="lines", fill="toself", fillcolor=ROCA, line=dict(width=0), hoverinfo="skip", showlegend=False)
    f.add_scatter(x=[q[0] for q in b], y=[q[1] for q in b], mode="lines", line=dict(color="#2a130c", width=2), hoverinfo="skip", showlegend=False)
    p = ([(pf.xf, pf.zf)] if pf.libre else [(x0, float(pf.piso(x0)))]) + [(x, float(pf.piso(x))) for x in xs]
    f.add_scatter(x=[q[0] for q in p], y=[q[1] for q in p], mode="lines", line=dict(color="white", width=1.5, dash="dash"), hoverinfo="skip", showlegend=False)


def _fallas_seccion(f, p, y0, x0, x1, zb):
    for k in p.F:
        q = M.traza(k.nx, k.nz, k.nx * k.x - k.ny * (y0 - k.y), x0, x1, 0, zb)
        if q:
            x, z = zip(*q)
            f.add_scatter(x=x, y=z, mode="lines", line=dict(color="#111", width=6), hoverinfo="skip", showlegend=False)
            f.add_scatter(x=x, y=z, mode="lines", line=dict(color=FALLA, width=3, dash="dash"), name=k.n, hovertemplate=f"{k.n}<extra></extra>", showlegend=False)


def _ejes(f, x0, x1, zb, zt=0, vertical=1):
    f.update_xaxes(range=[x0, x1], title="Distancia desde la cresta (m)", zeroline=False, showgrid=False, constrain="domain")
    f.update_yaxes(range=[zb, zt], title="Profundidad (m)", zeroline=False, showgrid=False, scaleanchor="x", scaleratio=vertical, constrain="domain")


def _alto(ancho, prof, extra):
    """Alto que deja poco margen vacío en un celular y sigue siendo legible en una computadora."""
    return round(max(290, min(480, extra + 420 * prof / ancho)))


def seccion(S, R):
    p, y0 = R.p, M.medio(R.hs).y
    filas, pf = [_cerca(R.hs, i, y0) for i in range(R.nr)], M.perfil(p, R.hs)
    w, B, pc, H = M.pared(p, R.hs) if p.pared else None, filas[0].B, R.pc[:1], p.H
    zb = max(max(h.z0 + h.t.L * h.hz for h in filas), pf.zm) + max(.6, pf.zm * .12)
    x0 = pf.xf - B * 1.15 if pf.libre else min(h.x + min(0, h.hx * h.t.L) for h in filas) - B * .7
    x1 = (max(w.cr, min(pc[0].x, w.cr + 1.6 * H) if pc else 0) if w else max(h.x for h in filas)) + B * .8
    f = _base(_alto(x1 - x0, zb * 1.16 * (max(1, min(5, (x1 - x0) / zb * .4)) if S['mod'] == 'rampa' else 1), 120), plot_bgcolor=CIELO)
    _terreno(f, pf, x0, x1, zb)
    if w:
        xp = w.x(H)
        f.add_scatter(x=[w.cr, xp], y=[0, H], mode="lines", line=dict(color="rgba(255,255,255,.55)", width=9 if pc and M.ang_precorte(p) == p.ang else 3),
                      hovertemplate=f"Talud final a {gr(p.ang)}°<extra></extra>", showlegend=False)
        f.add_annotation(x=xp, y=H, text=f"<b>{gr(p.ang)}°</b>", showarrow=False, xanchor="left", yanchor="bottom", xshift=26, font=dict(color="white", size=14))
    tw = 5 if len(filas) > 14 else 9
    for h in filas + pc:
        a, q = h.t.aire, tw - 3 if h.pc else tw
        _trazo(f, h, 0, h.t.L, TACO, q, texto=_nota(h))
        for s in h.t.segs:
            _trazo(f, h, s.a, s.b, FON if s.k == "f" else COL, max(2, q - 3) if s.k == "p" else q, texto=_nota(h))
        if a:
            _trazo(f, h, a.a, a.b, "#2a130c", q + 2)
            _trazo(f, h, a.a, a.b, AIRE, q - 2, texto=_nota(h))
    _fallas_seccion(f, p, y0, x0, x1, zb)
    for n, c in (("Taco", TACO), ("Columna", COL), ("Fondo", FON), ("Aire", AIRE)):
        if n in ("Taco", "Columna") or n == "Fondo" and R.t.lf or n == "Aire" and R.tap:
            f.add_scatter(x=[None], y=[None], mode="markers", name=n, marker=dict(size=13, symbol="square", color=c, line=dict(color="#2a130c", width=1)))
    alza = zb * .16
    for h, t in [(next((h for h in filas if h.buf), None), "Buffer"), (pc[0] if pc else None, "Precorte")]:
        if h and h.x < x1 and h.z0 == 0:
            f.add_annotation(x=h.x, y=0, text=t, showarrow=False, yanchor="bottom", yshift=2 if t == "Buffer" else 18, font=dict(color="#2a130c", size=13))
    if pf.libre:
        f.add_annotation(x=filas[0].x / 2, y=0, text=f"{fm(filas[0].x)} m", showarrow=False, yanchor="bottom", yshift=2, font=dict(color="#2a130c", size=13))
    v = 1
    if S["mod"] == "rampa":                                       # la rampa es muy tendida: se amplía la escala vertical
        v = max(1, min(5, (x1 - x0) / zb * .4))
    _ejes(f, x0, x1, zb, -alza, v)
    f.update_layout(legend_y=-.2)
    return f, v


def _color_ms(f):
    return f"hsl({round(190 - 175 * f)},70%,62%)"


def planta(S, R, modo="ms"):
    """modo 'ms': tiempos de salida con animación. modo 'fallas': taladros cortados por discontinuidades."""
    p = R.p
    w = M.pared(p, R.hs) if p.pared else None
    lim = w.cr + S["H"] if w else 1e9
    px = {h.id: max(0, min(h.x, lim)) if h.pc else h.x for h in R.todos}
    x1, y1 = max([*px.values(), w.cr if w else 0]), max(h.y for h in R.todos)
    fin, mar = R.sq.fin or 1, S["B"] * .6
    f = _base(_alto(y1 + 2 * mar, x1 + 3 * mar, 190 if modo == "ms" else 150))
    grupos = [("Producción", [h for h in R.hs if not h.buf], "circle", 20), ("Buffer", [h for h in R.hs if h.buf], "square", 15), ("Precorte", R.pc, "circle", 7)]
    grupos = [g for g in grupos if g[1]]
    pocos = max(len([h for h in R.hs if h.r == 0]), 1) <= 14 and R.nr <= 8

    def marcador(hs, tam, t=None):
        if modo == "fallas":
            c = [FALLA if h.t.cortes else "#f0a24a" if h.fa else AC for h in hs]
            return dict(size=tam * .75, color=c, line=dict(color="#111", width=[3 if h.mov else 1 for h in hs]))
        c = [_color_ms(h.ms / fin) if t is None or h.ms <= t + .01 else "rgba(128,128,128,.25)" for h in hs]
        return dict(size=tam if pocos else tam * .55, color=c, line=dict(width=0))
    for n, hs, sim, tam in grupos:
        mk = marcador(hs, tam)
        mk["symbol"] = sim
        txt = modo == "ms" and pocos and n == "Producción"
        f.add_scatter(x=[h.y for h in hs], y=[px[h.id] for h in hs], mode="markers+text" if txt else "markers", marker=mk, name=n, showlegend=len(grupos) > 1,
                      text=[f"{h.ms:.0f}" for h in hs] if txt else None, textfont=dict(size=10, color="#101010"), hovertext=[_nota(h) for h in hs], hoverinfo="text")
    nb = len(f.data)
    if not p.sinCara:
        f.add_hline(y=0, line=dict(color="#7a3524", width=4), annotation_text="Cara libre", annotation_position="top left")
    if w:
        f.add_hline(y=w.cr, line=dict(color="gray", width=1.5, dash="dash"), annotation_text=f"Cresta del talud final, {gr(S['ang'])}°", annotation_position="bottom left")
    for k in p.F:
        q = M.traza(k.nx, k.ny, k.nx * k.x + k.ny * k.y, 0, x1 + mar, -mar, y1 + mar)
        if q:
            q = sorted(q, key=lambda a: -a[0])                    # el nombre va en el extremo más lejano a la cara
            f.add_scatter(x=[a[1] for a in q], y=[a[0] for a in q], mode="lines+text", line=dict(color=ROJO, width=3, dash="dash"), text=[k.n, ""],
                          textposition="middle right" if q[0][1] < y1 * .8 else "middle left", textfont=dict(color=ROJO), hovertemplate=f"{k.n}, zona de {fx(k.e)} m<extra></extra>", showlegend=False)
    f.update_xaxes(title="A lo largo del frente (m)", range=[-mar, y1 + mar], zeroline=False, showgrid=False)
    f.update_yaxes(title="Desde la cresta (m)", range=[x1 + mar * 1.6, -mar * 1.4], zeroline=False, showgrid=False, scaleanchor="x", constrain="domain")
    if modo == "ms":
        ts = sorted({h.ms for h in R.todos})
        ts = [ts[round(i * (len(ts) - 1) / 39)] for i in range(40)] if len(ts) > 40 else ts
        f.frames = [go.Frame(name=f"{t:.0f}", traces=list(range(nb)), data=[go.Scatter(marker=dict(marcador(hs, tam, t), symbol=sim)) for _, hs, sim, tam in grupos]) for t in ts]
        op = dict(mode="immediate", transition=dict(duration=0))
        f.update_layout(margin_b=95, legend=dict(y=1.02, yanchor="bottom", x=1, xanchor="right"), updatemenus=[dict(type="buttons", direction="left", x=0, y=-.2, xanchor="left", yanchor="top", showactive=False, buttons=[
            dict(label="▶ Reproducir", method="animate", args=[None, dict(op, frame=dict(duration=140, redraw=False), fromcurrent=False)]),
            dict(label="Todo", method="animate", args=[[f"{ts[-1]:.0f}"], dict(op, frame=dict(duration=0, redraw=False))])])])
    return f


def kuzram(R, alto=300, finos=True):
    """Granulometría del diseño. finos: con la ley de potencia de Lownds bajo el P40; la curva sin ella queda punteada."""
    k, x = R.gr, 10 ** np.linspace(-1, math.log10(300), 140)
    ver = k.pasa if finos else k.pasa0
    f = _base(alto)
    f.add_scatter(x=x, y=100 * ver(x), mode="lines", fill="tozeroy", line=dict(color=AC, width=3), hovertemplate="%{x:.1f} cm: pasa %{y:.0f} %<extra></extra>", showlegend=False)
    if finos:
        f.add_scatter(x=x, y=100 * k.pasa0(x), mode="lines", line=dict(color="#777", width=1.5, dash="dot"), hovertemplate="%{x:.1f} cm: pasa %{y:.0f} %<extra>Sin finos</extra>", showlegend=False)
    f.add_scatter(x=[k.p80], y=[80], mode="markers+text", marker=dict(size=12, color="#8b2a1b"), text=[f"P80 {fx(k.p80, 0)} cm"], textposition="top left", hoverinfo="skip", showlegend=False)
    if R.xp:
        f.add_scatter(x=x, y=100 * R.xp.pasa(x / 100), mode="lines", line=dict(color="#1f6fb2", width=3, dash="dash"), hovertemplate="%{x:.1f} cm: pasa %{y:.0f} %<extra>xP-frag</extra>", showlegend=False)
    f.update_xaxes(type="log", title="Tamaño (cm)", tickvals=[.1, .3, 1, 3, 10, 30, 100, 300], range=[-1, math.log10(300)])
    f.update_yaxes(title="Pasante (%)", range=[0, 104])
    return f


def _mapa(S, R, F, z, escala, zmax, barra, texto):
    v = max(1, min(5, (F.x1 - F.x0) / F.z1 * .4)) if S["mod"] == "rampa" else 1
    f = _base(_alto(F.x1 - F.x0, F.z1 * v, 170))
    f.add_heatmap(x=F.xs, y=F.zs, z=z, zmin=0, zmax=zmax, colorscale=escala, colorbar=dict(orientation="h", y=-.42, thickness=12, len=.95, **barra), customdata=F.a,
                  hovertemplate=texto, zsmooth=False)
    for i in sorted({h.r for h in F.near}):
        h = _cerca(F.near, i, F.y0)
        _trazo(f, h, 0, h.t.L, "white", 4)
        for s in h.t.segs:
            _trazo(f, h, s.a, s.b, "#141414", 3)
    _terreno(f, F.pf, F.x0, F.x1, F.z1, relleno=False)
    _fallas_seccion(f, R.p, F.y0, F.x0, F.x1, F.z1)
    if F.w:
        f.add_scatter(x=[F.w.cr, F.w.x(S["H"])], y=[0, S["H"]], mode="lines", line=dict(color="white", width=3), hoverinfo="skip", showlegend=False)
    _ejes(f, F.x0, F.x1, F.z1, 0, v)
    return f


def energia(S, R, F):
    q, a = F.req, F.a
    with np.errstate(divide="ignore", invalid="ignore"):          # bajo lo requerido, lineal; encima, logarítmico hasta 6 veces
        z = np.where(a < q, a / q * .2, np.minimum(1, .2 + .8 * np.log(a / q) / math.log(6)))
    v = [0, q, 2 * q, 6 * q]
    pos = [0, .2, .2 + .8 * math.log(2) / math.log(6), 1]
    esc = [[0, "rgb(38,54,140)"], [.2, "rgb(0,140,190)"], [.4, "rgb(60,180,120)"], [.6, "rgb(240,215,60)"], [.8, "rgb(235,120,40)"], [1, "rgb(170,20,40)"]]
    return _mapa(S, R, F, z, esc, 1, dict(tickvals=pos, ticktext=[("≥ " if i == 3 else "") + fx(t, 2) for i, t in enumerate(v)], title=dict(text="kg/t", side="top")),
                 "%{customdata:.2f} kg/t<extra></extra>")


def dano(S, R, F):
    n = np.where(np.isnan(F.a), np.nan, sum((np.nan_to_num(F.a) >= m * F.pc).astype(float) for m in (.25, 1, 4)))
    c = ["rgb(150,165,160)", "rgb(250,220,110)", "rgb(240,140,50)", "rgb(190,25,40)"]
    esc = [[(i + j) / 4, q] for i, q in enumerate(c) for j in (0, 1)]
    return _mapa(S, R, F, n + .5, esc, 4, dict(tickvals=[.5, 1.5, 2.5, 3.5], ticktext=["Sin daño", "Extiende", "Nuevas fract.", "Intenso"]),
                 "PPV %{customdata:.0f} mm/s<extra></extra>")


def estereograma(S, R, alto=420):
    """Red equiárea, hemisferio inferior."""
    f, J, fam = _base(alto), S["jun"], R.fam
    t = np.linspace(0, 2 * math.pi, 121)
    if len(J) > 4:                                                # densidad de polos
        P, n = np.array([M.normal(j["d"], j["a"]) for j in J]), 90
        e = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(e, e)
        q = X ** 2 + Y ** 2
        h = np.sqrt(np.maximum(0, 2 - q))
        U = np.stack([X * h, Y * h, -(1 - q)], -1)
        d = np.exp(60 * (np.abs(U @ P.T) - 1)).sum(-1)
        d[q > 1] = np.nan
        f.add_contour(x=e, y=e, z=d / np.nanmax(d), showscale=False, hoverinfo="skip", contours=dict(start=1 / 6, end=5 / 6, size=1 / 6, coloring="fill"), line=dict(width=0),
                      colorscale=[[0, "rgba(200,90,45,0)"], [1, "rgba(200,90,45,.75)"]])
    f.add_scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="gray", width=1.5), hoverinfo="skip", showlegend=False)

    def arco(d, a, nombre, **linea):
        c = M.circulo(d, a)
        f.add_scatter(x=[q[0] for q in c], y=[q[1] for q in c], mode="lines", line=linea, name=nombre, hovertemplate=f"{nombre}: {fx(d, 0)}/{fx(a, 0)}<extra></extra>")
    arco(S["tal"], S["az"], "Talud", color="gray", width=2, dash="dot")
    if J:
        c = [M.proyecta(M.normal(j["d"], j["a"])) for j in J]
        f.add_scatter(x=[q[0] for q in c], y=[q[1] for q in c], mode="markers", showlegend=False, hoverinfo="text", hovertext=[f"{fx(j['d'], 0)}/{fx(j['a'], 0)}" for j in J],
                      marker=dict(size=7, color=["#999" if i < 0 else FAMILIAS[i] for i in fam.fam], line=dict(color="white", width=.7)))
    for i, k in enumerate(fam.out):
        arco(k.d, k.a, k.n, color=FAMILIAS[i], width=2)
    for k in S["fal"]:
        arco(k["d"], k["a"], k["n"], color=ROJO, width=4)
    for l, x, y in (("N", 0, 1.09), ("E", 1.09, 0), ("S", 0, -1.09), ("O", -1.09, 0)):
        f.add_annotation(x=x, y=y, text=l, showarrow=False, font_size=14)
    f.update_xaxes(visible=False, range=[-1.18, 1.18], constrain="domain")
    f.update_yaxes(visible=False, range=[-1.18, 1.18], scaleanchor="x", constrain="domain")
    return f
