"""Dibujos del sostenimiento con Plotly: sección transversal y planta desarrollada.

La sección sigue el tipo de galería de las mallas de voladura (`tipo`). Sin tipo: hastiales rectos y bóveda
semicircular de radio B/2, la del libro.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import plotly.graph_objects as go
from shapely.geometry import LineString, MultiPoint, Point, box

from calculos import cuadros as cq
from core.sections import build_section

COLORES = {
    "roca": "#d9d4cc", "carga": "rgba(200,60,40,0.18)", "plastica": "#c0392b", "contorno": "#2c3e50",
    "perno": "#1f6fb2", "placa": "#0b3c66", "shotcrete": "rgba(120,120,120,0.55)", "cimbra": "#7d3c98",
    "arco": "rgba(214,137,16,0.75)", "madera": "#8e5a2b", "cable": "#16a085",
}


@dataclass
class Sostenimiento:
    ancho: float
    alto: float
    pernos_long: float | None = None
    pernos_esp: float | None = None
    pernos_desde_piso: float = 1.0
    pernos_nombre: str = "Pernos"
    pernos_dobleces: tuple = ()      # m desde la cabeza (pernos plegables)
    solo_techo: bool = False         # sin pernos en los hastiales
    cunas: list = field(default_factory=list)   # labor.dibujo_cunas
    cables_long: float | None = None
    cables_esp: float | None = None
    shotcrete_cm: float | None = None
    malla: bool = False
    cimbra: str | None = None        # nombre del perfil
    cimbra_esp: float | None = None
    arco_cm: float | None = None     # peralte del arco noruego
    arco_esp: float | None = None
    arco_b_cm: float | None = None   # ancho del arco (solo para el 3D)
    madera_pulg: float | None = None
    madera_esp: float | None = None
    rf: float | None = None          # radio de la zona plástica (Martin)
    a_eq: float | None = None
    h_carga: float | None = None
    tipo: str | None = None          # tipo de galería (core.sections); None = bóveda semicircular
    radio: float | None = None
    techo: float | None = None
    madera_geom: object = None       # cuadros.Cuadro ya ajustado
    titulo: str = ""
    notas: list = field(default_factory=list)


# ---------------------------------------------------------------- geometría
def _r(s: Sostenimiento) -> float:
    return s.ancho / 2


def _yc(s: Sostenimiento) -> float:
    return _seccion(s).springline if s.tipo else max(s.alto - _r(s), 0.0)


def _seccion(s):
    return build_section(s.tipo, s.ancho, s.alto, s.radio, s.techo)


def _camino(s):
    """Contorno de la galería de piso izquierdo a piso derecho, sin el piso."""
    P = list(_seccion(s).polygon.exterior.coords)[:-1]
    piso = [i for i, q in enumerate(P) if q[1] < 1e-9]
    k = max(piso, key=lambda i: P[i][0])
    P = P[k:] + P[:k]                     # antihorario: sube por la derecha y baja por la izquierda
    fin = min((i for i, q in enumerate(P) if q[1] < 1e-9), key=lambda i: P[i][0])
    return P[:fin + 1][::-1]


def _pos(s, u):
    """Punto y normal exterior a la distancia u de la corona."""
    L = LineString(_camino(s))
    c = L.length / 2 + u
    a, b = (L.interpolate(min(max(v, 0), L.length)) for v in (c - 1e-3, c + 1e-3))
    q, m = L.interpolate(c), math.hypot(b.x - a.x, b.y - a.y)
    return (q.x, q.y), (-(b.y - a.y) / m, (b.x - a.x) / m)


def techo_cargado(s):
    """Parte del contorno que recibe la roca suelta: desde el punto más ancho de un lado hasta el del otro."""
    C = contorno(s)
    if not s.tipo:
        return C[1:-1]
    m = max(x for x, _ in C) - 1e-6
    i, j = max(k for k, q in enumerate(C) if q[0] <= -m), min(k for k, q in enumerate(C) if q[0] >= m)
    return C[i:j + 1]


def cuadro_de(s):
    """El cuadro de madera ajustado a la sección de `s`."""
    return s.madera_geom or cq.ajustar(s.tipo or cq.GALLERY_TYPES[1], s.ancho, s.alto, s.madera_pulg * .0254, s.radio, s.techo)


def _semicircular(s):
    """La cimbra se calcula con bóveda semicircular: así se dibuja en las secciones donde esa forma cabe."""
    return replace(s, tipo=None) if s.tipo and s.tipo.startswith(("Baúl", "Rectangular", "Medio")) and s.alto >= s.ancho / 2 else s


def contorno(s: Sostenimiento, n_arco: int = 60) -> list[tuple[float, float]]:
    """Contorno de piso izquierdo a piso derecho, pasando por la bóveda."""
    if s.tipo:
        return _camino(s)
    r, yc = _r(s), _yc(s)
    pts = [(-r, 0.0), (-r, yc)]
    for i in range(1, n_arco):
        t = math.pi - math.pi * i / n_arco
        pts.append((r * math.cos(t), yc + r * math.sin(t)))
    pts += [(r, yc), (r, 0.0)]
    return pts


def _offset(s: Sostenimiento, d: float, desde: float = 0.0, n_arco: int = 60) -> list[tuple[float, float]]:
    """Contorno desplazado d hacia adentro (d > 0) o afuera (d < 0)."""
    if s.tipo:
        C = _camino(s)
        (ax, _), (bx, by) = C[0], C[1]
        k = (bx - ax) / max(by, 1e-6)     # los hastiales se prolongan bajo el piso con su misma inclinación
        L = LineString([(ax - k, -1.0)] + C + [(-ax + k, -1.0)]).parallel_offset(abs(d), "right" if d > 0 else "left", join_style=2)
        P = [L.interpolate(L.project(Point(q))) for q in C]
        return [(q.x, max(q.y, desde)) for q in P]
    r, yc = _r(s), _yc(s)
    rr = r - d
    pts = [(-rr, desde), (-rr, yc)]
    for i in range(1, n_arco):
        t = math.pi - math.pi * i / n_arco
        pts.append((rr * math.cos(t), yc + rr * math.sin(t)))
    pts += [(rr, yc), (rr, desde)]
    return pts


def perimetro_sostenido(s: Sostenimiento, desde_piso: float) -> float:
    if s.tipo:
        return LineString(_camino(s)).intersection(box(-99, desde_piso, 99, 99)).length
    r, yc = _r(s), _yc(s)
    return 2 * max(yc - desde_piso, 0) + math.pi * r


def _punto_en_perimetro(s: Sostenimiento, u: float, desde_piso: float):
    """u = distancia desde la corona (negativa a la izquierda). Devuelve punto y normal exterior."""
    if s.tipo:
        if abs(u) > LineString(_camino(s)).length / 2:
            return None
        q = _pos(s, u)
        return None if q[0][1] < desde_piso else q
    r, yc = _r(s), _yc(s)
    medio_arco = math.pi * r / 2
    lado = -1 if u < 0 else 1
    a = abs(u)
    if a <= medio_arco:
        t = math.pi / 2 - a / r if lado > 0 else math.pi / 2 + a / r
        x, y = r * math.cos(t), yc + r * math.sin(t)
        return (x, y), (math.cos(t), math.sin(t))
    y = yc - (a - medio_arco)
    if y < desde_piso:
        return None
    return (lado * r, y), (lado * 1.0, 0.0)


def posiciones_anillo(s: Sostenimiento, esp: float, desde_piso: float):
    """Pernos de un anillo: uno en la corona y simétricos cada 'esp' por el contorno."""
    out, k = [], 0
    while True:
        u = k * esp
        pi = _punto_en_perimetro(s, u, desde_piso)
        if pi is None or s.solo_techo and pi[1][1] < .3:
            break
        out.append(pi)
        if k > 0:
            out.append(_punto_en_perimetro(s, -u, desde_piso))
        k += 1
        if k > 200:
            break
    return out


def _dibujar_cuadro(fig, s, c):
    p = cq.piezas(c)

    def forma(grupos, relleno, borde, nombre, visible=True):
        xs, ys = [], []
        for g in grupos:
            for x, y in list(g) + [g[0]]:
                xs.append(x), ys.append(y)
            xs.append(None), ys.append(None)
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=relleno, mode="lines", line=dict(color=borde, width=1),
                                     name=nombre, hoverinfo="name", showlegend=visible))

    circ = [(math.cos(t), math.sin(t)) for t in (k * math.pi / 8 for k in range(16))]
    R = p["dr"] / 2 * .94
    forma([[(x + R * a, z + R * b) for a, b in circ] for x, z in p["rollizos"]] + p["travesanos"], "#d9b98c", "#a88452", "Encribado")
    forma(p["costillas"], "#caa06a", "#8a6636", "Encostillado")
    forma(p["topes"], "#d9794a", "#8f4320", "Topes")
    forma(p["postes"] + [p["sombrero"]] + p["patillas"] + ([p["solera"]] if p["solera"] else []), COLORES["madera"], "#5d3a1a",
          f'Cuadro {c.tipo} Ø {s.madera_pulg:.0f}" @ {s.madera_esp or 1:.2f} m')
    for y, t in ((c.zp + c.d / 2, f"Sombrero {c.largo_sombrero:.2f} m"),):
        fig.add_annotation(x=0, y=y, text=t, showarrow=False, font=dict(size=12, color="white"))
    fig.add_annotation(x=0, y=c.zp / 2, showarrow=False, font=dict(size=12, color="#222"),
                       text=f"<b>Libre</b><br>Arriba {c.libre_techo:.2f} m<br>Piso {c.libre_piso:.2f} m<br>Alto {c.libre_alto:.2f} m<br>"
                            f"Poste {c.largo_poste:.2f} m" + (f" a {c.angulo:.0f}°" if c.angulo > .5 else ""))


# ---------------------------------------------------------------- sección
def figura_seccion(s: Sostenimiento) -> go.Figure:
    fig = go.Figure()
    r, yc = _r(s), _yc(s)
    extra = max(s.h_carga or 0, (s.rf or 0) - (s.a_eq or 0), max([c["alt"] for c in s.cunas], default=0), s.pernos_long or 0, s.cables_long or 0) + 1.0
    xmax = r + extra
    ymax = s.alto + extra

    # Roca alrededor
    fig.add_shape(type="rect", x0=-xmax, y0=-0.5, x1=xmax, y1=ymax, fillcolor=COLORES["roca"],
                  line_width=0, layer="below")

    # Zona cargada (altura equivalente)
    if s.h_carga and s.h_carga > 0:
        T = techo_cargado(s)
        T = T + [(r, s.alto + s.h_carga), (-r, s.alto + s.h_carga), T[0]]
        poly_x, poly_y = zip(*T)
        fig.add_trace(go.Scatter(x=poly_x, y=poly_y, fill="toself", mode="lines", fillcolor=COLORES["carga"],
                                 line=dict(color="rgba(192,57,43,0.6)", dash="dot", width=1),
                                 name=f"Roca cargada (h = {s.h_carga:.2f} m)", hoverinfo="name"))

    # Zona plástica de Martin
    if s.rf and s.a_eq and s.rf > s.a_eq:
        cy = s.alto / 2
        t = [i * 2 * math.pi / 120 for i in range(121)]
        fig.add_trace(go.Scatter(x=[s.rf * math.cos(a) for a in t], y=[cy + s.rf * math.sin(a) for a in t],
                                 mode="lines", line=dict(color=COLORES["plastica"], dash="dash", width=1.5),
                                 name=f"Zona plástica Rf = {s.rf:.2f} m", hoverinfo="name"))

    # Cuñas, proyectadas sobre la sección
    for c in s.cunas:
        P = list(MultiPoint([(x, z) for x, _, z in c["V"]]).convex_hull.exterior.coords)
        fig.add_trace(go.Scatter(x=[p[0] for p in P], y=[p[1] for p in P], fill="toself", mode="lines", fillcolor=c["color"], opacity=.6, line=dict(color="#333", width=1),
                                 name=c["nombre"], text=c["texto"], hoverinfo="text", showlegend=True))

    # Excavación (vacío)
    cx, cy_ = zip(*contorno(s))
    fig.add_trace(go.Scatter(x=list(cx) + [cx[0]], y=list(cy_) + [cy_[0]], fill="toself", mode="lines", fillcolor="white",
                             line=dict(color=COLORES["contorno"], width=2), name="Excavación",
                             hovertemplate=f"Sección {s.ancho:.2f} × {s.alto:.2f} m<extra></extra>"))

    # Shotcrete
    if s.shotcrete_cm:
        e = s.shotcrete_cm / 100
        ext = contorno(s)
        inn = _offset(s, e)[::-1]
        px, py = zip(*(ext + inn + [ext[0]]))
        fig.add_trace(go.Scatter(x=px, y=py, fill="toself", mode="lines", fillcolor=COLORES["shotcrete"], line_width=0,
                                 name=f"Shotcrete {s.shotcrete_cm:.1f} cm" + (" + malla" if s.malla else ""),
                                 hoverinfo="name"))
        if s.malla:
            mx, my = zip(*_offset(s, e * 0.5))
            fig.add_trace(go.Scatter(x=mx, y=my, mode="lines", line=dict(color="#333", width=1, dash="dot"),
                                     name="Malla electrosoldada", hoverinfo="name"))

    # Arco noruego
    if s.arco_cm:
        h = s.arco_cm / 100
        e0 = (s.shotcrete_cm or 0) / 100
        ext = _offset(s, e0, desde=0)
        inn = _offset(s, e0 + h, desde=0)[::-1]
        px, py = zip(*(ext + inn + [ext[0]]))
        fig.add_trace(go.Scatter(x=px, y=py, fill="toself", mode="lines", fillcolor=COLORES["arco"], line=dict(color="#a0522d", width=1),
                                 name=f"Arco noruego h = {s.arco_cm:.0f} cm @ {s.arco_esp or 1:.2f} m",
                                 hoverinfo="name"))

    # Cimbra
    if s.cimbra:
        e0 = (s.shotcrete_cm or 0) / 100 + 0.08
        cx2, cy2 = zip(*_offset(_semicircular(s), e0))
        fig.add_trace(go.Scatter(x=cx2, y=cy2, mode="lines", line=dict(color=COLORES["cimbra"], width=7),
                                 name=f"Cimbra {s.cimbra} @ {s.cimbra_esp or 1:.2f} m", hoverinfo="name"))
        fig.add_trace(go.Scatter(x=[-r + e0 - 0.15, -r + e0 + 0.15, None, r - e0 - 0.15, r - e0 + 0.15],
                                 y=[0, 0, None, 0, 0], mode="lines", line=dict(color=COLORES["cimbra"], width=10),
                                 showlegend=False, hoverinfo="skip"))

    # Cuadro de madera
    c = cuadro_de(s) if s.madera_pulg else None
    if c:
        _dibujar_cuadro(fig, s, c)

    # Pernos y cables
    def dibujar_anclajes(long, esp, color, nombre, ancho_linea):
        pos = posiciones_anillo(s, esp, s.pernos_desde_piso)
        xs, ys, px, py = [], [], [], []
        for (x, y), (nx, ny) in pos:
            xs += [x, x + nx * long, None]
            ys += [y, y + ny * long, None]
            px.append(x)
            py.append(y)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=ancho_linea),
                                 name=f"{nombre}: {len(pos)} por anillo, L = {long:.1f} m, @ {esp:.2f} m",
                                 hoverinfo="name"))
        fig.add_trace(go.Scatter(x=px, y=py, mode="markers", marker=dict(color=COLORES["placa"], size=7, symbol="square"),
                                 showlegend=False, hoverinfo="skip"))
        return len(pos)

    if s.pernos_long and s.pernos_esp:
        n = dibujar_anclajes(s.pernos_long, s.pernos_esp, COLORES["perno"], s.pernos_nombre, 3)
        s.notas.append(f"{n} pernos por anillo")
        if s.pernos_dobleces:
            Q = [(x + nx * q, y + ny * q) for (x, y), (nx, ny) in posiciones_anillo(s, s.pernos_esp, s.pernos_desde_piso) for q in s.pernos_dobleces]
            fig.add_trace(go.Scatter(x=[a for a, _ in Q], y=[b for _, b in Q], mode="markers", marker=dict(color="#c0392b", size=8, symbol="diamond"),
                                     name="Punto de doblez", hoverinfo="name"))
    if s.cables_long and s.cables_esp:
        dibujar_anclajes(s.cables_long, s.cables_esp, COLORES["cable"], "Cable bolting", 2)

    # Cotas
    fig.add_annotation(x=0, y=-0.3, text=f"B = {s.ancho:.2f} m", showarrow=False, font=dict(size=13, color="#222"))
    fig.add_annotation(x=-xmax + 0.25, y=s.alto / 2, text=f"H = {s.alto:.2f} m", showarrow=False, textangle=-90,
                       font=dict(size=13, color="#222"))
    fig.add_shape(type="line", x0=-xmax + 0.45, x1=-xmax + 0.45, y0=0, y1=s.alto, line=dict(color="#555", width=1))
    fig.add_shape(type="line", x0=-xmax, x1=xmax, y0=0, y1=0, line=dict(color="#555", width=2))

    fig.update_xaxes(range=[-xmax, xmax], showgrid=False, zeroline=False, title="m")
    fig.update_yaxes(range=[-0.6, ymax], showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, title="m")
    fig.update_layout(title=s.titulo or "Sección transversal", plot_bgcolor="white", height=560,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0, font=dict(size=11)))
    return fig


# ---------------------------------------------------------------- planta desarrollada
def figura_planta(s: Sostenimiento, avance: float = 6.0, tresbolillo: bool = True) -> go.Figure:
    """Contorno 'desenrollado': eje X = avance, eje Y = perímetro desde el hastial izquierdo."""
    fig = go.Figure()
    per = perimetro_sostenido(s, 0.0)
    r, yc = _r(s), _yc(s)
    hast = (per - perimetro_sostenido(s, yc)) / 2 if s.tipo else yc
    recta = bool(s.tipo) and s.tipo.startswith(("Rectangular", "Trapezoidal"))
    if recta:
        hast = math.hypot(*(b - a for a, b in zip(*contorno(s)[:2])))
    # franjas: hastial izq, bóveda, hastial der
    for y0, y1, txt in [(0, hast, "Hastial izq."), (hast, per - hast, "Techo" if recta else "Bóveda"), (per - hast, per, "Hastial der.")]:
        fig.add_shape(type="rect", x0=0, x1=avance, y0=y0, y1=y1, line_width=0,
                      fillcolor="#f4f1ec" if txt in ("Bóveda", "Techo") else "#ebe6de", layer="below")
        fig.add_annotation(x=avance, y=(y0 + y1) / 2, text=txt, showarrow=False, xanchor="left", font=dict(size=11))
    fig.add_shape(type="line", x0=0, x1=avance, y0=per / 2, y1=per / 2, line=dict(color="#999", dash="dot"))
    fig.add_annotation(x=0, y=per / 2, text="Corona", showarrow=False, xanchor="right", font=dict(size=10, color="#777"))

    if s.shotcrete_cm:
        fig.add_shape(type="rect", x0=0, x1=avance, y0=0, y1=per, fillcolor="rgba(120,120,120,0.18)", line_width=0)

    def malla(esp, desde, color, nombre, simbolo):
        xs, ys = [], []
        fila, x = 0, esp / 2
        while x <= avance + 1e-9:
            off = (esp / 2 if (tresbolillo and fila % 2) else 0.0)
            # posiciones simétricas desde la corona
            k = 0
            while True:
                for sign in ((1,) if k == 0 and off == 0 else (1, -1)):
                    u = k * esp + off
                    if u > per / 2 - desde:
                        continue
                    ys.append(per / 2 + sign * u)
                    xs.append(x)
                k += 1
                if k * esp + off > per / 2 - desde:
                    break
            x += esp
            fila += 1
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=color, size=10, symbol=simbolo),
                                 name=f"{nombre} ({len(xs)} en {avance:.0f} m)",
                                 hovertemplate="Avance %{x:.2f} m<br>Perímetro %{y:.2f} m<extra></extra>"))

    if s.pernos_esp:
        malla(s.pernos_esp, max(hast, s.pernos_desde_piso) if s.solo_techo else s.pernos_desde_piso, COLORES["perno"], s.pernos_nombre, "circle")
    if s.cables_esp:
        malla(s.cables_esp, s.pernos_desde_piso, COLORES["cable"], "Cable bolting", "diamond")
    for esp, nombre, color, ancho in [(s.cimbra_esp if s.cimbra else None, f"Cimbras {s.cimbra}", COLORES["cimbra"], 6),
                                      (s.arco_esp if s.arco_cm else None, "Arcos noruegos", "#d68910", 9),
                                      (s.madera_esp if s.madera_pulg else None, "Cuadros de madera", COLORES["madera"], 7)]:
        if esp:
            xs, ys, x = [], [], esp / 2
            while x <= avance + 1e-9:
                xs += [x, x, None]
                ys += [0, per, None]
                x += esp
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=ancho),
                                     name=f"{nombre} @ {esp:.2f} m", hoverinfo="name"))

    fig.update_xaxes(range=[0, avance], title="Avance (m)", dtick=1, showgrid=True, gridcolor="#eee")
    fig.update_yaxes(range=[0, per], title="Perímetro desarrollado (m)", showgrid=True, gridcolor="#eee")
    fig.update_layout(title="Planta desarrollada del sostenimiento", plot_bgcolor="white", height=480,
                      margin=dict(l=10, r=80, t=50, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, font=dict(size=11)))
    return fig
