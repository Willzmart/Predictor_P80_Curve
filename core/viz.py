"""Figuras Plotly genéricas: vista 2D (frente o planta), vista 3D, columnas de carga y secuencia."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

STEM = "#9c8f7a"
SPACER = "#e9dcae"
CORD = "#e4572e"
FUSE = "#f2c200"
PRIMER = "#ff2d2d"
ROCK_FILL = "rgba(160,160,160,0.18)"


def _xy(coords):
    a = np.asarray(coords)
    return list(a[:, 0]), list(a[:, 1])


def view_2d(res, label="id", seq=None, show_vectors=False, show_openings=True, height=700):
    v = res.view2d
    h = res.holes.copy()
    if res.p.get("view_filter"):
        h = h[h.zona == res.p["view_filter"]]
    fig = go.Figure()
    if v.get("outline"):
        x, y = _xy(v["outline"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=ROCK_FILL,
                                 line=dict(color="#333", width=2.5), name="Contorno", hoverinfo="skip"))
    for xs, ys in v.get("lines", []):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#888", width=1), showlegend=False,
                                 hoverinfo="skip"))
    _domain_traces(fig, v.get("domain_regions", []), v.get("domain_lines", []))
    _drill_overlay(fig, v.get("drill"))
    if show_openings:
        for name, coords in v.get("openings", []):
            x, y = _xy(coords)
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=res.zone_colors.get(name, "#999"),
                                     width=1, dash="dot"), showlegend=False, hoverinfo="skip"))
    rel = res.relief
    if rel is not None and len(rel) and not res.p.get("view_filter"):
        for _, r in rel.iterrows():
            rr = r.d_mm / 2000
            fig.add_shape(type="circle", x0=r.x - rr, x1=r.x + rr, y0=r.y - rr, y1=r.y + rr,
                          line=dict(color="#222", width=1.5), fillcolor="white")
        fig.add_trace(go.Scatter(x=rel.x, y=rel.y, mode="markers", name="Vacío / alivio",
                                 marker=dict(size=11, color="white", line=dict(color="#222", width=2)),
                                 hovertemplate="Vacío Ø%{customdata:.0f} mm<extra></extra>", customdata=rel.d_mm))
    if seq is not None:
        h = h.merge(seq[["id", "periodo", "t_ms", "predecesor"]], on="id", how="left")
        if show_vectors:
            pos = h.set_index("id")[["x", "y"]]
            for _, r in h.iterrows():
                if r.predecesor and r.predecesor in pos.index:
                    px, py = pos.loc[r.predecesor]
                    fig.add_annotation(x=r.x, y=r.y, ax=px, ay=py, xref="x", yref="y", axref="x", ayref="y",
                                       showarrow=True, arrowhead=2, arrowwidth=1, arrowcolor="rgba(0,0,0,0.35)")
    for z in res.zone_order:
        g = h[h.zona == z]
        if g.empty:
            continue
        if label == "id":
            txt = g.id.astype(str)
        elif label == "periodo" and "periodo" in g:
            txt = g.periodo.astype(int).astype(str)
        elif label == "kg":
            txt = g.kg.round(1).astype(str)
        elif label == "disparo" and "disparo" in g:
            txt = "D" + g.disparo.astype(int).astype(str)
        else:
            txt = None
        cd = np.c_[g.id, g.B.fillna(0), g.kg, g.n_cart, g.L]
        hov = "N° %{customdata[0]} — " + z + "<br>B = %{customdata[1]:.2f} m · L = %{customdata[4]:.2f} m" \
              "<br>%{customdata[2]:.2f} kg (%{customdata[3]} cart.)"
        if "periodo" in g:
            cd = np.c_[cd, g.periodo, g.t_ms]
            hov += "<br>Retardo %{customdata[5]} — %{customdata[6]:.0f} ms"
        fig.add_trace(go.Scatter(x=g.x, y=g.y, mode="markers+text" if txt is not None else "markers", text=txt,
                                 textposition="top center", textfont=dict(size=9), name=f"{z} ({len(g)})",
                                 marker=dict(size=10, color=res.zone_colors.get(z, "#555"),
                                             line=dict(color="#111", width=0.7)),
                                 customdata=cd, hovertemplate=hov + "<extra></extra>"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title=v.get("ylabel", "y (m)"), zeroline=False)
    fig.update_xaxes(title=v.get("xlabel", "x (m)"), zeroline=False)
    ttl = {"face": "Vista frontal del frente", "plan": "Vista en planta de la malla",
           "front": "Vista frontal / sección de la malla"}.get(v.get("kind"), "Malla")
    if res.p.get("view_filter"):
        ttl += " (primera sección del abanico)"
    if res.p.get("tilt_deg"):
        ttl += f" — sección perpendicular al eje (chimenea a {90 - res.p['tilt_deg']:.0f}°)"
    fig.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10), title=ttl,
                      legend=dict(x=1.02, y=1))
    return fig


def _hex_rgba(c, a):
    c = c.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{a})"


def _domain_traces(fig, regs, obs):
    """Cajas (franjas sombreadas) y líneas de sobrerotura estimada (ELOS)."""
    for xs, ys, name, col in regs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=_hex_rgba(col, 0.13),
                                 line=dict(color=col, width=1.5), name=name, hoverinfo="name"))
    for xs, ys, name, col in obs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=2, dash="dash"), name=name,
                                 hoverinfo="name"))


def _drill_overlay(fig, d):
    """Labor de perforación, pivote del equipo, carrusel y trayectoria pivote–boca."""
    if not d:
        return
    for k, dco in enumerate(d.get("drift", []) if isinstance(d.get("drift", [None])[0], list) else [d["drift"]]):
        x, y = _xy(dco)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor="rgba(31,119,180,0.10)",
                                 line=dict(color="#1f77b4", width=2), name="Labor de perforación" if k == 0 else None,
                                 showlegend=k == 0, hoverinfo="skip"))
    for k, oco in enumerate(d.get("others", [])):
        x, y = _xy(oco)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor="rgba(44,160,44,0.10)",
                                 line=dict(color="#2ca02c", width=2), name="Galería del otro nivel" if k == 0 else None,
                                 showlegend=k == 0, hoverinfo="skip"))
    xs, ys = [], []
    for fx, fy in d.get("feed", []):
        xs += list(fx) + [None]
        ys += list(fy) + [None]
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#1f77b4", width=0.8, dash="dot"),
                                 name="Pivote → boca", hoverinfo="skip"))
    for k, cco in enumerate(d.get("carousels", [])):
        x, y = _xy(cco)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#e377c2", width=2, dash="dash"),
                                 name="Carrusel del equipo" if k == 0 else None, showlegend=k == 0, hoverinfo="skip"))
    pv = d.get("pivots", [])
    if pv:
        fig.add_trace(go.Scatter(x=[p[0] for p in pv], y=[p[1] for p in pv], mode="markers", name="Pivote",
                                 marker=dict(size=10, symbol="x", color="#e377c2", line=dict(width=1, color="#7a0f5a")),
                                 hovertemplate="Pivote (%{x:.2f}, %{y:.2f})<extra></extra>"))


def slot_plan(res, height=520):
    """Planta de la chimenea slot y su ensanche (cara libre inicial) con las primeras filas de producción."""
    sp = res.p.get("slot_plan")
    if not sp:
        return None
    fig = go.Figure()
    x0, x1, y0, y1 = sp["box"]
    h = res.holes
    prod = h[(h.grupo >= 0) & (h.grupo <= 1)]
    fig.add_trace(go.Scatter(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines", fill="toself",
                             fillcolor="rgba(214,39,40,0.08)", line=dict(color="#d62728", width=2),
                             name="Cámara slot (de caja a caja)"))
    fig.add_trace(go.Scatter(x=[x1, x1 + max(3.0, 3 * (prod.X0.max() - x1) if len(prod) else 3)],
                             y=[y0, y0], mode="lines", line=dict(color="#333", width=1.5), showlegend=False))
    fig.add_trace(go.Scatter(x=[x1, x1 + max(3.0, 3 * (prod.X0.max() - x1) if len(prod) else 3)],
                             y=[y1, y1], mode="lines", line=dict(color="#333", width=1.5), name="Cajas del tajeo"))
    sh = sp["holes"]
    for z in dict.fromkeys(sh.zona):
        d = sh[sh.zona == z]
        fig.add_trace(go.Scatter(x=d.X0, y=d.Y0, mode="markers", name=z,
                                 marker=dict(size=8, color=res.zone_colors.get(z, "#999"),
                                             line=dict(color="#222", width=0.6))))
    rl = sp["relief"]
    if len(rl):
        fig.add_trace(go.Scatter(x=rl.X0, y=rl.Y0, mode="markers", name="Vacíos (alivio)",
                                 marker=dict(size=13, color="white", line=dict(color="#222", width=2))))
    if len(prod):
        top = prod.groupby("id").first()
        fig.add_trace(go.Scatter(x=top.X0, y=top.Y0, mode="markers", name="Filas 1–2 de producción (boca)",
                                 marker=dict(size=9, symbol="circle-open", color="#1f77b4", line=dict(width=2))))
    fig.add_annotation(x=x1, y=y1, text="cara libre", showarrow=True, ax=40, ay=-25, font=dict(color="#d62728"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Ancho del tajeo y (m)", zeroline=False)
    fig.update_xaxes(title="Largo del tajeo x (m)", zeroline=False)
    fig.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10),
                      title="Planta de la chimenea slot y arranque de la producción", legend=dict(x=1.02, y=1))
    return fig


def section_view(res, height=620):
    """Sección transversal de taladros paralelos con las labores de perforación, pivotes y carrusel."""
    sv = res.p.get("section_view")
    if not sv:
        return None
    fig = go.Figure()
    x, y = _xy(sv["stope"])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=ROCK_FILL, line=dict(color="#333", width=2),
                             name="Tajeo", hoverinfo="skip"))
    if res.p.get("domains"):
        from .domains import domain_shapes
        _domain_traces(fig, *domain_shapes(res.p["domains"], band=max(1.0, 0.12 * float(np.ptp(np.asarray(sv["stope"])[:, 0])))))
    _drill_overlay(fig, dict(drift=sv["drifts"], carousels=sv["carousels"], others=sv.get("others", [])))
    for ok in (True, False):
        xs, ys = [], []
        for hx, hy, a, _ in sv["holes"]:
            if a == ok:
                xs += list(hx) + [None]
                ys += list(hy) + [None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#555" if ok else "#d62728", width=1.2,
                                                                         dash=None if ok else "dash"),
                                     name="Taladro" if ok else "Fuera del alcance del equipo", hoverinfo="skip"))
    xs, ys = [], []
    for cx, cy in sv["charges"]:
        xs += list(cx) + [None]
        ys += list(cy) + [None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#ff7f0e", width=5), name="Carga",
                             hoverinfo="skip"))
    pv = sv["pivots"]
    fig.add_trace(go.Scatter(x=[p[0] for p in pv], y=[p[1] for p in pv], mode="markers", name="Pivote (por taladro)",
                             marker=dict(size=8, symbol="x", color=["#e377c2" if p[2] else "#d62728" for p in pv]),
                             hovertemplate="Pivote (%{x:.2f}, %{y:.2f})<extra></extra>"))
    lab = [f"{h[3]}" for h in sv["holes"]]
    fig.add_trace(go.Scatter(x=[h[0][0] for h in sv["holes"]], y=[h[1][0] for h in sv["holes"]], mode="markers+text",
                             text=lab, textposition="top center", textfont=dict(size=9), marker=dict(size=6, color="#111"),
                             name="Boca", hoverinfo="skip"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Altura z (m)", zeroline=False)
    fig.update_xaxes(title="Ancho / potencia y (m)", zeroline=False)
    fig.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10),
                      title="Sección transversal: labor de perforación, pivote y carrusel (primera fila)",
                      legend=dict(x=1.02, y=1))
    return fig


# ----------------------------------------------------------------------------
def _poly_mesh(coords, plane, c, color, opacity, name):
    pts = np.asarray(coords)[:-1]
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    a = np.r_[cx, pts[:, 0]]
    b = np.r_[cy, pts[:, 1]]
    k = np.full_like(a, c)
    n = len(pts)
    i, j, kk = np.zeros(n, int), np.arange(1, n + 1), np.r_[np.arange(2, n + 1), 1]
    X, Y, Z = (a, k, b) if plane == "xz" else (a, b, k)
    return go.Mesh3d(x=X, y=Y, z=Z, i=i, j=j, k=kk, color=color, opacity=opacity, name=name, hoverinfo="skip",
                     showlegend=True, flatshading=True)


def _prism(coords, plane, c0, c1, opacity, name, color="#8a8a8a"):
    pts = np.asarray(coords)
    n = len(pts)
    a = np.r_[pts[:, 0], pts[:, 0]]
    b = np.r_[pts[:, 1], pts[:, 1]]
    k = np.r_[np.full(n, c0), np.full(n, c1)]
    I, J, K = [], [], []
    for t in range(n - 1):
        I += [t, t + 1]
        J += [t + 1, n + t + 1]
        K += [n + t, n + t]
    X, Y, Z = (a, k, b) if plane == "xz" else ((k, a, b) if plane == "yz" else (a, b, k))
    return go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, color=color, opacity=opacity, name=name, hoverinfo="skip",
                     showlegend=True)


def _ring(coords, plane, c, name, dash=None, color="#444"):
    a, b = _xy(coords)
    k = [c] * len(a)
    X, Y, Z = (a, k, b) if plane == "xz" else ((k, a, b) if plane == "yz" else (a, b, k))
    return go.Scatter3d(x=X, y=Y, z=Z, mode="lines", name=name, line=dict(color=color, width=4, dash=dash),
                        hoverinfo="skip")


def _tilt_fig(fig, tilt):
    from .common import tilt_xyz
    for tr in fig.data:
        if isinstance(tr, (go.Scatter3d, go.Mesh3d)) and tr.x is not None and len(tr.x):
            xs = np.array([v if v is not None else np.nan for v in tr.x], dtype=float)
            ys = np.array([v if v is not None else np.nan for v in tr.y], dtype=float)
            zs = np.array([v if v is not None else np.nan for v in tr.z], dtype=float)
            _, y2, z2 = tilt_xyz(xs, ys, zs, tilt)
            tr.y = [None if np.isnan(v) else float(v) for v in y2]
            tr.z = [None if np.isnan(v) else float(v) for v in z2]


def _equal_scene(pts, eye):
    """Escena 3D con la MISMA escala en X, Y y Z (cubo de lado igual al mayor rango): el diseño se ve en sus
    proporciones reales."""
    scene = dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)", aspectmode="cube",
                 camera=dict(eye=eye, up=dict(x=0, y=0, z=1)))
    if not pts:
        scene["aspectmode"] = "data"
        return scene
    A = np.vstack(pts)
    lo, hi = np.nanmin(A, axis=0), np.nanmax(A, axis=0)
    c = (lo + hi) / 2
    half = max(float(np.nanmax(hi - lo)) / 2 * 1.04, 0.5)
    for ax, k in zip(("xaxis", "yaxis", "zaxis"), range(3)):
        scene[ax] = dict(range=[c[k] - half, c[k] + half], title=f"{'XYZ'[k]} (m)")
    return scene


def _box(x0, x1, y0, y1, z0, z1, name, color="#555"):
    P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    xs, ys, zs = [], [], []
    for a, b in E:
        xs += [P[a][0], P[b][0], None]
        ys += [P[a][1], P[b][1], None]
        zs += [P[a][2], P[b][2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=3), name=name, hoverinfo="skip")


DRIFT_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]


def _loft(a, b, nombre, color, op, cara=True):
    """Cuerpo entre dos contornos cerrados con los mismos puntos: tajeos que se apartan de la galería o con contactos inclinados."""
    A, B = np.asarray(a, float)[:-1], np.asarray(b, float)[:-1]
    n = len(A)
    V = np.vstack([A, B])
    T = [t for i in range(n) for j in [(i + 1) % n] for t in ((i, j, n + j), (i, n + j, n + i))] + [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    I = np.array(T)
    L = [[], [], []]
    for i in range(n):
        for p, q in ((A[i], A[(i + 1) % n]), (B[i], B[(i + 1) % n]), (A[i], B[i])):
            for k in range(3):
                L[k] += [p[k], q[k], None]
    o = [go.Scatter3d(x=L[0], y=L[1], z=L[2], mode="lines", line=dict(color=color, width=3), name=nombre, hoverinfo="skip")]
    if cara:
        o.insert(0, go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=I[:, 0], j=I[:, 1], k=I[:, 2], color=color, opacity=op, name=nombre, hoverinfo="skip"))
    return o


COL_TRAZO = dict(paralelo="#2a8a57", abanico="#c8553d")


def anillo(res, i=0, height=560):
    """Sección de un anillo de taladros largos: veta, galerías, taladros por tipo y equipo."""
    a = res.p["anillos"][i]
    f = go.Figure()
    x, y = _xy(a["seccion"])
    f.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=ROCK_FILL, line=dict(color="#333", width=2), name=res.p.get("nom_seccion", "Veta / tajeo"), hoverinfo="skip"))
    for k, g in enumerate(res.p["galerias"]):
        x, y = _xy(g)
        f.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor="rgba(31,119,180,0.12)", line=dict(color="#1f77b4", width=2), name="Galerías", showlegend=k == 0, hoverinfo="skip"))
    for t, col in COL_TRAZO.items():
        q = [h for h in a["taladros"] if h[2] == t]
        if q:
            f.add_trace(go.Scatter(x=[v for h in q for v in (h[0][0], h[1][0], None)], y=[v for h in q for v in (h[0][1], h[1][1], None)], mode="lines+markers", marker=dict(size=4), line=dict(color=col, width=2),
                                   name=f"{'Paralelos' if t == 'paralelo' else 'En abanico'} ({len(q)})", hoverinfo="skip"))
    p = sorted({(round(float(h[3][0]), 2), round(float(h[3][1]), 2)) for h in a["taladros"]})
    f.add_trace(go.Scatter(x=[q[0] for q in p], y=[q[1] for q in p], mode="markers", marker=dict(symbol="x", size=9, color="#7a3fa0"), name="Pivote del equipo", hoverinfo="skip"))
    f.update_yaxes(scaleanchor="x", scaleratio=1, title="Altura z (m)", zeroline=False)
    f.update_xaxes(title="Ancho y (m)", zeroline=False)
    f.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.12))
    return f


def corte_banco(res, height=430):
    """Corte a lo largo de la cámara: banco, galería piloto, cámara ya abierta y taladros de una hilera."""
    sc = res.scene3d
    b = sc.get("banco")
    if not b:
        return None
    H, h, x0, x1 = b["Hb"], b["h"], b["x0"], b["x1"]
    f = go.Figure()
    def z(x, y, n, c, l):
        f.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=c, line=dict(color=l, width=1.5), name=n, hoverinfo="skip"))
    z([0, x1, x1, 0, 0], [0, 0, H, H, 0], "Banco por volar", ROCK_FILL, "#333")
    z([0, x1, x1, 0, 0], [H, H, H + h, H + h, H], "Galería piloto", "rgba(31,119,180,0.15)", "#1f77b4")
    z([x0, 0, 0, x0, x0], [0, 0, H + h, H + h, 0], "Cámara ya banqueada", "rgba(44,160,44,0.12)", "#2ca02c")
    q = res.holes
    if b["vert"]:
        y = q.Y0.iloc[(q.Y0 - 0).abs().argmin()]
        q = q[(q.Y0 - y).abs() < 0.05]
    else:
        q = q.loc[q.groupby(q.Z0.round(2)).Y0.apply(lambda v: v.abs().idxmin())]
    t, c = ([], []), ([], [])
    for r in q.itertuples():
        for (a, s0, s1) in [(t, 0, r.L), *((c, u, v) for u, v, _ in r.cargas)]:
            a[0].extend([r.X0 + r.ux * s0, r.X0 + r.ux * s1, None])
            a[1].extend([r.Z0 + r.uz * s0, r.Z0 + r.uz * s1, None])
    f.add_trace(go.Scatter(x=t[0], y=t[1], mode="lines", line=dict(color="#555", width=1.5), name="Taladros", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=c[0], y=c[1], mode="lines", line=dict(color="#ff7f0e", width=5), name="Carga", hoverinfo="skip"))
    p = [(x0 * .5, H * .12, "Se limpia y se ventila por aquí"), (x1 * .8, H + h * .5, "Aquí trabaja el equipo de perforación")] if b["vert"] else [(x0 * .5, H * .5, "Aquí trabaja el jumbo"), (x1 * .8, H + h * .5, "Cara libre")]
    for x, y, n in p:
        f.add_annotation(x=x, y=y, text=n, showarrow=False, font=dict(size=12, color="#333"))
    f.update_yaxes(scaleanchor="x", scaleratio=1, title="Altura (m)", zeroline=False)
    f.update_xaxes(title="Avance del banco (m)", zeroline=False)
    f.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2))
    return f


def stope_traces(sc, show_shell=True):
    """Tajeo (prisma de su sección real, inclinada si corresponde), chimenea slot y galerías de cada nivel,
    todo en la misma escala."""
    out = []
    if "box" not in sc:
        return out
    bx = sc["box"]
    if sc.get("lofts"):
        for a, b, nm, col, op in sc["lofts"]:
            out += _loft(a, b, nm, col, op, show_shell or nm != "Tajeo")
    elif sc.get("stope_sec"):
        sec = sc["stope_sec"]
        if show_shell:
            out.append(_prism(sec, "yz", bx[0], bx[1], 0.05, "Tajeo", "#8a8a8a"))
        out.append(_ring(sec, "yz", bx[0], "Contorno del tajeo", None, "#555"))
        out.append(_ring(sec, "yz", bx[1], "Contorno del tajeo (fin)", None, "#555"))
    else:
        out.append(_box(*bx, "Bloque / tajeo"))
    if sc.get("lofts"):
        pass
    elif sc.get("slot_sec") and sc.get("slot_box"):
        x0, x1 = sc["slot_box"][0], sc["slot_box"][1]
        out.append(_prism(sc["slot_sec"], "yz", x0, x1, 0.16, "Chimenea / cámara slot (cara libre)", "#d62728"))
        out.append(_ring(sc["slot_sec"], "yz", x0, "Slot (contorno)", None, "#d62728"))
    elif sc.get("slot_box"):
        out.append(_box(*sc["slot_box"], "Chimenea / cámara slot (cara libre)", "#d62728"))
    elif sc.get("slot"):
        x0, x1, y0, y1, z0, z1 = bx
        out.append(_box(x0 - 2.0, x0, y0, y1, z0, z1, "Corte lateral (cara libre)", "#d62728"))
    for x0, x1, y0, y1, z0, z1, nm in sc.get("camaras", []):
        r = [(y0, z0), (y1, z0), (y1, z1), (y0, z1), (y0, z0)]
        out += [_prism(r, "yz", x0, x1, 0.10, nm, "#2ca02c"), _ring(r, "yz", x1, nm + " (cara del banco)", None, "#2ca02c")]
    for i, (x0, x1, y0, y1, z0, z1) in enumerate(sc.get("pilares", [])):
        q = _prism([(y0, z0), (y1, z0), (y1, z1), (y0, z1), (y0, z0)], "yz", x0, x1, 0.28, "Pilares", "#a67c45")
        q.update(legendgroup="pil", showlegend=i == 0)
        out.append(q)
    for kd, t in enumerate(sc.get("drifts3d", [])):
        dco, x0, x1 = t[0], t[1], t[2]
        nm = t[3] if len(t) > 3 else "Labor de perforación"
        col = DRIFT_COLORS[kd % len(DRIFT_COLORS)]
        out.append(_prism(dco, "yz", x0, x1, 0.20, nm, col))
        out.append(_ring(dco, "yz", x0, nm + " (sección)", None, col))
    return out


def view_3d(res, system, primer="Fondo", show_shell=True, show_init=True, show_stem=True, zones=None, seq=None,
            height=760, max_holes=900):
    h = res.holes if not zones else res.holes[res.holes.zona.isin(zones)]
    if len(h) > max_holes:
        h = h.iloc[:max_holes]
    sc = res.scene3d
    fig = go.Figure()
    kind = sc.get("kind")
    if kind == "tunnel":
        fig.add_trace(_poly_mesh(sc["outline"], "xz", 0.0, "#c9b79c", 0.35, "Frente"))
        fig.add_trace(_ring(sc["outline"], "xz", 0.0, "Contorno del frente"))
        fig.add_trace(_ring(sc["outline"], "xz", sc["advance"], f"Avance esperado ({sc['advance']:.2f} m)", "dash",
                            "#1f77b4"))
        if show_shell:
            fig.add_trace(_prism(sc["outline"], "xz", -2.0, 0.0, 0.07, "Labor excavada"))
        for i, vc in enumerate(sc.get("vein", [])):
            fig.add_trace(_poly_mesh(vc, "xz", 0.0, "#d4a017", 0.55, "Veta en el frente" if i == 0 else f"Veta ({i + 1})"))
            fig.add_trace(_prism(vc, "xz", -2.0, sc["advance"], 0.18, "Veta (mineral)", color="#d4a017"))
        eye = dict(x=-1.25, y=-2.1, z=0.75)
    elif kind == "vertical":
        up = sc["up"]
        if sc.get("length"):
            Lr = sc["length"]
            fig.add_trace(_ring(sc["outline"], "xy", 0.0, "Nivel inferior (cara libre)"))
            fig.add_trace(_ring(sc["outline"], "xy", Lr, "Nivel superior (perforación)"))
            if show_shell:
                fig.add_trace(_prism(sc["outline"], "xy", 0.0, Lr, 0.06, "Contorno de la chimenea"))
        else:
            fig.add_trace(_poly_mesh(sc["outline"], "xy", 0.0, "#c9b79c", 0.35, "Frente"))
            fig.add_trace(_ring(sc["outline"], "xy", 0.0, "Contorno del frente"))
            adv = sc["advance"] if up else -sc["advance"]
            fig.add_trace(_ring(sc["outline"], "xy", adv, f"Avance esperado ({abs(adv):.2f} m)", "dash", "#1f77b4"))
            if show_shell:
                fig.add_trace(_prism(sc["outline"], "xy", -2.0 if up else 0.0, 0.0 if up else 2.0, 0.07,
                                     "Labor excavada"))
        eye = dict(x=1.6, y=-1.6, z=0.9 if up else 1.4)
    else:
        for tr in stope_traces(sc, show_shell):
            fig.add_trace(tr)
        eye = dict(x=1.7, y=-2.0, z=1.1)

    def pt(r, s):
        return np.array([r.X0 + r.ux * s, r.Y0 + r.uy * s, r.Z0 + r.uz * s])

    stem, fuse, prim, coll = [], [], [], []
    charge = {z: [] for z in res.zone_order}
    for _, r in h.iterrows():
        for s0, s1 in (r.tacos or []):
            stem += [pt(r, s0), pt(r, s1), [None] * 3]
        for s0, s1, qq in r.cargas:
            charge.setdefault(r.zona, [])
            charge[r.zona] += [pt(r, s0), pt(r, s1), [None] * 3]
        if r.cargas:
            ends = [s1 for _, s1, _ in r.cargas]
            starts = [s0 for s0, _, _ in r.cargas]
            sp = max(ends) - 0.12 if primer == "Fondo" else min(starts) + 0.12
            p = pt(r, sp)
            prim += [pt(r, v - 0.12) for v in ends] if res.p.get("cargas_taladro") else [p]
            off = np.array([0.03, 0.0, 0.03]) if abs(r.uy) > 0.5 else np.array([0.03, 0.03, 0.0])
            c0 = pt(r, 0)
            tail = 0.35
            if "mecha_m" in h.columns and not pd.isna(r.get("mecha_m", np.nan)):
                tail = max(0.2, float(r.mecha_m) - sp)
            fuse += [p + off, c0 + off, c0 + off - np.array([r.ux, r.uy, r.uz]) * tail, [None] * 3]
        coll.append(pt(r, 0))
    for z, seg in charge.items():
        if seg:
            a = np.array(seg, dtype=object)
            fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines",
                                       line=dict(color=res.zone_colors.get(z, "#555"), width=8), name=f"Carga — {z}",
                                       hoverinfo="skip"))
    if show_stem and stem:
        a = np.array(stem, dtype=object)
        fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", line=dict(color=STEM, width=8),
                                   name="Taco / retacado", hoverinfo="skip"))
    if show_init and fuse:
        a = np.array(fuse, dtype=object)
        lbl = "Carmex (mecha de seguridad)" if system.startswith("Carmex") else (
            "Cable del detonador electrónico" if system.startswith("Elec") else "Tubo de choque (no eléctrico)")
        fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", line=dict(color=FUSE, width=3),
                                   name=lbl, hoverinfo="skip"))
        pr = np.array(prim)
        fig.add_trace(go.Scatter3d(x=pr[:, 0], y=pr[:, 1], z=pr[:, 2], mode="markers",
                                   marker=dict(size=4, color=PRIMER, symbol="diamond"),
                                   name=f"Cebo + detonador ({primer.lower()})", hoverinfo="skip"))
    if coll:
        co = np.array(coll)
        hs = h.merge(seq[["id", "periodo", "t_ms"]], on="id", how="left") if seq is not None else h
        txt = [f"N° {r.id} — {r.zona}<br>L = {r.L:.2f} m · {r.kg:.2f} kg"
               + (f"<br>Retardo {int(r.periodo)} — {r.t_ms:.0f} ms" if "periodo" in hs and r.periodo == r.periodo else "")
               for _, r in hs.iterrows()]
        fig.add_trace(go.Scatter3d(x=co[:, 0], y=co[:, 1], z=co[:, 2], mode="markers", marker=dict(size=2.5, color="#111"),
                                   name="Boca de taladro", text=txt, hovertemplate="%{text}<extra></extra>"))
    rel = res.relief
    if rel is not None and len(rel):
        xs, ys, zs = [], [], []
        for _, r in rel.iterrows():
            xs += [r.X0, r.X0 + r.ux * r.L, None]
            ys += [r.Y0, r.Y0 + r.uy * r.L, None]
            zs += [r.Z0, r.Z0 + r.uz * r.L, None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#555", width=12),
                                   name="Vacío / alivio", hoverinfo="skip"))
    if sc.get("tilt"):     # chimenea inclinada: se gira toda la escena alrededor del eje x
        _tilt_fig(fig, sc["tilt"])
        eye = dict(x=2.0, y=0.2, z=0.6)
    # proporciones: escenas muy alargadas (chimeneas, tajeos) se comprimen para que se vean completas
    pts = []
    for tr in fig.data:
        if hasattr(tr, "x") and tr.x is not None and len(tr.x):
            pts.append(np.c_[[v if v is not None else np.nan for v in tr.x],
                             [v if v is not None else np.nan for v in tr.y],
                             [v if v is not None else np.nan for v in tr.z]].astype(float))
    scene = _equal_scene(pts, eye)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=40, b=0),
                      title="Vista 3D: taladros, retacado, carga e iniciación", scene=scene,
                      legend=dict(orientation="h", x=0, y=-0.02, yanchor="top", font=dict(size=11)))
    if len(res.holes) > len(h) and not zones:
        fig.add_annotation(text=f"Se muestran {len(h)} de {len(res.holes)} taladros", x=0.5, y=1.0, xref="paper",
                           yref="paper", showarrow=False)
    return fig


def hole_profiles(res, primer="Fondo"):
    h = res.holes
    zones = [z for z in res.zone_order if z in set(h.zona)]
    fig = go.Figure()
    Lmax = float(h.L.max())
    for k, z in enumerate(zones):
        r = h[h.zona == z].iloc[0]
        y = -k
        fig.add_shape(type="rect", x0=0, x1=r.L, y0=y - 0.18, y1=y + 0.18, line=dict(color="#333"),
                      fillcolor="#f4f4f4", layer="below")
        for s0, s1 in (r.tacos or []):
            fig.add_shape(type="rect", x0=s0, x1=s1, y0=y - 0.14, y1=y + 0.14, line=dict(width=0), fillcolor=STEM,
                          layer="below")
        qmax = max(qq for _, _, qq in r.cargas) if r.cargas else 1
        esp = r.get("espaciadores") if "espaciadores" in h else None
        esp = esp if isinstance(esp, list) else []
        for s0, s1 in esp:
            fig.add_shape(type="rect", x0=s0, x1=s1, y0=y - 0.07, y1=y + 0.07, line=dict(width=0.5, color="#9a8a5a"),
                          fillcolor=SPACER, layer="below")
        cm = r.get("cordon_m") if "cordon_m" in h else 0
        if cm == cm and cm:
            fig.add_shape(type="line", x0=-0.3, x1=r.L - 0.02, y0=y - 0.155, y1=y - 0.155,
                          line=dict(color=CORD, width=2, dash="dot"))
        for s0, s1, qq in r.cargas:
            fig.add_shape(type="rect", x0=s0, x1=s1, y0=y - 0.12, y1=y + 0.12, line=dict(width=0.5, color="#fff"),
                          fillcolor=res.zone_colors.get(z, "#555"), opacity=0.45 + 0.55 * qq / qmax, layer="below")
        if r.cargas:
            ends = [s1 for _, s1, _ in r.cargas]
            starts = [s0 for s0, _, _ in r.cargas]
            px = max(ends) - 0.15 if primer == "Fondo" else min(starts) + 0.15
            fig.add_trace(go.Scatter(x=[px], y=[y], mode="markers", showlegend=(k == 0), name="Cebo + detonador",
                                     marker=dict(symbol="diamond", size=10, color=PRIMER, line=dict(color="#000", width=1))))
            fig.add_trace(go.Scatter(x=[px, -0.03 * Lmax - 0.2], y=[y + 0.05, y + 0.05], mode="lines",
                                     line=dict(color=FUSE, width=3), showlegend=(k == 0), name="Línea de iniciación"))
        qtxt = " / ".join(f"{qq:.2f}" for _, _, qq in r.cargas)
        fig.add_annotation(x=-0.05 * Lmax - 0.3, y=y, text=f"<b>{z}</b>", xanchor="right", showarrow=False,
                           font=dict(size=11))
        fig.add_annotation(x=r.L + 0.02 * Lmax + 0.05, y=y, xanchor="left", showarrow=False, font=dict(size=10),
                           text=f"{r.kg:.2f} kg · q = {qtxt} kg/m")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="square", size=12, color=STEM),
                             name="Taco / retacado"))
    if "espaciadores" in h:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Espaciador (caña / tubo)",
                                 marker=dict(symbol="square", size=12, color=SPACER)))
    if "cordon_m" in h and h.cordon_m.fillna(0).sum() > 0:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Cordón detonante",
                                 line=dict(color=CORD, width=2, dash="dot")))
    fig.update_xaxes(range=[-0.45 * Lmax - 1.5, Lmax * 1.45 + 1.0], title="Distancia desde la boca (m)",
                     zeroline=False)
    fig.update_yaxes(visible=False, range=[-len(zones) + 0.4, 0.6])
    fig.update_layout(height=70 * len(zones) + 170, margin=dict(l=10, r=10, t=40, b=60), plot_bgcolor="white",
                      title="Columna de carga por zona (boca → fondo; el color más intenso es la carga de fondo)",
                      legend=dict(orientation="h", y=-0.15, x=0.25))
    return fig


def sequence_animation(res, seq, height=680):
    per = sorted(seq.periodo.unique())
    v = res.view2d
    base = []
    if v.get("outline"):
        x, y = _xy(v["outline"])
        base.append(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=ROCK_FILL,
                               line=dict(color="#333", width=2.5), showlegend=False, hoverinfo="skip"))
    rel = res.relief
    if rel is not None and len(rel):
        base.append(go.Scatter(x=rel.x, y=rel.y, mode="markers", showlegend=False, hoverinfo="skip",
                               marker=dict(size=11, color="white", line=dict(color="#222", width=2))))
    s = seq if not res.p.get("view_filter") else seq[seq.zona == res.p["view_filter"]]
    if s.empty:
        s = seq

    def state(p):
        f, nw, w = s.periodo < p, s.periodo == p, s.periodo > p
        return [go.Scatter(x=s.x[w], y=s.y[w], mode="markers+text", text=s.periodo[w].astype(str),
                           textposition="top center", marker=dict(size=10, color="#d9d9d9",
                                                                  line=dict(color="#777", width=1)),
                           name="Por salir", hoverinfo="skip"),
                go.Scatter(x=s.x[f], y=s.y[f], mode="markers", marker=dict(size=12, color="#444", symbol="x"),
                           name="Detonado", hoverinfo="skip"),
                go.Scatter(x=s.x[nw], y=s.y[nw], mode="markers+text", text=s.periodo[nw].astype(str),
                           textposition="top center", marker=dict(size=17, color="#ff4b00",
                                                                  line=dict(color="#000", width=1)),
                           name="Detona ahora", hoverinfo="skip")]

    tms = seq.groupby("periodo").t_ms.min()
    fig = go.Figure(data=base + state(per[0]),
                    frames=[go.Frame(data=base + state(p), name=str(p),
                                     layout=go.Layout(title=f"Retardo {p} — t = {tms[p]:.0f} ms")) for p in per])
    fig.update_layout(height=height, plot_bgcolor="white", margin=dict(l=10, r=10, t=50, b=10),
                      title=f"Retardo {per[0]}",
                      updatemenus=[dict(type="buttons", x=0.0, y=-0.07, direction="left", buttons=[
                          dict(label="▶ Reproducir", method="animate",
                               args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True)]),
                          dict(label="⏸ Pausa", method="animate",
                               args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
                      sliders=[dict(active=0, y=-0.02, currentvalue=dict(prefix="Retardo "),
                                    steps=[dict(method="animate", label=str(p),
                                                args=[[str(p)], dict(mode="immediate",
                                                                     frame=dict(duration=0, redraw=True))])
                                           for p in per])])
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def charge_per_delay(seq, qmax):
    g = seq.groupby("periodo").agg(kg=("kg", "sum"), n=("id", "count")).reset_index()
    fig = go.Figure(go.Bar(x=g.periodo, y=g.kg, text=g.n.astype(str) + " tal.", textposition="outside",
                           marker_color="#1f77b4", hovertemplate="Retardo %{x}<br>%{y:.1f} kg<extra></extra>"))
    fig.add_hline(y=qmax, line=dict(color="#d62728", dash="dash"), annotation_text=f"Q máx = {qmax:.1f} kg")
    fig.update_layout(height=340, xaxis_title="N° de retardo", yaxis_title="kg por retardo", plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig
