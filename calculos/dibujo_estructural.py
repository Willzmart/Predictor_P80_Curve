"""Figuras Plotly: estereograma (tipo Dips)."""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

from .estructural import circulo_mayor, densidad, polo, proyectar

COLORES_FAM = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2"]


def estereograma(dips, dipdirs, etiquetas=None, familias=None, rumbo_labor=None, red="equiarea",
                 contornos=True, ver_polos=True, titulo="Estereograma (hemisferio inferior)"):
    fig = go.Figure()
    if contornos and len(dips) >= 3:
        P = np.array([polo(d, a) for d, a in zip(dips, dipdirs)])
        xs, ys, Z = densidad(P, red)
        fig.add_trace(go.Contour(x=xs, y=ys, z=Z, colorscale="YlOrRd", opacity=0.75, showscale=True,
                                 contours=dict(start=10, end=100, size=10), line_width=0.5,
                                 colorbar=dict(title="% máx.", len=0.6, thickness=12),
                                 hoverinfo="skip", name="Densidad"))
    t = np.linspace(0, 2 * math.pi, 181)
    fig.add_trace(go.Scatter(x=np.sin(t), y=np.cos(t), mode="lines", line=dict(color="#222", width=1.5),
                             hoverinfo="skip", showlegend=False))
    for az, lab in [(0, "N"), (90, "E"), (180, "S"), (270, "W")]:
        a = math.radians(az)
        fig.add_annotation(x=1.09 * math.sin(a), y=1.09 * math.cos(a), text=lab, showarrow=False, font=dict(size=13))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="cross-thin", size=10,
                             line=dict(color="#555", width=1)), hoverinfo="skip", showlegend=False))

    if ver_polos and len(dips):
        pts = [proyectar(polo(d, a), red) for d, a in zip(dips, dipdirs)]
        et = etiquetas if etiquetas is not None else [None] * len(pts)
        grupos = sorted(set(et), key=lambda x: (x is None, x))
        for g in grupos:
            idx = [i for i, e in enumerate(et) if e == g]
            color = "#444" if g is None else COLORES_FAM[g % len(COLORES_FAM)]
            fig.add_trace(go.Scatter(
                x=[pts[i][0] for i in idx], y=[pts[i][1] for i in idx], mode="markers",
                marker=dict(size=6, color=color, line=dict(color="white", width=0.5)),
                name="Polos" if g is None else f"Polos F{g + 1}",
                text=[f"{dips[i]:.0f}/{dipdirs[i]:03.0f}" for i in idx],
                hovertemplate="Buz./Dir. %{text}<extra></extra>"))

    for i, f in enumerate(familias or []):
        x, y = circulo_mayor(f.dip, f.dipdir, red=red)
        color = COLORES_FAM[i % len(COLORES_FAM)]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=2.5),
                                 name=f"{f.nombre}: {f.dip:.0f}/{f.dipdir:03.0f}", hoverinfo="name"))
        px, py = proyectar(polo(f.dip, f.dipdir), red)
        fig.add_trace(go.Scatter(x=[px], y=[py], mode="markers+text", text=[f.nombre], textposition="top right",
                                 marker=dict(symbol="square", size=11, color=color, line=dict(color="black", width=1)),
                                 showlegend=False, hoverinfo="skip"))

    if rumbo_labor is not None:
        a = math.radians(rumbo_labor)
        fig.add_trace(go.Scatter(x=[-math.sin(a), math.sin(a)], y=[-math.cos(a), math.cos(a)], mode="lines",
                                 line=dict(color="black", width=3, dash="dash"), name=f"Eje de la labor ({rumbo_labor:03.0f}°)"))
        fig.add_annotation(x=math.sin(a) * 0.95, y=math.cos(a) * 0.95, ax=-math.sin(a) * 0.55, ay=-math.cos(a) * 0.55,
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2,
                           text="")

    fig.update_xaxes(range=[-1.18, 1.18], visible=False)
    fig.update_yaxes(range=[-1.18, 1.18], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(title=titulo + (" · equiárea (Schmidt)" if red == "equiarea" else " · equiángulo (Wulff)"),
                      plot_bgcolor="white", height=560, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.02, font=dict(size=11)))
    return fig
