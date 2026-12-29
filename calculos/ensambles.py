"""Uniones de poste y sombrero: medidas para el corte y revisión de la sección que queda.

Las proporciones salen de dos manuales de enmaderadores; los esfuerzos se calculan con esas medidas:
  · corte en el sombrero rebajado: V / (0.75·An) · (D / dn)², la regla de la NDS para vigas entalladas en el apoyo;
  · aplastamiento: V / área de contacto en planta;
  · tope: empuje del hastial en la cabeza del poste contra el resalte del sombrero.
Con An = A y dn = D el corte es el del libro, que no descuenta el rebaje.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

FUENTES = {
    "MARSA": "Baca Huamán (2007), Manual de capacitación para enmaderadores, Minera Aurífera Retamas",
    "INGEMMET": "INGEMMET, SOFREMINES y OIT (1980), Formación de mineros, tomo II: Enmaderadores, 2.ª ed.",
}
MARSA, SIMPLE, CHAFLAN, DOBLE, BOCA = TIPOS = [
    "Destaje y espiga (MARSA)", "Entalladura simple (INGEMMET)", "Entalladura simple con chaflán (INGEMMET)",
    "Entalladura doble (INGEMMET)", "Boca de lobo (INGEMMET)"]
USO = {MARSA: "Destaje usual en galerías. Deja lugar al tirante", SIMPLE: "Presión lateral mediana",
       CHAFLAN: "Presión fuerte de corona y de paredes", DOBLE: "Fuerte presión vertical y lateral",
       BOCA: "Sin presión lateral; también para reforzar cuadros fatigados"}
ROCE = 0.30   # madera con madera: criterio propio


def perfil(tipo, D):
    """Rebaje del sombrero visto de costado: [(x, profundidad)] desde el borde exterior del poste, en la unidad de D."""
    return {MARSA: [(0, 2 * D / 9), (2 * D / 3, 2 * D / 9), (2 * D / 3, 0), (D, 0)],      # Ø 9": 2" de alto, 6" de largo, 7" de ancho
            SIMPLE: [(0, 0), (.8 * D, .2 * D), (D, 0)],                                    # caras de 4/5 y 1/5 de D
            CHAFLAN: [(0, D / 4), (.75 * D, D / 4), (D, 0)],                               # 3/4 de D y chaflán a 45°
            DOBLE: [(0, D / 3), (2 * D / 3, D / 4), (.72 * D, 0), (D, 0)],                 # 2/3 de D; muesca del poste a D/4
            BOCA: [(0, 0), (D, 0)]}[tipo]


def _segmento(D, t):
    """Área del segmento circular de altura t."""
    r = D / 2
    return r * r * math.acos(1 - t / r) - (r - t) * math.sqrt(max(2 * r * t - t * t, 0))


def geometria(tipo, D):
    """(profundidad en la cara interior, área neta, área de apoyo en planta, área del tope)."""
    A = math.pi * D * D / 4
    if tipo == BOCA:
        return 0.0, A, A, 0.0
    P = perfil(tipo, D)
    t = {MARSA: 2 * D / 9, SIMPLE: .2 * D, CHAFLAN: D / 4, DOBLE: D / 4}[tipo]
    x = (np.arange(400) + .5) / 400 * D
    prof = np.interp(x, [p[0] + 1e-9 * i for i, p in enumerate(P)], [p[1] for p in P])
    w = np.minimum(2 * np.sqrt(np.maximum(prof * (D - prof), 0)), 2 * np.sqrt(x * (D - x)))
    if tipo == MARSA:
        w = np.minimum(w, 7 * D / 9)
    return t, A - _segmento(D, t), float(w.sum() * D / 400), _segmento(D, t)


@dataclass
class Ensamble:
    tipo: str
    prof: float         # cm, rebaje del sombrero en la cara interior del poste
    neta: float         # cm², sombrero que queda
    apoyo: float        # cm², contacto en planta
    tau: float          # kg/cm²
    uso_corte: float
    perp: float         # kg/cm², sombrero sobre poste
    empuje: float       # kg, lo que debe aguantar el tope
    tope: float         # kg/cm², empuje sobre el resalte (infinito si no hay resalte)


def revisar(tipo, d_cm, v, tau_adm=30.0, empuje=0.0, abre=0.0):
    """v: reacción del poste (kg). empuje: del hastial en la cabeza del poste. abre: lo que un poste inclinado empuja hacia afuera."""
    t, An, Ap, At = geometria(tipo, d_cm)
    tau = v / (.75 * An) * (d_cm / (d_cm - t)) ** 2
    e = max(empuje - abre - ROCE * v, 0.0)
    return Ensamble(tipo, t, An, Ap, tau, tau / tau_adm, v / Ap, e, e / At if At else math.inf if e > 0 else 0.0)


def medidas(tipo, D):
    """Medidas para marcar la madera (cm)."""
    f = lambda x: f"{x:.1f} cm"
    if tipo == BOCA:
        return [("Sombrero", "No se rebaja"), ("Poste", "Boca redondeada en el extremo grueso, poco profunda, que abrace todo el sombrero"),
                ("Bordes de la boca", "Sin filo: un bisel corta el sombrero")]
    if tipo == MARSA:
        return [("Rebaje bajo el sombrero", f(2 * D / 9)), ("Largo de la espiga", f(2 * D / 3)), ("Ancho de la espiga", f(7 * D / 9)),
                ("Rebaje lateral para el tirante", f(D / 6)), ("Espiga del poste", f"{f(2 * D / 9)} de alto, mismo largo y ancho")]
    if tipo == SIMPLE:
        return [("Voladizo del sombrero", "5 cm por lado"), ("Largo de la entalladura", f(D)), ("Cara mayor", f(.8 * D)),
                ("Cara menor", f"{f(.2 * D)}, a 45°"), ("Profundidad", f(.2 * D)), ("Poste", "Las mismas dos caras, en el extremo grueso")]
    if tipo == CHAFLAN:
        return [("Cara plana del sombrero", f"{f(.75 * D)} desde el extremo"), ("Profundidad", f(D / 4)), ("Chaflán", f"{f(D / 4)} a 45°"),
                ("Poste", "Las mismas dos caras, en el extremo grueso")]
    return [("Cara mayor del sombrero", f"{f(2 * D / 3)} desde el extremo"), ("Rebaje en el extremo", f(D / 3)),
            ("Rebaje en el corte de sierra", f(D / 4)), ("Muesca del poste", f"{f(D / 4)} bajo la punta y {f(D / 3)} hacia adentro")]


def figura(tipo, D, angulo=0.0):
    """Unión desarmada, vista de costado (cm). La boca de lobo se ve de frente."""
    f, g, L = go.Figure(), .45 * D, 2.4 * D

    def pieza(P, color, nombre):
        f.add_trace(go.Scatter(x=[p[0] for p in P] + [P[0][0]], y=[p[1] for p in P] + [P[0][1]], fill="toself", mode="lines", fillcolor=color,
                               line=dict(color="#5d3a1a", width=2), name=nombre, hoverinfo="name"))

    def cota(x0, y0, x1, y1, texto, dx=0, dy=0):
        f.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines+markers", line=dict(color="#e05a47", width=2), hoverinfo="skip",
                               marker=dict(symbol="line-ns-open" if y0 == y1 else "line-ew-open", size=9, color="#e05a47"), showlegend=False))
        f.add_annotation(x=(x0 + x1) / 2 + dx, y=(y0 + y1) / 2 + dy, text=texto, showarrow=False, font=dict(size=13, color="#e05a47"))
    if tipo == BOCA:
        a = np.linspace(0, 2 * math.pi, 49)
        pieza([(D / 2 + D / 2 * math.cos(u), D / 2 + D / 2 * math.sin(u)) for u in a], "#a9713d", "Sombrero (de frente)")
        m = .2 * D
        u = np.linspace(0, D, 25)
        y = [-g + D / 2 - math.sqrt(max((D / 2) ** 2 - (q - D / 2) ** 2, 0)) for q in u]
        b = [(q, min(v, -g + m)) for q, v in zip(u, y)]
        pieza(b + [(D, -g - 1.3 * D), (0, -g - 1.3 * D)], "#8e5a2b", "Poste")
        cota(0, D * 1.12, D, D * 1.12, f"{D:.1f}", dy=.1 * D)
    else:
        v = 5.0 if tipo == SIMPLE else 0.0
        P = perfil(tipo, D)
        pieza([(0, D), (0, 0 if v else P[0][1])] + ([(v, 0)] if v else []) + [(x + v, y) for x, y in P[(0 if not v else 1):]] + [(L, 0), (L, D)],
              "#a9713d", "Sombrero")
        k = math.tan(math.radians(angulo))
        z = -g - 1.3 * D
        pieza([(x + v, y - g) for x, y in P] + [(D + v - k * 1.3 * D, z), (v - k * 1.3 * D, z)], "#8e5a2b", "Poste")
        x1 = {MARSA: 2 * D / 3, SIMPLE: .8 * D, CHAFLAN: .75 * D, DOBLE: 2 * D / 3}[tipo]
        t = geometria(tipo, D)[0]
        cota(v, D * 1.1, x1 + v, D * 1.1, f"{x1:.1f}", dy=.1 * D)
        cota(L + .1 * D, 0, L + .1 * D, D, f"Ø {D:.1f}", dx=.25 * D)
        if v:
            cota(0, D * 1.1, v, D * 1.1, "5", dy=.1 * D)
        h = D / 3 if tipo == DOBLE else t
        cota(-.12 * D, 0, -.12 * D, h, f"{h:.1f}", dx=-.2 * D)
    f.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"), xaxis=dict(visible=False),
                    yaxis=dict(visible=False, scaleanchor="x"))
    return f
