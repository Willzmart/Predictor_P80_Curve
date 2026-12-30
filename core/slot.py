"""Chimenea slot perforada con Simba (taladros largos) como cara libre de los tajeos por subniveles, con
ensanche opcional a cámara slot.

Fuentes:
  - Curso "Cálculos para la perforación y voladura en minería subterránea" (Salas), plantillas de las
    sesiones 7 (chimenea slot), 8 (cámara slot) y 16 (voladura de chimeneas por tramos e integral).
    El cuele sigue las proporciones de Konya: B1 = 1.5·D_H, R1 = B1, S_c = √2·R; cuadros siguientes
    B_n = S_c(n−1), R_n = S_c(n−1)/2 + B_n; taco por cuadro T = (1.5, 1.06, 2.25, 4.77)·D_H.
    El esponjamiento (30 %) se compara con el volumen disponible en la labor inferior.
  - López Jimeno (1987) cap. 23 §3.2-A como alternativa (cuele S = D1 + 1.25·D2; franqueo S = 10·D1 + 500 mm;
    q = 0.03·D1 − 0.85 y 0.0125·D1 + 0.26 kg/m).
  - Konya, Manual de voladura: B = 0.012·(2ρe/ρr + 1.5)·De para el ensanche (cámara slot).
  - Purvis y Liu (2017) y Hawtin y otros (2021), mina Ernest Henry: malla blindada (cada vacío tapa a un cargado de otro), 7 vacíos de 204 mm,
    tiempos por metro de altura y sobreperforación en chimeneas ciegas de 22 a 28 m.
  - Chandrakar y otros (2023): relación de vacío y retardo según la longitud en chimeneas de un disparo (4 a 25 m, taladros de 115 mm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from .common import (charge_warnings, KONYA_EQS, Explosive, Result, Rock, colors_for, finalize_holes, konya_burden, new_hole,
                     raise_dip_log, relief_row, summary_common)
from .cuts import _relief_positions, _sq
from .facelayout import fill_helpers, uniform_contour
from .sections import build_vertical_section

FT = 0.3048
SLOT_CUTS = ["Konya / plantilla del curso (B = 1.5·D_H; B_n = S_c(n−1))", "López Jimeno §3.2-A (S = D1 + 1.25·D2)",
             "Malla blindada de Ernest Henry (7 vacíos)",
             "Holmberg, cuatro secciones (libro)"]
SLOT_BLAST = ["Por tramos ascendentes", "Integral (un disparo)", "Integral con cargas espaciadas (2–3 tramos)"]
SLOT_DIR = ["Descendente (desde el subnivel superior)", "Ascendente (desde el subnivel inferior)"]
# malla blindada, en metros para vacíos de 204 mm y cargados de 102 mm (Hawtin y otros, 2021, figs. 5 y 7); los cargados van en orden de salida
BLINDADA_V = [(-.25, .4), (.75, .4), (-.5, 0.), (0., 0.), (.5, 0.), (-.75, -.4), (.25, -.4)]
BLINDADA_C = [(.25, .4), (-.25, -.4), (-.75, .4), (.75, -.4)]
CF_MAX = 3.0                        # longitud / área de una chimenea en un disparo (Chandrakar y otros, 2023)
KONYA_T = [1.5, 1.06, 2.25, 4.77]   # taco por cuadro / D_H (plantilla de la sesión 7)


@dataclass
class SlotOptions:
    kind: str = "Rectangular"
    a: float = 2.0                  # sección de la chimenea (m)
    b: float = 2.0
    L: float = 20.0                 # longitud de la chimenea = altura entre subniveles (m)
    direction: str = SLOT_DIR[0]
    D1_mm: float = 63.5             # taladros cargados (2.5")
    D2_mm: float = 101.6            # vacíos (4")
    NB: int = 2
    cut: str = SLOT_CUTS[0]
    blast: str = SLOT_BLAST[0]
    tramo: float = 3.0              # altura de cada pega (por tramos)
    n_tramos: int = 2               # integral con cargas espaciadas
    T_fondo: float = 1.0            # taco de fondo (m)
    T_inter: float = 2.0            # taco intermedio (m)
    T_collar: float = 0.5           # taco en la boca (por tramos)
    booster_kg: float = 0.15        # booster APD por carga
    offset: float = 0.15            # separación del contorno respecto a la sección
    swell: float = 0.30             # esponjamiento
    drift_w: float = 4.0            # labor inferior que recibe el material
    drift_h: float = 4.0
    L_exp: float = 4.0              # longitud de expansión disponible en la labor inferior
    Lmax_ft: float = 102.0          # capacidad de perforación del equipo
    rod_ft: float = 5.0             # longitud de barra
    alpha: float = 0.01             # desviación (m/m)
    blind: bool = False             # perforación ciega (no conecta con la otra labor)
    toe_gap: float = 1.0            # ciega: distancia del fondo del taladro a la otra labor (m)
    widen: bool = False             # ensanche a cámara slot
    dip_deg: float = 90.0           # inclinación de la chimenea slot (sola); en producción la da el método
    slot_len: float = 8.0           # cámara slot: dimensión transversal al tajeo (m)
    slot_w: float = 4.0             # cámara slot: dimensión a lo largo del tajeo (m)
    SB: float = 1.1
    B_override: float | None = None
    extra_c: float = 0.0            # sobreperforación de los cargados y de los vacíos en una chimenea ciega (m)
    extra_v: float = 0.0
    juntas: object | None = None    # nucleo.juntas.Cierre (ejes de la sección del slot)


def vacio_requerido(L, bueno=True):
    """Relación de vacío (%) con que salieron chimeneas de L metros en un disparo (Chandrakar y otros, 2023, ecs. 6 y 7). bueno: Q de 10 a 40; si no, de 4 a 10."""
    return 6.539 + 1.118 * L if bueno else 3.582 + 1.091 * L


def relacion_vacio(V, c, D1, D2):
    """Relación de vacío (%) del primer taladro c, con los 4 vacíos más cercanos: área de vacíos / (2·B1² − área del taladro). B1: distancia media entre centros."""
    d = sorted(math.dist(c, v) for v in V)[:4]
    b = sum(d) / len(d)
    return 100 * len(d) * math.pi * D2 ** 2 / 4 / max(2 * b * b - math.pi * D1 ** 2 / 4, 1e-6)


def malla_blindada(a, b, off, D1, D2):
    """Malla de Ernest Henry llevada a una sección a × b: (vacíos, [(zona, x, y, burden, espaciamiento)] en orden de salida, escala del cuele). None si no cabe."""
    s = D1 / .102
    f = max(min(D2 / .204, s), (D2 + .1) / .5)                     # se cierra con el taladro, y deja 10 cm de roca entre vacíos
    X, Y = a / 2 - off, b / 2 - off
    gira = X < Y and X < .75 * f + .1 <= Y                          # sección angosta: el cuele se pone a lo largo
    if gira:
        X, Y = Y, X
    if X < .75 * f + .1 or Y < .4 * f + .1:
        return None
    H = [("Arranque", x * f, y * f, .472 * f, .5 * f) for x, y in BLINDADA_C]
    d = X - .75 * f
    n = max(1, math.ceil(d / (.8 * s) - 1e-6))
    H += [("Franqueo", g * (.75 * f + d * k / n), 0., d / n, 1.4 * s) for k in range(1, n + 1) for g in (-1, 1)]
    d, nc = Y - .4 * f, max(1, math.ceil(2 * X / (1.4 * s) - 1e-6))
    n = 1 if d <= 1.0 * s + 1e-6 else 1 + math.ceil((d - 1.0 * s) / (1.2 * s) - 1e-6)
    xs = sorted(np.linspace(-X, X, nc + 1), key=lambda v: (round(abs(v), 6), v))
    for k in range(1, n + 1):
        y = .4 * f + d * k / n
        H += [("Destroza" if k < n else "Contorno", float(x), g * (y - (.2 * min(s, d / n) if abs(x) < X - 1e-6 else 0.)), d / n, 2 * X / nc) for x in xs for g in (1, -1)]
    V = [(x * f, y * f) for x, y in BLINDADA_V]
    if gira:
        V, H = [(y, x) for x, y in V], [(z, y, x, *r) for z, x, y, *r in H]
    return V, H, f


def tiempos_por_metro(zonas, H, ciega, blindada=False):
    """Tiempo de salida (ms) de cada taladro de una chimenea de H metros en un disparo; zonas va en orden de salida.
    Ciega: 50 ms/m entre los cuatro primeros y 20 después (con la malla blindada, los de Ernest Henry: 10 a 20). Pasante: 22 ms/m entre todos."""
    t, o = 0., []
    for i, z in enumerate(zonas):
        if i:
            t += 22. if not ciega else 50. if i < 4 else (10. if i == 4 or z == "Destroza" or i > 5 and i < 12 and z != "Cámara slot" else 20.) if blindada else 20.
        o.append(round(t * H))
    return o


def run_slot(rock: Rock, ex: Explosive, o: SlotOptions, cost=None) -> Result:
    res = Result(labor="Producción", metodo="Chimenea slot con Simba (taladros largos)")
    lg = res.log
    P = res.p
    P["note"] = ("Chimenea slot perforada con Simba: cara libre para los tajeos por subniveles (curso de cálculos de "
                 "perforación y voladura, sesiones 7, 8 y 16). Cuele de vacíos de gran diámetro con proporciones de "
                 "Konya; voladura por tramos o integral; el material esponjado debe caber en la labor inferior.")
    vs = build_vertical_section(o.kind, o.a, o.b)
    D1, D2 = o.D1_mm / 1000, o.D2_mm / 1000
    q = ex.q_lineal(D1)
    Ltot = o.L
    Ld = o.L - (o.toe_gap if o.blind else 0.0)              # altura que se quiere romper
    ex_c, ex_v = (o.extra_c, max(o.extra_v, o.extra_c)) if o.blind else (0.0, 0.0)
    L = Ld + ex_c
    integral = o.blast.startswith("Integral")
    n_ini = 1 if not integral or L <= 10 else 3 if o.blind and L > 20 else 2
    down = o.direction.startswith("Desc")
    F0, F1, F2, F3 = ("1. Datos de la chimenea slot", "2. Cuele y distribución", "2a. Equipo y longitud de perforación",
                      "3. Carguío y voladura")
    lg.add(F0, "Sección de la chimenea", "a × b", f"{o.a:.2f} × {o.b:.2f}", "m", f"área {vs.area:.2f} m²")
    lg.add(F0, "Altura entre labores", "H", Ltot, "m", "")
    lg.add(F0, "Longitud de perforación", "L", L, "m",
           "ciega: no llega a otra labor" if o.blind and o.toe_gap <= 0 else f"ciega: queda un puente de {o.toe_gap:.2f} m hasta la otra labor" if o.blind
           else "pasante: conecta las dos labores")
    if ex_c or ex_v:
        lg.add(F0, "Sobreperforación, cargados / vacíos", "—", f"{ex_c:.1f} / {ex_v:.1f}", "m", "Ernest Henry: 2 y 4 m en chimeneas de 22 a 30 m")
    lg.add(F0, "Volumen in situ", "V", vs.area * Ltot, "m³")
    lg.add(F0, "Tonelaje", "T", vs.area * Ltot * rock.rho, "t", f"ρ = {rock.rho:.2f} t/m³")
    lg.add(F0, "Densidad lineal de carga", "q", q, "kg/m", ex.label())
    # equipo
    Lmax = o.Lmax_ft * FT
    n_rod = math.ceil(L / (o.rod_ft * FT))
    lg.add(F2, "Capacidad de perforación del equipo", "L_máx", Lmax, "m", f"{o.Lmax_ft:.0f} pies")
    lg.add(F2, "Barras por taladro", "n", n_rod, "", f"⌈L / barra⌉, barra de {o.rod_ft:.0f} pies")
    lg.add(F2, "Desviación al fondo", "α·L", o.alpha * L, "m", f"α = {o.alpha * 100:.1f} %")
    if L > Lmax:
        res.warnings.append(f"La chimenea de {L:.1f} m supera la capacidad del equipo ({o.Lmax_ft:.0f} pies = {Lmax:.1f} m): "
                            "use un subnivel intermedio o perfore desde ambos niveles (ascendente y descendente).")
    if o.alpha * L > 0.5 * max(D2 * math.sqrt(o.NB), 0.1) + 0.15:
        res.warnings.append(f"La desviación al fondo ({o.alpha * L:.2f} m) es grande frente al cuele: el arranque puede "
                            "cruzarse con los vacíos o perder la cara libre. Controle la desviación (< 1–2 %).")
    rows, rel = [], []
    order = ["Arranque", "Cuadrante 1", "Cuadrante 2", "Cuadrante 3", "Franqueo", "Destroza", "Contorno",
             "Cámara slot"]
    group = {z: i for i, z in enumerate(order)}
    Z0, u = (Ltot, (0, 0, -1)) if down else (0.0, (0, 0, 1))
    # tacos y cargas según el modo de voladura (s se mide desde la boca)
    if o.blast.startswith("Por tramos"):
        def charge(Th):
            tr = min(o.tramo, L - 0.6)
            if down:   # el primer tramo es el del fondo (sobre la labor inferior)
                s0 = L - tr
                return [(s0, L - 0.3, q)], [(max(0.0, s0 - Th), s0), (L - 0.3, L)]
            return [(Th, Th + tr, q)], [(0.0, Th), (Th + tr, min(L, Th + tr + 0.3))]
        mode_txt = f"primer tramo de {o.tramo:.1f} m cargado (retacado {o.T_collar:.1f} m)"
    elif o.blast.startswith("Integral (un"):
        def charge(Th):
            return [(Th, L - o.T_fondo, q)], [(0.0, Th), (L - o.T_fondo, L)]
        mode_txt = f"columna completa; taco de boca y de fondo {o.T_fondo:.1f} m"
    else:
        def charge(Th):
            n = max(2, o.n_tramos)
            Lc = (L - Th - o.T_fondo - (n - 1) * o.T_inter) / n
            cs, ts, s = [], [(0.0, Th)], Th
            for k in range(n):
                cs.append((s, s + Lc, q))
                if k < n - 1:
                    ts.append((s + Lc, s + Lc + o.T_inter))
                s += Lc + o.T_inter
            ts.append((L - o.T_fondo, L))
            return cs, ts
        mode_txt = f"{max(2, o.n_tramos)} cargas con tacos intermedios de {o.T_inter:.1f} m"

    ju = o.juntas
    fa, fcj = (ju.fa, ju.fc) if ju else (1.0, None)

    def hole(z, x, y, B, S, Th, qq=None):
        cs, ts = charge(Th)
        if qq:
            cs = [(a, b, qq) for a, b, _ in cs]
        rows.append(new_hole(z, group[z], x, y, x, y, Z0, u, L, ts[0][1] - ts[0][0], cs, o.D1_mm, ex.label(),
                             B, S, cs[0][2] if cs else q, cuele=z.startswith(("Arranque", "Cuadrante")),
                             w_cart=ex.w_cart, tacos=ts))

    DH = D2 * math.sqrt(o.NB)
    lg.add(F1, "Diámetro equivalente de los vacíos", "D_H", DH, "m", f"{o.D2_mm:.1f} mm · √{o.NB}")
    Hk = 0.15 + 34.1 * DH - 39.4 * DH ** 2
    lg.add(F1, "Avance por tramo que asegura el vacío", "L_tramo,máx", Hk, "m", "0.15 + 34.1·D_H − 39.4·D_H²")
    if o.blast.startswith("Por tramos") and o.tramo > Hk:
        res.warnings.append(f"Tramo de {o.tramo:.1f} m mayor que el que asegura el alivio ({Hk:.2f} m).")
    De = ex.De_mm or o.D1_mm
    Bk = konya_burden(De, ex.rho, rock.rho, KONYA_EQS[1])
    lg.add(F1, "Bordo que rompe la carga (Konya ec. 6.2)", "B", Bk, "m", f"0.012·(2ρe/ρr + 1.5)·De, De = {De:.1f} mm")
    inner = Polygon(vs.polygon.buffer(-o.offset - 0.15, join_style=2))
    bl = None
    if o.cut.startswith("Malla"):
        bl = malla_blindada(o.a, o.b, o.offset, D1, D2) if o.kind.startswith("Rect") else None
        if bl is None:
            res.warnings.append("La malla blindada no cabe en esta sección: necesita ser rectangular y tener lugar para sus 7 vacíos. Se usa el cuele de Konya; agranda la sección o baja el diámetro de los vacíos.")
    for (x, y) in (bl[0] if bl else _relief_positions(o.NB, D2)):
        rel.append(relief_row(x, y, o.D2_mm, x, y, Z0, u, L - ex_c + ex_v))
    if bl:
        f_ = bl[2]
        opening = Point(0, 0).buffer(.01).union(Polygon([(x, y) for x, y in bl[0]]).convex_hull).convex_hull.union(Polygon([(h[1], h[2]) for h in bl[1][:4]]).convex_hull).convex_hull
        lg.add(F1, "Malla blindada: cuele", "—", f"{1.5 * f_:.2f} × {.8 * f_:.2f}", "m", "7 vacíos y 4 cargados al tresbolillo: entre dos cargados siempre hay un vacío (Purvis y Liu, 2017)")
        lg.add(F1, "Burden del arranque", "B1", .472 * f_, "m", f"0.472 m en Ernest Henry, × {f_:.2f} por el diámetro de tus taladros")
        for z, x, y, B, S in bl[1]:
            hole(z, x, y, B, S, max(o.T_collar, 1.0) if integral else o.T_collar)
        Bd = max(h[3] for h in bl[1])
    elif o.cut.startswith("Holmberg"):
        from calculos.taladros_largos import diseno_slot
        try:
            h_ = diseno_slot(D1, D2, o.NB, L, rock.rho, rock.RMR, min(rock.RQD, 100), ex.rws, o.alpha, 0.02)
        except ValueError as x:
            for d_ in (D2, 0.127, 0.152, 0.203):
                for n_ in range(1, 13):
                    try:
                        diseno_slot(D1, d_, n_, L, rock.rho, rock.RMR, min(rock.RQD, 100), ex.rws, o.alpha, 0.02)
                    except ValueError:
                        continue
                    raise ValueError(f"Cuele de Holmberg: {x} Con {n_} vacíos de {d_ * 1000:.0f} mm sí sale.") from None
            raise ValueError(f"Cuele de Holmberg: {x}") from None
        opening, rot, qh = Point(0, 0).buffer(DH / 2), 0.0, min(q, h_.q1)
        lg.add(F1, "Consumo específico (Ashby) / constante sueca", "CE / c", f"{h_.ce:.3f} / {h_.c:.3f}", "kg/m³", "0.56·ρr·tan(5 + RMR/2) / ((115 − RQD)/3.3)^⅓; c = 0.8784·CE + 0.0052")
        lg.add(F1, "Error de perforación", "E_p", h_.ep, "m", "desviación × longitud + 0.02 m de emboquille")
        lg.add(F1, "Carga lineal del cuele", "q₁", qh, "kg/m", "Holmberg, primera sección; no más que el taladro lleno")
        lg.add(F1, "Avance teórico con esos vacíos", "—", h_.l_equivalente, "m", "lo que falta hasta la altura se compensa con los retardos entre taladros")
        n_s = 0
        for s_ in h_.secciones:
            R = s_.practico if s_.n == 1 else s_.abertura / 2 + s_.practico
            sq = Polygon(_sq(R, rot))
            if n_s and not inner.contains(sq):
                break
            lg.add(F1, f"Sección {s_.n}: abertura / B / B′", "—", f"{s_.abertura:.2f} / {s_.burden:.2f} / {s_.practico:.2f}", "m", "la carga se calcula con B y la malla se marca con B′ = B − E_p")
            for (x, y) in _sq(R, rot):
                hole("Arranque" if s_.n == 1 else f"Cuadrante {s_.n - 1}", x, y, s_.practico, math.sqrt(2) * R, o.T_collar if o.blast.startswith("Por tramos") else 10 * D1, qh)
            opening, rot, n_s = sq, 45.0 - rot, n_s + 1
        if h_.secciones[0].practico * math.sqrt(2) / 2 > 0.5 * vs.min_dim:
            res.warnings.append("El cuele de Holmberg no entra en la sección de la chimenea: agrándala o usa menos vacíos.")
        Bd = o.B_override or min(Bk, 0.5 * vs.min_dim)
    elif not o.cut.startswith("López"):
        R, B, rot, opening = 1.5 * DH, 1.5 * DH, 0.0, None
        for n in range(1, 5):
            Sc = math.sqrt(2) * R
            sq = Polygon(_sq(R, rot))
            if n > 1 and (B > Bk or not inner.contains(sq)):
                break
            zona = "Arranque" if n == 1 else f"Cuadrante {n - 1}"
            Th = max(KONYA_T[n - 1] * DH, 0.3)
            lg.add(F1, f"Cuadro {n}: B / R / S_c / taco", "—", f"{B:.3f} / {R:.3f} / {Sc:.3f} / {Th:.2f}", "m",
                   "B1 = 1.5·D_H" if n == 1 else f"B{n} = S_c{n - 1}; R{n} = S_c{n - 1}/2 + B{n}")
            for (x, y) in _sq(R, rot):
                hole(zona, x, y, B, Sc, Th if not o.blast.startswith("Por tramos") else o.T_collar)
            opening = sq
            B = Sc
            R = Sc / 2 + B
            rot = 45.0 - rot
        Bd = o.B_override or min(Bk, 0.5 * vs.min_dim)
    else:
        S_cut = (o.D1_mm + 1.25 * o.D2_mm) / 1000
        lg.add(F1, "Distancia cuele–vacío", "S", S_cut, "m", "D1 + 1.25·D2 (LJ)")
        pts = _sq(S_cut, 45.0)
        for (x, y) in pts:
            hole("Arranque", x, y, S_cut, S_cut, o.T_collar, max(0.03 * o.D1_mm - 0.85, 0.2))
        opening = Polygon(pts)
        Bd = o.B_override or min((10 * o.D1_mm + 500) / 1000, 0.5 * vs.min_dim)
        lg.add(F1, "Espaciamiento de franqueo", "S", Bd, "m", "10·D1 + 500 (mm) (LJ)")
    # contorno (cuadradores) y destroza
    cS = min(Bd, 1.0)
    per = vs.polygon.buffer(-o.offset, join_style=2).length
    if not o.kind.startswith("Circular"):
        cS = per / (4 * math.ceil(per / (4 * cS)))   # esquinas y lados simétricos (cuadradores)
    cont, cpoly = uniform_contour(vs.polygon, o.offset, cS * 1.001, fcj)
    if bl:
        cont = []
    for (x, y, nx_, ny_) in cont:
        if opening is not None and opening.buffer(0.15).contains(Point(x, y)):
            continue
        fk = fcj(nx_, ny_) if fcj else 1.0
        hole("Contorno", x, y, Bd, cS * fk, o.T_collar, q * fk if ju else None)
        if ju:
            rows[-1]["f_junta"] = fk
    Bd *= fa                                   # cierre por juntas: malla × fa y carga × fa²
    q_dz = q * ju.fq if ju else None
    if ju:
        lg.add(F1, "Cierre por juntas en destroza", "f_a", fa, "", f"burden y espaciamiento × f_a; carga lineal × {ju.fq:.2f} para mantener el kg/m³")
    existing = [(r["x"], r["y"]) for r in rows]
    helpers = fill_helpers(vs.polygon, cpoly, opening.convex_hull if opening is not None else Point(0, 0).buffer(0.2),
                           existing, [(r["x"], r["y"]) for r in rel], Bd, o.SB, max(Bd, 0.3))
    for (x, y) in helpers if not bl else []:
        hole("Destroza", x, y, Bd, o.SB * Bd, o.T_collar, q_dz)
    lg.add(F1, "Taladros cargados / vacíos", "N", f"{len(rows)} / {len(rel)}", "",
           "plantilla del curso: arranque 4 + ayudas 8 + cuadradores 8 = 20 cargados, 2–3 vacíos (2 × 2 m)")
    lg.add(F3, "Modo de voladura", "—", o.blast, "", mode_txt)
    # cámara slot (ensanche)
    if o.widen:
        Bw = (o.B_override or Bk) * fa
        Sw = o.SB * Bw
        lg.add("2b. Ensanche a cámara slot", "Dimensiones", "—", f"{o.slot_len:.1f} × {o.slot_w:.1f} m", "",
               "plantilla de la sesión 8")
        lg.add("2b. Ensanche a cámara slot", "Burden y espaciamiento", "B / S", f"{Bw:.2f} / {Sw:.2f}", "m",
               "Konya ec. 6.2; S = 1.0–1.2·B")
        nx, ny = max(1, math.ceil(o.slot_len / Bw)), max(1, math.ceil(o.slot_w / Sw))
        xs = np.linspace(-o.slot_len / 2 + o.slot_len / (2 * nx), o.slot_len / 2 - o.slot_len / (2 * nx), nx)
        ys = np.linspace(-o.slot_w / 2 + o.slot_w / (2 * ny), o.slot_w / 2 - o.slot_w / (2 * ny), ny)
        keep_out = vs.polygon.buffer(0.35 * Bw)
        nw = 0
        for x in xs:
            for y in ys:
                if keep_out.contains(Point(x, y)):
                    continue
                hole("Cámara slot", x, y, Bw, Sw, 0.7 * Bw, q_dz)
                nw += 1
        lg.add("2b. Ensanche a cámara slot", "Taladros del ensanche", "N", nw, "")
    if integral:                                                                             # tiempos por metro, para que la roca salga antes del siguiente taladro
        if not bl:
            rows.sort(key=lambda r: (r["grupo"], round(math.hypot(r["x"], r["y"]), 3)))
        for r, t in zip(rows, tiempos_por_metro([r["zona"] for r in rows], Ld, o.blind, bool(bl))):
            r["t_slot"] = t
    res.holes = finalize_holes(rows, order)
    charge_warnings(res)
    res.relief = pd.DataFrame(rel, columns=["x", "y", "d_mm", "X0", "Y0", "Z0", "ux", "uy", "uz", "L"])
    res.zone_order = [z for z in order if z in set(res.holes.zona)]
    res.zone_colors = colors_for(order)
    res.sources = [(r["x"], r["y"]) for r in rel] or [(0.0, 0.0)]
    # esponjamiento vs volumen disponible
    V_tr = vs.area * (o.tramo if o.blast.startswith("Por tramos") else Ld)
    V_esp = V_tr * (1 + o.swell)
    V_disp = o.drift_w * o.drift_h * o.L_exp
    lg.add(F3, "Volumen roto por disparo (esponjado)", "V_e", V_esp, "m³", f"V·(1 + {o.swell:.0%})")
    lg.add(F3, "Volumen disponible en la labor inferior", "V_d", V_disp, "m³", "ancho × alto × longitud de expansión")
    if V_esp > V_disp:
        res.warnings.append(f"El material esponjado ({V_esp:.0f} m³) no cabe en la labor inferior ({V_disp:.0f} m³): "
                            + ("baje la altura del tajeo o agrande la galería." if o.blind and not down else "limpie entre tramos, vuele por tramos o amplíe la zona de expansión."))
    if not down and o.blast.startswith("Integral"):
        res.warnings.append("Voladura integral con perforación ascendente: verifique el carguío de taladros "
                            "ascendentes (bombeo de emulsión o tapones de retención).")
    if integral:
        area = max(o.slot_len * o.slot_w, vs.area) if o.widen else vs.area
        cf = Ld / area
        vr = relacion_vacio([(r["x"], r["y"]) for r in rel], (rows[0]["x"], rows[0]["y"]), D1, D2)
        P["slot_info"] = dict(H=Ld, ciega=o.blind, area=area, cf=cf, vr=vr, req=vacio_requerido(Ld, rock.Q >= 10), dur=max(r["t_slot"] for r in rows) / 1000, ini=n_ini, blindada=bool(bl))
        lg.add(F3, "Confinamiento de la chimenea", "L / A", cf, "1/m", f"hasta {CF_MAX:.0f} en un disparo (Chandrakar y otros, 2023)")
        lg.add(F3, "Relación de vacío del primer taladro", "V_r", vr, "%", f"para {Ld:.0f} m salieron con {P['slot_info']['req']:.0f} % (Chandrakar y otros, 2023)")
        lg.add(F3, "Retardo entre los primeros taladros", "Δt", (50 if o.blind else 22) * Ld, "ms", "50 ms/m en chimenea ciega (Ernest Henry)" if o.blind else "22 ms/m (Chandrakar y otros, 2023)")
        lg.add(F3, "Duración del disparo", "—", P["slot_info"]["dur"], "s", "detonadores electrónicos")
        lg.add(F3, "Iniciadores por taladro", "n", n_ini, "", "2 desde 10 m (Chandrakar) y 3 en ciegas largas (Ernest Henry), con el mismo retardo")
        if cf > CF_MAX:
            res.warnings.append(f"Chimenea muy confinada para un solo disparo: {Ld:.0f} m de largo en {area:.1f} m² dan {cf:.1f} y lo probado llega a {CF_MAX:.0f} (Chandrakar y otros, 2023). Agranda la sección a {Ld / CF_MAX:.1f} m² o más.")
        if vr < .7 * P["slot_info"]["req"]:
            res.warnings.append(f"Pocos vacíos para {Ld:.0f} m en un disparo: la relación de vacío es {vr:.0f} % y salieron con cerca de {P['slot_info']['req']:.0f} %. Con 13 % de vacío, una chimenea de 25 m solo rompió 9 m (Chandrakar y otros, 2023).")
    vol = vs.area * (o.tramo if o.blast.startswith("Por tramos") else Ld)
    if o.widen:
        vol += max(o.slot_len * o.slot_w - vs.area, 0) * (o.tramo if o.blast.startswith("Por tramos") else Ld)
    res.p["f_perf"] = min(1.0, o.tramo / L) if o.blast.startswith("Por tramos") else 1.0    # la perforación se reparte entre tramos
    kg = float(res.holes.kg.sum()) + o.booster_kg * n_ini * sum(len(c) for c in res.holes.cargas)
    drill_m = float(res.holes.L.sum() + res.relief.L.sum())
    res.summary = summary_common(res, vol, rock.rho, cost and (dict(cost, acc=cost["acc"] * n_ini) if n_ini > 1 else cost), extra={"Volumen por voladura (m³)": vol}, f_perf=res.p["f_perf"])
    res.summary["Explosivo total (kg)"] = kg
    res.summary["Factor de carga (kg/m³)"] = kg / vol if vol else np.nan
    res.summary["Factor de carga (g/t)"] = 1000 * kg / (vol * rock.rho) if vol else np.nan
    res.summary["Índice de perforación (t/m)"] = vs.area * Ltot * rock.rho / drill_m if drill_m else np.nan
    res.summary["Barras por taladro"] = n_rod
    lg.add(F3, "Explosivo por voladura (incluye boosters)", "Q", kg, "kg", f"{o.booster_kg:.2f} kg de booster por carga")
    lg.add(F3, "Índice de perforación", "IP", res.summary["Índice de perforación (t/m)"], "t/m",
           "tonelaje de la chimenea / metros perforados (incluye vacíos)")
    outline = list(vs.polygon.exterior.coords)
    lines = []
    if o.widen:
        lines.append(([-o.slot_len / 2, o.slot_len / 2, o.slot_len / 2, -o.slot_len / 2, -o.slot_len / 2],
                      [-o.slot_w / 2, -o.slot_w / 2, o.slot_w / 2, o.slot_w / 2, -o.slot_w / 2]))
    res.view2d = dict(kind="plan", outline=outline, openings=[("Cuele", list(opening.exterior.coords))]
                      if opening is not None else [], lines=lines, xlabel="x (m)", ylabel="y (m)",
                      dims=(o.a, o.b))
    res.scene3d = dict(kind="vertical", outline=outline, up=not down, advance=Ld if integral else o.tramo, length=Ltot)
    if o.dip_deg < 89.99:
        raise_dip_log(res, o.dip_deg, Ltot, "largos")
    res.frag = dict(B=Bd, S=o.SB * Bd, q=q_dz or q, Lc=max((o.tramo if o.blast.startswith("Por tramos") else L) - 0.5, 0.2),
                    H=o.tramo if o.blast.startswith("Por tramos") else L, d_mm=o.D1_mm, W=o.alpha * L,
                    rws=ex.rws * 100, modo="verificar", min_dim=vs.min_dim, ratio=3.0, B_limit=Bd, zona="destroza")
    P["vol"] = vol
    P["rows_blast"] = 99
    P["blast_all"] = True
    return res


def place_slot(slot_res: Result, xc: float, yc: float, dip_deg: float = 90.0, side: float = 1.0, down=True,
               H: float | None = None):
    """Lleva los taladros de la chimenea slot (coordenadas locales: x transversal, y longitudinal) al sistema del
    tajeo (X a lo largo del tajeo, Y transversal) y los inclina con el buzamiento de los taladros paralelos.
    Devuelve (taladros, vacíos) como DataFrames."""
    dip = math.radians(dip_deg)
    cot = math.cos(dip) / math.sin(dip) if dip_deg < 89.99 else 0.0
    ud = np.array([0.0, -side * math.cos(dip), -math.sin(dip)])  # dirección descendente

    def tr(df):
        df = df.copy()
        if df.empty:
            return df
        xl, yl = df.x.values.copy(), df.y.values.copy()
        X, Y = xc + yl, yc + xl
        df["X0"], df["Y0"] = X, Y
        df["x"], df["y"] = X, Y
        if dip_deg < 89.99:
            L_h = df.L.values
            if down:
                df["ux"], df["uy"], df["uz"] = ud[0], ud[1], ud[2]
                df["L"] = L_h / math.sin(dip)
            else:
                df["ux"], df["uy"], df["uz"] = -ud[0], -ud[1], -ud[2]
                df["L"] = L_h / math.sin(dip)
                df["Y0"] = Y - side * (H or 0.0) * cot
            if "cargas" in df:
                k = 1 / math.sin(dip)
                df["cargas"] = [[(a * k, b * k, q) for a, b, q in c] for c in df.cargas]
                df["tacos"] = [[(a * k, b * k) for a, b in (t or [])] for t in df.tacos]
                df["kg"] = [sum((b - a) * q for a, b, q in c) for c in df.cargas]
        return df

    return tr(slot_res.holes), tr(slot_res.relief)
