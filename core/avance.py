"""Labores de avance horizontal: método Holmberg (Carpio cap. 3.2 / López Jimeno cap. 22) o diseño de
Konya (Manual de voladura, cap. 9.3), con selección de cuele, método de carga y modo para labores estrechas."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from shapely.geometry.polygon import orient

from .common import (CONTOUR_CHARGES, add_cord_cost, b_pearse_kv, cartridge_column, log_cartridge_column, charge_warnings, KONYA_EQS, Explosive, Log, Result, Rock, bmax_holmberg, colors_for, dt_y_C,
                     factor_carga_tabla, finalize_holes, konya_burden, new_hole, relief_row, summary_common)
from .cuts import ANGLED_CUTS, CUT_NOTES, CutCtx, make_cut
from .facelayout import fill_helpers, sample_chain, tunnel_chains

ZONES = ["Arranque", "Cuadrante 1", "Cuadrante 2", "Cuadrante 3", "Cuadrante 4", "Ayuda de hastiales",
         "Ayuda de corona", "Ayuda de arrastre", "Hastiales", "Corona", "Arrastre", "Cuneta"]
GROUP = {"Arranque": 0, "Cuadrante 1": 1, "Cuadrante 2": 2, "Cuadrante 3": 3, "Cuadrante 4": 4,
         "Ayuda de hastiales": 5, "Ayuda de corona": 5, "Ayuda de arrastre": 5, "Hastiales": 6, "Corona": 7,
         "Arrastre": 8, "Cuneta": 9}
CUT_Z = {"Arranque", "Cuadrante 1", "Cuadrante 2", "Cuadrante 3", "Cuadrante 4"}
CONTOUR_Z = {"Hastiales", "Corona", "Arrastre"}
CHARGE_METHODS = ["Carpio — q₀ en todas las zonas (cap. 3.2)",
                  "Carpio — segundo método con factores (cap. 3.4)",
                  "López Jimeno — carga de fondo y columna (cap. 22)"]
DESIGNS = ["Holmberg (Carpio / López Jimeno)", "Konya (Manual de voladura, cap. 9.3)"]
FACTORS_C2 = {"Arranque": 1.0, "Cuadrante 1": 0.95, "Cuadrante 2": 0.90, "Cuadrante 3": 0.85,
              "Cuadrante 4": 0.85, "Ayuda de hastiales": 0.80, "Ayuda de corona": 0.80, "Ayuda de arrastre": 0.80,
              "Hastiales": 0.65, "Arrastre": 0.98}


@dataclass
class Drill:
    d1_mm: float = 45
    d2_mm: float = 102
    NB: int = 2
    bar_m: float = 3.35
    eff: float = 0.95
    F_method: str = "Dato directo"
    F_value: float = 0.04
    alpha_mm_m: float = 10.0
    e_mm: float = 20.0

    def F(self, Hp):
        if self.F_method == "Ec. 26":
            return self.alpha_mm_m / 1000 * Hp + self.e_mm / 1000, "(26) α·H' + e"
        if self.F_method == "Ec. 27":
            return 0.0013 * Hp ** 2 + 0.078 * Hp + 0.0014, "(27)"
        return self.F_value, "dato"


@dataclass
class AvanceOptions:
    cut_type: str = "Cilíndrico 4 secciones — Holmberg (Carpio)"
    cut_method: str = "Holmberg"     # B_max arranque: Holmberg | Pearse
    cut_factor: float = 1.7
    n_quadrants: int | None = None
    burn_spacing: float | None = None
    vertex_deg: float = 60.0
    adv_factor: float = 0.475
    d_crater_mm: float = 200.0
    Et: float = 1.5
    delta_o: float = 0.5
    gamma_deg: float = 3.0
    K_corona: float = 15.0
    contour_mode: str = "Voladura controlada (S = K·Ø1, q = 90·Ø1²)"
    c_hat_rule: str = "Iterativa"
    contour_offset: float = 0.10
    cut_height: float | None = None
    blast_eff: float = 0.95
    charge_method: str = CHARGE_METHODS[0]
    narrow: bool = False
    B_prod_override: float | None = None
    SB_prod: float = 1.25
    design: str = DESIGNS[0]
    cut_x: float | None = None       # posición horizontal del cuele (None = eje de la labor)
    contour_charge: str = CONTOUR_CHARGES[0]   # cómo se materializa la carga del contorno controlado
    n_bottom: int = 1                # cartuchos de fondo (explosivo principal) en los taladros de contorno
    cord: bool = True                # cordón detonante a lo largo del taladro de contorno
    cord_gm: float = 5.0             # gramaje del cordón (g/m)
    cuneta: bool = False             # taladros para formar la cuneta de drenaje junto a un hastial
    cuneta_side: str = "Derecha"
    cuneta_w: float = 0.40           # ancho de la cuneta (m)
    cuneta_d: float = 0.30           # profundidad de la cuneta bajo el piso (m)
    f_lado: dict | None = None       # factor de espaciamiento y carga por lado: corona, der, izq (juntas); ayudas: solo carga


def run_avance(section, rock: Rock, drill: Drill, exm: Explosive, exc: Explosive, o: AvanceOptions,
               cost=None) -> Result:
    res = Result(labor="Avance", metodo=o.cut_type)
    lg = res.log
    P = res.p
    s = section
    A, Ht = s.width, s.height
    d1, d2 = drill.d1_mm / 1000, drill.d2_mm / 1000
    F0 = "1. Parámetros generales"
    lg.add(F0, "Área de la sección", "S", s.area, "m²")
    lg.add(F0, "Perímetro de la sección", "P", s.perimeter, "m")
    Hp = lg.add(F0, "Longitud de perforación efectiva", "H'", drill.bar_m * drill.eff, "m", "(23) L_barra·η")
    F, eqF = drill.F(Hp)
    lg.add(F0, "Error de perforación", "F", F, "m", eqF)
    lg.add(F0, "Factor de volabilidad", "K_v", rock.Kv, "", "1.96 − 0.27·ln(RQD·JSF)")
    lg.add(F0, "Presión de detonación", "PD", exm.PD, "MPa", "ρe·10⁻⁶·VOD²/4")
    lg.add(F0, "Resistencia a tracción dinámica", "S_td", rock.Std, "kg/cm²", "4.5·10.197·0.08·σci")
    lg.add(F0, "Consumo específico", "C.E", rock.CE, "kg/m³", "0.56·ρr·tan(5+RMR/2)/∛((115−RQD)/3.3)")
    c = lg.add(F0, "Constante sueca de roca", "c", rock.c, "kg/m³", "0.8784·C.E + 0.0052")
    lg.add(F0, "Impedancia explosivo/roca", "n_z", exm.rho * exm.vod / (rock.rho * rock.Vp), "",
           "ρe·VOD/(ρr·Vp)")
    Lt = lg.add(F0, "Longitud de taco", "Lt", 10 * d1, "m", "(31) 10·Ø1")
    dt, Cr = dt_y_C(rock.RMR)
    Npred = s.perimeter / dt + Cr * s.area
    lg.add(F0, "Predimensionamiento de taladros", "N°t", Npred, "", f"P/dt + C·S (dt={dt}, C={Cr}; Tablas 06–07)")
    q_avail = exm.q_lineal(d1)

    # ---- Cuele ----
    F2 = "2. Cuele: " + o.cut_type
    margin = o.contour_offset + 0.15
    max_open = (0.55 if o.narrow else 0.8) * min(A, Ht)
    pearse = b_pearse_kv(rock.Kv, drill.d1_mm, exm.PD, rock.Std) if o.cut_method == "Pearse" else None
    ctx = CutCtx(d1=d1, d2=d2, NB=drill.NB, H=Hp, F=F, c=c, rws=exm.rws, q_avail=q_avail, UCS=rock.UCS,
                 rho_r=rock.rho, De_mm=exm.De_mm,
                 width=(A - 2 * o.contour_offset) if o.cut_type in ANGLED_CUTS else A - 2 * margin,
                 height=Ht - 2 * margin, factor=o.cut_factor, pearse_B=pearse,
                 n_sections=o.n_quadrants, max_open=max_open, spacing=o.burn_spacing, vertex_deg=o.vertex_deg,
                 adv_factor=o.adv_factor, rho_e=exm.rho, Et=o.Et, delta_o=o.delta_o, d_crater=o.d_crater_mm / 1000)
    cut = make_cut(o.cut_type, ctx)
    for row in cut.log:
        lg.add(F2, *row)
    res.warnings += cut.warnings
    q0 = cut.q0 or q_avail
    if not o.cut_type.startswith("Cilíndrico 4 secciones — Holmberg (Carpio)"):
        q0 = q_avail  # LJ: la destroza usa la concentración del cartucho disponible
    angled = o.cut_type in ANGLED_CUTS or cut.L is not None
    if o.cut_type.startswith("Cuña quemada — Konya"):
        adv = cut.advance
        L_face = cut.L
    elif angled:
        L_face = min(Hp, cut.advance + 0.10)
        adv = min(cut.advance, L_face * o.blast_eff) if o.cut_type in ANGLED_CUTS else cut.advance      # el cuele en ángulo tampoco rompe el 100 % de lo perforado
    else:
        L_face = Hp
        adv = Hp * o.blast_eff
    Lc = L_face - Lt
    lg.add(F2, "Longitud de carga (taladros del frente)", "Lc", Lc, "m", "(32) H' − Lt")
    P["cut_note"] = CUT_NOTES.get(o.cut_type, "")

    # ---- Tajeo (Holmberg) ----
    gs = math.sin(math.radians(o.gamma_deg))
    zp = {}
    for fase, z, f, sb in [("4. Ayudas", "Ayuda de hastiales", 1.45, 1.25), ("4. Ayudas", "Ayuda de corona", 1.20, 1.25),
                           ("4. Ayudas", "Ayuda de arrastre", 1.45, 1.25), ("5. Contorno", "Hastiales", 1.45, 1.25),
                           ("5. Contorno", "Arrastre", 1.45, 1.00), ("5. Contorno", "Contorno sin control", 1.20, 1.25)]:
        Bm, ch = bmax_holmberg(q0, exm.rws, c, f, sb, o.c_hat_rule)
        zp[z] = Bm
        if z != "Contorno sin control" or not o.contour_mode.startswith("Voladura controlada"):
            lg.add(fase, f"Burden máximo — {z.lower()}", "B_max", Bm, "m", f"0.9·√(q·RWS/(Ĉ·{f}·{sb})), Ĉ={ch:.3f}")
    Ah = cut.opening.bounds[2] - cut.opening.bounds[0]
    lg.add("4. Ayudas", "Burden práctico ayuda hastiales (libro)", "B_p", (A - Ah) / 4, "m", "(49) (A − A_h)/4")
    lg.add("4. Ayudas", "Altura disponible hacia abajo", "H_disp(↓)", 0.64 * (Ht - Ah), "m", "(53)")
    lg.add("4. Ayudas", "Altura disponible hacia arriba", "H_disp(↑)", 0.36 * (Ht - Ah), "m", "(60)")
    Bp_h = zp["Hastiales"] - L_face * gs - F
    controlled = o.contour_mode.startswith("Voladura controlada")
    if controlled:
        S_cor = lg.add("5. Contorno", "Espaciamiento de corona", "S", o.K_corona * d1, "m", "(71) K·Ø1")
        Bm_cor = S_cor / 0.8
        Bp_cor = lg.add("5. Contorno", "Burden práctico de corona", "B_pract", Bm_cor - L_face * gs - F, "m",
                        "(72–73) S/0.8 − H'·senγ − F")
        q_cor = lg.add("5. Contorno", "Carga de corona", "q_corona", 90 * d1 ** 2, "kg/m", "(75) 90·Ø1²")
    else:
        Bp_cor = zp["Contorno sin control"] - L_face * gs - F
        S_cor = 1.25 * Bp_cor
        q_cor = None
        lg.add("5. Contorno", "Burden de contorno sin voladura controlada", "B", Bp_cor, "m",
               "f = 1.2, S/B = 1.25 (LJ §4.1-E)")
    lg.add("5. Contorno", "Burden práctico de hastiales", "B_p", Bp_h, "m", "B_max − H'·senγ − F")
    Bm_arr = zp["Arrastre"]
    Bp_arr = lg.add("5. Contorno", "Burden práctico de arrastre", "B_pract", Bm_arr - L_face * gs - F, "m", "(79)")
    N_arr = int((s.floor_width + 2 * L_face * gs) / Bm_arr + 2)
    lg.add("5. Contorno", "N° taladros de arrastre", "N°", N_arr, "", "(80)")
    Bp_limit = zp["Ayuda de hastiales"] - F
    Bprod = Bp_limit
    if o.B_prod_override:
        if o.B_prod_override > Bp_limit:
            res.warnings.append(f"El burden impuesto ({o.B_prod_override:.2f} m) supera el límite de Holmberg "
                                f"({Bp_limit:.2f} m); se usa el límite.")
        else:
            Bprod = o.B_prod_override
        lg.add("6. Predicción P80", "Burden de producción impuesto", "B_prod", Bprod, "m", "optimización por P80")
    konya = o.design.startswith("Konya")
    T_k = {}
    if konya:
        FK = "4. Destroza y contorno (Konya cap. 9.3)"
        De = exm.De_mm or drill.d1_mm
        Bk = lg.add(FK, "Bordo de la carga", "B", konya_burden(De, exm.rho, rock.rho, KONYA_EQS[1]), "m",
                    f"(6.2) 0.012·(2ρe/ρr + 1.5)·De; De = {De:.1f} mm")
        LO = lg.add(FK, "Ajuste del perímetro (look-out)", "LO", 0.1 + L_face * math.tan(math.radians(2)), "m",
                    "(9.9) 0.1 + H·tan 2°")
        gs = LO / math.hypot(L_face, LO)
        o.gamma_deg = math.degrees(math.asin(gs))
        Bp = lg.add(FK, "Bordo práctico (al fondo)", "B_p", Bk - F, "m", "B − F")
        lg.add(FK, "Auxiliares: espaciamiento y taco", "S / T", f"{1.1 * Bp:.2f} / {0.5 * Bp:.2f}", "m",
               "(9.16–9.17) S = 1.1B; T = 0.5B")
        lg.add(FK, "Piso: espaciamiento y taco", "S / T", f"{1.1 * Bp:.2f} / {0.2 * Bp:.2f}", "m",
               "(9.18–9.19) S = 1.1B; T = 0.2B")
        Bp_limit = Bp
        Bprod = min(o.B_prod_override, Bp) if o.B_prod_override else Bp
        o.SB_prod = o.SB_prod if o.B_prod_override else 1.1
        Bp_arr = Bp
        Bm_arr = Bp
        N_arr = math.ceil(s.floor_width / (1.1 * Bp)) + 1
        lg.add(FK, "N° taladros de piso", "N°", N_arr, "", "⌈ancho/(1.1·B)⌉ espacios + 1 (ejemplo 9.3)")
        if controlled:
            S_cor = lg.add(FK, "Contorno con recorte: espaciamiento", "S", min(0.60, max(0.45, 16 * d1)), "m",
                           "0.45–0.60 m entre centros (§9.3.3.8); S = 16·D_h (8.4) acotado")
            Bp_cor = lg.add(FK, "Contorno con recorte: bordo", "B", 1.3 * S_cor, "m", "(8.5) B ≥ 1.3·S")
            q_cor = lg.add(FK, "Contorno con recorte: carga", "q", (d1 * 1000) ** 2 / 12 / 1000, "kg/m",
                           "(8.1) D_h²/12 g/m")
            Bp_h = Bp_cor
            T_k.update({"Corona": Lt, "Hastiales": Lt})
        else:
            Bp_cor, S_cor, Bp_h = Bp, 1.1 * Bp, Bp
            lg.add(FK, "Contorno sin recorte: espaciamiento y taco", "S / T", f"{1.1 * Bp:.2f} / {Bp:.2f}", "m",
                   "(9.20–9.21) S = 1.1B; T = B")
            T_k.update({"Corona": Bp, "Hastiales": Bp})
        T_k.update({"Arrastre": 0.2 * Bp, "Ayuda de hastiales": 0.5 * Bp, "Ayuda de corona": 0.5 * Bp,
                    "Ayuda de arrastre": 0.5 * Bp})
        lg.add(FK, "Tiempos", "—", "cuña ≥ 50 ms entre periodos; auxiliares ≥ 100 ms o LP; piso al final", "", "§9.3.3.9")
    P.update(Hp=Hp, F=F, c=c, q0=q0, Lt=Lt, Lc=Lc, L_face=L_face, adv=adv, Bp_limit=Bp_limit, Bp_prod=Bprod,
             d1=d1, d2=d2, Npred=Npred, gs=gs)

    # ---- Geometría ----
    Ahl = max(cut.opening.bounds[3] - cut.opening.bounds[1], 0.2)
    yc = o.cut_height if o.cut_height else 0.36 * (Ht - Ahl) + Ahl / 2
    yc = float(np.clip(yc, Ahl / 2 + 0.25, Ht - Ahl / 2 - 0.25)) if Ht > Ahl + 0.5 else Ht / 2
    xc = 0.0
    if o.cut_x is not None:      # cuele desplazado (p. ej., dentro de la veta en la voladura selectiva)
        Awl = cut.opening.bounds[2] - cut.opening.bounds[0]
        lim = max(0.0, A / 2 - Awl / 2 - margin)
        xc = float(np.clip(o.cut_x, -lim, lim))
        if abs(xc - o.cut_x) > 0.02:
            res.warnings.append(f"El cuele no cabe en x = {o.cut_x:+.2f} m; se ubica en x = {xc:+.2f} m.")
    P["cut_center"] = (xc, yc)
    from shapely import affinity
    opening = affinity.translate(cut.opening, xc, yc)
    rows = []
    gam = math.radians(o.gamma_deg)

    def charges(zona, L, B, qz=None, spec=None, fc=1.0):
        """Devuelve (Lt, cargas[(s0,s1,q)], q_ref)."""
        if spec and "Tk" in spec:  # cuña quemada de Konya: taco 0.5·B
            T = min(spec["Tk"], 0.5 * L)
            return T, [(T, L, spec["q"])], spec["q"]
        Lt = min(T_k.get(zona, P["Lt"]), 0.6 * L)
        if spec and "qf" in spec:  # cuele en ángulo con fondo/columna propios
            T = spec["T"]
            lf = spec["lf"]
            return T, [(T, L - lf, spec["qc"]), (L - lf, L, spec["qf"])], spec["qf"]
        if spec and "decks" in spec:
            return 0.0, [(a, b, spec["q"]) for a, b in spec["decks"]], spec["q"]
        if zona in ("Corona",) + (("Hastiales",) if konya else ()) and controlled:
            if o.contour_charge != CONTOUR_CHARGES[0]:
                return contour_cartridges(L, Lt, q_cor * fc)
            return Lt, [(Lt, L, q_cor * fc)], q_cor * fc
        m = o.charge_method
        if m.startswith("Carpio — q₀"):
            q = qz if (qz and zona in CUT_Z) else q0
            return Lt, [(Lt, L, q)], q
        if m.startswith("Carpio — segundo"):
            dcar = d1 if exm.granel else _cart_diam(exm)
            base = exm.rho * 1000 * math.pi * dcar ** 2 / 4
            fz = FACTORS_C2.get(zona, 0.65)
            return Lt, [(Lt, L, base * fz)], base * fz
        # López Jimeno: fondo + columna
        qf = qz if (qz and zona in CUT_Z) else q_avail
        if zona in CUT_Z:
            return Lt, [(Lt, L, qf)], qf
        lf = min(1.25 * B if B == B else 0.4 * L, 0.6 * (L - Lt))
        ratio = 0.7 if zona == "Arrastre" else 0.5
        return Lt, [(Lt, L - lf, ratio * qf), (L - lf, L, qf)], qf

    cdet = {}      # detalle de la carga del contorno con cartuchos (para la memoria de cálculo)

    def contour_cartridges(L, Lt, q_c):
        det = cartridge_column(L, Lt, q_c, exc, exm, o.contour_charge, o.n_bottom)
        if "warn" in det and det["warn"]:
            cdet["warn"] = det["warn"]
        if "cargas" not in det:
            return Lt, [(Lt, L, q_c)], q_c
        cdet.update(det)
        return Lt, det["cargas"], q_c

    def add_face_hole(zona, x, y, ux_lat, uz_lat, B, S, qz=None, spec=None, Lh=None, d_mm=None, fc=1.0):
        L = Lh if Lh else L_face
        cdet.pop("esp", None)
        T, cargas, qref = charges("Arrastre" if zona == "Cuneta" else zona, L, B, qz, spec, fc)
        if fc != 1.0 and not (controlled and zona in ("Corona",) + (("Hastiales",) if konya else ())):
            cargas, qref = [(a, b, q * fc) for a, b, q in cargas], qref * fc      # carga plena rebajada por juntas
        uy = math.sqrt(max(1e-6, 1 - ux_lat ** 2 - uz_lat ** 2))
        ex = exc if (zona == "Corona" and controlled) else exm
        if konya and controlled and zona == "Hastiales":
            ex = exc
        cart_holes = "esp" in cdet
        lab = ex.label()
        if cart_holes and cdet["nf"]:
            lab += f" + {cdet['nf']} {cdet['bot'].label()} (fondo)"
        rows.append(new_hole(zona, GROUP[zona], x, y, x, 0.0, y, (ux_lat, uy, uz_lat), L, T, cargas,
                             d_mm or drill.d1_mm, lab, B, S, qref, cuele=zona in CUT_Z,
                             w_cart=ex.w_cart))
        if cart_holes:
            rows[-1]["n_cart"] = cdet["nc"] + cdet["nf"]
            rows[-1]["espaciadores"] = list(cdet["esp"])
            rows[-1]["cordon_m"] = (L + 0.30) if o.cord else 0.0

    for h in cut.holes:
        add_face_hole(h["zona"], xc + h["u"], yc + h["v"], h.get("tu", 0.0), h.get("tv", 0.0), h.get("B"),
                      h.get("S"), h.get("q"), spec=h if ("qf" in h or "decks" in h or "Tk" in h) else None,
                      Lh=h.get("L"), d_mm=h.get("d_mm"))
    rel = [relief_row(xc + u, yc + v, dd * 1000, xc + u, 0.0, yc + v, (0, 1, 0), L_face + 0.1)
           for (u, v, dd) in cut.relief]
    res.relief = pd.DataFrame(rel, columns=["x", "y", "d_mm", "X0", "Y0", "Z0", "ux", "uy", "uz", "L"])
    res.sources = [(r["x"], r["y"]) for r in rel] if rel else [(xc, yc)]

    # contorno
    off = o.contour_offset
    cpoly = orient(s.polygon.buffer(-off, join_style=2), 1.0) if off > 0 else s.polygon
    spring_c = min(s.springline, cpoly.bounds[3] - 0.02)
    chains = tunnel_chains(cpoly, spring_c)
    fl = {"corona": 1.0, "der": 1.0, "izq": 1.0, "ayudas": 1.0} | (o.f_lado or {})
    if any(v != 1 for v in fl.values()):
        for k, t in (("corona", "corona"), ("izq", "hastial izquierdo"), ("der", "hastial derecho"), ("ayudas", "ayudas (solo carga)")):
            lg.add("5. Contorno — familias de juntas", f"Factor por juntas, {t}", "f_j", fl[k], "", "ángulo entre la junta y el contorno; criterio editable")
    contour_pts = []
    if "corona" in chains:
        ch = chains["corona"]
        n = max(2, math.ceil(ch.length / (S_cor * fl["corona"])) + 1)
        for x, y, tx, ty in sample_chain(ch, n, True):
            add_face_hole("Corona", x, y, ty * math.sin(gam), -tx * math.sin(gam), Bp_cor, ch.length / (n - 1), fc=fl["corona"])
            contour_pts.append((x, y))
    if "piso" in chains:
        ch = chains["piso"]
        n = max(3, N_arr) if not o.narrow else max(2, min(N_arr, math.ceil(ch.length / max(Bp_arr, 0.3)) + 1))
        for x, y, tx, ty in sample_chain(ch, n, True):
            add_face_hole("Arrastre", x, y, 0.0, -math.sin(gam), Bp_arr, ch.length / max(n - 1, 1))
            contour_pts.append((x, y))
    S_h = (S_cor if controlled else 1.1 * Bp_h) if konya else 1.25 * max(Bp_h, 0.3)
    for side in ("der", "izq"):
        if side in chains:
            ch = chains[side]
            n_int = max(0, math.ceil(ch.length / (S_h * fl[side])) - 1)
            for x, y, tx, ty in sample_chain(ch, n_int, False):
                add_face_hole("Hastiales", x, y, ty * math.sin(gam), -tx * math.sin(gam), Bp_h,
                              ch.length / (n_int + 1), fc=fl[side])
                contour_pts.append((x, y))
    cun = None
    if o.cuneta:
        sg = 1.0 if o.cuneta_side == "Derecha" else -1.0
        x_w = s.polygon.bounds[2] if sg > 0 else -s.polygon.bounds[0]      # hastial a nivel del piso
        floor_pts = [c for c in s.polygon.exterior.coords if abs(c[1]) < 1e-6]
        if floor_pts:
            x_w = max(sg * c[0] for c in floor_pts)
        cw, cd = o.cuneta_w, o.cuneta_d
        from shapely.geometry import box as _box
        cun = _box(min(sg * (x_w - cw), sg * x_w), -cd, max(sg * (x_w - cw), sg * x_w), 0.0)
        n_c = max(1, math.ceil(cw / 0.50 - 1e-9))
        xs_c = [sg * (x_w - cw * (k + 0.5) / n_c) for k in range(n_c)]
        yc_c = -cd + min(off, cd / 2)
        for xk in xs_c:
            add_face_hole("Cuneta", xk, yc_c, 0.0, -math.sin(gam), cd, cw / n_c)
        Fcn = "6. Cuneta"
        lg.add(Fcn, "Cuneta de drenaje", "a × h", f"{cw:.2f} × {cd:.2f}", "m",
               f"junto al hastial {o.cuneta_side.lower()}, bajo el nivel del piso")
        lg.add(Fcn, "Taladros de cuneta", "n", n_c, "", "1 por cada 0.50 m de ancho; carga y taco como el arrastre")
        lg.add(Fcn, "Altura de la boca", "y", yc_c, "m", "sobre el fondo de la cuneta (igual separación que el contorno)")
        lg.add(Fcn, "Área adicional de la sección", "A_c", cw * cd, "m²")
        if cw > 0.8 or cd > 0.6:
            res.warnings.append("Cuneta de más de 0.8 m de ancho o 0.6 m de profundidad: verifique el burden de sus "
                                "taladros (se calculan con la carga del arrastre).")
    existing = [(r["x"], r["y"]) for r in rows]
    d_ring = (max(Bp_h, 0.25) + max(Bp_cor, 0.25)) / 2
    helpers = fill_helpers(s.polygon, cpoly, opening, existing, [(r["x"], r["y"]) for r in rel], Bprod,
                           o.SB_prod, d_ring, floor_cut=max(Bp_arr, 0.25) + off, center=(xc, yc),
                           mirror_axis=xc if abs(xc) < 1e-9 else None)
    for (x, y) in helpers:
        dx, dy = x - xc, y - yc
        z = "Ayuda de corona" if dy >= abs(dx) * 0.8 else "Ayuda de arrastre" if -dy >= abs(dx) * 0.8 \
            else "Ayuda de hastiales"
        add_face_hole(z, x, y, 0.0, 0.0, Bprod, o.SB_prod * Bprod, fc=fl.get("ayudas", 1.0))
    res.holes = finalize_holes(rows, ZONES)
    charge_warnings(res)
    res.zone_order = [z for z in ZONES if z in set(res.holes.zona)]
    res.zone_colors = colors_for(ZONES)
    res.simultaneous = set(cut.simultaneous) | ({"Corona"} if controlled else set())
    n_tot = len(res.holes) + len(res.relief)
    if o.narrow or s.area < 6:
        if n_tot > 1.4 * Npred:
            res.warnings.append(f"La malla tiene {n_tot} perforaciones y el predimensionamiento del libro da "
                                f"≈ {Npred:.0f}: revise el tipo de cuele o el burden.")
    if cdet.get("warn"):
        res.warnings.append(cdet["warn"])
    if "lc" in cdet:
        hc = [r for r in rows if isinstance(r.get("espaciadores"), list)]
        m_c, m_e = log_cartridge_column(lg, "5. Contorno — carguío con cartuchos", cdet, o.contour_charge, exc,
                                        drill.d1_mm, hc, o.cord, o.cord_gm, res.warnings)
        cdet["cord_m"], cdet["esp_m"] = m_c, m_e
    fmin, fmax = factor_carga_tabla(s.area, rock.RMR)
    a_cun = o.cuneta_w * o.cuneta_d if o.cuneta else 0.0
    vol = (s.area + a_cun) * adv
    fc = res.holes.kg.sum() / vol
    lg.add("7. Verificación", "Factor de carga resultante", "FC", fc, "kg/m³", f"Tabla 08 (Carpio): {fmin}–{fmax}")
    if fc > 1.3 * fmax:
        res.warnings.append(f"Factor de carga {fc:.2f} kg/m³ por encima del rango de la Tabla 08 ({fmin}–{fmax}).")
    out_poly = s.polygon.union(cun) if cun is not None else s.polygon
    out_poly = out_poly if out_poly.geom_type == "Polygon" else s.polygon
    res.view2d = dict(kind="face", outline=list(out_poly.exterior.coords),
                      openings=[(sname, list(affinity.translate(_sec_poly(sec), xc, yc).exterior.coords))
                                for sname, sec in [(sc["name"], sc) for sc in cut.sections]]
                      if cut.sections else [("Cuele", list(opening.exterior.coords))],
                      xlabel="Ancho (m)", ylabel="Altura (m)", dims=(A, s.height))
    if cun is not None:
        res.view2d["cuneta"] = (cun.bounds[0], cun.bounds[2], cun.bounds[1])
    res.scene3d = dict(kind="tunnel", outline=list(out_poly.exterior.coords), advance=adv)
    res.summary = summary_common(res, vol, rock.rho, cost, extra={"Avance por disparo (m)": adv,
                                                                   "Área de la sección (m²)": s.area + a_cun})
    if o.cuneta:
        res.summary["Área de la cuneta (m²)"] = a_cun
        res.summary["Taladros de cuneta"] = int((res.holes.zona == "Cuneta").sum())
    add_cord_cost(res.summary, cdet.get("cord_m", 0.0), cdet.get("esp_m", 0.0), cost, vol, rock.rho, adv)
    res.frag = dict(B=Bprod, S=o.SB_prod * Bprod, q=q0, Lc=Lc, H=L_face, d_mm=drill.d1_mm, W=F,
                    rws=exm.rws * 100, modo="optimizar", B_limit=Bp_limit, zona="ayudas (producción)")
    return res


def _sec_poly(sec):
    from shapely.geometry import Polygon
    import math as m
    return Polygon([(sec["dist"] * m.cos(m.radians(sec["rot"] + 90 * k)),
                     sec["dist"] * m.sin(m.radians(sec["rot"] + 90 * k))) for k in range(4)])


def _cart_diam(ex: Explosive):
    from .common import CARTRIDGES
    return CARTRIDGES.get(ex.cart, (0.03175, 0.3))[0]
