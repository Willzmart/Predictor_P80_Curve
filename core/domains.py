"""Macizo rocoso por dominios en producción: mineral, caja techo, caja piso y roca del techo (corona).

Cada dominio tiene sus propiedades (σt, E, Vp o Q, densidad) y, con ellas, su VPP crítica σt·Vp/E (curso de
taladros largos, sesión 08). Con el modelo de Holmberg–Persson de la app (PPV = K·[q/r·(atan(L2/r) − atan(L1/r))]^α)
se calcula, para la carga de cada taladro de borde, el radio hasta el que se alcanza el umbral de sobrerotura de la
caja (n × VPP crítica; n = 4 por defecto, como el umbral de rotura de la plantilla del curso). La sobrerotura del
taladro es ese radio menos su distancia efectiva al contacto (distancia geométrica − emboquille − desviación·s), y
la sobrerotura equivalente de la pared (ELOS, Clark y Pakalnis) es el promedio en la fila de borde.

Dilución (por metro de corrida): Σ ELOS_i·L_pared_i·ρ_i / (A_mineral·ρ_mineral + Σ ELOS_i·L_pared_i·ρ_i).
Ley diluida = ley · t_mineral / (t_mineral + t_estéril).

Medidas de control en los taladros de borde: factor de carga manual o automático (reduce la carga lineal en
taladros paralelos al contacto o recorta la carga del extremo que se acerca al contacto en abanicos, hasta que la
sobrerotura estimada no supere el ELOS objetivo).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .common import Rock

EDGE_MODES = ["Sin ajuste", "Factor manual en taladros de borde", "Automático (ELOS objetivo)"]
GRADE_UNITS = ["g/t", "%", "oz/t"]
EDGE_TECH = ["Reducción de la carga lineal (sin especificar)", "String loading (emulsión a granel)",
             "Tubo de PVC desacoplado", "Cargas seccionadas (decks inertes)"]
PVC_ID_MM = {"1\"": 26.6, "1 1/4\"": 35.1, "1 1/2\"": 40.9, "2\"": 52.5, "2 1/2\"": 62.7}   # Ø interior SCH 40


@dataclass
class DomainOptions:
    on: bool = True
    hw: Rock = field(default_factory=lambda: Rock(RMR=40, UCS=45, rho=2.70, Q=0.6, E=20.0, sigma_t=4.0))
    fw: Rock = field(default_factory=lambda: Rock(RMR=55, UCS=80, rho=2.70, Q=3.0, E=35.0, sigma_t=7.0))
    back: Rock | None = None          # roca del techo / corona (abanicos ascendentes)
    hw_side: float = -1.0             # cuerpos verticales y abanicos: caja techo al lado −y (−1) o +y (+1)
    K: float = 700.0                  # Holmberg–Persson
    alpha: float = 0.7
    n_ob: float = 4.0                 # umbral de sobrerotura = n × VPP crítica
    grade: float = 0.0
    grade_unit: str = GRADE_UNITS[0]
    edge_mode: str = EDGE_MODES[0]
    edge_factor: float = 0.6
    elos_target: float = 0.3
    edge_tech: str = EDGE_TECH[0]     # cómo se logra la carga reducida en los taladros de borde
    string_min: float = 0.30          # string loading: fracción mínima de la carga plena que deja el equipo
    pvc: str = "1 1/2\""              # tubo de PVC (Ø nominal)
    deck_len: float = 1.5             # cargas seccionadas: longitud de cada carga (m)
    # cámaras y pilares
    floor: Rock | None = None         # roca del piso (None = mineral)
    roof_waste: bool = True           # el techo es estéril (diluye) o mineral
    floor_waste: bool = False         # el piso es estéril (diluye) o mineral
    depth: float = 200.0              # profundidad bajo superficie (m)
    h_head: float = 4.0               # altura de la galería piloto sobre el banco (m): techo a Hb + h_head
    esr: float = 3.0                  # Barton: labores mineras temporales 3–5
    K_hg: float = 133.0               # Hedley y Grant (MPa)
    rho_over: float = 2.7             # densidad media del recubrimiento (t/m³)


def ppv_hp(q, Lc, r, K, alpha):
    """PPV (mm/s) a la distancia perpendicular r del centro de una carga de longitud Lc y carga lineal q."""
    r = max(r, 1e-3)
    return K * (q / r * 2 * math.atan(Lc / (2 * r))) ** alpha


def damage_radius(q, Lc, ppv_lim, K, alpha, rmax=200.0):
    """Distancia a la que la PPV de Holmberg–Persson baja a ppv_lim (bisección)."""
    if q <= 0 or Lc <= 0:
        return 0.0
    if ppv_hp(q, Lc, rmax, K, alpha) >= ppv_lim:
        return rmax
    lo, hi = 1e-3, rmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ppv_hp(q, Lc, mid, K, alpha) > ppv_lim:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def contacts(o, methods, dom: DomainOptions, ore: Rock):
    """Contactos del tajeo en la sección (y, z): caja techo, caja piso y techo. Devuelve la lista de contactos y
    el área de mineral por metro de corrida."""
    m = o.method
    W = o.width
    out = []
    if m in (methods[4], methods[5]):     # cámaras y pilares: paredes = pilares (mineral), techo y piso
        Hb = o.height
        W = o.room
        left, right = ((-W / 2, Hb), (-W / 2, 0.0)), ((W / 2, Hb), (W / 2, 0.0))
        center = (0.0, Hb / 2)
        area = W * Hb
        roof = dom.back or ore
        flo = dom.floor or ore
        zt = Hb + dom.h_head
        out = [dict(name="Pilar izquierdo", rock=ore, a=left[0], b=left[1], color="#ff7f0e", dilutes=False),
               dict(name="Pilar derecho", rock=ore, a=right[0], b=right[1], color="#ff7f0e", dilutes=False),
               dict(name="Techo" + (" (estéril)" if dom.roof_waste else " (mineral)"), rock=roof, a=(-W / 2, zt),
                    b=(W / 2, zt), color="#8c564b", dilutes=dom.roof_waste),
               dict(name="Piso" + (" (estéril)" if dom.floor_waste else " (mineral)"), rock=flo, a=(-W / 2, 0.0),
                    b=(W / 2, 0.0), color="#7f7f7f", dilutes=dom.floor_waste, no_inside=True)]
        return _finish_contacts(out, center), area, center
    if m in (methods[6], methods[7]):     # corte y relleno: tajada de potencia W y altura h sobre el relleno
        hs = o.height
        left, right = ((-W / 2, hs), (-W / 2, 0.0)), ((W / 2, hs), (W / 2, 0.0))
        hw_left = dom.hw_side < 0
        center = (0.0, hs / 2)
        area = W * hs
        out.append(dict(name="Techo de la tajada (mineral)", rock=ore, a=(-W / 2, hs), b=(W / 2, hs),
                        color="#8c564b", dilutes=False))
    elif m == methods[2]:
        z_lo = -o.down_h if o.fan_type != "Ascendente" else 0.0
        z_top = o.drift_h + (o.up_h if o.fan_type != "Descendente" else 0.0)
        left, right = ((-W / 2, z_top), (-W / 2, z_lo)), ((W / 2, z_top), (W / 2, z_lo))
        hw_left = dom.hw_side < 0
        center = (0.0, 0.5 * (z_top + z_lo))
        area = W * (z_top - z_lo)
        if o.fan_type != "Descendente" and dom.back is not None:
            out.append(dict(name="Techo (corona)", rock=dom.back, a=(-W / 2, z_top), b=(W / 2, z_top), color="#8c564b"))
    elif m == methods[9]:                 # taladros largos desde galerías: la sección real de la veta
        from .produccion import veta
        H = o.height
        c, _, wh, _ = veta(o)
        yt, yb = c * H / 2, -c * H / 2
        left, right = ((yt - wh / 2, H), (yb - wh / 2, 0.0)), ((yt + wh / 2, H), (yb + wh / 2, 0.0))
        hw_left = c > 0 if abs(c) > 0.02 else (dom.hw_side < 0)
        center, area = (0.0, H / 2), wh * H
    else:
        H = o.height
        dip = o.dip_deg if m in (methods[0], methods[1]) else 90.0
        sh = o.dip_side * H / math.tan(math.radians(dip)) if dip < 89.99 else 0.0
        left, right = ((-W / 2, H), (-W / 2 - sh, 0.0)), ((W / 2, H), (W / 2 - sh, 0.0))
        hw_left = (o.dip_side > 0) if dip < 89.99 else (dom.hw_side < 0)
        center = (-sh / 2, H / 2)
        area = W * H
    hw, fw = (left, right) if hw_left else (right, left)
    out = [dict(name="Caja techo", rock=dom.hw, a=hw[0], b=hw[1], color="#d62728"),
           dict(name="Caja piso", rock=dom.fw, a=fw[0], b=fw[1], color="#9467bd")] + out
    return _finish_contacts(out, center), area, center


def _finish_contacts(out, center, dom=None):
    for c in out:
        a, b = np.array(c["a"], float), np.array(c["b"], float)
        t = b - a
        Lw = float(np.linalg.norm(t))
        n = np.array([-t[1], t[0]]) / Lw
        if np.dot(np.array(center) - a, n) < 0:
            n = -n
        c.setdefault("dilutes", True)
        c.update(n=n, Lw=Lw, ppv_c=c["rock"].ppv_crit)
    return out


def _dist(row, c, s, o):
    y = row["Y0"] + row["uy"] * s
    if o.method.startswith("Taladros largos desde"):              # la veta se aparta de la galería al avanzar
        from .produccion import veta
        y -= veta(o)[1] * (row["X0"] + row["ux"] * s)
    z = row["Z0"] + row["uz"] * s
    d = float(np.dot(np.array([y, z]) - np.array(c["a"]), c["n"]))
    return d, d - (o.e_coll + o.alpha * s)


def _hole_vs(row, c, o):
    """Distancia mínima (sin y con desviación) de las cargas del taladro al contacto y la carga más cercana."""
    best = None
    for s0, s1, q in row["cargas"]:
        for s in (s0, s1):
            d, de = _dist(row, c, s, o)
            if best is None or de < best[1]:
                best = (d, de, q, s1 - s0, s0, s1)
    return best


def _analyze(rows, cons, o, dom, S_med):
    res = []
    for c in cons:
        info = []
        for k, r in enumerate(rows):
            if not r["cargas"]:
                continue
            b = _hole_vs(r, c, o)
            if b is not None:
                info.append((k,) + b)
        if not info:
            res.append(dict(c=c, edge=[], elos=0.0, inside=0, under=False, dmin=np.nan))
            continue
        dmin = min(i[1] for i in info)
        # fila de borde: en cada fila / anillo (grupo), los taladros más cercanos al contacto
        groups = {}
        for i in info:
            groups.setdefault(rows[i[0]].get("grupo", 0), []).append(i)
        edge = []
        for g in groups.values():
            gm = min(i[1] for i in g)
            if gm <= dmin + 1.5 * S_med:
                edge += [i for i in g if i[1] <= gm + 0.5 * S_med]
        obs = []
        for k, d, de, q, Lc, s0, s1 in edge:
            R = damage_radius(q, Lc, c["thr"], dom.K, dom.alpha)
            obs.append(max(0.0, R - de))
        inside = sum(1 for i in info if i[1] < -1e-3)
        res.append(dict(c=c, edge=[i[0] for i in edge], elos=float(np.mean(obs)) if obs else 0.0, inside=inside,
                        dmin=dmin, obs=obs, info=edge))
    return res


def _recalc(row, w_cart):
    row["kg"] = float(sum((s1 - s0) * q for s0, s1, q in row["cargas"]))
    row["n_cart"] = int(max(1, round(row["kg"] / w_cart))) if (w_cart and row["kg"] > 0) else 0
    if row["cargas"]:
        row["primer_s"] = max(s1 for _, s1, _ in row["cargas"]) - 0.12


def pvc_factor(dom, D_mm):
    d = PVC_ID_MM.get(dom.pvc, 40.9)
    return min(1.0, (d / D_mm) ** 2), d


def _realize(r, f, dom, o, c, auto):
    """Materializa la carga reducida (fracción f de la plena) del taladro de borde con la técnica elegida.
    auto = (q pleno, distancia admisible) en el modo automático. Devuelve 1 si no se alcanza el objetivo."""
    tech = dom.edge_tech
    D_mm = r.get("d_mm", 64.0)
    miss = 0
    if tech == EDGE_TECH[1]:                       # string loading
        fe = max(f, dom.string_min)
        miss = int(f < dom.string_min - 1e-6)
        r["cargas"] = [(x0, x1, qq * fe) for x0, x1, qq in r["cargas"]]
        r["tecnica"] = f"String loading {100 * fe:.0f} %"
    elif tech == EDGE_TECH[2]:                     # tubo de PVC
        fe, d = pvc_factor(dom, D_mm)
        miss = int(fe > f + 1e-6) if auto else 0
        r["cargas"] = [(x0, x1, qq * fe) for x0, x1, qq in r["cargas"]]
        r["tecnica"] = f"PVC {dom.pvc} (Ø int. {d:.0f} mm, {100 * fe:.0f} %)"
        r["pvc_m"] = sum(x1 - x0 for x0, x1, _ in r["cargas"])
    elif tech == EDGE_TECH[3]:                     # cargas seccionadas
        lc = dom.deck_len
        if auto:
            q, allow = auto
            Lmax = max(x1 - x0 for x0, x1, _ in r["cargas"])
            if damage_radius(q, min(lc, Lmax), c["thr"], dom.K, dom.alpha) > allow:
                lo, hi = 0.3, min(lc, Lmax)
                if damage_radius(q, lo, c["thr"], dom.K, dom.alpha) > allow:
                    lc, miss = lo, 1
                else:
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        if damage_radius(q, mid, c["thr"], dom.K, dom.alpha) > allow:
                            hi = mid
                        else:
                            lo = mid
                    lc = lo
            gap = max(0.3, lc * (1 / max(f, 0.15) - 1))
        else:
            gap = max(0.3, lc * (1 / max(f, 0.15) - 1))
        new, tac = [], []
        for x0, x1, qq in r["cargas"]:
            s1 = x1
            while s1 - x0 > 0.25:
                s0 = max(x0, s1 - lc)
                if new and s1 - s0 < 0.5 * lc:       # sobrante muy corto junto al taco: no se carga
                    tac.append((x0, s1))
                    break
                new.append((s0, s1, qq))
                if s0 - gap > x0 + 0.25:
                    tac.append((s0 - gap, s0))
                s1 = s0 - gap
        r["cargas"] = sorted(new)
        r["tacos"] = list(r.get("tacos") or []) + tac
        fe = sum(b - a for a, b, _ in new) / max(1e-6, sum(x1 - x0 for x0, x1, _ in new) + sum(b - a for a, b in tac))
        r["tecnica"] = f"Decks de {lc:.2f} m cada {lc + gap:.2f} m"
    else:
        r["cargas"] = [(x0, x1, qq * f) for x0, x1, qq in r["cargas"]]
        r["tecnica"] = f"q × {f:.2f}"
    return miss


def _mitigate(rows, an, o, dom, w_cart):
    """Ajusta la carga de los taladros de borde. Devuelve el n° de taladros ajustados y los que no alcanzan."""
    done, short = set(), 0
    for a in an:
        c = a["c"]
        for k, d, de, q, Lc, s0, s1 in a.get("info", []):
            if k in done:
                continue
            r = rows[k]
            if dom.edge_mode == EDGE_MODES[1]:
                short += _realize(r, dom.edge_factor, dom, o, c, None)
                _recalc(r, w_cart)
                done.add(k)
                continue
            allow = de + dom.elos_target
            if damage_radius(q, Lc, c["thr"], dom.K, dom.alpha) <= allow:
                continue
            ds = [_dist(r, c, s, o)[1] for s in (s0, s1)]
            if abs(ds[1] - ds[0]) < 0.3:            # taladro paralelo al contacto: bajar la carga lineal
                lo, hi = 0.15, 1.0
                if damage_radius(lo * q, Lc, c["thr"], dom.K, dom.alpha) > allow:
                    f = lo
                    short += 1
                else:
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        if damage_radius(mid * q, Lc, c["thr"], dom.K, dom.alpha) > allow:
                            hi = mid
                        else:
                            lo = mid
                    f = lo
                short += _realize(r, f, dom, o, c, (q, allow))
            else:                                   # abanico: recortar la carga del extremo cercano al contacto
                L0 = sum(x1 - x0 for x0, x1, _ in r["cargas"])
                new = []
                for x0, x1, qq in r["cargas"]:
                    R = damage_radius(qq, x1 - x0, c["thr"], dom.K, dom.alpha)
                    need = R - dom.elos_target
                    e0, e1 = _dist(r, c, x0, o)[1], _dist(r, c, x1, o)[1]
                    if min(e0, e1) >= need:
                        new.append((x0, x1, qq))
                        continue
                    if max(e0, e1) <= need:
                        continue
                    sc = x0 + (need - e0) / (e1 - e0) * (x1 - x0)
                    new.append((sc, x1, qq) if e0 < e1 else (x0, sc, qq))
                kept = sum(x1 - x0 for x0, x1, _ in new)
                if kept < 0.3 * L0:                 # no recortar más del 70 %: se baja la carga lineal
                    short += 1
                    new = [(x0, x1, qq * 0.5) for x0, x1, qq in r["cargas"]]
                r["cargas"] = new
            _recalc(r, w_cart)
            done.add(k)
    return len(done), short


def apply_domains(rows, o, methods, dom: DomainOptions, ore: Rock, w_cart, lg, warnings):
    """Analiza (y, si se pide, ajusta) los taladros de borde frente a cada contacto. Marca la columna 'borde' en
    los taladros y devuelve el resumen para vistas, memoria y PDF."""
    cons, area, center = contacts(o, methods, dom, ore)
    for c in cons:
        c["thr"] = dom.n_ob * c["ppv_c"]
    Ss = [r.get("S") for r in rows if r.get("S") == r.get("S") and r.get("S")]
    S_med = float(np.median(Ss)) if Ss else 1.5
    an0 = _analyze(rows, cons, o, dom, S_med)
    n_adj, n_short = 0, 0
    if dom.edge_mode != EDGE_MODES[0]:
        n_adj, n_short = _mitigate(rows, an0, o, dom, w_cart)
    an = _analyze(rows, cons, o, dom, S_med) if n_adj else an0
    for r in rows:
        r["borde"] = ""
    for a in an:
        for k in a["edge"]:
            rows[k]["borde"] = (rows[k]["borde"] + " · " if rows[k]["borde"] else "") + a["c"]["name"]
    F = "2c. Macizo por dominios"
    lg.add(F, "Mineral: VPP crítica", "VPP_c", ore.ppv_crit, "mm/s",
           f"σt·Vp/E = {ore.st:.1f}·{ore.Vp:.0f}/{ore.E:.0f}; ρ = {ore.rho:.2f} t/m³")
    lg.add(F, "Modelo de vibración", "—", f"Holmberg–Persson K = {dom.K:.0f}, α = {dom.alpha:.2f}", "",
           f"umbral de sobrerotura = {dom.n_ob:.1f} × VPP crítica de cada roca")
    parte = min(1.0, o.veta_m / o.width) if getattr(o, "veta_m", None) else 1.0      # tajeo más ancho que la veta: el resto es caja que se rompe a propósito
    rho_c = sum(c["rock"].rho for c in cons[:2]) / 2
    t_ore, t_plan = area * parte * ore.rho, area * (1 - parte) * rho_c
    t_w, tab = t_plan, []
    for a, a0 in zip(an, an0):
        c = a["c"]
        rk = c["rock"]
        lg.add(F, f"{c['name']}: VPP crítica / umbral", "—", f"{c['ppv_c']:,.0f} / {c['thr']:,.0f}", "mm/s",
               f"σt = {rk.st:.1f} MPa, Vp = {rk.Vp:.0f} m/s, E = {rk.E:.0f} GPa, ρ = {rk.rho:.2f} t/m³")
        lg.add(F, f"{c['name']}: distancia mínima de la carga al contacto", "d_ef", a["dmin"], "m",
               "geométrica − emboquille − desviación·s")
        lg.add(F, f"{c['name']}: taladros de borde", "n", len(a["edge"]), "",
               "en cada fila / anillo, los más cercanos al contacto")
        if dom.edge_mode != EDGE_MODES[0]:
            lg.add(F, f"{c['name']}: ELOS sin ajuste", "ELOS₀", a0["elos"], "m", "")
        lg.add(F, f"{c['name']}: sobrerotura equivalente", "ELOS", a["elos"], "m",
               "promedio de (radio de sobrerotura − d_ef) en la fila de borde")
        tw = a["elos"] * c["Lw"] * rk.rho if c["dilutes"] else 0.0
        t_w += tw
        tab.append([c["name"], f"{c['ppv_c']:,.0f}", f"{c['thr']:,.0f}", f"{a['dmin']:.2f}", len(a["edge"]),
                    f"{a0['elos']:.2f}", f"{a['elos']:.2f}", f"{tw:.1f}" if c["dilutes"] else "no diluye"])
        if not c["dilutes"]:
            eff = ("adelgaza el pilar (ver FS)" if c["name"].startswith("Pilar") else
                   "daño bajo la cota del piso" if c["name"].startswith("Piso") else
                   "daño al techo de trabajo (mineral de la siguiente tajada)")
            lg.add(F, f"{c['name']}: efecto", "—", eff, "", "es mineral: no diluye")
        if a["inside"] and not c.get("no_inside"):
            warnings.append(f"{a['inside']} taladro(s) tienen carga dentro de la {c['name'].lower()} considerando la "
                            f"desviación: retírelos del contacto o controle la desviación.")
        if a["elos"] > 0.5 and not c["dilutes"]:
            if c["name"].startswith("Pilar"):
                warnings.append(f"{c['name']}: sobrerotura estimada de {a['elos']:.2f} m: adelgaza el pilar; use voladura "
                                f"controlada (carga reducida o desacoplada) en los taladros junto a los pilares.")
            elif c["name"].startswith("Piso"):
                warnings.append(f"{c['name']}: daño estimado de {a['elos']:.2f} m bajo la cota del piso: reduzca la "
                                f"sobreperforación o la carga de fondo (modo automático).")
            else:
                warnings.append(f"{c['name']}: daño estimado de {a['elos']:.2f} m sobre el techo de trabajo: use taco de "
                                f"fondo o recorte la carga en el extremo de los taladros (modo automático) y refuerce el "
                                f"sostenimiento.")
        elif a["elos"] > 0.5:
            warnings.append(f"{c['name']}: sobrerotura estimada de {a['elos']:.2f} m (ELOS > 0.5 m): reduzca la carga de "
                            f"los taladros de borde, aléjelos del contacto o use un diámetro menor.")
        if c["name"].startswith("Caja") and a["info"]:
            br = [damage_radius(q, Lc, dom.n_ob * ore.ppv_crit, dom.K, dom.alpha) for _, d, de, q, Lc, *_ in a["info"]]
            if min(i[1] for i in a["info"]) > max(br) + 1e-6:
                warnings.append(f"{c['name']}: la fila de borde no alcanza a romper hasta el contacto (radio de rotura "
                                f"{max(br):.2f} m): riesgo de mineral pegado a la pared (subrotura).")
    dil = t_w / (t_ore + t_w) if (t_ore + t_w) > 0 else 0.0
    lg.add(F, "Mineral por metro de corrida", "t_m", t_ore, "t/m", "área de mineral de la sección × ρ")
    if t_plan > 0:
        lg.add(F, "Estéril por abrir más que la veta", "t_p", t_plan, "t/m", f"potencia {o.veta_m:.2f} m en un tajeo de {o.width:.2f} m")
        lg.add(F, "Dilución planeada", "D_p", 100 * t_plan / (t_ore + t_plan), "%", "t_p / (t_m + t_p)")
    lg.add(F, "Estéril total" if t_plan > 0 else "Estéril por sobrerotura", "t_e", t_w, "t/m", "Σ ELOS·L_pared·ρ_caja" + (" + t_p" if t_plan > 0 else ""))
    lg.add(F, "Dilución estimada", "D", 100 * dil, "%", "t_e / (t_m + t_e)")
    g_dil = dom.grade * (1 - dil) if dom.grade else None
    if g_dil is not None:
        lg.add(F, "Ley diluida", "ley", g_dil, dom.grade_unit, f"ley in situ {dom.grade:.2f} {dom.grade_unit} × (1 − D)")
    if n_adj:
        lg.add(F, "Taladros de borde con carga ajustada", "n", n_adj, "", dom.edge_mode)
        lg.add(F, "Técnica de carguío en el borde", "—", dom.edge_tech, "", "fila de borde paralela al contacto")
        techs = sorted({r["tecnica"] for r in rows if r.get("tecnica")})
        if techs:
            lg.add(F, "Carga resultante en el borde", "—", "; ".join(techs[:4]), "",
                   "abanicos: además se recorta el extremo cercano al contacto")
        if dom.edge_tech == EDGE_TECH[1]:
            if not getattr(o, "_ex_bulk_em", True):
                warnings.append("String loading requiere emulsión a granel bombeada (no ANFO ni cartuchos).")
        pvc_m = sum(r.get("pvc_m", 0.0) for r in rows)
        if pvc_m:
            lg.add(F, "Tubo de PVC en los taladros de borde", "L_pvc", pvc_m, "m", "longitud cargada desacoplada")
        nd = sum(1 for r in rows if str(r.get("tecnica", "")).startswith("Decks"))
        if nd:
            Dm = np.median([r.get("d_mm", 64.0) for r in rows]) / 1000
            lcs = [b - a for r in rows if str(r.get("tecnica", "")).startswith("Decks") for a, b, _ in r["cargas"]]
            if lcs and min(lcs) / Dm < 8:
                warnings.append(f"Hay cargas seccionadas de {min(lcs):.2f} m (L/D = {min(lcs) / Dm:.0f}): muy cortas "
                                "para romper bien; aumente la longitud de cada carga o use string loading.")
    if n_short:
        warnings.append(f"{n_short} taladro(s) de borde no llegan al ELOS objetivo ni con la carga mínima: aléjelos del "
                        f"contacto o reduzca el diámetro.")
    rp = None
    if o.method in (methods[4], methods[5]):
        rp = pillar_roof(o, dom, ore, an, lg, warnings)
    return dict(rp=rp, base=base_dilucion(an, cons, o, dom, ore, t_ore, t_plan), contacts=[dict(name=a["c"]["name"], a=a["c"]["a"], b=a["c"]["b"], n=list(a["c"]["n"]),
                               color=a["c"]["color"], elos=a["elos"], elos0=a0["elos"], ppv_c=a["c"]["ppv_c"],
                               thr=a["c"]["thr"]) for a, a0 in zip(an, an0)],
                dilution=dil, t_ore=t_ore, t_waste=t_w, t_plan=t_plan, dil_plan=t_plan / (t_ore + t_plan) if t_plan else 0.0, grade=dom.grade, grade_dil=g_dil, unit=dom.grade_unit,
                table=tab, n_adj=n_adj, ore_ppv=ore.ppv_crit, n_ob=dom.n_ob,
                pvc_m=sum(r.get("pvc_m", 0.0) for r in rows))


def domain_shapes(dinfo, band=2.0, kz=1.0):
    """Polígonos de las cajas (franja exterior a cada contacto) y líneas de sobrerotura (contacto desplazado
    ELOS hacia afuera), en coordenadas de la sección (y, z·kz)."""
    regs, obs = [], []
    for c in dinfo["contacts"]:
        a, b, n = np.array(c["a"]), np.array(c["b"]), -np.array(c["n"])
        poly = [a, b, b + n * band, a + n * band, a]
        regs.append(([p[0] for p in poly], [p[1] * kz for p in poly], c["name"], c["color"]))
        if c["elos"] > 1e-3:
            p, q = a + n * c["elos"], b + n * c["elos"]
            obs.append(([p[0], q[0]], [p[1] * kz, q[1] * kz], f"Sobrerotura {c['name'].lower()} ({c['elos']:.2f} m)",
                        c["color"]))
    return regs, obs


def _lunder_pakalnis(ucs, w, h):
    """Lunder y Pakalnis (1997). Para pilares muy esbeltos (w/h ≤ 0.25) log(w/h + 0.75) ≤ 0: el confinamiento
    medio es nulo (Cpav = 0, κ = 0) y la resistencia queda en 0.44·σci·0.68."""
    r = max(w / h, 1e-3)
    base = math.log10(r + 0.75)
    cpav = 0.46 * base ** (1.4 / r) if base > 0 else 0.0
    cpav = min(max(cpav, 0.0), 0.999)
    kappa = math.tan(math.acos((1 - cpav) / (1 + cpav)))
    return 0.44 * ucs * (0.68 + 0.52 * kappa)


def pillar_roof(o, dom, ore, an, lg, warnings):
    """Pilares cuadrados por área tributaria (Hedley y Grant; Lunder y Pakalnis) con el ancho efectivo tras la
    sobrerotura, y abertura máxima del techo de Barton (2·ESR·Q^0.4) frente a la abertura real."""
    F = "2d. Cámaras y pilares: pilares y techo"
    el = [a["elos"] for a in an if a["c"]["name"].startswith("Pilar")]
    elos_p = float(np.mean(el)) if el else 0.0
    w, Wc = o.pillar, o.room
    hp = o.height + dom.h_head
    w_ef = max(w - 2 * elos_p, 0.1)
    gamma = dom.rho_over * 9.81 / 1000            # MN/m³
    sv = gamma * dom.depth
    out = {}
    lg.add(F, "Esfuerzo vertical in situ", "σv", sv, "MPa", f"γ·H = {gamma:.4f}·{dom.depth:.0f}")
    lg.add(F, "Pilar: ancho de diseño / altura", "w / h", f"{w:.2f} / {hp:.2f}", "m",
           f"altura = banco {o.height:.1f} + galería piloto {dom.h_head:.1f}")
    lg.add(F, "Sobrerotura media en los pilares", "ELOS_p", elos_p, "m", "de los taladros junto a los pilares")
    lg.add(F, "Ancho efectivo del pilar", "w_ef", w_ef, "m", "w − 2·ELOS_p")
    if w / hp < 0.5:
        warnings.append(f"Pilar muy esbelto (w/h = {w / hp:.2f} < 0.5): fuera del rango de calibración de Lunder–Pakalnis "
                        f"y Hedley–Grant; aumente el ancho del pilar o reduzca su altura.")
    rows = []
    for lab, ww in (("diseño", w), ("tras la voladura", w_ef)):
        sp = sv * ((ww + Wc + (w - ww)) / ww) ** 2      # el área tributaria no cambia; el pilar se adelgaza
        shg = dom.K_hg * ww ** 0.5 / hp ** 0.75
        slp = _lunder_pakalnis(ore.UCS, ww, hp)
        rows.append((lab, ww, sp, shg, slp))
        lg.add(F, f"Esfuerzo en el pilar ({lab})", "σp", sp, "MPa", "σv·((w + Wc)/w_ef)² (área tributaria)")
        lg.add(F, f"Resistencia Hedley–Grant ({lab})", "σs", shg, "MPa", f"K·w^0.5/h^0.75, K = {dom.K_hg:.0f} MPa")
        lg.add(F, f"Resistencia Lunder–Pakalnis ({lab})", "σs", slp, "MPa", f"0.44·σci·(0.68 + 0.52·κ), σci = {ore.UCS:.0f}")
        lg.add(F, f"FS del pilar ({lab})", "FS", f"{shg / sp:.2f} (H–G) · {slp / sp:.2f} (L–P)", "", "")
    fs_hg, fs_lp = rows[1][3] / rows[1][2], rows[1][4] / rows[1][2]
    out["FS pilar Hedley–Grant (diseño → tras voladura)"] = f"{rows[0][3] / rows[0][2]:.2f} → {fs_hg:.2f}"
    if fs_lp < 1.4 or fs_hg < 1.5:
        warnings.append(f"Pilar: FS tras la voladura {fs_hg:.2f} (Hedley–Grant) / {fs_lp:.2f} (Lunder–Pakalnis) por "
                        f"debajo de 1.5 / 1.4: use voladura controlada junto a los pilares o aumente su ancho.")
    roof = dom.back or ore
    wmax = 2 * dom.esr * max(roof.Q, 1e-3) ** 0.4
    w_real = Wc + 2 * elos_p
    lg.add(F, "Abertura máxima sin sostenimiento (Barton)", "W_máx", wmax, "m",
           f"2·ESR·Q^0.4; ESR = {dom.esr:.1f}, Q del techo = {roof.Q:.2f}")
    lg.add(F, "Abertura real de la cámara", "W_real", w_real, "m", "Wc + 2·ELOS_p")
    lg.add(F, "Abertura en la intersección", "√2·W_real", math.sqrt(2) * w_real, "m", "diagonal entre pilares")
    if w_real > wmax:
        warnings.append(f"Techo: abertura real {w_real:.1f} m mayor que la máxima sin sostenimiento ({wmax:.1f} m, "
                        f"Barton): instale sostenimiento sistemático o reduzca el ancho de la cámara.")
    elif math.sqrt(2) * w_real > wmax:
        warnings.append(f"Techo: en las intersecciones la abertura llega a {math.sqrt(2) * w_real:.1f} m (> {wmax:.1f} m): "
                        f"refuerce el sostenimiento en los cruces.")
    rec0 = 1 - w ** 2 / (w + Wc) ** 2
    rec1 = 1 - w_ef ** 2 / (w + Wc) ** 2
    lg.add(F, "Recuperación (diseño → efectiva)", "R", f"{100 * rec0:.1f} → {100 * rec1:.1f}", "%",
           "la sobrerotura de los pilares sube la recuperación pero los debilita")
    summ = {"Ancho efectivo del pilar (m)": w_ef, "FS pilar Hedley–Grant tras voladura": fs_hg,
            "FS pilar Lunder–Pakalnis tras voladura": fs_lp, "Abertura real de la cámara (m)": w_real,
            "Abertura máxima Barton (m)": wmax}
    return dict(summary=summ, w=w, w_ef=w_ef, elos_p=elos_p, rows=rows, wmax=wmax, w_real=w_real)


# ---------------------------------------------------------------- dilución por voladura: rango, distancia al contacto y calibración
def base_dilucion(an, cons, o, dom, ore, t_ore, t_plan):
    """Lo que hace falta para repetir el cálculo sin rehacer la malla. Por contacto y taladro de borde: carga lineal, longitud de
    carga, distancia de diseño al contacto y los dos errores de perforación (emboquille y desviación a esa profundidad)."""
    P = []
    for a in an:
        c = a["c"]
        h = [(q, Lc, d, o.e_coll, max(d - de - o.e_coll, 0.0)) for _, d, de, q, Lc, *_ in a.get("info", [])]
        P.append(dict(name=c["name"], ppv=c["ppv_c"], Lw=c["Lw"], rho=c["rock"].rho, diluye=c["dilutes"], h=np.array(h, float).reshape(-1, 5), elos=a["elos"], caja=c["name"].startswith("Caja")))
    return dict(P=P, K=dom.K, alpha=dom.alpha, n=dom.n_ob, ore=ore.ppv_crit, t_ore=t_ore, t_plan=t_plan)


def radio(q, Lc, ppv, K, alpha):
    """damage_radius para arreglos: despeja r de K·[q/r·2·atan(Lc/2r)]^α = ppv."""
    q, Lc, ppv = np.broadcast_arrays(*(np.asarray(v, float) for v in (q, Lc, ppv)))
    g = (ppv / K) ** (1 / alpha) / np.maximum(q, 1e-9)
    lo, hi = np.full(q.shape, 1e-3), np.full(q.shape, 200.0)
    for _ in range(45):
        m = np.sqrt(lo * hi)
        lejos = 2 * np.arctan(Lc / (2 * m)) / m > g
        lo, hi = np.where(lejos, m, lo), np.where(lejos, hi, m)
    return np.where((q <= 0) | (Lc <= 0), 0.0, np.sqrt(lo * hi))


def dilucion(b, elos):
    """(estéril t/m, D = estéril / (mineral + estéril), D' = estéril / mineral) para un ELOS por contacto. Admite arreglos en la primera dimensión."""
    tw = b["t_plan"] + sum(np.asarray(e, float) * p["Lw"] * p["rho"] for e, p in zip(elos, b["P"]) if p["diluye"])
    return tw, tw / (b["t_ore"] + tw), tw / b["t_ore"]


def elos_con(b, ppv=1.0, desv=1.0, dist=0.0, carga=1.0):
    """ELOS de cada contacto si la PPV, los errores de perforación, la distancia al contacto o la carga cambian."""
    o = []
    for p in b["P"]:
        h = p["h"]
        o.append(float(np.mean(np.maximum(0, radio(h[:, 0] * carga, h[:, 1], b["n"] * p["ppv"] / ppv, b["K"], b["alpha"]) - (h[:, 2] + dist - desv * (h[:, 3] + h[:, 4]))))) if len(h) else 0.0)
    return o


def pegado(b):
    """Mineral que quedaría pegado a cada caja (m, promedio): lo que falta para que la rotura del mineral llegue al contacto, sin errores de perforación."""
    return [float(np.mean(np.maximum(0, p["h"][:, 2] - radio(p["h"][:, 0], p["h"][:, 1], b["n"] * b["ore"], b["K"], b["alpha"])))) if len(p["h"]) and p["caja"] else 0.0 for p in b["P"]]


def simular(b, factor=2.0, N=2000, semilla=1):
    """Montecarlo. La PPV lleva un error lognormal cuyo valor típico (una desviación) es `factor`, el mismo para todo el tajeo. Cada taladro se
    desvía al azar hacia la caja o hacia el mineral; el error de diseño se toma como el límite de 95 % (dos desviaciones).
    Devuelve (ELOS por contacto [N, contactos], dilución [N])."""
    g = np.random.default_rng(semilla)
    f = np.exp(g.normal(0, math.log(max(factor, 1.0)), N))
    E = np.zeros((N, len(b["P"])))
    for j, p in enumerate(b["P"]):
        h = p["h"]
        if len(h):
            _, i0, inv = np.unique(np.round(h[:, :2], 4), axis=0, return_index=True, return_inverse=True)      # el radio solo depende de la carga
            R = radio(h[i0, 0][None], h[i0, 1][None], b["n"] * p["ppv"] / f[:, None], b["K"], b["alpha"])[:, np.ravel(inv)]
            d = h[:, 2] - g.normal(0, 1, (N, len(h))) * h[:, 3] / 2 - g.normal(0, 1, (N, len(h))) * h[:, 4] / 2
            E[:, j] = np.maximum(0, R - d).mean(1)
    return E, dilucion(b, E.T)[1]


def ventana(b, j, meta, carga=1.0):
    """Distancia de la fila de borde al contacto j: (mínima para no pasar de la meta de ELOS, máxima para que el mineral se rompa hasta el contacto)."""
    p = b["P"][j]
    q, Lc = np.median(p["h"][:, 0]) * carga, np.median(p["h"][:, 1])
    err = float(np.mean(p["h"][:, 3] + p["h"][:, 4]))
    return max(0.0, float(radio(q, Lc, b["n"] * p["ppv"], b["K"], b["alpha"])) + err - meta), float(radio(q, Lc, b["n"] * b["ore"], b["K"], b["alpha"]))


def calibrar(filas, ppv_c, K, alpha):
    """n = PPV en el borde de la rotura medida / VPP crítica de la caja. filas: (kg/m, longitud de carga, distancia al contacto, ELOS medido)."""
    return [ppv_hp(q, Lc, d + e, K, alpha) / ppv_c for q, Lc, d, e in filas]
