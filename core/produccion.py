"""Voladuras subterráneas de producción por método de explotación — López Jimeno (1987) cap. 24,
fórmula de Langefors (cap. 20), tajeo de Holmberg y los
criterios del material de capacitación: Konya (caps. 6–7), Ash, Torbica y Lapcevic (2018), Rustan,
Pearse del curso de taladros largos y el retacado escalonado de anillos (AEL / Onederra y Chitombo)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from shapely import affinity
from .drilling import DrillSetup, bocas_paralelas, carousel, collar_from_pivot, drift_centers, drift_polygon, feed_angle, rig_fits
from .common import charge_warnings
from .domains import DomainOptions, apply_domains
from .slot import SLOT_DIR, SlotOptions, place_slot, run_slot
from .common import (CONTOUR_CHARGES, KONYA_EQS, add_cord_cost, cartridge_column, log_cartridge_column, Explosive, Result, Rock, ash_burden, bmax_holmberg, bmax_langefors,
                     colors_for, finalize_holes, konya_burden, konya_spacing, new_hole, pearse_course_burden,
                     ring_stemming, rustan_burden, summary_common, torbica_burden)

PROD_METHODS = [
    "Taladros largos — LBH (paralelos, gran diámetro)",
    "Taladros largos en vetas angostas (paralelos, Ø 51–89 mm)",
    "Subniveles con taladros en abanico",
    "VCR — cráteres invertidos",
    "Cámaras y pilares — banqueo vertical",
    "Cámaras y pilares — banqueo frontal (horizontal)",
    "Corte y relleno — realce (perforación vertical/inclinada)",
    "Corte y relleno — breasting (perforación horizontal)",
    "Cámaras de obra pública — banqueo por fases",
    "Taladros largos desde galerías (paralelos, abanico o mixta)",
]
LARGOS = PROD_METHODS[9]                  # reúne los tres primeros, que quedan para el cálculo interno y los proyectos viejos
ANILLO = (PROD_METHODS[2], LARGOS)        # se diseñan en la sección transversal, anillo por anillo
METODOS_UI = [LARGOS, *PROD_METHODS[3:9]]
TRAZADOS = ["Automática", "Paralela", "Mixta", "Abanico"]
DESDE = ["Galería superior", "Galería inferior", "Las dos galerías"]
CRITERIA = ["Langefors (LJ cap. 20 y 24)", "Holmberg — tajeo (Carpio / LJ cap. 22)",
            "Consumo específico (LJ §4, subniveles)",
            "Konya (Konya caps. 6–7; curso de taladros largos)", "Ash: B = Kb·De/12 (curso)",
            "Torbica y Lapcevic (2018) (curso)", "Pearse con PD de Cook (plantilla del curso)",
            "Rustan: B = 11.8·D^0.63 (Onederra 2007)"]
FAN_STEMMING = ["Ts–Tl–Tm–Tl: 20D / 125D / 50D (AEL, Onederra; curso)", "Alternado largo/corto (geométrico)"]
NOTES = {
    PROD_METHODS[0]: "LJ §3: corte inferior + corte lateral (chimenea de 1.8–3.5 m) + zona de barrenos largos de gran "
                     "diámetro (85–90 % del tonelaje). B_max de Langefors; B = B_max − 2D − 0.02L; S = 1.25B. Sólo "
                     "carga de columna; seccionado con retacado intermedio de 12–15D (ANFO) o 16–18D (hidrogeles); "
                     "cargas de 100–200 kg por retardo; L_carga/D > 20. Retardos: 50 ms en el mismo barreno, 10 ms "
                     "entre barrenos de una fila y 75 ms entre filas (Du Pont).",
    PROD_METHODS[1]: "Variante de taladros largos para vetas angostas (especialidad citada por Carpio): 1–2 taladros "
                     "por fila según la potencia; el burden se calcula con Langefors, Holmberg o los criterios del curso.",
    PROD_METHODS[2]: "LJ §4: CE = CE₀ + 0.03·L + 0.40/AV (kg/m³ de explosivo gelatinoso) en el fondo y en un quinto "
                     "de la longitud; A_e = S·B = q₁/CE; S/B = 1.3–2 (S = 2B da buenos resultados); separación entre "
                     "secciones 1.2–1.8 m; bocas de 51–64 mm; L ≤ 25 m; columna al 50–75 % del fondo.",
    PROD_METHODS[3]: "LJ §2: cargas esféricas L ≤ 6D a la profundidad óptima (Livingston D_c = E_t·Q^(1/3), "
                     "D_o = Δ_o·D_c); retacado 12D; pegas ascendentes; corona según Tabla 24.2 (< 1.5X una voladura; "
                     "1.6–2.0X cargas espaciadas simultáneas; > 2X dos voladuras). Yacimientos de 3 a 10 m de potencia.",
    PROD_METHODS[4]: "LJ §5: yacimientos horizontales o poco inclinados; en depósitos potentes el nivel inferior se "
                     "recupera por banqueo con barrenos verticales (carros) — fórmula de banco de Langefors.",
    PROD_METHODS[5]: "LJ §5 (Fig. 24.17): banqueo frontal con jumbos y barrenos horizontales, como un banco girado 90°.",
    PROD_METHODS[6]: "LJ §6 (Fig. 24.19): perforación en el techo a modo de banco invertido, barrenos inclinados "
                     "50–65°, ≤ 4 m; martillos de 29–33 mm o jumbos de 33–64 mm; 200–260 g/t; retacado con arcilla.",
    PROD_METHODS[7]: "LJ §6 (Fig. 24.19): barrenos horizontales de longitud igual a la varilla (< 4 m) disparados "
                     "hacia la superficie libre inferior; techo más regular y mejor selectividad.",
    PROD_METHODS[8]: "LJ §7: cámaras pequeñas (< 10 m: galería piloto, destrozas laterales y banqueo; horizontales "
                     "32–45 mm, verticales 50 mm) y grandes (hasta 60 m, fases descendentes; horizontales 32–45 mm, "
                     "verticales 50–65 mm). Las fases de galería se diseñan en el modo 'Avance'.",
    LARGOS: "En cada anillo se corta la veta con el plano perpendicular a la galería. Se trazan taladros paralelos a las cajas desde donde cabe el equipo y, si no alcanzan, se completan o se "
            "reemplazan por un abanico. Entre los trazados que cubren la sección se elige el de menos metros perforados.",
}
DEFAULTS = {  # D (mm), criterio, explosivo sugerido
    PROD_METHODS[0]: (165, CRITERIA[0]), PROD_METHODS[1]: (64, CRITERIA[0]), PROD_METHODS[2]: (64, CRITERIA[2]),
    PROD_METHODS[3]: (165, CRITERIA[0]), PROD_METHODS[4]: (76, CRITERIA[0]), PROD_METHODS[5]: (45, CRITERIA[1]),
    PROD_METHODS[6]: (38, CRITERIA[0]), PROD_METHODS[7]: (38, CRITERIA[1]), PROD_METHODS[8]: (51, CRITERIA[0]),
    LARGOS: (64, CRITERIA[2]),
}
CE0_TABLE = {"Fisurada y dura": 0.60, "Con juntas": 0.55, "Fracturada": 0.50, "Relativamente homogénea": 0.45,
             "Homogénea y dura": 0.40, "Blanda y homogénea": 0.35}  # Tabla 24.4 LJ


@dataclass
class ProdOptions:
    method: str = PROD_METHODS[0]
    criterion: str = CRITERIA[0]
    D_mm: float = 165
    length: float = 30.0       # longitud del tajeo/cámara a lo largo del avance (m)
    width: float = 15.0        # ancho / potencia AV (m)
    height: float = 40.0       # altura entre niveles / altura del banco o de la tajada (m)
    dip_deg: float = 90.0      # buzamiento (vetas angostas)
    incl_deg: float = 60.0     # inclinación de realce (desde la horizontal)
    rows_blast: int = 3        # filas/secciones por voladura
    SB: float = 1.25
    f: float = 1.0
    alpha: float = 0.01        # desviación angular (m/m)
    e_coll: float = 0.05       # error de emboquille (m)
    k_T: float = 1.0           # factor del retacado
    col_ratio: float = 0.5     # carga de columna / fondo
    q_deck_max: float = 150.0  # kg por carga (solo si se usan cargas espaciadas)
    full_column: bool = True   # taladros largos: carga continua en toda la longitud (menos taco e iniciador)
    primer_len: float = 0.15   # longitud del iniciador (booster + detonador) en el fondo de la columna (m)
    staggered: bool = True
    fan_type: str = "Ascendente"
    drift_w: float = 4.0
    drift_h: float = 4.0
    up_h: float = 15.0
    down_h: float = 0.0
    ce0_key: str = "Con juntas"
    k_vcr: float = 1.0
    Et: float = 1.5
    delta_o: float = 0.5
    corona: float = 6.0
    pillar: float = 6.0
    room: float = 8.0
    phase_h: float = 8.0
    orient_h: bool = False     # cámaras de obra pública: banqueo horizontal
    B_override: float | None = None
    # Konya
    konya_eq: str = KONYA_EQS[0]
    Kd: float = 1.0
    Ks: float = 1.0
    Kr: float = 1.0
    konya_delayed: bool = True
    konya_S: bool = True          # espaciamiento por la relación de rigidez (ecs. 7.1–7.4)
    stv: float = 100.0            # potencia relativa por volumen (ec. 6.3)
    Kb: float = 30.0              # Ash
    fan_stem: str = FAN_STEMMING[0]
    c_boca: float = 0.5              # abanicos de taladros largos: la carga empieza donde los taladros vecinos se separan c_boca·S
    drill: DrillSetup | None = None   # labor de perforación, pivote y carrusel (taladros largos)
    Lmax_ft: float = 102.0        # capacidad de perforación del equipo de taladros largos (Simba)
    dip_side: float = 1.0         # taladros paralelos inclinados: +1 hacia −y, −1 hacia +y
    breakthrough: bool = True     # taladros paralelos: pasantes (conectan las dos labores) o ciegos
    toe_gap: float = 1.0          # ciegos: distancia del fondo a la labor inferior (m)
    ring_dip: float = 90.0        # abanicos: inclinación del plano del anillo (90 = vertical)
    slot_on: bool = True          # chimenea slot como cara libre inicial
    slot: SlotOptions | None = None
    other_on: bool = True         # dibujar la galería del otro nivel (inferior o superior)
    other: DrillSetup | None = None  # sección de esa galería (kind, ancho, alto, drift_y = desplazamiento lateral)
    domains: DomainOptions | None = None  # macizo por dominios: caja techo, caja piso y techo
    rod_ft: float = 5.0           # longitud de barra
    # voladura controlada del contorno en frentes horizontales (breasting, cámaras y pilares frontal, obra pública)
    ctrl_roof: bool = False       # recorte del techo (breasting)
    ctrl_walls: bool = False      # recorte de hastiales / paredes de pilar
    K_c: float = 15.0             # S = K·Ø (Holmberg corona)
    c_off: float = 0.10           # separación de los taladros de recorte respecto al contorno (m)
    contour_charge: str = CONTOUR_CHARGES[0]
    n_bottom: int = 1
    cord: bool = True
    cord_gm: float = 5.0
    exc: Explosive | None = None  # explosivo (cartucho) de contorno
    juntas: object | None = None       # nucleo.juntas.Cierre en el plano de la vista (malla y recortes)
    juntas_slot: object | None = None  # nucleo.juntas.Cierre en los ejes de la sección del slot
    # taladros largos desde galerías: width es la potencia real (o el ancho del tajeo si es transversal)
    veta_n: tuple | None = None        # normal de la veta en los ejes de la malla; None = dip_deg y dip_side, con la galería en el rumbo
    transversal: bool = False          # la galería cruza la veta
    desde: str = DESDE[0]
    trazado: str = TRAZADOS[0]
    una_galeria: bool = False          # frente ciego: solo existe la galería inferior (taladros largos y VCR); arriba queda roca
    ensanche_fan: bool = True          # taladros largos: si el tajeo es más ancho que la galería, abanicos que llevan la cámara slot hasta las cajas
    agua_fondo: float = 0.0            # carga combinada: metros de agua en el fondo, que se cargan con ex_fondo
    ex_fondo: Explosive | None = None
    f_reb: float = 1.0                # VCR invertido: altura de rebanada / D_o (Liu y otros, 2018, usaron 0.93 a 1.0)
    h_head: float = 4.0                # cámaras y pilares: altura de la galería piloto sobre el banco
    piloto: DrillSetup | None = None   # galería piloto más angosta que la cámara; None = todo el ancho
    veta_m: float | None = None        # potencia real si el tajeo se abre más ancho que la veta; None = todo el ancho es mineral


PARALELOS = (PROD_METHODS[0], PROD_METHODS[1], PROD_METHODS[3])
HOLGURA = 1.05        # la potencia puede pasar hasta 5 % el piso de la labor (se desquincha)


def labor_paralelos(o: ProdOptions) -> DrillSetup:
    """Labor desde donde se perforan los taladros paralelos: la galería tal como es o un corte superior de todo el ancho."""
    ds = o.drill or DrillSetup(full_width=True)
    if ds.full_width:
        ds = replace(ds, kind="Rectangular", width=o.width + 0.4, drift_y=0.0)
    return replace(ds, n_drifts=1)


def ancho_paralelo(ds: DrillSetup) -> float:
    """Mayor potencia que se perfora en paralelo desde una galería."""
    return ds.section().floor_width * HOLGURA


def _burden(o: ProdOptions, rock: Rock, ex: Explosive, L, q, f, log, fase):
    """Burden máximo y práctico. Con cartuchos, el diámetro que cuenta es el del taladro lleno con esa misma carga por metro."""
    D = ex.De_eq(o.D_mm)
    if D < 0.95 * o.D_mm:
        log.add(fase, "Diámetro equivalente de la carga", "D_eq", D, "mm", f"√(4q/(π·ρe)): el cartucho no llena el taladro de {o.D_mm:.0f} mm")
    Bm, B = _criterio(o, rock, ex, L, q, f, log, fase, D)
    if B < 0.3 * Bm:
        B = 0.3 * Bm
        log.add(fase, "Burden práctico acotado", "B", B, "m", "la desviación se come más de 70 % del máximo: se toma 0.3·B_max")
        log.aviso = (f"La desviación de los taladros ({L:.0f} m) se come casi todo el burden máximo ({Bm:.2f} m): el burden práctico de {B:.2f} m es solo "
                     "orientativo. Usa explosivo a granel, más diámetro o taladros más cortos.")
    return Bm, B


def _criterio(o: ProdOptions, rock: Rock, ex: Explosive, L, q, f, log, fase, D):
    if o.criterion.startswith("Langefors"):
        Bm, ch = bmax_langefors(D, ex.rho, ex.rws, rock.c, f, o.SB)
        long_ = L > 10
        B = Bm - (2 * o.D_mm / 1000 + 0.02 * L if long_ else o.e_coll + o.alpha * L)
        log.add(fase, "Piedra máxima (Langefors)", "B_max", Bm, "m", f"D/33·√(ρe·PRP/(ĉ·f·S/B)), ĉ = {ch:.3f}, f = {f}")
        log.add(fase, "Piedra práctica", "B", B, "m", "B_max − 2D − 0.02L" if long_ else "B_max − e' − d_b·L")
        return Bm, B
    if o.criterion.startswith("Holmberg"):
        Bm, ch = bmax_holmberg(q, ex.rws, rock.c, f, o.SB)
        F = o.e_coll + o.alpha * L
        log.add(fase, "Burden máximo (Holmberg, tajeo)", "B_max", Bm, "m", f"0.9·√(q·RWS/(Ĉ·f·S/B)), Ĉ = {ch:.3f}")
        log.add(fase, "Burden práctico", "B", Bm - F, "m", "B_max − (e' + α·L)")
        return Bm, Bm - F
    De = ex.De_mm or o.D_mm
    if o.criterion.startswith("Konya"):
        B0 = konya_burden(De, ex.rho, rock.rho, o.konya_eq, o.stv)
        B = B0 * o.Kd * o.Ks * o.Kr
        log.add(fase, "Burden de Konya", "B₀", B0, "m", o.konya_eq.split(":")[1].strip() + f"; De = {De:.1f} mm")
        log.add(fase, "Burden corregido", "B", B, "m", f"B₀·Kd·Ks·Kr = B₀·{o.Kd}·{o.Ks}·{o.Kr} (Tablas 6.2–6.4)")
        return B, B
    if o.criterion.startswith("Ash"):
        B = ash_burden(De, o.Kb)
        log.add(fase, "Burden de Ash", "B", B, "m", f"Kb·De/12 (pies, pulg); Kb = {o.Kb:.0f}, De = {De:.1f} mm")
        return B, B
    if o.criterion.startswith("Torbica"):
        B, K = torbica_burden(ex.PD_cook, D, rock.st, rock.nu)
        log.add(fase, "Burden de Torbica y Lapcevic", "B", B, "m",
                f"0.17·PD·r_h/(K·σt); PD = {ex.PD_cook:.0f} MPa (Cook), σt = {rock.st:.1f} MPa, K = {K:.3f}")
        return B, B
    if o.criterion.startswith("Pearse con PD"):
        Bm = pearse_course_burden(rock.Kv, D, ex.PD_cook, rock.st)
        F = o.e_coll + o.alpha * L
        log.add(fase, "Burden (Pearse, plantilla del curso)", "B_max", Bm, "m",
                f"Kv·D·√(PD/Std); Kv = {rock.Kv:.3f}, PD = {ex.PD_cook:.0f} MPa, Std = 4.5·σt = {4.5 * rock.st:.1f} MPa")
        log.add(fase, "Burden práctico", "B", Bm - F, "m", "B_max − (e' + α·L)")
        return Bm, max(Bm - F, 0.25)
    if o.criterion.startswith("Rustan"):
        B = rustan_burden(D)
        log.add(fase, "Burden de Rustan", "B", B, "m", "11.8·D^0.63 (D en m)")
        return B, B
    # consumo específico (subniveles)
    CE0 = CE0_TABLE[o.ce0_key]
    CE = CE0 + 0.03 * L + 0.40 / o.width
    B = math.sqrt(q / (o.SB * CE))
    log.add(fase, "Consumo específico de diseño", "CE", CE, "kg/m³", f"CE₀ + 0.03·L + 0.40/AV (CE₀ = {CE0})")
    log.add(fase, "Piedra en el fondo", "B", B, "m", "A_e = S·B = q₁/CE, S = (S/B)·B")
    return B, B


def burden_table(rock: Rock, ex: Explosive, o: ProdOptions, L: float, q: float) -> pd.DataFrame:
    """Compara el burden de todos los criterios para el mismo diámetro y explosivo."""
    D = ex.De_eq(o.D_mm)
    De = ex.De_mm or o.D_mm
    rows = []
    try:
        rows.append(("Langefors (LJ)", bmax_langefors(D, ex.rho, ex.rws, rock.c, o.f, o.SB)[0], "D/33·√(ρe·PRP/(ĉ·f·S/B))"))
    except Exception:  # noqa: BLE001
        pass
    rows.append(("Holmberg — tajeo", bmax_holmberg(q, ex.rws, rock.c, o.f, o.SB)[0], "0.9·√(q·RWS/(Ĉ·f·S/B))"))
    rows.append(("Pearse con PD de Cook (curso)", pearse_course_burden(rock.Kv, D, ex.PD_cook, rock.st),
                 "Kv·D·√(PD/(4.5·σt))"))
    for eq in KONYA_EQS:
        rows.append((eq.split(":")[0] + " × Kd·Ks·Kr", konya_burden(De, ex.rho, rock.rho, eq, o.stv) * o.Kd * o.Ks * o.Kr,
                     eq.split(":")[1].strip()))
    rows.append((f"Ash (Kb = {o.Kb:.0f})", ash_burden(De, o.Kb), "Kb·De/12"))
    rows.append(("Torbica y Lapcevic (2018)", torbica_burden(ex.PD_cook, D, rock.st, rock.nu)[0], "0.17·PD·r_h/(K·σt)"))
    rows.append(("Rustan", rustan_burden(D), "11.8·D^0.63"))
    rows.append(("McKenzie (25·D, mínimo del rango)", 25 * D / 1000, f"25–40·D = {25 * D / 1000:.2f}–{40 * D / 1000:.2f} m"))
    rows.append(("Andersen", math.sqrt(L * D / 1000), "√(L·D)"))
    return pd.DataFrame(rows, columns=["Criterio", "B (m)", "Ecuación"])


def run_produccion(rock: Rock, ex: Explosive, o: ProdOptions, cost=None) -> Result:
    aviso = None
    if o.method in PARALELOS and not labor_paralelos(o).full_width and o.width > ancho_paralelo(o.drill):
        a = o.drill.section().floor_width
        aviso = (f"El tajeo pedido mide {o.width:.1f} m y la galería {a:.1f} m. En paralelo solo se perforan los {a:.1f} m de la galería: el diseño, el tonelaje y el consumo son de ese ancho; "
                 f"quedan {o.width - a:.1f} m sin perforar.")
        o = replace(o, width=a)
    res = _run(rock, ex, o, cost)
    res.warnings = list(dict.fromkeys(res.warnings))
    if aviso:
        res.warnings.insert(0, aviso)
    return res


# ---------------------------------------------------------------- taladros largos desde galerías
def veta(o):
    """(c, t, ancho horizontal, k): en la sección, la veta se corre c = dy/dz al subir y t = dy/dx al avanzar; k = dx/dz de los contactos si es transversal."""
    if o.veta_n is not None:
        n = np.asarray(o.veta_n, float) / np.linalg.norm(o.veta_n)
    else:
        a = math.radians(o.dip_deg)
        n = np.array([0.0, math.sin(a), -o.dip_side * math.cos(a)])
    if o.transversal:
        k = -n[2] / n[0] if abs(n[0]) > 1e-6 else 0.0
        return 0.0, 0.0, o.width, min(max(k, 0.0), math.tan(math.radians(30)))
    return -n[2] / n[1], -n[0] / n[1], o.width / abs(n[1]), 0.0


class _Puesto:
    """Galería de perforación en la sección (y, z'), con las posiciones del pivote donde el carrusel cabe en cada dirección."""
    def __init__(self, ds, yc, base, kz, sube):
        self.ds, self.yc, self.sube = ds, yc, sube
        self.poly = affinity.translate(affinity.scale(drift_polygon(ds), 1.0, kz, origin=(0, 0)), yc, base)
        self.zp = base + ds.pivot_h * kz
        self.piso, self.techo, self.m = base, self.poly.bounds[3], ds.section().floor_width / 2
        self._c = {}

    def pivotes(self, u):
        a = feed_angle(*u)
        k = round(math.degrees(a))
        if k not in self._c:
            self._c[k] = [y for y in np.arange(self.yc - self.m, self.yc + self.m + 1e-9, 0.05) if rig_fits(self.poly, self.ds, (y, self.zp), a)]
        return self._c[k]


def _marcha(cam, p0, prev, S, g):
    """Fondos a lo largo del camino `cam`, separados S en perpendicular al taladro anterior. Devuelve (fondos, lo que sobra al final)."""
    ln = LineString(cam)
    o, a, u = [], *prev
    for s in np.arange(0.0, ln.length + 0.05, 0.05):
        q = ln.interpolate(min(s, ln.length))
        q = np.array([q.x, q.y])
        if abs(u[0] * (q[1] - a[1]) - u[1] * (q[0] - a[0])) >= S and g.distance(Point(q)) > 1.0:
            o.append(q)
            a, u = np.array(p0), (q - p0) / np.linalg.norm(q - p0)
    q = np.array(cam[-1])
    return o, abs(u[0] * (q[1] - a[1]) - u[1] * (q[0] - a[0]))


def _camino(cam, p0, prev, S, g):
    """El mismo reparto con el espaciamiento reducido hasta 25 % para que el último taladro quede cerca de medio espaciamiento del borde."""
    c = [(abs(r / (S * f) - 0.5) + 0.6 * (1 - f), o) for f in np.arange(1.0, 0.74, -0.025) for o, r in [_marcha(cam, p0, prev, S * f, g)]]
    return min(c, key=lambda q: q[0])[1]


def _paralelos(P, pu, c, S):
    """Taladros paralelos a las cajas: (posiciones en el borde cercano, índices que alcanza el equipo, dirección, borde cercano, borde lejano)."""
    z0, z1 = P.bounds[1], P.bounds[3]
    zr, zf = (z0, z1) if pu.sube else (z1, z0)
    u = np.array([c, 1.0]) * (1 if pu.sube else -1) / math.hypot(c, 1)
    y0, _, y1, _ = P.intersection(LineString([(-1e3, zr + (1e-6 if pu.sube else -1e-6)), (1e3, zr + (1e-6 if pu.sube else -1e-6))])).bounds
    w = y1 - y0
    n = max(1, math.ceil(w * abs(u[1]) / S - 0.15))
    y = y0 + w * (np.arange(n) + 0.5) / n
    pv = pu.pivotes(u)
    if not pv:
        return y, [], u, zr, zf
    b = np.array([pv[0], pv[-1]]) + u[0] / u[1] * (zr - pu.zp)
    h = 0.25 * S / abs(u[1])                                       # se corre hasta un cuarto de espaciamiento para que quepa el equipo
    q = np.clip(y, *b)
    ok = [i for i in range(n) if abs(q[i] - y[i]) <= h + 1e-9]
    y = np.where(np.abs(q - y) <= h + 1e-9, q, y)
    ok = [i for j, i in enumerate(ok) if j == 0 or y[i] - y[ok[j - 1]] >= 0.5 * S]
    return y, ok, u, zr, zf


def _trazar(P, pu, c, S, modo):
    """Taladros de una galería en su parte de la sección. Devuelve [(boca, fondo, tipo, pivote)] y cuántos no pudo orientar el equipo."""
    y, ok, u, zr, zf = _paralelos(P, pu, c, S)
    T, choque = [], 0

    def pon(p, q, tipo):
        nonlocal choque
        v = np.asarray(q, float) - p
        v /= np.linalg.norm(v)
        pv = pu.pivotes(v)
        if not pv:
            choque += 1
            return
        p = np.array([min(pv, key=lambda a: abs(a - p[0])), pu.zp]) if tipo == "abanico" else p
        b, _ = collar_from_pivot(pu.poly, p, q)
        if math.dist(b, q) >= 1.0:
            T.append((np.array(b), np.array(q, float), tipo, p))
    x0, x1 = (P.intersection(LineString([(-1e3, z), (1e3, z)])).bounds for z in (zr + (1e-6 if pu.sube else -1e-6), zf + (-1e-6 if pu.sube else 1e-6)))
    A, B_, C, D = (x0[0], zr), (x1[0], zf), (x1[2], zf), (x0[2], zr)        # cerca-izquierda, lejos-izquierda, lejos-derecha, cerca-derecha
    if modo == "Abanico" or not ok:
        if modo in ("Paralela", "Mixta"):
            return [], len(y)
        p = np.array([pu.yc + pu.ds.pivot_y, pu.zp])
        ini = np.array(A) - p
        ini /= np.linalg.norm(ini)
        # el primer taladro queda a medio espaciamiento del borde
        for q in _camino([A, B_, C, D], p, (p + _fuera(ini, p, B_) * 0.5 * S, ini), S, pu.poly):
            pon(p, q, "abanico")
        return T, choque
    k = np.array([u[0] / u[1], 1.0])
    for i in ok:
        f = np.array([y[i], zr]) + k * (zf - zr)
        p = np.array([y[i], zr]) + k * (pu.zp - zr)
        pon(p, f, "paralelo")
    if modo == "Paralela" or len(ok) == len(y):
        return T, choque + (len(y) - len(ok))
    for lado, i, cam in ((-1, ok[0], [B_, A]), (1, ok[-1], [C, D])):
        if (i == 0) if lado < 0 else (i == len(y) - 1):
            continue
        f = np.array([y[i], zr]) + k * (zf - zr)
        p = np.array([y[i], zr]) + k * (pu.zp - zr)
        for q in _camino([tuple(f), *cam], p, (p, u), S, pu.poly):
            pon(p, q, "abanico")
    return T, choque


def _fuera(u, p, ref):
    """Normal a u que apunta hacia el lado contrario al tajeo que falta perforar."""
    n = np.array([-u[1], u[0]])
    return n if n @ (np.array(ref) - p) < 0 else -n


def _cubre(P, T, S):
    """Parte de la sección que queda a menos de ALCANCE·S de un taladro."""
    from shapely import contains_xy
    x0, y0, x1, y1 = P.bounds
    X, Y = np.meshgrid(np.linspace(x0, x1, 26)[1:-1], np.linspace(y0, y1, 32)[1:-1])
    k = contains_xy(P, X, Y)
    Q = np.c_[X[k], Y[k]]
    if not T or not len(Q):
        return 0.0
    d = np.full(len(Q), np.inf)
    for a, b, *_ in T:
        v = b - a
        s = np.clip((Q - a) @ v / (v @ v), 0, 1)
        d = np.minimum(d, np.hypot(*(Q - a - s[:, None] * v).T))
    return float((d <= ALCANCE * S).mean())


CUBRE = 0.93
ALCANCE = 0.56         # Aegis pide que las grietas de taladros vecinos se traslapen de 2 a 12 %: cada taladro cubre a lo más 1.12·S/2 (Nong y otros, 2025)
TRASLAPE = (0.02, 0.12)


def traslape(rock: Rock, q, D_mm, S, K=700.0, alpha=0.7, n=4.0):
    """(radio de rotura de un taladro, traslape con el vecino: 2r/S − 1). Holmberg–Persson hasta n veces la VPP crítica, con una carga de 24 diámetros.

    Contraste con Aegis (Nong y otros, 2025; σci 263 MPa, K = 500, α = 0.9): Ø 76 mm da 0.81 m contra 0.95, y Ø 89 mm, 1.04 contra 1.02."""
    from .domains import damage_radius
    r = damage_radius(q, 24 * D_mm / 1000, n * rock.ppv_crit, K, alpha)
    return r, 2 * r / S - 1


def _socava(poly, y0, y1):
    """Cuánto pasa la galería de cada contacto de la veta (izquierda, derecha), en m. Cero si la galería no toca la veta."""
    a, _, b, _ = poly.bounds
    return (0.0, 0.0) if b < y0 or a > y1 else (max(0.0, y0 - a), max(0.0, b - y1))


def trazar_anillo(partes, c, S, modo):
    """partes: [(polígono, puesto)]. Devuelve el trazado elegido y la comparación: N(tipo, taladros, cobertura, metros, choque), [dict]."""
    from types import SimpleNamespace as N_
    R = []
    for t in TRAZADOS[1:]:
        T, ch = [], 0
        for P, pu in partes:
            a, b = _trazar(P, pu, c, S, t)
            T += [(*q, pu.sube) for q in a]
            ch += b
        tot = sum(P.area for P, _ in partes)
        cob = sum(P.area * _cubre(P, [q for q in T if q[4] == pu.sube], S) for P, pu in partes) / tot
        k = {q[2] for q in T}
        R.append(N_(pedido=t, tipo="Mixta" if len(k) == 2 else "Paralela" if k == {"paralelo"} else "Abanico", taladros=T, cobertura=cob, metros=sum(math.dist(q[0], q[1]) for q in T), choque=ch,
                    lmax=max([math.dist(q[0], q[1]) for q in T] or [0.0])))
    if modo != TRAZADOS[0]:
        return next(q for q in R if q.pedido == modo), R
    m = max(q.cobertura for q in R)
    return min((q for q in R if q.taladros and q.cobertura >= min(CUBRE, m - 0.02)), key=lambda q: q.metros * (1.0 if q.tipo == "Paralela" else 1.03), default=R[-1]), R


def _bocas(res, o, n, S, u, lg):
    """Bocas de una fila de taladros paralelos, siempre dentro de lo que alcanza el equipo en la labor."""
    ds = labor_paralelos(o)
    y, b = bocas_paralelas(o.width, n, ds, u[1], u[2])
    if b is None:
        res.warnings.append("El carrusel no cabe en la labor con esa inclinación: amplía la sección, baja el pivote o usa un equipo más compacto.")
        return y, None
    lg.add("2a. Labor de perforación y equipo", "Bocas posibles", "y", f"{b[0]:+.2f} a {b[1]:+.2f}", "m", "donde el carrusel cabe en la labor")
    for g, lado in ((y[0] + o.width / 2, "−y"), (o.width / 2 - y[-1], "+y")):
        if g > max(0.75 * S, 0.6 * o.width / n) + 0.05:
            res.warnings.append(f"Al lado {lado} quedan {g:.1f} m entre el último taladro y el contacto (espaciamiento {S:.1f} m): el equipo no llega más allá dentro de la labor. "
                                "Desplaza el eje de la galería hacia ese lado o amplíala.")
    return y, b


L_REALCE = 18.3        # m: largo máximo de taladro con que la mina Coleman usa los realces ciegos en retirada (Townend y Sampson-Forsythe, 2014)
SUBE_MAX = 15.0        # m: chimenea disparada de una vez desde abajo en la mina Elandsrand, según Liu y otros (2018); el récord citado es 29 m


def espacio_abajo(ds, largo, V, esponja=0.3, queda=0.2):
    """(m³ que hay que recibir, m³ libres) en la galería inferior: la roca esponjada menos el 20 % que puede quedar arriba (Liu y Tran, 2000), contra la galería bajo la
    voladura más el talud que se corre por ella (0.7 veces su alto; criterio propio)."""
    return V * (1 + esponja - queda), ds.section().polygon.area * (largo + 0.7 * ds.height)


def _run(rock: Rock, ex: Explosive, o: ProdOptions, cost=None) -> Result:
    if o.una_galeria:
        o.desde, o.breakthrough = DESDE[1], False
    res = Result(labor="Producción", metodo=o.method)
    lg = res.log
    P = res.p
    P["note"] = NOTES.get(o.method, "")
    D = o.D_mm / 1000
    q = ex.q_lineal(D)
    F0 = "1. Datos generales"
    lg.add(F0, "Diámetro de perforación", "D", o.D_mm, "mm")
    lg.add(F0, "Densidad lineal de carga", "q", q, "kg/m", "ρe·π·D²/4 (granel) o peso/longitud (cartucho)")
    lg.add(F0, "Constante de roca", "c", rock.c, "kg/m³", "Carpio: 0.8784·C.E + 0.0052")
    rows = []
    order = ["Cráter", "Primera fila", "Producción", "Contorno", "Zapatera", "Recorte de hastiales", "Recorte de techo"]
    m = o.method
    fase = "2. Esquema — " + m
    lines2d = []
    outline = None
    xlabel, ylabel = "x (m)", "y (m)"
    scene = dict(kind="box")
    sources = []

    def add(z, grupo, x2, y2, X0, Y0, Z0, u, L, cargas, tacos, B, S):
        rows.append(new_hole(z, grupo, x2, y2, X0, Y0, Z0, u, L, tacos[0][1] if tacos and tacos[0][0] == 0 else 0.0,
                             cargas, o.D_mm, ex.label(), B, S, q, w_cart=ex.w_cart, tacos=tacos))

    konya = o.criterion.startswith("Konya")

    def spacing(B, Lh, label=""):
        if konya and o.konya_S:
            S_, eq = konya_spacing(Lh, B, o.konya_delayed)
            lg.add(fase, "Espaciamiento (Konya)" + label, "S", S_, "m", eq)
            return S_
        return o.SB * B

    ju = o.juntas

    def cerrar(B):
        """Cierre por juntas aprobado: malla × fa y carga lineal × fq, que conserva el kg/m³."""
        nonlocal q
        if not ju or ju.fa >= 1:
            return B
        q *= ju.fq
        lg.add(fase, "Cierre por juntas", "f_a", ju.fa, "", "burden y espaciamiento × f_a")
        lg.add(fase, "Carga lineal con la malla cerrada", "q", q, "kg/m",
               f"mantiene el consumo; equivale a Ø {o.D_mm * math.sqrt(ju.fq):.0f} mm a columna llena, o a desacoplar la carga")
        return B * ju.fa

    def charge_column(L, B, bottom=True, plug=0.0, decks=False):
        T = o.k_T * (0.7 * B if konya else max(10 * D, min(0.7 * B, 25 * D)))
        s_top, s_bot = T, L - plug
        tacos = [(0.0, T)] + ([(L - plug, L)] if plug > 0 else [])
        Lch = s_bot - s_top
        if Lch <= 0.1:
            return [], tacos, T, 0.0
        if decks and not o.full_column:
            Qh = q * Lch
            nd = max(1, math.ceil(Qh / o.q_deck_max))
            ti = (14 if ex.name.startswith("ANFO") else 17) * D
            ld = (Lch - (nd - 1) * ti) / nd
            if nd > 1 and ld / D < 20:
                res.warnings.append(f"Cargas seccionadas de {ld:.1f} m: L/D = {ld / D:.0f} < 20 (mala fragmentación).")
            cargas = []
            s = s_top
            for k in range(nd):
                cargas.append((s, s + ld, q))
                if k < nd - 1:
                    tacos.append((s + ld, s + ld + ti))
                s += ld + ti
            return cargas, tacos, T, Lch
        if decks and o.full_column:
            return [(s_top, s_bot, q)], tacos, T, Lch
        if bottom:
            lf = min(1.3 * B, 0.5 * Lch)
            return [(s_top, s_bot - lf, o.col_ratio * q), (s_bot - lf, s_bot, q)], tacos, T, Lch
        return [(s_top, s_bot, q)], tacos, T, Lch

    if m in (PROD_METHODS[0], PROD_METHODS[1]):
        H = o.height
        dip = math.radians(o.dip_deg)
        Hd = H - (0.0 if o.breakthrough else o.toe_gap)
        L = Hd / math.sin(dip)
        lg.add(fase, "Inclinación de los taladros", "β", o.dip_deg, "°", "90° = verticales")
        lg.add(fase, "Tipo de perforación", "—", "pasante (conecta las dos labores)" if o.breakthrough else
               f"ciega (puente de {o.toe_gap:.2f} m sobre la labor inferior)", "", "")
        Bm, B = _burden(o, rock, ex, L, q, o.f, lg, fase)
        B = min(B, o.B_override) if o.B_override else B
        B = cerrar(B)
        if o.B_override and o.B_override > Bm:
            res.warnings.append("El burden impuesto supera la piedra máxima; se usa la práctica.")
        S = spacing(B, L)
        if not (konya and o.konya_S):
            lg.add(fase, "Espaciamiento", "S", S, "m", "S = 1.25·B" if o.SB == 1.25 else "S = (S/B)·B")
        nrow_y = max(1, math.ceil(o.width / S)) if m == PROD_METHODS[1] else max(1, round(o.width / S))
        nx = max(1, int((o.length - 0.5 * B) / B))
        u = (0.0, -o.dip_side * math.cos(dip), -math.sin(dip))
        ys, banda = _bocas(res, o, nrow_y, S, u, lg)
        for i in range(nx):
            x = (i + 0.5) * B + 0.5 * B
            shift = (S / 2 if (o.staggered and i % 2 and nrow_y > 1) else 0.0)
            for y in ys:
                yy = y + shift
                if shift and (abs(yy) > o.width / 2 - 0.25 * S + 1e-6 or banda and yy > banda[1] + 1e-6):   # tresbolillo: ni sobre el contacto ni fuera de la labor
                    continue
                cargas, tacos, T, Lch = charge_column(L, B, bottom=False, plug=0.3 if o.breakthrough else 0.0,
                                                      decks=True)
                add("Primera fila" if i == 0 else "Producción", i, x, yy, x, yy + 0.0, H, u, L, cargas, tacos, B, S)
        sources = [(0.0, y) for y in np.linspace(-o.width / 2, o.width / 2, 5)]
        outline = [(0, -o.width / 2), (o.length, -o.width / 2), (o.length, o.width / 2), (0, o.width / 2),
                   (0, -o.width / 2)]
        vol = min(o.rows_blast, nx) * B * o.width * H
        scene.update(box=(0, o.length, -o.width / 2, o.width / 2, 0, H), slot=True)
        xlabel, ylabel = "Avance desde el corte lateral x (m)", "Ancho / potencia y (m)"
        frag = dict(B=B, S=S, q=q, Lc=L - 0.3 - o.k_T * max(10 * D, min(0.7 * B, 25 * D)), H=L, limit=Bm)
        if m == PROD_METHODS[0]:
            lg.add(fase, "Corte lateral (chimenea)", "—", "1.8–3.5 m", "", "Raise borer o VCR")
            lg.add(fase, "Corte inferior", "—", "tiros en abanico 65 mm, malla 1.5 × 2 m", "", "≈ 800 g/t")
        if m == PROD_METHODS[1] and o.width < 1.0:
            res.warnings.append("Potencias menores a 1 m: la dilución puede ser alta con taladros largos.")
    elif m == PROD_METHODS[2]:  # abanicos
        AV = o.width
        ds = o.drill or DrillSetup(width=o.drift_w, height=o.drift_h)
        o.drift_w, o.drift_h = ds.width, ds.height
        z_lo, z_hi = (-o.down_h if o.fan_type != "Ascendente" else 0.0), (o.up_h if o.fan_type != "Descendente" else 0.0)
        beta = math.radians(90.0 - o.ring_dip)
        kz = 1 / max(math.cos(beta), 0.2)          # escala vertical en el plano inclinado del anillo
        res.p["kz_ring"] = kz
        drift = affinity.scale(drift_polygon(ds), 1.0, kz, origin=(0, 0))
        dp = (ds.pivot_y, ds.pivot_h * kz)
        ring = Polygon([(-AV / 2, z_lo * kz), (AV / 2, z_lo * kz), (AV / 2, (o.drift_h + z_hi) * kz),
                        (-AV / 2, (o.drift_h + z_hi) * kz)])
        F_d = "2a. Labor de perforación y equipo"
        lg.add(F_d, "Labor de perforación", "—", f"{ds.kind.split(' (')[0]} {ds.width:.2f} × {ds.height:.2f} m", "",
               f"área {drift.area:.2f} m²")
        lg.add(F_d, "Punto de pivote del equipo", "(y, z)", f"({dp[0]:.2f}, {dp[1]:.2f})", "m",
               "altura típica 1.3–1.5 m sobre el piso")
        lg.add(F_d, "Rectángulo del carrusel", "a × h", f"{ds.car_w:.2f} × {ds.car_h:.2f}", "m", "depende del equipo")
        if o.ring_dip < 89.9:
            lg.add(F_d, "Inclinación del anillo (dip)", "—", f"{o.ring_dip:.0f}° respecto a la horizontal", "",
                   "el diseño se hace en el plano del anillo; las cotas verticales se escalan por 1/cos(90° − dip)")
        if not rig_fits(drift, ds, dp):
            res.warnings.append("El carrusel del equipo no cabe en la labor de perforación con el pivote indicado: "
                                "amplíe la sección, baje el pivote o use un equipo más compacto.")
        if not (1.3 <= ds.pivot_h <= 1.5):
            res.warnings.append(f"Pivote a {ds.pivot_h:.2f} m del piso: lo habitual es 1.3–1.5 m.")
        Lavg = 0.5 * (math.hypot(AV / 2, z_hi + o.drift_h - dp[1]) + max(z_hi, abs(z_lo), 1.0))
        Bm, B = _burden(o, rock, ex, Lavg, q, o.f, lg, fase)
        B = cerrar(o.B_override if o.B_override else B)
        if not (1.2 <= B <= 1.8):
            res.warnings.append(f"Separación entre secciones B = {B:.2f} m fuera del rango típico 1.2–1.8 m (LJ).")
        S_toe = o.SB * B
        lg.add(fase, "Espaciamiento en el fondo", "S", S_toe, "m", "S/B = 1.3–2")
        ring_out = LineString(ring.exterior.coords)
        n_t = max(3, math.ceil(ring_out.length / S_toe))
        toes = []
        for k in range(n_t):
            p = ring_out.interpolate(k * ring_out.length / n_t)
            if drift.buffer(0.3).contains(p):
                continue
            if o.fan_type == "Ascendente" and p.y < o.drift_h * 0.5 * kz:
                continue
            if o.fan_type == "Descendente" and p.y > o.drift_h * 0.5 * kz:
                continue
            toes.append((p.x, p.y))
        toes.sort(key=lambda t: math.atan2(t[1] - dp[1], t[0] - dp[0]))
        angs = [math.atan2(ty - dp[1], tx - dp[0]) for tx, ty in toes]
        nr = max(1, int(o.length / B))
        Ls = []
        feed2d, dead, coll, angs_c = [], [], [], []
        n_short = 0
        for j, (tx, ty) in enumerate(toes):
            (cy, cz), dpc = collar_from_pivot(drift, dp, (tx, ty))
            a_c = feed_angle(tx - dp[0], ty - dp[1])
            angs_c.append(a_c)
            if not rig_fits(drift, ds, dp, a_c):
                coll.append(j)
            dead.append(dpc)
            L = math.hypot(tx - cy, ty - cz)
            if L < 1.0:          # fondo pegado a la labor de perforación: no se perfora
                n_short += 1
                angs_c.pop()
                if coll and coll[-1] == j:
                    coll.pop()
                continue
            if L > 25:
                res.warnings.append("Hay taladros de más de 25 m: LJ recomienda sistemas de orientación para controlar "
                                    "la desviación.")
            da = min([abs(angs[j] - angs[k]) for k in (j - 1, j + 1) if 0 <= k < len(angs)] or [0.5])
            if o.fan_stem.startswith("Ts"):
                s0, stem_lab = ring_stemming(j, D, L)
                s0 = max(s0, 0.5)
            else:
                stem_lab = "geométrico"
                s0 = max(1.0, min(0.6 * L, 0.5 * S_toe / max(da, 1e-3)))
                if j % 2:  # alternar retacado largo/corto
                    s0 = min(0.75 * L, s0 * 1.35)
            lb = L / 5
            if o.full_column:
                cargas = [(s0, L, q)]
            else:
                cargas = [(s0, max(s0, L - lb), o.col_ratio * q), (max(s0, L - lb), L, q)]
            Ls.append((L, L - s0, sum((b - a) * qq for a, b, qq in cargas)))
            ux, uz = (tx - cy) / L, (ty - cz) / L
            for i in range(nr):
                X0 = (i + 1) * B                      # el primer anillo tiene su burden completo
                if i == 0:
                    lines2d.append(([cy, tx], [cz, ty]))
                    feed2d.append(([dp[0], cy], [dp[1], cz]))
                add("Primera fila" if i == 0 else "Producción", i, tx if i == 0 else tx, ty, X0, cy, cz,
                    (uz * 0 + 0.0, ux, uz), L, cargas, [(0.0, s0)], B, S_toe)
                # del plano del anillo (y, z') al espacio: el anillo se inclina 'beta' hacia +X
                rows[-1]["X0"], rows[-1]["Y0"], rows[-1]["Z0"] = X0 + cz * math.sin(beta), cy, cz * math.cos(beta)
                rows[-1]["ux"], rows[-1]["uy"], rows[-1]["uz"] = uz * math.sin(beta), ux, uz * math.cos(beta)
                rows[-1]["x"], rows[-1]["y"] = tx + (0.0 if i == 0 else 0.0), ty
        # 2D: vista de la sección (anillo); sólo el primer anillo se dibuja en 2D
        P["fan_rows"] = nr
        if o.fan_stem.startswith("Ts"):
            lg.add(fase, "Retacado escalonado de anillos", "T", f"Ts = {20 * D:.2f} · Tl = {125 * D:.2f} · Tm = {50 * D:.2f}",
                   "m", "secuencia Ts–Tl–Tm–Tl; T ≤ 2/3·L (AEL / Onederra y Chitombo 2007)")
        outline = list(ring.exterior.coords)
        if dead:
            lg.add(F_d, "Distancia pivote–boca (media / máx.)", "—", f"{np.mean(dead):.2f} / {max(dead):.2f}", "m",
                   "las bocas están donde la recta pivote–fondo corta el contorno de la labor")
        if n_short:
            res.warnings.append(f"{n_short} taladro(s) del anillo medirían menos de 1 m (el fondo queda pegado a la labor "
                                f"de perforación) y no se perforan: el tajeo es casi tan ancho como la labor.")
        cars = [list(carousel(ds, dp).exterior.coords)]
        if angs_c:
            for k in sorted({int(np.argmin(angs_c)), int(np.argmax(angs_c))} | set(coll[:3])):
                cars.append(list(carousel(ds, dp, angs_c[k]).exterior.coords))
        lg.add(F_d, "Giro del carrusel (mín. / máx.)", "θ", f"{math.degrees(min(angs_c or [0])):.0f}° / "
               f"{math.degrees(max(angs_c or [0])):.0f}°", "", "respecto a la vertical; el carrusel gira con cada taladro")
        lg.add(F_d, "Taladros con choque del carrusel", "—", len(coll), "", "rectángulo girado fuera de la labor")
        if coll:
            res.warnings.append(f"El carrusel choca con las paredes o el techo de la labor al girar para {len(coll)} "
                                f"taladro(s) del anillo (los más tendidos): baje el pivote, reduzca el carrusel o amplíe la "
                                f"labor de perforación.")
        P["drill2d"] = dict(drift=list(drift.exterior.coords), pivots=[dp], carousels=cars, feed=feed2d)
        xlabel, ylabel = "Ancho del tajeo y (m)", "Altura z (m)"
        ring_area = ring.area - drift.area
        vol = min(o.rows_blast, nr) * B * ring_area
        sources = [(t[0], t[1]) for t in toes]
        scene.update(box=(0, o.length, -AV / 2, AV / 2, z_lo, o.drift_h + z_hi),
                     drifts3d=[(list(drift_polygon(ds).exterior.coords), 0.0, o.length,
                                "Galería de perforación (subnivel)")])
        if o.other_on:
            od = o.other or DrillSetup()
            op = drift_polygon(od, od.drift_y, 0.0)
            others = []
            if o.fan_type != "Descendente":
                others.append(("Galería superior (nivel siguiente)", affinity.translate(op, 0, o.drift_h + z_hi)))
            if o.fan_type != "Ascendente":
                others.append(("Galería inferior", affinity.translate(op, 0, z_lo - op.bounds[3])))
            for nm, pg in others:
                scene["drifts3d"].append((list(pg.exterior.coords), 0.0, o.length, nm))
                lg.add(F_d, nm, "—", f"{od.kind.split(' (')[0]} {od.width:.2f} × {od.height:.2f} m", "",
                       "piso en el tope del abanico" if "superior" in nm else "techo en el fondo del abanico")
            P["drill2d"]["others"] = [list(affinity.scale(pg, 1.0, kz, origin=(0, 0)).exterior.coords)
                                      for _, pg in others]
        if o.ring_dip < 89.9:
            xlabel, ylabel = "Ancho del tajeo y (m)", "Distancia en el plano del anillo z' (m)"
        Lm = np.mean([a for a, _, _ in Ls]) if Ls else 10
        Lcm = np.mean([b for _, b, _ in Ls]) if Ls else 8
        Qm = np.mean([c for _, _, c in Ls]) if Ls else 10
        lg.add(fase, "Longitud media de taladro", "L", Lm, "m")
        lg.add(fase, "N° de taladros por sección", "n", len(toes), "")
        lg.add(fase, "Carga por sección", "Q", Qm * len(toes), "kg")
        frag = dict(B=B, S=S_toe, q=Qm / max(Lcm, 0.1), Lc=Lcm, H=Lm, limit=2.0,
                    K_override=Qm * len(toes) / (B * ring_area))
        res.p["fan_note"] = ("En abanicos la piedra y el espaciamiento varían a lo largo del taladro; Kuz-Ram usa el "
                             "espaciamiento de fondo y la carga media por sección.")
    elif m == LARGOS:
        H = o.height
        c, t, wh, kx = veta(o)
        beta = math.atan(kx)
        kz = 1 / math.cos(beta)
        res.p["kz_ring"] = kz
        ds = replace(o.drill or DrillSetup(), full_width=False)
        di = o.other or DrillSetup()
        di = replace(di, pivot_h=ds.pivot_h, car_w=ds.car_w, car_h=ds.car_h, car_dz=ds.car_dz)
        ys, yi = c * H / 2 + ds.drift_y, -c * H / 2 + di.drift_y       # la veta pasa por y = 0 a media altura; cada galería se mide desde el centro de la veta en su nivel
        alto_i = di.section().polygon.bounds[3]
        cz = c / kz
        sup, inf = _Puesto(ds, ys, H * kz, kz, False), _Puesto(di, yi, -alto_i * kz, kz, True)
        usa = dict(zip(DESDE, ([sup], [inf], [sup, inf])))[o.desde]
        piso = 0.0 if o.breakthrough or o.desde != DESDE[0] else o.toe_gap

        def seccion(x, a=piso, b=H):
            f = lambda z: c * (z - H / 2) + t * x
            return Polygon([(f(a) - wh / 2, a * kz), (f(a) + wh / 2, a * kz), (f(b) + wh / 2, b * kz), (f(b) - wh / 2, b * kz)])
        Lt = H * kz * math.hypot(cz, 1)
        Bm, B = _burden(o, rock, ex, Lt / len(usa), q, o.f, lg, fase)
        B = cerrar(min(B, o.B_override) if o.B_override else B)
        S = spacing(B, Lt / len(usa))
        lg.add(fase, "Espaciamiento en el fondo", "S", S, "m", "en perpendicular al taladro")
        F_d = "2a. Galerías y veta"
        lg.add(F_d, "Buzamiento de la veta en la sección", "β", 90.0 if o.transversal else math.degrees(math.atan2(1, abs(c))), "°", "aparente, en el plano perpendicular a la galería")
        lg.add(F_d, "Ancho horizontal del tajeo", "—", wh, "m", "ancho pedido" if o.transversal else "potencia / seno del buzamiento, corregido por el rumbo")
        if abs(t) > 1e-3:
            lg.add(F_d, "La veta se aparta de la galería", "dy/dx", t, "m/m", "por la diferencia entre el rumbo y el azimut de la galería")
        for nm, d_, y_ in (("Galería superior", ds, ds.drift_y), ("Galería inferior", di, di.drift_y))[int(o.una_galeria):]:
            lg.add(F_d, nm, "—", f"{d_.kind.split(' (')[0]} {d_.width:.2f} × {d_.height:.2f} m", "", f"a {y_:+.2f} m del centro de la veta en su nivel")
        nr = max(1, int(o.length / B))
        ani, memo = [], {}
        medio = H / 2
        for i in range(nr):
            x = (i + 1) * B
            k = round(t * x, 1)
            if k not in memo:
                xk = k / t if abs(t) > 1e-9 else 0.0
                partes = [(seccion(xk), usa[0])] if len(usa) == 1 else [(seccion(xk, medio), sup), (seccion(xk, 0.0, medio), inf)]
                memo[k] = trazar_anillo(partes, cz, S, o.trazado)
                memo[k][0].sec = seccion(xk, 0.0).exterior.coords
            a, comp = memo[k]
            kg, cargado = 0.0, []
            for j, (b0, f0, tipo, piv, sube) in enumerate(a.taladros):
                L = math.dist(b0, f0)
                if tipo == "paralelo":
                    cargas, tacos, T, _ = charge_column(L, B, bottom=False, plug=0.3 if o.breakthrough and len(usa) == 1 else 0.0, decks=True)
                else:
                    ve = [q for q in a.taladros if q[4] == sube and q is not a.taladros[j]]
                    an = lambda q: math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0])
                    da = min([abs((an(q) - an(a.taladros[j]) + math.pi) % (2 * math.pi) - math.pi) for q in ve] or [0.5])
                    s0 = max(1.0, min(0.6 * L, o.c_boca * S / max(da, 1e-3)))
                    s0 = min(0.75 * L, s0 * 1.35) if j % 2 else s0
                    lb = L / 5
                    cargas = [(s0, L, q)] if o.full_column else [(s0, max(s0, L - lb), o.col_ratio * q), (max(s0, L - lb), L, q)]
                    tacos = [(0.0, s0)]
                g_ = Polygon(a.sec).intersection(LineString([b0, f0]))         # del taladro solo se carga lo que va dentro del tajeo
                e_ = Point(b0).distance(g_) if not g_.is_empty else L
                if e_ > 0.3:
                    cargas = [(max(s0_, e_ + 0.3), s1, q_) for s0_, s1, q_ in cargas if s1 - max(s0_, e_ + 0.3) > 0.3]
                    tacos = [(0.0, cargas[0][0])] + [q_ for q_ in tacos if q_[0] > 0] if cargas else [(0.0, L)]
                ux, uz = (f0 - b0) / L
                add("Primera fila" if i == 0 else "Producción", i, f0[0], f0[1], x + b0[1] * math.sin(beta), b0[0], b0[1] * math.cos(beta), (uz * math.sin(beta), ux, uz * math.cos(beta)), L, cargas, tacos, B, S)
                rows[-1]["orden_c"] = _del_centro(b0, f0, cz)
                kg += sum((s1 - s0_) * q_ for s0_, s1, q_ in cargas)
                cargado += [(b0 + (f0 - b0) * (s0_ / L), b0 + (f0 - b0) * (s1 / L)) for s0_, s1, _ in cargas]
                if i == 0:
                    lines2d.append(([b0[0], f0[0]], [b0[1], f0[1]]))
            ani.append(dict(i=i + 1, x=x, cob_carga=_cubre(Polygon(a.sec), cargado, S), tipo=a.tipo, n=len(a.taladros), m=a.metros, kg=kg, cobertura=a.cobertura, choque=a.choque, lmax=a.lmax, taladros=a.taladros, seccion=list(seccion(k / t if abs(t) > 1e-9 else 0.0).exterior.coords),
                            comparacion=[(q.pedido, q.tipo, len(q.taladros), q.metros, q.cobertura, q.lmax) for q in comp], socava=_socava(inf.poly, *(c * -H / 2 + t * x + g_ * wh / 2 for g_ in (-1, 1)))))
        P["anillos"] = ani
        P["techo_izq"] = c > 0 if abs(c) > 0.02 else (o.domains is None or o.domains.hw_side < 0)
        dm_ = o.domains or DomainOptions()
        r_, tr_ = traslape(rock, q, ex.De_eq(o.D_mm), S, dm_.K, dm_.alpha, dm_.n_ob)
        P["rotura"] = dict(r=r_, S=S, traslape=tr_, burden=2 * r_ / B - 1)
        lg.add(fase, "Radio de rotura de un taladro", "r", r_, "m", f"VPP de {dm_.n_ob:.0f} veces la crítica; Holmberg–Persson K = {dm_.K:.0f}, α = {dm_.alpha:.2f}")
        lg.add(fase, "Traslape de grietas en el fondo", "2r/S − 1", 100 * tr_, "%", "Aegis recomienda de 2 a 12 % (Nong y otros, 2025)")
        P["largos"] = dict(buz=90.0 if o.transversal else math.degrees(math.atan2(1, abs(c))), alto=H, ancho=wh, potencia=o.width, B=B, S=S, transversal=o.transversal, galeria=max((ds if u_ is sup else di).section().floor_width for u_ in usa),
                           planos=sum(abs(q_[1][1] - q_[0][1]) < math.sin(math.radians(15)) * math.dist(q_[0], q_[1]) for q_ in memo[round(t * B, 1)][0].taladros if not q_[4]))
        P["mejora"] = None
        if len(usa) == 1 and o.trazado == TRAZADOS[0] and not o.transversal and abs(c) > 0.02 and memo[round(t * B, 1)][0].tipo != "Paralela":
            # con el pivote sobre la prolongación de la veta caben los taladros paralelos
            pu = usa[0]
            d_ = c * (pu.ds.pivot_h if pu is sup else pu.ds.pivot_h - alto_i)
            ref = c * H / 2 if pu is sup else -c * H / 2
            x_ = round(t * B, 1) / t if abs(t) > 1e-9 else 0.0
            nu = _Puesto(pu.ds, ref + d_ + t * x_, H * kz if pu is sup else -alto_i * kz, kz, pu.sube)
            T_, _ = _trazar(seccion(x_), nu, cz, S, "Paralela")
            m_, hoy = sum(math.dist(q_[0], q_[1]) for q_ in T_), memo[round(t * B, 1)][0]
            if _cubre(seccion(x_), T_, S) >= CUBRE and m_ <= 1.02 * hoy.metros:
                P["mejora"] = dict(offset=d_ + t * x_, actual=pu.ds.drift_y, metros=m_, n=len(T_), hoy=hoy.metros, n_hoy=len(hoy.taladros), superior=pu is sup)
        gal = [list(sup.poly.exterior.coords), list(inf.poly.exterior.coords)]
        P["galerias"] = gal[int(o.una_galeria):]
        if o.una_galeria:
            P["note"] = NOTES[LARGOS] + (" Frente ciego: los taladros suben desde la única galería y terminan en roca. Se dispara en retirada desde el slot y se limpia con scoop a control remoto, sin pasar bajo la ceja. "
                                         "El ANFO se carga con aire y la emulsión necesita retención para no caerse.")
            Lx = max(q_["lmax"] for q_ in ani)
            lg.add(F_d, "Frente ciego", "—", "solo galería inferior", "", "taladros en realce hasta el techo del tajeo; se dispara y se limpia en retirada desde el slot")
            lg.add(F_d, "Taladro más largo en realce", "L", Lx, "m", f"la mina Coleman usa este método hasta {L_REALCE} m (Townend y Sampson-Forsythe, 2014)")
            if Lx > L_REALCE:
                res.warnings.append(f"Frente ciego: el taladro más largo mide {Lx:.1f} m. La mina Coleman usa realces ciegos hasta {L_REALCE} m: baja la altura del tajeo o abre un subnivel.")
        a0 = memo[round(t * B, 1)][0]
        cars = [list(carousel((sup if not T_[4] else inf).ds, T_[3], feed_angle(*(T_[1] - T_[0]))).exterior.coords) for T_ in a0.taladros[:: max(1, len(a0.taladros) - 1)]]
        P["drill2d"] = dict(drift=gal[int(o.desde == DESDE[1])], others=[] if o.una_galeria else [gal[int(o.desde != DESDE[1])]], pivots=sorted({(round(float(q[3][0]), 2), round(float(q[3][1]), 2)) for q in a0.taladros}), carousels=cars, feed=[([q[3][0], q[0][0]], [q[3][1], q[0][1]]) for q in a0.taladros])
        res.p["malla"] = "Mixta" if len({q["tipo"] for q in ani}) > 1 else ani[0]["tipo"]
        lg.add(fase, "Trazado", "—", ", ".join(f"{sum(q['tipo'] == z for q in ani)} anillo(s) {z.lower()}" for z in dict.fromkeys(q["tipo"] for q in ani)), "",
               "elegido por la app: cubre la sección con menos metros" if o.trazado == TRAZADOS[0] else "impuesto")
        lg.add(fase, "Sección cubierta, el peor anillo", "—", 100 * min(q["cobertura"] for q in ani), "%", f"roca a menos de {ALCANCE}·S de un taladro")
        malos = [q["i"] for q in ani if q["cobertura"] < CUBRE - 0.03]
        if malos:
            res.warnings.append(f"Desde estas galerías no se cubre toda la sección en {len(malos)} de {nr} anillos (del {malos[0]} al {malos[-1]}); el peor llega a {100 * min(q['cobertura'] for q in ani):.0f} %. "
                                "Acerca la galería a la veta, perfora desde las dos galerías o cambia el trazado.")
        if any(q["choque"] for q in ani) and o.trazado != TRAZADOS[0]:
            res.warnings.append(f"Hasta {max(q['choque'] for q in ani)} taladro(s) por anillo no se pueden orientar con el equipo dentro de la galería y se omiten.")
        ar = wh * H
        sec0 = [(y, z / kz) for y, z in seccion(0.0, 0.0).exterior.coords]
        outline = [(y, z) for y, z in seccion(0.0, 0.0).exterior.coords]
        vol = min(o.rows_blast, nr) * B * ar
        yb = [y + t * x for y, _ in sec0 for x in (0.0, o.length)]
        lof = lambda p, x_, sg=1.0: [(x_ + kx * z, y + t * x_ * sg, z) for y, z in p]
        scene["lofts"] = [(lof(sec0, 0.0), lof(sec0, o.length), "Tajeo", "#8a8a8a", 0.06)]
        scene.update(box=(0, o.length + kx * H, min(yb), max(yb), 0.0, H), seccion=sec0, deriva=t, inclina=kx, largo=o.length, dy=c,
                     drifts3d=[(list(affinity.translate(drift_polygon(ds), ys, H).exterior.coords), 0.0, o.length + kx * H, "Galería superior"),
                               (list(affinity.translate(drift_polygon(di), yi, -alto_i).exterior.coords), 0.0, o.length, "Galería inferior")][int(o.una_galeria):])
        o.dip_deg = 90.0 if o.transversal else math.degrees(math.atan2(1, abs(c)))
        o.dip_side = 1.0 if c >= 0 else -1.0
        Ls = [(math.dist(q[0], q[1])) for z in ani for q in z["taladros"]]
        Lm, Qr = float(np.mean(Ls)) if Ls else 1.0, float(np.mean([q["kg"] for q in ani]))
        nb = max(1.0, float(np.mean([q["n"] for q in ani])))
        frag = dict(B=B, S=S, q=q, Lc=max(Qr / nb / max(q, 1e-6), 0.1), H=Lm, limit=Bm, K_override=max(Qr, 1e-3) / (B * ar))
        res.p["fan_note"] = "La malla cambia a lo largo del taladro cuando hay abanico; Kuz-Ram usa el espaciamiento de fondo y la carga media por anillo."
        if any(q["tipo"] != "Paralela" for q in ani):              # la boca sin carga de un abanico queda cubierta por los taladros vecinos: no cuenta como taco de banco
            frag["cob"] = max(0.1, float(np.mean([q["cob_carga"] for q in ani])))
            res.p["fan_note"] += f" En la uniformidad n, en vez de la fracción cargada del taladro ({frag['Lc'] / Lm:.2f}) entra la parte de la sección que cubren las cargas ({frag['cob']:.2f}): cerca de la boca los taladros se juntan y la roca sin carga la rompen los vecinos."
        xlabel, ylabel = "Ancho del tajeo y (m)", "Altura z (m)" if kz < 1.001 else "Distancia en el plano del anillo z' (m)"
    elif m == PROD_METHODS[3]:  # VCR
        Qs = 1.5 * math.pi * D ** 3 * ex.rho * 1000
        Dc = o.Et * Qs ** (1 / 3)
        Do = o.delta_o * Dc
        X = (o.f_reb if o.una_galeria else 4 / 3) * Do
        S = o.B_override if o.B_override else o.k_vcr * Do
        T = 12 * D
        lg.add(fase, "Criterio de carguío", "—", "carga esférica (no columna completa)", "",
               "a diferencia de los taladros largos, el VCR carga solo L ≤ 6D por cráter")
        for lab, sym, v, un, eq in [("Carga esférica (L = 6D)", "Q", Qs, "kg", "3πD³ρe/2"),
                                    ("Profundidad crítica", "D_c", Dc, "m", "E_t·Q^(1/3)"),
                                    ("Profundidad óptima", "D_o", Do, "m", "Δ_o·D_c"),
                                    ("Avance por pega", "X", X, "m", f"{o.f_reb:.2f}·D_o" if o.una_galeria else "4/3·D_o"),
                                    ("Espaciamiento", "S", S, "m", f"{o.k_vcr}·D_o (Fig. 24.9: 2.4 m con 165 mm)"),
                                    ("Retacado", "T", T, "m", "12·D")]:
            lg.add(fase, lab, sym, v, un, eq)
        if o.una_galeria:
            vol, frag, sources, z1 = _vcr_ciego(res, o, D, Qs, Do, X, S, add, rows, fase, lg)
            outline = [(0, -o.width / 2), (o.length, -o.width / 2), (o.length, o.width / 2), (0, o.width / 2), (0, -o.width / 2)]
            scene.update(box=(0, o.length, -o.width / 2, o.width / 2, 0, z1), puesto=P.pop("_puesto"))
        else:
            n_bl = max(1, int((o.height - o.corona) / X))
            lg.add(fase, "N° de pegas ascendentes", "n", n_bl, "", "(H − corona)/X")
            rule = "una voladura, carga simétrica" if o.corona < 1.5 * X else (
                "una voladura, cargas espaciadas simultáneas" if o.corona <= 2.0 * X else "dos voladuras separadas")
            lg.add(fase, "Voladura de la corona (Tabla 24.2)", "—", rule, "", f"corona = {o.corona:.1f} m = {o.corona / X:.2f}·X")
            nx = max(1, int(o.length / S))
            ny = max(1, int(o.width / S))
            xs = np.linspace(S / 2, o.length - S / 2, nx)
            ys, _ = _bocas(res, o, ny, S, (0.0, 0.0, -1.0), lg)
            H = o.height
            for x in xs:
                for y in ys:
                    s0 = H - Do - 3 * D
                    add("Cráter", 0, x, y, x, y, H, (0, 0, -1), H, [(s0, s0 + 6 * D, Qs / (6 * D))],
                        [(s0 - T, s0), (H - 0.3, H)], S, S)
            sources = [((xs.min() + xs.max()) / 2, 0.0)]
            outline = [(0, -o.width / 2), (o.length, -o.width / 2), (o.length, o.width / 2), (0, o.width / 2),
                       (0, -o.width / 2)]
            vol = o.length * o.width * X
            scene.update(box=(0, o.length, -o.width / 2, o.width / 2, 0, H))
        xlabel, ylabel = "Largo x (m)", "Potencia y (m)"
        frag = frag if o.una_galeria else dict(B=S, S=S, q=Qs / (6 * D), Lc=6 * D, H=X, limit=1.6 * Do)
        if not (3 <= o.width <= 10):
            res.warnings.append("VCR se adapta bien a yacimientos de 3 a 10 m de potencia (LJ).")
    elif m in (PROD_METHODS[4], PROD_METHODS[8]) and not (m == PROD_METHODS[8] and o.orient_h):
        Hb = o.phase_h if m == PROD_METHODS[8] else o.height
        J = 0.3
        Bm, B = _burden(o, rock, ex, Hb, q, o.f, lg, fase)
        B = min(B, o.B_override) if o.B_override else B
        B = cerrar(B)
        J = 0.3 * B
        L = Hb + J
        S = spacing(B, Hb)
        lg.add(fase, "Sobreperforación", "J", J, "m", "0.3·B" + (" (Konya ec. 6.6)" if konya else ""))
        if not (konya and o.konya_S):
            lg.add(fase, "Espaciamiento", "S", S, "m")
        W = o.room if m == PROD_METHODS[4] else o.width
        nx = max(1, int(o.length / B))
        ny = max(1, round(W / S))
        banco = m == PROD_METHODS[4] and o.piloto is not None and o.piloto.width < W - 0.05
        if banco:
            _banco_piloto(res, rock, ex, o, q, W, Hb, J, B, S, nx, add, charge_column, rows, lines2d, scene, lg)
        ys = np.linspace(-W / 2 + W / (2 * ny), W / 2 - W / (2 * ny), ny)
        for i in range(0 if banco else nx):
            x = (i + 1) * B
            for y in ys:
                sh_ = S / 2 if (o.staggered and i % 2 and ny > 1) else 0
                yy = y + sh_
                if abs(yy) > W / 2 - (0.25 * S if sh_ else 0.0) + 1e-6:   # tresbolillo: no pegado al pilar
                    continue
                cargas, tacos, T, Lch = charge_column(L, B, bottom=True)
                add("Primera fila" if i == 0 else "Producción", i, x, yy, x, yy, Hb, (0, 0, -1), L, cargas, tacos, B, S)
        sources = [(0.0, y) for y in np.linspace(-W / 2, W / 2, 5)]
        outline = [(0, -W / 2), (o.length, -W / 2), (o.length, W / 2), (0, W / 2), (0, -W / 2)]
        vol = min(o.rows_blast, nx) * B * W * Hb
        scene.update(box=(0, o.length, -W / 2, W / 2, 0, Hb))
        xlabel, ylabel = "Avance del banco x (m)", "Ancho y (m)"
        frag = dict(B=B, S=S, q=q, Lc=L - o.k_T * max(10 * D, min(0.7 * B, 25 * D)), H=L, limit=Bm)
        if banco:
            g0 = P["anillos"]
            frag.update(K_override=float(np.mean([r_["kg"] for r_ in g0])) / (B * W * Hb), H=float(np.mean([r_["L"] for r_ in rows])))
        if m == PROD_METHODS[4]:
            _camara(o, scene, lg, W, Hb)
            rec = 1 - o.pillar ** 2 / (o.pillar + o.room) ** 2
            lg.add(fase, "Recuperación (pilares cuadrados)", "R", rec * 100, "%", "1 − Wp²/(Wp + Wo)²")
        else:
            lg.add(fase, "Fases de la cámara", "—", f"{math.ceil(o.height / o.phase_h)} bancos de {o.phase_h} m",
                   "", "galería piloto + destrozas (modo Avance) y banqueo")
    else:  # frontales horizontales: cámaras y pilares frontal, breasting, obra pública horizontal
        if m == PROD_METHODS[6]:  # realce inclinado
            hs = o.height
            inc = math.radians(o.incl_deg)
            L = hs / math.sin(inc)
            Bm, B = _burden(o, rock, ex, L, q, o.f, lg, fase)
            B = min(B, o.B_override) if o.B_override else B
            B = cerrar(B)
            S = spacing(B, L)
            lg.add(fase, "Longitud del barreno inclinado", "L", L, "m", f"h/sen({o.incl_deg:.0f}°)")
            if L > 4.5:
                res.warnings.append("En corte y relleno la perforación no suele superar 4 m (LJ).")
            W = o.width
            ny = max(1, math.ceil(W / S))
            ys = np.linspace(-W / 2 + W / (2 * ny), W / 2 - W / (2 * ny), ny)
            nx = max(1, int(o.length / B))
            for i in range(nx):
                x = (i + 1) * B
                for y in ys:
                    cargas, tacos, T, Lch = charge_column(L, B, bottom=True)
                    add("Primera fila" if i == 0 else "Producción", i, x, y, x, y, 0.0,
                        (math.cos(inc), 0, math.sin(inc)), L, cargas, tacos, B, S)
                    if y == ys[0]:
                        lines2d.append(([x, x + L * math.cos(inc)], [y, y]))
            sources = [(0.0, y) for y in np.linspace(-W / 2, W / 2, 5)]
            outline = [(0, -W / 2), (o.length, -W / 2), (o.length, W / 2), (0, W / 2), (0, -W / 2)]
            vol = min(o.rows_blast, nx) * B * W * hs
            scene.update(box=(0, o.length + L * math.cos(inc), -W / 2, W / 2, 0, hs))
            xlabel, ylabel = "Avance x (m)", "Potencia de la veta y (m)"
            frag = dict(B=B, S=S, q=q, Lc=L - o.k_T * max(10 * D, min(0.7 * B, 25 * D)), H=L, limit=Bm)
            ce_gt = None
        else:
            Hf = o.height if m != PROD_METHODS[8] else o.phase_h
            W = o.room if m == PROD_METHODS[5] else o.width
            Lh = min(o.length, 4.0 if m == PROD_METHODS[7] else o.length)
            L = Lh
            Bm, B = _burden(o, rock, ex, L, q, o.f, lg, fase)
            B = min(B, o.B_override) if o.B_override else B
            B = cerrar(B)
            S = spacing(B, L)
            lg.add(fase, "Longitud de barreno", "L", L, "m", "≤ varilla / brazo del jumbo")
            nz = max(1, int(Hf / B))
            from_top = m != PROD_METHODS[7]  # breasting: cara libre inferior
            roof_c = o.ctrl_roof and not from_top
            walls_c = o.ctrl_walls
            Sc = o.K_c * D
            Bc = min(Sc / 0.8, B)
            off = o.c_off
            z_hi = Hf - off - Bc if roof_c else Hf - 0.2
            zs = [Hf - B * (k + 1) for k in range(nz)] if from_top else [B * (k + 1) for k in range(nz)]
            zs = [z for z in zs if 0.2 <= z <= z_hi]
            if roof_c and (not zs or z_hi - zs[-1] > 0.3 * B):
                zs.append(z_hi)                    # fila de ayuda a B_c del recorte del techo
            if not roof_c:
                zs += [0.15] if from_top else [Hf - 0.15]
            elif from_top:
                zs += [0.15]
            if walls_c:
                Wi = W - 2 * (off + Bc)
                ny = max(2, math.ceil(Wi / S) + 1) if Wi > 0.3 else 1
                ys = np.linspace(-Wi / 2, Wi / 2, ny) if ny > 1 else np.array([0.0])
            else:
                ny = max(1, round(W / S))
                ys = np.linspace(-W / 2 + W / (2 * ny), W / 2 - W / (2 * ny), ny)
            for k, z in enumerate(zs):
                last = k == len(zs) - 1
                for y in ys:
                    cargas, tacos, T, Lch = charge_column(L, B, bottom=True)
                    zona = "Zapatera" if (last and from_top) else ("Contorno" if (last and not roof_c) else
                                                                   ("Primera fila" if k == 0 else "Producción"))
                    add(zona, k, y, z, 0.0, y, z, (1, 0, 0), L, cargas, tacos, B, S)
            if roof_c or walls_c:
                exc = o.exc or ex
                q_c = 90 * D ** 2
                Tc = max(10 * D, 0.3)
                Fc = "2e. Voladura controlada del contorno"
                lg.add(Fc, "Bordes con recorte", "—", ", ".join((["techo"] if roof_c else []) +
                                                              (["hastiales"] if walls_c else [])), "",
                       "Holmberg (corona): S = K·Ø, B = S/0.8, q = 90·Ø²")
                lg.add(Fc, "Espaciamiento de recorte", "S_c", Sc, "m", f"{o.K_c:g}·Ø")
                lg.add(Fc, "Burden de recorte", "B_c", Bc, "m", "S_c/0.8 (≤ B de producción)")
                lg.add(Fc, "Carga lineal de recorte", "q_c", q_c, "kg/m", "90·Ø²")
                lg.add(Fc, "Taco de recorte", "T_c", Tc, "m", "10·Ø (≥ 0.30 m)")
                if o.ctrl_roof and from_top:
                    res.warnings.append("En este banqueo el techo ya está excavado (cara libre superior): el recorte "
                                        "del techo se diseña en la galería piloto (labor de avance).")
                cpts = []
                f_te, f_ha = (ju.fc(0.0, 1.0), ju.fc(1.0, 0.0)) if ju else (1.0, 1.0)
                if ju:
                    lg.add(Fc, "Factor por juntas (techo / hastiales)", "f_c", f"{f_te:.2f} / {f_ha:.2f}", "",
                           "espaciamiento y carga del recorte")
                if roof_c:
                    nr = max(2, math.ceil((W - 2 * off) / (Sc * f_te)) + 1)
                    cpts += [("Recorte de techo", y, Hf - off) for y in np.linspace(-W / 2 + off, W / 2 - off, nr)]
                if walls_c:
                    z0 = min(zs) if zs else 0.15
                    z1 = (Hf - off - Sc) if roof_c else max(zs) if zs else Hf - 0.15
                    nw = max(1, math.ceil((z1 - z0) / (Sc * f_ha)) + 1) if z1 > z0 else 1
                    for yw in (-W / 2 + off, W / 2 - off):
                        cpts += [("Recorte de hastiales", yw, z) for z in np.linspace(z0, z1, nw)]
                det_ = None
                hc = []
                gmax = len(zs) + 1
                for zona, y, z in cpts:
                    fk = f_te if zona == "Recorte de techo" else f_ha
                    det = cartridge_column(L, Tc, q_c * fk, exc, ex, o.contour_charge, o.n_bottom)
                    if det and det.get("warn") and det["warn"] not in res.warnings:
                        res.warnings.append(det["warn"])
                    if det and "cargas" in det:
                        cg, lab = det["cargas"], exc.label() + (f" + {det['nf']} {det['bot'].label()} (fondo)"
                                                                 if det["nf"] else "")
                        det_ = det
                    else:
                        cg, lab = [(Tc, L, q_c * fk)], exc.label()
                    rows.append(new_hole(zona, gmax + (zona == "Recorte de techo"), y, z, 0.0, y, z, (1, 0, 0), L, Tc,
                                         cg, o.D_mm, lab, Bc, Sc * fk, q_c * fk, w_cart=exc.w_cart))
                    if ju:
                        rows[-1]["f_junta"] = fk
                    if det and "cargas" in det:
                        rows[-1]["n_cart"] = det["nc"] + det["nf"]
                        rows[-1]["espaciadores"] = list(det["esp"])
                        rows[-1]["cordon_m"] = (L + 0.30) if o.cord else 0.0
                        hc.append(rows[-1])
                lg.add(Fc, "Taladros de recorte", "n", len(cpts), "", "salen al final del disparo")
                if det_:
                    res.p["cord_esp"] = log_cartridge_column(lg, Fc + " — cartuchos", det_, o.contour_charge, exc,
                                                             o.D_mm, hc, o.cord, o.cord_gm, res.warnings)
                if o.D_mm > 51:
                    res.warnings.append(f"Recorte con Ø {o.D_mm:.0f} mm: S = {Sc:.2f} m; el recorte suele perforarse "
                                        "con 38–51 mm.")
            sources = [(y, Hf if from_top else 0.0) for y in np.linspace(-W / 2, W / 2, 5)]
            outline = [(-W / 2, 0), (W / 2, 0), (W / 2, Hf), (-W / 2, Hf), (-W / 2, 0)]
            vol = W * Hf * L * 0.95
            scene.update(box=(0, L, -W / 2, W / 2, 0, Hf), front=True)
            if m == PROD_METHODS[5]:
                _camara(o, scene, lg, W, Hf)
            xlabel, ylabel = "Ancho y (m)", "Altura z (m)"
            frag = dict(B=B, S=S, q=q, Lc=L - o.k_T * max(10 * D, min(0.7 * B, 25 * D)), H=L, limit=Bm)
    slot_rel = None
    if o.slot_on and m in (*PROD_METHODS[:3], LARGOS) and rows:      # el VCR no lleva chimenea slot
        slot_rel, order = _add_slot(res, rock, ex, o, rows, order, scene, lg, outline, lines2d)
    o._ex_bulk_em = bool(ex.granel and "ANFO" not in ex.name)
    if o.domains is not None and o.domains.on and m in DOMAIN_METHODS and rows:
        res.p["domains"] = apply_domains(rows, o, PROD_METHODS, o.domains, rock, ex.w_cart, lg, res.warnings)
    if o.ex_fondo is not None and o.agua_fondo > 0 and rows:
        P["kg_fondo"] = _combinar(rows, o, lg)
    res.holes = finalize_holes(rows, order)
    charge_warnings(res)
    Lmax = float(res.holes.L.max()) if len(res.holes) else 0.0
    if m in (*PROD_METHODS[:3], LARGOS) and len(res.holes):
        hp = res.holes[res.holes.grupo >= 0]
        Fq = "2b. Carga de los taladros largos"
        if o.full_column:
            Lc = hp.cargas.map(lambda c: sum(b - a for a, b, _ in c))
            lg.add(Fq, "Criterio de carguío", "—", "columna continua en toda la longitud", "",
                   "límite de carga = L − taco de boca" + (" − tapón de fondo" if m != PROD_METHODS[2] and
                                                            o.breakthrough else "") + "; iniciador en el fondo")
            lg.add(Fq, "Longitud cargada media / máx.", "L_c", f"{Lc.mean():.2f} / {Lc.max():.2f}", "m",
                   f"{100 * Lc.sum() / hp.L.sum():.0f} % de la longitud perforada")
            lg.add(Fq, "Iniciador (booster + detonador)", "l_i", o.primer_len, "m",
                   "ubicado en el fondo del taladro, dentro de la columna")
            lg.add(Fq, "Carga máxima por taladro", "Q_max", float(hp.kg.max()), "kg",
                   f"q = {q:.2f} kg/m × L_c (sin seccionar)")
        else:
            lg.add(Fq, "Criterio de carguío", "—", "cargas espaciadas / fondo + columna", "",
                   f"carga máx. por sección {o.q_deck_max:.0f} kg")
    if Lmax > 0:
        lg.add("2b. Control de desviación", "Desviación al fondo del taladro más largo", "α·L", o.alpha * Lmax, "m",
               f"α = {o.alpha * 100:.1f} %, L = {Lmax:.1f} m")
        if Lmax >= 8 and o.alpha > 0.03:
            res.warnings.append(f"Desviación de {o.alpha * 100:.1f} % en taladros de {Lmax:.0f} m: el curso de taladros "
                                f"largos considera aceptable 2–3 % (en frentes se tolera hasta 5 %).")
        res.p["burden_table"] = burden_table(rock, ex, o, Lmax, q)
        if m in (*PROD_METHODS[:4], LARGOS):
            Lcap = o.Lmax_ft * 0.3048
            n_over = int((res.holes.L > Lcap + 1e-6).sum())
            lg.add("2b. Control de desviación", "Capacidad de perforación del equipo", "L_máx", Lcap, "m",
                   f"{o.Lmax_ft:.0f} pies (Simba)")
            lg.add("2b. Control de desviación", "Barras para el taladro más largo", "n", math.ceil(Lmax / (o.rod_ft * 0.3048)),
                   "", f"barras de {o.rod_ft:.0f} pies")
            if n_over:
                res.warnings.append(f"{n_over} taladro(s) superan la capacidad del equipo ({o.Lmax_ft:.0f} pies = {Lcap:.1f} m; "
                                    f"el más largo mide {Lmax:.1f} m): reduzca la altura entre subniveles, agregue un "
                                    f"subnivel intermedio o perfore desde ambos niveles.")
    if m in ANILLO:
        lg.add("2c. Tiempos (Onederra y Chitombo 2007)", "Retardo entre taladros de un anillo", "Δt",
               "3–15 ms/m de burden; cooperación óptima 5–25 ms", "", "")
    res.relief = slot_rel if slot_rel is not None else \
        pd.DataFrame(columns=["x", "y", "d_mm", "X0", "Y0", "Z0", "ux", "uy", "uz", "L"])
    res.zone_order = [z for z in order if z in set(res.holes.zona)]
    res.zone_colors = colors_for(order)
    res.sources = sources
    if slot_rel is not None and len(slot_rel) and m not in ANILLO:
        res.sources = [(r.x, r.y) for r in slot_rel.itertuples()]
    res.view2d = dict(kind="plan" if outline and m not in (*ANILLO, PROD_METHODS[5], PROD_METHODS[7]) else "front",
                      outline=outline, openings=[], lines=lines2d, xlabel=xlabel, ylabel=ylabel)
    res.scene3d = scene
    if P.get("drill2d"):
        res.view2d["drill"] = P["drill2d"]
    if res.p.get("domains"):
        _domain_view(res, o, outline)
    if m in (PROD_METHODS[0], PROD_METHODS[1], PROD_METHODS[3]) and len(res.holes) and not o.una_galeria:
        _parallel_drilling(res, o, scene, lg)
    if scene.get("puesto") and len(res.holes):
        _vista_galeria(res, scene, lg)
    P["vol"] = vol
    if m in ANILLO:  # en 2D sólo el primer anillo
        res.p["view_filter"] = "Primera fila"
    kg_blast = _kg_per_blast(res, o)
    P["rows_blast"] = o.rows_blast
    P["blast_all"] = (m in (PROD_METHODS[3], PROD_METHODS[5], PROD_METHODS[7]) and not o.una_galeria or (m == PROD_METHODS[8] and o.orient_h))
    ce_gt = 1000 * kg_blast / (vol * rock.rho) if vol else np.nan
    lg.add("3. Resultados", "Explosivo por voladura", "Q", kg_blast, "kg", f"{o.rows_blast} fila(s)/sección(es)")
    lg.add("3. Resultados", "Consumo específico", "CE", ce_gt, "g/t")
    if m in (PROD_METHODS[6], PROD_METHODS[7]) and not (150 <= ce_gt <= 330):
        res.warnings.append(f"Consumo de {ce_gt:.0f} g/t; LJ indica 200–260 g/t en corte y relleno.")
    # costos, taladros y perforación de una sola voladura, igual que el volumen; la chimenea slot se informa aparte
    hb = res.holes[(res.holes.grupo >= 0) & (P["blast_all"] | (res.holes.grupo < o.rows_blast))]
    P["f_perf"] = min(1.0, frag["H"] / o.height) if m == PROD_METHODS[3] and not o.una_galeria else 1.0
    lg.add("3. Resultados", "Perforación por voladura", "—", P["f_perf"] * float(hb.L.sum()), "m",
           "taladros de la voladura" + (" × altura de la tajada / longitud del taladro" if P["f_perf"] < 1 else ""))
    nd = P.get("cargas_taladro", 1)                                  # VCR invertido: un detonador por rebanada
    res.summary = summary_common(res, vol, rock.rho, cost and (dict(cost, acc=cost["acc"] * nd) if nd > 1 else cost), extra={"Volumen por voladura (m³)": vol}, holes=hb, f_perf=P["f_perf"])
    m_cd, m_es = res.p.get("cord_esp", (0.0, 0.0))
    pvc_m = float(hb["pvc_m"].fillna(0).sum()) if "pvc_m" in hb else 0.0
    add_cord_cost(res.summary, m_cd, m_es, cost, vol, rock.rho,
                  extra_m=pvc_m, extra_cost=pvc_m * (cost or {}).get("pvc", 0.0),
                  extra_label="Tubo de PVC" if pvc_m else None)
    res.summary["Explosivo total (kg)"] = kg_blast
    res.summary["Factor de carga (kg/m³)"] = kg_blast / vol if vol else np.nan
    res.summary["Factor de carga (g/t)"] = ce_gt
    todo = res.holes[res.holes.grupo >= 0]
    res.summary["Taladros de toda la malla dibujada"] = len(todo)
    res.summary["Perforación de toda la malla dibujada (m)"] = float(todo.L.sum())
    res.summary["Explosivo de toda la malla dibujada (kg)"] = float(todo.kg.sum())
    if res.p.get("slot"):
        sl = res.p["slot"]
        res.summary["Chimenea slot: explosivo (kg)"] = sl["kg"]
        res.summary["Chimenea slot: taladros cargados"] = sl["n"]
        res.summary["Chimenea slot: perforación (m)"] = sl["drill"]
    if res.p.get("domains"):
        dm = res.p["domains"]
        for c in dm["contacts"]:
            res.summary[f"ELOS {c['name'].lower()} (m)"] = c["elos"]
        res.summary["Dilución estimada (%)"] = 100 * dm["dilution"]
        res.summary["Mineral por metro de corrida (t/m)"] = dm["t_ore"]
        if dm["t_plan"]:
            res.summary["Dilución planeada (%)"] = 100 * dm["dil_plan"]
            res.summary["Estéril por abrir más que la veta (t/m)"] = dm["t_plan"]
        res.summary["Estéril por sobrerotura (t/m)"] = dm["t_waste"] - dm["t_plan"]
        if dm["grade_dil"] is not None:
            res.summary[f"Ley diluida ({dm['unit']})"] = dm["grade_dil"]
        for k, v in (dm.get("rp") or {}).get("summary", {}).items():
            res.summary[k] = v
    if getattr(lg, "aviso", None):
        res.warnings.append(lg.aviso)
    if ex.De_eq(o.D_mm) < 0.6 * o.D_mm:
        res.warnings.append(f"El cartucho llena poco el taladro de {o.D_mm:.0f} mm: equivale a uno de {ex.De_eq(o.D_mm):.0f} mm lleno. " + (
            "El VCR necesita una carga que llene el taladro: usa explosivo a granel o cartuchos de ese diámetro." if m == PROD_METHODS[3] else
            "La malla sale cerrada; con explosivo a granel o cartuchos más gruesos se abre."))
    res.frag = dict(B=frag["B"], S=frag["S"], q=frag["q"], Lc=max(frag["Lc"], 0.2), H=frag["H"], d_mm=o.D_mm,
                    W=o.e_coll + o.alpha * frag["H"], rws=ex.rws * 100, modo="optimizar", B_limit=frag["limit"],
                    K_override=frag.get("K_override"), cob=frag.get("cob"), zona="producción")
    return res


def _del_centro(b, f, cz):
    """Orden de un taladro dentro del anillo: 0 es el que sigue el eje de la veta y crece hacia las cajas."""
    v = np.asarray(f, float) - np.asarray(b, float)
    e = np.array([cz, 1.0]) / math.hypot(cz, 1)
    a = math.acos(min(1.0, abs(float(v @ e)) / max(float(np.hypot(*v)), 1e-9)))
    if float(v @ e) * v[1] < 0:                                      # más allá de la perpendicular a la veta
        a = math.pi - a
    return round(10 * a + 0.1 * abs(float(b[0]) - cz * float(b[1])), 4)


def _combinar(rows, o, lg):
    """Fondo mojado con explosivo resistente y el resto con el de la malla. Devuelve los kg del fondo."""
    q2, kg2, n = o.ex_fondo.q_lineal(o.D_mm / 1000), 0.0, 0
    for r in rows:
        if r["grupo"] < 0 or r["uz"] > -0.3 or not r["cargas"]:
            continue
        s = r["L"] - (o.agua_fondo + MARGEN_AGUA) / abs(r["uz"])
        c = [(a, min(b, s), q) for a, b, q in r["cargas"] if min(b, s) - a > 0.02] + [(max(a, s), b, q2) for a, b, q in r["cargas"] if b - max(a, s) > 0.02]
        kg2 += sum((b - a) * q2 for a, b, _ in c if a >= s - 1e-9)
        r["cargas"], r["kg"], n = c, float(sum((b - a) * q for a, b, q in c)), n + 1
    F = "2d. Agua en los taladros"
    lg.add(F, "Carga combinada", "—", f"{n} taladros", "", f"{o.ex_fondo.name} en el fondo y el explosivo de la malla arriba")
    lg.add(F, "Tramo con explosivo resistente", "—", o.agua_fondo + MARGEN_AGUA, "m", f"agua medida + {MARGEN_AGUA:.1f} m de margen (criterio propio)")
    lg.add(F, "Explosivo resistente", "Q₂", kg2, "kg", "toda la malla dibujada")
    return kg2


MARGEN_AGUA = 0.5
FAN_SLOT = "Slot: ensanche en abanico"
SLOT_ZONES = ["Slot: arranque", "Slot: cuadrante 1", "Slot: cuadrante 2", "Slot: cuadrante 3", "Slot: franqueo",
              "Slot: destroza", "Slot: contorno", "Slot: ensanche", FAN_SLOT]


def _vcr_ciego(res, o, D, Qs, Do, X, S, add, rows, fase, lg):
    """VCR invertido: taladros ciegos desde la galería inferior, con una carga esférica por rebanada, todas en un solo disparo de abajo hacia arriba.
    Devuelve (volumen, datos de fragmentación, caras libres, altura rota)."""
    n = max(1, int(o.height / X + 1e-6))
    H = n * X
    ds = labor_paralelos(o)
    g = drift_polygon(ds, ds.drift_y)
    alto = g.bounds[3]
    g = affinity.translate(g, 0, -alto)
    nx, ny = max(1, int(o.length / S)), max(1, int(o.width / S))
    ys, _ = _bocas(res, o, ny, S, (0.0, 0.0, -1.0), lg)
    for i, x in enumerate(np.linspace(S / 2, o.length - S / 2, nx)):
        for y in ys:
            zr = g.intersection(LineString([(y, -alto - 1), (y, 1)])).bounds
            zr = zr[3] if zr else 0.0                                       # el techo de la galería sobre ese taladro
            z_ = min(Do, X - 3 * D)                                         # la carga no pasa del borde de su rebanada (Liu y otros, 2018)
            cg = [(z_ + k * X - 3 * D - zr, z_ + k * X + 3 * D - zr, Qs / (6 * D)) for k in range(n)]
            add("Cráter", i, x, y, x, y, zr, (0, 0, 1), cg[-1][1], cg, list(zip([0.0] + [c[1] for c in cg[:-1]], [c[0] for c in cg])), S, S)
            rows[-1].update(pv_y=y, pv_z=-alto + ds.pivot_h)
    r = min(o.rows_blast, nx)
    vol = r * S * o.width * H
    dt = max(retardo_rebanadas(X), 0.25)
    V, libre = espacio_abajo(ds, r * S, vol)
    for a in (("Tipo", "—", "VCR invertido, frente ciego", "", "se perfora y se carga desde la galería inferior; arriba queda roca"),
              ("Rebanadas por taladro", "n", n, "", "alto pedido / avance por rebanada"), ("Altura que rompe", "H", H, "m", f"{n} × {X:.2f} m"),
              ("Relleno inerte entre cargas", "—", X - 6 * D, "m", "avance − 6·D"), ("Retardo mínimo entre rebanadas", "Δt", 1000 * dt, "ms", "el mayor entre 1.5·X = v₀·t + g·t²/2, con v₀ = 20 m/s, y los 250 ms que usaron Liu y otros (2018)"),
              ("Duración del disparo de una fila", "—", (n - 1) * dt, "s", "la rebanada de abajo sale primero"),
              ("Roca que debe recibir la galería", "—", V, "m³", "primer disparo: 1.3·V menos el 20 % que puede quedar arriba (Liu y Tran, 2000)"), ("Espacio libre en la galería", "—", libre, "m³", "bajo la voladura más el talud de 0.7 veces su alto")):
        lg.add(fase, *a)
    if H < o.height - 0.3:
        res.warnings.append(f"VCR invertido: con rebanadas de {X:.2f} m se rompen {H:.1f} m de los {o.height:.1f} m pedidos.")
    if V > libre:
        res.warnings.append(f"VCR invertido: el primer disparo necesita {V:.0f} m³ libres y la galería tiene unos {libre:.0f} m³. La roca puede trancarse: rompe hasta unos {max(H * libre / V, X):.0f} m de alto en el primer disparo, "
                            "o amplía la galería. Los disparos siguientes tienen además el hueco del anterior, si está limpio.")
    if 10 <= H <= SUBE_MAX:
        res.warnings.append(f"VCR invertido de {H:.0f} m: hacia arriba hay una sola cara libre. En la prueba de Liu y otros (2018), con taladros de 250 mm, rebanadas de 3 m y 75 ms entre ellas, el hueco se fue cerrando y casi no rompió a los 12 m. "
                            "Usa rebanadas de D_o o menos y retardos de 250 ms o más.")
    if H > SUBE_MAX:
        res.warnings.append(f"VCR invertido de {H:.0f} m en un solo disparo: Liu y otros (2018) citan 15 m en la mina Elandsrand y un máximo de 29 m con taladros de 114 mm. Es un caso fuera de lo habitual.")
    scene = dict(poly=g, ds=ds, nombre="Galería inferior (perforación, carga y limpieza)", H=H, W=o.width)
    res.p["_puesto"], res.p["cargas_taladro"], res.p["retardo_rebanada"] = scene, n, 1000 * dt
    res.p["note"] = ("VCR invertido (frente ciego): se perfora y se carga desde la galería inferior. Cada taladro lleva una carga esférica (L ≤ 6D) por rebanada, con relleno inerte entre ellas y un "
                     "detonador por carga. Sale completo en un disparo, de la rebanada de abajo a la de arriba, porque nadie debe entrar bajo el tajeo abierto para recargar.")
    return vol, dict(B=S, S=S, q=Qs / (6 * D), Lc=6 * D, H=X, limit=1.6 * Do), [(0.0, float(y)) for y in ys], H


def _banco_piloto(res, rock, ex, o, q, W, Hb, J, B, S, nx, add, charge_column, rows, lines2d, scene, lg):
    """Banco de una cámara perforado desde una galería piloto más angosta: taladros verticales donde cabe el equipo y abanico hacia los pilares."""
    ds = o.piloto
    pu = _Puesto(ds, ds.drift_y, Hb, 1.0, False)
    a, comp = trazar_anillo([(Polygon([(-W / 2, -J), (W / 2, -J), (W / 2, Hb), (-W / 2, Hb)]), pu)], 0.0, S, TRAZADOS[0])
    ani, an = [], lambda t: math.atan2(t[1][1] - t[0][1], t[1][0] - t[0][0])
    for i in range(nx):
        x, kg = (i + 1) * B, 0.0
        for j, t in enumerate(a.taladros):
            b0, f0, tipo, pv, _ = t
            L = math.dist(b0, f0)
            if tipo == "paralelo":
                cargas, tacos, _, _ = charge_column(L, B, bottom=True)
            else:                                                            # boca descargada: los taladros del abanico se juntan ahí
                da = min([abs((an(k) - an(t) + math.pi) % (2 * math.pi) - math.pi) for k in a.taladros if k is not t] or [0.5])
                s0 = max(1.0, min(0.6 * L, 0.5 * S / max(da, 1e-3)))
                s0 = min(0.75 * L, s0 * 1.35) if j % 2 else s0
                cargas, tacos = [(s0, L, q)], [(0.0, s0)]
            if b0[1] > Hb + 1e-6:                                            # boca en la pared de la galería: el tramo por encima del banco no se carga
                e_ = min((b0[1] - Hb) / (b0[1] - f0[1]) * L + 0.3, L - 0.3) if b0[1] - f0[1] > 1e-6 else L - 0.3
                cargas, tacos = [(max(s0_, e_), s1, q_) for s0_, s1, q_ in cargas], [(0.0, max(cargas[0][0], e_))]
            u, c = (f0 - b0) / L, b0 + 0.75 * (f0 - b0)
            add("Primera fila" if i == 0 else "Producción", i, x, c[0], x, b0[0], b0[1], (0.0, u[0], u[1]), L, cargas, tacos, B, S)
            rows[-1].update(pv_y=float(pv[0]), pv_z=float(pv[1]))
            kg += sum((s1 - s0_) * q_ for s0_, s1, q_ in cargas)
        ani.append(dict(i=i + 1, x=x, tipo=a.tipo, n=len(a.taladros), m=a.metros, kg=kg, cobertura=a.cobertura, choque=a.choque, lmax=a.lmax, taladros=a.taladros,
                        seccion=[(-W / 2, 0.0), (W / 2, 0.0), (W / 2, Hb), (-W / 2, Hb), (-W / 2, 0.0)], comparacion=[(k.pedido, k.tipo, len(k.taladros), k.metros, k.cobertura, k.lmax) for k in comp], socava=(0.0, 0.0)))
    dm_ = o.domains or DomainOptions()
    r_, tr_ = traslape(rock, q, ex.De_eq(o.D_mm), S, dm_.K, dm_.alpha, dm_.n_ob)
    res.p.update(anillos=ani, galerias=[list(pu.poly.exterior.coords)], rotura=dict(r=r_, S=S, traslape=tr_, burden=2 * r_ / B - 1), techo_izq=False, mejora=None, nom_seccion="Banco")
    scene.update(seccion=[(-W / 2, 0.0), (W / 2, 0.0), (W / 2, Hb), (-W / 2, Hb)], deriva=0.0, inclina=0.0, anillo_banco=True)
    F = "2a. Galería piloto y equipo"
    lg.add(F, "Trazado de cada fila", "—", a.tipo.lower(), "", "la galería es más angosta que la cámara: vertical donde cabe el equipo y abanico hacia los pilares")
    lg.add(F, "Taladros por fila", "n", len(a.taladros), "")
    lg.add(F, "Sección cubierta", "—", 100 * a.cobertura, "%", f"roca a menos de {ALCANCE}·S de un taladro")
    if a.cobertura < CUBRE - 0.03:
        res.warnings.append(f"Desde una galería piloto de {ds.width:.1f} m solo se cubre {100 * a.cobertura:.0f} % del banco de {W:.1f} m: ensancha la galería o cierra la malla.")
    if len({t[2] for t in a.taladros} & {"abanico"}):
        res.warnings.append("Los taladros en abanico apuntan a los pilares: revisa su rotura en «Dilución por voladura» o abre la galería piloto a todo el ancho de la cámara.")


def _camara(o, scene, lg, W, Hb):
    """Galería piloto, cámara ya banqueada y pilares: dónde trabaja el equipo y qué roca se queda."""
    h, x1 = o.h_head, o.length + max(3.0, 0.5 * W)
    ds = o.piloto if o.piloto is not None and o.piloto.width < W - 0.05 else replace(o.piloto or DrillSetup(), kind="Rectangular", width=W, height=h, drift_y=0.0)
    g = affinity.translate(drift_polygon(ds, ds.drift_y), 0, Hb)
    vert = o.method == PROD_METHODS[4]
    scene["drifts3d"] = [(list(g.exterior.coords), 0.0, x1, "Galería piloto" + (" (desde aquí se perfora)" if vert else " (cara libre de arriba)"))]
    p, a = o.pillar + o.room, o.pillar
    xp = [(k * p - a, k * p) for k in range(0, math.ceil((x1 + a) / p) + 1) if k * p - a < x1]
    ancha = ds.width >= W - 0.05
    z1 = Hb + (h if ancha else 0.0)                                     # con galería angosta la roca sigue sobre el banco a ambos lados
    scene["pilares"] = [(u, v, y0, y0 + a, 0.0, z1) for u, v in xp for y0 in (W / 2, -W / 2 - a)]
    scene["camaras"] = [(-max(4.0, W), 0.0, -W / 2, W / 2, 0.0, z1, "Cámara ya banqueada" + ("" if vert else " (desde aquí perfora el jumbo)"))]
    if not ancha:
        scene["camaras"].append((-max(4.0, W), 0.0, ds.drift_y - ds.width / 2, ds.drift_y + ds.width / 2, Hb, Hb + ds.height, "Galería piloto sobre la cámara abierta"))
    scene["banco"] = dict(Hb=Hb, h=ds.height, vert=vert, x1=x1, x0=-max(4.0, W))
    F = "2a. Galería piloto y equipo"
    lg.add(F, "Galería piloto", "—", f"{ds.width:.2f} × {ds.height:.2f} m", "", "piso sobre el banco; abierta antes, en avance")
    lg.add(F, "Esbeltez del pilar, antes y después del banqueo" if ancha else "Esbeltez del pilar tras el banqueo", "w/h", f"{a / h:.2f} → {a / z1:.2f}" if ancha else f"{a / z1:.2f}", "", "NIOSH: en minas de caliza bajó de 1.73 a 0.92 en promedio; las 9 fallas de pilar tenían 1.5 o menos")
    if vert:
        scene["puesto"] = dict(poly=g, ds=ds, nombre="Galería piloto (desde aquí se perfora)", H=Hb, W=W)


def _vista_galeria(res, scene, lg):
    """Sección con la galería, el pivote y el carrusel de cada taladro de la primera fila, y revisión del espacio."""
    k = scene["puesto"]
    g, ds, H, W, h = k["poly"], k["ds"], k["H"], k["W"], res.holes
    if "pv_y" not in h:
        h["pv_y"], h["pv_z"] = np.nan, np.nan
    e = np.where(h.uz < 0, ds.pivot_h, 0.0)
    h["pv_y"], h["pv_z"] = h.pv_y.fillna(h.Y0), h.pv_z.fillna(h.Z0 + e)
    g_ = g.buffer(0.02)                                                   # el ángulo se busca grado a grado
    h["alcance"] = [rig_fits(g_, ds, (r.pv_y, r.pv_z), feed_angle(r.uy, r.uz)) for r in h.itertuples()]
    mal = int((~h.alcance).sum())
    lg.add("2a. Galería piloto y equipo" if scene.get("banco") else "2a. Labor de perforación y equipo", "Taladros donde no cabe el equipo", "—", mal, "", "carrusel girado con el taladro, contra la galería")
    if mal:
        res.warnings.append(f"En {mal} de {len(h)} taladros el carrusel choca con la galería: agranda la galería, baja el pivote o aléjalos de la pared.")
    f = h[h.grupo == h.grupo.min()]
    at = lambda r, s: ([r.Y0, r.Y0 + r.uy * s], [r.Z0, r.Z0 + r.uz * s])
    car = [list(carousel(ds, (r.pv_y, r.pv_z), feed_angle(r.uy, r.uz)).exterior.coords) for r in (f.loc[f.pv_y.idxmin()], f.loc[f.pv_y.idxmax()])] if len(f) else []
    res.p["section_view"] = dict(stope=[(-W / 2, H), (W / 2, H), (W / 2, 0.0), (-W / 2, 0.0), (-W / 2, H)], drifts=[list(g.exterior.coords)], holes=[(*at(r, r.L), bool(r.alcance), int(r.id)) for r in f.itertuples()],
                                 charges=[([r.Y0 + r.uy * a, r.Y0 + r.uy * b], [r.Z0 + r.uz * a, r.Z0 + r.uz * b]) for r in f.itertuples() for a, b, _ in r.cargas],
                                 pivots=[(r.pv_y, r.pv_z, bool(r.alcance)) for r in f.itertuples()], carousels=car, H=H, others=[])
    if not scene.get("banco"):
        scene["stope_sec"] = res.p["section_view"]["stope"]
        scene["drifts3d"] = [(list(g.exterior.coords), scene["box"][0], scene["box"][1], k["nombre"])]
    scene.pop("puesto")


def _slot_ciego(res, so, H):
    """Lo que cambia en una chimenea que no llega a otra labor."""
    from nucleo.evidencia import alivio_necesario
    f = so.D2_mm * math.sqrt(7 if so.cut.startswith("Malla") else so.NB)
    if so.blast.startswith("Por tramos"):
        res.warnings.append("Chimenea slot ciega por tramos: para cargar el segundo tramo habría que entrar bajo la chimenea abierta. Dispárala completa en un solo disparo.")
    elif H > 28:
        res.warnings.append(f"Chimenea slot ciega de {H:.0f} m en un solo disparo: la mina Ernest Henry solo planifica hasta 28 m, y le costó dos etapas de mejora (Purvis y Liu, 2017).")
    elif H >= 3.4 and f < 0.9 * alivio_necesario(H):
        n = math.ceil((alivio_necesario(H) / so.D2_mm) ** 2)
        res.warnings.append(f"Chimenea slot ciega: los vacíos equivalen a {f:.0f} mm y para romper {H:.0f} m de una vez se usan cerca de {alivio_necesario(H):.0f} mm (Rouse, 2024; Hawtin y otros, 2021). "
                            + (f"Con {n} vacíos de {so.D2_mm:.0f} mm se llega." if n <= 7 else "Usa vacíos más grandes."))


def _ensanche_abanico(res, rock, ex, o, so, hs, rows, W, W0, yc, thick, H, lg):
    """Abanicos dentro del espesor de la cámara slot: cada taladro rompe de costado hacia la cámara, del centro hacia las cajas (Henning y otros, 2001, fig. 5)."""
    c, _, wh, kx = veta(o)
    beta = math.atan(kx)
    kz, D = 1 / math.cos(beta), o.D_mm / 1000
    cz, q = c / kz, ex.q_lineal(D)
    ds, di = replace(o.drill or DrillSetup(), full_width=False), o.other or DrillSetup()
    di = replace(di, pivot_h=ds.pivot_h, car_w=ds.car_w, car_h=ds.car_h, car_dz=ds.car_dz)
    ai = di.section().polygon.bounds[3]
    sup, inf = _Puesto(ds, c * H / 2 + ds.drift_y, H * kz, kz, False), _Puesto(di, -c * H / 2 + di.drift_y, -ai * kz, kz, True)

    def sec(a, b):
        f = lambda z: c * (z - H / 2)
        return Polygon([(f(a) - wh / 2, a * kz), (f(a) + wh / 2, a * kz), (f(b) + wh / 2, b * kz), (f(b) - wh / 2, b * kz)])
    B, S = res.p["largos"]["B"], res.p["largos"]["S"]
    Be = F_ENSANCHE * B
    n = max(2, math.ceil(thick / S))
    partes = {DESDE[0]: [(sec(0.0, H), sup)], DESDE[1]: [(sec(0.0, H), inf)], DESDE[2]: [(sec(H / 2, H), sup), (sec(0.0, H / 2), inf)]}[o.desde]
    a, _ = trazar_anillo(partes, cz, Be, TRAZADOS[3])
    lado = lambda p: p[0] - (yc + cz * (p[1] - H * kz))              # distancia al eje de la cámara
    todo = sec(0.0, H)
    T = []
    for b0, f0, _, _, sube in a.taladros:
        if abs(lado(f0)) < W / 2 + 0.25 * Be:
            continue
        L, u = math.dist(b0, f0), (np.asarray(f0) - b0) / math.dist(b0, f0)
        g = todo.intersection(LineString([b0, f0]))
        s0 = Point(b0).distance(g) if not g.is_empty else L
        dl = lado(f0) - lado(b0)
        if abs(lado(b0)) < W / 2 and abs(dl) > 1e-6:                   # dentro de la cámara no lleva carga
            s0 = max(s0, L * (math.copysign(W / 2, lado(f0)) - lado(b0)) / dl)
        ve = [math.acos(max(-1.0, min(1.0, float(u @ ((np.asarray(q_[1]) - q_[0]) / math.dist(q_[0], q_[1])))))) for q_ in a.taladros if q_[4] == sube and q_[1] is not f0]
        s0 = min(max(s0 + 0.3, 0.5 * Be / max(min(ve or [0.5]), 1e-3)), 0.75 * L)
        T.append((_del_centro(b0, f0, cz), b0, f0, u, L, s0))
    if not T:
        return None
    T.sort(key=lambda t: t[0])
    t0 = float(hs.t_slot.max()) if "t_slot" in hs and hs.t_slot.notna().any() else None
    kg = 0.0
    for k, (oc, b0, f0, u, L, s0) in enumerate(T):
        for j in range(n):
            x = -thick + (j + 0.5) * thick / n
            rows.append(new_hole(FAN_SLOT, -20 + len(SLOT_ZONES) - 1, float(f0[0]), float(f0[1]), x + b0[1] * math.sin(beta), b0[0], b0[1] * math.cos(beta), (u[1] * math.sin(beta), u[0], u[1] * math.cos(beta)),
                                 L, s0, [(s0, L, q)], o.D_mm, ex.label(), Be, thick / n, q, w_cart=ex.w_cart, tacos=[(0.0, s0)]))
            rows[-1]["orden_c"] = oc
            if t0 is not None:
                rows[-1]["t_slot"] = round(t0 + 100 * (k + 1) + 25 * j)
            kg += rows[-1]["kg"]
    m = n * sum(t[4] for t in T)
    V = max(W0 - W, 0.0) * H * thick
    F = "0a. Ensanche en abanico hasta las cajas"
    for r in (("Abanicos en el espesor de la cámara", "n", n, "", f"uno cada {thick / n:.2f} m, no más que S"), ("Taladros por abanico, los dos lados", "—", len(T), "", "solo los que rompen fuera de la cámara"),
              ("Burden lateral en el fondo", "B_e", Be, "m", f"{F_ENSANCHE}·B: el ensanche va más cargado que la producción, como en Bousquet 2 (0.85 contra 0.4 a 0.7 kg/t)"),
              ("Roca que abre", "V", V, "m³", "(ancho del tajeo − cámara) × alto × espesor"), ("Consumo del ensanche", "CE", kg / (V * rock.rho) if V else 0.0, "kg/t", "Henning y otros (2001) usan 0.85 en el slot"),
              ("Salida", "—", "del centro hacia las cajas", "", "en el mismo disparo de la cámara, después de ella" + (": 100 ms entre un taladro y el siguiente, 25 ms entre abanicos (criterio propio)" if t0 is not None else ""))):
        lg.add(F, *r)
    res.warnings.append("Ensanche del slot en abanico: perfóralo y cárgalo antes de abrir la cámara, y dispáralo en el mismo disparo o desde una galería que siga en pie. Con la cámara abierta, "
                        + ("esa zona queda bajo el tajeo." if o.desde == DESDE[1] else "el piso de la galería ya no está ahí."))
    return dict(kg=kg, n=n * len(T), m=m, planos=n, V=V, Be=Be)


F_ENSANCHE = 0.8


def _add_slot(res, rock, ex, o: ProdOptions, rows, order, scene, lg, outline, lines2d):
    """Chimenea slot (cara libre inicial) en el extremo del tajeo, con ensanche de caja a caja; las filas o
    anillos de producción salen hacia ella con su propio burden y espaciamiento."""
    m = o.method
    so = o.slot or SlotOptions(widen=True)
    W = o.width
    yc, kx = 0.0, 0.0
    if m == LARGOS:
        c, _, W, kx = veta(o)
        H, base, dip, side = o.height, 0.0, math.degrees(math.atan2(1, abs(c))), 1.0 if c >= 0 else -1.0
        abajo = o.desde == DESDE[1]
        g = (o.other if abajo else o.drill) or DrillSetup()
        a_g = g.section().floor_width
        if o.desde != DESDE[2]:
            so = replace(so, direction=SLOT_DIR[int(abajo)])
        yc = c * H / 2 + min(max(0.0, g.drift_y - max(a_g - min(W, a_g), 0) / 2), g.drift_y + max(a_g - min(W, a_g), 0) / 2)      # centrado en la veta, sin salir de la galería
        if abs(yc - c * H / 2) > W / 2:
            res.warnings.append("La chimenea slot cae fuera de la veta porque la galería está muy lejos: se perfora donde alcanza el equipo.")
        if o.una_galeria:
            so = replace(so, blind=True, toe_gap=0.0, T_fondo=0.0, drift_w=g.width, drift_h=g.height)
            _slot_ciego(res, so, H)
    elif m == PROD_METHODS[2]:
        z_lo = -o.down_h if o.fan_type != "Ascendente" else 0.0
        z_top = o.drift_h + (o.up_h if o.fan_type != "Descendente" else 0.0)
        H, base, dip, side = z_top - z_lo, z_lo, 90.0, 1.0
    else:
        H, base = o.height, 0.0
        dip = o.dip_deg if m in (PROD_METHODS[0], PROD_METHODS[1]) else 90.0
        side = o.dip_side
    from dataclasses import replace as _rep
    W0 = W
    fan_ = False
    if m == LARGOS:
        W = min(W, a_g)
        fan_ = o.ensanche_fan and so.widen and W0 > W + 0.5
    elif m == PROD_METHODS[2]:                  # desde la galería solo se ensancha su propio ancho; el resto lo abren los anillos
        W = min(W, (o.drill or DrillSetup(width=o.drift_w, height=o.drift_h)).section().floor_width)
    a_t = min(so.a, W)                          # dimensión transversal de la chimenea: no más que el tajeo
    widen = so.widen and W > a_t + 0.5
    so2 = _rep(so, a=a_t, kind=so.kind if a_t == so.a else "Rectangular", L=H, widen=widen, slot_len=W,
               Lmax_ft=o.Lmax_ft, rod_ft=o.rod_ft, dip_deg=90.0, juntas=o.juntas_slot)
    sr = run_slot(rock, ex, so2)
    thick = so2.slot_w if widen else so2.b
    xc = -thick / 2
    down = so2.direction.startswith("Desc")
    hs, rl = place_slot(sr, xc, yc, dip, side, down, H)
    if kx:                                      # chimenea paralela a los contactos de un tajeo transversal
        for d_ in (hs, rl):
            f_ = np.sqrt(1 + (kx * d_.uz) ** 2)
            d_["X0"], d_["ux"], d_["uy"], d_["uz"], d_["L"] = d_.X0 + kx * d_.Z0, kx * d_.uz / f_, d_.uy / f_, d_.uz / f_, d_.L * f_
            if "cargas" in d_:
                d_["cargas"] = [[(a * f, b * f, q) for a, b, q in c_] for c_, f in zip(d_.cargas, f_)]
                d_["tacos"] = [[(a * f, b * f) for a, b in (c_ or [])] for c_, f in zip(d_.tacos, f_)]
                d_["kg"] = d_.kg * f_
    hs["Z0"] = hs["Z0"] + base
    rl["Z0"] = rl["Z0"] + base
    zmap = {"Arranque": SLOT_ZONES[0], "Cuadrante 1": SLOT_ZONES[1], "Cuadrante 2": SLOT_ZONES[2],
            "Cuadrante 3": SLOT_ZONES[3], "Franqueo": SLOT_ZONES[4], "Destroza": SLOT_ZONES[5],
            "Contorno": SLOT_ZONES[6], "Cámara slot": SLOT_ZONES[7]}
    for r in hs.drop(columns=["id"]).to_dict("records"):
        r["zona"] = zmap.get(r["zona"], "Slot: " + r["zona"].lower())
        r["grupo"] = int(r["grupo"]) - 20
        if m in ANILLO:              # vista frontal del anillo: (y, z) a media altura
            r["x"], r["y"] = r["Y0"], base + H / 2
        rows.append(r)
    if m in ANILLO:
        rl["x"], rl["y"] = rl["Y0"], base + H / 2
    F = "0. Chimenea slot (cara libre inicial)"
    ab = _ensanche_abanico(res, rock, ex, o, so2, hs, rows, W, W0, yc, thick, H, lg) if fan_ else None
    lg.add(F, "Chimenea slot", "a × b × H", f"{so2.a:.2f} × {so2.b:.2f} × {H:.1f}", "m",
           f"en x = {xc:.2f} m; {'ensanchada' if widen else 'sin ensanche'}")
    if widen:
        lg.add(F, "Cámara slot (ensanche)", "—", f"{W:.1f} × {thick:.1f} m", "", "de caja a caja, previa a la producción" if W0 <= W + 0.05 else
               f"el ancho de la galería; {ab['planos']} abanicos la llevan hasta los {W0:.1f} m del tajeo" if ab else f"solo el ancho de la galería; los primeros anillos abren hasta los {W0:.1f} m del tajeo")
        if W0 > W + 0.05 and not ab:
            res.warnings.append(f"La cámara slot mide {W:.1f} m, el ancho de la galería, y el tajeo {W0:.1f} m. Los taladros laterales de los primeros anillos salen más confinados: "
                                "dispáralos anillo por anillo, del centro hacia las cajas.")
    lg.add(F, "Cuele y voladura", "—", f"{so2.cut.split(' (')[0]} · {so2.blast}", "", "")
    lg.add(F, "Perforación", "—", f"{so2.direction} · {'ciega' if so2.blind else 'pasante'}", "",
           f"Ø {so2.D1_mm:.1f} mm cargados, {so2.NB} vacíos de {so2.D2_mm:.1f} mm")
    lg.add(F, "Taladros cargados / vacíos", "N", f"{len(hs)} / {len(rl)}", "", "")
    if "slot_info" in sr.p:
        res.p["slot_info"] = i_ = sr.p["slot_info"]
        res.warnings += [w for w in sr.warnings if w.startswith(("Chimenea muy confinada", "Pocos vacíos", "La malla blindada"))]
        lg.add(F, "Confinamiento / relación de vacío", "—", f"{i_['cf']:.1f} / {i_['vr']:.0f} %", "", f"probado: hasta 3 y cerca de {i_['req']:.0f} % (Chandrakar y otros, 2023)")
        lg.add(F, "Duración del disparo", "—", i_["dur"], "s", f"{50 if i_['ciega'] else 22} ms por metro entre los primeros taladros; {i_['ini']} iniciador(es) por taladro")
    if ab and res.p.get("slot_info") and "t_slot" in rows[-1]:
        res.p["slot_info"]["dur"] = rows[-1]["t_slot"] / 1000
    lg.add(F, "Explosivo de la chimenea slot", "Q", float(hs.kg.sum()), "kg", "voladura previa, aparte de la producción")
    lg.add(F, "Primera fila de producción", "—", "hacia la cara libre del slot (x = 0)", "",
           "el burden y el espaciamiento de producción se miden desde el slot")
    for w in sr.warnings:
        res.warnings.append("Chimenea slot: " + w)
    e_ = ab or dict(kg=0.0, n=0, m=0.0)
    res.p["slot"] = dict(kg=float(hs.kg.sum()) + e_["kg"], n=len(hs) + e_["n"], n_rel=len(rl), drill=float(hs.L.sum() + rl.L.sum()) + e_["m"],
                         thick=thick, widen=widen, H=H)
    x0, x1 = -thick, 0.0
    cot = math.cos(math.radians(dip)) / math.sin(math.radians(dip)) if dip < 89.99 else 0.0
    yA, yB = (yc - W / 2, yc + W / 2) if widen else (yc - so2.a / 2, yc + so2.a / 2)
    shs = side * H * cot
    if ab:                                      # la cara libre llega a las cajas
        yA, yB = c * H / 2 - W0 / 2, c * H / 2 + W0 / 2
    scene["slot_sec"] = [(yA, base + H), (yB, base + H), (yB - shs, base), (yA - shs, base), (yA, base + H)]
    if scene.get("drifts3d"):     # las galerías también cubren el tramo del slot
        scene["drifts3d"] = [(t[0], min(t[1], x0), *t[2:]) for t in scene["drifts3d"]]
    if m == LARGOS:
        scene.setdefault("lofts", []).append(([(x0 + kx * z, y, z) for y, z in scene["slot_sec"]], [(x1 + kx * z, y, z) for y, z in scene["slot_sec"]], "Chimenea / cámara slot (cara libre)", "#d62728", 0.16))
    scene["slot_box"] = (x0, x1, yA, yB, base, base + H)
    if m not in ANILLO:
        lines2d.append(([x0, x1, x1, x0, x0], [-W / 2, -W / 2, W / 2, W / 2, -W / 2] if widen else
                        [-so2.a / 2, -so2.a / 2, so2.a / 2, so2.a / 2, -so2.a / 2]))
    res.p["slot_plan"] = dict(holes=hs[["X0", "Y0", "zona"]].assign(zona=hs.zona.map(lambda z: zmap.get(z, z))),
                              relief=rl[["X0", "Y0", "d_mm"]], box=(x0, x1, yc - W / 2, yc + W / 2), width=W)
    return rl[["x", "y", "d_mm", "X0", "Y0", "Z0", "ux", "uy", "uz", "L"]].reset_index(drop=True), SLOT_ZONES + order


DOMAIN_METHODS = [*PROD_METHODS[:8], LARGOS]


def _domain_view(res, o, outline):
    """Cajas y líneas de sobrerotura en la vista 2D principal (planta de taladros paralelos o anillo)."""
    from .domains import domain_shapes
    dm = res.p["domains"]
    if res.p.get("view_filter") or o.method in (*ANILLO, PROD_METHODS[5], PROD_METHODS[7]):
        regs, obs = domain_shapes(dm, band=max(0.5, 0.12 * o.width), kz=res.p.get("kz_ring", 1.0))
    else:
        xs = [p[0] for p in outline] if outline else [0.0, o.length]
        x0, x1 = min(xs), max(xs)
        band = max(0.6, 0.15 * o.width)
        regs, obs = [], []
        for c in dm["contacts"]:
            if abs(c["n"][0]) < 0.5:          # en planta solo las paredes (cajas o pilares), no techo ni piso
                continue
            ya, ny = c["a"][0], c["n"][0]
            out = -1.0 if ny > 0 else 1.0
            regs.append(([x0, x1, x1, x0, x0], [ya, ya, ya + out * band, ya + out * band, ya], c["name"], c["color"]))
            if c["elos"] > 1e-3:
                yo = ya + out * c["elos"] / max(abs(ny), 0.2)
                obs.append(([x0, x1], [yo, yo], f"Sobrerotura {c['name'].lower()} ({c['elos']:.2f} m)", c["color"]))
    res.view2d["domain_regions"], res.view2d["domain_lines"] = regs, obs


def _parallel_drilling(res, o: ProdOptions, scene, lg):
    """Taladros paralelos desde una labor de perforación superior: ubicación de las labores, pivote del equipo
    sobre la prolongación del eje de cada taladro y verificación de que el carrusel quepa en la labor."""
    ds = labor_paralelos(o)
    F_d = "2a. Labor de perforación y equipo"
    h = res.holes
    H = float(h.Z0.max())
    W = o.width
    sec = ds.section()
    centers, span = [ds.drift_y], max(sec.floor_width - ds.car_w, 0.5)
    lg.add(F_d, "Labor de perforación", "—", ("Corte superior de todo el ancho, " if ds.full_width else "")
           + f"{ds.kind.split(' (')[0]} {ds.width:.2f} × {ds.height:.2f} m", "",
           f"piso en la cota del techo del tajeo (z = {H:.1f} m)")
    lg.add(F_d, "N° de labores de perforación", "n", 1, "",
           f"una por nivel; recorrido útil del pivote {span:.2f} m")
    lg.add(F_d, "Pivote del equipo", "h_p", ds.pivot_h, "m", "sobre el piso de la labor (1.3–1.5 m)")
    lg.add(F_d, "Rectángulo del carrusel", "a × h", f"{ds.car_w:.2f} × {ds.car_h:.2f}", "m", "depende del equipo")
    drifts = [drift_polygon(ds, c, H) for c in centers]
    reach = []
    piv = []
    for _, r in h.iterrows():
        if r.grupo < 0:          # chimenea slot: se perfora aparte
            reach.append(True)
            piv.append((r.Y0, r.Z0))
            continue
        k = int(np.argmin([abs(r.Y0 - c) for c in centers]))
        uz = r.uz if abs(r.uz) > 1e-6 else -1e-6
        t = ds.pivot_h / (-uz) if uz < 0 else ds.pivot_h
        py, pz = r.Y0 - r.uy * t, r.Z0 - r.uz * t if uz < 0 else r.Z0 + ds.pivot_h
        ok = rig_fits(drifts[k], ds, (py, pz), feed_angle(r.uy, r.uz)) and \
            abs(r.Y0 - centers[k]) <= sec.floor_width / 2 + 1e-6
        reach.append(ok)
        piv.append((py, pz))
    h["alcance"] = reach
    res.holes = h
    n_bad = int((~h.alcance).sum())
    first = h[h.grupo == h[h.grupo >= 0].grupo.min()]
    if n_bad:
        res.warnings.append(f"{n_bad} taladro(s) quedan fuera del alcance del equipo: el carrusel no cabe en la labor "
                            f"al alinear el pivote con el eje del taladro. Amplía la labor o el espacio para el equipo.")
    lg.add(F_d, "Taladros fuera del alcance del equipo", "—", n_bad, "", "carrusel centrado en el pivote fuera de la labor")
    if o.width > len(centers) * sec.floor_width + 1e-6:
        lg.add(F_d, "Ancho cubierto por las labores", "—", f"{len(centers) * sec.floor_width:.1f} de {o.width:.1f} m", "", "")
    # vista en sección (primera fila) y planta
    dip = math.radians(o.dip_deg) if res.metodo in (PROD_METHODS[0], PROD_METHODS[1]) else math.pi / 2
    sh = o.dip_side * H / math.tan(dip) if dip < math.pi / 2 - 1e-6 else 0.0
    stope = [(-W / 2, H), (W / 2, H), (W / 2 - sh, 0.0), (-W / 2 - sh, 0.0), (-W / 2, H)]
    holes2d, ch2d, pv2d, car2d = [], [], [], []
    for (_, r), (py, pz) in zip(h.iterrows(), piv):
        if r.grupo != first.grupo.iloc[0]:
            continue
        y1, z1 = r.Y0 + r.uy * r.L, r.Z0 + r.uz * r.L
        holes2d.append(([r.Y0, y1], [r.Z0, z1], bool(r.alcance), int(r.id)))
        for s0, s1, _ in r.cargas:
            ch2d.append(([r.Y0 + r.uy * s0, r.Y0 + r.uy * s1], [r.Z0 + r.uz * s0, r.Z0 + r.uz * s1]))
        pv2d.append((py, pz, bool(r.alcance)))
    if pv2d:
        ys = [p[0] for p in pv2d]
        rr = first.iloc[0]
        ang = feed_angle(rr.uy, rr.uz)
        for k in (int(np.argmin(ys)), int(np.argmax(ys))):
            car2d.append(list(carousel(ds, pv2d[k][:2], ang).exterior.coords))
    others = []
    if o.other_on:
        od = o.other or DrillSetup()
        op = drift_polygon(od, od.drift_y - sh, 0.0)
        op = affinity.translate(op, 0, -op.bounds[3])          # techo de la galería en el fondo del tajeo
        nm = "Galería inferior (cara libre / undercut)" if res.metodo == PROD_METHODS[3] else \
            "Galería inferior (extracción)"
        others.append((nm, op))
        lg.add(F_d, nm, "—", f"{od.kind.split(' (')[0]} {od.width:.2f} × {od.height:.2f} m", "",
               "techo en el fondo del tajeo" + ("; los taladros pasantes salen a ella" if o.breakthrough else
                                                f"; puente de {o.toe_gap:.2f} m (taladros ciegos)"))
    res.p["section_view"] = dict(stope=stope, drifts=[list(d.exterior.coords) for d in drifts], holes=holes2d,
                                 charges=ch2d, pivots=pv2d, carousels=car2d, H=H,
                                 others=[list(pg.exterior.coords) for _, pg in others])
    for c in centers:
        res.view2d.setdefault("lines", [])
        hw = sec.floor_width / 2
        L0 = scene.get("box", (0, o.length))[1] if scene.get("box") else o.length
        res.view2d["lines"] += [([0, L0], [c - hw, c - hw]), ([0, L0], [c + hw, c + hw])]
    x0, x1 = (scene["box"][0], scene["box"][1]) if scene.get("box") else (0.0, o.length)
    if scene.get("slot_box"):
        x0 = min(x0, scene["slot_box"][0])
    nm0 = "Corte superior de todo el ancho" if ds.full_width else "Galería de perforación (nivel superior)"
    scene["drifts3d"] = [(list(drifts[0].exterior.coords), x0, x1, nm0)] + \
        [(list(pg.exterior.coords), x0, x1, nm) for nm, pg in others]
    scene["stope_sec"] = stope


def _kg_per_blast(res, o):
    h = res.holes
    if h.empty:
        return 0.0
    if res.metodo == PROD_METHODS[3] and not o.una_galeria:
        return float(h[h.grupo >= 0].kg.sum())
    if res.metodo in (PROD_METHODS[5], PROD_METHODS[7]) or (res.metodo == PROD_METHODS[8] and o.orient_h):
        return float(h[h.grupo >= 0].kg.sum())
    return float(h[(h.grupo >= 0) & (h.grupo < o.rows_blast)].kg.sum())


# ---------------------------------------------------------------- ensayo de cráter y confinamiento en vetas
def ensayo_crater(Q, prof, vol):
    """Ensayo de cráter con carga fija Q (kg): profundidades del centro (m) y volúmenes (m³). Livingston: N = E_t·Q^(1/3).
    Devuelve dict(N, rango, Et, do, delta, Vo, r): N es el punto medio entre el tiro más profundo con cráter y el siguiente sin él (rango: ambos);
    do, la profundidad de mayor volumen de una parábola en escala logarítmica del volumen. None si no alcanza la información."""
    p, v = np.asarray(prof, float), np.asarray(vol, float)
    k = np.isfinite(p) & np.isfinite(v) & (p > 0) & (v >= 0)
    p, v = p[k], v[k]
    if Q <= 0 or (v > 0).sum() < 3:
        return None
    a = float(p[v > 0].max())
    b = p[(v == 0) & (p > a)]
    N = (a + float(b.min())) / 2 if len(b) else a
    x, y = p[v > 0], v[v > 0]
    do = float(x[np.argmax(y)])
    if len(set(x)) >= 4:                                          # volumen = V·x²·(1 − x/N)^m: cero en la cara y en la profundidad crítica
        d = np.linspace(.2, .9, 141)
        best = None
        for m in np.linspace(.3, 3., 28):
            f = x ** 2 * np.maximum(1 - x / (1.03 * max(N, a)), 1e-6) ** m
            c = (f @ y) / (f @ f)
            e = ((c * f - y) ** 2).sum()
            if best is None or e < best[0]:
                g = (d * N) ** 2 * np.maximum(1 - d * N / (1.03 * max(N, a)), 1e-6) ** m
                best = (e, float(d[np.argmax(g)] * N), float(c * g.max()))
        do, Vo = best[1:]
    else:
        Vo = float(y.max())
    return dict(N=N, rango=(a, float(b.min()) if len(b) else None), Et=N / Q ** (1 / 3), do=do, delta=do / N, Vo=Vo, r=math.sqrt(3 * Vo / math.pi / do))


def resistencia_por_et(Et):
    """Resistencia a tracción del macizo / de laboratorio con que los elementos finitos dan ese E_t (dos ensayos simulados: 3 kg en skarn y 0.15 kg en gneis)."""
    return float(np.interp(Et, [.87, 1.17, 1.35, 1.6], [1., .7, .5, .3]))


def confinamiento(ancho, B, q, qref=2.07):
    """Coeficiente de confinamiento de An y otros (2018): cráter con cara libre infinita / cráter en una veta de ese ancho. K = 1 + 20.5·e^((B−1)/0.25)·e^(−w/0.42).
    Lo ajustaron con PFC y LS-DYNA para un taladro de 45 mm con emulsión (2.07 kg/m); aquí las longitudes se escalan con √(q/2.07). inf si no se forma cráter."""
    s = math.sqrt(max(q, 1e-6) / qref)
    w, D = ancho / s, B / s
    return math.inf if D >= 1.5 else 1 + 20.5 * math.exp((D - 1) / .25) * math.exp(-w / .42)


def burden_por_confinamiento(ancho, q, K=2.68):
    """Mayor burden (m) con K por debajo del límite en que el cráter ya no se forma bien."""
    a, b = .05, 5.
    for _ in range(50):
        m = (a + b) / 2
        a, b = (m, b) if confinamiento(ancho, m, q) < K else (a, m)
    return a


def retardo_rebanadas(H, v0=20., esponja=1.5, g=9.81):
    """Retardo mínimo (s) entre rebanadas de altura H para que la roca rota despeje: esponja·H = v0·t + g·t²/2 (Liu y otros, 2018)."""
    return (-v0 + math.sqrt(v0 * v0 + 2 * g * esponja * H)) / g
