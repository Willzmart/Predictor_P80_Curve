"""Elementos comunes: datos de entrada, catálogos, fórmulas base y estructura de resultados.

Fuentes:
  [C]  Carpio Chávez, A. (2025). Diseño de perforación y voladura de labores de avance. Cusco.
  [LJ] López Jimeno, C. et al. (1987). Manual de perforación y voladura de rocas. IGME, Madrid.
  [K]  Konya, C. J. y Albarrán, E. (1998). Diseño de voladuras (Manual de voladura Konya).
  [TL] Llontop, M. Curso Diseño y control de perforación y voladura con taladros largos (sesiones 05–09)
       y plantillas Excel; Salas, C. J. Curso Cálculos para la perforación y voladura en minería subterránea.
  [EN] Enaex (2016). Guía del explosivista.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Catálogos
# ----------------------------------------------------------------------------
CARTRIDGES = {  # nombre: (diámetro m, longitud m)
    '1 1/4" x 12"': (0.03175, 0.3048),
    '1" x 8"': (0.0254, 0.2032),
    '1" x 12"': (0.0254, 0.3048),
    '7/8" x 7"': (0.0222, 0.1778),
}
# Emulnor: datos del Ejemplo N°06 [C]. 7/8"x7": peso estimado con la densidad del producto.
# E: energía (MJ/kg). ANFO = 3.82 MJ/kg [EN]; para los demás se usa RWS × 3.82 (coincide con las fichas de
# Emulnor 500/1000/3000/5000 dentro de ±2 %). Examon y dinamitas: densidad y VOD del curso [TL]; RWS
# de la plantilla del curso (Examon) o referencial (dinamitas): verifique la ficha del fabricante.
E_ANFO = 3.82
EXPLOSIVES = {
    "Emulnor 500": dict(vod=4000, rho=0.90, rws=0.70, granel=False,
                        w={'1 1/4" x 12"': 0.200, '1" x 8"': 0.084, '1" x 12"': 0.128}),
    "Emulnor 1000": dict(vod=5800, rho=1.13, rws=0.87, granel=False,
                         w={'1 1/4" x 12"': 0.250, '1" x 8"': 0.108, '1" x 12"': 0.166}),
    "Emulnor 3000": dict(vod=5700, rho=1.14, rws=1.02, granel=False,
                         w={'1 1/4" x 12"': 0.265, '1" x 8"': 0.109, '1" x 12"': 0.173}),
    "Emulnor 5000": dict(vod=5500, rho=1.16, rws=1.12, granel=False,
                         w={'1 1/4" x 12"': 0.265, '1" x 8"': 0.115, '1" x 12"': 0.176}),
    "ANFO (granel)": dict(vod=3000, rho=0.80, rws=1.00, granel=True, w={}),
    "Emulsión a granel": dict(vod=5000, rho=1.15, rws=0.90, granel=True, w={}),
    "Examon P (granel)": dict(vod=3900, rho=0.84, rws=1.114, granel=True, w={}),
    "Examon V (granel)": dict(vod=4000, rho=0.85, rws=1.267, granel=True, w={}),
    "Dinamita semigelatina 45 %": dict(vod=3800, rho=1.08, rws=0.90, granel=False, w={}),
    "Dinamita semigelatina 65 %": dict(vod=4200, rho=1.14, rws=0.95, granel=False, w={}),
    "Dinamita semigelatina 80 %": dict(vod=4400, rho=1.17, rws=1.00, granel=False, w={}),
}

# Detonadores no eléctricos Exsanel — Tabla N°05 [C]
EXSANEL_MS = [25, 50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200]
EXSANEL_LP = [100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1800, 2400, 3000, 3800, 4600, 5500, 6400,
              7400, 8500, 9600]
# Fanel (Famesa) periodo corto 5–25 ms — tabla del curso de taladros largos [TL], series 1 a 20
FANEL_MS = [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000]

# Tiempo mínimo entre taladros del arranque (ms por metro de taladro) — Tabla N°04 [C]
def ms_por_metro(RMR):
    if RMR <= 20:
        return 10
    if RMR <= 40:
        return 20
    if RMR <= 60:
        return 25
    if RMR <= 80:
        return 35
    return 40


# Rangos de P80 que se manejan en minas — sección 6.1.7 [C]
P80_REFERENCIAS = {
    "Libre": None,
    "Cobre gran escala con molino SAG (15–30 cm)": (15, 30),
    "Oro con molino de bolas (10–20 cm)": (10, 20),
    "Cantera de agregados (30–60 cm)": (30, 60),
}

# Predimensionamiento de taladros — Tablas N°06 y N°07 [C]
def dt_y_C(RMR):
    if RMR > 60:
        return 0.525, 2.0
    if RMR > 40:
        return 0.625, 1.5
    return 0.725, 1.0


# Factor de carga por área — Tabla N°08 [C] (kg/m³: mínimo, máximo)
def factor_carga_tabla(area, RMR):
    filas = [(5, (2.60, 3.20), (1.80, 2.30), (1.20, 1.60)),
             (10, (2.0, 2.60), (1.40, 1.80), (0.90, 1.20)),
             (20, (1.65, 2.0), (1.10, 1.40), (0.60, 0.90)),
             (40, (1.20, 1.65), (0.75, 1.10), (0.40, 0.60)),
             (1e9, (0.80, 1.20), (0.50, 0.75), (0.30, 0.40))]
    k = 1 if RMR > 60 else 2 if RMR > 40 else 3
    for lim, *v in filas:
        if area <= lim:
            return v[k - 1]
    return filas[-1][k]


# ----------------------------------------------------------------------------
# Datos de entrada
# ----------------------------------------------------------------------------
@dataclass
class Rock:
    RMR: float = 50
    GSI: float = 45
    RQD: float = 55
    UCS: float = 75          # MPa
    rho: float = 2.75        # t/m³
    Q: float = 1.95          # Barton
    JSF: float = 0.9
    E: float = 35.0          # GPa (Kuz-Ram/Lilly)
    sigma_t: float | None = None   # resistencia a tracción estática (MPa); None → σci/10
    nu: float = 0.25               # relación de Poisson
    Vp_user: float | None = None   # velocidad de onda P medida (m/s); None → 3500 + 1000·log10(Q)

    @property
    def st(self):
        return self.sigma_t if self.sigma_t else self.UCS / 10

    @property
    def CE(self):  # consumo específico [C]
        return 0.56 * self.rho * math.tan(math.radians(5 + self.RMR / 2)) / ((115 - self.RQD) / 3.3) ** (1 / 3)

    @property
    def c(self):   # constante sueca [C]
        return 0.8784 * self.CE + 0.0052

    @property
    def Kv(self):  # factor de volabilidad de Bórquez [C]
        return 1.96 - 0.27 * math.log(max(self.RQD * self.JSF, 1e-3))

    @property
    def Std(self):  # tracción dinámica [C] (kg/cm²: 10.197 convierte los MPa)
        return 4.5 * 10.197 * 0.08 * self.UCS

    @property
    def Vp(self):
        return self.Vp_user if self.Vp_user else 3500 + 1000 * math.log10(max(self.Q, 1e-3))

    @property
    def ppv_crit(self):
        """VPP crítica de la roca (mm/s) = σt·Vp/E — curso de taladros largos, sesión 08 [TL]."""
        return self.st * self.Vp / self.E


@dataclass
class Explosive:
    name: str = "Emulnor 1000"
    vod: float = 5800
    rho: float = 1.13          # g/cm³
    rws: float = 0.87          # potencia relativa en peso referida al ANFO (fracción)
    cart: str = '1 1/4" x 12"'
    w_cart: float = 0.25       # kg/cartucho (0 si es a granel)
    L_cart: float = 0.3048     # m
    granel: bool = False
    E_MJkg: float = 0.0        # energía (MJ/kg); 0 → RWS·3.82
    agua: int = 2              # resistencia al agua: 0 ninguna, 2 buena
    atacado: float = 1.0       # longitud confinada / nominal del cartucho (0.8 en las plantillas del curso [TL])

    @property
    def energy(self):
        return self.E_MJkg if self.E_MJkg > 0 else self.rws * E_ANFO

    def q_lineal(self, d_hole_m: float, acople: float = 1.0) -> float:
        """Densidad lineal de carga (kg/m): cartucho = peso/(longitud·atacado); granel = ρ·π·D²/4."""
        if self.granel or self.w_cart <= 0:
            return self.rho * 1000 * math.pi * d_hole_m ** 2 / 4 * acople
        return self.w_cart / (self.L_cart * max(self.atacado, 0.3))

    @property
    def De_mm(self):
        """Diámetro de la carga (mm): cartucho o, a granel, None (se usa el del taladro)."""
        if self.granel or self.cart not in CARTRIDGES:
            return None
        return CARTRIDGES[self.cart][0] * 1000

    def De_eq(self, D_mm):
        """Diámetro (mm) del taladro lleno que llevaría la misma carga por metro. Con cartuchos es menor que el del taladro."""
        return min(D_mm, 1000 * math.sqrt(4 * self.q_lineal(D_mm / 1000) / (math.pi * self.rho * 1000)))

    @property
    def PD_cook(self):
        """Presión de detonación (MPa) = 423·10⁻⁶·ρe·VOD²/(1 + 0.8·ρe) — plantillas del curso [TL]."""
        return 423e-6 * self.rho * self.vod ** 2 / (1 + 0.8 * self.rho)

    @property
    def PD(self):  # presión de detonación [C] (MPa)
        return self.rho * 1000 * 1e-6 * self.vod ** 2 / 4

    def label(self):
        return self.name if self.granel else f"{self.name} {self.cart}"


# ---------------------------------------------------------------- agua en los taladros
AGUA_MALLA = ["Secos", "Húmedos (paredes mojadas)", "Con agua estancada", "Con agua que fluye"]
SIN_RESISTENCIA = ("ANFO (granel)", "Examon P (granel)", "Examon V (granel)")          # agentes a base de nitrato suelto


def problemas_agua(ex, cond, hacia_abajo=False):
    """[(texto, impide usarlo)] del explosivo con esa condición de agua."""
    k, o = AGUA_MALLA.index(cond), []
    if k and ex.agua < 1:
        o.append((f"{ex.name} no resiste el agua." + (" Falla cuando el agua pasa de cerca de 10 % en peso (Hustrulid, citado por Segura y otros, 2026): cárgalo y dispara enseguida, o cambia de explosivo." if k == 1 else
                                                      " En las pruebas de Schettler y Brashear (1996), 75 mm de agua bastaron para que no detonara con el cebo al fondo."), k > 1))
    if k == 2 and hacia_abajo and ex.agua and ex.rho <= 1.0:
        o.append((f"{ex.name} pesa {ex.rho:.2f} g/cm³, igual o menos que el agua: flota y la columna queda cortada.", True))
    return o


def explosivo_apto(ex):
    """El que lo reemplaza con agua: a granel, emulsión; en cartucho, Emulnor 1000 del mismo tamaño."""
    return make_explosive("Emulsión a granel") if ex.granel else make_explosive("Emulnor 1000", ex.cart if ex.cart in CARTRIDGES else None)


def make_explosive(name, cart=None, custom=None) -> Explosive:
    if name == "Personalizado" and custom:
        return Explosive(**custom)
    e = EXPLOSIVES[name]
    if e["granel"]:
        return Explosive(name=name, vod=e["vod"], rho=e["rho"], rws=e["rws"], cart="granel", w_cart=0.0,
                         L_cart=1.0, granel=True, E_MJkg=e.get("E", 0.0), agua=0 if name in SIN_RESISTENCIA else 2)
    cart = cart or '1 1/4" x 12"'
    w = e["w"].get(cart)
    if w is None:  # cartucho no tabulado: estimar con la densidad
        dcar, lcar = CARTRIDGES[cart]
        w = e["rho"] * 1000 * math.pi * dcar ** 2 / 4 * lcar
    return Explosive(name=name, vod=e["vod"], rho=e["rho"], rws=e["rws"], cart=cart, w_cart=w,
                     L_cart=CARTRIDGES[cart][1], granel=False, E_MJkg=e.get("E", 0.0))


# ----------------------------------------------------------------------------
# Fórmulas de burden
# ----------------------------------------------------------------------------
def c_hat_holmberg(c, B, rule="Iterativa"):
    if rule == "c + 0.05":
        return c + 0.05
    return c + 0.05 if B >= 1.4 else c + 0.07 / B


def bmax_holmberg(q, rws, c, f, sb, rule="Iterativa"):
    """B_max = 0.9·√(q·RWS/(Ĉ·f·S/B)) — tajeo/destroza ([C] Ec. 48–78, [LJ] cap. 22)."""
    B = 0.9 * math.sqrt(q * rws / ((c + 0.05) * f * sb))
    for _ in range(60):
        Bn = 0.9 * math.sqrt(q * rws / (c_hat_holmberg(c, B, rule) * f * sb))
        if abs(Bn - B) < 1e-7:
            break
        B = Bn
    return B, c_hat_holmberg(c, B, rule)


def bmax_langefors(D_mm, rho_e, prp, c, f, sb):
    """B_max = D/33·√(ρe·PRP/(ĉ·f·S/B)); ĉ = c+0.75 (1.4–15 m), c+0.07/B (B<1.4) — [LJ] cap. 20 y 24."""
    def B_of(ch):
        return D_mm / 33 * math.sqrt(rho_e * prp / (ch * f * sb))
    B = B_of(c + 0.75)
    if B >= 1.4:
        return B, c + 0.75
    Bs = 1.0
    for _ in range(80):
        Bn = B_of(c + 0.07 / Bs)
        if abs(Bn - Bs) < 1e-7:
            break
        Bs = Bn
    if Bs >= 1.4:  # zona ambigua entre ambas reglas: se adopta el límite
        return 1.4, c + 0.05
    return Bs, c + 0.07 / Bs


def b_pearse_kv(Kv, D_mm, PD, Std):
    """B máx-arranque = Kv·D/1000·√(PD/Std) — Pearse con Kv de Bórquez ([C] Ec. 06). Solo para el arranque en avance."""
    return Kv * D_mm / 1000 * math.sqrt(PD / Std)


# ----------------------------------------------------------------------------
# Fórmulas del material de capacitación (Konya, curso de taladros largos, Onederra)
# ----------------------------------------------------------------------------
KONYA_EQS = ["Konya-Myers: B = 3.15·De·∛(ρe/ρr) (pies, pulg) — curso",
             "Konya ec. 6.2: B = 0.012·(2·ρe/ρr + 1.5)·De",
             "Konya ec. 6.3: B = 8·10⁻³·De·∛(Stv/ρr)"]
KONYA_KD = {"Estratos hacia el corte (1.18)": 1.18, "Estratos hacia la cara (0.95)": 0.95,
            "Otros tipos de depósito (1.00)": 1.00}                      # Tabla 6.3 [K]
KONYA_KS = {"Altamente fracturada, juntas débiles (1.30)": 1.30,
            "Capas delgadas bien cementadas (1.10)": 1.10, "Intacta y masiva (0.95)": 0.95}  # Tabla 6.4 [K]
KONYA_KR = {"Una o dos hileras (1.0)": 1.0, "Tercera hilera o con apilamiento previo (0.9)": 0.9}  # Tabla 6.2 [K]


def konya_burden(De_mm, rho_e, rho_r, eq=KONYA_EQS[0], stv=None):
    """Burden de Konya (m) sin correcciones. De: diámetro de la carga (mm)."""
    if eq.startswith("Konya-Myers"):
        return 3.15 * (De_mm / 25.4) * (rho_e / rho_r) ** (1 / 3) * 0.3048
    if "6.3" in eq:
        return 8e-3 * De_mm * ((stv or 100.0) / rho_r) ** (1 / 3)
    return 0.012 * (2 * rho_e / rho_r + 1.5) * De_mm


def konya_spacing(L, B, delayed=True):
    """Espaciamiento según la relación de rigidez L/B — ecs. 7.1–7.4 [K]. Devuelve (S, ecuación)."""
    k = L / B if B > 0 else 4
    if k >= 4:
        return (1.4 * B, "L/B ≥ 4, retardada: S = 1.4·B (7.4)") if delayed else (2 * B, "L/B ≥ 4, instantánea: S = 2·B (7.2)")
    if delayed:
        return (L + 7 * B) / 8, "1 < L/B < 4, retardada: S = (L + 7B)/8 (7.3)"
    return (L + 2 * B) / 3, "1 < L/B < 4, instantánea: S = (L + 2B)/3 (7.1)"


def ash_burden(De_mm, Kb):
    """Ash: B = Kb·De/12 (pies, De en pulgadas) → m. Kb ≈ 25 (ANFO) a 30 (emulsión) [TL]."""
    return Kb * (De_mm / 25.4) / 12 * 0.3048


def torbica_burden(PD_mpa, D_mm, sigma_t, nu):
    """Torbica y Lapcevic (2018): B = 0.17·PD·r_h/(K·σt), K = (1 − ν)/((1 + ν)(1 − 2ν)) [TL].
    PD en MPa, σt en MPa, r_h en m."""
    K = (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    return 0.17 * PD_mpa * (D_mm / 2000) / (K * sigma_t), K


def rustan_burden(D_mm):
    """Rustan: B = 11.8·D^0.63 (D en m) — citado por Onederra y Chitombo (2007)."""
    return 11.8 * (D_mm / 1000) ** 0.63


def pearse_course_burden(Kv, D_mm, PD_mpa, sigma_t):
    """Pearse según la plantilla del curso: B = Kv·D·√(PD/Std), Std = 4.5·σt, PD de Cook [TL]."""
    return Kv * D_mm / 1000 * math.sqrt(PD_mpa / (4.5 * sigma_t))


def ring_stemming(k, D_m, L):
    """Retacado escalonado de anillos Ts–Tl–Tm–Tl (AEL / Onederra y Chitombo 2007; curso [TL]):
    Ts = 20D, Tm = 50D, Tl = 125D; nunca más de 2/3 de la longitud del taladro."""
    seq = (20, 125, 50, 125)
    f = seq[k % 4]
    return min(f * D_m, 2 / 3 * L), {20: "Ts = 20D", 50: "Tm = 50D", 125: "Tl = 125D"}[f]


# ----------------------------------------------------------------------------
# Registro de cálculos y resultado
# ----------------------------------------------------------------------------
class Log:
    def __init__(self):
        self.rows = []

    def add(self, fase, par, sym, val, unit="", eq=""):
        v = val
        if isinstance(val, (int, float, np.floating, np.integer)):
            v = round(float(val), 4)
        self.rows.append(dict(Fase=fase, Parámetro=par, Símbolo=sym, Valor=v, Unidad=unit, Ecuación=eq))
        return val

    def df(self):
        d = pd.DataFrame(self.rows, columns=["Fase", "Parámetro", "Símbolo", "Valor", "Unidad", "Ecuación"])
        d["Valor"] = d["Valor"].map(lambda v: f"{v:,.4g}" if isinstance(v, float) else str(v))
        return d


HOLE_COLS = ["id", "zona", "grupo", "cuele", "x", "y", "X0", "Y0", "Z0", "ux", "uy", "uz", "L", "Lt",
             "cargas", "kg", "n_cart", "explosivo", "B", "S", "q", "primer_s", "d_mm", "tacos"]


@dataclass
class Result:
    """Resultado común de cualquier tipo de labor."""
    labor: str
    metodo: str
    log: Log = field(default_factory=Log)
    holes: pd.DataFrame | None = None
    relief: pd.DataFrame | None = None        # x, y, d_mm, X0, Y0, Z0, ux, uy, uz, L
    sources: list = field(default_factory=list)  # caras libres iniciales (x, y) en el plano 2D
    view2d: dict = field(default_factory=dict)
    scene3d: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    frag: dict | None = None    # parámetros para Kuz-Ram/ML (B, S, q, Lc, H, d_mm, W, rws, modo)
    p: dict = field(default_factory=dict)
    zone_colors: dict = field(default_factory=dict)
    zone_order: list = field(default_factory=list)
    simultaneous: set = field(default_factory=set)


def new_hole(zona, grupo, x, y, X0, Y0, Z0, u, L, Lt, cargas, d_mm, explosivo="", B=np.nan, S=np.nan,
             q=np.nan, cuele=False, primer_s=None, w_cart=0.0, tacos=None):
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    had = bool(cargas)
    # la carga nunca sale del taladro ni tiene longitud negativa (taco más largo que el taladro, etc.)
    cargas = [(max(0.0, float(s0)), min(float(L), float(s1)), qq) for s0, s1, qq in cargas]
    cargas = [(s0, s1, qq) for s0, s1, qq in cargas if s1 - s0 > 0.02 and qq > 0]
    kg = float(sum((s1 - s0) * qq for s0, s1, qq in cargas))
    n_cart = int(max(1, round(kg / w_cart))) if (w_cart and kg > 0) else 0
    if primer_s is None:
        primer_s = max(s1 for _, s1, _ in cargas) - 0.12 if cargas else L
    return dict(zona=zona, grupo=int(grupo), cuele=bool(cuele), x=float(x), y=float(y), X0=float(X0),
                Y0=float(Y0), Z0=float(Z0), ux=u[0], uy=u[1], uz=u[2], L=float(L), Lt=float(Lt), cargas=cargas,
                kg=kg, n_cart=n_cart, explosivo=explosivo, B=float(B) if B == B else np.nan,
                S=float(S) if S == S else np.nan, q=float(q) if q == q else np.nan, primer_s=float(primer_s),
                d_mm=float(d_mm), tacos=tacos if tacos is not None else ([(0.0, Lt)] if Lt > 0 else []),
                sin_carga=had and not cargas)


CONTOUR_CHARGES = ["Carga lineal continua equivalente",
                   "Cartuchos espaciados (espaciadores + cordón detonante)",
                   "Cartuchos continuos desacoplados"]


def cartridge_column(L, Lt, q_target, exc, exb, mode, n_bottom=1):
    """Columna de un taladro de contorno controlado armada con cartuchos reales.

    n_bottom cartuchos de fondo del explosivo exb (el principal) y, hacia la boca, cartuchos de exc separados por
    espaciadores (paso entre centros p = w/q_objetivo) o juntos (desacoplados). Devuelve dict con cargas
    [(s0, s1, q)], espaciadores [(s0, s1)] y el detalle para la memoria; o None si exc es a granel."""
    if mode == CONTOUR_CHARGES[0]:
        return None
    lc, w = exc.L_cart, exc.w_cart
    if exc.granel or w <= 0:
        return dict(warn="El explosivo de contorno es a granel: se usa la carga lineal continua equivalente.")
    bot = exb if (exb is not None and not exb.granel and exb.w_cart > 0) else exc
    lf, qf_ = bot.L_cart, bot.w_cart / bot.L_cart
    nf = int(max(0, min(n_bottom, (L - Lt) // lf)))
    cargas = [(L - (k + 1) * lf, L - k * lf, qf_) for k in range(nf)]
    top = L - nf * lf
    q_c = w / lc
    spaced = mode == CONTOUR_CHARGES[1]
    p = w / q_target if spaced else lc
    warn = None
    if spaced and p <= lc + 0.01:
        warn = (f"Con {exc.label()} la carga objetivo ({q_target:.3f} kg/m) exige cartuchos juntos (q del cartucho = "
                f"{q_c:.3f} kg/m): no hay espacio para espaciadores.")
        p = lc
    esp = []
    s1 = top - (p - lc) if nf else top
    while s1 - lc >= Lt - 1e-6:
        cargas.append((s1 - lc, s1, q_c))
        if s1 + 1e-6 < top and p > lc:
            esp.append((s1, min(s1 + (p - lc), top)))
        top = s1 - lc
        s1 = top - (p - lc)
    nc = len(cargas) - nf
    Lcol = (L - nf * lf) - Lt
    return dict(cargas=cargas, esp=esp, lc=lc, w=w, p=p, gap=p - lc, nf=nf, nc=nc, bot=bot, q_c=q_c,
                q_real=nc * w / Lcol if Lcol > 0 else 0.0, spaced=spaced, warn=warn, q_target=q_target)


def log_cartridge_column(lg, F, det, mode, exc, d_hole_mm, rows, cord, cord_gm, warnings):
    """Memoria de cálculo y avisos del contorno con cartuchos. Devuelve (m de cordón, m de espaciadores)."""
    from_ = CARTRIDGES.get(exc.cart, (0.03175, 0.3))[0] * 1000
    q_t = det["q_target"]
    lg.add(F, "Forma de carga", "—", mode, "", "taladros de contorno controlado")
    lg.add(F, "Carga lineal objetivo", "q_obj", q_t, "kg/m")
    lg.add(F, "Cartucho de columna", "w / l_c", f"{det['w']:.3f} kg / {det['lc']:.3f} m", "",
           f"{exc.label()}; q del cartucho = {det['q_c']:.3f} kg/m")
    if det["spaced"]:
        lg.add(F, "Paso entre centros de cartuchos", "p", det["p"], "m", "w / q_obj")
        lg.add(F, "Longitud del espaciador (caña / tubo)", "e", det["gap"], "m", "p − l_c")
    lg.add(F, "Desacoplamiento (Ø cartucho / Ø taladro)", "d_c/D", from_ / d_hole_mm, "",
           f"{from_:.0f} / {d_hole_mm:.0f} mm")
    lg.add(F, "Cartuchos de fondo por taladro", "n_f", det["nf"], "", f"{det['bot'].label()}: rompe el pie")
    lg.add(F, "Cartuchos de columna por taladro", "n_c", det["nc"], "", "taladro típico")
    lg.add(F, "Carga lineal real de la columna", "q_real", det["q_real"], "kg/m", "n_c·w / longitud de columna")
    m_c = m_e = 0.0
    if rows:
        n_e = sum(len(r["espaciadores"]) for r in rows)
        m_e = sum(b - a for r in rows for a, b in r["espaciadores"])
        lg.add(F, "Espaciadores en el disparo", "N_e", f"{n_e} ({m_e:.1f} m)", "", f"{len(rows)} taladros")
        if cord:
            m_c = sum(r["cordon_m"] for r in rows)
            lg.add(F, "Cordón detonante", "L_cd", m_c, "m",
                   f"L + 0.30 m por taladro (amarre); {cord_gm:g} g/m → {m_c * cord_gm / 1000:.2f} kg")
    if det["spaced"] and det["gap"] > 0:
        if cord:
            lg.add(F, "Iniciación", "—", "cordón a lo largo del taladro, detonador en la boca", "",
                   "el cordón inicia cada cartucho espaciado")
        else:
            warnings.append("Cartuchos espaciados sin cordón detonante: un cartucho puede no iniciar al siguiente a "
                            "través del espaciador. Use cordón detonante.")
    if abs(det["q_real"] - q_t) > 0.25 * q_t:
        warnings.append(f"La carga lineal real del contorno ({det['q_real']:.3f} kg/m) difiere más de 25 % de la "
                        f"objetivo ({q_t:.3f} kg/m): cambie el cartucho de contorno.")
    return m_c, m_e


def add_cord_cost(S, m_cord, m_esp, cost, vol, rho, adv=None, extra_m=0.0, extra_cost=0.0, extra_label=None):
    """Suma cordón detonante, espaciadores (y otro accesorio por metro) al resumen y a los costos."""
    if not (m_cord or m_esp or extra_m):
        return
    if m_cord or m_esp:
        S["Cordón detonante (m)"] = m_cord
        S["Espaciadores (m)"] = m_esp
    if extra_label and extra_m:
        S[f"{extra_label} (m)"] = extra_m
    if cost and "Costo total por disparo (US$)" in S:
        c = m_cord * cost.get("cord", 0.0) + m_esp * cost.get("spacer", 0.0) + extra_cost
        S["Costo cordón y espaciadores (US$)" if not extra_label else "Costo de accesorios de contorno (US$)"] = c
        S["Costo accesorios (US$)"] += c
        S["Costo total por disparo (US$)"] += c
        tot = S["Costo total por disparo (US$)"]
        if vol and rho:
            S["Costo por tonelada (US$/t)"] = tot / (vol * rho)
        if adv:
            S["Costo por metro de avance (US$/m)"] = tot / adv


def finalize_holes(rows, order):
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=HOLE_COLS)
    rank = {z: i for i, z in enumerate(order)}
    df["_r"] = df.zona.map(lambda z: rank.get(z, 99))
    cx, cy = df.x.mean(), df.y.mean()
    df["_a"] = np.degrees(np.arctan2(df.y - cy, df.x - cx)) % 360
    df = df.sort_values(["_r", "_a"]).drop(columns=["_r", "_a"]).reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


def relief_row(x, y, d_mm, X0, Y0, Z0, u, L):
    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    return dict(x=x, y=y, d_mm=d_mm, X0=X0, Y0=Y0, Z0=Z0, ux=u[0], uy=u[1], uz=u[2], L=L)


def summary_common(res: Result, vol, rho_r, cost=None, extra=None, holes=None, f_perf=1.0):
    """Resumen de UNA voladura. holes: taladros que se disparan en ella (None = todos los dibujados, con sus vacíos).
    f_perf: parte de la perforación que le toca cuando un taladro largo se dispara por tramos (altura del tramo / longitud)."""
    h = res.holes if holes is None else holes
    relief = res.relief if holes is None else None
    n = len(h)
    kg = float(h.kg.sum()) if n else 0.0
    drill = f_perf * (float(h.L.sum()) + (float(relief.L.sum()) if relief is not None and len(relief) else 0.0))
    out = {"N° taladros cargados": n,
           "N° taladros vacíos": 0 if relief is None else len(relief),
           "Volumen roto (m³)": vol, "Tonelaje roto (t)": vol * rho_r,
           "Explosivo total (kg)": kg,
           "Factor de carga (kg/m³)": kg / vol if vol > 0 else np.nan,
           "Factor de carga (g/t)": 1000 * kg / (vol * rho_r) if vol > 0 else np.nan,
           "Perforación total (m)": drill,
           "Perforación específica (m/m³)": drill / vol if vol > 0 else np.nan}
    if extra:
        out.update(extra)
    if cost:
        cd, ce, ca = drill * cost["drill"], kg * cost["exp"], n * cost["acc"]
        out.update({"Costo perforación (US$)": cd, "Costo explosivo (US$)": ce, "Costo accesorios (US$)": ca,
                    "Costo total por disparo (US$)": cd + ce + ca,
                    "Costo por tonelada (US$/t)": (cd + ce + ca) / (vol * rho_r) if vol > 0 else np.nan})
        if "Avance por disparo (m)" in out and out["Avance por disparo (m)"]:
            out["Costo por metro de avance (US$/m)"] = (cd + ce + ca) / out["Avance por disparo (m)"]
    return out


PALETTE = ["#d62728", "#ff7f0e", "#e6b800", "#9467bd", "#c51b8a", "#1f77b4", "#17becf", "#8c564b",
           "#e377c2", "#2ca02c", "#7f7f00", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"]


def colors_for(order):
    return {z: PALETTE[i % len(PALETTE)] for i, z in enumerate(order)}



def tilt_xyz(x, y, z, tilt_rad):
    """Inclina una chimenea: rota alrededor del eje x de modo que el eje local z (eje de la chimenea) quede
    inclinado 'tilt' respecto a la vertical, hacia +y. Devuelve (x, y', z')."""
    c, s_ = math.cos(tilt_rad), math.sin(tilt_rad)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    return x, y * c + z * s_, -y * s_ + z * c


RAISE_MIN_DIP = {   # inclinación mínima práctica por método de chimenea (°)
    "manual": (45, "la roca volada no escurre por la chimenea y el personal trabaja sobre el material; las chimeneas "
                   "convencionales inclinadas se usan entre 45° y 60° como echaderos"),
    "jora": (70, "la jaula Jora cuelga del cable que pasa por el barreno central: requiere chimeneas verticales o "
                 "subverticales"),
    "alimak": (45, "la plataforma Alimak trepa por el riel y admite chimeneas inclinadas, pero con menos de 45° el "
                   "material no escurre"),
    "largos": (55, "con taladros largos la roca debe caer por gravedad al nivel inferior; además la desviación de "
                   "taladros inclinados largos es mayor"),
    "vcr": (60, "en VCR las cargas esféricas y los tapones deben quedar en su lugar y el material caer al nivel "
                "inferior: se recomiendan taladros verticales o con inclinación ≥ 60°"),
}


def raise_dip_log(res, dip_deg, length, kind, adv=None):
    """Registra la geometría de una chimenea inclinada y avisa si la inclinación no es práctica para el método."""
    if dip_deg >= 89.99:
        return
    lg = res.log
    F = "1b. Inclinación de la chimenea"
    d = math.radians(dip_deg)
    lg.add(F, "Inclinación (dip)", "δ", dip_deg, "°", "respecto a la horizontal; eje inclinado hacia +y")
    lg.add(F, "Longitud a lo largo del eje", "L", length, "m", "los taladros son paralelos al eje")
    lg.add(F, "Altura vertical ganada", "H", length * math.sin(d), "m", "L·sen δ")
    lg.add(F, "Desplazamiento horizontal", "Δy", length * math.cos(d), "m", "L·cos δ")
    if adv:
        lg.add(F, "Avance vertical por pega", "a·sen δ", adv * math.sin(d), "m", f"avance según el eje {adv:.2f} m")
    lg.add(F, "Sección del diseño", "—", "perpendicular al eje de la chimenea", "",
           f"la sección horizontal es 1/sen δ = {1 / math.sin(d):.2f} veces más larga en el sentido del buzamiento")
    mn, why = RAISE_MIN_DIP.get(kind, (50, "el material volado no escurre por gravedad"))
    if dip_deg < mn:
        res.warnings.append(f"Chimenea inclinada a {dip_deg:.0f}°: por debajo de ≈{mn}° para este método — {why}.")
    elif dip_deg < 50:
        res.warnings.append(f"Chimenea a {dip_deg:.0f}°: con menos de 50° la roca fragmentada se desliza con dificultad; "
                            f"prevea limpieza o un ángulo mayor si es echadero.")
    res.p["tilt_deg"] = 90.0 - dip_deg
    res.scene3d["tilt"] = math.radians(90.0 - dip_deg)



def charge_warnings(res):
    """Avisa de taladros que quedaron sin carga porque el taco (o el retacado) es más largo que el taladro."""
    h = res.holes
    if "sin_carga" in h and h.sin_carga.fillna(False).astype(bool).any():
        n = int(h.sin_carga.fillna(False).astype(bool).sum())
        res.warnings.append(f"{n} taladro(s) quedan sin carga porque el taco es igual o mayor que su longitud: "
                            f"reduzca el diámetro o el taco, o aumente la longitud de perforación.")
