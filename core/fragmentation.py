"""Predicción de fragmentación (P80) para la zona de producción.

Ruta A: Kuz-Ram (Kuznetsov + Cunningham + Rosin-Rammler) o KCO (Kuznetsov + Cunningham + Swebrec,
        Ouchterlony 2005), con exponentes de Kuznetsov calibrables (reparametrización de la ecuación de
        Kuznetsov, paper del curso).
Ruta B: modelo ML entrenado por el usuario + metaheurística (Evolución Diferencial).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize_scalar

COLA = 2 / 3                       # finos: bajo el P40, P = 0.4·(x/x40)^(2/3) (Lownds, 1996)
LN5_LN2 = math.log(5) / math.log(2)  # (x/X50)^n para 80 % pasante = ln(5)/0.693


# ----------------------------------------------------------------------------
# Factor de roca A (Lilly / Cunningham 1987)
# ----------------------------------------------------------------------------
RMD_OPTS = {"Pulverulento / friable (10)": 10, "Fracturado verticalmente (usa JF)": None, "Masivo (50)": 50}
JPS_OPTS = {"< 0.1 m (10)": 10, "0.1 m – sobretamaño (20)": 20, "> sobretamaño (50)": 50}
JPA_OPTS = {"Buza hacia afuera del frente (20)": 20, "Rumbo perpendicular al frente (30)": 30,
            "Buza hacia el frente (40)": 40}


def rock_factor(rmd_key, jps_key, jpa_key, rho_t_m3, E_gpa, ucs_mpa):
    rmd = RMD_OPTS[rmd_key]
    jf = JPS_OPTS[jps_key] + JPA_OPTS[jpa_key]
    if rmd is None:
        rmd = jf
    rdi = 25 * rho_t_m3 - 50
    hf = E_gpa / 3 if E_gpa < 50 else ucs_mpa / 5
    A = 0.06 * (rmd + jf + rdi + hf)
    return A, dict(RMD=rmd, JF=jf, RDI=rdi, HF=hf)


# ----------------------------------------------------------------------------
# Kuz-Ram
# ----------------------------------------------------------------------------
@dataclass
class KuzRamInput:
    A: float          # factor de roca
    q: float          # densidad lineal de carga (kg/m)
    Lc: float         # longitud de carga (m)
    H: float          # longitud de perforación (m)
    d_mm: float       # diámetro de perforación (mm)
    W: float          # desviación estándar de perforación (m)
    rws_pct: float    # RWS (% respecto al ANFO = 100)
    SB: float = 1.25
    K_ref: float | None = None   # factor de carga de referencia (abanicos) para B de referencia
    B_ref: float | None = None
    model: str = "Kuz-Ram"       # "Kuz-Ram" (Rosin-Rammler) | "KCO" (Swebrec)
    xmax_cm: float | None = None  # tamaño máximo in situ (KCO); None → min(B, S)
    ea: float = 0.8              # exponentes de Kuznetsov: K^-a · Q^b · (115/RWS)^c
    eb: float = 1 / 6
    ec: float = 19 / 30
    finos: bool = True           # cola de finos de Lownds bajo el P40
    cob: float | None = None     # abanicos: parte de la sección que cubren las cargas; reemplaza a Lc/H en la uniformidad


MODELS = ["Kuz-Ram", "KCO"]


def kuzram(B: float, k: KuzRamInput, S: float | None = None) -> dict:
    S = S if S else k.SB * B
    Q = k.q * k.Lc                          # kg por taladro
    V = B * S * k.H                         # m³ por taladro
    K = Q / V                               # factor de carga (kg/m³)
    if k.K_ref and k.B_ref:                 # abanicos: K escala con la malla de fondo
        K = k.K_ref * (k.B_ref * k.SB * k.B_ref) / (B * S)
    X50 = k.A * K ** -k.ea * Q ** k.eb * (115 / k.rws_pct) ** k.ec   # cm (Kuznetsov)
    n = (2.2 - 14 * B / k.d_mm) * math.sqrt((1 + S / B) / 2) * (1 - k.W / B) * (k.cob or k.Lc / k.H)  # Cunningham
    n = max(n, 0.3)
    out = dict(B=B, S=S, Q=Q, V=V, K=K, X50=X50, n=n, model=k.model, finos=k.finos)
    if k.model == "KCO":
        xmax = k.xmax_cm if k.xmax_cm else 100 * min(B, S)
        xmax = max(xmax, 1.05 * X50)
        b = 2 * math.log(2) * math.log(xmax / X50) * n        # Ouchterlony (2005)
        out.update(xmax=xmax, b=b)
    out["P20"], out["P80"] = size_model(out, 20), size_model(out, 80)
    return out


def size_model(r: dict, pct: float) -> float:
    """Tamaño (cm) para un % pasante. Con r["finos"], bajo el P40 rige la ley de potencia de Lownds."""
    x = _size_base(r, pct)
    if r.get("finos") and pct < 40:
        x = _size_base(r, 40) * (max(pct, 1e-6) / 40) ** (1 / COLA)
    return x


def passing_model(r: dict, x):
    """% pasante para tamaños x (cm), con la misma cola de finos. P50, P80 y P99 no cambian con ella."""
    x = np.asarray(x, dtype=float)
    P = _passing_base(r, x)
    if r.get("finos"):
        x40 = _size_base(r, 40)
        P = np.where(x < x40, 40 * (np.maximum(x, 0) / x40) ** COLA, P)
    return P


def _size_base(r: dict, pct: float) -> float:
    if r.get("model") == "KCO":
        p = min(max(pct, 1e-6), 99.999) / 100
        xmax, X50, b = r["xmax"], r["X50"], r["b"]
        return xmax * math.exp(-math.log(xmax / X50) * ((1 / p - 1) ** (1 / b)))
    return size_at(r["X50"], r["n"], pct)


def _passing_base(r: dict, x):
    if r.get("model") == "KCO":
        xmax, X50, b = r["xmax"], r["X50"], r["b"]
        xc = np.clip(x, 1e-6, xmax * (1 - 1e-9))
        P = 1 / (1 + (np.log(xmax / xc) / math.log(xmax / X50)) ** b)
        return np.where(x >= xmax, 100.0, P * 100)
    return (1 - np.exp(-0.693 * (x / r["X50"]) ** r["n"])) * 100


def model_curve(r: dict, xmax=None, npts=240):
    xmax = xmax or (r.get("xmax") or r["X50"] * 4)
    x = np.geomspace(min(0.1, xmax / 100), xmax, npts)
    return x, passing_model(r, x)


def size_at(X50, n, pct):
    """Tamaño para un % pasante dado (Rosin-Rammler con X50)."""
    pct = min(max(pct, 1e-6), 99.999) / 100
    return X50 * (math.log(1 / (1 - pct)) / math.log(2)) ** (1 / n)


def rosin_rammler_curve(X50, n, xmax=None, npts=200):
    xmax = xmax or X50 * 4
    x = np.linspace(0.01, xmax, npts)
    R = 1 - np.exp(-0.693 * (x / X50) ** n)
    return x, R * 100


def optimize_burden_kuzram(k: KuzRamInput, P80_target: float, B_min: float, B_max: float):
    """Busca el burden que hace P80(B) = objetivo (búsqueda acotada)."""
    f = lambda B: (kuzram(B, k)["P80"] - P80_target) ** 2
    res = minimize_scalar(f, bounds=(B_min, B_max), method="bounded", options=dict(xatol=1e-4))
    r = kuzram(res.x, k)
    r["converged"] = abs(r["P80"] - P80_target) / P80_target < 0.02
    hist = []
    Bs = np.linspace(B_min, B_max, 60)
    for B in Bs:
        hist.append(kuzram(B, k))
    return r, pd.DataFrame(hist)


# ----------------------------------------------------------------------------
# Ruta ML
# ----------------------------------------------------------------------------
def ml_features(B, SB, base: dict) -> dict:
    S = SB * B
    Q = base["q"] * base["Lc"]
    v = dict(base)
    v.update(B=B, S=S, SB=SB, Q=Q, K=Q / (B * S * base["H"]))
    return v


class DemoSurrogate:
    """Sustituto de DEMOSTRACIÓN (Kuz-Ram con término no lineal). No usar para diseño real."""
    feature_names_in_ = np.array(["B", "S", "d_mm", "q", "Lc", "H", "RMR", "RWS"])

    def __init__(self, A=7.0):
        self.A = A

    def predict(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        out = []
        for _, r in X.iterrows():
            k = KuzRamInput(A=self.A * (1 + 0.004 * (60 - r.RMR)), q=r.q, Lc=r.Lc, H=r.H, d_mm=r.d_mm,
                            W=0.04, rws_pct=r.RWS, SB=r.S / r.B)
            p = kuzram(r.B, k, r.S)["P80"]
            out.append(p * (1 + 0.08 * math.sin(3 * r.B)))
        return np.array(out)


def model_feature_names(model):
    names = getattr(model, "feature_names_in_", None)
    if names is None and hasattr(model, "steps"):
        names = getattr(model.steps[-1][1], "feature_names_in_", None)
    return list(names) if names is not None else None


def optimizar(p80, B_bounds, SB_bounds, objetivo, lam=0.15, seed=0):
    """Evolución Diferencial sobre el burden y S/B. p80(B, SB) -> cm, o None si esa malla no es válida."""
    ref = 1.0 / (B_bounds[1] ** 2 * SB_bounds[1])

    def obj(x):
        v = p80(*x)
        if v is None or not math.isfinite(v):
            return 1e3
        return abs(v - objetivo) / objetivo + lam * (1.0 / (x[0] * x[1] * x[0]) / ref - 1) * 0.1      # segundo término: perforación por m³ (∝ costo)
    res = differential_evolution(obj, [B_bounds, SB_bounds], seed=seed, maxiter=60, popsize=15, tol=1e-6, polish=True)
    B, SB = map(float, res.x)
    v = p80(B, SB)
    return dict(B=B, SB=SB, S=B * SB, P80=float("nan") if v is None else v, fun=res.fun, nfev=res.nfev)
