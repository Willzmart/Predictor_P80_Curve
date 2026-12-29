"""Elementos finitos 3D, dinámicos y explícitos, para la voladura. Sin Streamlit. Unidades SI por dentro (m, s, kg, Pa).

Malla: cubos iguales de 8 nodos, un punto de integración y control de los modos de reloj de arena (Flanagan–Belytschko).
Tiempo: diferencias centradas con masa concentrada. Bordes donde sigue la roca: amortiguadores de Lysmer (no reflejan). Plano de simetría:
velocidad normal nula.

Roca: elástica hasta que
- la tracción principal pasa de la resistencia dinámica: la grieta cruza el elemento a 0.38·Cp y le quita resistencia (D de 0 a 1);
- el corte pasa de Drucker–Prager: el desviador vuelve a la superficie y la deformación plástica también suma daño.
Con D = 1 queda como roca suelta: no toma tracción y solo resiste por fricción. Las grietas se abren y se cierran con la deformación de volumen.

Explosivo: cada celda de taladro guarda la masa de gas y su volumen; la presión sale de la densidad del gas, con exponente 3 hasta 200 MPa y 1.3
por debajo. Los gases pasan a las celdas agrietadas vecinas, empujan ahí y escapan al llegar a una cara libre.
"""
import math
import sys
import threading
import types
from types import SimpleNamespace as N

import numpy as np

try:
    import numba as nb
except ImportError:                                             # la página lo avisa
    nb = None

F4 = np.float32
VACIO, ROCA, HUECO = 0, 1, 2
PK, G1, G2 = 200e6, 3.0, 1.3                                     # presión de cruce y exponentes de los gases
FUENTE = 1.30                                                    # la columna de un elemento da 0.77 del momento de una cavidad cilíndrica (contraste con la solución exacta)
AMORT = 1.0                                                      # viscosidad de la roca / (ρ·Cp·diámetro del taladro); ajustada con los dos ensayos de NIOSH
CGRIETA = 0.38                                                   # velocidad de grieta / Cp
# un solo cálculo a la vez: la capa de hilos de numba no admite dos llamadas simultáneas (varios usuarios en el mismo servidor)
CANDADO = sys.modules.setdefault("_vys_fem", types.ModuleType("_vys_fem")).__dict__.setdefault("candado", threading.Lock())


def _jit(**k):
    return nb.njit(fastmath={"nsz", "arcp", "contract", "afn", "reassoc"}, cache=False, **k) if nb else (lambda f: f)


@_jit(inline="always")
def _had(a0, a1, a2, a3, a4, a5, a6, a7):
    """Suma con signos sobre los 8 nodos (bit 0 = x, bit 1 = y, bit 2 = z): derivadas x, y, z y los cuatro modos de reloj de arena."""
    b0, b1, b2, b3 = a0 + a1, a1 - a0, a2 + a3, a3 - a2
    b4, b5, b6, b7 = a4 + a5, a5 - a4, a6 + a7, a7 - a6
    c0, c1, c2, c3 = b0 + b2, b1 + b3, b2 - b0, b3 - b1
    c4, c5, c6, c7 = b4 + b6, b5 + b7, b6 - b4, b7 - b5
    return c1 + c5, c2 + c6, c4 - c0, c3 + c7, c5 - c1, c6 - c2, c7 - c3


@_jit(inline="always")
def _repartir(f, i, j, k, c, x, y, z, xy, xz, yz, xyz):
    """Fuerza de cada nodo a partir de los siete coeficientes: es la transpuesta de _had."""
    p, q, r, s = x + y, x - y, xz + yz, xz - yz
    f[i, j, k, c] += -p - z + xy + r - xyz
    f[i + 1, j, k, c] += q - z - xy - s + xyz
    f[i, j + 1, k, c] += -q - z - xy + s + xyz
    f[i + 1, j + 1, k, c] += p - z + xy - r - xyz
    f[i, j, k + 1, c] += -p + z + xy - r + xyz
    f[i + 1, j, k + 1, c] += q + z - xy + s - xyz
    f[i, j + 1, k + 1, c] += -q + z - xy - s - xyz
    f[i + 1, j + 1, k + 1, c] += p + z + xy + r + xyz


@_jit(inline="always")
def _principal(xx, yy, zz, xy, yz, xz, q):
    """Mayor valor principal del desviador; q = √(3·J2)."""
    J3 = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
    r = 13.5 * J3 / (q * q * q)
    r = min(1.0, max(-1.0, r))
    return 2.0 / 3.0 * q * math.cos(math.acos(r) / 3.0)


@_jit(inline="always")
def _presion(rho, r0, p0, rk, pk):
    if rho <= 0:
        return 0.0
    return p0 * (rho / r0) ** 3 if rho > rk else pk * (rho / rk) ** 1.3


@_jit(parallel=True)
def _avanza(n, t, dt, h, ro, cp, la, mu, ft, a, b, bf, epf, tipo, g, fr, v, u, f, im, cd, pico, s, ev, D, w, gas, gas2, vg, phi, cel, ch, r0, p0, rk, pk, sen, reg, nreg, dif, pw, er, fe, previo, est, visc):
    """Avanza n pasos. cel: celdas de taladro (i, j, k); ch: (volumen, masa, instante, factor, rampa) de cada una.
    dif: aumento de la resistencia a tracción a 1 s⁻¹, que crece con la raíz cúbica de la tasa de deformación; pw: presión de agua; er: mayor tasa de deformación mientras la tracción pasa de la estática; fe: fuerza que
    equilibra el esfuerzo in situ; est: relajación estática (amortiguada, con resistencias estáticas)."""
    nx, ny, nz = tipo.shape
    ar_, vol_ = h * h / 4, h ** 3
    chg_, khg_, qv_ = 0.03 * ro * cp * h * h / 8, mu * h / 24, 0.08 * ro * cp * h
    K_, i4h_, kg = la + 2 * mu / 3, 1 / (4 * h), vg * dt / h
    dDt_ = CGRIETA * cp / h * dt
    # todo en precisión simple: mezclar con dobles duplica el tiempo
    uno, cero, c23, c05, c001, c005, c09, c01, c15, c3 = np.float32(1), np.float32(0), np.float32(.6667), np.float32(.5), np.float32(.01), np.float32(.05), np.float32(.9), np.float32(.1), np.float32(1.5), np.float32(3)
    chico, f43, m2g, dt2 = np.float32(1e-8), np.float32(4 * h / 3), np.float32(2 * mu * dt * i4h_), np.float32(dt / 2)
    ar, vol, chg, khg, qv, K, i4h, dDt, dts = np.float32(ar_), np.float32(vol_), np.float32(chg_), np.float32(khg_), np.float32(qv_), np.float32(K_), np.float32(i4h_), np.float32(dDt_), np.float32(dt)
    et = np.float32(visc * ro * cp * h * i4h_)
    amo, ter = np.float32(0.7 if est else 0), np.float32(1 / 3)
    hay = False
    for _ in range(n):
        t += dt
        for c in range(len(cel)):                                # detonación: la masa de gas entra en una rampa corta
            if t > ch[c, 2] and not est:
                i, j, k = cel[c]
                if tipo[i, j, k] == 0:
                    continue
                tipo[i, j, k] = 2                                 # hasta detonar, la celda cargada se comporta como roca
                x = min(1.0, (t - ch[c, 2]) / ch[c, 4]) - min(1.0, max(0.0, (t - dt - ch[c, 2]) / ch[c, 4]))
                gas[i, j, k] += x * ch[c, 1]
                hay = True
        for color in range(2):
            for i0 in nb.prange((nx + 1 - color) // 2):
                i = 2 * np.int64(i0) + color
                for j in range(ny):
                    for k in range(nz):
                        ti = tipo[i, j, k]
                        if ti == 0 or (ti == 1 and not previo and pico[i, j, k] + pico[i + 1, j + 1, k + 1] + pico[i + 1, j, k] + pico[i, j + 1, k] +
                                       pico[i, j, k + 1] + pico[i + 1, j, k + 1] + pico[i, j + 1, k + 1] + pico[i + 1, j + 1, k] == 0):
                            continue                              # la onda aún no llega
                        x0, y0, z0, p0a, p0b, p0c, p0d = _had(v[i, j, k, 0], v[i + 1, j, k, 0], v[i, j + 1, k, 0], v[i + 1, j + 1, k, 0],
                                                              v[i, j, k + 1, 0], v[i + 1, j, k + 1, 0], v[i, j + 1, k + 1, 0], v[i + 1, j + 1, k + 1, 0])
                        x1, y1, z1, p1a, p1b, p1c, p1d = _had(v[i, j, k, 1], v[i + 1, j, k, 1], v[i, j + 1, k, 1], v[i + 1, j + 1, k, 1],
                                                              v[i, j, k + 1, 1], v[i + 1, j, k + 1, 1], v[i, j + 1, k + 1, 1], v[i + 1, j + 1, k + 1, 1])
                        x2, y2, z2, p2a, p2b, p2c, p2d = _had(v[i, j, k, 2], v[i + 1, j, k, 2], v[i, j + 1, k, 2], v[i + 1, j + 1, k, 2],
                                                              v[i, j, k + 1, 2], v[i + 1, j, k + 1, 2], v[i, j + 1, k + 1, 2], v[i + 1, j + 1, k + 1, 2])
                        _, _, _, r0a, r0b, r0c, r0d = _had(u[i, j, k, 0], u[i + 1, j, k, 0], u[i, j + 1, k, 0], u[i + 1, j + 1, k, 0],
                                                     u[i, j, k + 1, 0], u[i + 1, j, k + 1, 0], u[i, j + 1, k + 1, 0], u[i + 1, j + 1, k + 1, 0])
                        _, _, _, r1a, r1b, r1c, r1d = _had(u[i, j, k, 1], u[i + 1, j, k, 1], u[i, j + 1, k, 1], u[i + 1, j + 1, k, 1],
                                                     u[i, j, k + 1, 1], u[i + 1, j, k + 1, 1], u[i, j + 1, k + 1, 1], u[i + 1, j + 1, k + 1, 1])
                        _, _, _, r2a, r2b, r2c, r2d = _had(u[i, j, k, 2], u[i + 1, j, k, 2], u[i, j + 1, k, 2], u[i + 1, j + 1, k, 2],
                                                     u[i, j, k + 1, 2], u[i + 1, j, k + 1, 2], u[i, j + 1, k + 1, 2], u[i + 1, j + 1, k + 1, 2])
                        dv = (x0 + y1 + z2) * i4h
                        e = ev[i, j, k] + dv * dts
                        ev[i, j, k] = e
                        d, gi, fi = D[i, j, k], g[i, j, k], fr[i, j, k]
                        pg = cero
                        if ti == 2:
                            if gas[i, j, k] > 0:
                                pg = w[i, j, k] * _presion(gas[i, j, k] / (phi[i, j, k] + max(e, cero) * vol), r0, p0, rk, pk)
                            sxx = syy = szz = -pg
                            sxy = syz = sxz = cero
                            ac, kc = c01 * chg, cero
                        else:
                            m2 = m2g * gi
                            tr = dv * f43
                            q0 = s[i, j, k, 0] + m2 * (x0 - tr)
                            q1 = s[i, j, k, 1] + m2 * (y1 - tr)
                            q2 = s[i, j, k, 2] + m2 * (z2 - tr)
                            q3 = s[i, j, k, 3] + c05 * m2 * (y0 + x1)
                            q4 = s[i, j, k, 4] + c05 * m2 * (z1 + y2)
                            q5 = s[i, j, k, 5] + c05 * m2 * (z0 + x2)
                            p = -K * gi * e
                            q = math.sqrt(c15 * (q0 * q0 + q1 * q1 + q2 * q2) + c3 * (q3 * q3 + q4 * q4 + q5 * q5)) + uno
                            wa = pw[i, j, k]
                            p = p - wa                            # presión efectiva: el agua descarga el contacto entre granos
                            tl = ft * fi
                            x = cero
                            if d < 1 and c23 * q - p > tl and not est:
                                x = i4h * math.sqrt(x0 * x0 + y1 * y1 + z2 * z2 + c05 * ((y0 + x1) ** 2 + (z1 + y2) ** 2 + (z0 + x2) ** 2))
                                if x > er[i, j, k]:                # tasa con que se estira sobre su resistencia estática: fija el tamaño del fragmento
                                    er[i, j, k] = x
                                tl *= max(uno, dif * x ** ter)
                            if d < 1 and c23 * q - p > tl:                # tracción: solo entonces hace falta el valor principal
                                if _principal(q0, q1, q2, q3, q4, q5, q) - p > tl:
                                    d = min(uno, d + dDt)
                            p = max(p, -(uno - d) * tl)
                            y = (uno - d) * fi * (a + b * max(p, cero)) + d * bf * max(p, cero)
                            if q > y:
                                if d < 1:
                                    d = min(uno, d + (q - y) / (c3 * mu * gi) / epf)
                                y /= q
                                q0 *= y
                                q1 *= y
                                q2 *= y
                                q3 *= y
                                q4 *= y
                                q5 *= y
                            s[i, j, k, 0], s[i, j, k, 1], s[i, j, k, 2] = q0, q1, q2
                            s[i, j, k, 3], s[i, j, k, 4], s[i, j, k, 5] = q3, q4, q5
                            D[i, j, k] = d
                            if gas[i, j, k] > 0:
                                pg = d * _presion(gas[i, j, k] / (vol * (c001 * max(d, c005) + max(e, cero))), r0, p0, rk, pk)
                            p = p + wa + pg - (qv * dv * (uno - c09 * d) if dv < 0 else cero)
                            ml = et * (uno - c09 * d)                         # amortiguación viscosa del material
                            sxx, syy, szz = q0 - p + ml * (x0 - tr), q1 - p + ml * (y1 - tr), q2 - p + ml * (z2 - tr)
                            sxy, syz, sxz = q3 + c05 * ml * (y0 + x1), q4 + c05 * ml * (z1 + y2), q5 + c05 * ml * (z0 + x2)
                            ac, kc = chg * (uno - c09 * d), khg * gi * (uno - d)
                        _repartir(f, i, j, k, 0, -ar * sxx, -ar * sxy, -ar * sxz, -ac * p0a - kc * r0a, -ac * p0b - kc * r0b, -ac * p0c - kc * r0c, -ac * p0d - kc * r0d)
                        _repartir(f, i, j, k, 1, -ar * sxy, -ar * syy, -ar * syz, -ac * p1a - kc * r1a, -ac * p1b - kc * r1b, -ac * p1c - kc * r1c, -ac * p1d - kc * r1d)
                        _repartir(f, i, j, k, 2, -ar * sxz, -ar * syz, -ar * szz, -ac * p2a - kc * r2a, -ac * p2b - kc * r2b, -ac * p2c - kc * r2c, -ac * p2d - kc * r2d)
        for i in nb.prange(nx + 1):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    m = im[i, j, k]
                    if m == 0:
                        continue
                    vv = cero
                    for c in range(3):
                        x = cd[i, j, k, c] * m * dt2
                        z = f[i, j, k, c]
                        if previo:
                            z += fe[i, j, k, c]
                            if est:
                                z -= amo * abs(z) * (uno if v[i, j, k, c] > 0 else -uno if v[i, j, k, c] < 0 else cero)
                        y = (v[i, j, k, c] * (uno - x) + z * m * dts) / (uno + x) if x < 1e6 else cero
                        if abs(y) < chico:                       # evita números desnormalizados, muy lentos
                            y = cero
                        v[i, j, k, c] = y
                        u[i, j, k, c] += y * dts
                        f[i, j, k, c] = 0
                        vv += y * y
                    if vv > pico[i, j, k] and not est:
                        pico[i, j, k] = vv
        if hay and vg > 0:                                       # paso de gases por las grietas
            for i0 in nb.prange(nx):
                i = np.int64(i0)
                for j in range(ny):
                    for k in range(nz):
                        x = gas[i, j, k]
                        ti = tipo[i, j, k]
                        if ti == 0 or (ti == 1 and D[i, j, k] < 0.5):
                            gas2[i, j, k] = 0 if ti == 0 else x
                            continue
                        va = (phi[i, j, k] if ti == 2 else vol * 0.01 * D[i, j, k]) + max(ev[i, j, k], 0.0) * vol
                        dm = 0.0
                        for c in range(6):
                            r = 1 - 2 * (c & 1)
                            ii, jj, kk = i + (r if c < 2 else 0), j + (r if 2 <= c < 4 else 0), k + (r if c >= 4 else 0)
                            if ii < 0 or jj < 0 or kk < 0 or ii >= nx or jj >= ny or kk >= nz:
                                continue
                            to = tipo[ii, jj, kk]
                            if to == 0:
                                dm -= x                           # cara libre: escapa
                            elif to == 2 or D[ii, jj, kk] >= 0.5:
                                vb = (phi[ii, jj, kk] if to == 2 else vol * 0.01 * D[ii, jj, kk]) + max(ev[ii, jj, kk], 0.0) * vol
                                dm += (gas[ii, jj, kk] / vb - x / va) * min(va, vb)
                        gas2[i, j, k] = max(0.0, x + kg * dm)
            gas, gas2 = gas2, gas
        for c in range(len(sen)):
            if nreg < reg.shape[0]:
                for e in range(3):
                    reg[nreg, c, e] = v[sen[c, 0], sen[c, 1], sen[c, 2], e]
        nreg += 1
    return t, gas, gas2, nreg


def presion_taladro(rho_e, vod, razon):
    """Presión inicial en la pared (Pa) con el explosivo llenando `razon` del volumen (1 = acoplado). Expansión isotérmica con covolumen de Cook:
    P = Pe·a(ue)/a(u), a(u) = u − 1.1·e^(−0.473/u), u en cm³/g (Hustrulid, NIOSH; prediseño de precorte)."""
    pe, ue = rho_e * vod ** 2 / 8, 1000. / rho_e
    a = lambda u: u - 1.1 * math.exp(-.473 / u)
    return pe if razon >= 1 else pe * a(ue) / a(ue / razon)


def _tait(P):
    """Fracción de volumen que cede el agua a la presión P."""
    return 1 - (1 + 7.15 * P / 2.2e9) ** (-1 / 7.15)


def carga_en_agua(rho_e, vod, razon):
    """Con el espacio anular lleno de agua, los gases solo ganan lo que el agua se comprime. Devuelve (presión, razón de llenado equivalente)."""
    z = razon
    for _ in range(40):
        P = presion_taladro(rho_e, vod, z)
        z = .5 * z + .5 * razon / (razon + (1 - razon) * _tait(P))
    return P, z


class Modelo:
    """Bloque de nx × ny × nz elementos de lado h con origen o (m). bordes: 'a' absorbe, 's' simetría, 'l' libre, en −x +x −y +y −z +z.

    roca: E (GPa), nu, rho (t/m³), ucs y st (MPa), dif (resistencia a tracción a 1 s⁻¹ / estática), difc (compresión dinámica / estática)."""

    def __init__(self, o, forma, h, roca, bordes="aaaaaa"):
        R = roca
        self.o, self.forma, self.h, self.roca = np.asarray(o, float), tuple(int(k) for k in forma), float(h), R
        E, nu, self.ro = R["E"] * 1e9, R["nu"], R["rho"] * 1000
        self.mu = E / 2 / (1 + nu)
        self.la = E * nu / (1 + nu) / (1 - 2 * nu)
        self.cp, self.cs = math.sqrt((self.la + 2 * self.mu) / self.ro), math.sqrt(self.mu / self.ro)
        self.amortiguar(0.)
        self.ft, self.dif = R["st"] * 1e6, F4(R.get("dif", 2.5))
        self.b, self.bf, self.difc = 1.6, 1.2, R.get("difc", 1.5)
        self.a = R["ucs"] * 1e6 * self.difc * (1 - self.b / 3)
        self.epf = R.get("epf", .02)
        n, m = self.forma, tuple(k + 1 for k in self.forma)
        self.tipo = np.ones(n, np.uint8)
        # rigidez y resistencia respecto a la roca sana; la resistencia varía al azar para que las grietas no sigan la cuadrícula
        self.junta = np.zeros(n, bool)
        self.g, self.fr = np.ones(n, F4), np.clip(1 + R.get("var", .2) * np.random.default_rng(1).standard_normal(n), .4, 1.6).astype(F4)
        self.D, self.ev, self.w, self.phi = (np.zeros(n, F4) for _ in range(4))
        self.s = np.zeros((*n, 6), F4)
        self.gas, self.gas2 = np.zeros(n, F4), np.zeros(n, F4)
        self.pw, self.er = np.zeros(n, F4), np.zeros(n, F4)
        self.fe, self.previo = np.zeros((1, 1, 1, 3), F4), False
        self.v, self.u, self.f = (np.zeros((*m, 3), F4) for _ in range(3))
        self.pico = np.zeros(m, F4)
        self.bordes, self.t, self.vg, self.hacia, self.factor = bordes, 0., 300., None, 1.
        self.cel, self.ch = np.zeros((0, 3), np.int64), np.zeros((0, 5))
        self.sen, self.reg, self.nreg = np.zeros((0, 3), np.int64), np.zeros((0, 0, 3), F4), 0
        self.r0, self.p0 = 1000., 1e9
        self.masas()

    def amortiguar(self, d):
        """Amortiguación de la roca para taladros de diámetro d (m). La viscosidad crece con d, así la onda pierde lo mismo por diámetro recorrido y no
        depende del tamaño del elemento. Llamar antes de `carga` y `sensores`."""
        self.visc = self.roca.get("amort", AMORT) * d / self.h
        self.dt = .55 / math.sqrt(1 + 4 * self.visc) * self.h / self.cp

    # -------------------------------------------------------- geometría
    def centros(self):
        return np.meshgrid(*(self.o[c] + (np.arange(self.forma[c]) + .5) * self.h for c in range(3)), indexing="ij", sparse=True)

    def nodo(self, p):
        return tuple(int(min(max(round((p[c] - self.o[c]) / self.h), 0), self.forma[c])) for c in range(3))

    def celda(self, p):
        return tuple(int(math.floor((p[c] - self.o[c]) / self.h)) for c in range(3))

    def masas(self):
        """Masa de cada nodo según los elementos presentes, y amortiguadores en los bordes."""
        m, q = np.zeros(self.f.shape[:3]), (self.tipo > 0) * self.ro * self.h ** 3 / 8
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    m[i:i + q.shape[0], j:j + q.shape[1], k:k + q.shape[2]] += q
        self.im = np.where(m > 0, 1 / np.maximum(m, 1e-30), 0).astype(F4)
        c = np.zeros(self.f.shape, F4)
        for e in range(3):
            for l in (0, 1):
                b = self.bordes[2 * e + l]
                if b == "l":
                    continue
                cara = [slice(None)] * 3
                cara[e] = -1 if l else 0
                if b == "s":
                    c[(*cara, e)] = 1e20
                    continue
                el = [slice(None)] * 3
                el[e] = -1 if l else 0
                x = (self.tipo[tuple(el)] > 0) * self.h ** 2 / 4
                A = np.zeros(tuple(k + 1 for k in x.shape))
                for i in (0, 1):
                    for j in (0, 1):
                        A[i:i + x.shape[0], j:j + x.shape[1]] += x
                for d in range(3):
                    c[(*cara, d)] += (A * self.ro * (self.cp if d == e else self.cs)).astype(F4)
        self.cd = c

    def falla(self, n, p, e, E_rel=.02, f_rel=.05):
        """Plano n·(X − p) = 0 de espesor e (m): los elementos que corta pierden rigidez (en serie con su relleno) y resistencia."""
        X, Y, Z = self.centros()
        d = np.abs((X - p[0]) * n[0] + (Y - p[1]) * n[1] + (Z - p[2]) * n[2])
        k = d <= max(e, self.h * np.abs(n).max()) / 2 + 1e-9
        r = min(1., e / self.h)
        self.g[k] = np.minimum(self.g[k], 1 / (1 - r + r / E_rel))
        self.fr[k] = np.minimum(self.fr[k], f_rel)
        return k

    def carga(self, a, b, d, q, rho_e, vod, t0, cebo, alfa=1.5, agua=False):
        """Columna de explosivo de a hasta b en un taladro de diámetro d (m), con q kg/m; cebo: punto donde inicia; t0 en s."""
        a, b, cebo = (np.asarray(x, float) for x in (a, b, cebo))
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / (self.h / 4))))
        c, p0 = {}, rho_e * vod ** 2 / 8                          # presión en el taladro con carga acoplada
        if not len(self.cel):
            self.r0, self.p0 = rho_e, p0
        for i in range(n):
            p = a + (b - a) * (i + .5) / n
            e = self.celda(p)
            if all(0 <= e[x] < self.forma[x] for x in range(3)) and self.tipo[e]:
                z = c.setdefault(e, [0., math.inf])
                z[0] += L / n
                z[1] = min(z[1], t0 + float(np.linalg.norm(p - cebo)) / vod)
        A = math.pi * d * d / 4
        razon = min(1., q / rho_e / A)
        P, z = carga_en_agua(rho_e, vod, razon) if agua and razon < .98 else (presion_taladro(rho_e, vod, razon), razon)
        rk = self.r0 * min(1., PK / self.p0) ** (1 / G1)           # masa de gas que, en la ley del modelo, da esa presión inicial
        P = P * self.p0 / p0
        den = self.r0 * (P / self.p0) ** (1 / G1) if P > PK else rk * (P / min(PK, self.p0)) ** (1 / G2)
        re = self.h / math.sqrt(math.pi)
        fw = min(1., (d / 2 / re) ** alfa) * FUENTE * p0 / self.p0
        nue = [(e, (A * l * razon / z, den * A * l * razon / z, t, fw, 2 * self.h / self.cp)) for e, (l, t) in c.items()]
        if nue:
            for e, z in nue:
                self.w[e] = max(self.w[e], z[3])
                self.phi[e] += z[0]
            self.cel = np.r_[self.cel, np.array([e for e, _ in nue], np.int64)]
            self.ch = np.r_[self.ch, np.array([z for _, z in nue])]
        return len(nue)

    def taco(self, a, b):
        """Taco: material suelto por donde escapan los gases."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / (self.h / 3))))
        for i in range(n):
            e = self.celda(a + (b - a) * (i + .5) / n)
            if all(0 <= e[x] < self.forma[x] for x in range(3)) and self.tipo[e] == ROCA:
                self.D[e], self.g[e] = 1., .05

    def sensores(self, P, dur):
        self.sen = np.array([self.nodo(p) for p in P], np.int64).reshape(-1, 3)
        self.reg, self.nreg = np.zeros((int(dur / self.dt) + 8, len(self.sen), 3), F4), 0

    # -------------------------------------------------------- tiempo
    def correr(self, dur, cada=None, foto=None, elastico=False, est=False):
        """Avanza `dur` segundos. `foto(self)` se llama cada `cada` segundos."""
        if nb is None:
            raise RuntimeError("Falta numba")
        fin, cada = self.t + dur, cada or dur
        gr = 1e9 if elastico else 1.
        rk = self.r0 * min(1., PK / self.p0) ** (1 / G1)
        x = lambda q: F4(q)
        while self.t < fin - self.dt / 2:
            n = max(1, int(round(min(cada, fin - self.t) / self.dt)))
            with CANDADO:
                self.t, self.gas, self.gas2, self.nreg = _avanza(
                    n, self.t, self.dt, x(self.h), x(self.ro), x(self.cp), x(self.la), x(self.mu), x(self.ft * gr), x(self.a * gr / (self.difc if est else 1)), x(self.b), x(self.bf), x(self.epf), self.tipo,
                    self.g, self.fr, self.v, self.u, self.f, self.im, self.cd, self.pico, self.s, self.ev, self.D, self.w, self.gas, self.gas2, x(self.vg), self.phi, self.cel,
                    self.ch, x(self.r0), x(self.p0 * self.factor), x(rk), x(min(PK, self.p0) * self.factor), self.sen, self.reg, self.nreg, self.dif, self.pw, self.er, self.fe, self.previo, est, x(self.visc))
            if foto:
                foto(self)

    def reposo(self):
        """Entre dos salidas: las ondas y los gases ya se disiparon. Quedan el daño y las grietas abiertas."""
        for A in (self.v, self.u, self.f, self.gas, self.gas2):
            A[...] = 0
        if self.previo:                                          # el esfuerzo se redistribuye alrededor del hueco nuevo
            self.relajar(.6)
        else:
            self.s[...] = 0
            self.ev[(self.D < .5) | (self.ev < 0)] = 0

    def desprender(self, vmin=1., ultima=False):
        """Retira la roca que ya no está unida al macizo: bloques rodeados de grietas y todo lo que, terminada la onda, sigue moviéndose a
        más de vmin (m/s) con salida a una cara libre. Devuelve (celdas, velocidad de cada una)."""
        from scipy.ndimage import binary_dilation, binary_opening, label
        rota = (self.tipo == ROCA) & (self.D > .9) | (self.tipo == HUECO) & (self.ch_listo())
        sana = (self.tipo > 0) & ~rota
        L, n = label(sana)
        fijo = np.zeros(n + 1, bool)
        for e in range(3):
            for l in (0, 1):
                if self.bordes[2 * e + l] == "a":
                    q = [slice(None)] * 3
                    q[e] = -1 if l else 0
                    fijo[np.unique(L[tuple(q)])] = True
        fijo[0] = True
        V = self.v_elem()
        r = np.sqrt((V ** 2).sum(-1))
        if self.hacia == "banco":                                 # solo cuenta lo que va hacia la cara libre o hacia arriba, no lo que se apoya atrás
            r = np.hypot(np.minimum(V[..., 0], 0), np.maximum(V[..., 2], 0))
        suelto = ~fijo[L] & (r > .5 * vmin) if self.hacia == "banco" and not ultima else ~fijo[L]      # en el banco, un bloque aislado sigue apoyado
        # hasta que lo empujan; tras la última salida ya no tiene roca delante y cae por su peso
        cand = (suelto | (r > vmin)) & (sana | rota)
        if self.hacia == "techo":                                 # roca rota sobre el vacío: cae por su peso aunque la voladura ya no la mueva; una grieta suelta no
            cand |= binary_opening(rota, np.ones((2, 2, 2)))
        L, n = label(cand)
        toca = np.unique(L[cand & binary_dilation(self.tipo == VACIO)]) if (self.tipo == VACIO).any() else []
        for e in range(3):
            for l in (0, 1):
                if self.bordes[2 * e + l] == "l":
                    q = [slice(None)] * 3
                    q[e] = -1 if l else 0
                    toca = np.union1d(toca, np.unique(L[tuple(q)]))
        k = cand & np.isin(L, toca)
        c = np.argwhere(k)
        v, tam = V[k], self.tamanos(k, sana)[k]
        self.tipo[k] = VACIO
        self.masas()
        return c, v, tam

    def tamanos(self, k, sana):
        """Tamaño del fragmento al que pertenece cada celda desprendida (m): el menor entre la distancia libre entre grietas de la malla (media
        geométrica en x, y, z) y el que da la tasa con que la onda la estiró (la malla no ve grietas más finas que un elemento). Grady y Kipp:
        s = (√24·K_Ic/(ρ·c·tasa))^(2/3), con K_Ic ≈ σt/6.88 (MPa·√m; Zhang, 2002)."""
        # las juntas de la malla no cortan aquí: `fracturar` las cuenta con su separación real
        m, t = k & (sana | self.junta), np.ones(self.forma)
        for e in range(3):
            a = np.moveaxis(m, e, -1)
            n = a.shape[-1]
            i = np.arange(n)
            ant = np.maximum.accumulate(np.where(a, -1, i), -1)   # última grieta antes y primera después de cada celda
            sig = np.minimum.accumulate(np.where(a, n, i)[..., ::-1], -1)[..., ::-1]
            t *= np.moveaxis(np.where(a, sig - ant - 1, 1), -1, e)
        t = np.cbrt(t) * self.h
        kic = self.roca["st"] / 6.88 * 1e6
        gk = np.where(self.er <= 0, 1e9, (math.sqrt(24) * kic / (self.ro * self.cp * np.maximum(self.er, 1e-2))) ** (2 / 3))
        return np.minimum(gk, np.where(m, t, 3 * self.h))

    def esfuerzo(self, sx, sy, sz):
        """Esfuerzo in situ (Pa, compresión positiva; números o matrices por elemento) y la fuerza exterior que lo equilibra. Después de quitar
        el hueco hay que llamar a `relajar`."""
        S = [np.broadcast_to(np.asarray(q, float), self.forma) for q in (sx, sy, sz)]
        p, K = sum(S) / 3, self.la + 2 * self.mu / 3
        for c in range(3):
            self.s[..., c] = p - S[c]
        self.ev[...] = -p / K / self.g
        ar, n = self.h ** 2 / 4, self.forma
        fe = np.zeros(self.f.shape)
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    for c, b in enumerate((i, j, k)):
                        fe[i:i + n[0], j:j + n[1], k:k + n[2], c] -= (2 * b - 1) * ar * S[c]
        for e in range(3):
            for l in (0, 1):
                if self.bordes[2 * e + l] == "l":
                    q = [slice(None)] * 3
                    q[e] = -1 if l else 0
                    fe[(*q, e)] = 0
        self.fe, self.previo = fe.astype(F4), True
        q = self.tipo == VACIO
        self.s[q], self.ev[q] = 0, 0

    def relajar(self, vueltas=1.5):
        """Lleva el modelo al equilibrio estático con amortiguación local."""
        t, n = self.t, int(vueltas * 2 * max(self.forma) / .55)
        reg, self.reg, self.sen = (self.reg, self.sen, self.nreg), np.zeros((0, 0, 3), F4), np.zeros((0, 3), np.int64)
        self.correr(n * self.dt, est=True)
        self.t, (self.reg, self.sen, self.nreg) = t, reg
        self.v[...] = 0
        self.u[...] = 0

    def familia(self, n, s, largo=0., fr=.05, puentes=.2, azar=0):
        """Familia de juntas: planos de normal n cada s metros, con posición algo irregular. Una junta de `largo` m se interrumpe con puentes de
        roca. Devuelve la separación usada: nunca menor de 2.5 elementos, porque la malla no resuelve menos."""
        n = np.asarray(n, float) / np.linalg.norm(n)
        s1, g = max(s, 2.5 * self.h), np.random.default_rng(100 + azar)
        X = np.stack(np.broadcast_arrays(*self.centros()), -1)
        d = X @ n
        q = np.floor((d.min() - s1, d.max() + 2 * s1)[0] / s1), int(np.ceil((d.max() - d.min()) / s1)) + 4
        P = (q[0] + np.arange(q[1]) + g.uniform(0, 1) + g.normal(0, .15, q[1])) * s1
        P.sort()
        i = np.clip(np.searchsorted(P, d), 1, len(P) - 1)
        i = np.where(np.abs(d - P[i - 1]) < np.abs(d - P[i]), i - 1, i)
        k = np.abs(d - P[i]) <= self.h * np.abs(n).max() / 2 + 1e-9      # un elemento de espesor, sin huecos
        if largo and largo < max(self.forma) * self.h:
            a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0])
            a /= np.linalg.norm(a)
            for eje in (a, np.cross(n, a)):
                w = largo * (1 + puentes)
                k &= ((X @ eje + g.uniform(0, w, len(P))[i]) / w) % 1 < 1 / (1 + puentes)
        k &= self.tipo == ROCA
        self.fr[k] = np.minimum(self.fr[k], fr)
        self.junta |= k
        return s1

    def ch_listo(self):
        """Celdas de taladro que ya detonaron."""
        o = np.zeros(self.forma, bool)
        k = self.ch[:, 2] < self.t if len(self.ch) else []
        o[tuple(self.cel[k].T)] = True
        return o

    # -------------------------------------------------------- resultados
    def v_elem(self, A=None):
        """Velocidad media de cada elemento (m/s)."""
        A = self.v if A is None else A
        n = self.forma
        return sum(A[i:i + n[0], j:j + n[1], k:k + n[2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)) / 8


# ---------------------------------------------------------------- voladura completa
def salidas(tiempos, junta):
    """Agrupa los tiempos de salida (s): los que están a menos de `junta` se resuelven en el mismo cálculo."""
    g = []
    for t in sorted(set(tiempos)):
        if g and t - g[-1][-1] < junta:
            g[-1].append(t)
        else:
            g.append([t])
    return g


def tandas(tiempos, junta, ventana):
    """{tiempo real: tiempo de cálculo}. Si los retardos se encadenan durante más de dos ventanas, resolverlos de corrido dejaría la roca rota en su sitio y
    enterraría a los taladros siguientes. Entonces la cadena se parte en tandas de una ventana, y cada tanda se resuelve como una salida aparte."""
    o, t = {}, 0.
    for g in salidas(tiempos, junta):
        B = [[g[0]]]
        for x in g[1:]:
            if g[-1] - g[0] > 2 * ventana and x - B[-1][0] >= ventana - 1e-9:
                B.append([x])
            else:
                B[-1].append(x)
        for q in B:
            t = max(t, q[0])
            o.update({x: t + x - q[0] for x in q})
            t += q[-1] - q[0] + max(junta, ventana) * 1.01
    return o


def volar(m, cargas, ventana, planos, sensores=(), fotos=16, vmin=1., avance=None, junta=None):
    """Detona las cargas por salidas. cargas: dict(a, b, d, q, rho, vod, t, cebo, taco=(p, q) | None, mitad).
    planos: [(eje, posición)] de las secciones que se guardan. Devuelve N(fotos, salidas, vuelo, registros)."""
    real = tandas([c["t"] for c in cargas], junta or ventana, ventana)
    cargas = [dict(c, t=real[c["t"]]) for c in cargas]
    real = {v: k for k, v in real.items()}
    G = salidas([c["t"] for c in cargas], junta or ventana)
    o = N(fotos=[], salidas=[], vuelo=[], tam=[], reg=[], planos=planos, h=m.h, o=m.o, forma=m.forma, vacios=[np.packbits(m.tipo == VACIO)])
    n0 = int((m.tipo > 0).sum())
    for c in cargas:                                             # el taladro cargado existe desde el inicio; el taco es material suelto
        c["n"] = m.carga(c["a"], c["b"], c["d"], c["q"], c["rho"], c["vod"], c["t"], c["cebo"], c.get("alfa", 1.5), c.get("agua", False))
        if c.get("taco"):
            m.taco(*c["taco"])
    m.masas()
    if m.previo:
        m.relajar()
    ix = [(e, min(max(int((x - m.o[e]) / m.h), 0), m.forma[e] - 1)) for e, x in planos]

    def foto(k):
        def f(_):
            V = np.sqrt((m.v ** 2).sum(-1))
            q = []
            for e, i in ix:
                sl = [slice(None)] * 3
                sl[e] = i
                A = V[tuple(sl)]
                A = (A[:-1, :-1] + A[1:, :-1] + A[:-1, 1:] + A[1:, 1:]) / 4
                T = m.tipo[tuple(sl)]
                q.append((np.where(T == VACIO, np.nan, A).astype(np.float32), np.where(T == VACIO, np.nan, m.D[tuple(sl)]).astype(np.float32)))
            o.fotos.append(N(t=m.t - t0 + real[t0], salida=k, planos=q))
            if avance:
                avance((k + (m.t - t0) / dur) / len(G))
        return f
    for k, g in enumerate(G):
        t0, dur = g[0], g[-1] - g[0] + ventana
        m.t = t0
        if len(sensores):
            m.sensores(sensores, dur)
        m.correr(dur, dur / (fotos if len(G) < 25 else 3), foto(k))
        if len(sensores):
            o.reg.append((t0, m.dt, m.reg[:m.nreg].copy()))
        solo = all(q.get("pre") for q in cargas if g[0] - 1e-9 <= q["t"] <= g[-1] + 1e-9)
        c, v, z = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)) if solo else m.desprender(vmin, k == len(G) - 1)      # el precorte no desplaza roca
        o.vuelo.append((k, m.o + (c + .5) * m.h, v))
        o.tam.append(z)
        o.salidas.append(N(pre=solo, t=real[g[0]], n=len(g), vol=len(c) * m.h ** 3, vmax=float(np.percentile(np.sqrt((v ** 2).sum(1)), 95)) if len(v) else 0., roto=float((m.D > .9).sum() * m.h ** 3)))
        o.vacios.append(np.packbits(m.tipo == VACIO))
        m.reposo()
    o.vol0 = n0 * m.h ** 3
    return o


REL_E = (.5, .15, .05, .02)                                      # rigidez del relleno respecto a la roca, por tipo de falla (ABS de López Jimeno)
REL_F = (.5, .1, .05, .05)                                       # resistencia


def _fallas(m, F):
    for f in F:
        m.falla(f["n"], f["p"], f["e"], REL_E[int(f["r"])], REL_F[int(f["r"])])


def _pedidos(o, forma, dur, m):
    """Tamaño del cálculo: elementos, pasos y segundos aproximados en dos núcleos."""
    n = int(np.prod(forma))
    p = int(dur / m.dt) if m else 0
    return N(n=n, pasos=p, seg=n * p / 2.2e7)


def caso_frente(holes, relief, contorno, tiempos, exps, roca, h=.15, margen=1.5, fondo=1., atras=.6, fallas=(), alfa=1.5, factor=1., cebo_boca=False, juntas=(), previo=None, agua=0., mojado=False):
    """Frente de avance: x a la derecha, y hacia adentro (0 en el frente), z hacia arriba. tiempos: {id: s}; exps: {nombre: (kg/m³, m/s)}.

    juntas: [dict(n, s, largo)]; previo: (vertical, horizontal en x, horizontal en y) en Pa; agua: m de carga sobre el piso; mojado: taladros con agua."""
    from shapely import contains_xy
    from shapely.geometry import Polygon
    C = np.array(contorno)
    L = float((holes.uy * holes.L).max())
    a = np.array([C[:, 0].min() - margen, -atras, C[:, 1].min() - margen])
    b = np.array([C[:, 0].max() + margen, L + fondo, C[:, 1].max() + margen])
    n = np.maximum(np.round((b - a) / h).astype(int), 4)
    n[1] = max(4, int(round((L + fondo) / h)) + int(round(atras / h)))
    a[1] = -int(round(atras / h)) * h
    m = Modelo(a, n, h, roca, "aaaaaa")
    m.amortiguar(float(np.median(holes.d_mm)) / 1000)
    X, Y, Z = m.centros()
    dentro = contains_xy(Polygon(C), np.broadcast_to(X[:, 0], (n[0], n[2])), np.broadcast_to(Z[0], (n[0], n[2])))
    dentro3 = np.broadcast_to(dentro[:, None, :], m.forma)
    m.tipo[dentro3 & (np.broadcast_to(Y, m.forma) < 0)] = VACIO
    m.s_junta = [m.familia(q["n"], q["s"], q.get("largo") or 0., azar=i) for i, q in enumerate(juntas)]
    _fallas(m, fallas)
    if agua > 0:
        m.pw[...] = np.maximum(agua - Z, 0) * 9810
    if previo:
        m.esfuerzo(previo[1], previo[2], previo[0])
    for _, r in (relief if relief is not None and len(relief) else holes.iloc[:0]).iterrows():        # taladros de alivio
        p, u = np.array([r.X0, r.Y0, r.Z0], float), np.array([r.ux, r.uy, r.uz], float)
        for s in np.arange(0, r.L, h / 3):
            e = m.celda(p + u * s)
            if all(0 <= e[c] < m.forma[c] for c in range(3)):
                if r.d_mm / 1000 >= .55 * h:
                    m.tipo[e] = VACIO
                else:
                    m.D[e], m.g[e] = 1., .05
    cargas = []
    for _, r in holes.iterrows():
        p, u = np.array([r.X0, r.Y0, r.Z0], float), np.array([r.ux, r.uy, r.uz], float)
        ro, vod = exps.get(r.explosivo) or next(iter(exps.values()))
        if not r.cargas or r.id not in tiempos:
            continue
        tope, fin = min(q[0] for q in r.cargas), max(q[1] for q in r.cargas)
        for s0, s1, q in r.cargas:
            cargas.append(dict(a=p + u * s0, b=p + u * s1, d=r.d_mm / 1000, q=q, rho=ro, vod=vod, t=tiempos[r.id], cebo=p + u * (tope if cebo_boca else fin), alfa=alfa, agua=mojado,
                               taco=(p, p + u * (tope - .02)) if s0 == tope and tope > h / 2 else None, id=int(r.id)))
    m.factor = factor                                             # multiplica toda la presión de los gases: en el taladro y en las grietas
    m.proy = dentro3 & (np.broadcast_to(Y, m.forma) > 0) & (np.broadcast_to(Y, m.forma) < float((holes.uy * holes.L).median()))
    m.dentro = dentro3
    return m, cargas


def lado_talud(R, celdas):
    """Lado del elemento para simular el banco entero con cerca de `celdas` elementos."""
    p = R.p
    v = p.nt * p.S * (p.nf * p.B + 2.5 * p.B + p.H / 3) * (p.H + p.J + 3)
    return max(.2, min((v / celdas) ** (1 / 3), p.B / 5))


def caso_talud(R, roca, h=.3, franjas=1, filas=None, atras=None, bajo=3., fallas=(), alfa=1.5, factor=1., precorte=0., juntas=(), previo=None, freatico=None, mojado=False):
    """Banco de superficie: franja de `franjas` espaciamientos entre dos planos de simetría. x hacia el macizo, z hacia arriba (0 en la cresta).

    R: diseño de superficie (motor). Usa los taladros reales de la franja central, con sus cargas y sus tiempos. precorte: cuánto se abrió la grieta
    entre sus taladros (0 a 1, de `precorte`); previo: (K = σh/σv, esfuerzo horizontal adicional en Pa); freatico: profundidad del agua (m)."""
    from superficie import motor as M
    p, pf = R.p, M.perfil(R.p, R.hs)
    hs = [q for q in R.hs if filas is None or q.r < filas]
    S = p.S
    W = franjas * S
    ny = max(3, int(round(W / h)))
    h = W / ny
    med = M.medio(R.hs).y
    y0 = med - W / 2
    xl, zm = max(q.x for q in hs), max(q.z0 + q.H + p.J for q in hs)
    pc = [q for q in R.pc if filas is None and q.x < xl + 4 * p.B]
    xl2 = max([xl] + [q.x + max(0, q.hx * q.t.L) for q in pc] + [M.pared(p, R.hs).cr if p.pared and filas is None else xl])
    x0 = min(0., pf.xf if pf.libre else 0.) - (6 * h if pf.libre else p.B)
    nx, nz = int(math.ceil((xl2 + (atras or 1.5 * p.B) - x0) / h)), int(math.ceil((zm + bajo) / h))
    m = Modelo((x0, 0., -nz * h), (nx, ny, nz), h, roca, "aassal")
    m.amortiguar(p.D / 1000)
    X, Y, Z = m.centros()
    XX, ZZ = np.broadcast_to(X, m.forma), np.broadcast_to(-Z, m.forma)      # ZZ: profundidad
    m.tipo[(XX < pf.cara(ZZ)) | (ZZ < pf.top(XX))] = VACIO
    _fallas(m, [dict(f, p=np.array([f["p"][0], f["p"][1] - y0, f["p"][2]])) for f in fallas])
    m.s_junta = [m.familia(q["n"], q["s"], q.get("largo") or 0., azar=i) for i, q in enumerate(juntas)]
    if freatico is not None:
        m.pw[...] = np.maximum(ZZ - freatico, 0) * 9810
    if previo:
        v = np.maximum(ZZ, 0) * m.ro * 9.81
        m.esfuerzo(previo[0] * v + previo[1], previo[0] * v + previo[1], v)
    if pc and precorte > 0:                                      # grieta resuelta aparte, con elementos finos
        a, u, t = pc[0], np.array([pc[0].hx, -pc[0].hz]), pc[0].t.L
        dx, dz = XX - a.x, -ZZ + a.z0
        k = (np.abs(dx * u[1] - dz * u[0]) <= h * (abs(u[0]) + abs(u[1])) / 2) & (dx * u[0] + dz * u[1] <= t) & (m.tipo > 0)
        m.fr[k] = np.minimum(m.fr[k], 1 - .95 * precorte)        # sin tracción, pero cerrada transmite la compresión
    cargas = []
    m.hacia, m.factor = "banco", factor
    for q in hs if precorte >= .9 else [*hs, *pc]:                # si la grieta se abrió, su carga ya hizo su trabajo
        y, mit = q.y - y0, 1.
        if y < -1e-6 or y > W + 1e-6:
            continue
        if y < h * .75 or y > W - h * .75:                       # sobre el plano de simetría: medio taladro
            y, mit = (h / 2, .5) if y < W / 2 else (W - h / 2, .5)
        f = lambda s: np.array([q.x + q.hx * s, y, -(q.z0 + q.hz * s)])
        for i, s in enumerate(q.t.segs):
            cargas.append(dict(a=f(s.a), b=f(s.b), d=p.D / 1000 * math.sqrt(mit) if not q.pc else p.Dp / 1000 * math.sqrt(mit), q=s.q * mit, rho=s.e.rho * (1000 if s.e.rho < 20 else 1), vod=s.e.vod, t=q.ms / 1000,
                               cebo=f(q.t.segs[-1].b), alfa=alfa, agua=mojado, taco=(f(0), f(s.a - .05)) if i == 0 and s.a > h else None, id=q.id, pre=bool(q.pc)))
    m.W, m.vol_dis = W, sum(q.t.V for q in hs) / p.nt * franjas
    return m, cargas, N(pf=pf, y0=y0, hs=hs)


def franja_tajeo(D_mm, B, S, q, vod, roca, H=12., taco=1.5):
    """Tamaños por celda de un tajeo con taladros largos: una fila de taladros paralelos a la cara, con el burden entre anillos, el espaciamiento
    de fondo y la carga q en kg/m. No reproduce la abertura del abanico ni el confinamiento de las cajas. Devuelve (tamaños, factor de carga kg/m³)."""
    from superficie import diseno
    T = diseno.nuevo()
    for k, v in dict(D=D_mm, H=H, B=B, S=S, J=0., lf=0, nf=1, nt=6, ucs=roca["ucs"], sg=roca["rho"], E=roca["E"], st=roca["st"], trb=25, trf=50, T=taco, col="emu", pared=False, buf=False, pre=False, inc=0).items():
        T[k] = v
    R = diseno.calcular(T)
    rho = q / (1000 * math.pi * (D_mm / 1000) ** 2 / 4)
    for s in {id(s): s for x in R.hs for s in x.t.segs}.values():
        s.q = q
    R.p.col.rho, R.p.col.vod = rho, vod
    m, C, _ = caso_talud(R, roca, B / 16, previo=(1., 0.))
    r = volar(m, C, .02, [(1, m.W / 2)], fotos=2, vmin=2.)
    return (np.concatenate(r.tam) if any(len(z) for z in r.tam) else np.zeros(0)), sum(c["q"] * np.linalg.norm(c["b"] - c["a"]) for c in C) / (B * S * H)


# ---------------------------------------------------------------- chimeneas, piques y tajeos
def _caso(o, lo, hi, bordes, h, roca, holes, relief, tiempos, exps, vacio, proy, d, R=np.eye(3), arriba=(0., 0., 1.), recorta=None, corrida=False, fallas=(), juntas=(), previo=None,
          agua=0., piso=0., mojado=False, factor=1., cebo_boca=False, alfa=1.5):
    """Bloque en ejes propios: filas de R sobre los ejes de la labor, con origen o. arriba: la vertical en los ejes de la labor. vacio y proy: funciones (X, Y, Z locales, Xl, Yl, Zl de la labor).

    recorta: (eje local, a, b), tramo de carga que se simula. corrida: columna continua de lado a lado, para una rebanada entre dos planos de simetría.
    previo: (vertical, horizontal) en Pa. Los esfuerzos cortantes que aparecen al girar los ejes se omiten."""
    lo, hi, R, o = (np.asarray(q, float) for q in (lo, hi, R, o))
    n = np.maximum(np.round((hi - lo) / h).astype(int), 3)
    m = Modelo(lo, n, h, roca, bordes)
    m.amortiguar(float(np.median(d)))
    XL = np.broadcast_arrays(*m.centros())
    G = [o[c] + sum(R[e, c] * XL[e] for e in range(3)) for c in range(3)]
    loc = lambda p: R @ (np.asarray(p, float) - o)
    m.tipo[vacio(*XL, *G)] = VACIO
    m.s_junta = [m.familia(R @ np.asarray(q["n"], float), q["s"], q.get("largo") or 0., azar=i) for i, q in enumerate(juntas)]
    _fallas(m, [dict(f, n=R @ np.asarray(f["n"], float), p=loc(f["p"])) for f in fallas])
    ez = np.asarray(arriba, float)
    if agua > 0:
        m.pw[...] = np.maximum(agua + piso - sum(ez[c] * G[c] for c in range(3)), 0) * 9810
    if previo:
        c2 = (R @ ez) ** 2
        m.esfuerzo(*(previo[1] + (previo[0] - previo[1]) * float(c) for c in c2))
    for _, r in (relief if relief is not None and len(relief) else holes.iloc[:0]).iterrows():
        a, u, ra = loc([r.X0, r.Y0, r.Z0]), R @ np.array([r.ux, r.uy, r.uz], float), r.d_mm / 2000
        q = [XL[c] - a[c] for c in range(3)]
        s = sum(q[c] * u[c] for c in range(3))
        k = (sum((q[c] - s * u[c]) ** 2 for c in range(3)) <= max(ra, .1 * h) ** 2) & (s >= 0) & (s <= r.L)
        if 2 * ra < 1.5 * h:                                      # menor que un elemento: el que lo contiene
            k = np.zeros(m.forma, bool)
            for t in np.arange(0, r.L, h / 3):
                e = m.celda(a + u * t)
                if all(0 <= e[c] < m.forma[c] for c in range(3)):
                    k[e] = True
        if 2 * ra >= .55 * h:
            m.tipo[k] = VACIO
        else:
            m.D[k], m.g[k] = 1., .05
    C = []
    for _, r in holes.iterrows():
        if not r.cargas or r.id not in tiempos:
            continue
        a, u = loc([r.X0, r.Y0, r.Z0]), R @ np.array([r.ux, r.uy, r.uz], float)
        ro, vod = exps.get(r.explosivo) or next(iter(exps.values()))
        k = dict(d=r.d_mm / 1000, rho=ro, vod=vod, t=tiempos[r.id], alfa=alfa, agua=mojado, id=int(r.id), taco=None)
        if corrida:
            q = max(r.cargas, key=lambda q: q[1] - q[0])[2]
            s0, s1 = ((lo[2] - a[2]) / u[2], (hi[2] - a[2]) / u[2])
            C.append(dict(k, a=a + u * s0, b=a + u * s1, q=q, cebo=a + u * s1))
            continue
        tope, fin = min(q[0] for q in r.cargas), max(q[1] for q in r.cargas)
        for s0, s1, q in r.cargas:
            if recorta:
                e, x0, x1 = recorta
                w = sorted(((x0 - a[e]) / u[e], (x1 - a[e]) / u[e]))
                s0, s1 = max(s0, w[0]), min(s1, w[1])
            if s1 - s0 > 1e-3:
                C.append(dict(k, a=a + u * s0, b=a + u * s1, q=q, cebo=a + u * ((tope if cebo_boca else fin) if not recorta else (s0 if cebo_boca else s1)),
                              taco=(a, a + u * (tope - .02)) if s0 == tope and tope > h / 2 else None))
    m.factor, m.loc, m.giro, m.origen = factor, loc, R, o          # origen y giro: de los ejes del modelo a los de la labor
    m.proy = proy(*XL, *G) & (m.tipo != VACIO)
    return m, C


TRAMO = 4.                                                       # m de chimenea que se simulan cuando la carga es más larga


def caso_pozo(D, tiempos, roca, h, margen=1.5, entero=False, **kw):
    """Chimenea, pique o slot con sus taladros reales. D: diseño (holes, relief, contorno, sc, metodo, marco, avance, exps). z es el eje de la labor."""
    from shapely import contains_xy
    from shapely.geometry import Polygon
    H, C, sc, me = D["holes"], np.array(D["contorno"], float), D["sc"], D["metodo"]
    pol, sube = Polygon(C), bool(sc.get("up")) or sc.get("length") is not None      # con taladros largos, el tramo rompe hacia el nivel inferior
    z = np.array([(r.Z0 + r.uz * q[0], r.Z0 + r.uz * q[1]) for r in H.itertuples() for q in r.cargas])
    fondo = float(np.abs(z).max())
    corto = fondo > TRAMO + 1 and not entero
    L = TRAMO if corto else fondo
    av = min(float(D.get("avance") or L), L)
    a, b = C.min(0) - margen, C.max(0) + margen
    nx, ny = (int(math.ceil((b[c] - a[c]) / h)) for c in (0, 1))
    na, nb_ = int(round(.6 / h)), int(math.ceil((L + (0. if corto else 1.)) / h))
    z0 = -na * h if sube else -nb_ * h
    lo = (a[0], a[1], z0)
    hi = (a[0] + nx * h, a[1] + ny * h, z0 + (na + nb_) * h)
    dentro = lambda X, Y: contains_xy(pol, X, Y)

    def vacio(X, Y, Z, *_):
        v = dentro(X, Y) & ((Z < 0) if sube else (Z > 0))
        if me.startswith("Banqueo"):                              # la otra mitad del fondo va más baja
            v |= dentro(X, Y) & (Y < min(q[1] for q in D["fuentes"]) - 1e-6) & (Z > -av)
        elif me.startswith("Espiral"):                            # el escalón de la espiral, como una ranura detrás del radio donde empieza
            v |= dentro(X, Y) & (X > 0) & (Y < 0) & (Y > -max(2 * h, .3)) & (Z > -av)
        return v
    proy = lambda X, Y, Z, *_: dentro(X, Y) & ((Z > 0) & (Z < av) if sube else (Z < 0) & (Z > -av))
    m, Q = _caso((0, 0, 0), lo, hi, "aaaaaa", h, roca, H, D["relief"], tiempos, D["exps"], vacio, proy, H.d_mm / 1000, arriba=D["marco"].M[:, 2], recorta=(2, 0., L) if corto else None, **kw)
    X, Y, _ = m.centros()
    m.hacia = "techo" if sube else None
    m.dentro = np.broadcast_to(dentro(np.broadcast_to(X[..., 0], m.forma[:2]), np.broadcast_to(Y[..., 0], m.forma[:2]))[..., None], m.forma)
    return m, Q, N(contorno=C, L=av, sube=sube, corto=corto, tramo=L)


def _lado(vol, celdas, B, partes=5.):
    """Lado del elemento para que el bloque tenga cerca de `celdas` elementos, sin pasar de B/partes ni bajar de 8 cm."""
    return max(.08, min((vol / celdas) ** (1 / 3), B / partes))


def caso_tajeo(D, tiempos, roca, filas=2, celdas=90000, margen=1.8, partes=4., **kw):
    """Tajeo con sus taladros reales, según el método. Devuelve (modelo, cargas, N(tipo, filas usadas, ancho y alto del tajeo en ejes locales…)).

    abanico: anillos completos con la galería; cráter (VCR): cargas al fondo sobre el corte inferior, repetido a lo largo; paralelos: de largo completo si miden hasta 9 m;
    si son más largos, una rebanada a media columna entre dos planos de simetría."""
    H, sc, me = D["holes"], D["sc"], D["metodo"]
    x0, x1, y0, y1, z0, z1 = sc["box"]
    B, g = float(H.B.median()), sorted(set(H.grupo[~H.zona.str.startswith("Recorte") & (H.zona != "Zapatera")]))
    P, U = H[["X0", "Y0", "Z0"]].to_numpy(float), H[["ux", "uy", "uz"]].to_numpy(float)
    ez = D["marco"].M[:, 2]
    filas = min(filas, len(g)) if not me.startswith("VCR") else filas
    kw = dict(kw, arriba=ez, piso=z0)
    if "abanico" in me or sc.get("anillo_banco"):
        from shapely import contains_xy
        from shapely.geometry import Polygon
        H = H[H.grupo.isin(g[:filas])]
        k, B = D["marco"].corte, float(H.B.median())              # anillo inclinado: x avanza k·z
        t, pol_ = sc.get("deriva", 0.), sc.get("seccion")          # la veta se aparta de la galería t metros por metro de avance
        if pol_ is not None:
            k = sc["inclina"]
            q = np.array([y for y, _ in pol_])
            y0, y1 = min(q.min(), q.min() + t * filas * B), max(q.max(), q.max() + t * filas * B)
        xf, al = float(H.X0.max() + k * (z1 - z0)), k * (z1 - z0)
        lo, hi = np.array([-max(.8, .6 * B), y0 - margen, z0 - margen]), np.array([xf + 1.2 * B + .5, y1 + margen, z1 + margen])
        h = _lado(np.prod(hi - lo), celdas, B, partes)
        lo[0] = -math.ceil(-lo[0] / h) * h
        pol = Polygon(D["contorno"] if pol_ is None else pol_)
        gal = [Polygon(t[0]) for t in sc.get("drifts3d") or []]
        sec = lambda Y, Z, X=0.: contains_xy(pol, Y - t * (X - k * (Z - z0)), Z)
        cara = lambda Z: k * (Z - z0)

        def vacio(X, Y, Z, *_):
            v = sec(Y, Z, X) & (X < cara(Z))
            for q in gal:                                         # la galería de perforación, donde están las bocas
                v |= contains_xy(q, Y, Z)
            return v
        proy = lambda X, Y, Z, *_: sec(Y, Z, X) & (X >= cara(Z)) & (X <= cara(Z) + filas * B)
        m, C = _caso((0, 0, 0), lo, hi, "aaaaaa", h, roca, H, None, tiempos, D["exps"], vacio, proy, H.d_mm / 1000, **kw)
        return m, C, N(tipo="abanico", filas=min(filas, len(g)), y=(y0, y1), z=(z0, z1), x=(0., filas * B), B=B, ejes=("Avance (m)", "Ancho (m)", "Altura (m)"), corte=(0, .5 * B), al=al,
                       zonas=dict(cajas=1, techo=2), vol=min(filas, len(g)) * B * pol.area)
    if me.startswith("VCR"):
        q = [min(r.cargas, key=lambda c: abs(r.Z0 + r.uz * c[1] - z0)) for r in H.itertuples()]      # la pega de abajo
        H = H.assign(cargas=[[c] for c in q])
        xs = np.array(sorted(set(H.X0.round(3))))
        n = min(max(filas, 1), len(xs))
        i = (len(xs) - n) // 2
        xs, S = xs[i:i + n], float(np.median(np.diff(xs))) if len(xs) > 1 else B
        H = H[H.X0.round(3).isin(xs)]
        t = max(r.Z0 + r.uz * v for r in H.itertuples() for v in r.cargas[0][:2]) - z0
        lo, hi = np.array([xs[0] - S / 2, y0 - margen, z0 - .8]), np.array([xs[-1] + S / 2, y1 + margen, z0 + t + max(1.5, B)])
        h = _lado(np.prod(hi - lo), celdas, B, 2 * partes)
        h = (hi[0] - lo[0]) / max(3, round((hi[0] - lo[0]) / h))
        lo[2] = z0 - math.ceil(.8 / h) * h
        vacio = lambda X, Y, Z, *_: (Z < z0) & (Y > y0) & (Y < y1)
        av = float(D.get("avance") or t)
        proy = lambda X, Y, Z, *_: (Z > z0) & (Z < z0 + av) & (Y > y0) & (Y < y1)
        m, C = _caso((0, 0, 0), lo, hi, "ssaaaa", h, roca, H, None, tiempos, D["exps"], vacio, proy, H.d_mm / 1000, **kw)
        m.hacia = "techo"
        return m, C, N(tipo="crater", filas=n, y=(y0, y1), z=(z0, z0 + av), x=(lo[0], hi[0]), B=B, ejes=("Largo (m)", "Ancho (m)", "Altura (m)"), corte=(0, float(xs[n // 2])), av=av, zonas=dict(cajas=1), vol=n * S * (y1 - y0) * av)
    # ---- taladros paralelos: e1 = burden, e2 = a lo ancho, e3 = taladro
    w = U.mean(0) / np.linalg.norm(U.mean(0))
    frontal = bool(sc.get("front"))
    adv = np.array([0, 0, -1. if D["fuentes"][0][1] > (z0 + z1) / 2 else 1.]) if frontal else np.array([1., 0, 0])
    e1 = adv - (adv @ w) * w
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(w, e1)
    e2 *= np.sign(e2[1]) or 1.
    R = np.array([e1, e2, w])
    o = np.array([0., 0., z1 if adv[2] < 0 else z0]) if frontal else np.array([0., 0., float(P[:, 2].mean())])      # un punto de la cara libre, en la boca
    if np.linalg.det(R) < 0:                                       # terna derecha: el modelo es simétrico, solo cambia el dibujo
        R[1] *= -1
    T, L = (P - o) @ R.T, float(H.L.median())
    fila = H.grupo.isin(g[:filas]).to_numpy()
    s = (y1 - y0) * abs(float(e2[1]))                             # potencia medida a través del taladro
    c = (T[:, 1].min() + T[:, 1].max()) / 2
    ya, yb = c - s / 2, c + s / 2
    ult = float(T[fila, 0].max())
    sel = fila | ((T[:, 0] <= ult + .35 * B) & (H.grupo.isin(set(H.grupo) - set(g))).to_numpy())      # y los del recorte que caen en esas filas
    H = H[sel]
    B1 = ult / max(min(filas, len(g)), 1)
    lo, hi = np.array([-max(.8, .6 * B), ya - margen, 0.]), np.array([ult + max(1.2 * B, 1.), yb + margen, 0.])
    comun = dict(filas=min(filas, len(g)), y=(ya, yb), x=(0., ult), B=B, zonas=dict(cajas=1))
    if L > 9:
        partes = 10. * (celdas / 90000) ** (1 / 3)
        h = max(.06, B1 / partes)
        z = float(np.mean([(max(q, key=lambda v: v[1] - v[0])[0] + max(q, key=lambda v: v[1] - v[0])[1]) / 2 for q in H.cargas if q]))
        lo[2], hi[2] = z - 3 * h, z + 3 * h
        lo[0] = -math.ceil(-lo[0] / h) * h
        vacio = lambda X, Y, Z, *_: (X < 0) & (Y > ya) & (Y < yb)
        proy = lambda X, Y, Z, *_: (X > 0) & (X < ult) & (Y > ya) & (Y < yb)
        m, C = _caso(o, lo, hi, "aaaass", h, roca, H, None, tiempos, D["exps"], vacio, proy, H.d_mm / 1000, R=R, corrida=True, **kw)
        return m, C, N(tipo="rebanada", z=(lo[2], hi[2]), ejes=("Hacia el macizo (m)", "Ancho (m)", "A lo largo del taladro (m)"), corte=(2, z), vol=ult * s * (hi[2] - lo[2]), **comun)
    lo[2], hi[2] = -.8, L + 1.
    h = _lado(np.prod(hi - lo), celdas, B1, 1.25 * partes)
    lo[[0, 2]] = [-math.ceil(-q / h) * h for q in lo[[0, 2]]]
    e = 1. if w[2] >= 0 else -1.
    boca = float(P[:, 2].mean())

    def vacio(X, Y, Z, XG, YG, ZG):
        k = (Y > ya) & (Y < yb)
        if frontal:                                               # labor detrás de las bocas, y el hueco ya abierto encima o debajo
            return k & ((Z < 0) & (ZG > z0) & (ZG < z1) | (X < 0))
        return k & ((e * (ZG - boca) < 0) | (X < 0) & (ZG > z0) & (ZG < z1))
    if frontal:
        proy = lambda X, Y, Z, XG, YG, ZG: (Y > ya) & (Y < yb) & (X > 0) & (X < ult) & (Z > 0) & (Z < L)
    else:
        proy = lambda X, Y, Z, XG, YG, ZG: (Y > ya) & (Y < yb) & (X > 0) & (X < ult) & (ZG > z0) & (ZG < z1)
    m, C = _caso(o, lo, hi, "aaaaaa", h, roca, H, None, tiempos, D["exps"], vacio, proy, H.d_mm / 1000, R=R, **kw)
    m.hacia = "techo" if w[2] > .3 else None
    return m, C, N(tipo="completo", z=(0., L), ejes=("Hacia el macizo (m)", "Ancho (m)", "A lo largo del taladro (m)"), corte=(2, .6 * L), vol=ult * s * min(L, (z1 - z0) / max(abs(w[2]), .2) if not frontal else L), **comun)


def _alcance(k, d, h):
    """Hasta qué distancia (m) sigue agrietada al menos la cuarta parte de la roca, sin interrupción. Una grieta aislada no cuenta."""
    a, i = 0., 0
    while True:
        q = (d > i * h) & (d <= (i + 1) * h)
        if not q.any() or k[q].mean() < .25:
            return a
        i, a = i + 1, (i + 1) * h


def sobre_ancho(tipo, D, x, h, o):
    """Rotura y grietas más allá de cada caja (eje y local) dentro del tramo volado. Devuelve {lado: (rotura P90, rotura media, alcance de las grietas)}, en m."""
    X, Y, Z = (o[c] + (np.arange(tipo.shape[c]) + .5) * h for c in range(3))
    kx, kz = (X > x.x[0]) & (X < x.x[1]), (Z > x.z[0]) & (Z < x.z[1])
    T, G = (q[kx][:, :, kz] for q in (tipo == VACIO, (D > .9) | (tipo == VACIO)))
    r = {}
    for n, d in (("Lado izquierdo", x.y[0] - Y), ("Lado derecho", Y - x.y[1])):
        v = np.where(T & (d > 0)[None, :, None], d[None, :, None] + h / 2, 0).max(1)
        dd = np.broadcast_to(d[None, :, None], T.shape)
        r[n] = (float(np.percentile(v, 90)), float(v.mean()), _alcance(G, dd, h))
    return r


def sobre_pozo(tipo, D, x, h, o):
    """Lo mismo alrededor de la sección de una chimenea o un pique, y el avance: hasta dónde queda abierta más de la mitad de la sección."""
    from shapely import contains_xy, distance, points
    from shapely.geometry import Polygon
    X, Y, Z = (o[c] + (np.arange(tipo.shape[c]) + .5) * h for c in range(3))
    XX, YY = np.meshgrid(X, Y, indexing="ij")
    pol, z = Polygon(x.contorno), Z if x.sube else -Z
    di, kz = distance(pol, points(XX, YY)), (z > 0) & (z < x.L)
    T, G = (q[:, :, kz] for q in (tipo == VACIO, (D > .9) | (tipo == VACIO)))
    c = np.array(pol.centroid.coords[0])
    s = ((np.arctan2(YY - c[1], XX - c[0]) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    v = np.array([np.where(T & ((s == i) & (di > 0))[:, :, None], di[:, :, None] + h / 2, 0).max((0, 1)) for i in range(24)])
    den = contains_xy(pol, XX, YY)
    a = [(q, float((tipo[:, :, i] == VACIO)[den].mean())) for i, q in enumerate(z) if 0 < q < x.tramo + h]
    av = max([q + h / 2 for q, f in a if f > .5], default=0.)
    return N(rotura=float(np.percentile(v, 90)), media=float(v.mean()), grietas=_alcance(G, np.broadcast_to(di[:, :, None], G.shape), h), avance=av)


# ---------------------------------------------------------------- proyección empírica
def proyeccion(q, B, T, K=27., ang=80., d=None, L=None):
    """Alcance máximo (m) de Richards y Moore (2004): estallido de la cara, cráter en la boca y expulsión del taco. q en kg/m, B y T en m.
    d: diámetro (m), para el tope de Lundborg, 260·d^(2/3) con d en pulgadas; L: largo de la carga (m): si no llega a 1 m, cuenta su masa real."""
    q = q * min(1., L) if L else q
    tope = 260 * (d / .0254) ** (2 / 3) if d else math.inf
    f = lambda x: min(tope, K * K / 9.81 * (math.sqrt(q) / max(x, .1)) ** 2.6)
    return f(B), f(T), f(T) * math.sin(2 * math.radians(ang))


# ---------------------------------------------------------------- granulometría
CEBO_MEDIO = dict(p20=.912, p50=.923, p80=.891)                  # cambio medido en Kevitsa: 10 voladuras con cebo a media columna contra 27 (Chi y otros, 2024)
ACTIVAS, EN_CARA, AGRUPA = 1., 2., .5                            # fracturas que abre la voladura por cada una del testigo y por cada una vista en la cara; agrupación en zonas (gamma).
                                                                 # Revisados con 117 voladuras de 9 sitios: dejando un sitio fuera, el mejor valor sería de 3 a 4, con casi el mismo error; 2 es el prudente


def fracturas_rqd(rqd):
    """Fracturas activas por metro a partir del RQD (%): RQD = 100·e^(−0.1λ)·(1 + 0.1λ), Priest y Hudson (1976), por las que se abren."""
    a, b = 0., 200.
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if 100 * math.exp(-.1 * m) * (1 + .1 * m) > rqd else (a, m)
    return ACTIVAS * a


def fracturas_familias(F):
    """Fracturas por metro en x, y, z de familias dict(n, s). En la cara se ve cerca de la mitad de las que abre la voladura."""
    return EN_CARA * sum((np.abs(np.asarray(q["n"], float)) / np.linalg.norm(q["n"]) / q["s"] for q in F), np.zeros(3))


def fracturas_bloque(xb):
    """Fracturas por metro en cada dirección a partir del bloque natural medio visto en la cara (m)."""
    return EN_CARA * 1.45 / xb


def fracturar(tam, lam, agrupa=AGRUPA, n=6, semilla=1):
    """Corta los fragmentos de la voladura con las fracturas naturales. Desde un punto al azar de cada fragmento se mide, en tres direcciones, la
    distancia libre hasta su borde o hasta la primera fractura, que cae al azar con `lam` por metro; el tamaño es el lado del cubo equivalente
    (método de FracMan que usan Bernardini y otros, 2022). `agrupa`: forma gamma de la densidad, 0 = pareja."""
    s, g = np.repeat(np.asarray(tam, float), n), np.random.default_rng(semilla)
    t, c = np.ones(len(s)), np.maximum(g.gamma(agrupa, 1 / agrupa, len(s)), 1e-6) if agrupa else 1.
    for l in np.broadcast_to(np.asarray(lam, float), 3):
        u = g.uniform(0, 1, len(s))
        d = lambda w: np.minimum(g.exponential(1., len(s)) / np.maximum(l * c, 1e-9), w * s)
        t *= d(u) + d(1 - u)
    return np.cbrt(t)


ONDULACION = 2.5                                                 # b de Swebrec: media de las voladuras tamizadas de Bårarp, Vändle y Hengl


COLA = 2 / 3                                                     # exponente de los finos en roca fracturada: Lownds (1996), grietas radiales que caen con 1/r²; en voladuras tamizadas, 0.78


def granulometria(tam, cola=None):
    """Curva de una lista de tamaños por celda (todas pesan igual). La malla no ve los finos de la zona triturada: los agrega una curva Swebrec que
    pasa por el P20 y el P80 calculados, con la ondulación medida en voladuras reales. cola: bajo el P40, la curva
    sigue la ley de potencia x^cola. Devuelve N(x, y (sin corregir), p20, p50, p80, xmax, n, pasa)."""
    x = np.sort(np.asarray(tam, float))
    if not len(x):
        return None
    y = (np.arange(len(x)) + 1) / len(x)
    p20, p80 = (float(np.interp(p, y, x)) for p in (.2, .8))
    e = 4 ** (1 / ONDULACION)
    if p80 > 8 * p20:                                            # dos poblaciones (roca rota y bloques enteros): solo se corrige la cola fina
        L = math.log(5.) / (e - 1 / e)
        xm = p20 * math.exp(L * e)
        g = lambda z: 1 / (1 + (np.log(xm / np.clip(z, 1e-9, xm * .999999)) / L) ** ONDULACION)
        h = (lambda z: .2 * (np.maximum(z, 0) / p20) ** cola) if cola else g
        return N(x=x, y=y, p20=p20, p50=float(np.interp(.5, y, x)), p80=p80, xmax=float(x[-1]), n=len(x), pasa=lambda z: np.where(np.asarray(z) < p20, h(z), np.interp(z, x, y)))
    L = max(math.log(p80 / p20), .05) / (e - 1 / e)               # ln(xmáx/x50)
    xm = p80 * math.exp(L / e)
    f = lambda z: 1 / (1 + (np.log(xm / np.clip(z, 1e-9, xm * .999999)) / L) ** ONDULACION)
    if cola:
        x40 = xm * math.exp(-L * 1.5 ** (1 / ONDULACION))
        f0, p20 = f, x40 * .5 ** (1 / cola)
        f = lambda z: np.where(np.asarray(z) < x40, .4 * (np.maximum(z, 0) / x40) ** cola, f0(z))
    return N(x=x, y=y, p20=p20, p50=xm * math.exp(-L), p80=p80, xmax=xm, n=len(x), pasa=f)


# ---------------------------------------------------------------- pila de escombros: esferas con choques
@_jit(parallel=True)
def _rodar(n, t, dt, X, V, T, S, r, tipo, o, h, lim, techo, kn, cn, mu, ini, sig, mb, nb_, lado):
    N_, g = len(X), 9.81
    nx, ny, nz = tipo.shape
    A = np.zeros((N_, 3))
    for paso in range(n):
        t += dt
        if paso % 5 == 0:                                        # lista de vecinos por casillas
            ini[:] = -1
            for i in range(N_):
                c = 0
                for e in range(3):
                    q = int((X[i, e] - mb[e]) / lado)
                    c = c * nb_[e] + min(max(q, 0), nb_[e] - 1)
                sig[i] = ini[c]
                ini[c] = i
        for i in nb.prange(N_):
            if t < T[i]:
                continue
            ax, ay, az = 0.0, 0.0, -g
            x, y, z, vx, vy, vz = X[i, 0], X[i, 1], X[i, 2], V[i, 0], V[i, 1], V[i, 2]
            w = math.sqrt(vx * vx + vy * vy + vz * vz)
            f = 0.375 * 1.0 * 1.2 / 2700 * w / max(S[i], 0.02)      # arrastre del aire según el tamaño real del fragmento
            ax, ay, az = ax - f * vx, ay - f * vy, az - f * vz
            toca = 0
            ri = r * (0.55 + 0.45 * min(1.0, (t - T[i]) / 0.8))      # la roca se esponja de a poco, no de golpe
            bx, by, bz = min(max(int((x - mb[0]) / lado), 0), nb_[0] - 1), min(max(int((y - mb[1]) / lado), 0), nb_[1] - 1), min(max(int((z - mb[2]) / lado), 0), nb_[2] - 1)
            for ii in range(max(bx - 1, 0), min(bx + 2, nb_[0])):
                for jj in range(max(by - 1, 0), min(by + 2, nb_[1])):
                    for kk in range(max(bz - 1, 0), min(bz + 2, nb_[2])):
                        q = ini[(ii * nb_[1] + jj) * nb_[2] + kk]
                        while q >= 0:
                            if q != i and t >= T[q]:
                                dx, dy, dz = x - X[q, 0], y - X[q, 1], z - X[q, 2]
                                d2 = dx * dx + dy * dy + dz * dz
                                rr = ri + r * (0.55 + 0.45 * min(1.0, (t - T[q]) / 0.8))
                                if d2 < rr * rr and d2 > 1e-12:
                                    d = math.sqrt(d2)
                                    dx, dy, dz = dx / d, dy / d, dz / d
                                    ux, uy, uz = vx - V[q, 0], vy - V[q, 1], vz - V[q, 2]
                                    un = ux * dx + uy * dy + uz * dz
                                    fn = max(0.0, kn * min(rr - d, 0.3 * r) - cn * un)
                                    ux, uy, uz = ux - un * dx, uy - un * dy, uz - un * dz
                                    ut = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-9
                                    ft = min(mu * fn, cn * ut) / ut
                                    ax, ay, az = ax + fn * dx - ft * ux, ay + fn * dy - ft * uy, az + fn * dz - ft * uz
                                    toca = 1
                            q = sig[q]
            ci, cj, ck = int(math.floor((x - o[0]) / h)), int(math.floor((y - o[1]) / h)), int(math.floor((z - o[2]) / h))
            m = int(math.ceil(r / h))
            for ii in range(ci - m, ci + m + 1):                 # roca que queda: la malla final; fuera de ella se prolongan sus bordes
                for jj in range(cj - m, cj + m + 1):
                    for kk in range(ck - m, ck + m + 1):
                        if kk >= nz:
                            solido = techo and True
                            if solido and tipo[min(max(ii, 0), nx - 1), min(max(jj, 0), ny - 1), nz - 1] == 0:
                                solido = False
                        elif kk < 0:
                            solido = True
                        else:
                            solido = tipo[min(max(ii, 0), nx - 1), min(max(jj, 0), ny - 1), kk] != 0
                        if not solido:
                            continue
                        px, py, pz = min(max(x, o[0] + ii * h), o[0] + (ii + 1) * h), min(max(y, o[1] + jj * h), o[1] + (jj + 1) * h), min(max(z, o[2] + kk * h), o[2] + (kk + 1) * h)
                        dx, dy, dz = x - px, y - py, z - pz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 >= ri * ri:
                            continue
                        if d2 < 1e-12:                           # el centro quedó dentro: sale hacia arriba
                            dx, dy, dz, d = 0.0, 0.0, 1.0, 0.0
                        else:
                            d = math.sqrt(d2)
                            dx, dy, dz = dx / d, dy / d, dz / d
                        un = vx * dx + vy * dy + vz * dz
                        fn = max(0.0, kn * min(ri - d, 0.3 * r) - cn * un) * 0.5
                        ux, uy, uz = vx - un * dx, vy - un * dy, vz - un * dz
                        ut = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-9
                        ft = min(mu * fn, cn * ut) / ut
                        ax, ay, az = ax + fn * dx - ft * ux, ay + fn * dy - ft * uy, az + fn * dz - ft * uz
                        toca = 1
            for e in range(3):                                   # planos de simetría de la franja
                if x != x:
                    break
                q = X[i, e]
                if q - r < lim[e, 0]:
                    if e == 0:
                        ax += kn * (lim[e, 0] - q + r)
                    elif e == 1:
                        ay += kn * (lim[e, 0] - q + r)
                if q + r > lim[e, 1]:
                    if e == 0:
                        ax -= kn * (q + r - lim[e, 1])
                    elif e == 1:
                        ay -= kn * (q + r - lim[e, 1])
            if toca:                                             # los fragmentos son angulosos: no ruedan como bolas
                ax, ay, az = ax - 3 * vx, ay - 3 * vy, az
            A[i, 0], A[i, 1], A[i, 2] = ax, ay, az
        for i in nb.prange(N_):
            if t < T[i]:
                continue
            for e in range(3):
                V[i, e] += A[i, e] * dt
                V[i, e] = min(max(V[i, e], -150.0), 150.0)
                X[i, e] += V[i, e] * dt
    return t


def pila(s, tipo, techo=False, simetria=None, cuadros=36, maximo=3000, extra=3., pausa=.4, esponja=1.35, avance=None):
    """Mueve la roca desprendida con gravedad, aire, choques entre fragmentos y contra la roca que queda. s: resultado de `volar`.

    Cada partícula representa el volumen de una celda (o de varias si hay demasiadas) con su esponjamiento. Las esperas entre salidas de más
    de `pausa` s se acortan. Devuelve N(X, S, k, cuadros, tiempos, r)."""
    P, V, S, K, T = [], [], [], [], []
    t = 0.
    for i, ((k, p, v), z, sa) in enumerate(zip(s.vuelo, s.tam, s.salidas)):
        t += min(pausa, sa.t - s.salidas[i - 1].t) if i else 0.
        if len(p):
            P.append(p)
            V.append(v)
            S.append(z)
            K.append(np.full(len(p), k))
            T.append(np.full(len(p), t))
    if not P:
        return None
    P, V, S, K, T = (np.concatenate(q).astype(float) for q in (P, V, S, K, T))
    g, H = np.random.default_rng(5), s.h * max(1., (len(P) / maximo) ** (1 / 3))
    q = np.unique(np.c_[K, np.floor((P - P.min(0)) / H + 1e-6)].astype(int), axis=0, return_inverse=True)[1].ravel()      # agrupa celdas vecinas
    c = np.bincount(q).astype(float)
    P, V = (np.stack([np.bincount(q, A[:, e]) / c for e in range(3)], 1) for A in (P, V))
    S, K, T = (np.bincount(q, A) / c for A in (S, K, T))
    f = float(c.mean())
    r = float(np.cbrt(.6 * esponja * f * s.h ** 3 / (4 / 3 * math.pi)))    # empaque de 0.6 entre esferas
    X, V = P + g.uniform(-.1, .1, P.shape) * s.h, V.copy()
    tc = max(.004, min(.02, .35 * r / 12))                       # duración de un choque
    dt = tc / 18
    kn = .5 * (math.pi / tc) ** 2
    cn = 2 * .45 * math.sqrt(.5 * kn)                            # choque poco elástico
    lim = np.array([[-1e9, 1e9]] * 3)
    if simetria is not None:
        lim[1] = simetria
    lado = 2.3 * r
    mb, Mb = X.min(0) - 40, X.max(0) + 10
    if simetria is not None:
        mb[1], Mb[1] = lim[1]
    nbx = np.minimum(np.ceil((Mb - mb) / lado).astype(np.int64) + 1, 400)
    ini, sig = np.full(int(nbx.prod()), -1, np.int64), np.full(len(X), -1, np.int64)
    fin, t, C, ts = float(T.max()) + extra, 0., [X.copy()], [0.]
    n = max(1, int(fin / cuadros / dt))
    for q in range(cuadros):
        with CANDADO:
            t = _rodar(n, t, dt, X, V, T, S, r, tipo, s.o, s.h, lim, techo, kn, cn, .7, ini, sig, mb, nbx, lado)
        C.append(X.copy())
        ts.append(t)
        if avance:
            avance((q + 1) / cuadros)
    return N(X=X, X0=P, S=S, k=K, C=C, t=ts, r=r, f=f, v=np.sqrt((V ** 2).sum(1)), vol=f * s.h ** 3)


# ---------------------------------------------------------------- precorte: modelo fino entre dos taladros
def tope_formula(S_max, sn):
    """Hasta cuánto se acepta pasar la fórmula de Hustrulid: nada sin esfuerzo y 1.6 veces desde 15 MPa, donde la fórmula se queda corta
    (0.49 m contra 0.8 m reales en Chambishi, con aire y 45 MPa)."""
    return S_max * (1 + .6 * min(1., sn / 15e6))


def espaciamiento(casos, sn):
    """Espaciamiento máximo del precorte (m) a partir de varias corridas de `precorte`. La simulación pasa de largo cerca de 20 % en los tajeos de
    Chambishi (Huo y otros, 2025): se toma 0.8 del mayor que une, sin pasar el tope de la fórmula."""
    return min(.8 * max((c.S for c in casos if c.une), default=0.), tope_formula(casos[0].S_max, sn))


def precorte(d, q, rho_e, vod, S, roca, sn=0., sp=0., agua=False, celdas=36, dur=None, vg=300.):
    """¿Se une la grieta entre dos taladros de precorte? Rebanada entre dos planos de simetría, con el taladro resuelto en la malla.

    d: diámetro (m); q: carga media (kg/m); S: espaciamiento (m); sn y sp: esfuerzo perpendicular y paralelo a la línea (Pa).
    Devuelve N(une, abierta (fracción de la línea), dano (m hacia la pared), P (presión inicial), S_max (fórmula), D)."""
    h = min(S / celdas, d / 3.)
    ny = int(round(S / h))
    h = S / ny
    X = max(.8 * S, 8 * d)
    nx = 2 * int(round(X / h)) + 1
    m = Modelo((-nx * h / 2, 0., 0.), (nx, ny, 3), h, roca, "aassss")
    m.amortiguar(d)
    A = math.pi * d * d / 4
    razon = min(1., q / rho_e / A)
    P, z = carga_en_agua(rho_e, vod, razon) if agua else (presion_taladro(rho_e, vod, razon), razon)
    x, y, _ = m.centros()
    x, y = np.broadcast_to(x, m.forma), np.broadcast_to(y, m.forma)
    if sn or sp:
        m.esfuerzo(sn, sp, (sn + sp) / 2)
    m.r0, m.p0 = rho_e, rho_e * vod ** 2 / 8
    rk = m.r0 * min(1., PK / m.p0) ** (1 / G1)
    den = m.r0 * (P / m.p0) ** (1 / G1) if P > PK else rk * (P / PK) ** (1 / G2)
    for y0 in (0., S):
        k = np.hypot(x, y - y0) <= d / 2 + h * .1
        n = int(k.sum())
        c = np.argwhere(k)
        v = A / 2 * razon / z * 3 * h / n                        # medio taladro en cada plano, repartido en sus celdas
        m.w[k], m.phi[k] = 1., v
        m.cel = np.r_[m.cel, c.astype(np.int64)]
        m.ch = np.r_[m.ch, np.tile((v, den * v, 0., 1., d / vod + 2 * h / m.cp), (n, 1))]
    m.masas()
    if m.previo:
        m.relajar()
    m.vg = vg
    m.correr(dur or (3 * S / m.cp + S / 300.))
    from scipy.ndimage import label
    rota = (m.D > .9) | (m.tipo == HUECO)
    L, _ = label(rota, np.ones((3, 3, 3)))
    a, b = set(np.unique(L[:, 0])) - {0}, set(np.unique(L[:, -1])) - {0}
    k = nx // 2
    cerca = rota[k - 3:k + 4].any(0).mean(1)                     # fracción de cada franja cortada cerca de la línea
    lejos = np.where(rota.any(2), np.abs(x[:, :, 0]), 0).max(0)
    T = roca["st"] * 1e6
    return N(une=bool(a & b), abierta=float(cerca.mean()), dano=float(np.percentile(lejos, 75)), P=P, S_max=d * (P + T) / (T + sn), D=m.D[:, :, 1].copy(), h=h, S=S, razon=razon)
