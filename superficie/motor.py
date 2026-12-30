"""Motor de cálculo de la voladura de superficie: funciones puras, sin interfaz.

MPV = López Jimeno et al., Manual de Perforación y Voladura de Rocas, IGME, 1987.
Ejes locales: x hacia el macizo desde la cresta, y a lo largo del frente, z hacia abajo.
"""
import math
import numpy as np


class N(dict):
    """Diccionario con acceso por punto. Una clave que no existe devuelve None."""
    def __getattr__(self, k):
        return self.get(k)

    def __setattr__(self, k, v):
        self[k] = v

    def con(self, **kw):
        return N(self, **kw)


# Valores típicos; la VOD y la densidad se reemplazan por los de la ficha técnica
EXP = {
    "anfo": N(n="ANFO", rho=.82, en=3.80, rws=100, vod=4000, agua=0),
    "ha37": N(n="Heavy ANFO 30/70", rho=1.10, en=3.72, rws=98, vod=4500, agua=0),
    "ha55": N(n="Heavy ANFO 50/50", rho=1.25, en=3.50, rws=92, vod=4800, agua=1),
    "ha73": N(n="Heavy ANFO 70/30", rho=1.22, en=3.35, rws=88, vod=5000, agua=2),
    "emu": N(n="Emulsión a granel", rho=1.15, en=3.05, rws=80, vod=5200, agua=2),
    "emuc": N(n="Emulsión encartuchada", rho=1.15, en=3.20, rws=85, vod=5000, agua=2),
}

rad, deg = math.radians, math.degrees


def r(v, d=1):
    """Redondeo aritmético (0,5 sube)."""
    return math.floor(v * 10 ** d + .5) / 10 ** d


def r2(v):
    return r(v, 2)


def cosd(g):
    return math.cos(rad(g))


def ql(rho, D):
    """Carga lineal en kg/m, con D en mm."""
    return rho * 1000 * math.pi * (D / 1000) ** 2 / 4


def clase(ucs):
    return 0 if ucs < 70 else 1 if ucs < 120 else 2 if ucs <= 180 else 3


# ---------------------------------------------------------------- burden, espaciamiento, taco y pasadura
def mallas(p):
    """MPV cap. 20 y su apéndice."""
    D, inch, k, e = p.D / 1000, p.D / 25.4, clase(p.ucs), p.col
    k3 = 0 if p.ucs < 70 else 1 if p.ucs <= 180 else 2
    o = {}
    if p.D <= 172:
        o["manual"] = N(B=[39, 37, 35, 33][k] * D, S=[51, 47, 43, 38][k] * D, T=[35, 34, 32, 30][k] * D,
                        J=[10, 11, 12, 12][k] * D, lf=[30, 35, 40, 46][k] * D)
    else:
        t = [[28, 33], [23, 27], [21, 24]] if e.rho < 1 else [[38, 45], [32, 37], [30, 34]]
        o["manual"] = N(B=t[k3][0] * D, S=t[k3][1] * D, T=[40, 32, 25][k3] * D,
                        J=(8 if p.D <= 251 else 6) * D, lf=(12 if k3 == 2 else 8) * D)

    def kS(B):                                                    # Konya, fila secuenciada
        return (p.H + 7 * B) / 8 if p.H < 4 * B else 1.4 * B

    c3 = min(k, 2)
    B = ([30, 25, 20] if e.rho < 1 else [35, 30, 25] if e.rho < 1.25 else [40, 35, 30])[c3] * D
    o["ash"] = N(B=B, S=1.25 * B, T=.85 * B, J=.3 * B)
    cc, Bm, f = .45, 0, .85 if p.inc >= 26 else .9 if p.inc >= 18 else 1
    for _ in range(30):
        Bm = p.D / 33 * math.sqrt(e.rho * e.rws / 100 / (cc * f * 1.25))
        cc = .07 / Bm + .4 if Bm < 1.4 else .45                   # el libro imprime 0,75; no empalma en B = 1,4 m
    B = max(.3, Bm - p.W)
    o["lang"] = N(B=B, S=1.25 * B, T=B, J=.3 * B)
    B = 3.15 * inch * (e.rho / p.sg) ** .33 * .3048
    o["konya"] = N(B=B, S=kS(B), T=B, J=.3 * B)
    B = (2 * e.rho / p.sg + 1.5) * inch * .3048
    o["kw"] = N(B=B, S=kS(B), T=.7 * B, J=.3 * B)
    fr = (2.7 * 3500 / (p.sg * p.vp)) ** .33
    fe = (e.rho * e.vod ** 2 / (1.3 * 3660 ** 2)) ** .33
    B = .76 * inch * fr * fe * (1 if p.D > 165 else .9)
    o["lj"] = N(B=B, S=1.25 * B, T=.8 * B, J=.3 * B)
    for m in o.values():
        for y in ("B", "S", "T", "J"):
            m[y] = r(m[y], 1)
    o["manual"].lf = r(o["manual"].lf, 1)
    return o


# ---------------------------------------------------------------- taladro y carga
def taladro(p):
    b = rad(p.inc)
    L = p.H / math.cos(b) + (1 - p.inc / 100) * p.J
    segs, ti = [], p.tint or 0
    lf = max(0, min(p.lf if p.fon else 0, L - p.T))
    qf = ql(p.fon.rho, p.D) if p.fon else 0
    qc = ql(p.col.rho, p.D) * (1 if p.fcol is None else p.fcol)
    lc = max(0, L - p.T - lf - (ti if lf else 0)) if qc > 0 else 0
    # la cámara de aire ocupa parte de la columna (tope 60 %), nunca de la carga de fondo
    ad = min(p.ad, .6 * lc) if p.adp and (p.ad or 0) > 0 and lc > 0 else 0
    sub, aire, cargas = ad if p.adp == "fon" else 0, None, 1
    if lc > 0:
        c, T, b2 = dict(q=qc, e=p.col, k="c"), p.T, p.T + lc
        if not ad:
            segs.append(N(a=T, b=b2, **c))
        elif p.adp == "sup":
            aire = N(a=T, b=T + ad)
            segs.append(N(a=T + ad, b=b2, **c))
        elif p.adp == "fon":
            aire = N(a=L - ad, b=L)
            segs.append(N(a=T, b=b2 - ad, **c))
        else:
            s = max(T + .15 * lc, min((T + L) / 2 - ad / 2, b2 - ad))
            aire = N(a=s, b=s + ad)
            segs.append(N(a=T, b=s, **c))
            if b2 - s - ad > .01:
                segs.append(N(a=s + ad, b=b2, **c))
            cargas = 2
    if lf > 0:
        segs.append(N(a=L - lf - sub, b=L - sub, q=qf, e=p.fon, k="f"))
    Qf, Qc = qf * lf, qc * (lc - ad)
    Q = Qf + Qc
    V = p.Vabs or p.B * (p.Vw or p.S) * p.H / math.cos(b)
    MJ = Qf * (p.fon.en if p.fon else 0) + Qc * p.col.en
    rws = (Qf * (p.fon.rws if p.fon else 0) + Qc * p.col.rws) / Q if Q else 100
    return N(L=L, lf=lf, lc=lc - ad, l=lf + lc - ad, aire=aire, cargas=cargas, ad=ad, qf=qf, qc=qc, Qf=Qf, Qc=Qc,
             Q=Q, V=V, MJ=MJ, rws=rws, segs=segs, CE=Q / V, fc=Q / V / p.sg, fe=MJ / V / p.sg, ra=V / L)


# ---------------------------------------------------------------- volabilidad y fragmentación
def lilly(p):
    """Índice de volabilidad, MPV tabla 18.4."""
    return .5 * (p.rmd + p.jps + p.jpo + max(0, 25 * p.sg - 50) + p.hd)


def dureza(p):
    """Factor de dureza de Cunningham (1987) para el factor de roca A: E/3 con E menor de 50 GPa y UCS/5 desde ahí. Es el mismo de la malla subterránea."""
    return p.E / 3 if p.E < 50 else p.ucs / 5


COLA = 2 / 3                                                     # finos: bajo el P40, P = 0.4·(x/x40)^(2/3) (Lownds, 1996)


def con_finos(pasa, xr, pr=.4):
    """Curva `pasa` con la ley de potencia de Lownds bajo el tamaño xr, donde pasa pr."""
    return lambda z: np.where(np.asarray(z) < xr, pr * (np.maximum(z, 0) / xr) ** COLA, pasa(z))


def tamano(pasa, pr, a=1e-3, b=1e4):
    """Tamaño en que pasa la fracción pr, por bisección en logaritmos."""
    for _ in range(60):
        m = math.sqrt(a * b)
        a, b = (m, b) if float(pasa(m)) < pr else (a, m)
    return b


def curva_filas(p, hs):
    """Rampa: Kuz-Ram con finos de cada fila, con su propia malla y altura, mezclados por volumen. Devuelve la curva y el P80 de cada fila."""
    q = []
    for i in sorted({h.r for h in hs}):
        h = next(z for z in hs if z.r == i)
        v = h.B * h.S * h.H
        if h.t.Q > 0 and v > 0:
            q.append((kuzram(p.con(B=h.B, S=h.S, H=h.H), h.t.con(CE=h.t.Q / v)), v * sum(z.r == i for z in hs)))
    if not q:
        return None
    V = sum(v for _, v in q)
    c = {n: (lambda z, n=n: sum(v * k[n](z) for k, v in q) / V) for n in ("pasa", "pasa0")}
    return N(**c, p20=tamano(c["pasa"], .2), x50=tamano(c["pasa"], .5), p80=tamano(c["pasa"], .8), filas=[k.p80 for k, _ in q], fuera=sum(k.n <= .4 for k, _ in q))


def curva_escollera(ucs, sg):
    """Reparto de la tabla 20.10 (López Jimeno) como curva, con el lado del cubo del mismo peso. Los finos (menos de 50 kg) siguen la ley de Lownds."""
    a, b, c, d = (50, 25, 15, 10) if ucs >= 100 else (30, 20, 25, 25)
    x = [100 * (m / sg) ** (1 / 3) for m in (.05, .2, 1., 3., 10.)]     # cm; entre 200 kg y 1 t la tabla no da nada
    y = [d / 100, (c + d) / 100, (c + d) / 100, (b + c + d) / 100, 1.]
    pasa0 = lambda z: np.interp(np.log(np.maximum(z, 1e-9)), np.log(x), y, left=0.)
    pasa = lambda z: np.where(np.asarray(z) < x[0], y[0] * (np.maximum(z, 0) / x[0]) ** COLA, pasa0(z))
    return N(pasa=pasa, pasa0=pasa0, x50kg=x[0], p20=tamano(pasa, .2), x50=tamano(pasa, .5), p80=tamano(pasa, .8))


def kuzram(p, t):
    """MPV 32-4.3. Se usa 14·B/D: el libro imprime 14·D/B."""
    A = .12 * lilly(p if p.hf is False else p.con(hd=dureza(p))) * (p.fA or 1)
    x50 = A * t.CE ** -.8 * t.Q ** (1 / 6) * (115 / t.rws) ** (19 / 30)
    n = ((2.2 - 14 * p.B / p.D) * math.sqrt((1 + p.S / p.B) / 2) * (1 - p.W / p.B)
         * (abs(t.lf - t.lc) / t.l + .1) ** .1 * t.l / p.H)
    n = max(.4, n * 1.1 if p.tres else n)
    xc = x50 / .693 ** (1 / n)
    base = lambda x: 1 - np.exp(-((np.maximum(x, 0) / xc) ** n))
    q = lambda f: xc * (-math.log(1 - f)) ** (1 / n)
    return N(A=A, x50=x50, n=n, xc=xc, p80=q(.8), p20=q(.4) * .5 ** (1 / COLA), pasa=con_finos(base, q(.4)), pasa0=base)


# xP-frag: Ouchterlony y Sanchidrián (2019), ec. 85. Los parámetros se leyeron de sus figuras 15 y 16 (curvas suavizadas); κ sigue su ecuación 80.
_XP = np.array([(5, .11, 4.93, 3.60, .25, .91, .778, .0364, .0278), (10, .25, 2.50, 1.83, .54, .935, .773, .0371, .0298), (15, .43, 1.75, 1.25, .68, .90, .769, .0376, .0311),
                (20, .62, 1.38, .95, .77, .86, .766, .0378, .0320), (30, 1.04, 1.03, .65, .91, .79, .760, .0377, .0330), (40, 1.50, .87, .50, 1.00, .77, .753, .0375, .0337),
                (50, 2.00, .77, .41, 1.08, .81, .746, .0375, .0345), (60, 2.52, .71, .35, 1.13, .88, .739, .0375, .0357), (70, 3.08, .66, .31, 1.16, .96, .733, .0372, .0370),
                (80, 3.65, .625, .275, 1.185, 1.07, .727, .0357, .0376), (90, 4.25, .585, .25, 1.20, 1.25, .719, .0312, .0368), (100, 4.87, .53, .23, 1.21, 1.60, .712, .0190, .0345)])


def xpfrag(B, S, H, inc, q, en, ucs, E, vp, dt, sj=None, jo=1.):
    """Tamaños xP (m) de un banco. q en kg/m³, en en MJ/kg, ucs en MPa, E en GPa, vp en m/s, dt: retardo entre taladros (ms), sj: separación de juntas (m),
    jo: orientación de Lilly (0.25 a 1). sj se compara con el burden (Sanchidrián y Ouchterlony, 2017)."""
    P, k, as_, ao, h, la, d1, d2, d3 = _XP.T
    Lc = math.sqrt(H * S)
    ka = .161 + .363 * np.maximum(100 / P - 1, 0) ** (1 / 2.74)
    pt = vp * dt / 1000 / S
    ft = d1 + (1 - d1 - d2 * pt) * np.exp(-d3 * pt)
    jf = np.minimum(sj / B if sj else 9e9, as_) + ao * jo
    x = Lc * k * jf * (B / Lc / math.cos(math.radians(inc))) ** h * ((ucs * 1e6) ** 2 / (2 * E * 1e9) / (q * en * 1e6 * Lc ** la)) ** ka * ft
    x = np.maximum.accumulate(x)
    f = lambda p: float(np.exp(np.interp(p, P, np.log(x))))
    base = lambda z: np.interp(np.log(np.maximum(z, 1e-9)), np.log(x), P / 100, left=0., right=1.)
    return N(P=P, x=x, p20=f(20), x50=f(50), p80=f(80), pasa=con_finos(base, x[0], .05))       # se ajustó hasta el P5: solo debajo sigue la ley de Lownds


def hudaverdi(B, S, H, D, T, q, xb, E):
    """P50 (m) de Hudaverdi, Kuzu y Fisne (2012), ec. 7: 62 voladuras con ANFO en seis minas de roca de módulo bajo. D en m, q en kg/m³ de ANFO, xb: bloque
    natural medio (m), E en GPa. Devuelve (P50, lista de datos fuera del rango con que se ajustó)."""
    x = .6 * (S / B) ** .547 * (H / B) ** .535 * (B / D) ** .427 * (T / B) ** -.101 * q ** -.115 * xb ** .434 * E ** -1.202
    v = (("S/B", S / B, 1., 1.75), ("H/B", H / B, 1.67, 6.82), ("B/D", B / D, 17.9, 39.5), ("taco/B", T / B, .5, 1.75), ("carga", q, .26, 1.26), ("bloque", xb, .02, 2.35), ("E", E, 9.5, 32.))
    return x, [n for n, a, lo, hi in v if not lo * .98 <= a <= hi * 1.02]


def retardo(hs):
    """Retardo típico (ms) entre taladros vecinos de una fila."""
    d = [abs(b.ms - a.ms) for f in {h.r for h in hs} for v in [sorted((h for h in hs if h.r == f), key=lambda h: h.y)] for a, b in zip(v, v[1:]) if b.ms != a.ms]
    return float(np.median(d)) if d else 0.


def carga_konya(S, E):
    """Carga lineal mínima del precorte (kg/m) para separación S (m) y módulo E (GPa): Konya y Konya (2020), ecuaciones 4 a 6. Vale desde 0.6 m."""
    P = 2.8e7 * (S / .3048 / (40579 / E) ** .625) ** 2
    return (P + 1372) / 26.4 * 6.479891e-5 / .3048


def para_p80(p, obj):
    """Mayor burden que cumple el P80 objetivo, con S/B, taco y pasadura fijos."""
    s, D = p.S / p.B, p.D / 1000
    B = 40 * D
    while B >= 18 * D:
        q = p.con(B=B, S=s * B)
        t = taladro(q)
        if t.Q > 0 and kuzram(q, t).p80 <= obj:
            return N(B=math.floor(B * 10) / 10, S=math.floor(s * B * 10) / 10)
        B -= .02
    return None


# ---------------------------------------------------------------- malla en planta, buffer y precorte
def inc_fila(p, f, buf=False):
    """Inclinación de una fila desde la vertical. Vacío = la general."""
    v = p.incB if buf else (p.incs or [])[f] if f < len(p.incs or []) else None
    return p.inc if v is None or v == "" else float(v)


def cot_cara(p):
    """Cotangente de la cara libre. Sin dato, la cara es paralela al taladro."""
    return 1 / math.tan(rad(p.cara)) if (p.cara or 0) > 0 else math.tan(rad(inc_fila(p, 0)))


def burden_fila1(p):
    b = rad(inc_fila(p, 0))
    x = p.b1 if (p.b1 or 0) > 0 else p.B / math.cos(b)
    return N(cresta=x * math.cos(b), pie=(x + p.H * (cot_cara(p) - math.tan(b))) * math.cos(b))


def amortiguada(p, t):
    """Fila buffer, MPV 25-5.6: malla 0,5-0,8, mitad de consumo específico y sin pasadura."""
    L = p.H / cosd(p.inc)
    if p.agua in ("est", "flu") and p.col.agua < 1 and p.fon and p.fon.agua:      # carga corta al fondo: toda queda en el agua
        p = p.con(col=p.fon)
    V = p.Vb or (p.bfB or .65) * p.B * (p.bfS or .65) * p.S * L
    qc = ql(p.col.rho, p.D)
    ce = (t.Q + t.ad * t.qc) / t.V if p.adp and t.ad else t.CE
    Q = min((p.bfQ or .5) * ce * V, qc * max(0, L - p.T))
    l = Q / qc
    aire = N(a=p.T, b=L - l) if p.bufA and L - l - p.T > .3 else None
    return N(L=L, lf=0, lc=l, l=l, aire=aire, cargas=1, qc=qc, qf=0, Qf=0, Qc=Q, Q=Q, V=V, MJ=Q * p.col.en,
             rws=p.col.rws, segs=[N(a=L - l, b=L, q=qc, e=p.col, k="c")], CE=Q / V)


def malla(p):
    """Lista de taladros. El burden de diseño se fija al nivel del piso."""
    out, t = [], taladro(p)

    def pon(f, c, **o):
        h = N(dict(hz=cosd(p.inc), sb=math.sin(rad(p.inc)), id=f"F{f + 1}-{c + 1:02d}", i=len(out), r=f, c=c, dir=1,
                   z0=0, H=p.H, B=p.B, ring=f, inc=p.inc), **o)
        h.yn, h.hx = h.y, -h.sb * h.dir
        out.append(h)

    tr = {}
    if p.filas is not None:
        for f, a in enumerate(p.filas):
            u, ring = taladro(N(p, **a)), a.get("ring", f)
            for c in range(a.nt):
                pon(f, c, x=a.x, y=c * a.S + (a.S / 2 if p.tres and ring % 2 else 0), S=a.S, B=a.B, H=a.H,
                    z0=a.z0 or 0, dir=a.dir or 1, ring=ring, t=u)
    else:
        pie = x0 = g0 = 0
        for f in range(p.nf):
            buf = bool(p.pared) and p.buf is not False and p.nf > 1 and f == p.nf - 1
            inc = inc_fila(p, f, buf)
            g, bp = math.tan(rad(inc)), ((p.bfB or .65) if buf else 1) * p.B / cosd(inc)
            x = (p.b1 if (p.b1 or 0) > 0 else bp) if f == 0 else pie + bp + p.H * g
            pie, gs, x0 = x - p.H * g, x - x0 if f else 0, x
            S = (p.bfS or .65) * p.S if buf else p.S
            off = p.S / 2 if p.tres and not buf and f % 2 else 0
            m = math.floor((p.nt - 1) * p.S / S + .5) + 1 if buf else p.nt
            dif = f > 0 and abs(g - g0) > 1e-9
            g0 = g
            Vr = S * p.H * max(.1, bp + gs) / 2 if dif else 0     # burden distinto arriba y abajo
            if buf:
                tr["b"] = amortiguada(p.con(inc=inc, Vb=Vr), t)
            elif dif or inc != p.inc:
                tr[f] = taladro(p.con(inc=inc, **(dict(Vabs=Vr) if dif else {})))
            for c in range(m):
                y = [0, .8, 1.8, 2.6][c] * S if p.zan and p.nt == 4 else c * S + off
                pon(f, c, x=x, y=y, buf=buf, S=S, inc=inc, hz=cosd(inc), sb=math.sin(rad(inc)), gp=bp, gs=gs)
    t1 = tr.get(0, t)
    if p.filas is None and not p.zan and not p.sinCara and ((p.cara or 0) > 0 or (p.b1 or 0) > 0):
        # la fila 1 arranca también la cuña que deja el ángulo de la cara
        V = p.S * p.H * max(.1, out[0].x + p.H * (cot_cara(p) - math.tan(rad(inc_fila(p, 0)))) / 2)
        t1 = t1.con(V=V, CE=t1.Q / V, fc=t1.Q / V / p.sg, fe=t1.MJ / V / p.sg, ra=V / t1.L)
    for h in out:
        h.t = h.t or (tr["b"] if h.buf else t1 if h.r == 0 else tr.get(h.r, t))
        h.fa = []
        if p.F:
            cruces(p, h)
    return out


def ang_precorte(p):
    """Desde la horizontal: 90 vertical, 0 horizontal al nivel del piso. Vacío = el del talud."""
    return p.ang if p.angPre is None or p.angPre == "" else p.angPre


def pared(p, hs):
    xb = max(h.x + p.H * h.hx / h.hz for h in hs)
    ta = math.tan(rad(p.ang))
    cr = xb + (p.dbp or .4) * p.B + p.H / ta
    return N(cr=cr, ta=ta, x=lambda z: cr - z / ta)


def contorno(p, hs):
    """Precorte como taladros reales. MPV 25-5.5: S = 8 a 12 D y ql = 8,5e-5·D²."""
    if not p.pared or not p.pre:
        return []
    w, ga = pared(p, hs), ang_precorte(p)
    g, xt = rad(ga), w.x(p.H)
    pf = None if ga else perfil(p, hs)
    a = N(S=(p.sPre or 10) * p.Dp / 1000, ql=8.5e-5 * p.Dp ** 2, T=10 * p.Dp / 1000)
    Lt = p.H / math.sin(g) if ga else xt - pf.xf
    L = min(p.lpre, Lt) if (p.lpre or 0) > 0 else Lt
    an = (p.nt - 1) * p.S
    n = max(2, math.floor(an / a.S + .5) + 1)
    T = min(a.T, .4 * L)
    Q, f = a.ql * (L - T), max(h.r for h in hs) + 1
    # ADP (Fig. 25.27): la misma carga por taladro, al fondo, y aire hasta el taco
    e = p.col if p.adPre else EXP["emuc"]
    qa = ql(e.rho, p.Dp)
    l, q = (min(L - T, Q / qa), qa) if p.adPre else (L - T, a.ql)
    t = N(L=L, T=T, l=l, lc=l, lf=0, qc=q, qf=0, Qc=Q, Qf=0, Q=Q, V=0, MJ=Q * e.en, cargas=1,
          segs=[N(a=L - l, b=L, q=q, e=e, k="c" if p.adPre else "p")], aire=N(a=T, b=L - l) if p.adPre else None)
    out = []
    for c in range(n):
        h = N(id=f"P-{c + 1:02d}", i=len(hs) + c, r=f, c=c, pc=True, x=xt + p.H / math.tan(g) if ga else pf.xf,
              y=an * c / (n - 1), z0=0 if ga else pf.zf, dir=1, hx=-math.cos(g) if ga else 1, hz=math.sin(g), H=p.H,
              B=p.B, S=an / (n - 1), t=t, fa=[])
        h.yn = h.y
        if p.F:
            cruces(p.con(corta=False, mover=False), h)
        out.append(h)
    return out


# ---------------------------------------------------------------- secuencia
def tiempos(hs, p, pc=()):
    """Asigna h.ms y devuelve la carga máxima en cualquier ventana de 8 ms."""
    for h in hs:
        S = h.S if p.filas is not None else p.S
        md = (p.filas[h.r].nt - 1) * h.S / 2 if p.filas is not None else 1.3 * p.S if p.zan and p.nt == 4 else (p.nt - 1) * p.S / 2
        k = 0 if p.sal == "fila" else abs(h.yn - md) / S if p.sal == "v" else h.yn / S
        h.ms = r(k * p.trb + h.ring * p.trf, 1)
    ade = mp = 0
    if pc:
        g = int(p.gp) if (p.gp or 0) > 0 else len(pc)
        for h in pc:
            h.ms = h.c // g * 17
            ade = max(ade, h.ms)
        ade += 110 if p.adel is None else p.adel
        for h in hs:
            h.ms = r(h.ms + ade, 1)
        mp = min(g, len(pc)) * pc[0].t.Q
    o = sorted([*hs, *pc], key=lambda h: h.ms)
    j = s = mx = nm = 0
    for i, h in enumerate(o):
        s += h.t.Q
        while h.ms - o[j].ms >= 8:
            s -= o[j].t.Q
            j += 1
        if s > mx + 1e-6:
            mx, nm = s, i - j + 1
    return N(mic=mx, n=nm, mp=mp, ade=ade, fin=o[-1].ms if o else 0)


# ---------------------------------------------------------------- vibraciones y proyecciones
def ppv(D, W, K, n):
    return K * (D / math.sqrt(W)) ** -n


def wmax(D, v, K, n):
    return (D / (v / K) ** (-1 / n)) ** 2


def ajuste(d):
    """Ley de atenuación con registros [distancia, kg, ppv]."""
    if len(d) < 3:
        return None
    a = np.array(d, float)
    X, Y = np.log(a[:, 0] / np.sqrt(a[:, 1])), np.log(a[:, 2])
    dx, dy = X - X.mean(), Y - Y.mean()
    sxx, syy, sxy = (dx ** 2).sum(), (dy ** 2).sum(), (dx * dy).sum()
    if sxx < 1e-12 or syy < 1e-12:
        return None
    b = sxy / sxx
    c, sse = Y.mean() - b * X.mean(), max(0, syy - b * sxy)
    s = math.sqrt(sse / (len(d) - 2))
    return N(K=math.exp(c), n=-b, r2=1 - sse / syy, K95=math.exp(c + 1.645 * s), N=len(d))


def limite(norma, f):
    """Límite de PPV: USBM RI 8507 o DIN 4150-3."""
    def din(a):
        return float(np.interp(f, [10, 50, 100], a))
    if norma in ("d1", "d2", "d3"):
        return din({"d1": [20, 40, 50], "d2": [5, 15, 20], "d3": [3, 8, 10]}[norma])
    return min(50.8, 2 * math.pi * f * .762 if f < 4 else max(19, 2 * math.pi * f * .2032))


def proyeccion(D, CE):
    """MPV 34-2.1; la recta por consumo se leyó de la Fig. 34.3."""
    d = D / 25.4
    return N(crater=260 * d ** (2 / 3), banco=max(0, 143 * d * (CE - .2)), roca=.1 * d ** (2 / 3))


# ---------------------------------------------------------------- perfil y campos en la sección
def medio(hs):
    f = [h for h in hs if h.r == 0]
    return f[len(f) // 2]


def perfil(p, hs):
    f = {}
    for h in hs:
        f.setdefault(h.r, h)
    f = sorted(f.values(), key=lambda h: h.x)
    xs, tops, pisos = [h.x for h in f], [h.z0 for h in f], [h.z0 + h.H for h in f]

    def top(x):
        return np.interp(x, xs, tops)

    def piso(x):
        return np.interp(x, xs, pisos)

    libre, tb, z0, zf = not p.sinCara, cot_cara(p), float(top(0)), float(piso(0))

    def cara(z):
        return np.where(libre & (np.asarray(z) <= zf), -(np.asarray(z) - z0) * tb, -1e9)

    return N(f=f, top=top, piso=piso, libre=libre, z0=z0, zf=zf, xf=-(zf - z0) * tb, zm=max(pisos), cara=cara)


def _lado(f, x, y, z):
    return f.nx * (x - f.x) + f.ny * (y - f.y) + f.nz * z > 0


def campo(p, hs, tipo):
    """tipo 'e': energía de Kleine en kg/t. tipo 'd': PPV de Holmberg-Persson en mm/s."""
    xl, pf = max(h.x for h in hs), perfil(p, hs)
    w = pared(p, hs) if p.pared else None
    x0 = pf.xf - 3 if pf.libre else min(h.x + min(0, h.hx * h.t.L) for h in hs) - 2
    x1 = max(xl + p.B * 1.6, w.cr + (18 if tipo == "d" else 6) if w else 0)
    z1 = pf.zm + max(4, p.J + 3)
    st = max(.2, (x1 - x0) / 130)
    nx, nz = math.ceil((x1 - x0) / st), math.ceil(z1 / st)
    xs, zs = x0 + (np.arange(nx) + .5) * st, (np.arange(nz) + .5) * st
    X, Z = np.meshgrid(xs, zs)
    y0, F = medio(hs).y, p.F or []
    near = [h for h in hs if abs(h.y - y0) <= 3.6 * max(p.S, h.S)]
    a, a0 = np.zeros((nz, nx)), np.zeros((nz, nx))
    sp = [_lado(f, X, y0, Z) for f in F]
    for h in near:
        ex, y, zz = X - h.x, h.y - y0, Z - h.z0
        l = ex * h.hx + zz * h.hz
        R = np.sqrt(np.maximum((p.D / 2000) ** 2, ex ** 2 + y ** 2 + zz ** 2 - l ** 2))
        q, d = np.maximum(R, .5), 0
        for s in h.t.segs:                                        # cada tramo queda a un solo lado de cada falla
            c = [s.a, *sorted(k.t for k in h.fa if s.a < k.t < s.b), s.b]
            for u, v in zip(c, c[1:]):
                m, paso = (u + v) / 2, 1
                for f, lado in zip(F, sp):
                    paso = paso * np.where(lado != _lado(f, h.x + h.hx * m, h.y, h.z0 + h.hz * m), 1 - f.ab, 1)
                if tipo == "e":
                    A, B = u - l, v - l
                    e = .75 / math.pi * s.q / p.sg / R ** 2 * (B / np.hypot(R, B) - A / np.hypot(R, A))
                    a0 += e
                    a += e * paso
                else:
                    d = d + paso ** (.5 / p.ah) * s.q / q * (np.arctan((v - l) / q) - np.arctan((u - l) / q))
        if tipo == "d":
            a = np.maximum(a, p.Kh * np.maximum(d, 0) ** p.ah)
    fuera = (X < pf.cara(Z)) | (Z < pf.top(X))
    a[fuera] = a0[fuera] = np.nan
    o = N(a=a, xs=xs, zs=zs, st=st, y0=y0, near=near, w=w, pf=pf, x0=x0, x1=x0 + nx * st, z1=nz * st)
    if tipo == "e":                                               # la mediana de la zona a volar = factor de carga
        xmin = -1e9 if pf.libre else min(h.x for h in hs) - p.B / 2
        xmax = w.x(Z) if w else xl if pf.libre else xl + p.B / 2
        if w:
            xmax = np.where(Z <= p.H, xmax, 1e9)
        zona = (Z < pf.piso(X)) & (Z >= pf.top(X)) & (X >= np.maximum(xmin, pf.cara(Z))) & (X < xmax)
        v0 = np.sort(a0[zona])
        o.med = sum(h.t.Q for h in hs) / sum(h.t.V for h in hs) / p.sg
        k = o.med / v0[len(v0) // 2]
        o.a = a * k
        o.req = .004 * lilly(p)
        o.bajo, o.bajo0 = float((a[zona] * k < o.req).mean()), float((v0 * k < o.req).mean())
    else:
        o.pc = p.st * p.vp / p.E                                  # PPV crítica
        lim, esc = (w.x(Z), math.sin(rad(p.ang))) if w else (xl, 1)
        atras = (Z <= p.H) & (X > lim)
        o.pen = [float(np.where(atras & (np.nan_to_num(a) >= m * o.pc), (X - lim) * esc, 0).max()) for m in (.25, 1, 4)]
        o.borde = [d > (x1 - (w.cr if w else xl)) * .97 for d in o.pen]
    return o


def radio_dano(p, t, m):
    """Radio al que la PPV baja a m veces la crítica, junto al centro de la carga."""
    P, zc = m * p.st * p.vp / p.E, (t.segs[0].a + t.segs[-1].b) / 2
    a, b = .01, 500
    for _ in range(60):
        c = math.sqrt(a * b)
        v = p.Kh * sum(s.q / c * (math.atan((s.b - zc) / c) - math.atan((s.a - zc) / c)) for s in t.segs) ** p.ah
        a, b = (c, b) if v > P else (a, c)
    return a


def bauer(p):
    """Penetración con triconos en m/h, MPV 4-12.2; roca de 103 a 345 MPa."""
    return (61 - 28 * math.log10(p.ucs / 6.895)) * p.emp * p.rpm / 300 * .3048


# ---------------------------------------------------------------- módulos por tipo de trabajo (MPV caps. 20, 21, 25 y 29)
TT = N(B=[39, 37, 35, 33], S=[51, 47, 43, 38], T=[35, 34, 32, 30], J=[10, 11, 12, 12], lf=[30, 35, 40, 46],
       CE=[.30, .35, .42, .49], CEc=[.35, .42, .50, .60], SB=[1.25, 1.2, 1.15, 1.15])


def por_ce(p, H, CE, SB):
    """MPV 21-2.4 b y 21-5.4: B = [Qb·cosβ / (S/B·H·CE)]^0,5."""
    k, D, c = clase(p.ucs), p.D / 1000, cosd(p.inc)
    J = TT.J[k] * D
    L = H / c + (1 - p.inc / 100) * J
    T = min(TT["T"][k] * D, max(25 * D, .6 * L))
    l = max(0, L - T)
    lf = min(l, TT.lf[k] * D) if p.fon else 0
    Q = lf * (ql(p.fon.rho, p.D) if p.fon else 0) + (l - lf) * ql(p.col.rho, p.D)
    B = max(math.sqrt(Q * c / (SB * H * CE)), .3)
    return N(B=r2(B), S=r2(SB * B), T=r2(T), J=r2(J), lf=r2(lf))


MAQ = [N(n=n, vp=v, ce=c, ch=h) for n, v, c, h in [               # tablas 21.14 y 21.15
    ("Tractor de orugas, 575 kW", 3000, .23, 1), ("Tractor de orugas, 343 kW", 2500, .13, 1),
    ("Tractor de orugas, 250 kW", 2000, .13, 1), ("Tractor de orugas, 160 kW", 1200, .08, 1),
    ("Excavadora de cables", 1800, .18, 0), ("Excavadora hidráulica", 2000, .19, 0),
    ("Dragalina", 1500, .22, 0), ("Rotopala", 1200, .11, 0)]]


def rampa(p):
    """MPV 21-4: triángulos semejantes hasta la carga esférica límite (H' = 8,3 D, J' = 2,4 D)."""
    D, tg = p.D / 1000, p.pend / 100
    H1, J1, LD = 8.3 * D, 2.4 * D, p.H / tg
    X = ((H1 + J1) * LD - (p.H + p.J) * (H1 / tg)) / ((p.H + p.J) - (H1 + J1))
    K, K1, o, d = (p.H + p.J) / (LD + X), p.B / p.J, [], LD - p.B
    while d > 0 and d * tg >= p.hmin and len(o) < 90:
        H = d * tg
        J = K * (d + X) - H
        B = K1 * J
        if not B > .1:
            break
        o.append(N(d=d, H=H, J=J, B=B))
        d -= B
    return N(X=X, K=K, LD=LD, filas=o)


def _abaco(b):
    """Fig. 21.12: longitud de carga/D contra B/D."""
    if b > 28:
        return 37.2 + (b - 28) * 4.3
    return float(np.interp(b, [8, 12, 16, 20, 24, 28], [1.2, 1.6, 2.8, 7.2, 20, 37.2]))


def _dis_desp(p):
    D = p.D / 1000
    B = p.redB * math.sqrt(ql(p.col.rho, p.D))
    return N(B=r(B), S=r(1.45 * B), T=r(22.5 * D), J=-r(5 * D), lf=0)


def _dis_rampa(p):
    m, k = mallas(p.con(D=max(p.D, 180)))["manual"], p.D / max(p.D, 180)
    return N(B=r(m.B * k), S=r(m.B * k), T=0, J=r(m.J * k), lf=0)


def _par_rampa(p):
    q, D, filas = rampa(p), p.D / 1000, []
    x0 = q.filas[0].d if q.filas else 0
    for i, f in enumerate(q.filas):
        nt = max(2, math.floor(p.anc / f.B + .5) + 1)
        L = f.H + f.J
        l = min(_abaco(f.B / D) * D, L * .8)
        filas.append(f.con(S=p.anc / (nt - 1), nt=nt, T=L - l, lf=0, x=x0 - f.d + p.B / 2, ring=i))
    return dict(sinCara=True, rp=q, filas=filas)


def _dis_escollera(p):
    D, c = p.D / 1000, cosd(p.inc)
    lf, J = 55 * D, 10 * D
    B = math.sqrt(1.55 * lf * ql((p.fon or p.col).rho, p.D) * c / ((lf * c - J) * (.65 if p.ucs >= 100 else .5)))
    return N(B=r2(B), S=r2(B / 1.55), T=r2(15 * D), J=r2(J), lf=r2(lf), nf=1, fcol=.25)


def _dis_trinchera(p):
    k, D = clase(p.ucs), p.D / 1000
    if p.H > .1 * p.D:
        return N({y: r(TT[y][k] * D) for y in ("B", "S", "T", "J", "lf")})
    return por_ce(p, p.H, TT.CE[k], TT.SB[k])


def _dis_ce(p):
    k = clase(p.ucs)
    return por_ce(p, p.H, TT.CE[k], TT.SB[k])


def ce_zanja(p, n):
    c, l = (.75, .6) if p.ucs >= 120 else (.55, .4)
    return (max(0, n - 2) * c + 2 * l) / n


def _dis_zanja(p):
    n = 2 if p.AZ < .75 else 3 if p.AZ <= 1.5 else 4
    S, B, e, c = p.AZ / [1, 2, 2.6][n - 2], (25 if p.D < 50 else 24) * p.D / 1000, p.fon or p.col, cosd(p.inc)
    J = max(.2, .5 * B)
    L = p.H / c + (1 - p.inc / 100) * J
    T = min(S, .8 * L)
    Q, qe = ce_zanja(p, n) * B * p.AZ * p.H / c / n, ql(e.rho, p.D)
    lf = min((.1 * p.H + .015 * p.D) / qe, L - T)
    lc = L - T - lf
    f = (Q - lf * qe) / (lc * ql(p.col.rho, p.D)) if lc > 0 else 0
    return N(B=r2(B), S=r2(S), T=r2(T), J=r2(J), lf=r2(lf), nt=n, nf=int(max(1, min(60, math.floor(p.lgz / B + .5)))),
             fcol=0 if f < .05 else r2(min(1, f)))


def _par_nivel(p):
    k, n, x, filas, mx = clase(p.ucs), p.nf, 0, [], max(p.H, p.Hf)
    for i in range(n):
        H = p.H + (p.Hf - p.H) * i / (n - 1) if n > 1 else p.H
        g = por_ce(p, H, TT.CE[k], TT.SB[k]) if p.met else N(B=p.B, S=p.S, T=p.T, J=p.J, lf=p.lf)
        x += g.B / cosd(p.inc)
        filas.append(g.con(H=H, nt=p.nt, x=x, z0=mx - H, ring=i))
    return dict(filas=filas)


def _dis_cimen(p):
    k = clase(p.ucs)
    return por_ce(p, p.H, TT.CEc[k], TT.SB[k])


def _par_cimen(p):
    d0, bh, filas = p.H * math.tan(rad(p.inc)) + .15, p.B / cosd(p.inc), []
    xc = d0 + (p.nf - .5) * bh
    for i in range(p.nf):
        S = p.S if i else r2(p.S / 1.3)                           # el cuele va 30 % más junto
        nt = p.nt if i else math.floor((p.nt - 1) * p.S / S + .5) + 1
        for s in (1, -1):
            filas.append(N(B=p.B, S=S, T=p.T, J=p.J, lf=p.lf, H=p.H, nt=nt, x=xc + s * (d0 + i * bh), dir=s, ring=i,
                           **({} if i else dict(Vabs=d0 * p.H / 2 * S))))
    return dict(sinCara=True, filas=filas, xc=xc)


def _dis_prevol(p):
    m, D, c = MAQ[int(p.maq)], p.D / 1000, cosd(p.inc)
    J = (17.5 if m.ch else 8) * D
    L, T = p.H / c + (1 - p.inc / 100) * J, 35 * D
    Q = max(0, L - T) * ql(p.col.rho, p.D) * p.col.rws / 100
    B = math.sqrt(Q * c / (p.H * m.ce))
    return N(B=r2(B), S=r2(B), T=r2(T), J=r2(J), lf=0)


def _m(base, dis, **o):
    return N(base=dict(zip(("D", "H", "inc", "col", "fon", "nf", "nt", "tres", "sal"), base)), dis=dis, **o)


MOD = {
    "metal": _m((251, 12, 0, "anfo", "emu", 3, 10, True, "v"), lambda p: mallas(p)["manual"],
                ran=dict(D=(180, 450), inc=(0, 20)), ce=(.25, 1.2), Tm=25),
    "desp": _m((251, 20, 0, "anfo", "", 4, 10, True, "fila"), _dis_desp, ran=dict(H=(12, 60)), ce=(.3, .8), Tm=20),
    "rampa": _m((250, 12, 0, "anfo", "", 1, 4, False, "v"), _dis_rampa, par=_par_rampa, Tm=8, kz=False),
    "cantera": _m((89, 10, 15, "anfo", "emuc", 3, 10, True, "v"), lambda p: mallas(p.con(D=min(p.D, 172)))["manual"],
                  ran=dict(D=(65, 165), H=(2, 15), inc=(0, 20)), ce=(.25, .55), Tm=25),
    "escollera": _m((102, 18, 8, "anfo", "emuc", 1, 12, False, "fila"), _dis_escollera, par=lambda p: dict(tint=1),
                    ran=dict(D=(75, 115), H=(15, 20), inc=(5, 10)), Tm=15, kz=False),
    "trinchera": _m((89, 10, 0, "anfo", "emuc", 5, 8, True, "v"), _dis_trinchera,
                    ran=dict(D=(65, 125), H=(2, 12), inc=(0, 0)), ce=(.25, .6), Tm=25),
    "ladera": _m((76, 6, 0, "anfo", "emuc", 3, 8, True, "v"), _dis_ce, ran=dict(D=(65, 125), H=(2, 15)), ce=(.25, .6), Tm=25),
    "zanja": _m((51, 2.5, 22, "emuc", "emuc", 10, 3, False, "v"), _dis_zanja, par=lambda p: dict(zan=True, Vw=p.AZ / p.nt),
                ran=dict(H=(.5, 5), inc=(18.5, 26.5)), Tm=0),
    "nivel": _m((51, 2, 30, "emuc", "emuc", 5, 8, True, "fila"), _dis_ce, par=_par_nivel,
                ran=dict(D=(38, 65), inc=(25, 35)), ce=(.25, .6), Tm=25),
    "cimen": _m((51, 3, 30, "emuc", "emuc", 3, 8, False, "fila"), _dis_cimen, par=_par_cimen,
                ran=dict(D=(38, 65), inc=(25, 35)), ce=(.3, .95), Tm=25),
    "prevol": _m((89, 3, 45, "anfo", "", 4, 8, True, "lat"), _dis_prevol, par=lambda p: dict(sinCara=True), Tm=35, kz=False),
    "orna": N(aux=True), "taqueo": N(aux=True),
}


def lanza(B, p):
    """Lanzamiento, MPV 20-5, con salida a 45°."""
    E = .07853 * (p.D / 10) ** 2 * p.col.rho * p.col.en * 239
    V, g = 1.14 * (B / E ** (1 / 3)) ** -1.17, 9.81
    v = V * math.sqrt(.5)
    return N(E=E, V=V, d1=V * V / g, d2=v * (v + math.sqrt(v * v + 2 * g * p.H)) / g)


def berta(PE, rho, d, RT, D):
    """Separación en roca ornamental, MPV 25-9, m."""
    return 2 * PE * rho * d * d / (RT * D) + D


def taqueo(a, b, c, e, f):
    """MPV 29-2.1, cargas en gramos."""
    V, m, k, g = a * b * c, max(a, b, c), [[50, 100], [100, 150], [150, 200]][e], [1.25, 1.5] if f else [1, 1]
    return N(V=V, n=2 if V > 2 else 1, L=[m / 2, m * 2 / 3], Q=[k[0] * g[0] * V, k[1] * g[1] * V])


# ---------------------------------------------------------------- discontinuidades: vectores [Este, Norte, Arriba]
def normal(d, a):
    d, a = rad(d), rad(a)
    return np.array([math.sin(d) * math.sin(a), math.sin(d) * math.cos(a), math.cos(d)])


def _uni(v):
    return v / (np.linalg.norm(v) or 1)


def plano(n):
    n = _uni(np.asarray(n, float))
    n = -n if n[2] < 0 else n
    return N(d=deg(math.acos(min(1, n[2]))), a=(deg(math.atan2(n[0], n[1])) + 360) % 360)


def dif_az(a, b):
    return abs((a - b + 540) % 360 - 180)


def proyecta(v):
    """Red equiárea, hemisferio inferior, radio 1."""
    v = -v if v[2] > 0 else v
    h = math.hypot(v[0], v[1])
    k = math.sqrt(max(0, 1 + v[2]))
    return (0., 0.) if h < 1e-9 else (v[0] / h * k, v[1] / h * k)


def circulo(d, a, n=60):
    d, a = rad(d), rad(a)
    s = np.array([math.cos(a), -math.sin(a), 0])
    q = np.array([math.sin(a) * math.cos(d), math.cos(a) * math.cos(d), -math.sin(d)])
    out = []
    for i in range(n + 1):
        v = s * math.cos(math.pi * i / n) + q * math.sin(math.pi * i / n)
        v[2] = min(v[2], -1e-9)
        out.append(proyecta(v))
    return out


def media_axial(ns):
    """Eje principal de la matriz de orientación y K de Fisher."""
    ns = np.asarray(ns)
    v = np.linalg.eigh(ns.T @ ns)[1][:, -1]
    s = np.where(ns @ v < 0, -1, 1)
    R, n = np.linalg.norm((ns * s[:, None]).sum(0)), len(ns)
    return v, (n - 1) / (n - R) if n > 2 and n - R > 1e-9 else math.nan


def _mediana(a):
    a = [v for v in a if v and v > 0]
    return float(np.median(a)) if a else math.nan


def familias(j, cono=25):
    """Busca la mayor concentración de polos, la recentra, la separa y repite."""
    fam, out = [-1] * len(j), []
    if not j:
        return N(fam=fam, out=out)
    P, libre = np.array([normal(o.d, o.a) for o in j]), np.ones(len(j), bool)
    c0, mn = math.cos(rad(cono)), max(3, math.ceil(.08 * len(j)))
    C = np.abs(P @ P.T) >= c0
    while libre.sum() >= mn and len(out) < 6:
        cuenta = np.where(libre, (C & libre).sum(1), -1)
        i = int(cuenta.argmax())
        if cuenta[i] < mn:
            break
        best = np.flatnonzero(C[i] & libre)
        for _ in range(6):
            m = np.flatnonzero((np.abs(P @ media_axial(P[best])[0]) >= c0) & libre)
            if len(m) < mn:
                break
            best = m
        v, K = media_axial(P[best])
        for i in best:
            fam[i] = len(out)
        libre[best] = False
        out.append(N(plano(v), n=f"J{len(out) + 1}", K=K, N=len(best), s=_mediana([j[i].s for i in best]),
                     ab=_mediana([j[i].ap for i in best])))
    return N(fam=fam, out=out)


def bloque(f, S, Mx):
    """MPV cap. 18 y tabla 17.3."""
    s = [x.s for x in f if x.s > 0]
    if not s:
        return None
    Jv, Js = sum(1 / v for v in s), sum(s) / len(s)
    caso = (1 if S >= Mx else 2 if Js >= Mx else 3) if Js >= S else 4 if Js >= Mx else 5 if S <= Mx else 6
    return N(Jv=Jv, rqd=max(0, min(100, 115 - 3.3 * Jv)), Js=Js, caso=caso,
             bolos=["", "medio", "bajo", "bajo", "alto", "bajo", "bajo"][caso], sens=caso < 4)


def lilly_de(f, az):
    """RMD, JPS y JPO según Lilly 1986, con la familia de más datos."""
    if not f:
        return None
    s, g = [x.s for x in f if x.s > 0], max(f, key=lambda x: x.N)
    Jv, w = sum(1 / v for v in s), dif_az(g.a, az)
    js = min(s) if s else None
    return N(g=g, jps=None if js is None else 10 if js < .1 else 20 if js <= 1 else 50,
             rmd=None if not Jv else 10 if Jv > 30 else 50 if Jv < 1 else 20,
             jpo=10 if g.d < 15 else 20 if w <= 45 else 40 if w >= 135 else 30)


def salida(d, a, az):
    """MPV tabla 17.4: relación entre la familia principal y la dirección de salida."""
    w = dif_az(a, az)
    b, v = abs(90 - w), d > 80
    if d < 10:
        t, m = "dirección de salida indiferente", False
    elif b < 22.5:
        t, m = ("buena fragmentación con frente irregular" if v else "salida paralela al rumbo: buena"), False
    elif b <= 67.5:
        t, m = (("fragmentación variable y frente en dientes de sierra", True) if v else
                ("oblicua, buzando hacia la cara libre: aceptable", False) if w < 90 else
                ("oblicua, buzando hacia el macizo: desfavorable", True))
    else:
        t, m = (("dirección más favorable, pero cuida la sobreexcavación tras la última fila", False) if v else
                ("salida a favor del buzamiento: favorable, con más sobreexcavación atrás", False) if w < 90 else
                ("salida contra el buzamiento: poco favorable, vigila repiés", True))
    return N(b=b, t=t, m=m)


# MPV tabla 17.2, valor medio de la energía que absorbe cada tipo de discontinuidad
ABS = [("Cerrada o cementada", .1), ("Abierta menos de 0,5 mm, aire o agua", .3), ("Abierta de 0,5 a 1 mm", .6),
       ("Relleno suelto o panizo", .9)]


def local(f, az):
    """Pasa una falla de rumbo geográfico a los ejes de la voladura."""
    n, x, y = normal(f.d, f.a), rad(az + 180), rad(az + 90)
    return N(n=f.n, e=f.e, x=f.x, y=f.y, ab=ABS[int(f.r)][1], d=f.d, a=f.a, nx=n[0] * math.sin(x) + n[1] * math.cos(x),
             ny=n[0] * math.sin(y) + n[1] * math.cos(y), nz=-n[2])


def traza(a, b, c, u0, u1, v0, v1):
    """Recta a·u + b·v = c recortada a un recuadro."""
    P = []
    if abs(b) > 1e-6:
        P += [(u, (c - a * u) / b) for u in (u0, u1) if v0 - 1e-9 <= (c - a * u) / b <= v1 + 1e-9]
    if abs(a) > 1e-6:
        P += [((c - b * v) / a, v) for v in (v0, v1) if u0 - 1e-9 <= (c - b * v) / a <= u1 + 1e-9]
    if len(P) < 2:
        return None
    return P[0], next((q for q in P if math.dist(q, P[0]) > 1e-6), P[1])


def cruces(p, h):
    """Dónde corta cada falla al taladro y, si se pide, cómo queda la carga."""
    if p.mover:                                                   # boca dentro de una falla empinada: se corre hasta ¼ de B
        for f in p.F:
            m = math.hypot(f.nx, f.ny)
            if m < .87:
                continue
            s, w = (f.nx * (h.x - f.x) + f.ny * (h.y - f.y)) / m, f.e / 2 / m + .5
            if abs(s) < w:
                g = (-w if s < 0 else w) - s
                if abs(g) + (h.mov or 0) <= .25 * p.B:
                    h.x += g * f.nx / m
                    h.y += g * f.ny / m
                    h.mov = (h.mov or 0) + abs(g)
    for f in p.F:
        nh = f.nx * h.hx + f.nz * h.hz
        s = f.nx * (f.x - h.x) + f.ny * (f.y - h.y) - f.nz * h.z0
        an = deg(math.asin(min(1, abs(nh))))
        if abs(nh) < .02:
            if abs(s) < f.e / 2 + .5:
                h.fa.append(N(n=f.n, t=h.t.L / 2, w=h.t.L / 2, an=an, ras=True))
            continue
        t, w = s / nh, f.e / 2 / abs(nh)
        if t + w < 0 or t - w > h.t.L:
            continue
        h.fa.append(N(n=f.n, t=t, w=w, an=an, ras=an < 15))
        if h.t.aire and t + w > h.t.aire.a and t - w < h.t.aire.b:
            h.va = True
    if not p.corta or not h.fa:
        return
    g, tocado = list(h.t.segs), False
    for k in h.fa:
        a, b, nuevo = k.t - k.w - p.mar, k.t + k.w + p.mar, []
        for s in g:
            if b <= s.a or a >= s.b:
                nuevo.append(s)
                continue
            tocado = True
            nuevo += [q for q in (s.con(b=min(s.b, a)), s.con(a=max(s.a, b))) if q.b - q.a > .01]
        g = nuevo
    if not tocado:
        return
    gr = []                                                       # tramos continuos; los menores de 6 D se vuelven taco
    for s in g:
        if gr and s.a - gr[-1][-1].b < .01:
            gr[-1].append(s)
        else:
            gr.append([s])
    ok = [u for u in gr if u[-1].b - u[0].a >= 6 * p.D / 1000]
    sg, o = [s for u in ok for s in u], h.t
    Qf, Qc = (sum(s.q * (s.b - s.a) for s in sg if s.k == k) for k in "fc")
    h.t = o.con(segs=sg, Qf=Qf, Qc=Qc, Q=Qf + Qc, l=sum(s.b - s.a for s in sg),
                MJ=sum(s.q * (s.b - s.a) * s.e.en for s in sg), CE=(Qf + Qc) / o.V, cortes=True, cargas=len(ok), Q0=o.Q)


# ---------------------------------------------------------------- estabilidad del talud
def cinematica(P, az, tal, H, g, cap, FSo):
    """P: [N(n, d, a, phi, c)], g en kN/m³. Hoek y Bray, sin agua ni grieta de tracción."""
    o, tT = N(plano=[], cuna=[], vuelco=[]), rad(tal)
    for k in P:
        tp = math.tan(rad(k.phi))
        if dif_az(k.a, az) <= 20 and k.phi < k.d < tal:
            s, et = rad(k.d), rad(10)                             # pernos a 10° bajo la horizontal
            W, A = .5 * g * H * H * (1 / math.tan(s) - 1 / math.tan(tT)), H / math.sin(s)
            FS = (k.c * A + W * math.cos(s) * tp) / (W * math.sin(s))
            T = max(0, (FSo * W * math.sin(s) - k.c * A - W * math.cos(s) * tp)
                    / (FSo * math.cos(s + et) + math.sin(s + et) * tp))
            o.plano.append(N(n=k.n, FS=FS, W=W, T=T, m2=cap * H / math.sin(tT) / T if T > 0 else math.inf))
        if dif_az(k.a, az + 180) <= 30 and 90 - k.d + k.phi <= tal:
            o.vuelco.append(N(n=k.n))
    for i, u in enumerate(P):
        for v in P[i + 1:]:
            n1, n2 = normal(u.d, u.a), normal(v.d, v.a)
            l = np.cross(n1, n2)
            if np.linalg.norm(l) < .15:
                continue
            l = _uni(l)
            l = -l if l[2] > 0 else l
            pl, tr = deg(math.asin(-l[2])), (deg(math.atan2(l[0], l[1])) + 360) % 360
            c = math.cos(rad(dif_az(tr, az)))
            if c <= 0 or pl < 5 or pl >= deg(math.atan(math.tan(tT) * c)):
                continue
            w = np.array([0, 0, -1.])
            T = float(w @ l)
            R, a = -(w - T * l), float(n1 @ n2)
            r1, r2_, D = float(R @ n1), float(R @ n2), 1 - a * a
            N1, N2 = (r1 - a * r2_) / D, (r2_ - a * r1) / D
            if N1 < 0 or N2 < 0:                                  # desliza sobre un solo plano
                q = v if N1 < 0 else u
                N1, N2 = (0, cosd(q.d)) if N1 < 0 else (cosd(q.d), 0)
                T = math.sin(rad(q.d))
            FS = (N1 * math.tan(rad(u.phi)) + N2 * math.tan(rad(v.phi))) / T
            o.cuna.append(N(n=f"{u.n} y {v.n}", pl=pl, tr=tr, FS=FS))
    o.cuna.sort(key=lambda q: q.FS)
    return o


# ---------------------------------------------------------------- control en campo
def control(h, p, m):
    """Recalcula la carga con la longitud medida y revisa el agua. m = N(l, w, c) o None."""
    def c1(v):
        return f"{v:.1f}"
    L, m = h.t.L, m or N()
    Lr = m.l if (m.l or 0) > 0 else L
    d, qk, av = Lr - L, h.t.Q, []
    if d < -p.tol:
        if h.t.cortes or h.t.aire or h.pc:
            qk = sum(s.q * max(0, min(s.b, Lr) - s.a) for s in h.t.segs)
        else:
            l = max(0, Lr - (L - h.t.l))
            lf = min(h.t.lf, l)
            qk = lf * h.t.qf + (l - lf) * h.t.qc
        av.append(f"Corto {c1(-d)} m: reperforar o aceptar la carga recalculada")
    if d > p.tol:
        av.append(f"Largo: rellenar {c1(d)} m antes de cargar")
    if (m.w or 0) > 0:
        malos = [s.e.n for s in h.t.segs if s.b + d > Lr - m.w and s.e.agua < 1]
        if malos:
            av.append(f"Agua {c1(m.w)} m: {' y '.join(dict.fromkeys(malos))} no es apto; desaguar o cambiar de explosivo")
    return N(L=L, Lr=Lr, d=d, kg=qk, av=av)
