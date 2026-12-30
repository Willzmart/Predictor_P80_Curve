"""Estado del diseño, cálculo completo, avisos y archivos de salida. No depende de Streamlit.

S = entradas (diccionario plano).  R = calcular(S) = resultados.
"""
import copy
import csv
import io
import json
import math
from datetime import datetime

from calculos import FIRMA
from superficie import motor as M
from superficie.motor import N

DEF = dict(
    mod="metal", AZ=1.2, lgz=12, pend=8, anc=20, hmin=1, Hf=3, maq=2, redB=1.1, Cc=20, Lz=6, fcol=1, oD=32, od=3.4, orho=1.3,
    oPE=1200, oRT=10, oA=6, oH=3, oR=0, qa=1.5, qb=1.2, qc=1.4, qe=0, qf=0, id="MINA-FASE1-BCO4020-V001", ucs=110, sg=2.6,
    vp=4500, E=50, st=8, rmr=None, gsi=None, rmd=20, jps=20, jpo=20, hd=5, D=251, H=12, inc=0, col="anfo", fon="emu", B=5.8,
    S=6.8, T=8, J=2, lf=2, met="manual", nf=3, nt=10, tres=True, pared=True, ang=70, Dp=127, cara=None, b1=None, incs=[],
    incB=None, angPre=None, lpre=None, dbp=.4, buf=True, bfB=.65, bfS=.65, bfQ=.5, bufA=False, pre=True, sPre=10, adPre=False,
    adel=110, gp=None, adp="", ad=1, pt=9, sal="v", trb=50, trf=125, dist=500, Kv=1400, nv=1.6, frec=15, nor="us", W=.3, fA=1,
    Kh=447.87, ah=.886, tol=.3, pD=18, pc=.75, pf=1.1, pi=35, az=180, Mb=1, cono=25, autoL=True, corta=True, mover=True, mar=.5,
    tal=70, Ht=12, phj=32, cj=0, cap=150, fso=1.5, jun=[], fal=[], lm=None, emp=6, rpm=80, vpen=None, tm=8, ut=65, med={}, obj=45, agua="", hw=1, hf=True)

LIM = dict(
    angPre=(0, 90), lpre=(.5, 300), cara=(40, 90), b1=(.5, 20), dbp=(.2, 1), bfB=(.4, 1), bfS=(.4, 1), bfQ=(.2, 1), sPre=(5, 20),
    adel=(0, 2000), gp=(1, 300), ad=(.2, 10), pt=(0, 500), ucs=(1, 500), sg=(1, 6), vp=(300, 9000), E=(1, 200), st=(.1, 50),
    hd=(1, 10), D=(25, 450), H=(.3, 60), inc=(0, 50), incB=(0, 50), B=(.2, 20), S=(.2, 25), T=(0, 30), J=(-5, 8), lf=(0, 30),
    nf=(1, 60), nt=(2, 40), fcol=(0, 1), AZ=(.4, 6), lgz=(1, 200), pend=(2, 25), anc=(3, 60), hmin=(.2, 6), Hf=(.3, 20),
    redB=(.5, 3), Cc=(1, 60), Lz=(1, 20), oD=(20, 100), od=(1, 30), orho=(.5, 2), oPE=(100, 3000), oRT=(1, 30), oA=(.5, 60),
    oH=(.5, 15), qa=(.2, 8), qb=(.2, 8), qc=(.2, 8), ang=(45, 90), Dp=(38, 311), trb=(0, 1000), trf=(0, 2000), dist=(1, 1e5),
    Kv=(1, 1e5), nv=(.3, 4), frec=(1, 200), W=(0, 3), fA=(.3, 3), Kh=(1, 1e5), ah=(.2, 3), tol=(0, 3), pD=(0, 1e4), pc=(0, 1e4),
    pf=(0, 1e4), pi=(0, 1e5), emp=(1, 12), rpm=(20, 200), vpen=(.1, 300), tm=(0, 120), ut=(5, 100), az=(0, 360), Mb=(.1, 5),
    cono=(10, 45), mar=(0, 3), tal=(30, 89), Ht=(2, 300), phj=(5, 60), cj=(0, 500), cap=(10, 2000), fso=(1, 3), rmr=(0, 100),
    gsi=(0, 100), obj=(1, 500), hw=(.1, 60))

# n nombre, g grupo, r referencia, d descripción, f campos propios, oc campos ocultos
INF = {
    "metal": N(n="Tajo en mina metálica", g="Minería", r="Manual, 20-3 · gran diámetro", d="Taladros de 180 a 450 mm, bancos de 10 a 15 m", f=["Cc"], met=1, obj=1, pared=1, cara=1, aire=1),
    "desp": N(n="Descubierta con lanzamiento", g="Minería", r="Manual, 20-5 · máximo desplazamiento", d="Carbón y mantos: la voladura mueve el estéril", f=["redB"], oc=["lf"], pared="pre", cara=1, aire=1),
    "rampa": N(n="Rampa de acceso al nivel", g="Minería", r="Manual, 21-4", d="Apertura de un nuevo banco, fila por fila", f=["pend", "anc", "hmin"], oc=["inc", "S", "T", "lf", "nf", "nt", "tres"]),
    "cantera": N(n="Cantera de áridos", g="Cantera", r="Manual, 20-2 · pequeño diámetro", d="Taladros de 65 a 165 mm, bancos hasta 15 m", met=1, obj=1, pared=1, cara=1, aire=1),
    "escollera": N(n="Escollera", g="Cantera", r="Manual, 20-4", d="Bloques grandes para diques y presas", cara=1, fc=1),
    "orna": N(n="Roca ornamental", g="Cantera", r="Manual, 25-9", d="Corte de bloques de granito o mármol"),
    "trinchera": N(n="Trinchera de carretera", g="Obra civil", r="Manual, 21-2 A", d="Desmonte entre dos taludes", obj=1, pared=1, cara=1, aire=1),
    "ladera": N(n="Carretera a media ladera", g="Obra civil", r="Manual, 21-2 B", d="Verticales y zapateras horizontales", f=["Lz"], pared=1, cara=1, aire=1),
    "zanja": N(n="Zanja", g="Obra civil", r="Manual, 21-3", d="De 0.8 a 3 m de ancho y hasta 5 m de fondo", f=["AZ", "lgz"], oc=["tres", "nt", "S"], fc=1),
    "nivel": N(n="Nivelación de terreno", g="Obra civil", r="Manual, 21-5", d="Cortes bajos con altura variable", f=["Hf"]),
    "cimen": N(n="Cimentación", g="Obra civil", r="Manual, 21-6", d="Excavación sin cara libre, con cuele en V", oc=["tres"]),
    "prevol": N(n="Prevoladura", g="Apoyo", r="Manual, 21-7", d="Aflojar la roca para tractor o pala", f=["maq"], oc=["lf", "fon"]),
    "taqueo": N(n="Taqueo de bolos", g="Apoyo", r="Manual, 29-2", d="Fragmentación secundaria"),
}
METODOS = dict(manual="López Jimeno, tablas", ash="Ash", lang="Langefors", konya="Konya 1976", kw="Konya y Walter", lj="López Jimeno 1980")
# lo que cada módulo conserva por separado
PK = ("D H inc col fon B S T J lf met nf nt tres sal trb trf fcol pared med ang cara b1 dbp buf bfB bfS bfQ bufA pre incs incB "
      "angPre lpre Dp sPre adPre adel gp adp ad").split()


# ---------------------------------------------------------------- números como se escriben en el Perú
def fx(v, d=1):
    if v is None or not math.isfinite(v):
        return "—"
    return f"{v:,.{d}f}".replace(",", "\u00a0")


def fm(v):
    return fx(v, 2 if abs(v) < 3 else 1)


def gr(v):
    return fx(v, 1 if v % 1 else 0)


def pl(n, s):
    return f"{n} {s}" + ("" if n == 1 else "s")


# ---------------------------------------------------------------- cambios en las entradas
def nuevo():
    S = copy.deepcopy(DEF)
    S["por"] = {}
    return S


def parametros0(S):
    I = INF[S["mod"]]
    return N(S, col=M.EXP[S["col"]], fon=M.EXP[S["fon"]] if S["fon"] else None, F=[M.local(N(f), S["az"]) for f in S["fal"]],
             pared=S["pared"] and bool(I.pared), buf=S["buf"] and I.pared != "pre", adp=S["adp"] if I.aire else "",
             cara=S["cara"] if I.cara else None, b1=S["b1"] if I.cara else None, incs=S["incs"] if I.cara else [],
             incB=S["incB"] if I.cara else None, fcol=S["fcol"] if I.fc else 1)


def parametros(S):
    p, m = parametros0(S), M.MOD[S["mod"]]
    return p.con(**m.par(p)) if m.par else p


def usar(S, met):
    """Pone la malla de un método o la regla del manual para el módulo."""
    m = M.MOD[S["mod"]]
    if m.aux:
        return
    p = parametros0(S)
    b = m.dis(p)
    a = b if met == "manual" else M.mallas(p).get(met, b)
    S["met"] = met
    for k in "BSTJ":
        S[k] = a[k]
    S["lf"] = b.lf if a.lf is None else a.lf
    for k in ("nt", "nf", "fcol"):
        if k in b:
            S[k] = b[k]


def fijar(S, k, v):
    """Cambia una entrada y actualiza lo que depende de ella."""
    if k in ("nf", "nt"):
        v = int(v)
    S[k] = v
    if k == "ang":
        S["tal"] = min(v, LIM["tal"][1])
    elif k == "tal" and v >= 45:
        S["ang"] = v
    elif k == "adp" and v:
        t = M.taladro(parametros(S).con(adp=""))
        S["ad"] = M.r(min(.2 * (t.lc + t.lf), .5 * t.lc), 1) or .5
    if k in ("B", "S", "T", "J", "lf", "fcol") and S["mod"] != "rampa":
        S["met"] = ""
    if k in ("ucs", "sg", "vp", "D", "H", "inc", "col", "fon", "W", "redB", "AZ", "lgz", "maq", "pend") and S["met"]:
        usar(S, S["met"])


def tiempos_manual(S):
    S["trb"] = max(1, math.floor(9 * S["B"] + .5))
    S["trf"] = math.floor(2.5 * S["trb"] + .5)


def cambiar_modulo(S, k):
    """Cada módulo recuerda su propio diseño."""
    if k == S["mod"]:
        return
    S["por"][S["mod"]] = {a: S[a] for a in PK}
    S["mod"] = k
    if k in S["por"]:
        S.update(S["por"][k])
    elif M.MOD[k].base:
        S.update({a: copy.deepcopy(DEF[a]) for a in PK})
        S.update(M.MOD[k].base, med={}, pared=k == "metal", fcol=1, Dp=127 if k in ("metal", "desp") else 76)
        usar(S, "manual")
        tiempos_manual(S)


def repartir(S, R):
    """Inclina las filas poco a poco, desde la fila 1 hasta el ángulo del talud."""
    n, buf = R.nr, R.buf
    i0, f = M.inc_fila(R.p, 0), min(50, 90 - S["ang"])
    v = [M.r(i0 + (f - i0) * i / (n - 1), 1) for i in range(n)]
    S["incs"] = [(S["incs"] or [None])[0], *v[1:n - 1 if buf else n]]
    S["incB"] = v[-1] if buf else None


def buscar_p80(S, R):
    q = M.para_p80(R.p, S["obj"])
    if q:
        S.update(B=q.B, S=q.S, met="")
    return q


def variables_ml(S, R, B=None, SB=None):
    """Variables del diseño para el modelo de P80, con las claves de comun/ml_ui.py. Con B y S/B, las de esa malla: mismo taladro, taco y pasadura.
    None si con esa malla el taladro se queda sin carga."""
    p, t = R.p, R.t
    if B is not None:
        p = p.con(B=B, S=SB * B)
        t = M.taladro(p)
        if t.Q <= 0:
            return None
    e = [(t.Qc, p.col), *([(t.Qf, p.fon)] if t.Qf and p.fon else [])]
    w = lambda k: sum(q * x[k] for q, x in e) / sum(q for q, _ in e)
    s = [f.s for f in R.fam.out if f.s and f.s > 0]
    return dict(B=p.B, S=p.S, SB=p.S / p.B, d_mm=p.D, d_pulg=p.D / 25.4, d_m=p.D / 1000, Hb=p.H, H=t.L, Lt=p["T"], J=p.J, Lc=t.l, q=t.Q / t.l, Q=t.Q, K=t.CE, Kt=t.fc,
                HB=p.H / p.B, BD=p.B / p.D * 1000, TB=p["T"] / p.B, JB=p.J / p.B, RMR=S["rmr"], RMR76=None if S["rmr"] is None else max(S["rmr"] - 5, 0), GSI=S["gsi"], UCS=p.ucs, rho_r=p.sg, Vp=p.vp, Vp_km=p.vp / 1000,
                E=p.E, st=p.st, BI=M.lilly(p), XB=1.45 / (sum(1 / x for x in s) / 3) if s else None, VOD=w("vod"), VOD_km=w("vod") / 1000, rho_e=w("rho"), RWS=t.rws, nf=p.nf, trb=p.trb, trf=p.trf)


class DemoML:
    """Sustituto de DEMOSTRACIÓN del modelo de P80 en banco: Kuz-Ram con una deformación inventada. No usar para diseño real."""
    feature_names_in_ = ["B", "S", "d_mm", "K", "Q", "RWS", "BI"]

    def __init__(self, n=1.3):
        self.n = n

    def predict(self, X):
        return [.12 * r.BI * r.K ** -.8 * r.Q ** (1 / 6) * (115 / r.RWS) ** (19 / 30) * (math.log(5) / math.log(2)) ** (1 / self.n) * (1 + .06 * math.sin(r.B)) for r in X.itertuples()]


def cerrar_malla(S, R):
    """Cierra el espaciamiento hasta que los taladros crucen los bloques. Devuelve el mensaje."""
    b = M.bloque(R.fam.out, S["S"], S["Mb"])
    if not b:
        return "Falta el espaciamiento de las juntas."
    m, l, c = max(b.Js * .95, S["Mb"]), 20 * S["D"] / 1000, S["S"] / S["B"]
    if S["S"] <= m:
        return "El espaciamiento ya es menor que la separación de juntas o que el bloque admisible."
    s = max(m, l * c)
    S.update(S=math.floor(s * 10) / 10, B=math.floor(s / c * 10) / 10, met="")
    t = f"Malla de {fx(S['B'])} × {fx(S['S'])} m"
    return (f"{t}, el límite de 20 diámetros. Para llegar a {fx(m)} m hace falta menor diámetro." if s > m
            else f"{t}, con todos los bloques cruzados por taladros.")


def ejemplo_estructuras(S):
    s, J = 11, []

    def u():
        nonlocal s
        s = s * 16807 % 2147483647
        return s / 2147483647 - .5
    for d, a, n, e, w in ((74, 95, 18, 2.4, 16), (58, 200, 15, 1.6, 16), (12, 330, 9, 1.9, 60)):
        for _ in range(n):
            J.append(dict(d=int(M.r(max(1, min(89, d + u() * 14)), 0)), a=int(M.r((a + u() * w + 360) % 360, 0)),
                          s=M.r(e * (1 + u() * .5), 1), ap=.4))
    S.update(jun=J, fal=[dict(n="Falla A", d=62, a=205, e=.6, x=15, y=30, r=3, phi=18)], az=180)


# ---------------------------------------------------------------- cálculo completo
def calcular(S):
    fam = M.familias([N(j) for j in S["jun"]], S["cono"])
    li = M.lilly_de(fam.out, S["az"]) if S["autoL"] else None     # las familias mandan sobre RMD, JPS y JPO
    if li and not S["lm"]:
        S["lm"] = [S["rmd"], S["jps"], S["jpo"]]
    if not li and S["lm"]:
        S["rmd"], S["jps"], S["jpo"] = S["lm"]
        S["lm"] = None
    if li:
        S.update({k: li[k] for k in ("rmd", "jps", "jpo") if li[k] is not None})
    m = M.MOD[S["mod"]]
    if m.aux:
        return N(aux=True, ok=False, fam=fam, li=li, p=N(F=[]))
    p = parametros(S)
    t = M.taladro(p)
    R = N(p=p, t=t, li=li, fam=fam, ok=bool(p.filas) if p.filas is not None else t.Q > 0 and t.l > 0)
    if not R.ok:
        return R
    R.hs = hs = M.malla(p)
    R.nr, R.buf = max(h.r for h in hs) + 1, any(h.buf for h in hs)
    pr = [h for h in hs if not h.buf]

    def mm(f):
        return sum(f(h) for h in pr) / len(pr)
    V, Q, pk = mm(lambda h: h.t.V), mm(lambda h: h.t.Q), p
    R.kgm3 = Q / V
    if Q <= 0:
        R.ok = False
        return R
    if p.filas is not None or any(h.t.cortes or h.t != t for h in pr):
        g = {k: mm(lambda h: h.t[k]) for k in ("L", "lc", "lf", "Qc", "Qf", "l", "MJ")}
        R.t = t.con(**g, V=V, Q=Q, CE=Q / V, fc=Q / V / p.sg, fe=g["MJ"] / V / p.sg, ra=V / g["L"],
                    prom=p.filas is not None or any(h.t.cortes or h.inc != pr[0].inc for h in pr))
        if p.filas is not None:
            pk = p.con(B=mm(lambda h: h.B), S=mm(lambda h: h.S), H=mm(lambda h: h.H))
    R.nc = sum(1 if h.t.cargas is None else h.t.cargas for h in hs)
    R.pc = M.contorno(p, hs)
    R.todos = hs + R.pc
    R.tap = sum(1 for h in R.todos if h.t.aire)
    R.sq = M.tiempos(hs, p, R.pc)
    R.k, R.kz, R.bi = M.kuzram(pk, R.t), m.kz is not False, M.lilly(p)
    R.xp, R.sj = None, None
    R.gr = R.k if R.kz or S["mod"] == "prevol" else M.curva_filas(p, hs) if S["mod"] == "rampa" else M.curva_escollera(p.ucs, p.sg)
    if R.kz:                                                     # separación media: la de las familias mapeadas o la que corresponde a JPS
        s = [f.s for f in R.fam.out if f.s and f.s > 0] if R.get("fam") else []
        R.sj = sum(s) / len(s) if s else {10: .05, 20: .5}.get(p.jps)
        R.dtl = M.retardo([h for h in hs if not h.buf])
        R.xp = M.xpfrag(pk.B, pk.S, pk.H, p.inc or 0, R.t.CE, R.t.MJ / R.t.Q, p.ucs, p.E, p.vp, R.dtl, R.sj, min(1., p.jpo / 40))
    R.ppv, R.lim = M.ppv(S["dist"], R.sq.mic, S["Kv"], S["nv"]), M.limite(S["nor"], S["frec"])
    R.wm, R.proy = M.wmax(S["dist"], R.lim, S["Kv"], S["nv"]), M.proyeccion(S["D"], t.CE)
    R.Qc, R.Qf, R.V, R.m = (sum(h.t[k] for h in hs) for k in ("Qc", "Qf", "V", "L"))
    R.ton = R.V * S["sg"]
    if R.pc:
        h, n = R.pc[0], len(R.pc)
        R.pre = N(S=h.S, L=h.t.L, Q=h.t.Q, ql=h.t.Q / (h.t.L - h.t.T), n=n, m=n * h.t.L, kg=n * h.t.Q,
                  e=p.col.n if p.adPre else "Explosivo encartuchado para precorte", u=S["pc"] if p.adPre else S["pf"])
    q = R.pre or N(m=0, kg=0, n=0, u=0)
    R.co = N(per=(R.m + q.m) * S["pD"], col=R.Qc * S["pc"], fon=R.Qf * S["pf"], pre=q.kg * q.u, tap=R.tap * S["pt"],
             ini=(R.nc + q.n) * S["pi"])
    R.co.tot = sum(R.co.values())
    R.ust = R.co.tot / R.ton
    R.vp = S["vpen"] or (M.bauer(p) if 103 <= S["ucs"] <= 345 and S["D"] >= 165 else math.nan)
    R.hp = ((R.m + q.m) / R.vp + (len(hs) + q.n) * S["tm"] / 60) / (S["ut"] / 100)
    return R


# ---------------------------------------------------------------- resúmenes y avisos
def resumen_modulo(S, R):
    """Datos propios del tipo de voladura, como pares (texto, valor)."""
    p, t, s, D, k, md = R.p, R.t, N(S), S["D"] / 1000, M.clase(S["ucs"]), S["mod"]
    if md == "metal":
        n = 0 if s.ucs < 70 else 1 if s.ucs <= 180 else 2
        return [("Altura de banco usual para este diámetro", f"{fx([52, 44, 37][n] * D)} m"),
                ("Altura que alcanza la excavadora", f"{fx(10 + .57 * (s.Cc - 6))} m"), ("Relación H/B", fx(s.H / s.B))]
    if md == "desp":
        v = M.lanza(s.B, p)
        return [("Velocidad de salida estimada", f"{fx(v.V)} m/s"), ("Alcance a nivel del piso", f"{fx(v.d1, 0)} m"),
                ("Alcance desde la cresta", f"{fx(v.d2, 0)} m"), ("Ancho recomendado del hueco", f"{fx(s.H, 0)} a {fx(1.25 * s.H, 0)} m"),
                ("Relleno sobre el mineral", f"{fm(-s.J)} m"), ("Burden reducido", f"{fx(s.B / math.sqrt(t.qc), 2)} m/(kg/m)½")]
    if md == "rampa":
        return [("Longitud proyectada", f"{fx(p.rp.LD, 0)} m"), ("Filas", str(len(p.filas))), ("Taladros", str(len(R.hs))),
                ("Burden, de la primera a la última fila", f"{fm(p.filas[0].B)} a {fm(p.filas[-1].B)} m")]
    if md == "cantera":
        return [("Relación H/B", fx(s.H / s.B) + (", conviene más de 2" if s.H / s.B < 2 else ""))]
    if md == "escollera":
        q = [50, 25, 15, 10] if s.ucs >= 100 else [30, 20, 25, 25]
        return [*zip(("Bloques de más de 3 t", "Bloques de 1 a 3 t", "Bloques de 50 a 200 kg", "Finos"), (f"{v} %" for v in q)),
                ("Carga en el plano de corte", f"{fx(t.Q / (s.S * t.L) * 1000, 0)} g/m²"), ("Taco intermedio", "1 m")]
    if md == "trinchera":
        return [("Regla aplicada", "H mayor que 100 D: tabla 21.3" if s.H > .1 * s.D else "H menor que 100 D: por consumo específico"),
                ("Diámetro máximo sugerido, H/60", f"{fx(s.H / 60 * 1000, 0)} mm")]
    if md == "ladera":
        return [("Consumo de diseño", f"{fx(M.TT.CE[k], 2)} kg/m³"), ("Zapateras: separación", f"{fm(3 * math.sqrt(D * s.Lz))} m"),
                ("Zapateras: filas", "1" if s.H < 5 else "2" if s.H <= 8 else "3 o más")]
    if md == "zanja":
        return [("Líneas a lo ancho", str(s.nt)), ("Separación entre líneas", f"{fm(s.S)} m" + (f", laterales a {fm(.8 * s.S)} m" if s.nt == 4 else "")),
                ("Consumo recomendado", f"{fx(M.ce_zanja(p, s.nt), 2)} kg/m³"), ("Consumo del diseño", f"{fx(R.kgm3, 2)} kg/m³"),
                ("Diámetro recomendado", "32 a 45 mm" if s.AZ < 1 and s.H < 1.5 else "50 a 65 mm")]
    if md == "nivel":
        return [("Diámetro orientativo, H/60", f"{fx(max(s.H, s.Hf) / 60 * 1000, 0)} mm"), ("Consumo de diseño", f"{fx(M.TT.CE[k], 2)} kg/m³"),
                ("Burden, primera y última fila", f"{fm(p.filas[0].B)} y {fm(p.filas[-1].B)} m")]
    if md == "cimen":
        return [("Consumo de diseño", f"{fx(M.TT.CEc[k], 2)} kg/m³"), ("Separación en el cuele", f"{fm(p.filas[0].S)} m"),
                ("Largo del fondo excavado", f"{fx(2 * ((s.nf - .5) * s.B / M.cosd(s.inc) + .15))} m")]
    m = M.MAQ[int(s.maq)]
    return [("Vp máxima para este equipo", f"{fx(m.vp, 0)} m/s"), ("Consumo de diseño", f"{fx(m.ce * 1000, 0)} g ANFO/m³"),
            ("Altura de tongada", "2 a 4 m" if m.ch else "10 a 15 m"), ("Diámetro", "50 a 125 mm" if m.ch else "125 a 250 mm")]


def distancias_filas(S, R):
    """[(fila, ángulo desde la vertical, distancia arriba, distancia al piso)] respecto a la fila anterior."""
    p, o = R.p, []
    for i in range(R.nr):
        h = next(h for h in R.hs if h.r == i)
        o.append(("Buffer" if h.buf else f"Fila {i + 1}" + ("" if i else ", a la cara"), h.inc, h.gs if i else h.x,
                  h.gp if i else h.x + S["H"] * (M.cot_cara(p) - math.tan(M.rad(h.inc)))))
    if R.pc and M.ang_precorte(p) > 0:
        o.append(("Precorte", 90 - M.ang_precorte(p), R.pc[0].x - R.hs[-1].x, S["dbp"] * S["B"]))
    return o


def roturas_diseno(S, R):
    """Roturas que podrían formar las juntas mapeadas con el talud final del diseño."""
    P = planos_talud(S, R)
    if not P:
        return None
    k = M.cinematica(P, S["az"], S["ang"], S["H"], S["sg"] * 9.81, S["cap"], S["fso"])
    return ", ".join(pl(len(k[a]), n) for a, n in (("plano", "plano"), ("cuna", "cuña"), ("vuelco", "vuelco")) if k[a]) or "ninguna"


def planos_talud(S, R):
    return ([N(n=f.n, d=f.d, a=f.a, phi=S["phj"], c=S["cj"]) for f in R.fam.out]
            + [N(n=f["n"], d=f["d"], a=f["a"], phi=f["phi"], c=0) for f in S["fal"]])


def resumen_contorno(S, R):
    s, o, p, a, q = N(S), [], R.p, next((h for h in R.hs if h.buf), None), R.pre
    if not p.pared:
        return o
    if a:
        o += [("Buffer: malla", f"{fm(s.bfB * s.B)} × {fm(s.bfS * s.S)} m"),
              ("Buffer: taladros y carga", f"{sum(1 for h in R.hs if h.buf)} de {fx(a.t.Q, 1 if a.t.Q < 20 else 0)} kg, sin pasadura")]
        if a.t.aire:
            o.append(("Buffer: cámara de aire", f"{fx(a.t.aire.a)} a {fx(a.t.aire.b)} m"))
    if q:
        o += [("Precorte: taladros", f"{q.n} cada {fm(q.S)} m"), (f"Precorte: longitud a {gr(M.ang_precorte(p))}°", f"{fx(q.L)} m"),
              ("Precorte: carga", f"{fx(q.Q)} kg por taladro, {fx(q.ql, 2)} kg/m")]
        if R.pc[0].t.aire:
            o.append(("Precorte: cámara de aire", f"{fx(R.pc[0].t.aire.a)} a {fx(R.pc[0].t.aire.b)} m"))
        o.append(("Precorte: carga por retardo", f"{fx(R.sq.mp, 0)} kg"))
    k = roturas_diseno(S, R)
    if k:
        o.append(("Roturas posibles con tus juntas", k))
    return o


# ---------------------------------------------------------------- agua en los taladros
MARGEN = .5                                                       # m de explosivo resistente sobre el agua (criterio propio)
REEMPLAZO = dict(anfo="emu", ha37="ha73", ha55="ha73")


def agua_mal(S, R):
    """[(texto, grave)] sobre los explosivos de producción con el agua declarada."""
    if not S.get("agua"):
        return []
    e = {q.n: q for h in R.todos if not h.pc for q in [s.e for s in h.t.segs]} if S["agua"] != "est" else \
        {s.e.n: s.e for h in R.todos if not h.pc for s in h.t.segs if s.b > h.t.L - S["hw"] + .05}
    o = []
    for n, q in e.items():
        if q.agua < 1:
            o.append((f"{n} queda en contacto con el agua y no la resiste." + (" Carga y dispara enseguida, o cambia de explosivo." if S["agua"] == "hum" else " En pruebas en tubo, con 150 mm de agua ninguna mezcla con 40 % o menos de "
                      "emulsión detonó con el cebo al fondo (Schettler y Brashear, 1996)."), S["agua"] != "hum"))
        elif q.agua == 1 and S["agua"] != "hum":
            o.append((f"{n} aguantó una hora en agua en las pruebas de Schettler y Brashear (1996). Si va a esperar días, usa 70/30 o emulsión.", False))
        if q.agua and q.rho <= 1 and S["agua"] == "est":
            o.append((f"{n} flota: pesa {fx(q.rho, 2)} g/cm³.", True))
    return o


def con_agua(S, combinada=False):
    """Copia del diseño con explosivos aptos y la malla recalculada. combinada: emulsión en el tramo con agua y el explosivo actual arriba."""
    T = copy.deepcopy(S)
    if combinada:
        T["fon"] = "emu"
        met = T["met"]
        if met:
            usar(T, met)
        T["lf"] = M.r(max(T["lf"], T["hw"] + MARGEN), 1)
        T["met"] = ""
        return T
    T["col"] = REEMPLAZO.get(T["col"], T["col"])
    if T["fon"]:
        T["fon"] = REEMPLAZO.get(T["fon"], T["fon"])
    usar(T, T["met"] or "manual")
    return T


def fila_agua(nombre, S):
    R = calcular(S)
    if not R.ok:
        return None
    t = R.t
    pre = lambda k: S["pf"] if k in ("emu", "ha73") else S["pc"]
    c = (S["pD"] * t.L + t.Qc * pre(S["col"]) + t.Qf * pre(S["fon"] or "anfo")) / t.V
    return {"Caso": nombre, "Columna": R.p.col.n, "Fondo": R.p.fon.n if R.p.fon else "", "B × S (m)": f"{fm(R.p.B)} × {fm(R.p.S)}", "Carga de fondo (m)": round(t.lf, 1), "kg por taladro": round(t.Q, 1),
            "Consumo (kg/m³)": round(R.kgm3, 2), "Energía (MJ/m³)": round(t.MJ / t.V, 2), "Perforación (m/m³)": round(t.L / t.V, 3), "Perforación y explosivo (US$/m³)": round(c, 2)}


def avisos_diseno(S, R):
    """[(texto, es_grave)]"""
    s, p, a, D, m = N(S), R.p, [], S["D"] / 1000, M.MOD[S["mod"]]

    def x(c, t, g=False):
        if c:
            a.append((t() if callable(t) else t, bool(g)))
    U = dict(D=("Diámetro", "mm", 0), H=("Altura", "m", 1), inc=("Inclinación", "°", 0))
    for k, (u, v) in (m.ran or {}).items():
        n, un, d = U[k]
        x(not u <= s[k] <= v, "En trinchera el manual perfora siempre vertical." if u == v else
          f"{n} de {fx(s[k], d)} {un}: este módulo del manual cubre de {fx(u, d)} a {fx(v, d)} {un}.")
    if m.ce:
        x(not m.ce[0] <= R.kgm3 <= m.ce[1], f"Consumo específico de {fx(R.kgm3, 2)} kg/m³, fuera del rango {fx(m.ce[0], 2)} a {fx(m.ce[1], 2)} para este trabajo.", 1)
    T = min(f["T"] for f in p.filas) if p.filas else s.T
    a += agua_mal(S, R)
    if m.Tm:
        x(T / D < m.Tm - .5, f"Taco de {fx(T / D, 0)} diámetros, menos de {m.Tm}: aumentan la onda aérea y las proyecciones.", 1)
    if p.filas is None and not p.sinCara and not p.zan:
        y = M.burden_fila1(p)
        x(y.pie > 1.3 * s.B, f"El burden al pie de la fila 1 llega a {fm(y.pie)} m, {fx(y.pie / s.B)} veces B: riesgo de repié. Inclina los taladros o acerca la fila 1 a la cresta sin invadir la distancia segura del equipo.", 1)
        x(y.cresta < .6 * s.B, f"Solo {fm(y.cresta)} m entre la fila 1 y la cresta: riesgo de proyección por la cara.", 1)
        for i in range(1, R.nr):
            h = next(h for h in R.hs if h.r == i)
            n = "el buffer" if h.buf else f"la fila {i + 1}"
            if h.gs < .45 * h.gp:
                x(True, f"En la superficie, {n} se cruza con la fila {i}. Corrige las inclinaciones." if h.gs <= 0 else
                  f"En la superficie, {n} queda a solo {fm(h.gs)} m de la fila {i}: carga muy junta y riesgo de proyección.", 1)
            else:
                x(h.gs > 1.4 * s.B, f"Entre la fila {i} y {n} hay {fm(h.gs)} m arriba y {fm(h.gp)} m al piso: la parte alta puede salir en bloques. Reparte la inclinación entre las filas.")
        if p.pared and R.pc and M.ang_precorte(p) >= s.ang - .5:
            d = R.pc[0].x - max(h.x for h in R.hs)
            x(d > s.B, f"Entre la última fila y el precorte hay {fm(d)} m arriba y {fm(s.dbp * s.B)} m al pie: esa cuña puede salir en bloques. Inclina {'el buffer' if R.buf else 'la última fila'} en «Inclinación por fila».")
    if p.pared:
        x(s.nf < 2 and p.buf, "Se necesitan al menos dos filas para tener buffer.", 1)
        x(s.nf > 3, f"Son {s.nf} filas contra el talud final; el manual recomienda no más de 3.")
        x(not .33 <= s.dbp <= .5, "El manual pone el precorte entre 0.33 y 0.5 veces B de la última fila.")
        x(s.pre and not 8 <= s.sPre <= 12, f"Precorte a {fx(s.sPre)} diámetros; el manual trabaja entre 8 y 12.")
        if R.pc:
            g, L, d = M.ang_precorte(p), R.pre.L, R.pc[0].x - max(h.x for h in R.hs)
            x(g > s.ang + .5, f"El precorte a {gr(g)}° deja la pared más empinada que el talud de {gr(s.ang)}°. Revisa la estabilidad antes de usarlo.", 1)
            x(0 < g < s.ang - .5, f"El precorte a {gr(g)}° es más tendido que el talud de {gr(s.ang)}°: queda roca por volar entre la última fila y el corte.")
            x(g > 0 and d < .2 * s.B, "El precorte cruza la última fila de taladros. Baja su ángulo o sepáralo más al pie." if d <= 0 else
              f"El precorte pasa a solo {fm(d)} m de la última fila en la superficie.", 1)
            x(g > 0 and L > 3 * s.H, f"A {gr(g)}° el taladro mide {fx(L, 0)} m y empieza {fx(d, 0)} m detrás de la última fila. No es práctico desde la superficie: usa un ángulo mayor, o 0° desde la cara libre.", 1)
            x(0 < g < 45 and L <= 3 * s.H, "Confirma que tu perforadora alcanza esa inclinación.")
            x(g > 0 and (s.lpre or 0) > 0 and s.lpre < s.H / math.sin(M.rad(g or 90)) - .05, "El largo indicado no llega al pie: la parte baja del talud queda sin precorte.", 1)
            x(g == 0, "El precorte horizontal protege el piso, no el talud. Necesita acceso al pie de la cara libre.")
            x(g == 0 and s.J > 0, f"Los taladros con pasadura de {fm(s.J)} m atraviesan el precorte horizontal. Usa pasadura cero o negativa.", 1)
        x(s.pre and s.adel < 90, "El precorte debe salir al menos 90 a 120 ms antes que la producción.", 1)
        x(s.pre and not s.buf and INF[s.mod].pared != "pre", "Hay precorte sin fila buffer: la producción puede dañar el corte.", 1)
    v, t = sum(1 for h in R.hs if h.va), R.hs[0].t
    x(v, f"En {pl(v, 'taladro')} una falla corta la cámara de aire y le quita presión: usa material inerte en lugar de aire.", 1)
    if p.adp and t.ad:
        q = t.ad / (t.ad + t.l)
        x(q > .3, f"El aire ocupa {fx(100 * q, 0)} % de la columna. Sobre 30 % conviene probar primero en pocos taladros.", 1)
        x(p.adp == "med", "La cámara intermedia separa la carga en dos: cada tramo lleva su propio cebo.")
    if s.mod == "rampa":
        x(True, "En las filas someras la carga queda casi en superficie: cubre la voladura y resguarda contra proyecciones.", 1)
    if s.mod == "desp":
        x(M.lanza(s.B, p).V < 15, "Con la fórmula del manual tal como está impresa la salida queda bajo los 15 m/s recomendados. Incluso su propio burden óptimo da ese resultado, así que calíbrala con videos de tus disparos.")
        x(True, "El lanzamiento es intencional: el área de resguardo debe definirse para este tipo de voladura.", 1)
    if s.mod == "escollera":
        x(s.H / s.B < 1, "El burden supera la altura del banco.", 1)
    if s.mod == "zanja":
        x(R.kgm3 > 1.25 * M.ce_zanja(p, s.nt), f"El consumo sale en {fx(R.kgm3, 2)} kg/m³ porque la carga de fondo mínima ya supera lo recomendado. Prueba menor diámetro.", 1)
        x(True, "Zanja confinada: usa protección contra proyecciones si hay viviendas o vías cerca.")
        x(not .8 <= s.AZ <= 3, "El manual trata zanjas de 0.8 a 3 m de ancho.")
    if s.mod == "cimen":
        x(True, "No hay cara libre: el primer anillo abre el hueco en V. Espera más vibración y proyección hacia arriba.")
    if s.mod == "prevol":
        q = M.MAQ[int(s.maq)]
        x(s.vp > q.vp, f"La Vp de {fx(s.vp, 0)} m/s supera los {fx(q.vp, 0)} m/s que la prevoladura permite a este equipo. Usa voladura convencional.", 1)
        x(not q.ch, "La pasadura para diámetros grandes no está en el manual; se usan 8 diámetros.")
    x(s.mod == "metal" and s.D <= 172, "Este diámetro es de cantera: se aplican las tablas de pequeño diámetro.")
    if s.mod in ("metal", "cantera", "trinchera"):
        x(not 20 <= s.B / D <= 40, f"El burden equivale a {fx(s.B / D, 0)} diámetros; lo usual es 20 a 40.", 1)
        x(s.H / s.B < 2, f"H/B = {fx(s.H / s.B)}: banco rígido, con riesgo de repiés y fragmentos gruesos.")
        x(not 1 <= s.S / s.B <= 1.6, f"S/B = {fx(s.S / s.B, 2)}; en banco secuenciado se trabaja entre 1.1 y 1.4.")
        x(s.J / s.B < .2, f"Pasadura de {fx(s.J / s.B, 2)} B. El manual sugiere 0.3 B en roca media.")
    return a


def avisos_secuencia(S, R):
    s, a = N(S), []
    if s.sal == "fila":
        a.append(("El manual dispara así este trabajo: toda la fila a la vez. Revisa la vibración, porque la carga por retardo es alta.", False)
                 if s.mod in ("escollera", "desp", "nivel", "cimen") else ("Toda la fila sale junta: máxima carga por retardo y peor fragmentación.", True))
    else:
        b, c = s.trb / s.B, s.trf / s.trb if s.trb else math.inf
        if not 7 <= b <= 11:
            a.append((f"Entre taladros: {fx(b)} ms por metro de burden. El manual recomienda 7 a 11.", False))
        if not 2 <= c <= 3:
            a.append((f"Entre filas: {fx(c)} veces el retardo entre taladros. El manual recomienda 2 a 3.", False))
    if R.sq.mp > .9 * R.sq.mic:
        a.append(("El precorte define la carga por retardo. Divídelo en grupos con «Taladros de precorte por retardo», en Diseño.", True))
    return a


def avisos_macizo(S, R):
    s, a, b = N(S), [], M.bloque(R.fam.out, S["S"], S["Mb"])
    if R.li:
        g = R.li.g
        q, w = M.salida(g.d, g.a, s.az), M.dif_az(g.a, s.az)
        a.append((f"Familia principal {g.n}, {fx(g.d, 0)}/{fx(g.a, 0)}: forma {fx(q.b, 0)}° con la salida; {q.t}.", q.m))
        if 5 <= g.d < 30:
            a.append((f"{g.n} buza menos de 30° hacia el macizo: el manual aconseja taladros normales al plano, inclinados cerca de {fx(g.d, 0)}°." if w > 135 else
                      f"{g.n} buza menos de 30°: el manual aconseja taladros normales al plano, pero aquí tendrían que inclinarse hacia el macizo. Mantén vertical y vigila el piso.", False))
    if b:
        a.append((f"Juntas cada {fx(b.Js)} m en promedio, Jv {fx(b.Jv)} y RQD {fx(b.rqd, 0)} %: porcentaje de bolos {b.bolos}. "
                  + ("Subir la carga sí mejora la fragmentación." if b.sens else "Subir la carga casi no ayuda; lo que ayuda es cerrar la malla."), b.caso == 4))
    cr, co = [h for h in R.hs if h.fa], [h for h in R.hs if h.t.cortes]
    ra, mo = [h.id for h in R.hs if any(f.ras for f in h.fa)], [h for h in R.hs if h.mov]
    tc = sum(1 for h in R.hs if any(f.t + f.w > 0 and f.t - f.w < s.T for f in h.fa))
    if cr:
        q = f"; en {len(co)} se retiran {fx(sum(h.t.Q0 - h.t.Q for h in co), 0)} kg y se deja material inerte" if co else ""
        a.append((f"{pl(len(cr), 'taladro')} {'cruza' if len(cr) == 1 else 'cruzan'} fallas{q}.", False))
    if ra:
        a.append((f"{', '.join(ra)}: la falla corre casi paralela al taladro. Reubica o cambia la inclinación.", True))
    if tc:
        a.append((f"En {pl(tc, 'taladro')} la falla corta el taco: riesgo de soplado y proyecciones. Alarga el taco o resguarda más área.", True))
    if mo:
        a.append((f"{pl(len(mo), 'taladro')} con la boca corrida fuera de la falla (borde grueso en la planta).", False))
    if s.fal and not cr:
        a.append(("Ninguna falla corta los taladros con la ubicación indicada.", False))
    return a


def auxiliares(S):
    """Módulos sin malla: roca ornamental y taqueo. Devuelve KPI, tabla, avisos y nota."""
    s, a = N(S), []
    if s.mod == "orna":
        e = M.berta(s.oPE, s.orho, s.od / 1000, s.oRT, s.oD / 1000)
        rD, n, gm = e / (s.oD / 1000), math.floor(s.oA / e) + 1, s.orho * math.pi * s.od ** 2 / 4
        g2, g = gm / e, [[80, 150], [40, 80], [30, 60]][int(s.oR)]
        if not 4 <= rD <= 8:
            a.append((f"La separación equivale a {fx(rD)} diámetros; el rango práctico es 4 a 8.", True))
        if g2 < g[0]:
            a.append(("Carga menor que la usual: el corte puede quedar incompleto.", False))
        if g2 > g[1]:
            a.append(("Carga mayor que la usual: riesgo de dañar el bloque.", True))
        if not 25 <= s.oD <= 40:
            a.append(("El manual trabaja con taladros de 25 a 40 mm.", False))
        return N(kpi=[("Separación", f"{fx(e * 100, 0)} cm"), ("Taladros", str(n)), ("Carga", f"{fx(g2, 0)} g/m²"), ("Perforación", f"{fx(n * s.oH, 0)} m")],
                 tabla=[("Separación entre taladros", f"{fx(e, 2)} m"), ("Separación en diámetros", f"{fx(rD)} D"), ("Taladros en el corte", str(n)),
                        ("Metros de perforación", f"{fx(n * s.oH)} m"), ("Carga lineal del cordón", f"{fx(gm)} g/m"),
                        ("Carga por superficie", f"{fx(g2, 0)} g/m²"), ("Rango del manual para esta roca", f"{g[0]} a {g[1]} g/m²")], avisos=a,
                 nota="Todos los taladros se inician a la vez. Deja taladros guía vacíos junto a caras libres y esquinas, y no perfores bajo el plano horizontal.")
    v = M.taqueo(s.qa, s.qb, s.qc, int(s.qe), int(s.qf))
    return N(kpi=[("Volumen", f"{fx(v.V)} m³"), ("Taladros", str(v.n)), ("Longitud mínima", f"{fx(v.L[0])} m"), ("Carga mínima", f"{fx(v.Q[0], 0)} g")],
             tabla=[("Volumen del bolo", f"{fx(v.V, 2)} m³"), ("Taladros", "2, simultáneos" if v.n == 2 else "1"),
                    ("Longitud de cada taladro", f"{fx(v.L[0], 2)} a {fx(v.L[1], 2)} m"), ("Carga total del bolo", f"{fx(v.Q[0], 0)} a {fx(v.Q[1], 0)} g"),
                    ("Carga por taladro", f"{fx(v.Q[0] / v.n, 0)} a {fx(v.Q[1] / v.n, 0)} g")],
             avisos=[("El taqueo lanza fragmentos lejos en cualquier dirección: resguarda el área como en una voladura.", True)],
             nota="Perfora paralelo a la dimensión mayor y pon taco en todos los casos. Un martillo hidráulico evita el explosivo cuando los bolos son pocos.")


# ---------------------------------------------------------------- taladros, pedido y archivos
def tramos(h):
    o = []
    for s in h.t.segs:
        if o and s.a - o[-1][1] < .01:
            o[-1][1] = s.b
        else:
            o.append([s.a, s.b])
    return o


def instrucciones(h):
    o = [f"{f.n} corre casi paralela al taladro: reubicarlo" if f.ras else f"{f.n} entre {fx(max(0, f.t - f.w))} y {fx(min(h.t.L, f.t + f.w))} m" for f in h.fa]
    if h.t.aire:
        o.append(f"Aire de {fx(h.t.aire.a)} a {fx(h.t.aire.b)} m, con tapón")
    if h.pc and not h.t.aire:
        o.append(f"Carga desacoplada de {fx(h.t['T'])} a {fx(h.t.L)} m")
    if h.t.cortes:
        o.append("Cargar solo " + " y ".join(f"{fx(a)} a {fx(b)} m" for a, b in tramos(h)) + ", cada tramo con su cebo; lo demás, material inerte"
                 if h.t.segs else "No cargar")
    if h.mov:
        o.append(f"Boca corrida {fx(h.mov)} m")
    return o


def tipo(h):
    return "precorte" if h.pc else "buffer" if h.buf else "produccion"


def medida(S, h):
    return N(S["med"].get(h.id, {}))


def pedido(R):
    o, q = {}, R.pre or N(n=0, kg=0)
    for n, v, u in ((R.p.col.n, R.Qc, "kg"), (R.p.fon.n if R.p.fon else "", R.Qf, "kg"), (q.e, q.kg, "kg"),
                    ("Tapón para cámara de aire", R.tap, "und"), ("Conjunto de iniciación", R.nc + q.n, "und")):
        if v > 0:
            o[n] = dict(insumo=n, cantidad=math.ceil(o.get(n, {}).get("cantidad", 0) + v), unidad=u)
    return list(o.values())


def a_json(S, R):
    """Mismo esquema que la app HTML, para poder abrir aquí los diseños hechos en ella."""
    s, p, q, r = N(S), R.p, R.pre, M.r

    def tal(h):
        m = medida(S, h)
        return dict(id=h.id, tipo=tipo(h), inclinacion=r(math.degrees(math.atan2(abs(h.hx), h.hz)), 1),
                    aire_m=[r(h.t.aire.a, 2), r(h.t.aire.b, 2)] if h.t.aire else None, fila=h.r + 1, x=r(h.y, 2), y=r(h.x, 2),
                    longitud=r(h.t.L, 2), kg_diseno=r(h.t.Q, 1), ms=h.ms, longitud_medida=m.l or None, agua_m=m.w or 0, cargado=bool(m.c),
                    kg_recalculado=r(M.control(h, p, m).kg, 1),
                    fallas=[dict(falla=f.n, desde=r(f.t - f.w, 2), hasta=r(f.t + f.w, 2), paralela=f.ras) for f in h.fa],
                    tramos_carga=[[r(a, 2), r(b, 2)] for a, b in tramos(h)])
    o = dict(
        esquema="mineria-apps/v1", app="pyv-superficie", tipo_voladura=dict(clave=s.mod, nombre=INF[s.mod].n, referencia=INF[s.mod].r),
        id_labor=s.id, fecha=datetime.now().isoformat(timespec="seconds"),
        macizo=dict(ucs=s.ucs, densidad=s.sg, vp=s.vp, e=s.E, st=s.st, rmr=s.rmr or None, gsi=s.gsi or None, bi_lilly=R.bi),
        voladura=dict(
            diametro_mm=s.D, altura_banco=s.H, inclinacion=s.inc,
            inclinacion_filas=None if p.filas is not None else [next(h.inc for h in R.hs if h.r == i) for i in range(R.nr)],
            burden=s.B, espaciamiento=s.S, taco=s.T, pasadura=s.J, explosivo_columna=p.col.n, explosivo_fondo=p.fon.n if p.fon else None,
            kg_taladro=r(R.t.Q, 1), factor_carga_kg_t=r(R.t.fc, 3), factor_energia_mj_t=r(R.t.fe, 3), vod=p.col.vod,
            p80_cm_kuzram=r(R.k.p80, 1) if R.kz else None, x50_cm_kuzram=r(R.k.x50, 1) if R.kz else None, p20_cm_kuzram_finos=r(R.k.p20, 1) if R.kz else None, consumo_kg_m3=r(R.kgm3, 3),
            kg_por_retardo=r(R.sq.mic, 1), ppv_mm_s=r(R.ppv, 2), distancia_m=s.dist),
        contorno=dict(
            angulo_talud=s.ang if p.pared else None, angulo_cara=s.cara or None,
            buffer=dict(burden=r(s.bfB * s.B, 2), espaciamiento=r(s.bfS * s.S, 2), factor_consumo=s.bfQ) if R.buf else None,
            precorte=dict(angulo=M.ang_precorte(p), diametro_mm=s.Dp, espaciamiento=r(q.S, 2), longitud=r(q.L, 2), kg_taladro=r(q.Q, 1),
                          camara_aire=bool(p.adPre), adelanto_ms=s.adel) if q else None),
        camara_aire_produccion=dict(posicion=s.adp, largo_m=s.ad) if p.adp else None,
        taladros=[tal(h) for h in R.todos],
        estructuras=dict(
            salida_azimut=s.az, juntas=[dict(buzamiento=j["d"], direccion_buzamiento=j["a"], espaciamiento_m=j["s"] or None, abertura_mm=j["ap"] or None) for j in s.jun],
            familias=[dict(nombre=f.n, buzamiento=r(f.d, 1), direccion_buzamiento=r(f.a, 1), datos=f.N, fisher_k=r(f.K, 1) if math.isfinite(f.K) else None,
                           espaciamiento_m=r(f.s, 2) if f.s > 0 else None, friccion=s.phj) for f in R.fam.out],
            fallas=[dict(nombre=f["n"], buzamiento=f["d"], direccion_buzamiento=f["a"], espesor_m=f["e"], relleno=M.ABS[f["r"]][0], absorcion=M.ABS[f["r"]][1],
                         friccion=f["phi"], x_m=f["x"], y_m=f["y"]) for f in s.fal]),
        pedido_almacen=pedido(R), entradas={k: v for k, v in S.items() if k not in ("med", "por")})
    return json.dumps(o, ensure_ascii=False, indent=1)


def a_csv(S, R):
    f = io.StringIO()
    w = csv.writer(f, delimiter=";", lineterminator="\n")
    w.writerow(["Taladro", "Tipo", "Fila", "X (m)", "Y (m)", "Longitud (m)", "Medida (m)", "Agua (m)", "kg diseño", "kg recalculado", "ms", "Cargado", "Observación"])

    def c(v, d):
        return f"{v:.{d}f}".replace(".", ",") if v else ""
    for h in R.todos:
        m = medida(S, h)
        k = M.control(h, R.p, m)
        w.writerow([h.id, tipo(h).replace("produccion", "producción"), h.r + 1, c(h.y, 2) or "0,00", c(h.x, 2) or "0,00", c(h.t.L, 2), c(m.l, 2), c(m.w, 1),
                    c(h.t.Q, 1) or "0,0", c(k.kg, 1) or "0,0", str(h.ms).replace(".", ","), "sí" if m.c else "no", " | ".join(instrucciones(h) + k.av)])
    return "\ufeff" + f.getvalue()


def reporte(S, R):
    s, p, q = N(S), R.p, R.pre
    incs = [gr(next(h.inc for h in R.hs if h.r == i)) for i in range(R.nr)]
    o = [f"VOLADURA {s.id}", f"Tipo: {INF[s.mod].n} ({INF[s.mod].r})", f"Roca: {fx(s.ucs, 0)} MPa, {fx(s.sg, 2)} t/m³, BI {fx(R.bi, 0)}",
         f"Taladro: Ø {fx(s.D, 0)} mm, banco {fx(s.H)} m, longitud {fx(R.t.L)} m, inclinación " + (f"por fila {' / '.join(incs)}°" if len(set(incs)) > 1 else f"{incs[0]}°"),
         f"Malla: {fx(s.B)} × {fx(s.S)} m, {R.nr} filas, {len(R.hs)} taladros", f"Taco {fx(s.T)} m, pasadura {fx(s.J)} m",
         f"Carga: {fx(R.t.Q, 0)} kg/taladro, {fx(R.kgm3, 2)} kg/m³, {fx(R.t.fc, 2)} kg/t"]
    if p.pared:
        l = f"Talud final a {fx(s.ang, 0)}°."
        if R.buf:
            l += f" Buffer {fm(s.bfB * s.B)} × {fm(s.bfS * s.S)} m, {fx(next(h for h in R.hs if h.buf).t.Q, 0)} kg."
        if q:
            l += f" Precorte: {q.n} taladros de {fx(s.Dp, 0)} mm a {gr(M.ang_precorte(p))}° cada {fm(q.S)} m, {fx(q.L)} m, {fx(q.Q)} kg{' al fondo con cámara de aire' if p.adPre else ''}, {fx(s.adel, 0)} ms antes."
        o.append(l)
    if p.adp and R.hs[0].t.aire:
        o.append(f"Cámara de aire en producción: {fx(R.hs[0].t.aire.a)} a {fx(R.hs[0].t.aire.b)} m")
    o.append(f"Secuencia: {fx(s.trb, 0)} ms entre taladros, {fx(s.trf, 0)} ms entre filas; {fx(R.sq.mic, 0)} kg por retardo (8 ms)")
    if R.kz:
        o.append(f"P80 {fx(R.k.p80, 0)} cm, X50 {fx(R.k.x50, 0)} cm (Kuz-Ram), P20 {fx(R.k.p20, 0)} cm (con finos de Lownds)")
    o += [f"PPV {fx(R.ppv)} mm/s a {fx(s.dist, 0)} m; límite {fx(R.lim)} mm/s", f"Volumen {fx(R.V, 0)} m³, {fx(R.ton, 0)} t; costo US$ {fx(R.ust, 2)}/t",
          "Insumos: " + "; ".join(f"{a['insumo']} {fx(a['cantidad'], 0)} {a['unidad']}" for a in pedido(R))]
    if s.jun or s.fal:
        o.append("Familias: " + (", ".join(f"{f.n} {fx(f.d, 0)}/{fx(f.a, 0)}" for f in R.fam.out) or "sin definir") + ". Fallas: "
                 + ("; ".join(f"{f['n']} {fx(f['d'], 0)}/{fx(f['a'], 0)}, {fx(f['e'])} m" for f in s.fal) or "ninguna"))
        o += [f"{h.id}: {'. '.join(instrucciones(h))}" for h in R.hs if h.fa]
    return "\n".join(o + ["Observaciones: " + (" ".join(a[0] for a in avisos_diseno(S, R)) or "ninguna"), FIRMA])


# ---------------------------------------------------------------- abrir archivos
def _num(v):
    if isinstance(v, bool) or v is None:
        return math.nan
    try:
        return float(str(v).replace(",", "."))
    except ValueError:
        return math.nan


def _ok(j):
    return 0 <= j["d"] <= 90 and 0 <= j["a"] <= 360


def limpiar_juntas(filas):
    """filas: [(buzamiento, dirección, espaciamiento, abertura)]. Omite las que no cumplen el rango."""
    o = []
    for f in filas:
        d, a, s, ap = ([_num(v) for v in f] + [math.nan] * 4)[:4]
        if _ok(dict(d=d, a=a)):
            o.append(dict(d=d, a=a, s=s if s > 0 else 0, ap=ap if ap > 0 else 0))
    return o[:1500]


def limpiar_fallas(filas):
    """filas: [dict(n, d, a, e, x, y, r, phi)]"""
    o = []
    for f in filas:
        q = {k: _num(f.get(k)) for k in ("d", "a", "e", "x", "y", "phi")}
        if _ok(q) and 0 < q["e"] <= 20 and math.isfinite(q["x"]) and math.isfinite(q["y"]):
            n = f.get("n")
            n = str(n).strip()[:16] if isinstance(n, str) and n.strip() else f"F{len(o) + 1}"
            r = f.get("r")
            o.append(dict(q, n=n, r=int(r) if r in (0, 1, 2, 3) else 3, phi=q["phi"] if 0 < q["phi"] < 80 else 20))
    return o[:12]


def abrir(texto):
    """Reconstruye un diseño completo desde el JSON de esta app o de la app HTML."""
    o = json.loads(texto)
    e = o.get("entradas") if isinstance(o, dict) else None
    if not isinstance(e, dict) or e.get("mod") not in M.MOD:
        raise ValueError("El archivo no es un diseño de superficie guardado con RumiRurak.")
    S = nuevo()
    for k, d in DEF.items():
        if k not in e or k in ("jun", "fal", "med", "incs", "lm"):
            continue
        v = e[k]
        if k in LIM:
            v = _num(v)
            if not math.isfinite(v):
                S[k] = d if d is not None else None
                continue
            v = min(max(v, LIM[k][0]), LIM[k][1]) if k not in "BSTJ" else v
            S[k] = int(v) if v == int(v) else v
        elif isinstance(d, bool):
            S[k] = v is True
        elif isinstance(d, str):
            S[k] = str(v)[:80]
        else:
            S[k] = int(_num(v)) if math.isfinite(_num(v)) else d
    for k, ops in dict(col=M.EXP, fon=[*M.EXP, ""], adp=("", "sup", "med", "fon"), sal=("v", "lat", "fila"), nor=("us", "d1", "d2", "d3"), met=[*METODOS, ""], agua=("", "hum", "est", "flu")).items():
        if S[k] not in ops:
            S[k] = DEF[k]
    S["maq"], S["oR"], S["qe"], S["qf"] = min(max(S["maq"], 0), 7), min(max(S["oR"], 0), 2), min(max(S["qe"], 0), 2), min(max(S["qf"], 0), 1)
    S["incs"] = [v if math.isfinite(v) and 0 <= v <= 50 else None for v in map(_num, e.get("incs") or [])]
    S["jun"] = limpiar_juntas([(j.get("d"), j.get("a"), j.get("s"), j.get("ap")) for j in e.get("jun") or []])
    S["fal"] = limpiar_fallas(e.get("fal") or [])
    lm = e.get("lm")
    S["lm"] = [int(v) for v in lm] if isinstance(lm, list) and len(lm) == 3 else None
    for h in o.get("taladros") or []:
        l, w = _num(h.get("longitud_medida")), _num(h.get("agua_m"))
        if l > 0 or w > 0 or h.get("cargado"):
            S["med"][str(h.get("id"))] = dict(l=l if l > 0 else 0, w=w if w > 0 else 0, c=bool(h.get("cargado")))
    return S


def importar_macizo(S, texto):
    """Trae UCS, densidad, Vp, etc. y estructuras desde el JSON de la app geomecánica. Devuelve lo que encontró."""
    import unicodedata
    o, F = json.loads(texto), {}

    def ver(x, n):
        if n > 6 or not isinstance(x, (dict, list)):
            return
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)):
            if isinstance(v, (dict, list)):
                ver(v, n + 1)
            else:
                k = unicodedata.normalize("NFD", str(k)).lower()
                F.setdefault("".join(c for c in k if c.isascii() and c.isalnum() or c == "σ"), v)
    ver(o, 0)
    ok = []
    if "rmr76" in F and "rmr" not in F and "rmr89" not in F and _num(F["rmr76"]) > 0:
        F["rmr89"] = _num(F["rmr76"]) + 5
    A = dict(ucs=("ucs", "sci", "σci", "sigmaci", "resistencia"), sg=("densidad", "sg", "densidadroca", "rho"), vp=("vp",), E=("e", "modulo", "young", "ei"),
             st=("st", "σt", "sigmat", "traccion"), rmr=("rmr", "rmr89"), gsi=("gsi",), hd=("mohs", "dureza"))
    for k, ns in A.items():
        v = next((_num(F[n]) for n in ns if n in F and _num(F[n]) > 0), None)
        if v is None:
            continue
        v = v / 1000 if (k == "sg" and v > 100) or (k == "E" and v >= 1000) else v
        if LIM[k][0] <= v <= LIM[k][1]:
            S[k] = v
            ok.append("densidad" if k == "sg" else k)
    n = next((F[n] for n in ("idlabor", "id", "labor") if isinstance(F.get(n), str)), None)
    if n:
        S["id"] = n[:80]
        ok.append("código")
    q = o.get("estructuras") if isinstance(o, dict) else None
    if isinstance(q, dict):
        def g(x, *ks):
            return next((x[k] for k in ks if x.get(k) is not None), None)
        J = limpiar_juntas([(g(x, "buzamiento", "dip"), g(x, "direccion_buzamiento", "dipdir"), x.get("espaciamiento_m"), x.get("abertura_mm")) for x in q.get("juntas") or []])
        rel = [a[0] for a in M.ABS]
        K = limpiar_fallas([dict(n=x.get("nombre"), d=g(x, "buzamiento", "dip"), a=g(x, "direccion_buzamiento", "dipdir"), e=x.get("espesor_m") or .3, x=x.get("x_m") or 0, y=x.get("y_m") or 0,
                                 r=rel.index(x["relleno"]) if x.get("relleno") in rel else 3, phi=x.get("friccion")) for x in q.get("fallas") or []])
        if J or K:
            S["jun"], S["fal"] = J, K
            ok.append("discontinuidades")
        if 0 <= _num(q.get("salida_azimut")) <= 360:
            S["az"] = _num(q["salida_azimut"])
    if S["met"]:
        usar(S, S["met"])
    return ok


REFERENCIAS = [
    ("Módulos de diseño", "Manual IGME: 20-2 a 20-5, 21-2 a 21-7, 25-9 y 29-2. La carga de la rampa se leyó del ábaco de la figura 21.12. El cuele de cimentación junta los taladros un 30 % para concentrar la carga"),
    ("Otros métodos de burden", "Apéndice del cap. 20"), ("Juntas y salida", "Manual, cap. 17 (tablas 17.3 y 17.4) y 18. Familias por concentración de polos, media axial y K de Fisher"),
    ("Paso de energía por fallas", "Valor medio de la tabla 17.2 del manual: absorbe 10, 30, 60 o 90 %. La PPV baja con la raíz. Es una aproximación, no una simulación de onda"),
    ("Tacos en fallas", "El manual pide retacado intermedio en intercalaciones blandas. El margen, el mínimo de 6 diámetros por tramo y el corrimiento de hasta ¼ de B son criterios prácticos por validar"),
    ("Talud", "Análisis cinemático y equilibrio límite de Hoek y Bray, pernos a 10° bajo la horizontal"), ("Volabilidad y consumo requerido", "Lilly 1986; manual, cap. 18"),
    ("Fragmentación", "Kuz-Ram, Cunningham 1983 y 1987; manual, cap. 32. Se usa 14·B/D: el libro imprime 14·D/B"), ("Langefors", "c̄ = c + 0.05: el libro imprime 0.75, que no empalma con 0.07/B en B = 1.4 m"),
    ("Energía en la sección", "Kleine 1993"), ("Daño", "Holmberg y Persson 1979 y PPVc = σt·Vp/E, con K y α iniciales del simulador"),
    ("Retardos, buffer y precorte", "Manual, cap. 27 y 25-5. El ángulo del precorte es libre, de 0° a 90°"),
    ("Inclinación por fila", "El burden de diseño se mantiene al nivel del piso. Los avisos de 1.4 B entre filas y 1 B al precorte son criterios prácticos por validar"),
    ("Cámaras de aire", "Precorte: técnica ADP de la figura 25.27. Producción: el manual solo menciona separadores de aire; posición y largo son criterio de quien diseña"),
    ("Vibraciones", "Devine; K = 1400 y n = 1.6 son del ejemplo del manual, no de tu mina. Ventana de 8 ms"), ("Límites", "USBM RI 8507 y DIN 4150-3, valores en cimentación"),
    ("Proyecciones", "Lundborg; manual, cap. 34. La recta por consumo se leyó de la figura 34.3"), ("Explosivos", "Valores típicos de densidad, energía, RWS y VOD. Reemplazar por ficha técnica")]
