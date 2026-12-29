"""Fallas y familias en la labor: qué taladros cruzan, qué ajuste se propone y cuánta energía pasa al otro lado.

Ejes: los mismos de cada malla. `Marco` dice cómo pasar las orientaciones geográficas a esos ejes.
- Avance: x = derecha mirando el frente, y = avance (rumbo), z = arriba; origen en el centro del piso.
- Chimenea, pique y slot: x, y = sección, z = eje. El lado y apunta al rumbo; si la chimenea es inclinada sube hacia +y y los
  ejes giran con ella.
- Producción: x = avance de la explotación desde la cara libre (rumbo), z = arriba, y = ancho, positivo a la izquierda mirando +x.

Origen de cada criterio
- Energía que absorbe la discontinuidad: tabla 17.2 del manual de López Jimeno (valor medio de cada tipo). La energía
  se multiplica por (1 − absorción) y la PPV por su raíz. No es una simulación de onda.
- Menos carga en el contorno en zona de falla: 0.12 kg/m en la zona de cizalla frente a 0.20 kg/m en el resto
  (taladros de 41 mm), es decir un factor 0.6. Es el dato de un solo caso.
- Material inerte donde la falla corta la carga: el manual pide retacado intermedio en intercalaciones blandas. El
  margen, el tramo mínimo y las distancias de influencia son criterios prácticos por validar.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from calculos.estructural import ajuste_orientacion_rmr, normal_plano
from core import energy as en
from superficie.motor import ABS

CONTORNO = ("Corona", "Hastiales", "Contorno", "Recorte de techo", "Recorte de hastiales", "Slot: contorno")


@dataclass
class Reglas:
    activas: bool = True
    margen: float = 0.25          # m de material inerte a cada lado de la falla
    tramo_min: float = 6.0        # diámetros; un tramo de carga más corto se retira
    en_cuele: bool = False        # poner material inerte también en el cuele
    dist_contorno: float = 0.60   # m; un taladro de contorno más cerca que esto de la falla se ajusta
    f_contorno: float = 0.60      # factor de carga lineal de esos taladros
    guias: bool = False           # taladros guía sin carga entre los del contorno cercanos a la falla
    ang_paralela: float = 10.0    # °; por debajo, la falla corre casi paralela al taladro


def absorcion(f):
    return ABS[min(max(int(f["r"]), 0), len(ABS) - 1)][1]


def normal_labor(dip, dipdir, rumbo):
    """Normal unitaria del plano en ejes de la labor (derecha, avance, arriba)."""
    n, r = normal_plano(dip, dipdir), math.radians(rumbo)
    return np.array([n[0] * math.cos(r) - n[1] * math.sin(r), n[0] * math.sin(r) + n[1] * math.cos(r), n[2]])


@dataclass(frozen=True)
class Marco:
    """Ejes de una malla. Las funciones de este módulo aceptan un Marco o, para el frente de avance, solo el rumbo."""
    rumbo: float = 0.0
    tipo: str = "avance"                # avance | vertical | produccion
    plano: tuple = (0, 2)               # ejes del dibujo 2D
    giro: float = 0.0                   # rad; chimenea inclinada respecto a la vertical
    corte: float = 0.0                  # anillos inclinados: x avanza corte·z

    @property
    def n(self):
        return 3 - sum(self.plano)

    @property
    def M(self):
        """De (derecha, rumbo, arriba) a los ejes de la malla."""
        if self.tipo == "produccion":
            return np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])
        c, s = (math.cos(self.giro), math.sin(self.giro)) if self.tipo == "vertical" else (1.0, 0.0)
        return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])

    def normal(self, dip, dipdir):
        return self.M @ normal_labor(dip, dipdir, self.rumbo)

    def en_plano(self, v):
        """Componentes de una normal en el plano del dibujo."""
        return np.array([v[self.plano[0]], v[self.plano[1]] + (self.corte * v[self.n] if self.corte else 0.0)])


def marco(m):
    return m if isinstance(m, Marco) else Marco(float(m))


def planos(fallas, rumbo):
    m = marco(rumbo)
    return [dict(f, nv=m.normal(f["d"], f["a"]), p=np.array([f["x"], f["y"], f["z"]], float), ab=absorcion(f))
            for f in fallas]


def lado(f, P):
    return (np.asarray(P, float) - f["p"]) @ f["nv"]


def cruce(h, f, ang_min=10.0):
    """Relación de un taladro con una falla. s = posición del cruce desde la boca; w = medio espesor a lo largo."""
    P0, u = np.array([h.X0, h.Y0, h.Z0]), np.array([h.ux, h.uy, h.uz])
    c, d0, dm = float(f["nv"] @ u), float(lado(f, P0)), abs(float(lado(f, P0 + u * h.L / 2)))
    ang = math.degrees(math.asin(min(1.0, abs(c))))
    o = dict(falla=f["n"], ang=ang, dist=dm, s=None, w=None, paralela=False, cruza=False)
    if ang < ang_min:
        o["paralela"] = dm <= f["e"] / 2 + 0.30
        return o
    s, w = -d0 / c, f["e"] / 2 / abs(c)
    if s + w > 0 and s - w < h.L:
        o.update(s=s, w=w, cruza=True)
    return o


def _restar(cargas, a, b):
    out = []
    for s0, s1, q in cargas:
        for u, v in ((s0, min(s1, a)), (max(s0, b), s1)):
            if v - u > 1e-6:
                out.append((u, v, q))
    return out


def _bloques(cargas, hueco=0.0):
    """Une tramos seguidos: [(desde, hasta)]."""
    o = []
    for a, b, _ in sorted(cargas):
        if o and a - o[-1][1] <= hueco + 1e-6:
            o[-1][1] = max(o[-1][1], b)
        else:
            o.append([a, b])
    return o


def _lista(n):
    return ", ".join(f"T{a}" for a in n[:12]) + ("…" if len(n) > 12 else "")


def ajustar(holes, fallas, rumbo, R: Reglas, previo=None):
    """Devuelve (taladros ajustados, tabla de cambios, avisos). No modifica la malla que recibe.

    previo: factores de carga ya aplicados al contorno por las juntas; no se acumulan, manda el más exigente."""
    H, F, filas, av = holes.copy(), planos(fallas, rumbo), [], []
    if "espaciadores" in H:
        H["espaciadores"] = H["espaciadores"].astype(object)
    paralelos, tacos, cebos, cuele, crater = [], [], 0, [], []
    for i, h in holes.iterrows():
        X = [cruce(h, f, R.ang_paralela) for f in F]
        cargas, nota, tac = list(h.cargas), [], list(h.tacos or [])
        esp = h.get("espaciadores") if "espaciadores" in holes else None
        hueco = max((b - a for a, b in esp), default=0.0) if isinstance(esp, list) else 0.0
        antes = len(_bloques(cargas, hueco))
        for x in X:
            if x["paralela"]:
                paralelos.append((int(h.id), x["falla"]))
                nota.append(f"{x['falla']} casi paralela al taladro: reubicar o cambiar su dirección")
            if not x["cruza"]:
                continue
            a, b = max(0.0, x["s"] - x["w"] - R.margen), min(h.L, x["s"] + x["w"] + R.margen)
            if x["s"] + x["w"] > 0 and x["s"] - x["w"] < h.Lt:
                tacos.append(int(h.id))
            if h.zona == "Cráter":                              # la carga esférica no se parte: se mueve
                if _restar(cargas, a, b) != cargas:
                    crater.append(int(h.id))
                    nota.append(f"{x['falla']} corta la carga esférica a {x['s']:.2f} m: cambia su profundidad")
                continue
            if h.cuele and not R.en_cuele:
                if _restar(cargas, a, b) != cargas:
                    cuele.append(int(h.id))
                    nota.append(f"{x['falla']} corta el cuele a {max(x['s'], 0):.2f} m: sin cambio de carga")
                continue
            nuevo = _restar(cargas, a, b)
            if sum(q * (v - u) for u, v, q in nuevo) < sum(q * (v - u) for u, v, q in cargas) - 1e-9:
                nota.append(f"inerte de {a:.2f} a {b:.2f} m por {x['falla']}")
                tac.append((a, b))
                cargas = nuevo
                if isinstance(esp, list):
                    esp = [(u, v) for u, v in esp if v <= a or u >= b]
        tmin = R.tramo_min * h.d_mm / 1000
        if tac != list(h.tacos or []):
            for a, b in _bloques(cargas, hueco):
                if b - a < tmin - 1e-9:
                    cargas = _restar(cargas, a, b)
                    tac.append((a, b))
                    nota.append(f"tramo de {b - a:.2f} m retirado por corto")
        cerca = [x for x in X if x["dist"] <= R.dist_contorno]
        fj = h.get("f_junta")
        fp = float(fj) if fj is not None and fj == fj else (previo or {}).get("corona" if h.zona == "Corona" else "der" if h.x > 0 else "izq", 1.0)
        fc = min(1.0, R.f_contorno / fp)
        if h.zona in CONTORNO and cerca and fc < 1:
            cargas = [(a, b, q * fc) for a, b, q in cargas]
            nota.append(f"carga × {fc:.2g} por estar a {min(x['dist'] for x in cerca):.2f} m de {cerca[0]['falla']}")
        if not nota:
            continue
        kg = float(sum((b - a) * q for a, b, q in cargas))
        bl = _bloques(cargas, hueco)
        cebos += max(0, len(bl) - max(antes, 1))
        filas.append({"Taladro": int(h.id), "Zona": h.zona, "Antes (kg)": round(h.kg, 2), "Después (kg)": round(kg, 2),
                      "Tramos con carga": len(bl), "Cambio propuesto": "; ".join(nota)})
        H.at[i, "cargas"], H.at[i, "kg"], H.at[i, "tacos"] = cargas, kg, sorted(tac)
        if isinstance(esp, list):
            H.at[i, "espaciadores"] = esp
        if h.kg > 0 and h.n_cart:
            H.at[i, "n_cart"] = int(max(1, round(h.n_cart * kg / h.kg))) if kg > 0 else 0
        H.at[i, "sin_carga"] = bool(h.kg > 0 and kg <= 0)
        if cargas:
            fondo = max(b for _, b, _ in cargas)
            if not any(a <= h.primer_s <= b for a, b, _ in cargas):
                H.at[i, "primer_s"] = max(fondo - 0.12, 0.0)
    if paralelos:
        av.append("La falla corre casi paralela a " + ", ".join(f"T{a}" for a, _ in paralelos[:12]) +
                  ("…" if len(paralelos) > 12 else "") + ": reubica esos taladros o cambia su dirección.")
    if tacos:
        n = sorted(set(tacos))
        av.append(f"La falla corta el taco de {len(n)} taladro(s) ({', '.join(f'T{a}' for a in n[:12])}"
                  + ("…" if len(n) > 12 else "") + "): riesgo de soplado y proyección.")
    if crater:
        av.append(f"La falla corta la carga esférica de {len(crater)} taladro(s) ({_lista(crater)}): sin confinamiento el cráter no rompe igual. "
                  "Sube o baja esas cargas; la app no las cambia.")
    if cuele and marco(rumbo).tipo != "avance":
        av.append(f"La falla corta la carga de {len(cuele)} taladro(s) del cuele ({_lista(cuele)}): puede fallar el arranque. Su carga no se cambia; "
                  "conviene mover la labor, acortar la pega o cargar esos taladros con cartucho a través de la falla.")
    if cebos:
        av.append(f"El material inerte separa la carga: hacen falta {cebos} cebo(s) adicionales, o cordón a todo lo largo, "
                  "para iniciar los tramos superiores.")
    vac = H[H.sin_carga.fillna(False).astype(bool) & (holes.kg > 0)] if "sin_carga" in H else H.iloc[:0]
    if len(vac):
        av.append(f"{len(vac)} taladro(s) quedan sin carga ({', '.join(f'T{a}' for a in vac.id[:12])}): revisa el burden de sus "
                  "vecinos antes de aceptar el ajuste.")
    return H, pd.DataFrame(filas), av


def taladros_guia(holes, fallas, rumbo, R: Reglas):
    """Perforaciones sin carga a media distancia entre taladros de contorno vecinos cercanos a una falla."""
    F, out = planos(fallas, rumbo), []
    C = holes[holes.zona.isin(CONTORNO) & (holes.grupo >= 0 if "grupo" in holes else True)]
    if len(C) < 2 or not F:
        return out
    cx, cz = holes.x.mean(), holes.y.mean()
    C = C.assign(_a=np.degrees(np.arctan2(C.y - cz, C.x - cx)) % 360).sort_values("_a")
    L = [r for _, r in C.iterrows()]
    lim = 1.6 * np.nanmax([np.nanmax(C.S.to_numpy(float)), 0.3])
    for a, b in zip(L, L[1:] + L[:1]):
        if math.hypot(a.x - b.x, a.y - b.y) > lim:
            continue
        P0 = np.array([(a.X0 + b.X0) / 2, (a.Y0 + b.Y0) / 2, (a.Z0 + b.Z0) / 2])
        u = np.array([a.ux + b.ux, a.uy + b.uy, a.uz + b.uz])
        u /= np.linalg.norm(u)
        Lh = min(a.L, b.L)
        if min(abs(float(lado(f, P0 + u * Lh / 2))) for f in F) <= R.dist_contorno:
            out.append(dict(x=(a.x + b.x) / 2, y=(a.y + b.y) / 2, d_mm=a.d_mm, X0=P0[0], Y0=P0[1], Z0=P0[2], ux=u[0], uy=u[1], uz=u[2], L=Lh))
    return out


def mover_cuele(centro, medio, L, fallas, rumbo, lim, holgura=0.20):
    """Posición horizontal del cuele, la más próxima a la actual, que lo aleja de todas las fallas en toda su longitud.

    Devuelve (libre ahora, x propuesta o None)."""
    F = planos(fallas, rumbo)
    ys = np.linspace(0, L, 7)

    def libre(x):
        for f in F:
            need = f["e"] / 2 + holgura
            for z in (centro[1] - medio, centro[1], centro[1] + medio):
                d = [lado(f, (x + s * medio, y, z)) for y in ys for s in (-1, 0, 1)]
                if min(d) < need - 1e-6 and max(d) > -need + 1e-6:
                    return False
        return True
    if libre(centro[0]):
        return True, None
    xs = sorted(np.arange(-lim, lim + 1e-9, 0.05), key=lambda x: abs(x - centro[0]))
    return False, next((round(float(x), 2) for x in xs if libre(x)), None)


def en_el_eje(f, eje=2):
    """Coordenada donde la falla corta el eje de la labor, o None si corre casi paralela a él."""
    return float(f["nv"] @ f["p"] / f["nv"][eje]) if abs(f["nv"][eje]) > 0.05 else None


def traza(f, y, x0, x1, z0, z1, m=None):
    """Traza de la falla en el plano del dibujo (posición y sobre su normal), recortada al recuadro: [(x, z), (x, z)] o None."""
    m = m or Marco()
    (a, b), c = m.en_plano(f["nv"]), f["nv"] @ f["p"] - f["nv"][m.n] * y
    P = []
    if abs(b) > 1e-6:
        P += [(x, (c - a * x) / b) for x in (x0, x1)]
    if abs(a) > 1e-6:
        P += [((c - b * z) / a, z) for z in (z0, z1)]
    P = [(x, z) for x, z in P if x0 - 1e-6 <= x <= x1 + 1e-6 and z0 - 1e-6 <= z <= z1 + 1e-6]
    if len(P) < 2:
        return None
    i, j = max(((i, j) for i in range(len(P)) for j in range(i)), key=lambda t: math.dist(P[t[0]], P[t[1]]))
    return None if math.dist(P[i], P[j]) < 1e-3 else (P[i], P[j])


def campo(P, seg, F, tipo, rho=2.7, K=700.0, alpha=0.7):
    """Energía ('e', kg/t, Kleine) o PPV ('v', mm/s, Holmberg–Persson) en los puntos P con el paso por las fallas F.

    Con F vacío da lo mismo que core.energy. Cada carga se parte donde la cruza una falla."""
    P = np.asarray(P, float)
    ids = {v: i for i, v in enumerate(np.unique(seg["id"]))}
    E, I = np.zeros(len(P)), np.zeros((len(P), max(len(ids), 1)))
    lp = [lado(f, P) > 0 for f in F]
    for k in range(len(seg["L"])):
        h, L1, L2 = en._geom(P, seg, k)
        t0 = -L1                                               # posición del punto a lo largo de la carga
        cortes = {0.0, float(seg["L"][k])}
        for f in F:
            c = float(f["nv"] @ seg["u"][k])
            if abs(c) > 1e-6:
                s = -float(lado(f, seg["a"][k])) / c
                if 0 < s < seg["L"][k]:
                    cortes.add(s)
        cs = sorted(cortes)
        for a, b in zip(cs, cs[1:]):
            m, paso = seg["a"][k] + seg["u"][k] * (a + b) / 2, np.ones(len(P))
            for f, l in zip(F, lp):
                paso = paso * np.where(l != (lado(f, m) > 0), 1 - f["ab"], 1.0)
            A, B = a - t0, b - t0
            if tipo == "e":
                E += paso * 3 * seg["q"][k] / (4 * math.pi * rho) * (B / np.hypot(h, B) - A / np.hypot(h, A)) / (h * h)
            else:
                I[:, ids[seg["id"][k]]] += paso ** (0.5 / alpha) * seg["q"][k] / h * (np.arctan(B / h) - np.arctan(A / h))
    return E if tipo == "e" else K * np.max(np.maximum(I, 0.0), axis=1) ** alpha


def familias_en_labor(fams, rumbo):
    """Efecto de cada familia en la labor: ajuste por orientación (Bieniawski) y ángulo de su traza con corona y hastiales."""
    o = []
    for f in fams:
        nv = normal_labor(f["dip"], f["dipdir"], rumbo)
        cal, pts, txt = ajuste_orientacion_rmr(f["dip"], f["dipdir"], rumbo)
        t = math.hypot(nv[0], nv[2])
        app = math.degrees(math.atan2(abs(nv[0]), abs(nv[2]))) if t > 0.17 else None      # inclinación aparente en el frente
        o.append(dict(nombre=f["nombre"], dip=f["dip"], dipdir=f["dipdir"], cal=cal, pts=pts, txt=txt, aparente=app,
                      corona=app, hastial=None if app is None else 90 - app))
    return o
