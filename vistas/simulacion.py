"""Elementos finitos en frentes, chimeneas, piques, tajeos y taludes, y daño empírico comparando perfiles de carga."""
import hashlib
import io
import math
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import estructuras, macizo, memoria, sup
from core import sequencing as sq
from nucleo import dano, escena as E, fem, frente
from superficie import motor as M
from vistas.dibujo import metric_row, ver

ss = st.session_state
N = fem.N
MALLAS = {"Rápida": (.20, .45), "Normal": (.15, .33), "Fina": (.10, .25)}
CAMPOS = {"Velocidad de la roca (m/s)": 0, "Daño (0 sana, 1 rota)": 1}
ESC = ([[0, "#120a2e"], [.25, "#5a1a6e"], [.5, "#b83655"], [.75, "#f08a24"], [1, "#fcf3a5"]], [[0, "#efe9df"], [.35, "#e9b872"], [.7, "#c8553d"], [1, "#4a0d0d"]])


# ================================================================ entradas comunes
def _modelo(k, macizo_=None):
    """macizo_: valor inicial de la tracción del macizo / de laboratorio; None no lo pide."""
    with st.expander("Parámetros del modelo"):
        c = st.columns(3)
        o = N()
        o.dif = c[0].number_input("Aumento dinámico de la tracción (a 1 s⁻¹)", 1., 12., 2.5, .1, key=f"fe_dif_{k}", help="La roca resiste más cuando se carga muy rápido: crece con la raíz cúbica de la tasa de deformación. 2.5 reproduce el daño medido por NIOSH en dos bloques de concreto (Onederra y otros, 2013).")
        o.difc = c[1].number_input("Resistencia dinámica / estática a compresión", 1., 5., 1.5, .1, key=f"fe_difc_{k}")
        o.var = c[2].number_input("Variación natural de la resistencia (%)", 0., 50., 20., 5., key=f"fe_var_{k}") / 100
        c = st.columns(3)
        o.factor = c[0].number_input("Factor de calibración de la presión", .1, 5., 1., .05, key=f"fe_fac_{k}", help="Súbelo o bájalo hasta que la sobrerotura o la PPV simulada coincidan con lo que mides en tu mina.")
        o.vg = c[1].number_input("Velocidad de los gases por las grietas (m/s)", 0., 1000., 300., 50., key=f"fe_vg_{k}", help="0 = solo la onda, sin gases.")
        o.vmin = c[2].number_input("Se desprende si se mueve a más de (m/s)", .2, 10., 2. if k == "t" else 1., .1, key=f"fe_vm_{k}", help="Umbral práctico. En el banco, con 2 m/s el modelo deja de romper cuando el factor de carga baja a cerca de 0.12 kg/m³.")
        o.fst = 1.
        if macizo_:
            o.fst = st.number_input("Tracción del macizo / de laboratorio", .1, 1.5, macizo_, .05, key=f"fe_fst_{k}_{int(macizo_ < 1)}", help="El macizo resiste menos que una muestra de laboratorio. En cráter, 0.7 reproduce la profundidad crítica de los tiros de 3 kg de "
                                    "Liu y otros (2018). Un gneis más fracturado pidió 0.3.")
            if macizo_ < 1:
                from core.produccion import resistencia_por_et
                et = float(ss.get("liv_et") or 0.)
                st.caption(f"Según tu ensayo de cráter: con E_t de 0.9 usa 1; con 1.2, 0.7; con 1.35, 0.5; con 1.6 o más, 0.3." + (f" Para el E_t de {et:.2f} de tu diseño: {resistencia_por_et(et):.2f}, si es que lo mediste." if et else ""))
        st.caption("El primer valor se ajustó con dos ensayos medidos en concreto. Para tu roca, calíbralos con la sobrerotura medida o con PPV cerca del disparo.")
    return o


def _roca(k, E0, nu, rho, ucs, sti, o):
    cp = math.sqrt(E0 * 1e9 * (1 - nu) / (1 + nu) / (1 - 2 * nu) / rho / 1000)
    st.caption(f"Roca del modelo: E {E0:.0f} GPa, ν {nu:.2f}, {rho:.2f} t/m³, σci {ucs:.0f} MPa y σt {sti:.1f} MPa. La onda P viaja a {_mil(cp)} m/s.")
    macizo.enlace()
    return dict(E=E0, nu=nu, rho=rho, ucs=ucs, st=sti * getattr(o, "fst", 1.), dif=o.dif, difc=o.difc, var=o.var), cp


def _correr(k, firma, armar, ventana, planos, o, fotos):
    """Botón, avance y resultado guardado en la sesión. armar() → (modelo, cargas, extra)."""
    r, f = ss.get(f"_fem_{k}"), hashlib.md5(repr(firma).encode()).hexdigest()
    if fem.nb is None:
        st.error("Falta la librería numba. Sube también el archivo requirements.txt nuevo y reinicia la app.")
        st.stop()
    ir, b = st.button("Simular", type="primary", key=f"fe_ir_{k}", width="stretch"), st.empty()      # el hueco siempre está: así no se pierde la pestaña
    if ir:
        b.progress(0., "Preparando la malla… La primera vez tarda unos 20 segundos más.")
        m, C, x = armar()
        m.vg, t0 = o.vg, time.time()

        def avance(q):
            dt = time.time() - t0
            b.progress(min(q, 1.), f"Calculando: {100 * q:.0f} %. Quedan cerca de {max(dt / max(q, .01) * (1 - q), 1):.0f} s.")
        s = fem.volar(m, C, ventana, planos(m), fotos=fotos, vmin=o.vmin, avance=avance, junta=ventana)
        b.empty()
        g_ = getattr(m, "giro", np.eye(3)), getattr(m, "origen", np.zeros(3))
        r = ss[f"_fem_{k}"] = N(firma=f, giro=g_, cargas=[(np.array(q["a"]), np.array(q["b"]), float(q["t"]), q.get("id", 0)) for q in C], s=s, x=x, tipo=m.tipo.copy(), D=np.where(m.tipo == fem.VACIO, 0, m.D), pico=np.sqrt(m.v_elem(m.pico[..., None])[..., 0]), o=m.o, h=m.h, dt=m.dt, dentro=getattr(m, "dentro", None),
                                proy=getattr(m, "proy", None), W=getattr(m, "W", None), vol_dis=getattr(m, "vol_dis", None), seg=time.time() - t0, n=int(np.prod(m.forma)), C=len(C))
    if r is None:
        st.info("Pulsa **Simular** para resolver el modelo con el diseño actual.")
        st.stop()
    if r.firma != f:
        st.warning("El diseño o los parámetros cambiaron después de esta simulación. Vuelve a simular para actualizarla.")
    return r


# ================================================================ figuras
def _cuadros(s, i, campo, tope):
    """Hasta 90 cuadros repartidos entre todas las salidas."""
    F = s.fotos
    return [F[int(j)] for j in np.linspace(0, len(F) - 1, min(len(F), 90))]


def animacion(s, i, campo, tope, ejes, lineas=()):
    e, _ = s.planos[i]
    a, b = [c for c in range(3) if c != e]
    x, y = (s.o[c] + (np.arange(s.forma[c]) + .5) * s.h for c in (a, b))
    F = _cuadros(s, i, campo, tope)
    z = lambda f: np.round(f.planos[i][campo].T.astype(float), 2)
    hm = lambda f: go.Heatmap(x=x, y=y, z=z(f), zmin=0, zmax=tope, colorscale=ESC[campo], colorbar=dict(title="m/s" if campo == 0 else "Daño", thickness=12), hovertemplate="%{x:.1f}, %{y:.1f}<br>%{z:.2f}<extra></extra>")
    nom = [f"{q.t * 1000:.1f} ms" for q in F]
    g = go.Figure([hm(F[0]), *[go.Scatter(x=[p[0] for p in L], y=[p[1] for p in L], mode="lines", line=dict(color=c, width=2, dash=r), name=n, hoverinfo="skip") for L, c, r, n in lineas]],
                  frames=[go.Frame(data=[go.Heatmap(z=z(q))], name=str(j), traces=[0]) for j, q in enumerate(F)])
    paso = lambda j: dict(args=[[str(j)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))], label=nom[j], method="animate")
    g.update_layout(height=560, margin=dict(l=8, r=8, t=10, b=8), plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.08),
                    updatemenus=[dict(type="buttons", direction="left", x=0, y=-.12, xanchor="left", yanchor="top", pad=dict(t=34), buttons=[
                        dict(label="▶", method="animate", args=[None, dict(frame=dict(duration=110, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                        dict(label="❚❚", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
                    sliders=[dict(x=.14, len=.86, y=-.12, pad=dict(t=30), currentvalue=dict(prefix="Tiempo: "), steps=[paso(j) for j in range(len(F))])])
    g.update_xaxes(title=ejes[0], constrain="domain", showgrid=False)
    g.update_yaxes(title=ejes[1], scaleanchor="x", showgrid=False)
    return g


def gif(s, i, campo, tope):
    """La misma animación como archivo GIF."""
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image, ImageDraw
    cm = LinearSegmentedColormap.from_list("d", ESC[campo])
    I, k = [], max(2, int(560 / max(s.fotos[0].planos[i][0].shape)))
    for f in _cuadros(s, i, campo, tope):
        z = f.planos[i][campo].T[::-1]
        q = (cm(np.clip(np.nan_to_num(z) / tope, 0, 1))[..., :3] * 255).astype(np.uint8)
        q[np.isnan(z)] = 255
        im = Image.fromarray(np.vstack([np.full((max(1, 22 // k), *q.shape[1:]), 255, np.uint8), q]).repeat(k, 0).repeat(k, 1))
        ImageDraw.Draw(im).text((6, 4), f"{f.t * 1000:.1f} ms", fill=(20, 20, 20))
        I.append(im)
    b = io.BytesIO()
    I[0].save(b, "GIF", save_all=True, append_images=I[1:], duration=110, loop=0)
    return b.getvalue()


def _caras(vacio, h, o, k, hueco=False):
    """Caras entre el hueco final y la roca, con el valor de k en la roca que queda detrás o, con hueco=True, en el hueco."""
    V, T, I = [], [], []
    for e in range(3):
        for sg in (0, 1):
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[e], b[e] = slice(0, -1), slice(1, None)
            va, vb = (vacio[tuple(a)], vacio[tuple(b)]) if sg else (vacio[tuple(b)], vacio[tuple(a)])
            c = np.argwhere(va & ~vb)                             # va: hueco, vb: roca
            if not len(c):
                continue
            r = c.copy()
            r[:, e] += 1 if bool(sg) != hueco else 0
            I.append(k[tuple(r.T)])
            p = c.astype(float)
            p[:, e] += 1
            u, w = [q for q in range(3) if q != e]
            Q = []
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                z = p.copy()
                z[:, u] += du
                z[:, w] += dw
                Q.append(z)
            n0 = sum(len(q) for q in V)
            m = len(c)
            V.append(np.concatenate(Q))
            j = n0 + np.arange(m)
            T += [np.c_[j, j + m, j + 2 * m], np.c_[j, j + 2 * m, j + 3 * m]]
    if not V:
        return None
    ii = np.concatenate([np.r_[x, x] for x in I])
    return o + np.concatenate(V) * h, np.concatenate(T), ii


def hueco3d(r, vacio, x, y, z, lineas=(), alto=640, ojo=(1.4, -1.6, .8)):
    f = E.nueva(alto, x, y, z, ojo, id="hueco")
    q = _caras(vacio, r.h, r.o, r.D)
    if q:
        V, T, I = q
        f.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2], intensity=I, intensitymode="cell", colorscale=ESC[1], cmin=0, cmax=1, flatshading=True,
                              colorbar=dict(title="Daño", thickness=12, len=.6), hoverinfo="skip", lighting=dict(ambient=.7, diffuse=.6, specular=.05), name="Hueco"))
    c = np.argwhere((r.D > .9) & (r.tipo != fem.VACIO))
    if len(c) > 4000:
        c = c[np.random.default_rng(1).choice(len(c), 4000, False)]
    E.puntos(f, r.o + (c + .5) * r.h, "#c8553d", 2.2, "Grietas en la roca que queda")
    for L, col, n in lineas:
        E.tramos(f, L, col, 4, n)
    return f


PAGINA = dict(f="el frente", z="la labor", j="el tajeo", t="el banco")
_TURBO = [[0, "#c9c5bd"], [.0199, "#c9c5bd"], [.02, "#30123b"], [.16, "#4686fb"], [.33, "#1ae4b6"], [.5, "#a2fc3c"], [.67, "#faba39"], [.84, "#e4460a"], [1, "#7a0403"]]


def _orden(r):
    """Salida (1, 2, …) en que se vació cada elemento; 0 si ya era hueco y 999 si queda roca."""
    n, f = int(np.prod(r.tipo.shape)), r.tipo.shape
    o = np.full(f, 999, np.int16)
    for i in range(len(r.s.vacios) - 1, -1, -1):
        o[np.unpackbits(r.s.vacios[i], count=n).reshape(f).astype(bool)] = i
    return o


def _reducir(o, k):
    """Junta bloques de k elementos: hueco si lo está al menos la mitad, con la salida más frecuente (mediana)."""
    n = [q // k for q in o.shape]
    b = o[:n[0] * k, :n[1] * k, :n[2] * k].reshape(n[0], k, n[1], k, n[2], k).transpose(0, 2, 4, 1, 3, 5).reshape(*n, -1)
    return np.sort(b, -1)[..., b.shape[-1] // 2 - 1]


def malla3d(k, r, ejes, cuerpos=(), otros=(), giro=None, ojo=(1.5, -1.6, .8), lineas=()):
    """Todo el espacio de la malla en 3D, salida por salida: taladros por disparar, los que detonan y el hueco que se abre.
    cuerpos: contornos del diseño [(p, q)]; otros: taladros que no se simulan [(p, q)], en ejes de la labor."""
    R, o0 = giro or r.giro
    lab = lambda V: np.asarray(V, float) @ R + o0
    O, h, k_ = _orden(r), r.h, 1
    while True:
        Q = O if k_ == 1 else _reducir(O, k_)
        q = _caras(Q < 999, h * k_, r.o, Q, True)
        if q is None or len(q[1]) < 26000 or k_ > 3:
            break
        k_ += 1
    G = [(i + 1, x) for i, x in enumerate(r.s.salidas)]
    j = sorted({0, *np.unique(np.linspace(1, len(G), min(len(G), 14)).astype(int)).tolist()})
    fin = [x.t for _, x in G] + [1e9]
    P = [(lab(a), lab(b), next(i for i in range(len(G), 0, -1) if t >= fin[i - 1] - 1e-9)) for a, b, t, _ in r.cargas]
    seg = lambda L: [np.round([v for p, q in L for v in (p[e], q[e], np.nan)] or [np.nan], 2) for e in range(3)]

    def cuadro(n):
        c = _caras(Q <= n, h * k_, r.o, Q, True)
        ant = j[j.index(n) - 1] if n else 0
        t = []
        if c:
            V, F, I = c
            V, inv = np.unique(np.round(lab(V), 2), axis=0, return_inverse=True)
            F = inv.reshape(-1)[F].astype(np.int32)
            t.append(go.Mesh3d(x=V[:, 0].astype(np.float32), y=V[:, 1].astype(np.float32), z=V[:, 2].astype(np.float32), i=F[:, 0], j=F[:, 1], k=F[:, 2], intensity=I.astype(np.int16), intensitymode="cell", colorscale=_TURBO, cmin=0,
                               cmax=max(len(G), 2), flatshading=True, colorbar=dict(title="Salida", thickness=12, len=.55), lighting=dict(ambient=.65, diffuse=.7, specular=.05), hoverinfo="skip", name="Hueco"))
        else:
            t.append(go.Mesh3d(x=[], y=[], z=[]))
        for L, col, an, nm in (([(a, b) for a, b, q_ in P if q_ > n], "#1f6fb2", 4, "Por disparar"), ([(a, b) for a, b, q_ in P if ant < q_ <= n], "#e4460a", 9, "Detonan"), ([(a, b) for a, b, q_ in P if q_ <= ant], "#8d8d8d", 1.5, "Ya disparados")):
            x, y, z = seg(L)
            t.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=col, width=an), name=nm, hoverinfo="skip"))
        return t
    f = E.nueva(720, *ejes, ojo, id=f"malla_{k}")
    f.add_traces(cuadro(j[-1]))
    E.tramos(f, list(cuerpos), "#333333", 3, "Diseño completo")
    E.tramos(f, list(otros), "#b9b2a6", 1.5, "Taladros que no se simulan")
    for L, col, nm in lineas:
        E.tramos(f, L, col, 4, nm)
    nom = lambda n: "Antes" if not n else f"Salida {n} de {len(G)} · {G[n - 1][1].t * 1000:.0f} ms"
    f.frames = [go.Frame(data=cuadro(n), name=str(n), traces=[0, 1, 2, 3]) for n in j]
    A = np.vstack([v for t in f.data for v in [np.c_[np.asarray(t.x, float), np.asarray(t.y, float), np.asarray(t.z, float)]] if len(v)])
    lo, hi = np.nanmin(A, 0), np.nanmax(A, 0)
    d = np.maximum(hi - lo, .5)
    a = d / d.max() * 1.35
    esc = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    f.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(x=max(a[0], .25), y=max(a[1], .25), z=max(a[2], .25)), xaxis_range=[lo[0], hi[0]], yaxis_range=[lo[1], hi[1]], zaxis_range=[lo[2], hi[2]]),
                    updatemenus=[dict(type="buttons", direction="left", x=0, y=1.06, xanchor="left", yanchor="top", buttons=[
                        dict(label="▶ Disparar", method="animate", args=[[str(n) for n in j], dict(frame=dict(duration=650, redraw=True), transition=dict(duration=0))]), dict(label="❚❚", method="animate", args=[[None], esc])])],
                    sliders=[dict(active=len(j) - 1, x=.02, len=.96, y=-.07, currentvalue=dict(prefix="", xanchor="right"), steps=[dict(args=[[str(n)], esc], label=nom(n), method="animate") for n in j])])
    st.plotly_chart(f, width="stretch", key=f"fe_m3_{k}", config=E.CFG)
    st.caption(f"Pulsa **▶ Disparar** o mueve el control. El color del hueco dice qué salida sacó esa roca; el gris ya estaba abierto. Se ve todo {PAGINA[k]}" + (
        f", con el dibujo agrupado en bloques de {100 * h * k_:.0f} cm para que cargue rápido." if k_ > 1 else f", en elementos de {100 * h:.0f} cm."))


def _prisma(A, B):
    """Aristas entre dos contornos cerrados con los mismos puntos."""
    A, B = [np.asarray(q, float) for q in (A, B)]
    A, B = (q[:-1] if np.allclose(q[0], q[-1]) else q for q in (A, B))
    n = len(A)
    return [s for i in range(n) for s in ((A[i], A[(i + 1) % n]), (B[i], B[(i + 1) % n]), *(((A[i], B[i]),) if n <= 8 or i % max(1, n // 8) == 0 else ()))]


def _caja(x0, x1, y0, y1, z0, z1):
    f = lambda x: [(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)]
    return _prisma(f(x0), f(x1))


SEG = 3.8e-8                                                     # s por elemento y paso, medido en dos núcleos


def _cuanto(vol, h, vp, tiempos, ven):
    """Aviso del tiempo de cálculo, antes de simular."""
    n = vol / h ** 3
    dur = sum(g[-1] - g[0] + ven for g in fem.salidas(list(fem.tandas(tiempos, ven, ven).values()), ven))
    s = n * dur / (.37 * h / vp) * SEG + 10
    st.caption(f"Unos {_mil(round(n, -3))} elementos de {100 * h:.0f} cm. El cálculo tarda cerca de " + (f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min") + " en un servidor de dos núcleos.")
    if s > 600:
        st.warning("Es una corrida larga: usa la malla rápida, menos tiempo por salida o simula solo unas filas.")


def _pila(k, r, techo, simetria, ejes, maximo):
    """Pestaña de proyección y pila de escombros. Se calcula aparte porque tarda."""
    st.caption("Sigue cada fragmento con gravedad, resistencia del aire, choques entre fragmentos y contra la roca que queda, hasta que forma la pila.")
    ir, b = st.button("Calcular proyección y pila", type="primary", key=f"fe_bp_{k}"), st.empty()
    if ir:
        b.progress(0., "Moviendo los fragmentos…")
        ss[f"_pila_{k}"] = (r.firma, fem.pila(r.s, r.tipo, techo, simetria, maximo=maximo, pausa=.2 if techo else .4, avance=lambda q: b.progress(min(q, 1.), f"Moviendo los fragmentos… {100 * q:.0f} %")))
        b.empty()
    z = ss.get(f"_pila_{k}")
    if not z or z[0] != r.firma:
        return None
    q = z[1]
    if q is None:
        st.info("Ninguna salida desprendió roca.")
        return None
    e = 1 if techo else 0                                         # eje hacia donde sale la roca
    al = -(q.X[:, e])
    piso = np.percentile(q.X[:, 2], 2)
    p = N(alcance=float(np.percentile(al, 98)), maximo=float(al.max()), alto=float(np.percentile(q.X[:, 2], 99) - piso), q=q)
    metric_row([("98 % de la roca queda antes de", f"{max(p.alcance, 0):.0f} m"), ("Fragmento más lejano", f"{max(p.maximo, 0):.0f} m"), ("Altura de la pila", f"{p.alto:.1f} m")])
    j = np.unique(np.linspace(0, len(q.C) - 1, 26).astype(int))
    lo, hi = np.percentile(q.X, .2, 0) - 1, np.percentile(np.concatenate([q.X0, q.X]), 99.8, 0) + 1
    hi[2] = max(hi[2], np.percentile(np.concatenate([c[:, 2] for c in q.C]), 99.5))
    f = E.nueva(620, *ejes, (.4, -2.1, .7) if simetria else (1.6, -1.0, .8), id=f"pila_{k}")
    c = np.round(q.C[0], 2)
    f.add_trace(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers", marker=dict(size=np.clip(2 + 7 * q.S / max(q.S.max(), 1e-6), 2, 9), color=q.k + 1, colorscale="Turbo", colorbar=dict(title="Salida", thickness=12, len=.6)),
                             text=[f"{100 * v:.0f} cm" for v in q.S], hoverinfo="text", showlegend=False))
    f.frames = [go.Frame(data=[go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2])], name=str(i), traces=[0]) for i in j for c in [np.round(q.C[i], 2)]]
    d = np.maximum(hi - lo, .5)
    a = d / d.max() * 2.2
    f.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(x=a[0], y=max(a[1], .3), z=max(a[2], .25)), xaxis_range=[lo[0], hi[0]], yaxis_range=[lo[1], hi[1]], zaxis_range=[lo[2], hi[2]]),
                    updatemenus=[dict(type="buttons", x=0, y=1.02, xanchor="left", buttons=[dict(label="▶ Disparar", method="animate", args=[None, dict(frame=dict(duration=90, redraw=True), transition=dict(duration=0))])])],
                    sliders=[dict(currentvalue=dict(prefix="Tiempo: "), steps=[dict(args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))], label=f"{q.t[i]:.1f} s", method="animate") for i in j])])
    st.plotly_chart(f, width="stretch", key=f"fe_pl3_{k}", config=E.CFG)
    st.caption(f"Cada punto representa {q.vol:.2f} m³ con su esponjamiento; su tamaño sigue al del fragmento calculado. Las esperas largas entre salidas se acortan.")
    return p


def _curva(k, r, F, rqd, ref=None, xp=None, cebo=False):
    """Granulometría calculada, con las fracturas naturales y los finos, y las empíricas del diseño si las hay. F: familias dict(n, s)."""
    if not any(len(z) for z in r.s.tam):
        st.info("Ninguna salida desprendió roca.")
        return None
    s0 = np.concatenate(r.s.tam)
    c = st.columns(3)
    op = ["Familias del mapeo", "RQD", "Bloque natural"] if F else ["Roca masiva", "RQD", "Bloque natural"]
    modo = c[0].selectbox("Fracturas naturales", op, index=1 if k in ("p", "j") else 0, key=f"fe_fn_{k}", help="Cortan los fragmentos de la voladura. Con familias usa su orientación y separación; con RQD estima cuántas hay por metro; con el bloque natural, a partir del tamaño medio que ves en la cara.")
    lam = fem.fracturas_familias(F) if modo == op[0] and F else 0.
    if modo == "RQD":
        q = float(min(max(rqd, 10), 99))
        c[1].metric("RQD (%)", f"{q:.0f}", help="Viene de Macizo rocoso.")
        lam = fem.fracturas_rqd(q)
    if modo == "Bloque natural":
        lam = fem.fracturas_bloque(c[1].number_input("Bloque natural medio (m)", .05, 10., 1., .05, key=f"fe_bn_{k}"))
    fs = c[2].number_input("Factor de sitio", .2, 3., 1., .05, key=f"fe_fs_{k}", help="P50 medido entre P50 calculado en una voladura tuya. Multiplica todos los tamaños.")
    hayf = np.max(lam) > 0
    cola = fem.COLA if st.toggle("Modelo de finos (Lownds, 1996)", bool(hayf), key=f"fe_fi_{k}_{int(hayf)}", help="Ley de potencia de exponente 2/3 bajo el P40. En roca masiva viene apagado: en Bårarp, "
                                  "la única con tamices, el P20 medido fue de 17 a 19 cm; sin este modelo sale 15 a 20 y con él 11 a 13.") else None
    g = fem.granulometria((fem.fracturar(s0, lam) if hayf else s0) * fs, cola)
    if cebo and c[0].toggle("Cebo a media columna", key=f"fe_cm_{k}", help="Ajuste empírico, no simulado: −8 % en el P50 y −11 % en el P80."):
        g = fem.granulometria((fem.fracturar(s0, lam) if hayf else s0) * fs * fem.CEBO_MEDIO["p50"], cola)
        st.caption("Cebo a media columna: reducción de 8 % medida en Kevitsa (Chi y otros, 2024), 10 voladuras contra 27, en bancos de 12 m y taladros de 165 y 229 mm. Los grupos no tenían la misma carga ni el mismo explosivo. "
                   "La simulación no reproduce este efecto.")
    if modo == "RQD" and q < 80:
        st.caption(f"Ojo: {lam:.1f} fracturas por metro. En bancos, el contraste con RQD llega a 6.5 por metro (86 %); en tajeos, a 22 (RQD de 36 %).")
    metric_row([("P20", f"{100 * g.p20:.0f} cm"), ("P50", f"{100 * g.p50:.0f} cm"), ("P80", f"{100 * g.p80:.0f} cm"), ("Fragmento mayor", f"{g.xmax:.1f} m")])
    x = np.geomspace(.005, g.xmax * 1.05, 140)
    f = go.Figure()
    f.add_trace(go.Scatter(x=100 * x, y=100 * g.pasa(x), name="Elementos finitos", line=dict(color="#c8553d", width=3)))
    if hayf:
        g0 = fem.granulometria(s0 * fs)
        f.add_trace(go.Scatter(x=100 * x, y=100 * g0.pasa(x), name="Si la roca fuera masiva", line=dict(color="#c8553d", width=1, dash="dot")))
    if ref:
        f.add_trace(go.Scatter(x=100 * x, y=100 * ref(100 * x), name="Kuz-Ram del diseño", line=dict(color="#1f6fb2", dash="dash")))
    if xp:
        f.add_trace(go.Scatter(x=100 * x, y=100 * xp.pasa(x), name="xP-frag del diseño", line=dict(color="#2a8a57", dash="dash")))
    f.update_xaxes(type="log", title="Tamaño (cm)")
    f.update_yaxes(title="Pasante (%)", range=[0, 101])
    f.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation="h", y=-.22))
    st.plotly_chart(f, width="stretch", key=f"fe_gr_{k}")
    bo = st.number_input("Tamaño de bolo (cm)", 5., 300., 100. if k == "t" else 40., 5., key=f"fe_bo_{k}")
    st.markdown(f"**{100 * (1 - float(g.pasa(bo / 100))):.1f} %** de la roca queda sobre {bo:.0f} cm.")
    st.caption("Cada tamaño es el menor entre la distancia que dejan las grietas y juntas de la malla y el que da la teoría de Grady y Kipp, según qué tan rápido la onda estira la roca. "
               "Las fracturas naturales cortan después esos fragmentos. La malla no ve los finos: se agregan con una curva Swebrec de ondulación 2.5" + (" y, bajo el P40, con la ley de potencia de Lownds (1996)." if cola else "."))
    lo, hi = ((.45, 1.2) if k == "t" else (.6, 2.)) if hayf else (.9, 1.3)
    st.info(f"P50 probable en campo: entre {100 * g.p50 * lo:.0f} y {100 * g.p50 * hi:.0f} cm. " + (
        ("Es el rango que cubrió a 8 de cada 10 voladuras en roca fracturada: 111 voladuras de banco en ocho sitios. En dos de ellos falló más. " if k == "t" else
         "Es lo que salió en cinco comparaciones con tajeos en abanico: cuatro de dos estudios españoles y una de otra mina, donde el medido fue el doble del calculado. " + {"f": "No hay contraste en frentes. ", "z": "No hay contraste en chimeneas ni piques. "}.get(k, "")) if hayf else
        "En roca masiva (seis voladuras de Bårarp) el P50 tamizado fue de 0.9 a 1.3 veces el calculado. ") + "Mide una voladura con fotos y corrige con el factor de sitio.")
    return g


def tajeo(fp, roca, vod, rqd, ref):
    """Granulometría de un tajeo con taladros largos por elementos finitos, dentro de «Fragmentación (P80)»."""
    fr = (fp["d_mm"], fp["B"], fp["S"], fp["q"], vod, tuple(roca.items()))
    st.caption("Simula una fila de taladros paralelos con tu burden, tu espaciamiento de fondo y tu carga por metro. No reproduce la abertura del abanico ni el efecto de las cajas. Al aumentar la carga, el P50 baja menos que en la realidad: 12 % contra 29 % medido en MATSA (Kuz-Ram da 21 %). Para comparar cargas, guíate por Kuz-Ram. Tarda menos de un minuto.")
    if st.button("Simular la fragmentación", key="fe_taj"):
        with st.spinner("Simulando la voladura…"):
            ss["_fe_taj"] = (fr, *fem.franja_tajeo(fp["d_mm"], fp["B"], fp["S"], fp["q"], vod, roca))
    v = ss.get("_fe_taj")
    if not v:
        return
    if v[0] != fr:
        st.info("El diseño cambió. Pulsa «Simular la fragmentación» para actualizar.")
        return
    st.caption(f"Factor de carga de la franja: {v[2]:.2f} kg/m³.")
    _curva("p", N(s=N(tam=[v[1]])), [], rqd, ref)


def _resultado(k, r, i_planos, ejes, lineas, pestanas):
    """Pestaña de animación, común a los dos casos."""
    c = st.columns([1.2, 1.4])
    pl = c[0].selectbox("Sección", list(i_planos), key=f"fe_pl_{k}")
    ca = c[1].selectbox("Ver", list(CAMPOS), key=f"fe_ca_{k}")
    i, q = i_planos[pl], CAMPOS[ca]
    v = np.concatenate([f.planos[i][0][np.isfinite(f.planos[i][0])] for f in r.s.fotos[::3]])
    tope = 1. if q else max(1., float(np.round(np.percentile(v[v > .05], 97), 0))) if (v > .05).any() else 1.
    st.plotly_chart(animacion(r.s, i, q, tope, ejes[i], lineas[i]), width="stretch", key=f"fe_an_{k}", config=dict(displaylogo=False))
    st.caption("Pulsa ▶ para ver la animación o mueve el control del tiempo. Entre una salida y otra el tiempo salta: solo se calcula lo que ocurre tras cada detonación. El blanco es el espacio vacío.")
    if st.button("Preparar video (GIF)", key=f"fe_gif_{k}"):
        ss[f"_gif_{k}"] = (r.firma, pl, ca, gif(r.s, i, q, tope))
    g = ss.get(f"_gif_{k}")
    if g and g[:3] == (r.firma, pl, ca):
        st.download_button("Descargar GIF", g[3], f"voladura_{k}.gif", "image/gif", key=f"fe_dg_{k}")


NOTA = ("Elementos finitos 3D explícitos: hexaedros de 8 nodos, roca elástica con daño por tracción y corte, gases que entran por las grietas y bordes que absorben la onda. El daño se ajustó con dos ensayos medidos en concreto; "
        "**falta calibrarlo con tu mina**. Las grietas y las juntas tienen el ancho de un elemento.")


def _juntas(F, h, largo_max):
    """Avisa si las juntas son más densas de lo que la malla puede representar."""
    d = [f"{q['nom']} (cada {q['s']:.2f} m)" for q in F if q["s"] < 2.5 * h]
    if d:
        st.caption(f"La malla no distingue juntas a menos de {2.5 * h:.2f} m: {', '.join(d)} se representan con esa separación. Usa una malla más fina para acercarte.")


def _ver_corte(D, h, titulo):
    f = go.Figure(go.Heatmap(z=D, x=(np.arange(D.shape[1]) + .5) * h, y=(np.arange(D.shape[0]) + .5 - D.shape[0] / 2) * h, zmin=0, zmax=1, colorscale=ESC[1], colorbar=dict(title="Daño", thickness=12)))
    f.update_yaxes(scaleanchor="x", title="Hacia la pared (m)")
    f.update_xaxes(title="Entre dos taladros (m)", constrain="domain")
    f.update_layout(height=360, margin=dict(l=8, r=8, t=30, b=8), title=dict(text=titulo, font=dict(size=14)))
    return f


def _dictamen(o):
    """o.lim: espaciamiento máximo de `fem.espaciamiento`."""
    return (1., "Se abre") if o.S <= o.lim * 1.001 else (.5, "Dudoso: se une en la simulación, pero supera el espaciamiento máximo") if o.une else (.3 * o.abierta, "No se une")


# ================================================================ FRENTES
def frentes():
    st.title("Elementos finitos en frentes", anchor=False)
    st.caption("Resuelve el disparo en 3D, salida por salida: onda, grietas, gases, roca que se desprende y perfil que queda.")
    d = ss.get("_fem")
    if not d:
        st.info("Abre primero «Malla y voladura» con un diseño de **Avance**. Esta página usa sus taladros, cargas, vacíos y secuencia.")
        st.page_link(ss._pags["malla"], label="Ir a la malla", icon=":material/grid_on:")
        return
    H = d["holes"]
    if "disparo" in H and H.disparo.nunique() > 1:
        H = H[H.disparo == H.disparo.min()]
        st.caption("El diseño tiene varios disparos: se simula el primero.")
    seq = ss.get("seq") if ss.get("seq_sig") == d["sig"] else None
    propia = seq is not None
    if not propia:
        try:
            opt = dict(classic=True, qmax=max(25., float(H.kg.max()) + .01), nmax=4, cut_single=True, method="Heurística", link=1.6, carpio_gap=True, simultaneous=d["simult"])
            seq, _ = sq.run_sequencing(H, d["fuentes"], opt, sq.SYSTEMS[2], dict(ms_m=25), d["rmr"])
        except Exception as x:  # noqa: BLE001
            st.error(f"No se pudo armar la secuencia: {x}. Calcúlala en «Malla y voladura», pestaña Secuenciamiento.")
            return
    T = {int(i): float(t) / 1000 for i, t in zip(seq.id, seq.t_ms) if i in set(H.id)}
    m = macizo.actual()
    st.markdown(f"**{d['metodo']}** · {len(H)} taladros · {H.kg.sum():.0f} kg · {len(set(T.values()))} salidas")
    if not propia:
        st.info("Aún no calculas la secuencia, así que se usa una automática. Para simular la tuya, calcúlala en «Malla y voladura», pestaña Secuenciamiento.")
    c = st.columns(3)
    mal = c[0].selectbox("Malla de elementos", list(MALLAS), index=1, key="fe_ma_f", help="Elementos de 20, 15 o 10 cm. La fina tarda unas cinco veces más que la normal: puede pasar de 4 minutos.")
    ven = c[1].number_input("Tiempo que se calcula tras cada salida (ms)", 2., 20., 5., 1., key="fe_ve_f") / 1000
    F = estructuras.fallas()
    con = c[2].toggle(f"Incluir fallas ({len(F)})", value=bool(F), disabled=not F, key="fe_fa_f")
    fam = [f for f in estructuras.familias() if f.get("espaciamiento")]
    with st.expander("Esfuerzos in situ, agua y juntas", expanded=True):
        c = st.columns(3)
        pre = c[0].toggle("Esfuerzos in situ", value=True, key="fe_is_f")
        prof, kh = macizo.campo(c[1], "prof"), macizo.campo(c[2], "k")
        c = st.columns(3)
        ag = c[0].number_input("Agua: altura sobre el piso (m)", 0., 1000., 0., 5., key="fe_ag_f", help="Columna de agua en el macizo medida desde el piso de la labor. La presión reduce la resistencia de la roca y de las juntas.")
        moj = c[1].toggle("Taladros con agua", _mojado(), key=f"fe_mo_f{int(_mojado())}", help="El agua del espacio entre carga y pared no se comprime como el aire: la pared recibe mucha más presión.")
        cj = c[2].toggle(f"Familias de juntas ({len(fam)})", value=bool(fam), disabled=not fam, key="fe_ju_f")
        sv = m["gamma"] * 9.81 * prof / 1000
        if pre:
            st.caption(f"Vertical {sv:.1f} MPa y horizontal {kh * sv:.1f} MPa en las dos direcciones. Antes del disparo, el modelo los equilibra alrededor de la labor, y otra vez tras cada salida.")
        if not fam:
            st.page_link(ss._pags["disc"], label="Mapear juntas con su espaciamiento", icon=":material/layers:")
        jf = [dict(n=frente.normal_labor(q["dip"], q["dipdir"], m["rumbo"]), s=float(q["espaciamiento"]), largo=q.get("persistencia") or 0., nom=q["nombre"]) for q in fam]
        ju = jf if cj else []
        _juntas(ju, MALLAS[mal][0], 0)
        if moj and any("anfo" in str(e).lower() for e in H.explosivo.unique()):
            st.warning("El ANFO no resiste el agua: con taladros mojados puede no detonar. Usa emulsión.")
    previo = (sv * 1e6, kh * sv * 1e6, kh * sv * 1e6) if pre and sv > 0 else None
    o = _modelo("f")
    roca, _ = _roca("f", m["e"], m["nu"], m["gamma"], m["ucs"], macizo.sigma_t(m), o)
    macizo.aviso_q(m)
    fal = [dict(n=frente.normal_labor(f["d"], f["a"], m["rumbo"]), p=(f["x"], f["y"], f["z"]), e=f["e"], r=f["r"], nom=f["n"]) for f in F] if con else []
    h = MALLAS[mal][0]
    y0 = float((H.uy * H.L).median()) / 2
    firma = (d["sig"], sorted(T.items()), mal, ven, sorted(o.__dict__.items()), roca, [(f["nom"], *f["n"], *f["p"], f["e"], f["r"]) for f in fal], [tuple(map(tuple, c)) for c in H.cargas], previo, ag, moj, [(*q["n"], q["s"], q["largo"]) for q in ju])

    def armar():
        mo, C = fem.caso_frente(H, d["relief"], d["contorno"], T, d["exps"], roca, h, fallas=fal, factor=o.factor, cebo_boca=d["boca"], juntas=ju, previo=previo, agua=ag, mojado=moj)
        return mo, C, N(contorno=np.array(d["contorno"]), y0=y0, L=float((H.uy * H.L).median()), nt=seq.groupby("t_ms").id.nunique().to_dict())
    r = _correr("f", firma, armar, ven, lambda mo: [(1, y0), (0, 0.)], o, 8)
    x = r.x
    Y = r.o[1] + (np.arange(r.tipo.shape[1]) + .5) * r.h
    dentro_L = (Y > 0) & (Y < x.L)
    vac = r.tipo == fem.VACIO
    fuera = vac & ~r.dentro & dentro_L[None, :, None]
    per = float(np.hypot(*np.diff(np.r_[x.contorno, x.contorno[:1]], axis=0).T).sum())
    arr = float(vac[r.proy].mean())
    sob = float(fuera.sum() * r.h ** 3)
    st.header("Resultado", anchor=False)
    vm = max(s.vmax for s in r.s.salidas)
    metric_row([("Roca del proyecto arrancada", f"{100 * arr:.0f} %"), ("Sobrerotura", f"{sob:.1f} m³"), ("Sobrerotura media", f"{100 * sob / per / x.L:.0f} cm"), ("Velocidad de salida", f"{vm:.0f} m/s")])
    if arr < .8:
        st.warning("Queda roca del proyecto sin arrancar. Mira en la tabla qué salidas no rompieron: puede faltar carga o alivio, o la malla de elementos es muy gruesa para taladros tan juntos.")
    P = x.contorno
    cie = [*map(tuple, P), tuple(P[0])]
    lin = {0: [(cie, "#1f6fb2", "solid", "Proyecto")], 1: [([(0, P[:, 1].min()), (x.L, P[:, 1].min()), (x.L, P[:, 1].max()), (0, P[:, 1].max()), (0, P[:, 1].min())], "#1f6fb2", "solid", "Proyecto")]}
    m_, a, b, g_, c_, d_ = st.tabs(["Toda la malla (3D)", "Animación", "Perfil que queda (3D)", "Fragmentos", "Proyección y pila", "Salidas y daño"])
    with m_:
        malla3d("f", r, ("x (m)", "Hacia adentro (m)", "z (m)"), _prisma([(p[0], 0, p[1]) for p in P], [(p[0], x.L, p[1]) for p in P]), ojo=(1.1, -1.7, .7))
    with a:
        _resultado("f", r, {f"Paralela al frente, a {x.y0:.1f} m": 0, "Por el eje de la labor": 1}, {0: ("x (m)", "z (m)"), 1: ("Hacia adentro (m)", "z (m)")}, lin, None)
    with b:
        L3 = [([p[0], yy, p[1]], [q[0], yy, q[1]]) for yy in (0, x.L) for p, q in zip(cie, cie[1:])]
        ver(hueco3d(r, vac, "x (m)", "Hacia adentro (m)", "z (m)", [(L3, "#1f6fb2", "Proyecto")], ojo=(.9, -1.7, .6)), "fe_h_f", "Se ve el hueco desde el frente hacia adentro.")
    with g_:
        _curva("f", r, jf, m.get("rqd", 75))
    with c_:
        _pila("f", r, True, None, ("x (m)", "Hacia adentro (m)", "z (m)"), 1800)
    with d_:
        nt = {round(k / 1000, 6): v for k, v in x.nt.items()}
        st.dataframe([{"Salida": i + 1, "Tiempo (ms)": round(s.t * 1000), "Taladros": nt.get(round(s.t, 6), s.n), "Roca desprendida (m³)": round(s.vol, 2), "Velocidad, P95 (m/s)": round(s.vmax, 1),
                       "Lectura": "Casi no rompió; puede salir con la siguiente" if s.vol < .02 else "Rompe"} for i, s in enumerate(r.s.salidas)], hide_index=True, width="stretch")
        Z = _dano_zonas(r, x, dentro_L)
        pf = ss.get("_perfil")
        hp = [dano.resumen(pf, i) for i in (0, 1)] if pf else [{}, {}]
        st.dataframe([{"Zona": z, "Sobrerotura, elementos finitos (m)": round(a_, 2), "Grietas, elementos finitos (m)": round(b_, 2), "Rotura, Holmberg–Persson (m)": round(hp[1].get(z, 0), 2),
                       "Daño, Holmberg–Persson (m)": round(hp[0].get(z, 0), 2)} for z, (a_, b_) in Z.items()], hide_index=True, width="stretch")
        st.caption("Distancia desde el contorno de proyecto, percentil 90 de cada zona. Si las dos formas de calcular difieren mucho, calibra antes de decidir. Para llevar una sobrerotura al sostenimiento, escríbela como medida en «Diseño de la labor».")
        st.subheader("Referencia de campo según Q", anchor=False)
        Q, vol = float(m["q"]), per_area(x.contorno) * x.L
        fc, fr_ = float(H.kg.sum()) / vol, math.exp(.04 * (Q - 2))
        metric_row([("Carga de tu diseño", f"{fc:.2f} kg/m³"), (f"Usada en campo con Q {Q:.1f}", f"{fr_:.2f} kg/m³")])
        st.caption("Dos rampas de 5.4 × 3.9 m en roca sedimentaria, con corte en V, taladros de 2.3 m y Q de 0.8 a 24 (Chakraborty y otros, 1994). La carga siguió e^(0.04·(Q − 2)), por metro cúbico roto. "
                   + ("**Con tu Q, de 9 o menos, allí el techo se sobreexcavó de 0.8 a 2.1 m** con voladura convencional; con voladura controlada en el contorno quedó 80 % de medias cañas. " if Q <= 9 else "Con Q mayor de 9, allí el techo se sobreexcavó menos de 0.5 m. ")
                   + ("Tu Q está fuera de ese rango. " if not .8 <= Q <= 24 else "") + "Con las juntas perpendiculares al avance hubo menos avance y más sobrerotura.")
    st.caption(NOTA + f" Esta corrida: {_mil(r.n)} elementos de {100 * r.h:.0f} cm, {r.seg:.0f} s de cálculo.")


# ================================================================ CHIMENEAS, PIQUES Y PRODUCCIÓN
def _ejes_taladros(H):
    return [((q.X0, q.Y0, q.Z0), (q.X0 + q.ux * q.L, q.Y0 + q.uy * q.L, q.Z0 + q.uz * q.L)) for q in H.itertuples()]


def _mojado():
    """Si en la malla dijiste que hay agua estancada o que fluye."""
    return str((ss.get("agua_malla") or [""])[0]).startswith("Con agua")


def _secuencia(d, H, filas=False, entero=False):
    """Tiempos de salida (s): los tuyos si ya los calculaste para este diseño; si no, una secuencia automática. Con varios disparos, solo el primero."""
    seq = ss.get("seq") if ss.get("seq_sig") == d["sig"] else None
    propia = seq is not None and (not entero or set(H.id) <= set(seq.id))
    if "disparo" in H and H.disparo.nunique() > 1 and not entero:
        H = H[H.disparo == H.disparo.min()]
        st.caption("El diseño tiene varios disparos: se simula el primero.")
    if not propia:
        opt = dict(classic=True, qmax=max(25., float(H.kg.max()) + .01), nmax=4, cut_single=True, method=sq.POR_METRO if "t_slot" in H and H.t_slot.notna().all() else "Por filas" if filas else "Heurística", link=1.6, carpio_gap=not filas, simultaneous=d["simult"])
        try:
            seq, _ = sq.run_sequencing(H, d["fuentes"], opt, sq.SYSTEMS[2], dict(ms_m=25, centro=bool(d["sc"].get("anillo_banco")) or "orden_c" in H and H.orden_c.max() > 0.5), d["rmr"])
        except Exception as x:  # noqa: BLE001
            st.error(f"No se pudo armar la secuencia: {x}. Calcúlala en «Malla y voladura», pestaña Secuenciamiento.")
            st.stop()
        st.info("Aún no calculas la secuencia, así que se usa una automática. Para simular la tuya, calcúlala en «Malla y voladura», pestaña Secuenciamiento.")
    T = {int(i): float(t) / 1000 for i, t in zip(seq.id, seq.t_ms)}
    if "disparo" in seq and seq.disparo.nunique() > 1:             # disparos distintos: uno tras otro
        paso = max(T.values()) + .1
        T = {int(i): T[int(i)] + paso * (int(k) - 1) for i, k in zip(seq.id, seq.disparo)}
    return H[H.id.isin(T)], T


def _entorno(k, d, h_min, insitu=True):
    """Fallas, esfuerzos in situ, agua y juntas en los ejes de la labor."""
    from comun import labor_ui
    m, M_ = macizo.actual(0 if k == "j" else None), d["marco"]
    F = labor_ui.fallas(d["clave"])
    fam = [f for f in estructuras.familias() if f.get("espaciamiento")]
    with st.expander("Esfuerzos in situ, agua, juntas y fallas", expanded=False):
        c = st.columns(3)
        pre = c[0].toggle("Esfuerzos in situ", value=insitu, key=f"fe_is_{k}{int(insitu)}")
        prof, kh = macizo.campo(c[1], "prof"), macizo.campo(c[2], "k")
        c = st.columns(4)
        ag = c[0].number_input("Agua sobre el nivel más bajo (m)", 0., 1000., 0., 5., key=f"fe_ag_{k}")
        moj = c[1].toggle("Taladros con agua", _mojado(), key=f"fe_mo_{k}{int(_mojado())}")
        cj = c[2].toggle(f"Familias de juntas ({len(fam)})", value=bool(fam), disabled=not fam, key=f"fe_ju_{k}")
        con = c[3].toggle(f"Fallas ({len(F)})", value=bool(F), disabled=not F, key=f"fe_fa_{k}", help="Las que ubicaste en «Malla y voladura», pestaña de fallas de esta labor.")
        sv = m["gamma"] * 9.81 * prof / 1000
        if pre:
            st.caption(f"Vertical {sv:.1f} MPa y horizontal {kh * sv:.1f} MPa. Más confinamiento hace más difícil romper: compruébalo apagándolo. Contraste con el modelo de una labor de 4.2 × 3.5 m a 800 m (Hong y otros, 2023): al subir el esfuerzo horizontal de 20 a 40 MPa, el daño del hastial crece 25 % (allí, 22 a 24 %) y el del techo baja 36 % (allí, 21 a 31 %)." + (" En taladros inclinados se omite el esfuerzo cortante que aparece al girar los ejes." if abs(M_.giro) > .01 else ""))
        if pre and not insitu:
            st.warning("Con varias salidas seguidas, el modelo suelta de golpe la tensión de las cajas y exagera su rotura: en una prueba pasó de 0.3 a más de 2 m. Para ver el efecto de los esfuerzos simula una sola fila: ahí sí coincide con lo publicado.")
        jf = [dict(n=M_.normal(q["dip"], q["dipdir"]), s=float(q["espaciamiento"]), largo=q.get("persistencia") or 0., nom=q["nombre"]) for q in fam]
        if cj:
            _juntas(jf, h_min, 0)
        if moj and any("anfo" in str(e).lower() for e in d["holes"].explosivo.unique()):
            st.warning("El ANFO no resiste el agua: con taladros mojados puede no detonar. Usa emulsión.")
    fal = [dict(n=M_.normal(f["d"], f["a"]), p=(f["x"], f["y"], f["z"]), e=f["e"], r=f["r"], nom=f["n"]) for f in F] if con else []
    kw = dict(fallas=fal, juntas=jf if cj else [], previo=(sv * 1e6, kh * sv * 1e6) if pre and sv > 0 else None, agua=ag, mojado=moj)
    return m, jf, kw, ([(f["nom"], *f["n"], *f["p"], f["e"], f["r"]) for f in fal], [(*q["n"], q["s"], q["largo"]) for q in kw["juntas"]], kw["previo"], ag, moj)


def _tabla_salidas(r):
    st.dataframe([{"Salida": i + 1, "Tiempo (ms)": round(s.t * 1000), "Roca desprendida (m³)": round(s.vol, 2), "Velocidad, P95 (m/s)": round(s.vmax, 1),
                   "Lectura": "Casi no rompió; puede salir con la siguiente" if s.vol < .02 else "Rompe"} for i, s in enumerate(r.s.salidas)], hide_index=True, width="stretch")


def _referencia(d):
    from core import fragmentation as fr
    c = d.get("kr")
    return (lambda z: fr.passing_model(c, z) / 100) if c else None


SIN_CONTRASTE = "**Úsalo para comparar diseños, no como valor exacto.** "


def pozos():
    st.title("Elementos finitos en chimeneas y piques", anchor=False)
    st.caption("Resuelve la pega en 3D con tus taladros reales, salida por salida: grietas, roca que se desprende, avance y daño alrededor.")
    d = ss.get("_fem_pozo")
    if not d:
        st.info("Abre primero «Malla y voladura» con un diseño de **Chimenea**, **Pique** o **slot**. Esta página usa sus taladros, cargas, vacíos y secuencia.")
        st.page_link(ss._pags["malla"], label="Ir a la malla", icon=":material/grid_on:")
        return
    H, T = _secuencia(d, d["holes"])
    crater = "ráter" in d["metodo"]
    st.markdown(f"**{d['clave']} · {d['metodo']}** · {len(H)} taladros · {len(set(T.values()))} salidas")
    zz = [abs(q_.Z0 + q_.uz * v) for q_ in H.itertuples() for g in q_.cargas for v in g[:2]]
    largo = max(zz) > fem.TRAMO + 1
    entero = largo and st.radio("Qué se simula", ["Toda la malla", f"Solo {fem.TRAMO:.0f} m, con más detalle"], horizontal=True, key="fe_en_z").startswith("Toda")
    c = st.columns(2)
    mal = c[0].selectbox("Malla de elementos", list(MALLAS), index=1, key="fe_ma_z", help="Elementos de 20, 15 o 10 cm. En chimeneas de menos de 2.5 m conviene la fina.")
    ven = c[1].number_input("Tiempo que se calcula tras cada salida (ms)", 2., 30., 15. if crater else 10., 1., key=f"fe_ve_z{int(crater)}", help="Entre 5 y 10 ms, la roca arrancada cambia de 5 a 10 puntos.") / 1000
    h = MALLAS[mal][0]
    if entero:
        a_ = np.ptp(np.array(d["contorno"], float), axis=0) + 3
        h = max(h, (float(a_[0] * a_[1] * (max(zz) + 1.6)) / CELDAS[mal]) ** (1 / 3))
        _cuanto(float(a_[0] * a_[1] * (max(zz) + 1.6)), h, 4500., list(T.values()), ven)
    m, jf, kw, fk = _entorno("z", d, h, not entero)
    o = _modelo("z", .7 if crater else 1.)
    roca, _ = _roca("z", m["e"], m["nu"], m["gamma"], m["ucs"], macizo.sigma_t(m), o)
    macizo.aviso_q(m)
    firma = (d["sig"], sorted(T.items()), mal, ven, entero, sorted(o.__dict__.items()), roca, fk, [tuple(map(tuple, q)) for q in H.cargas], str(d["marco"]))
    D = dict(d, holes=H)

    def armar():
        mo, C, x = fem.caso_pozo(D, T, roca, h, entero=entero, factor=o.factor, cebo_boca=d["boca"], **kw)
        x.con = mo.proy.copy()
        return mo, C, x

    def planos(mo):
        z = mo.o[2] + mo.forma[2] * mo.h / 2
        return [(2, z), (1, 0.)]
    r = _correr("z", firma, armar, ven, planos, o, 8)
    x = r.x
    vac = r.tipo == fem.VACIO
    q = fem.sobre_pozo(r.tipo, r.D, x, r.h, r.o)
    arr = float(vac[x.con].mean())
    st.header("Resultado", anchor=False)
    metric_row([("Roca del proyecto arrancada", f"{100 * arr:.0f} %"), ("Avance, media sección abierta", f"{q.avance:.2f} m de {x.L:.2f}"), ("Sobrerotura, percentil 90", f"{100 * q.rotura:.0f} cm"),
                ("Velocidad de salida", f"{max(s.vmax for s in r.s.salidas):.0f} m/s")])
    if x.corto:
        st.caption(f"La carga es más larga que {fem.TRAMO:.0f} m: se simulan los {fem.TRAMO:.0f} m de abajo, que rompen hacia el nivel inferior.")
    if arr < .7:
        st.warning("Queda buena parte de la roca sin arrancar. Mira en «Salidas y daño» qué salidas no rompieron: puede faltar alivio o carga, o la malla de elementos es muy gruesa para taladros tan juntos.")
    if crater:
        from core.produccion import retardo_rebanadas
        st.info("Se simula una sola rebanada. Con la tracción del macizo en 0.7, la roca arrancada cambió menos de 2 puntos entre mallas de 9 a 15 cm; con 1 pasaba de 1 a 92 %.")
        st.warning(f"Si disparas varias rebanadas en un solo disparo, deja al menos {1000 * retardo_rebanadas(x.L):.0f} ms entre ellas para que la roca caiga (esponjamiento de 50 %, salida a 20 m/s). "
                   "En una chimenea de 12 m con 75 ms, la sección se fue cerrando hasta congelarse; con 250 ms y rebanadas de 2.6 a 2.8 m salieron 32 m (Liu y otros, 2018). Este modelo no ve ese congelamiento.")
    P, s = x.contorno, 1 if x.sube else -1
    cie = [*map(tuple, P), tuple(P[0])]
    ax, bx = P[:, 0].min(), P[:, 0].max()
    lin = {0: [(cie, "#1f6fb2", "solid", "Proyecto")], 1: [([(ax, 0), (ax, s * x.L), (bx, s * x.L), (bx, 0), (ax, 0)], "#1f6fb2", "solid", "Proyecto")]}
    m_, a, b, g_, d_ = st.tabs(["Toda la malla (3D)", "Animación", "Hueco que queda (3D)", "Fragmentos", "Salidas y daño"])
    with m_:
        zf = s * max(max(zz), x.L)
        malla3d("z", r, ("x (m)", "y (m)", "z (m)"), _prisma([(p[0], p[1], 0) for p in P], [(p[0], p[1], zf) for p in P]), _ejes_taladros(H) if x.corto else ())
    with a:
        _resultado("z", r, {"Sección": 0, "Corte por el eje": 1}, {0: ("x (m)", "y (m)"), 1: ("x (m)", "z (m)")}, lin, None)
    with b:
        L3 = [([p[0], p[1], zz], [w[0], w[1], zz]) for zz in (0, s * x.L) for p, w in zip(cie, cie[1:])]
        ver(hueco3d(r, vac, "x (m)", "y (m)", "z (m)", [(L3, "#1f6fb2", "Proyecto")]), "fe_h_z", "Se ve el hueco que deja la pega y las grietas en la roca que queda.")
    with g_:
        _curva("z", r, jf, m.get("rqd", 75), _referencia(d))
    with d_:
        _tabla_salidas(r)
        metric_row([("Sobrerotura media", f"{100 * q.media:.0f} cm"), ("Roca agrietada alrededor", f"{q.grietas:.1f} m")])
        st.caption("Roca agrietada: hasta dónde está rota al menos la cuarta parte de la roca alrededor de la sección. Para el sostenimiento, tómalo como un indicio y no como la zona dañada definitiva.")
        if not x.sube:
            st.caption("La página no calcula hasta dónde sube el escombro: el modelo solo sigue los primeros milisegundos. No uses la velocidad de salida para decidir a qué altura retirar la plataforma y los equipos.")
    st.caption(SIN_CONTRASTE + "Contraste: en el pique de 4.6 m del URL (Mohanty y otros, 1990) sale 93 a 96 % arrancado y el avance medido fue de 90 a 96 %. En chimeneas solo hay un caso con cráteres, donde la sección sale cerca del doble de la medida. El arranque concentra taladros a menos de dos elementos entre sí, así que su detalle es aproximado. " + NOTA + f" Esta corrida: {_mil(r.n)} elementos de {100 * r.h:.0f} cm, {r.seg:.0f} s de cálculo.")


CELDAS = {"Rápida": 40000, "Normal": 90000, "Fina": 250000}
QUE = dict(abanico="Anillos completos, con la abertura real del abanico y la galería de perforación.", crater="Cargas del fondo sobre el corte inferior. A lo largo, el patrón se repite.",
           rebanada="Rebanada a media columna entre dos planos de simetría: sin efecto de la boca ni del fondo, y con la carga corrida aunque tu taladro lleve tacos intermedios.", completo="Taladros de largo completo, con su taco y su fondo.")


def tajeos():
    st.title("Elementos finitos en producción", anchor=False)
    st.caption("Simula el tajeo completo o sus primeras filas con tus taladros reales: fragmentos, roca que no sale y rotura de las cajas.")
    d = ss.get("_fem_taj")
    if not d:
        st.info("Abre primero «Malla y voladura» con un diseño de **Producción**. Sirve para taladros largos, vetas angostas, abanico, VCR, cámaras y pilares, y corte y relleno.")
        st.page_link(ss._pags["malla"], label="Ir a la malla", icon=":material/grid_on:")
        return
    me, H = d["metodo"], d["holes"]
    abanico, crater = "abanico" in me or bool(d["sc"].get("anillo_banco")), me.startswith("VCR")
    st.markdown(f"**{me}**")
    que = st.radio("Qué se simula", ["Toda la malla", "Solo unas filas, con más detalle"], horizontal=True, key="fe_en_j", help="La malla completa muestra cómo se abre todo el tajeo. Con pocas filas los elementos son más chicos: úsala para la fragmentación y la rotura de cajas.")
    entero = que.startswith("Toda")
    if entero and "todos" in d:
        H = d["todos"]
    H, T = _secuencia(d, H, not crater, entero)
    from core.produccion import burden_por_confinamiento, confinamiento
    w_, q_ = d["sc"]["box"][3] - d["sc"]["box"][2], float(H.q.median()) if "q" in H else 0.
    K_ = confinamiento(w_, float(H.B.median()), q_) if q_ > 0 and not crater else 1.
    if K_ > 1.1:
        st.warning(f"Confinamiento: con {w_:.1f} m de ancho y burden de {H.B.median():.2f} m, " + (f"las cajas reducen el cráter {K_:.1f} veces. " if math.isfinite(K_) else "la carga por metro no alcanza a formar cráter. ") +
                   f"El gráfico de An y otros (2018), escalado a tu carga, admite hasta {burden_por_confinamiento(w_, q_):.2f} m.")
    c = st.columns(3)
    nf = len(set(H.X0.round(3))) if crater else len(set(H.grupo[~H.zona.str.startswith("Recorte") & (H.zona != "Zapatera")]))
    if entero:
        n = nf
        c[0].metric("Anillos" if abanico else "Filas", nf)
    else:
        n = c[0].number_input("Anillos" if abanico else "Filas a lo largo" if crater else "Filas", 1, 4, 1 if abanico else 3 if crater else 2, key=f"fe_fi_{int(abanico)}{int(crater)}")
    mal = c[1].selectbox("Malla de elementos", list(CELDAS), index=1, key="fe_ma_j", help="Unos 40, 90 o 250 mil elementos. Con la fina, un abanico tarda cerca de 3 minutos o más.")
    ven = c[2].number_input("Tiempo que se calcula tras cada salida (ms)", 10., 60., 40. if d["sc"].get("anillo_banco") else 20., 5., key="fe_ve_j" + "b" * bool(d["sc"].get("anillo_banco")), help="Con 10 ms, parte de la roca que solo vibra se cuenta como suelta y la rotura de cajas sale exagerada. Las salidas separadas por menos de este tiempo se resuelven juntas.") / 1000
    x0_, x1_, y0_, y1_, z0_, z1_ = d["sc"]["box"]
    rebanada = not abanico and not crater and float(H.L.median()) > 9
    if entero and rebanada:
        st.caption("Los taladros miden más de 9 m: se simula una rebanada a media altura con todas las filas.")
    if entero and not rebanada:
        B_ = float(H.B.median())
        vol = (min(x1_ - x0_, nf * B_) + 2.5 * B_) * (y1_ - y0_ + 3.6) * ((z1_ - z0_ + 3.6) if not crater else 4 * B_)
        h_ = min((vol / CELDAS[mal]) ** (1 / 3), B_ / (5. if crater else 2.5))
        _cuanto(vol, h_, 4500., [T[i] for i in H.id], ven)
        if h_ > B_ / 3.9:
            st.caption(f"Con {B_ / h_:.1f} elementos por burden, esta malla muestra qué sale y qué queda, pero no afina los fragmentos ni la rotura de cajas. Para eso, simula solo unas filas o usa la malla fina.")
    m, jf, kw, fk = _entorno("j", d, .2, crater or not entero and n == 1)
    o = _modelo("j", .7 if crater else 1.)
    roca, _ = _roca("j", m["e"], m["nu"], m["gamma"], m["ucs"], macizo.sigma_t(m), o)
    macizo.aviso_q(m)
    firma = (d["sig"], sorted(T.items()), mal, ven, n, entero, sorted(o.__dict__.items()), roca, fk, [tuple(map(tuple, q)) for q in H.cargas], str(d["marco"]))
    D = dict(d, holes=H)

    def armar():
        mo, C, x = fem.caso_tajeo(D, T, roca, int(n), CELDAS[mal], partes=2.5 if entero else 4., factor=o.factor, cebo_boca=d["boca"], **kw)
        x.con, x.kg = mo.proy.copy(), sum(q["q"] * float(np.linalg.norm(q["b"] - q["a"])) for q in C)
        return mo, C, x

    def planos(mo):
        x = N(y=mo.o[1] + mo.forma[1] * mo.h / 2)
        e = 0 if abanico or crater else 2
        lo, hi = mo.o[e], mo.o[e] + mo.forma[e] * mo.h
        v = .4 * float(H.B.median()) if abanico else (lo + hi) / 2
        return [(e, v), (1, x.y)]
    r = _correr("j", firma, armar, ven, planos, o, 8)
    x = r.x
    vac = r.tipo == fem.VACIO
    arr = float(vac[x.con].mean()) if x.con.any() else 0.
    Z = fem.sobre_ancho(r.tipo, r.D, x, r.h, r.o)
    dil = sum(q[1] for q in Z.values()) / max(x.y[1] - x.y[0], .1)
    st.header("Resultado", anchor=False)
    st.caption(QUE[x.tipo])
    if entero:
        metric_row([("Roca del proyecto arrancada", f"{100 * arr:.0f} %"), ("Factor de carga simulado", f"{x.kg / x.vol:.2f} kg/m³"), ("Tandas resueltas", len(r.s.salidas)), ("Elementos por burden", f"{x.B / r.h:.1f}")])
        st.caption("Con la malla completa los elementos son grandes: sirve para ver qué sale y qué queda, no para medir la rotura de cajas ni afinar los fragmentos. Para eso, simula solo unas filas.")
    else:
        metric_row([("Roca del proyecto arrancada", f"{100 * arr:.0f} %"), ("Factor de carga simulado", f"{x.kg / x.vol:.2f} kg/m³"), ("Sobrerotura de cajas", f"{100 * max(q[1] for q in Z.values()):.0f} cm"), ("Dilución por voladura", f"{100 * dil:.0f} %")])
    ancho = x.y[1] - x.y[0]
    if arr < .7:
        st.warning("Queda buena parte de la roca sin arrancar. " + (f"El tajeo mide {ancho:.1f} m de ancho y el burden {x.B:.2f} m: las cajas confinan la voladura. Dos estudios de vetas angostas usan burdens de 0.55 a 0.8 m; prueba con uno menor o con más carga."
                                                                    if ancho < 3 * x.B else "Prueba con más tiempo calculado, menos burden o más carga."))
    if crater:
        st.info("Contraste con la mina Luossavaara (Niklasson, 1985), taladros de 165 mm: el avance por disparo sale entre 3 y 19 % por debajo del medido en los cuatro módulos. "
                "Con el RQD de esa mina (80 a 100 %, aquí 90 %), el P50 sale de 1.1 a 2.1 veces el medido; como roca masiva, de 1.9 a 3.6 veces. Pon tu RQD en «Fragmentos».")
    (y0, y1), (z0, z1), (x0, x1) = x.y, x.z, x.x
    caja = lambda a, b, c_, d__: [([(a, c_), (b, c_), (b, d__), (a, d__), (a, c_)], "#1f6fb2", "solid", "Proyecto")]
    ej = x.ejes
    if x.tipo in ("abanico", "crater"):
        pl, ejes, lin = {"De caja a caja": 0, "A lo largo del tajeo": 1}, {0: (ej[1], ej[2]), 1: (ej[0], ej[2])}, {0: caja(y0, y1, z0, z1), 1: caja(x0, x1, z0, z1)}
    else:
        pl, ejes, lin = {"Transversal a los taladros": 0, "A lo largo de los taladros": 1}, {0: (ej[0], ej[1]), 1: (ej[0], ej[2])}, {0: caja(x0, x1, y0, y1), 1: caja(x0, x1, z0, z1)}
    m_, a, b, g_, d_ = st.tabs(["Toda la malla (3D)", "Animación", "Hueco que queda (3D)", "Fragmentos", "Salidas y cajas"])
    with m_:
        sc = d["sc"]
        cu = [q for l in sc.get("lofts") or [] for q in _prisma(l[0], l[1])] or (_prisma([(sc["box"][0], *q) for q in sc["stope_sec"]], [(sc["box"][1], *q) for q in sc["stope_sec"]]) if sc.get("stope_sec") else _caja(*sc["box"]))
        ga = [q for g in sc.get("drifts3d") or [] for q in _prisma([(g[1], *p) for p in g[0]], [(g[2], *p) for p in g[0]])]
        tod, hechos = d.get("todos", H), {c[3] for c in r.cargas}
        malla3d("j", r, ("Avance (m)", "Ancho (m)", "Altura (m)"), cu, _ejes_taladros(tod[~tod.id.isin(hechos)]) if not rebanada or not entero else _ejes_taladros(tod), ojo=(1.5, -1.7, .7), lineas=[(ga, "#5b8f3a", "Galerías")] if ga else ())
    with a:
        _resultado("j", r, pl, ejes, lin, None)
    with b:
        ver(hueco3d(r, vac, *ej), "fe_h_j", "Se ve el hueco que deja la voladura y las grietas en la roca que queda.")
    with g_:
        _curva("j", r, jf, m.get("rqd", 75), _referencia(d))
    with d_:
        _tabla_salidas(r)
        if entero:
            st.caption("Rotura de cajas con elementos grandes: solo orientativa, suele salir de más.")
        st.dataframe([{"Caja": k, "Sobrerotura media (m)": round(q[1], 2), "Sobrerotura, percentil 90 (m)": round(q[0], 2), "Roca agrietada (m)": round(q[2], 1)} for k, q in Z.items()], hide_index=True, width="stretch")
        st.caption("Los lados se cuentan mirando en el sentido de avance del dibujo. Es solo la rotura por la voladura: no incluye lo que se cae después por la altura y el tiempo abierto del tajeo; para eso usa el gráfico de estabilidad de Mathews. "
                   "Las cajas se simulan con la misma roca que el mineral.")
    st.caption(SIN_CONTRASTE + "Los fragmentos se contrastaron solo con cinco tajeos en abanico, y con una simulación más simple. En VCR hay contraste de avance (cuatro módulos). No hay para banqueo, corte y relleno ni para la rotura de cajas. " + NOTA + f" Esta corrida: {_mil(r.n)} elementos de {100 * r.h:.0f} cm, {r.seg:.0f} s de cálculo.")


def _mil(v):
    return f"{v:,.0f}".replace(",", " ")


def per_area(P):
    x, y = P[:, 0], P[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


def _dano_zonas(r, x, dentro_L):
    """Percentil 90 de la distancia hacia afuera del hueco y de las grietas en techo, hastiales y piso."""
    from shapely import distance, points
    from shapely.geometry import Polygon
    pol = Polygon(x.contorno)
    X, Z = (r.o[c] + (np.arange(r.tipo.shape[c]) + .5) * r.h for c in (0, 2))
    XX, ZZ = np.meshgrid(X, Z, indexing="ij")
    di = distance(pol, points(XX, ZZ))
    cx, (z0, z1), (x0, x1) = (x.contorno[:, 0].min() + x.contorno[:, 0].max()) / 2, (x.contorno[:, 1].min(), x.contorno[:, 1].max()), (x.contorno[:, 0].min(), x.contorno[:, 0].max())
    zona = np.where(ZZ < z0, "Piso", np.where((XX > x0) & (XX < x1) & (ZZ > (z0 + z1) / 2), "Techo", np.where(XX > cx, "Hastial derecho", "Hastial izquierdo")))
    o = {}
    for z in ("Techo", "Hastial derecho", "Hastial izquierdo", "Piso"):
        k = (zona == z) & (di > 0)
        u = []
        for q in (r.tipo == fem.VACIO, (r.D > .9) | (r.tipo == fem.VACIO)):
            v = np.where(q & k[:, None, :], di[:, None, :] + r.h / 2, 0)[:, dentro_L]
            if z in ("Techo", "Piso"):                            # una medida por columna de x y de y
                w = v.max(2)[(X > x0) & (X < x1)]
            else:
                w = v.max(0)[:, (Z > z0) & (Z < z1)]
            u.append(float(np.percentile(w, 90)) if w.size else 0.)
        o[z] = u
    return o


# ================================================================ TALUDES
def taludes():
    st.title("Elementos finitos en taludes", anchor=False)
    st.caption("Resuelve el banco en 3D: onda, grietas, gases, movimiento de la roca, piso que queda y daño detrás de la voladura.")
    S, R = sup.datos()
    if R.aux or not R.ok or R.p.filas is not None or S["mod"] in ("orna", "zanja", "nivel", "rampa"):
        st.info("Este tipo de voladura no se puede simular como banco. Elige en «Voladura de superficie» un banco: tajo, cantera, desmonte o trinchera.")
        st.page_link(ss._pags["superficie"], label="Ir al diseño", icon=":material/terrain:")
        return
    p = R.p
    st.markdown(f"Banco de {p.H:g} m · malla {p.B:g} × {p.S:g} m · Ø {p.D:g} mm · {p.nf} filas · {R.t.Q:.0f} kg por taladro" + (f" · precorte de {len(R.pc)} taladros" if R.pc else ""))
    entero = st.radio("Qué se simula", ["Toda la malla", "Una franja, con más detalle"], horizontal=True, key="fe_en_t", help="La malla completa muestra todo el banco con sus salidas. La franja usa elementos más chicos: úsala para la fragmentación, los repiés y el daño a la pared.").startswith("Toda")
    c = st.columns(4)
    mal = c[0].selectbox("Malla de elementos", list(MALLAS), index=1, key="fe_ma_t", help="En la franja, elementos de 45, 33 o 25 cm para bancos de 10 a 15 m; crecen con la altura del banco. En la malla completa, unos 40, 90 o 250 mil elementos.")
    if entero:
        fi, fr = int(p.nf), int(p.nt)
        c[1].metric("Filas", fi)
        c[2].metric("Taladros por fila", fr)
    else:
        fi = c[1].number_input("Filas", 1, int(p.nf), min(int(p.nf), 3), key="fe_fi_t")
        fr = c[2].selectbox("Ancho de la franja", [1, 2, 3], format_func=lambda k: f"{k} espaciamiento{'s' if k > 1 else ''}", key="fe_fr_t", help="Se simula una franja del centro, entre dos planos de simetría. Con más espaciamientos se ven los retardos entre taladros.")
    ven = c[3].number_input("Tiempo tras cada salida (ms)", 10., 100., 30., 5., key="fe_ve_t") / 1000
    msup = macizo.superficie()
    nu = msup["nu"]
    con = st.toggle(f"Incluir fallas ({len(p.F)})", value=bool(p.F), disabled=not p.F, key="fe_fa_t")
    fam = [f for f in R.fam.out if f.s and f.s > 0]
    with st.expander("Esfuerzos in situ, agua y juntas", expanded=True):
        c = st.columns(3)
        kh = c[0].number_input("K = σh/σv", 0., 5., 1., .1, key="fe_k_t", help="Multiplica el peso de la roca a cada profundidad del banco.")
        tec = c[1].number_input("Esfuerzo horizontal adicional (MPa)", 0., 60., 0., .5, key="fe_te_t", help="Por la profundidad del tajo o por tectónica. Perpendicular a la pared, dificulta que se abra el precorte.")
        cj = c[2].toggle(f"Familias de juntas ({len(fam)})", value=bool(fam), disabled=not fam, key="fe_ju_t")
        c = st.columns(3)
        hay = c[0].toggle("Hay agua en el banco", key="fe_ha_t")
        fre = c[1].number_input("Profundidad del agua bajo la cresta (m)", 0., 200., 3., .5, key="fe_fr2_t", disabled=not hay)
        w_ = ss.get("agua_sup") in ("est", "flu")
        moj = c[2].toggle("Taladros con agua", w_, key=f"fe_mo_t{int(w_)}", help="El agua del espacio entre carga y pared no se comprime como el aire: la pared recibe mucha más presión. Importa sobre todo en el precorte.")
        jf = [dict(n=np.array([q.nx, q.ny, -q.nz]), s=float(f.s), largo=0., nom=f.n) for f in fam for q in [M.local(M.N(n=f.n, d=f.d, a=f.a, e=0., x=0., y=0., r=0), S["az"])]]
        ju = jf if cj else []
        _juntas(ju, MALLAS[mal][1] * max(1., p.H / 15), 0)
        if not fam:
            st.caption("Para incluir juntas, regístralas con su separación en «Voladura de superficie», sección Estructuras.")
        if moj and "ANFO" == (p.col.n if p.col else ""):
            st.warning("El ANFO no resiste el agua: con taladros mojados puede no detonar. Usa emulsión.")
    previo = lambda z: ((kh * p.sg * 9810 * z + tec * 1e6),) * 2
    o = _modelo("t")
    roca, _ = _roca("t", p.E, nu, p.sg, p.ucs, p.st, o)
    h = MALLAS[mal][1] * max(1., p.H / 15)
    if entero:
        h = fem.lado_talud(R, CELDAS[mal])
        _cuanto(p.nt * p.S * (p.nf * p.B + 2.5 * p.B + p.H / 3) * (p.H + p.J + 3), h, max(3000., S["vp"]), [q.ms / 1000 for q in R.hs], ven)
    fal = [dict(n=np.array([f.nx, f.ny, -f.nz]), p=np.array([f.x, f.y, 0.]), e=f.e, r=f.r if "r" in f else 3, nom=f.n) for f in p.F] if con else []
    for f, g in zip(fal, S["fal"]):
        f["r"] = int(g["r"])
    firma = ((kh, tec, hay and fre, moj, [(*q["n"], q["s"]) for q in ju]), [(q.id, round(q.x, 3), round(q.y, 3), q.ms, [(s.a, s.b, s.q) for s in q.t.segs]) for q in R.todos], mal, fi, fr, ven, entero, sorted(o.__dict__.items()), roca, p.cara, p.b1, [(f["nom"], *f["n"], *f["p"], f["e"], f["r"]) for f in fal])

    def armar():
        pr, ab = None, 0.
        if R.pc and fi >= p.nf:
            pr = _revisar(R, roca, previo(p.H / 2)[0], moj, o)
            ab = _dictamen(pr[0])[0]
        mo, C, q = fem.caso_talud(R, roca, h, int(fr), None if fi >= p.nf else int(fi), fallas=fal, factor=o.factor, precorte=ab, juntas=ju, previo=(kh, tec * 1e6), freatico=fre if hay else None, mojado=moj)
        x = N(pf=q.pf, hs=q.hs, H=p.H, zf=q.pf.zf, xl=max(z.x + p.H * z.hx / z.hz for z in q.hs), pared=M.pared(p, R.hs) if p.pared and fi >= p.nf else None, B=p.B, y=mo.W / 2 + .01, pre=pr, y0=q.y0)
        return mo, C, x
    r = _correr("t", firma, armar, ven, lambda mo: [(1, mo.W / 2 + .01)], o, 14)
    x = r.x
    X, _, Z = np.meshgrid(*(r.o[c] + (np.arange(r.tipo.shape[c]) + .5) * r.h for c in range(3)), indexing="ij")
    ini = (X < x.pf.cara(-Z)) | (-Z < x.pf.top(X))
    lim = x.pared.x(-Z) if x.pared else np.interp(-Z, [0, x.H], [x.hs[-1].x, x.xl])
    dis = ~ini & (-Z < x.zf) & (X < lim)
    vac = r.tipo == fem.VACIO
    esp = float(vac[dis].mean())
    atras = np.where(vac & (-Z < x.zf) & ~ini, X - lim, 0).max(0)                      # por y, z
    gri = np.where(((r.D > .9) | vac) & (-Z < x.zf) & ~ini, X - lim, 0).max(0)
    q90 = lambda a: float(np.percentile(np.maximum(a[:, (Z[0, 0] > -x.zf)], 0), 90))
    st.header("Resultado", anchor=False)
    metric_row([("Roca del diseño arrancada", f"{100 * esp:.0f} %"), ("Sobreexcavación atrás", f"{q90(atras):.1f} m"), ("Grietas atrás", f"{q90(gri):.1f} m"), ("Velocidad de la cara", f"{_vcara(r):.0f} m/s")])
    if esp < .85:
        q = dis & ~vac
        pie, par = float((q & (Z < -x.zf + x.H / 4)).sum() / q.sum()), float((q & (X > lim - x.B / 2)).sum() / q.sum())
        st.warning(f"Queda {100 * (1 - esp):.0f} % del diseño sin arrancar. De esa roca, {100 * pie:.0f} % está en el cuarto inferior del banco (repiés) y {100 * par:.0f} % junto a la {'pared' if x.pared else 'última fila'}.")
    zf = -x.zf
    pe = [(float(x.pf.cara(z)), -z) for z in np.linspace(0, x.zf, 12)] if x.pf.libre else []
    li = [(float(np.max(lim[:, 0, k])), Z[0, 0, k]) for k in range(Z.shape[2]) if Z[0, 0, k] > zf]
    lin = {0: [([(r.o[0], zf), (r.o[0] + r.h * r.tipo.shape[0], zf)], "#1f6fb2", "dash", "Piso"), (pe, "#7a5a3a", "solid", "Cara inicial"), (li, "#1f6fb2", "solid", "Pared de diseño" if x.pared else "Última fila")]}
    m_, a, b, p_, g_, c_, d_ = st.tabs(["Toda la malla (3D)", "Animación", "Banco que queda (3D)", "Precorte", "Fragmentos", "Proyección y pila", "Salidas y daño"])
    with m_:
        yy = [q.y for q in R.hs]
        yc = [min(yy) - p.S / 2, max(yy) + p.S / 2]
        xs, xi = (float(x.pf.cara(0.)), float(x.pf.cara(x.zf))) if x.pf.libre else (0., 0.)
        bl = [_prisma(*([(xs, y_, 0), (float(np.max(lim[:, 0, -1])) if x.pared else x.xl, y_, 0), (li[0][0] if li else x.xl, y_, zf), (xi, y_, zf)] for y_ in yc))]
        hechos = {q[3] for q in r.cargas}
        malla3d("t", r, ("Hacia el macizo (m)", "A lo largo del frente (m)", "z (m)"), bl[0], [((q.x, q.y, -q.z0), (q.x + q.hx * q.t.L, q.y, -(q.z0 + q.hz * q.t.L))) for q in [*R.hs, *R.pc] if q.id not in hechos],
                giro=(np.eye(3), np.array([0., x.y0, 0.])), ojo=(-1.3, -1.7, .9))
    with a:
        _resultado("t", r, {"Corte del banco por un taladro": 0}, {0: ("Hacia el macizo (m)", "z (m)")}, lin, None)
    with b:
        ver(hueco3d(r, vac, "Hacia el macizo (m)", "A lo largo del frente (m)", "z (m)", ojo=(-1.3, -1.6, .8)), "fe_h_t")
    with p_:
        _precorte(R, x.pre, fi >= p.nf)
    with g_:
        _curva("t", r, jf, msup["rqd"], (lambda z: R.k.pasa(z)) if R.kz else None, R.xp, True)
        if p.T > 1.1 * p.B:
            st.warning(f"El taco ({p.T:g} m) es más largo que el burden ({p.B:g} m): la parte alta del banco recibe poca energía y sale en bloques grandes. Prueba un taco más corto o una carga intermedia, y revisa la proyección.")
    with c_:
        _pila("t", r, False, (0., r.W), ("Hacia el macizo (m)", "A lo largo del frente (m)", "z (m)"), 3000)
        st.subheader("Proyección accidental", anchor=False)
        c = st.columns(3)
        Kr = c[0].number_input("K de la roca", 5., 40., 27., .5, key="fe_kr_t", help="Richards y Moore: 13.5 en rocas blandas de carbón; hasta 27 en roca dura.")
        fe, fp = c[1].number_input("Factor para equipos", 1., 5., 2., .5, key="fe_fe_t"), c[2].number_input("Factor para personas", 1., 8., 4., .5, key="fe_fp_t")
        b1 = M.burden_fila1(p)
        q = fem.proyeccion(max((z.q for z in R.t.segs), default=0.), min(b1.cresta, b1.pie), p.T, Kr, 90 - p.inc if p.inc else 80., p.D / 1000, R.t.l)
        st.dataframe([{"Mecanismo": n, "Alcance (m)": round(v), "Con factor para equipos (m)": round(v * fe), "Con factor para personas (m)": round(v * fp)} for n, v in zip(("Estallido de la cara", "Cráter en la boca", "Expulsión del taco"), q)], hide_index=True, width="stretch")
        st.caption("Richards y Moore (2004), con el tope de Lundborg. Reproduce sus tres incidentes medidos (140, 440 y 295 m) con K de 27 en granito y 13.5 en carbón. " + ("Con este taco, de más de 30 diámetros, el cráter en la boca es poco probable. " if p.T > .03 * p.D else "") + "La pila muestra dónde cae la roca si todo sale bien; esta tabla estima hasta dónde puede volar un fragmento suelto. El radio de seguridad lo fija el reglamento y tu plan de voladura, nunca esta app.")
    with d_:
        st.dataframe([{"Salida": i + 1, "Tiempo (ms)": round(s.t * 1000), "Roca desprendida (m³)": round(s.vol, 1), "Velocidad, P95 (m/s)": round(s.vmax, 1), "Lectura": "Precorte: no desplaza roca" if s.pre else "No rompió" if s.vol < .05 * p.B * p.S * p.H else "Rompe"}
                      for i, s in enumerate(r.s.salidas)], hide_index=True, width="stretch")
        dd = M.campo(R.p, R.hs, "d")
        st.dataframe([{"Profundidad detrás del diseño (m)": n, "Elementos finitos": round(v, 1), "Holmberg–Persson": round(u, 1)} for n, v, u in (("Roca agrietada", q90(gri), dd.pen[1]), ("Rotura intensa", q90(atras), dd.pen[2]))], hide_index=True, width="stretch")
        st.caption(f"El modelo cubre una franja de {r.W:.1f} m. El volumen desprendido incluye lo que se levanta bajo el piso por la sobreperforación.")
    st.caption(NOTA + f" Los lados de la franja son planos de simetría: representa una fila larga, no el borde de la voladura. Esta corrida: {_mil(r.n)} elementos de {100 * r.h:.0f} cm, {r.seg:.0f} s de cálculo.")


def _revisar(R, roca, sn, moj, o):
    """El precorte del diseño y otras separaciones, con el modelo fino."""
    q, p = R.pc[0], R.p
    s0 = q.t.segs[0]
    Q = q.t.Q / max(q.t.L - q.t.T, .1)                           # carga repartida en el largo con carga o cámara de aire
    corre = lambda f: fem.precorte(p.Dp / 1000, Q, s0.e.rho * 1000, s0.e.vod, q.S * f, roca, sn=sn, sp=sn, agua=moj, vg=o.vg)
    r = [corre(1.)]
    tope = 1.3 * fem.tope_formula(r[0].S_max, sn) / q.S          # más allá de la fórmula no cambia el resultado
    r += [corre(f) for f in (.64, .8, 1.25, 1.5625, 1.953, 2.44) if f < 1.3 or f <= tope]
    lim = fem.espaciamiento(r, sn)
    for z in r:
        z.lim, z.sn, z.q = lim, sn, Q
    return [r[0], *sorted(r[1:], key=lambda z: z.S)]


def _precorte(R, pr, todas):
    if not R.pc:
        st.info("El diseño no tiene precorte. Actívalo en «Voladura de superficie», sección Diseño.")
        return
    if not pr:
        st.info("Simula todas las filas para incluir la pared y el precorte.")
        return
    o, d = pr[0], _dictamen(pr[0])
    q = R.pc[0]
    metric_row([("Presión en la pared", f"{o.P / 1e6:.0f} MPa"), ("Grieta entre taladros", f"{100 * o.abierta:.0f} %"), ("Espaciamiento del diseño", f"{q.S:.2f} m"), ("Espaciamiento máximo", f"{o.lim:.2f} m")])
    (st.success if d[0] == 1 else st.warning if d[0] == .5 else st.error)(f"{d[1]}. " + {1.: "La voladura rompe contra esa grieta.", .5: "En el banco se usa una grieta a medias. Cierra el espaciamiento o sube la carga."}.get(
        d[0], "En el banco se detona el precorte sin grieta previa. Cierra el espaciamiento, sube la carga o revisa el esfuerzo horizontal."))
    if o.P / 1e6 > R.p.ucs:
        st.warning(f"La presión supera la resistencia de la roca ({R.p.ucs:.0f} MPa): tritura la pared alrededor de cada taladro. Usa una carga más delgada.")
    qk = M.carga_konya(o.S, R.p.E)
    if o.S >= .6 and o.q < qk:
        st.warning(f"La carga ({o.q:.2f} kg/m) es menor que la mínima de Konya para este espaciamiento y esta roca: {qk:.2f} kg/m.")
    st.plotly_chart(_ver_corte(o.D, o.h, f"Corte horizontal entre dos taladros, con elementos de {100 * o.h:.1f} cm"), width="stretch", key="fe_pre_t")
    st.dataframe([{"Espaciamiento (m)": round(z.S, 2), "En diámetros": round(1000 * z.S / R.p.Dp, 1), "Grieta (%)": round(100 * z.abierta), "Daño hacia la pared (m)": round(z.dano, 2), "Carga mínima, Konya (kg/m)": round(M.carga_konya(z.S, R.p.E), 2) if z.S >= .6 else None, "Resultado": _dictamen(z)[1].split(":")[0]}
                  for z in sorted(pr, key=lambda z: z.S)], hide_index=True, width="stretch")
    st.caption("Se resuelve aparte, con elementos mucho más finos que los del banco y el taladro dibujado en la malla. Supone todos los taladros del precorte a la vez. El espaciamiento máximo es 0.8 del mayor que une: "
               "ese margen sale de ocho tajeos de la mina Chambishi, con 45 a 60 MPa (Huo y otros, 2025). " + f"Tampoco puede pasar de {fem.tope_formula(1., o.sn):.1f} veces la fórmula de Hustrulid (NIOSH), S = d·(P + σt)/(σt + σn), que aquí da {o.S_max:.2f} m. " +
               "La carga mínima es la de Konya y Konya (2020). Las juntas que cortan la línea pueden desviar la grieta y aquí no se ven.")


def _vcara(r):
    """Velocidad media de la roca desprendida en la salida que más mueve."""
    v = [float(np.sqrt((v ** 2).sum(1)).mean()) for _, p, v in r.s.vuelo if len(p) > 20]
    return max(v, default=0.)


# ================================================================ DAÑO EMPÍRICO
COL = ["Perfil", "Ø taladro (mm)", "Ø carga (mm)", "Densidad (g/cm³)", "VOD (m/s)", "Energía (MJ/kg)", "Largo de carga (m)"]
MET = ["Holmberg–Persson", "Heelan", "Energía"]


def _del_diseno():
    """Perfiles de los dos diseños de la sesión: {nombre: filas}."""
    o, G = [], {}
    d = ss.get("_fem")
    if d:
        H = d["holes"]
        for z in dict.fromkeys(H.zona[H.kg > 0]):
            q = H[(H.zona == z) & (H.kg > 0)].iloc[0]
            ro, vod = d["exps"].get(q.explosivo) or next(iter(d["exps"].values()))
            L = sum(b - a for a, b, _ in q.cargas)
            ql = q.kg / L
            o.append([z, q.d_mm, min(q.d_mm, 1000 * math.sqrt(4 * ql / math.pi / ro)), ro / 1000, float(vod), 3.8, L, ql, q.explosivo])
        v = {}
        for f in o:                                              # una fila por carga distinta
            v.setdefault((f[1], round(f[7], 2), round(f[6], 1), f[8]), f)
        G["Mi malla subterránea"] = [f[:7] for f in v.values()][:4]
    o = []
    if "S" in ss:
        _, R = sup.datos()
        if not R.aux and R.ok:
            for n, q in (("Producción", next((h for h in R.hs if not h.buf), None)), ("Amortiguación", next((h for h in R.hs if h.buf), None)), ("Precorte", (R.pc or [None])[0])):
                if q is not None and q.t.segs:
                    s, D = q.t.segs[0], R.p.Dp if q.pc else R.p.D
                    ql = q.t.Q / q.t.l
                    o.append([n, D, min(D, 1000 * math.sqrt(4 * ql / math.pi / s.e.rho / 1000)), s.e.rho, float(s.e.vod), s.e.en, q.t.l])
    if o:
        G["Mi voladura de superficie"] = o
    return G


def empirico():
    st.title("Daño empírico", anchor=False)
    st.caption("Compara hasta dónde daña cada perfil de carga con tres métodos: Holmberg–Persson, Heelan y energía. Úsalo para elegir la carga del contorno, del precorte o de la fila amortiguada.")
    des = _del_diseno()
    op = ["Un ejemplo", *des]
    de = st.radio("Empezar con", op, index=min(1, len(op) - 1), horizontal=True, help="Los perfiles se toman de «Malla y voladura» y de «Voladura de superficie» si ya los abriste.")
    ej = [["ANFO a taladro lleno", 45., 45., .82, 4000., 3.8, 3.], ["Emulsión 1 1/4\"", 45., 32., 1.13, 5000., 3.3, 3.], ["Contorno, tubo de 17 mm", 45., 17., 1.1, 4000., 3.3, 3.]]
    base = des.get(de) or ej
    C = st.column_config.NumberColumn
    df = memoria.tabla("de_perf", lambda: pd.DataFrame(base, columns=COL).round({COL[1]: 0, COL[2]: 1, COL[3]: 2, COL[4]: 0, COL[5]: 2, COL[6]: 2}), (de, base), num_rows="dynamic", hide_index=True, width="stretch",
                       column_config={COL[1]: C(min_value=20., max_value=450., default=45.), COL[2]: C(min_value=5., max_value=450., default=32.), COL[3]: C(min_value=.2, max_value=1.8, default=1.1),
                                      COL[4]: C(min_value=1000., max_value=8500., default=4000.), COL[5]: C(min_value=.5, max_value=8., default=3.5), COL[6]: C(min_value=.2, max_value=60., default=3.)})
    P = [(str(q[0]) if isinstance(q[0], str) and q[0].strip() else f"Perfil {i + 1}", dano.columna(q[1], q[2], q[3], q[4], q[6], q[5])) for i, q in enumerate(df.itertuples(index=False)) if not any(pd.isna(v) for v in q[1:])][:6]
    if not P:
        st.info("Agrega al menos un perfil completo.")
        return
    with st.expander("Roca y leyes", expanded=False):
        m = macizo.actual()
        macizo.resumen(st, m, ("ucs", "gamma", "e", "nu", "st"))
        c = st.columns(4)
        K, al = macizo.campo(c[0], "hp_k"), macizo.campo(c[1], "hp_a")
        fd, fr = macizo.campo(c[2], "f_dano"), macizo.campo(c[3], "f_rot")
        c = st.columns(2)
        sub = c[0].number_input("Heelan: tiempo de subida de la presión en 45 mm (ms)", .01, 5., .1, .01, format="%.2f", help="Con 0.1 ms, Heelan queda en el mismo orden que Holmberg–Persson para taladros de 45 mm. En otros diámetros se escala en proporción.")
        esc = c[1].toggle("Ajustar Heelan a Holmberg–Persson", value=True, help="Iguala los dos a la distancia de un tercio de la carga del primer perfil. Así Heelan aporta la forma del daño y tu ley calibrada, el tamaño.")
        st.caption("K, α y los factores de daño son los de «Macizo rocoso»: lo que cambies aquí cambia en toda la app.")
    E0, nu, ro = m["e"] * 1e9, m["nu"], m["gamma"] * 1000
    mu = E0 / 2 / (1 + nu)
    cs, cp = math.sqrt(mu / ro), math.sqrt(E0 * (1 - nu) / (1 + nu) / (1 - 2 * nu) / ro)
    pc = macizo.ppv_critica(m)
    u = (fr * pc, fd * pc)
    he = lambda c, r, z: dano.heelan(c, r, z, cp, cs, mu, sub * c["d"] / .045)
    r0 = max(P[0][1]["L"] / 3, P[0][1]["d"] * 2)
    k = float(dano.hp_columna(P[0][1], np.array([r0]), P[0][1]["L"] / 2, K, al)[0] / max(he(P[0][1], np.array([r0]), P[0][1]["L"] / 2)[0], 1e-9)) if esc else 1.
    fun = {MET[0]: lambda c, r, z: dano.hp_columna(c, r, z, K, al), MET[1]: lambda c, r, z: k * he(c, r, z)}
    F = []
    for n, c in P:
        L = c["L"]
        a = {q: [dano.alcance(lambda r: fun[q](c, r, L / 2), v, c["d"] / 2) for v in u] for q in MET[:2]}
        F.append({"Perfil": n, "Carga (kg/m)": round(c["q"], 2), "Presión en la pared (MPa)": round(c["pb"] / 1e6), "Rotura H–P (m)": round(a[MET[0]][0], 2), "Daño H–P (m)": round(a[MET[0]][1], 2),
                  "Triturado, Esen (m)": round(dano.triturado(c, E0, nu, m["ucs"] * 1e6), 2), "Rotura Heelan (m)": round(a[MET[1]][0], 2), "Daño Heelan (m)": round(a[MET[1]][1], 2), "Energía a 1 m (MJ/t)": round(float(dano.energia_columna(c, np.array([1.]), L / 2, m["gamma"])[0]), 2)})
    st.subheader("Alcance a media carga", anchor=False)
    st.dataframe(F, hide_index=True, width="stretch")
    st.caption(f"Rotura: PPV sobre {_mil(u[0])} mm/s. Daño: sobre {_mil(u[1])} mm/s, que es σt·Vp/E por el factor de «Macizo rocoso»." + (f" Heelan va multiplicado por {k:.2f} para ajustarse a Holmberg–Persson." if esc else "") + " Triturado: radio desde el eje, Esen y otros (2003), 92 ensayos en concreto.")
    if len(F) > 1:
        a, b = min(F, key=lambda q: q["Daño H–P (m)"]), max(F, key=lambda q: q["Daño H–P (m)"])
        if b["Daño H–P (m)"] > a["Daño H–P (m)"]:
            st.success(f"El que menos daña es **{a['Perfil']}**: {a['Daño H–P (m)']:.2f} m, frente a {b['Daño H–P (m)']:.2f} m de {b['Perfil']}.")
    st.subheader("Halos alrededor del taladro", anchor=False)
    met = st.radio("Método", MET, horizontal=True, key="de_met")
    Lm = max(c["L"] for _, c in P)
    an = max(1., min(12., 1.6 * max(max(q["Daño H–P (m)"], q["Daño Heelan (m)"]) for q in F)))
    x, z = np.linspace(-an, an, 61), np.linspace(-an * .7, Lm + an * .7, 80)
    from plotly.subplots import make_subplots
    g = make_subplots(1, len(P), shared_yaxes=True, subplot_titles=[n for n, _ in P], horizontal_spacing=.02)
    for i, (n, c) in enumerate(P, 1):
        X, Z = np.meshgrid(np.abs(x[30:]), z)
        V = dano.energia_columna(c, X, Z, m["gamma"]) if met == MET[2] else fun[met](c, X, Z)
        V = np.c_[V[:, :0:-1], V]
        lo, hi, tit = (-2, 1, "MJ/t") if met == MET[2] else (math.log10(u[1]) - 1, math.log10(u[0]) + .4, "mm/s")
        tk = np.arange(math.ceil(lo), math.floor(hi) + 1)
        g.add_trace(go.Heatmap(x=x, y=z, z=np.log10(np.maximum(V, 1e-9)), customdata=V, zmin=lo, zmax=hi, colorscale=ESC[0], showscale=i == 1, colorbar=dict(title=tit, thickness=12, tickvals=tk, ticktext=[f"{10. ** q:g}" for q in tk]),
                               hovertemplate="r %{x:.2f} · z %{y:.2f}<br>%{customdata:.3g} " + tit + "<extra></extra>"), 1, i)
        if met != MET[2]:
            for v, col, nom in ((u[0], "#ffffff", "Rotura"), (u[1], "#4cc9f0", "Daño")):
                g.add_trace(go.Contour(x=x, y=z, z=V, contours=dict(start=v, end=v, size=1, coloring="lines"), colorscale=[[0, col], [1, col]], line=dict(width=2.5), showscale=False, hoverinfo="skip", name=nom, showlegend=False), 1, i)
        g.add_trace(go.Scatter(x=[0, 0], y=[0, c["L"]], mode="lines", line=dict(color="#7CFC9A", width=4), showlegend=False, hoverinfo="skip"), 1, i)
        g.update_xaxes(title="m", row=1, col=i, range=[-an, an])
    g.update_yaxes(scaleanchor="x", title="Desde el fondo de la carga (m)", row=1, col=1)
    g.update_layout(height=560, margin=dict(l=8, r=8, t=36, b=8))
    st.plotly_chart(g, width="stretch", key="de_halo")
    st.caption("Verde: la carga." + (" Línea blanca: rotura. Celeste: daño." if met != MET[2] else "") + (" Heelan incluye la dirección: cerca de los extremos de la carga la onda es distinta que al costado, y el cebo al fondo la empuja hacia arriba." if met == MET[1] else ""))
    r = np.geomspace(max(.05, min(c["d"] for _, c in P)), max(6., 2 * an), 60)
    f = go.Figure()
    pal = ["#1f6fb2", "#c8553d", "#2a9d4a", "#8a3ffc", "#b28600", "#005d5d"]
    for (n, c), col in zip(P, pal):
        for q, ra in ((MET[0], "solid"), (MET[1], "dash")):
            f.add_trace(go.Scatter(x=r, y=fun[q](c, r, c["L"] / 2), name=f"{n} · {q}", line=dict(color=col, dash=ra, width=2)))
    for v, t in ((u[0], "Rotura"), (u[1], "Daño")):
        f.add_hline(y=v, line=dict(color="#888", dash="dot"), annotation_text=t)
    f.update_xaxes(type="log", title="Distancia al taladro (m)")
    f.update_yaxes(type="log", title="PPV (mm/s)")
    f.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation="h", y=-.25))
    st.plotly_chart(f, width="stretch", key="de_dec")
    st.caption("Heelan (1953) resuelve un cilindro corto presurizado en roca elástica; aquí se suman tramos a lo largo de la carga con su VOD. Vale lejos del taladro: no incluye el campo muy cercano, la cara libre ni la roca rota. "
               "La presión en la pared usa la misma ley de gases que los elementos finitos. La energía es la de Kleine y no tiene un umbral de daño propio.")
