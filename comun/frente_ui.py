"""Pestañas nuevas de la malla: fallas en el frente y daño hacia el sostenimiento."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import estructuras as es
from comun import macizo as mz
from core import energy as en
from nucleo import dano, frente, vistas3d
from vistas.dibujo import ver as ver3d

ss = st.session_state
COL_F = ["#8a3ffc", "#d02670", "#005d5d", "#9f1853", "#002d9c", "#b28600"]


def reglas():
    d = frente.Reglas()
    return frente.Reglas(**{k: ss.get(f"rg_{k}", getattr(d, k)) for k in d.__dataclass_fields__})


def aplicar(res, cost, F=None, m=None):
    """Aplica las reglas a la malla antes de calcular energía, secuencia y PDF. Devuelve lo que cambió."""
    F, R, rumbo = es.fallas() if F is None else F, reglas(), m or mz.datos()["rumbo"]
    if not F:
        return None
    H, T, av = frente.ajustar(res.holes, F, rumbo, R, res.p.get("f_lado"))
    antes = res.holes.copy()
    o = dict(tabla=T, avisos=av, antes=antes, guias=0, kg0=float(antes.kg.sum()), kg1=float(H.kg.sum()))
    if not R.activas:
        return o
    G = frente.taladros_guia(res.holes, F, rumbo, R) if R.guias else []
    res.holes = H
    if G:
        rel = pd.DataFrame(G)
        res.relief = rel if res.relief is None or not len(res.relief) else pd.concat([res.relief, rel], ignore_index=True)
    o["guias"] = len(G)
    d_vol = o["kg1"] - o["kg0"]
    if res.labor == "Producción":                          # el resumen es de una sola voladura
        ids = en.blast_holes(res, "voladura").id
        d_vol = float(H.kg[H.id.isin(ids)].sum() - antes.kg[antes.id.isin(ids)].sum())
        for k, z in (("Explosivo de toda la malla dibujada (kg)", H.grupo >= 0), ("Chimenea slot: explosivo (kg)", H.grupo < 0)):
            if k in res.summary:
                res.summary[k] += float(H.kg[z].sum() - antes.kg[z].sum())
    _resumen(res.summary, d_vol, sum(g["L"] for g in G) * res.p.get("f_perf", 1.0), len(G), cost)
    fase = "8. Fallas en el frente" if m is None else "8. Fallas en la labor"
    res.log.add(fase, "Fallas consideradas", "N°", len(F), "", ", ".join(f"{f['n']} {f['d']:.0f}/{f['a']:03.0f}" for f in F))
    res.log.add(fase, "Taladros con cambio de carga", "N°", int((T["Antes (kg)"] != T["Después (kg)"]).sum()) if len(T) else 0, "",
                f"margen {R.margen:.2f} m; contorno × {R.f_contorno:g} a menos de {R.dist_contorno:.2f} m")
    res.log.add(fase, "Explosivo retirado", "ΔQ", o["kg0"] - o["kg1"], "kg", "criterio editable, por validar en campo")
    res.warnings += av
    return o


def _resumen(S, dkg, m, n, cost):
    vol, ton = S["Volumen roto (m³)"], S["Tonelaje roto (t)"]
    S["Explosivo total (kg)"] += dkg
    S["Factor de carga (kg/m³)"] = S["Explosivo total (kg)"] / vol
    S["Factor de carga (g/t)"] = 1000 * S["Explosivo total (kg)"] / ton
    S["Perforación total (m)"] += m
    S["Perforación específica (m/m³)"] = S["Perforación total (m)"] / vol
    S["N° taladros vacíos"] += n
    dc = dict(e=dkg * cost["exp"], d=m * cost["drill"])
    if "Costo explosivo (US$)" in S:
        S["Costo explosivo (US$)"] += dc["e"]
        S["Costo perforación (US$)"] += dc["d"]
        t = dc["e"] + dc["d"]
        S["Costo total por disparo (US$)"] += t
        S["Costo por tonelada (US$/t)"] = S["Costo total por disparo (US$)"] / ton
        if "Costo por metro de avance (US$/m)" in S:
            S["Costo por metro de avance (US$/m)"] = S["Costo total por disparo (US$)"] / S["Avance por disparo (m)"]


def _segmentos(holes, emap, e0):
    return en.segments(None, emap, e0, holes)


def calcular_dano(res, rock, emap, e0):
    """Se calcula siempre que se dibuja la malla, para que el sostenimiento reciba la última versión."""
    m, H = mz.datos(), res.holes
    q = H[H.kg > 0]
    y = float((q.Lt.median() + q.L.median()) / 2) if len(q) else 1.0
    u = [m[k] * rock.ppv_crit for k in ("f_dano", "f_rot", "f_ext")]
    pf = dano.perfil(res.view2d["outline"], _segmentos(H, emap, e0), y, u, m["hp_k"], m["hp_a"])
    ss["_perfil"] = dict(pf, umbrales=u, y=y)
    return dict(dano=dano.resumen(pf, 0), rotura=dano.resumen(pf, 1), extension=dano.resumen(pf, 2), umbrales=u)


LADOS = {"corona": ("Corona", "Techo"), "der": ("Hastiales", "Hastial derecho"), "izq": ("Hastiales", "Hastial izquierdo")}


def _taladros_lado(H, k):
    z = H.zona == LADOS[k][0]
    return z if k == "corona" else z & ((H.X0 > 0) if k == "der" else (H.X0 < 0))


def factores_contorno(res, rock, emap, e0, adm, fmin, K, alpha, f_dano):
    """Factor de carga y espaciamiento por lado para que el contorno no dañe más allá de adm (m).

    La PPV de Holmberg–Persson crece con la carga elevada a α, así que el factor sale directo. Con S y q multiplicados por lo mismo el burden que rompe
    cada taladro no cambia. No se baja más de lo que sirve: si las ayudas ya dañan más, rebajar el contorno no gana nada."""
    H, thr = res.holes, f_dano * rock.ppv_crit
    q = H[H.kg > 0]
    y = float((q.Lt.median() + q.L.median()) / 2)
    pf = dano.perfil(res.view2d["outline"], _segmentos(H, emap, e0), y, [thr], K, alpha)
    X = pf["P"] + pf["N"] * adm
    Q = np.c_[X[:, 0], np.full(len(X), y), X[:, 1]]
    ppv = lambda D: en.hp_ppv(Q, _segmentos(D, emap, e0), K, alpha) if len(D) else np.zeros(len(Q))
    vo, arriba = ppv(H[~H.zona.isin(("Corona", "Hastiales")) & (H.kg > 0)]), pf["zona"] != "Piso"
    out = {}
    for k, (_, zona) in LADOS.items():
        z, c = pf["zona"] == zona, _taladros_lado(H, k) & (H.kg > 0)
        if not z.any() or not c.any():
            continue
        # en cada punto, no solo en los de su lado: un taladro de esquina daña también el techo o el hastial vecino
        f = float(((np.maximum(thr, vo) / np.maximum(ppv(H[c]), 1e-9))[arriba] ** (1 / alpha)).min())
        out[k] = dict(f=float(np.clip(f, fmin, 1.0)), antes=float(pf["pen"][0][z].max()), medio=float(pf["pen"][0][z].mean()), ayudas=bool((vo[z] > thr).any()), tope=f < fmin)
    return out


def contorno_dano(res0, rock, emap, e0, correr, previo=None):
    """Ajuste automático del contorno al daño admisible. previo: lo que ya pidieron las juntas."""
    ss["_cd"] = None
    with st.sidebar.expander("Control de daño (McKenzie)", expanded=bool(ss.get("cd_on"))):
        on = st.toggle("Ajustar el contorno al daño admisible", value=False, key="cd_on",
                       help="Baja juntos la carga y el espaciamiento de la corona y los hastiales hasta que la zona con grietas nuevas no pase del valor admisible.")
        adm = st.number_input("Daño admisible fuera del contorno (m)", 0.10, 3.0, 0.50, 0.05, key="cd_adm")
        fmin = st.number_input("Factor mínimo de carga", 0.20, 1.0, 0.40, 0.05, key="cd_fmin", help="Por debajo, los taladros quedan demasiado juntos o la carga no se puede armar.")
    if not on:
        return res0
    m = mz.datos()
    F = factores_contorno(res0, rock, emap, e0, adm, fmin, m["hp_k"], m["hp_a"], m["f_dano"])
    f = {k: round(v["f"], 3) for k, v in F.items()}
    d = ss["_cd"] = dict(F=F, adm=adm, n0=len(res0.holes), kg0=float(res0.holes.kg.sum()), n1=len(res0.holes), kg1=float(res0.holes.kg.sum()))
    if not f or min(f.values()) >= 0.995:
        return res0
    previo = dict(previo or {})
    fl = previo.pop("f_lado", None) or {}
    fl = fl | {k: fl.get(k, 1.0) * v for k, v in f.items()}
    con = correr(**previo, f_lado=fl)
    con.p["f_lado"] = {k: fl.get(k, 1.0) for k in LADOS}
    con.warnings += [w for w in res0.warnings if w not in con.warnings and "junta" in w.lower()]
    con.log.add("5. Contorno — daño admisible", "Daño admisible fuera del contorno", "d_adm", adm, "m", "criterio de McKenzie con la PPV de Holmberg–Persson")
    for k, v in f.items():
        con.log.add("5. Contorno — daño admisible", f"Factor de carga y espaciamiento, {LADOS[k][1].lower()}", "f", v, "", "(umbral / PPV)^(1/α)")
    d.update(n1=len(con.holes), kg1=float(con.holes.kg.sum()))
    return con


def _mover(x):
    ss.cx_on, ss.cx_val = True, float(x)


def _dibujo(res, F, holes, y=0.0, mapa=None):
    ol = np.array(res.view2d["outline"])
    x0, x1, z0, z1 = ol[:, 0].min() - .6, ol[:, 0].max() + .6, ol[:, 1].min() - .6, ol[:, 1].max() + .6
    f = go.Figure()
    if mapa is not None:
        xs, zs, V, tit, esc, rango = mapa
        f.add_trace(go.Heatmap(x=xs, y=zs, z=V, colorscale=esc, zmin=rango[0], zmax=rango[1], colorbar=dict(title=tit, thickness=12),
                               hovertemplate="x %{x:.2f} · z %{y:.2f}<br>%{z:.3g}<extra></extra>"))
    f.add_trace(go.Scatter(x=ol[:, 0], y=ol[:, 1], mode="lines", line=dict(color="#333", width=2.5), name="Contorno", hoverinfo="skip"))
    X, Z = holes.X0 + holes.ux / holes.uy * y, holes.Z0 + holes.uz / holes.uy * y
    ch = holes.get("_cambia", pd.Series(False, index=holes.index))
    for c, nom, col in ((~ch, "Taladros", "#5b6770"), (ch, "Con aviso o ajuste", "#e8590c")):
        if c.any():
            f.add_trace(go.Scatter(x=X[c], y=Z[c], mode="markers+text", text=holes.id[c].astype(str), textposition="top center",
                                   textfont=dict(size=10), marker=dict(size=9, color=col, line=dict(color="white", width=1)), name=nom,
                                   hovertemplate="T%{text}<extra></extra>"))
    if res.relief is not None and len(res.relief):
        f.add_trace(go.Scatter(x=res.relief.x, y=res.relief.y, mode="markers", name="Vacíos",
                               marker=dict(size=9, color="white", line=dict(color="#222", width=1.5)), hoverinfo="skip"))
    for i, k in enumerate(frente.planos(F, mz.datos()["rumbo"])):
        t = frente.traza(k, y, x0, x1, z0, z1)
        if t is None:
            continue
        s = max(math.hypot(k["nv"][0], k["nv"][2]), 0.05)
        f.add_trace(go.Scatter(x=[p[0] for p in t], y=[p[1] for p in t], mode="lines", name=f"{k['n']} ({k['e'] / s:.2f} m en el plano)",
                               line=dict(color=COL_F[i % len(COL_F)], width=4)))
    f.update_xaxes(range=[x0, x1], title="x (m), derecha mirando el frente", constrain="domain")
    f.update_yaxes(range=[z0, z1], title="z (m)", scaleanchor="x")
    f.update_layout(height=560, plot_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.14))
    return f


def reglas_ui():
    R = frente.Reglas()
    with st.expander("Reglas de ajuste (editables)"):
        st.caption("Son criterios prácticos por validar en tu mina, no normas. El factor 0.6 del contorno sale de un solo caso "
                   "(0.12 kg/m en zona de cizalla contra 0.20 kg/m en el resto).")
        st.toggle("Aplicar los ajustes a la malla", value=True, key="rg_activas")
        c = st.columns(3)
        c[0].number_input("Material inerte a cada lado de la falla (m)", 0.0, 1.0, R.margen, 0.05, key="rg_margen")
        c[1].number_input("Tramo mínimo de carga (diámetros)", 0.0, 30.0, R.tramo_min, 1.0, key="rg_tramo_min")
        c[2].number_input("Falla casi paralela si el ángulo es menor a (°)", 2.0, 30.0, R.ang_paralela, 1.0, key="rg_ang_paralela")
        c[0].number_input("Influencia en el contorno (m)", 0.0, 3.0, R.dist_contorno, 0.05, key="rg_dist_contorno")
        c[1].number_input("Factor de carga del contorno cercano", 0.2, 1.0, R.f_contorno, 0.05, key="rg_f_contorno")
        c[2].toggle("También en el cuele", value=False, key="rg_en_cuele",
                    help="Quitar carga en el cuele puede hacer fallar el disparo; lo normal es moverlo.")
        c[2].toggle("Taladros guía sin carga", value=False, key="rg_guias",
                    help="Entre los taladros de contorno vecinos a la falla.")


def pestana_fallas(res, rock, emap, e0, aj):
    F, fam, m = es.fallas(), es.familias(), mz.datos()
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    mz.campo(c1, "rumbo")
    c2.page_link(ss._pags["disc"], label="Mapear familias y agregar fallas", icon=":material/add_circle:")
    if not F:
        st.info("Todavía no hay fallas. Agrégalas en «Discontinuidades y fallas» y aquí verás qué taladros cruzan, el ajuste "
                "propuesto y la energía que se pierde al otro lado.")
    else:
        reglas_ui()
        if aj:
            c = st.columns(3)
            c[0].metric("Taladros con aviso o ajuste", len(aj["tabla"]))
            c[1].metric("Explosivo", f"{aj['kg1']:.1f} kg", f"{aj['kg1'] - aj['kg0']:+.1f} kg", delta_color="off")
            c[2].metric("Taladros guía", aj["guias"])
            if not ss.get("rg_activas", True):
                st.warning("Los ajustes no se están aplicando: la malla sale con la carga original.")
                for a in aj["avisos"]:                         # con los ajustes activos ya salen arriba, en el encabezado
                    st.warning(a)
        _cuele(res, F, m["rumbo"])
        H = res.holes.assign(_cambia=res.holes.id.isin(aj["tabla"]["Taladro"]) if aj is not None and len(aj["tabla"]) else False)
        L = float(H.L.max())
        c1, c2 = st.columns([1.6, 1])
        ver = c1.radio("Mostrar", ["Vista 3D", "Posición de las fallas", "Energía que llega (kg/t)", "Energía perdida por las fallas (%)",
                                   "PPV con las fallas (mm/s)"], horizontal=True, key="fr_ver")
        y = c2.slider("Profundidad desde el frente (m)", 0.0, round(L, 1), round(L * 0.6, 1), 0.1, key="fr_y")
        mapa = None
        if ver not in ("Vista 3D", "Posición de las fallas"):
            seg = _segmentos(res.holes, emap, e0)
            ol = np.array(res.view2d["outline"])
            xs, zs = np.linspace(ol[:, 0].min() - .6, ol[:, 0].max() + .6, 80), np.linspace(ol[:, 1].min() - .6, ol[:, 1].max() + .6, 80)
            Xg, Zg = np.meshgrid(xs, zs)
            P, pl = np.c_[Xg.ravel(), np.full(Xg.size, y), Zg.ravel()], frente.planos(F, m["rumbo"])
            if ver.startswith("PPV"):
                V = frente.campo(P, seg, pl, "v", K=m["hp_k"], alpha=m["hp_a"])
                mapa = (xs, zs, V.reshape(Xg.shape), "mm/s", "YlOrRd", (0, 6 * rock.ppv_crit))
            else:
                V = frente.campo(P, seg, pl, "e", rho=rock.rho)
                if ver.startswith("Energía perdida"):
                    V0 = frente.campo(P, seg, [], "e", rho=rock.rho)
                    mapa = (xs, zs, (100 * (1 - V / np.maximum(V0, 1e-12))).reshape(Xg.shape), "%", "Purples", (0, 100))
                else:
                    mapa = (xs, zs, V.reshape(Xg.shape), "kg/t", "YlOrRd", (0, float(np.percentile(V, 95))))
        if ver == "Vista 3D":
            ver3d(vistas3d.malla_con_fallas(res, F, m["rumbo"], set(aj["tabla"]["Taladro"]) if aj and len(aj["tabla"]) else set()), "fr_3d")
        else:
            st.plotly_chart(_dibujo(res, F, H, y, mapa), width="stretch", key="fr_fig")
        st.caption("La energía que pasa usa la tabla 17.2 del manual: una falla cerrada absorbe 10 %, una abierta menos de 0.5 mm 30 %, "
                   "una de 0.5 a 1 mm 60 % y una con panizo 90 %. La PPV baja con la raíz. Es una aproximación, no una simulación de onda.")
        if aj and len(aj["tabla"]):
            st.dataframe(aj["tabla"], hide_index=True, width="stretch")
    st.subheader("Familias y contorno")
    if not fam:
        st.caption("Aún no hay familias. Se identifican en «Discontinuidades y fallas».")
        return
    if ss.get("fam_ejemplo"):
        st.warning("Estas familias salen de los datos de ejemplo. Carga tu mapeo antes de usarlas.")
    E = frente.familias_en_labor(fam, m["rumbo"])
    st.dataframe(pd.DataFrame([{"Familia": e["nombre"], "Buz./Dir.": f"{e['dip']:.0f}/{e['dipdir']:03.0f}", "Condición": e["cal"],
                                "Ajuste RMR": e["pts"], "Ángulo con la corona (°)": None if e["corona"] is None else round(e["corona"]),
                                "Ángulo con los hastiales (°)": None if e["hastial"] is None else round(e["hastial"]), "Motivo": e["txt"]}
                               for e in E]), hide_index=True, width="stretch")
    st.caption("El efecto de las familias en la malla está en la pestaña «Juntas en la malla».")


def _cuele(res, F, rumbo):
    H, cx, cz = res.holes, *res.p["cut_center"]
    A = H[H.cuele.astype(bool)]
    if A.empty:
        return
    a1 = A[A.zona == "Arranque"] if (A.zona == "Arranque").any() else A
    medio = min(float(np.hypot(a1.x - cx, a1.y - cz).max()), 0.5)
    ab = [p[0] for _, c in res.view2d.get("openings", []) for p in c]
    lim = max(0.0, res.view2d["dims"][0] / 2 - (max(abs(x - cx) for x in ab) if ab else medio) - 0.25)
    libre, x = frente.mover_cuele((cx, cz), medio, float(H.L.max()), F, rumbo, lim)
    if libre:
        st.success("El arranque queda libre de fallas en toda su longitud.")
    elif x is None:
        st.warning(f"Una falla atraviesa el arranque y no hay sitio para esquivarla moviéndolo de lado (hasta ±{lim:.2f} m). "
                   "Prueba otra altura del cuele o un cuele más compacto.")
    elif res.p.get("selective"):
        st.warning(f"Una falla atraviesa el arranque. Quedaría libre en x = {x:+.2f} m, pero en la voladura selectiva el cuele lo ubica el orden de disparo.")
    else:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.warning(f"Una falla atraviesa el arranque. Queda libre en x = {x:+.2f} m.")
        c2.button("Mover el cuele ahí", on_click=_mover, args=(x,), width="stretch")


def pestana_dano(res, rock, emap, e0):
    pf, M = ss["_perfil"], ss.malla
    st.caption("PPV de Holmberg–Persson medida hacia afuera del contorno. La zona que supera el umbral de rotura se toma como "
               "sobrerotura y agranda la sección que hay que sostener; la zona dañada define hasta dónde deben pasar los pernos.")
    c = st.columns(5)
    for i, k in enumerate(("f_ext", "f_dano", "f_rot", "hp_k", "hp_a")):
        mz.campo(c[i], k, suf="_t")
    z = ("Techo", "Hastial izquierdo", "Hastial derecho", "Piso")
    U = M["umbrales"]
    st.dataframe(pd.DataFrame([{"Nivel de McKenzie": f"{n} ({u:,.0f} mm/s)"} | {k: ("≥ " if M[d][k] >= pf["tope"] - .06 else "") + f"{M[d][k]:.2f} m" for k in z}
                               for n, d, u in (("Se alargan grietas que ya existen", "extension", U[2]), ("Daño: grietas nuevas", "dano", U[0]), ("Rotura: sobrerotura inmediata", "rotura", U[1]))]),
                 hide_index=True, width="stretch")
    d = ss.get("_cd")
    if d:
        fila = [{"Lado": LADOS[k][1], "Máximo antes (m)": round(v["antes"], 2), "Máximo ahora (m)": round(M["dano"][LADOS[k][1]], 2),
                 "Medio antes (m)": round(v["medio"], 2), "Medio ahora (m)": round(float(pf["pen"][0][pf["zona"] == LADOS[k][1]].mean()), 2), "Factor de carga y espaciamiento": round(v["f"], 2),
                 "Qué lo limita": " y ".join([n for n, b in (("el factor mínimo", v["tope"]), ("las ayudas o el arrastre", v["ayudas"])) if b]) or "—"} for k, v in d["F"].items()]
        st.markdown(f"**Contorno ajustado a {d['adm']:.2f} m de daño:** de {d['n0']} a {d['n1']} taladros y de {d['kg0']:.1f} a {d['kg1']:.1f} kg.")
        st.dataframe(pd.DataFrame(fila), hide_index=True, width="stretch")
        if any(v["ayudas"] for v in d["F"].values()):
            st.warning("En algún lado las ayudas o el arrastre ya pasan el daño admisible: bajar más el contorno no ayudaría. Ahí toca usar menos burden, un explosivo más suave o menor diámetro en las ayudas.")
    elif M["dano"]["Techo"] > .5 or max(M["dano"]["Hastial derecho"], M["dano"]["Hastial izquierdo"]) > .5:
        st.info("El daño pasa de 0.50 m. Con «Control de daño (McKenzie)», en la barra lateral, la app ajusta sola la corona y los hastiales.")
    ol = np.array(res.view2d["outline"])
    f = go.Figure()
    for i, n, col in ((2, "Grietas que se alargan", "rgba(90,140,200,.18)"), (0, "Zona dañada", "rgba(255,170,0,.35)"), (1, "Rotura", "rgba(208,38,24,.55)")):
        P = pf["P"] + pf["N"] * pf["pen"][i][:, None]
        f.add_trace(go.Scatter(x=np.r_[P[:, 0], P[0, 0]], y=np.r_[P[:, 1], P[0, 1]], fill="toself", fillcolor=col, line=dict(width=0), name=n,
                               hoverinfo="skip"))
    f.add_trace(go.Scatter(x=ol[:, 0], y=ol[:, 1], fill="toself", fillcolor="white", line=dict(color="#333", width=2.5), name="Proyecto",
                           hoverinfo="skip"))
    H = res.holes
    f.add_trace(go.Scatter(x=H.X0 + H.ux / H.uy * pf["y"], y=H.Z0 + H.uz / H.uy * pf["y"], mode="markers", name="Taladros",
                           marker=dict(size=6, color="#5b6770"), text=H.id, hovertemplate="T%{text}<extra></extra>"))
    f.update_xaxes(title="x (m)", constrain="domain")
    f.update_yaxes(title="z (m)", scaleanchor="x")
    f.update_layout(height=520, plot_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.14))
    if st.radio("Vista del daño", ["Vista 3D", "Sección"], horizontal=True, key="dn_ver") == "Vista 3D":
        firma = (tuple(M["umbrales"]), mz.datos()["hp_k"], mz.datos()["hp_a"], repr(ol.tolist()),
                 hash(tuple((r.X0, r.Z0, r.ux, r.uz, tuple(r.cargas)) for r in res.holes.itertuples())))
        if ss.get("_dano3", (None,))[0] != firma:
            ss["_dano3"] = (firma, vistas3d.dano3d(res, _segmentos(res.holes, emap, e0), M["umbrales"][:2], mz.datos()["hp_k"], mz.datos()["hp_a"]))
        ver3d(ss["_dano3"][1], "dn_3d")
    else:
        st.plotly_chart(f, width="stretch", key="dn_fig")
    if max(max(M["dano"].values()), max(M["rotura"].values())) >= pf["tope"] - 0.06:
        st.warning(f"El daño llega al límite del cálculo ({pf['tope']:.0f} m): revisa K, α y el umbral.")
    b, h = dano.seccion_excavada(M["ancho"], M["alto"], M["rotura"])
    st.info(f"Sección de proyecto {M['ancho']:.2f} × {M['alto']:.2f} m; excavada estimada **{b:.2f} × {h:.2f} m**.")
    st.page_link(ss._pags["labor"], label="Diseñar el sostenimiento con esta sección", icon=":material/arrow_forward:")
    st.caption("El umbral teórico es σt·Vp/E. En un caso publicado (mina Tala, roca foliada y ya deteriorada) hubo desprendimiento desde "
               "212 mm/s, el 14 % del teórico: con monitoreo propio, ajusta el factor. El efecto de las fallas no se descuenta aquí. En Val-d'Or (Andrieux, McKenzie y otros, 1994) las grietas nuevas aparecieron "
               "desde 0.6 a 0.7 veces el teórico y la sobrerotura desde 2.5 a 3.2 veces.")


def fallas_en_3d(f, res):
    """Agrega las fallas a la vista 3D general de la malla."""
    if es.fallas():
        ol = np.array(res.view2d["outline"], float)
        vistas3d.agregar_fallas(f, es.fallas(), mz.datos()["rumbo"], *vistas3d._limites(ol, float(res.holes.L.max()), .6), op=.3)
