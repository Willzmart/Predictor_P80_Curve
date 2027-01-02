"""Pestaña «Contingencias»: barreno atorado y tiro cortado."""
import math
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import macizo as mz
from comun.frente_ui import _resumen
from core import energy as en
from core import sequencing as sq
from core.domains import damage_radius
from nucleo import contingencias as ct
from nucleo import dano

ss = st.session_state
OPC = {"reemplazo": "Perforar un taladro de reemplazo", "corto": "Cargar solo la parte libre", "ninguno": "No reemplazarlo"}
CAUSAS = ["Por determinar", "Línea o conexión cortada por un disparo anterior", "Carga dañada por el taladro vecino", "Columna separada o taco entre cartuchos", "Explosivo mojado",
          "Detonador defectuoso o mal conectado", "Taladro omitido al conectar", "Otra"]


def _clave(labor, res):
    return f"{labor}|{res.metodo}"


def _lista(k):
    return ss.setdefault("contingencias", {}).setdefault(k, [])


def _huella(r):
    return [round(float(r[c]), 2) for c in ("X0", "Y0", "Z0", "ux", "uy", "uz", "L")]


# ---------------------------------------------------------------- aplicar lo decidido a la malla
def aplicar(labor, res, cost):
    """Cambia la malla con los barrenos atorados ya decididos, antes de la energía, la secuencia y el PDF."""
    L = ss.get("contingencias", {}).get(_clave(labor, res), [])
    res.p["perdidos"], res.p["malla_original"] = [], res.holes
    if not L:
        return
    viejos = []
    dentro = set(en.blast_holes(res, "voladura").id)
    for c in L:
        H = res.holes
        f = H[H.id == c["id"]]
        if f.empty or _huella(f.iloc[0]) != list(c["huella"]):
            viejos.append(c)
            continue
        r = f.iloc[0].to_dict()
        n, m = None, c["prof"]                                         # los metros perdidos también se pagan
        if c["que"] == "reemplazo":
            n = ct.mover(r, np.array(c["b"]), np.array(c["w"]), c["L"])
            ax = en._view_axes(res)
            n["x"], n["y"] = r["x"] + n["_d"][ax[0]], r["y"] + n["_d"][ax[1]]
        elif c["que"] == "corto":
            n = ct.corto(r, c["libre"])
        m += (n["L"] if n else 0.0) - r["L"]
        if c["que"] == "corto":
            m = c["prof"] - r["L"]
        res.holes = ct._con(H, c["id"], n)
        res.p["perdidos"].append(dict(id=c["id"], zona=r["zona"], prof=c["prof"], r=r, que=c["que"]))
        if c["id"] in dentro:
            _resumen(res.summary, (n["kg"] if n else 0.0) - r["kg"], m * res.p.get("f_perf", 1.0), 0, cost)
            if n is None:
                res.summary["N° taladros cargados"] -= 1
        res.log.add("9. Contingencias", f"Taladro {c['id']} ({r['zona'].lower()}): barreno atorado", "prof.", c["prof"], "m", OPC[c["que"]].lower())
    if viejos:
        ss["contingencias"][_clave(labor, res)] = [c for c in L if c not in viejos]
        res.warnings.append(f"La malla cambió y {len(viejos)} barreno(s) atorado(s) ya no corresponden a ningún taladro (T{', T'.join(str(c['id']) for c in viejos)}): se quitaron. Vuelve a registrarlos en «Contingencias».")
    if res.p["perdidos"]:
        res.warnings.append("Malla modificada por barreno atorado en " + ", ".join(f"T{p['id']} ({OPC[p['que']].lower()})" for p in res.p["perdidos"]) +
                            ". Marca los barrenos en el plano: el acero sale con la carga y puede dañar la chancadora.")


def _guardar(k, c):
    L = _lista(k)
    L[:] = [x for x in L if x["id"] != c["id"]] + [c]


def _quitar(k, i):
    L = _lista(k)
    L[:] = [x for x in L if x["id"] != i]


# ---------------------------------------------------------------- dibujo
def _plano(res, M, T, H, marca=(), nuevo=None, perdido=None, roca=None, titulo=""):
    i, j = M["ejes"]
    f = go.Figure()
    col = T["d"] if roca is None else roca.astype(float)
    Z = np.full(len(M["m"]), np.nan)
    Z[M["m"]] = col
    f.add_trace(go.Heatmap(x=M["uu"], y=M["vv"], z=Z.reshape(len(M["vv"]), -1), hoverinfo="skip", zmin=0, zmax=max(float(T["d"].max()), .1) if roca is None else 1,
                           colorscale="YlOrBr" if roca is None else [[0, "#f3eee8"], [1, "#e8a87c"]], showscale=roca is None, colorbar=dict(title="m a la<br>carga", thickness=12)))
    pol = M["pol"]
    x, y = pol.exterior.xy
    f.add_trace(go.Scatter(x=list(x), y=list(y), mode="lines", line=dict(color="#333", width=2), hoverinfo="skip", showlegend=False))

    def corte(r):
        """Dónde cruza el taladro el plano (frentes y chimeneas) o su recorrido completo (abanicos)."""
        a, u = ct.eje(r)
        n = ({0, 1, 2} - {i, j}).pop()
        if abs(u[n]) > 0.5:
            p = a + u * (M["pos"] - a[n]) / u[n]
            return [p[i]], [p[j]]
        b = a + u * r["L"]
        return [a[i], b[i]], [a[j], b[j]]

    def pon(rs, nom, color, simb="circle", tam=9, texto=True):
        X, Y, t = [], [], []
        for r in rs:
            p, q = corte(r)
            X += [*p, None]
            Y += [*q, None]
            t += ([""] * (len(p) - 1)) + [str(int(r["id"])) if "id" in r and texto else "", ""]
        if X:
            f.add_trace(go.Scatter(x=X, y=Y, mode="markers+lines+text", text=t, textposition="top center", textfont=dict(size=10), name=nom, line=dict(color=color, width=2),
                                   marker=dict(size=tam, color=color, symbol=simb, line=dict(color="white", width=1)), hoverinfo="skip"))
    R = H.to_dict("records")
    pon([r for r in R if r["id"] not in marca and r["kg"] > 0], "Taladros", "#5b6770")
    if res.relief is not None and len(res.relief):
        pon(res.relief.to_dict("records"), "Vacíos", "#9aa5ab", "circle-open", texto=False)
    if perdido is not None:
        pon([perdido], "Barreno atorado", "#d02618", "x", 12)
    if nuevo is not None:
        pon([nuevo], "Reemplazo", "#0a7d5a", "star", 14)
    if perdido is None:
        pon([r for r in R if r["id"] in marca], "Tiro cortado", "#d02618", "diamond", 13)
    f.update_xaxes(title=f"{en.AX[i]} (m)", constrain="domain")
    f.update_yaxes(title=f"{en.AX[j]} (m)", scaleanchor="x")
    f.update_layout(height=480, title=titulo, plot_bgcolor="white", margin=dict(l=10, r=10, t=40 if titulo else 15, b=10), legend=dict(orientation="h", y=-0.15))
    return f


# ---------------------------------------------------------------- barreno atorado
def _atorado(labor, res, H0, rock, exps, cost, dz):
    k = _clave(labor, res)
    hechos = {c["id"]: c for c in _lista(k)}
    if hechos:
        st.markdown("**Ya aplicados a la malla**")
        for i, c in list(hechos.items()):
            a, b = st.columns([4, 1], vertical_alignment="center")
            a.write(f"T{i}: barreno hasta {c['prof']:.2f} m. {OPC[c['que']]}.")
            b.button("Deshacer", key=f"ct_x{i}", on_click=_quitar, args=(k, i), width="stretch")
    B = en.blast_holes(res, "voladura")
    libres = [int(i) for i in B.id[B.kg > 0] if int(i) not in hechos]
    if not libres:
        st.info("No quedan taladros cargados por revisar.")
        return
    zonas = dict(zip(B.id, B.zona))
    c = st.columns(4)
    i = c[0].selectbox("Taladro", libres, format_func=lambda v: f"T{v} · {zonas[v]}", key="ct_i")
    r = res.holes[res.holes.id == i].iloc[0].to_dict()
    prof = c[1].number_input("El barreno quedó hasta (m)", 0.10, float(r["L"]), float(round(.6 * r["L"], 2)), 0.10, help="Profundidad de la broca, medida desde la boca.")
    libre = c[2].number_input("Longitud libre para cargar (m)", 0.0, float(r["L"]), 0.0, 0.10, help="0 si el acero ocupa el taladro. Si recuperaste las barras y solo quedó la broca, pon hasta dónde entra el atacador.")
    largo = r["L"] > 7
    dv = c[3].number_input("Desviación de la perforación (m/m)", 0.0, 0.2, ct.DESV_LARGO if largo else ct.DESV_FRENTE, 0.005, format="%.3f",
                           help="En frentes, Navarro y otros (2019) midieron 0.05 en horizontal, 0.07 en vertical y 0.11 en total, en 5 taladros de 5.5 m. En taladros de 40 m, Qiu y otros (2026): 0.013 con 110 mm y 0.008 con 165 mm.")
    if not st.checkbox("Confirmo que todavía no hay explosivo cargado en esta voladura", key=f"ct_ok_{i}"):
        st.warning("Si ya hay taladros cargados, no perfores al lado. Solo con esta confirmación se muestra el taladro de reemplazo.")
        return
    actual = res.holes
    M = ct.muestra(res, B, i0=i)
    T0 = ct.reparto(M, B)
    con = {"ninguno": None, "corto": ct.corto(r, libre) if libre > 0 else None}
    R = ct.reemplazo(res, i, prof, dv, M=M, rango=_rango(res, r, exps))
    if R:
        con["reemplazo"] = R["fila"]
    op = [o for o in ("reemplazo", "corto", "ninguno") if o == "ninguno" or con.get(o)]
    E = {o: ct.evaluar(M, T0, ct._con(B, i, con[o]), i) for o in op}
    lim = res.p.get("Bp_limit") if res.labor == "Avance" else None
    sb = (res.frag or {}).get("S", 1.25) / max((res.frag or {}).get("B", 1.0), 1e-6) if res.frag else 1.25
    F = []
    for o in op:
        e = E[o]
        F.append({"Opción": OPC[o], "Explosivo (kg)": (con[o]["kg"] if con[o] else 0.0) - r["kg"], "Roca más lejana (m)": e["dmax"],
                  "Antes (m)": e["dmax0"], "Más recargado": f"T{e['peor']}", "Roca a su cargo (×)": e["razon"], "Bloque local (×P50)": max(1.0, e["razon"]) ** 0.8})
    st.dataframe(pd.DataFrame(F).round(2), hide_index=True, width="stretch")
    st.caption("«Roca más lejana» es la mayor distancia a una carga en la zona del taladro. «Más recargado» es el taladro que más roca adicional tendría que romper. El aumento del bloque sale de Kuz–Ram (X50 crece con la 0.8 del volumen por kilo) y vale solo alrededor del taladro perdido, no para toda la voladura.")
    if not R:
        st.warning(f"No cabe ningún taladro de reemplazo que respete la separación ({ct_sep(r, dv, prof):.2f} m al fondo del barreno). " +
                   ("El cuele ya está comprometido: conviene perforar otro cuele al costado." if r["cuele"] else "Baja la desviación solo si tu mina la ha medido."))
    else:
        n = R["fila"]
        ax = en._view_axes(res)
        nom = {0: ("a la derecha", "a la izquierda"), 1: ("hacia adelante", "hacia atrás"), 2: ("arriba", "abajo")}
        d = [f"{abs(n['_d'][q]) * 100:.0f} cm {nom[q][int(n['_d'][q] < 0)] if res.labor == 'Avance' else ('en +' if n['_d'][q] > 0 else 'en −') + 'xyz'[q]}" for q in ((0, 2) if res.labor == "Avance" else (0, 1, 2)) if abs(n["_d"][q]) > .005]
        st.success(f"**Reemplazo de T{i}:** emboquilla a {', '.join(d)}, {'paralelo al original' if R['tipo'] == 'paralelo' else 'apuntando al mismo fondo'}, {n['L']:.2f} m de largo y {n['kg']:.2f} kg.")
    _cuele(res, r, con.get("reemplazo"), exps)
    que = st.radio("Qué hacer", op, format_func=OPC.get, horizontal=True, key=f"ct_q{i}")
    e, n = E[que], con[que]
    H1 = ct._con(B, i, n)
    st.plotly_chart(_plano(res, M, e["T"], H1[H1.id != i], nuevo=n, perdido=dict(r, L=prof)), width="stretch", key="ct_fig")
    if e["razon"] > 1.05 and que != "reemplazo" or e["razon"] > 1.25:
        t = f"T{e['peor']} tendría que romper {e['razon']:.2f} veces la roca del diseño."
        if lim:
            be = math.sqrt(e["area"] / sb)
            t += f" Equivale a un burden de {be:.2f} m; " + (f"pasa el máximo de {lim:.2f} m: puede quedar sin romper." if be > lim else f"sigue dentro del máximo de {lim:.2f} m.")
        st.warning(t)
    if r["zona"] in ("Corona", "Hastiales") and que == "ninguno":
        st.warning("Es un taladro de contorno: sin él puede quedar roca dentro de la sección, que después hay que desquinchar.")
    if n is not None and res.labor == "Avance":
        a, b = dz(res.holes), dz(ct._con(actual, i, n))
        z = max(b, key=lambda q: b[q] - a[q])
        if b[z] - a[z] > 0.04:
            st.warning(f"El daño en {z.lower()} sube de {a[z]:.2f} a {b[z]:.2f} m.")
    c = dict(id=int(i), huella=_huella(r), prof=float(prof), libre=float(libre), que=que)
    if que == "reemplazo":
        c |= dict(b=[float(n[q]) for q in ("X0", "Y0", "Z0")], w=[float(n[q]) for q in ("ux", "uy", "uz")], L=float(n["L"]))
    st.button("Aplicar a la malla", type="primary", on_click=_guardar, args=(k, c), key="ct_ap")
    st.caption("Al aplicarlo cambian la carga, la energía, el daño, la secuencia, los costos y el PDF. El P80 de la pestaña de fragmentación sigue siendo el de la malla normal. "
               "El taladro de reemplazo conserva su zona y su carga, y la app vuelve a calcular su retardo.")


def ct_sep(r, dv, prof):
    return r["d_mm"] / 1000 + 0.05 + dv * prof


def _rango(res, r, exps):
    """Distancia al vacío recomendada para un taladro del arranque; None si no aplica."""
    v = ct.al_vacio(res, r)
    if not v or r["zona"] != "Arranque" or res.labor == "Producción":
        return None
    m = mz.actual()
    rho, vod = exps.get(r["explosivo"].split(" + ")[0], (1100.0, 4000.0))
    col = dano.columna(r["d_mm"], ct.d_carga(max(x[2] for x in r["cargas"]), rho / 1000, r["d_mm"]) * 1000, rho / 1000, vod, 1.0)
    return ct.limites_vacio(v[1], r["d_mm"] / 1000, dano.triturado(col, m["e"] * 1e9, m["nu"], m["ucs"] * 1e6))


def _cuele(res, r, n, exps):
    R = _rango(res, r, exps)
    if not R:
        return
    v, (a, b) = ct.al_vacio(res, r), R
    w = ct.al_vacio(res, n) if n else None
    t = f"Distancia al vacío más cercano: {v[0]:.2f} m en el diseño" + (f" y {w[0]:.2f} m con el reemplazo" if w else "") + f". El rango de Qiu y otros (2026) para este vacío es de {a:.2f} a {b:.2f} m."
    if w and a <= w[0] <= b:
        st.info(t)
    else:
        st.warning(t + (" Fuera de ese rango el cuele puede congelarse: es mejor perforar otro cuele al costado." if w else
                        " Sin este taladro el cuele pierde su salida: perfora otro cuele al costado."))


# ---------------------------------------------------------------- tiro cortado
def _cortado(labor, res, rock, exps, seq):
    st.error("**No perfores cerca de un tiro cortado ni en los tacos.** El RSSO (DS 024-2016-EM, art. 234) prohíbe extraer la carga: se hace detonar con carga nueva en el mismo taladro. "
             "El acceso queda cerrado al menos 30 minutos. Decide el responsable de voladura, con el procedimiento de tu mina.")
    B = en.blast_holes(res, "voladura")
    zonas = dict(zip(B.id, B.zona))
    ids = st.multiselect("Taladros que no salieron", [int(i) for i in B.id[B.kg > 0]], format_func=lambda v: f"T{v} · {zonas[v]}", key="ct_t")
    if ids:
        R = ct.fallado(res, ids)
        M = R["M"]
        g = mz.actual()["gamma"]
        kgd = res.summary["Factor de carga (kg/m³)"]
        h = B.reset_index(drop=True)
        dep = ct.dependientes(sq.relief_graph(h, res.sources)[1], list(h.id), ids)
        c = st.columns(3)
        c[0].metric("Roca que pudo quedar", f"{R['vol']:.1f} m³")
        c[1].metric("Tonelaje", f"{R['vol'] * g:.0f} t")
        c[2].metric("Taladros que rompían hacia ellos", len(dep))
        if dep:
            st.warning("Revisa también " + ", ".join(f"T{x}" for x in dep[:25]) + (" y otros" if len(dep) > 25 else "") + ": salieron sin el hueco que esperaban, con más burden y más daño.")
        if any(zonas[i] == "Arranque" for i in ids):
            st.warning("Falló un taladro del arranque: el cuele pudo congelarse y casi todo el disparo queda comprometido.")
        st.plotly_chart(_plano(res, M, R["T"], B, marca=ids, roca=R["z"]), width="stretch", key="ct_fig2")
        st.caption("En naranja, la roca que atendían esos taladros. Es una estimación por cercanía: manda lo que se vea en el frente.")
        st.markdown("**Si se recarga el mismo taladro**")
        c = st.columns(4)
        i = c[0].selectbox("Taladro a recargar", ids, format_func=lambda v: f"T{v}", key="ct_r")
        r = B[B.id == i].iloc[0].to_dict()
        lib = c[1].number_input("Longitud libre desde la boca (m)", 0.0, float(r["L"]), float(round(min(r["Lt"], r["L"]), 2)), 0.05, help="Mídela sin forzar ni retirar la carga.")
        taco = c[2].number_input("Taco nuevo (m)", 0.0, 5.0, float(round(min(.5 * lib, 10 * r["d_mm"] / 1000), 2)), 0.05)
        q = float(r["q"]) if r["q"] == r["q"] else max(x[2] for x in r["cargas"])
        bu = c[3].number_input("Burden medido (m)", 0.05, 20.0, float(round(max(R["burden"].get(i, r["B"] if r["B"] == r["B"] else .5), .05), 2)), 0.05, key=f"ct_b{i}_{len(ids)}", help="Parte de la estimación; cámbialo por el que midas en el frente.")
        nuevo = max(0.0, lib - taco) * q
        if lib - taco < 0.20:
            st.warning("No queda espacio para un cebo nuevo y su taco. Este caso lo resuelve el procedimiento de la mina, no la app.")
        else:
            kg = r["kg"] + nuevo
            v1 = R["T"]["area"].get(i, 0.0) * R["esp"]
            fc = kg / max(v1, 1e-6)
            m = mz.datos()
            L = r["L"] - taco
            rd = damage_radius(kg / L, L, m["f_dano"] * rock.ppv_crit, m["hp_k"], m["hp_a"])
            bd = r["B"] if r["B"] == r["B"] else bu
            c = st.columns(4)
            c[0].metric("Explosivo total", f"{kg:.2f} kg", f"{nuevo:+.2f} kg nuevos", delta_color="off", delta_arrow="off")
            c[1].metric("Burden real / diseño", f"{bu:.2f} / {bd:.2f} m")
            c[2].metric("Factor de carga local", f"{fc:.2f} kg/m³", f"{kgd:.2f} en la malla", delta_color="off", delta_arrow="off")
            c[3].metric("Radio de daño", f"{rd:.2f} m")
            if bu < .7 * bd:
                st.warning(f"El burden es {bu / bd:.0%} del diseño: espera más proyección que en un disparo normal. Como techo, a cielo abierto y con {r['d_mm']:.0f} mm, Lundborg da {ct.proyeccion_max(r['d_mm']):.0f} m. "
                           "No es una distancia de guardia: esa la fija tu procedimiento.")
            elif bu > 1.3 * bd:
                st.warning(f"El burden es {bu / bd:.1f} veces el diseño: puede volver a quedar sin romper y vibrar más.")
    st.divider()
    _causas(res, B, exps, seq, ids)
    _registro(labor, res, ids, zonas)


def _causas(res, B, exps, seq, ids):
    st.markdown("**Cargas que pueden fallar por el disparo vecino**")
    t = dict(zip(seq.id, seq.t_ms)) if seq is not None and {"id", "t_ms"} <= set(seq.columns) else None
    X = ct.expuestos(B, {k: v[0] / 1000 for k, v in exps.items()}, t)
    if not X:
        st.success("Ninguna carga está tan cerca de otra como para fallar por choque.")
    else:
        D = pd.DataFrame([{"Taladro": f"T{x['id']}" + (" ◀" if x["id"] in ids else ""), "Vecino" + (" que sale antes" if t else ""): f"T{x['vecino']}", "Separación (m)": round(x["d"], 2), "Límite (m)": round(x["limite"], 2),
                           "Qué puede pasar": "Detonación por simpatía" if x["simpatica"] else "Insensibilización o retardo alterado"} for x in X])
        st.dataframe(D, hide_index=True, width="stretch", height=min(38 * (len(D) + 1), 300))
    st.caption("Katsabanis y Ghorbani (1995), en granito con cargas de emulsión de 40 mm: detonación por simpatía hasta 0.15 m y fallas entre 0.15 y 0.33 m. Aquí el límite crece con el diámetro de la carga, un supuesto que ellos no probaron. "
               "En el arranque es normal que salgan varios: dice dónde mirar primero, no que vayan a fallar." + ("" if t else " Calcula la secuencia para comparar solo con el vecino que sale antes."))


def _registro(labor, res, ids, zonas):
    L = ss.setdefault("cont_registro", [])
    with st.expander(f"Registro de tiros cortados ({len(L)})", expanded=bool(ids)):
        if ids:
            with st.form("ct_form", clear_on_submit=True):
                c = st.columns(3)
                f = c[0].date_input("Fecha", date.today(), format="DD/MM/YYYY", key="tbl_ct_f")
                lu = c[1].text_input("Labor o nivel", key="tbl_ct_l")
                ca = c[2].selectbox("Causa probable", CAUSAS, key="tbl_ct_c")
                ob = st.text_input("Qué se hizo y quién lo autorizó", key="tbl_ct_o")
                if st.form_submit_button("Agregar al registro"):
                    L.append({"Fecha": f.isoformat(), "Lugar": lu, "Diseño": f"{labor}: {res.metodo}", "Taladros": ", ".join(f"T{i} ({zonas[i]})" for i in ids), "Causa probable": ca, "Acción": ob})
                    st.rerun()
        if L:
            D = pd.DataFrame(L)
            st.dataframe(D, hide_index=True, width="stretch")
            c = st.columns(2)
            c[0].download_button("Descargar en CSV", D.to_csv(index=False).encode("utf-8-sig"), "tiros_cortados.csv", "text/csv", width="stretch")
            c[1].button("Borrar el último", on_click=L.pop, width="stretch")
        elif not ids:
            st.caption("Elige arriba los taladros que no salieron para registrarlos.")


def pestana(labor, res, rock, exps, emap, e0, cost, seq):
    """exps: {explosivo: (densidad kg/m³, VOD)}."""
    m = mz.datos()

    def dz(H):
        q = H[H.kg > 0]
        pf = dano.perfil(res.view2d["outline"], en.segments(None, emap, e0, H), float((q.Lt.median() + q.L.median()) / 2), [m["f_dano"] * rock.ppv_crit], m["hp_k"], m["hp_a"])
        return dano.resumen(pf, 0)
    if st.radio("Qué pasó", ["Barreno atorado (sin explosivo)", "Tiro cortado (con explosivo)"], horizontal=True, key="ct_que").startswith("Barreno"):
        _atorado(labor, res, res.p.get("malla_original"), rock, exps, cost, dz)
    else:
        _cortado(labor, res, rock, exps, seq)
