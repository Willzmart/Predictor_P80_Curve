"""Acceso al diseño de superficie desde sus páginas (voladura, vibraciones y taludes)."""
import streamlit as st

from comun import macizo
from nucleo import escena as E
from superficie import diseno as D

ss = st.session_state


ROCA = dict(ucs="ucs", sg="gamma", vp="vp", E="e", st="st", hd="hd", rmr="rmr", gsi="gsi")     # nombre en el diseño: nombre en el macizo


def iniciar():
    if "S" not in ss:
        ss.S = D.nuevo()
    for k, v in dict(v=0, na=0, msg="").items():
        ss.setdefault(k, v)


def sincronizar():
    """La roca del diseño es siempre la de «Macizo rocoso». Si cambió, rehace la malla cuando sale de un método."""
    iniciar()
    m = macizo.superficie()
    n = {k: m[j] for k, j in ROCA.items()} | dict(oRT=min(max(m["st"], D.LIM["oRT"][0]), D.LIM["oRT"][1]))
    if any(ss.S[k] != v for k, v in n.items()):
        ss.S.update(n)
        if ss.S["met"]:
            D.usar(ss.S, ss.S["met"])


def adoptar(S):
    """Un diseño abierto trae su roca. Si no es la que está en uso, queda como roca propia de superficie. Devuelve True si la cambió."""
    m = macizo.superficie()
    if S["mod"] == "orna":
        S["st"] = S["oRT"]                                    # en roca ornamental la tracción se escribía aparte
    if all(S[k] == m[j] or S[k] is None and k in ("rmr", "gsi") for k, j in ROCA.items()):
        return False
    d = macizo.datos()
    prop = d["su_propia"]
    macizo.poner(su_propia=1, **{"su_" + j: S[k] for k, j in ROCA.items()}, **({} if prop else {"su_" + j: d[j] for j in ("rqd", "nu", "mi")}))
    for k in ("rmr", "gsi"):
        if S[k] is None:
            d.pop("su_" + k, None)
    return True


def datos():
    sincronizar()
    return ss.S, D.calcular(ss.S)


def roca(cont, claves=("ucs", "gamma", "e", "st", "vp", "rmr", "gsi")):
    m = macizo.superficie()
    macizo.resumen(cont, m, claves, "Roca de superficie" if m["su_propia"] else "Roca")


def _cambio(k):
    v = ss[f"w_{k}"]
    if v is not None or D.DEF[k] is None:
        D.fijar(ss.S, k, v)


def campo(cont, k, etiqueta, **kw):
    """Número ligado al mismo dato que usa el diseño de la voladura."""
    a, b = map(float, D.LIM[k])
    v = ss.S[k]
    ss[f"w_{k}"] = None if v is None else min(max(float(v), a), b)
    return cont.number_input(etiqueta, a, b, value=None, key=f"w_{k}", on_change=_cambio, args=(k,), format="%.6g",
                             step=.1 if b - a <= 40 else 1., **kw)


def ver3d(f, clave, nota=""):
    st.plotly_chart(E.encuadrar(f), width="stretch", key=clave, config=E.CFG)
    st.caption("Arrastra para girar, pellizca o usa la rueda para acercar, y toca la leyenda para ocultar elementos." + (" " + nota if nota else ""))


def avisos():
    if ss.get("aviso_sup"):
        st.success(ss.pop("aviso_sup"))
