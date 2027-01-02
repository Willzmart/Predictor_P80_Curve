"""Versión para PC sin Internet: autoguardado en el disco. Solo actúa si el lanzador puso RUMIRURAK_DATOS; en un servidor no hace nada,
porque ahí la carpeta sería común a todos los usuarios."""
import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st

COPIAS = 15


def carpeta():
    d = os.environ.get("RUMIRURAK_DATOS")
    return Path(d) / "autoguardado" if d else None


def activo():
    return carpeta() is not None


def _toques(ss):
    """True cuando el usuario ya cambió algo: compara cada página con los valores que tenía al dibujarse por primera vez."""
    base, cambio = ss.setdefault("_auto_base", {}), False
    vistas = {p: dict(m) for p, m in ss.get("_mem", {}).items()}
    vistas["_sup"] = {k: v for k, v in ss["S"].items() if k not in ("por", "lm")} if "S" in ss else {}
    for p, m in vistas.items():
        b = base.setdefault(p, {})
        for k, v in m.items():
            t = repr(v)
            cambio |= b.setdefault(k, t) != t
    return cambio or bool(ss.get("macizo_propio"))


def guardar():
    """Escribe el proyecto si cambió. Cada ventana tiene su archivo; se conservan los últimos. Nunca interrumpe la app."""
    d, ss = carpeta(), st.session_state
    if d is None:
        return
    try:
        if not _toques(ss):
            return
        from comun import proyecto
        o = json.loads(proyecto.guardar())
        o.pop("fecha", None)
        firma = json.dumps(o, ensure_ascii=False, sort_keys=True)
        if ss.get("_auto_firma") == firma:
            return
        d.mkdir(parents=True, exist_ok=True)
        ahora = datetime.now()
        n = ss.setdefault("_auto_id", f"{ahora:%Y%m%d_%H%M%S_%f}")
        o["fecha"] = ahora.isoformat(timespec="seconds")
        tmp = d / f"{n}.tmp"
        tmp.write_text(json.dumps(o, ensure_ascii=False, indent=1), "utf-8")
        os.replace(tmp, d / f"{n}.json")
        ss["_auto_firma"] = firma
        ss.pop("_auto_error", None)
        for f in _archivos()[COPIAS:]:
            f.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001  un disco lleno o sin permiso no debe tumbar la app
        ss["_auto_error"] = str(e)


def _archivos():
    d = carpeta()
    return sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True) if d and d.exists() else []


def lista():
    """[(archivo, texto)] de los trabajos recientes, sin el de esta ventana."""
    out = []
    for f in _archivos():
        if f.stem == st.session_state.get("_auto_id"):
            continue
        try:
            o = json.loads(f.read_text("utf-8"))
            q = datetime.fromisoformat(o["fecha"])
            out.append((f, f"{(o.get('sueltos') or {}).get('nombre') or 'Proyecto'} · {q:%d/%m/%Y %H:%M}"))
        except (ValueError, KeyError, OSError, AttributeError):
            continue
    return out
