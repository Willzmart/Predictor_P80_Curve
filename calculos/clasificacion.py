"""Clasificación geomecánica: RMR89 (Bieniawski), Q (Barton) y cartilla GSI.

Tablas de valoración de Bieniawski (1989) y Barton et al. (1974) /
Grimstad y Barton (1993). La cartilla GSI usa valores centrales aproximados
de la tabla de Marinos y Hoek (2000) en la versión de bloques usada en Perú;
cada mina debe calibrar su propia cartilla y su sostenimiento.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# ================================================================ RMR89
RESISTENCIA = {  # σci (MPa)
    "> 250 MPa": 15, "100 – 250 MPa": 12, "50 – 100 MPa": 7, "25 – 50 MPa": 4,
    "5 – 25 MPa": 2, "1 – 5 MPa": 1, "< 1 MPa": 0,
}
RQD = {"90 – 100 %": 20, "75 – 90 %": 17, "50 – 75 %": 13, "25 – 50 %": 8, "< 25 %": 3}
ESPACIAMIENTO = {"> 2 m": 20, "0.6 – 2 m": 15, "200 – 600 mm": 10, "60 – 200 mm": 8, "< 60 mm": 5}
PERSISTENCIA = {"< 1 m": 6, "1 – 3 m": 4, "3 – 10 m": 2, "10 – 20 m": 1, "> 20 m": 0}
APERTURA = {"Cerrada": 6, "< 0.1 mm": 5, "0.1 – 1 mm": 4, "1 – 5 mm": 1, "> 5 mm": 0}
RUGOSIDAD = {"Muy rugosa": 6, "Rugosa": 5, "Ligeramente rugosa": 3, "Lisa": 1, "Espejo de falla": 0}
RELLENO = {"Ninguno": 6, "Duro < 5 mm": 4, "Duro > 5 mm": 2, "Blando < 5 mm": 2, "Blando > 5 mm": 0}
METEORIZACION = {"Sana": 6, "Ligeramente": 5, "Moderadamente": 3, "Muy meteorizada": 1, "Descompuesta": 0}
AGUA = {"Completamente seco": 15, "Húmedo": 10, "Mojado": 7, "Goteo": 4, "Flujo": 0}
ORIENTACION_TUNEL = {"Muy favorable": 0, "Favorable": -2, "Regular": -5, "Desfavorable": -10, "Muy desfavorable": -12}

CLASES_RMR = [(81, "I", "Muy buena"), (61, "II", "Buena"), (41, "III", "Regular"), (21, "IV", "Mala"), (0, "V", "Muy mala")]

# Bieniawski (1989): túnel en herradura de 10 m de ancho, excavación por perforación y voladura
SOSTENIMIENTO_RMR = {
    "I": dict(excavacion="Sección completa, avance de 3 m",
              pernos="En general no requiere, salvo pernos puntuales",
              shotcrete="—", cimbras="—"),
    "II": dict(excavacion="Sección completa, avance de 1 a 1.5 m; sostenimiento completo a 20 m del frente",
               pernos="Pernos locales en la corona de 3 m, espaciados 2.5 m, con malla ocasional",
               shotcrete="50 mm en la corona donde se requiera", cimbras="—"),
    "III": dict(excavacion="Galería superior y banqueo; avance de 1.5 a 3 m; sostenimiento a 10 m del frente",
                pernos="Sistemáticos de 4 m, espaciados 1.5 a 2 m en corona y hastiales, con malla en la corona",
                shotcrete="50 a 100 mm en la corona y 30 mm en hastiales", cimbras="—"),
    "IV": dict(excavacion="Galería superior y banqueo; avance de 1 a 1.5 m; sostenimiento junto con la excavación",
               pernos="Sistemáticos de 4 a 5 m, espaciados 1 a 1.5 m en corona y hastiales, con malla",
               shotcrete="100 a 150 mm en la corona y 100 mm en hastiales",
               cimbras="Ligeras a medias, espaciadas 1.5 m donde se requiera"),
    "V": dict(excavacion="Galerías múltiples; avance de 0.5 a 1.5 m; sostenimiento inmediato y shotcrete al frente",
              pernos="Sistemáticos de 5 a 6 m, espaciados 1 a 1.5 m, con malla; pernos en el piso",
              shotcrete="150 a 200 mm en la corona, 150 mm en hastiales y 50 mm en el frente",
              cimbras="Medias a pesadas cada 0.75 m con encostillado y marchavantes; cerrar la solera"),
}


@dataclass
class ResultadoRMR:
    basico: int
    ajuste: int
    rmr: int
    clase: str
    calidad: str
    gsi: int
    q_estimado: float
    detalle: dict


def clase_rmr(rmr: float) -> tuple[str, str]:
    for lim, cl, txt in CLASES_RMR:
        if rmr >= lim:
            return cl, txt
    return "V", "Muy mala"


def rmr89(resistencia: str, rqd: str, espaciamiento: str, persistencia: str, apertura: str,
          rugosidad: str, relleno: str, meteorizacion: str, agua: str, orientacion: str) -> ResultadoRMR:
    det = {
        "Resistencia de la roca intacta": RESISTENCIA[resistencia],
        "RQD": RQD[rqd],
        "Espaciamiento de juntas": ESPACIAMIENTO[espaciamiento],
        "Persistencia": PERSISTENCIA[persistencia],
        "Apertura": APERTURA[apertura],
        "Rugosidad": RUGOSIDAD[rugosidad],
        "Relleno": RELLENO[relleno],
        "Meteorización": METEORIZACION[meteorizacion],
        "Agua subterránea": AGUA[agua],
    }
    basico = sum(det.values())
    aj = ORIENTACION_TUNEL[orientacion]
    rmr = max(basico + aj, 0)
    cl, txt = clase_rmr(rmr)
    # GSI = RMR89 básico con agua = 15 (seco) y sin ajuste por orientación, menos 5
    gsi = max(basico - det["Agua subterránea"] + 15 - 5, 0)
    return ResultadoRMR(basico, aj, rmr, cl, txt, gsi, q_desde_rmr(rmr76(basico)), det)


def rmr76(rmr: float, ajuste: float = 0.0) -> float:
    """RMR76 desde el RMR89 básico: 5 puntos menos, porque en seco el agua vale 10 en 1976 y 15 en 1989 (GSI = RMR76 = RMR89 − 5, Hoek y otros, 1995). Con agua la diferencia real es menor."""
    return max(rmr + ajuste - 5, 0)


def q_desde_rmr(rmr: float) -> float:
    """Bieniawski (1976): recibe RMR76."""
    return math.exp((rmr - 44) / 9)


def rmr_desde_q(q: float) -> float:
    return 9 * math.log(q) + 44


# ================================================================ Q de Barton
JN = {
    "Masivo, sin o con pocas juntas": 0.5, "Una familia": 2, "Una familia + juntas aleatorias": 3,
    "Dos familias": 4, "Dos familias + aleatorias": 6, "Tres familias": 9,
    "Tres familias + aleatorias": 12, "Cuatro o más familias, muy fracturado": 15,
    "Roca triturada, tipo suelo": 20,
}
JR = {
    "Juntas discontinuas": 4, "Rugosas o irregulares, onduladas": 3, "Lisas, onduladas": 2,
    "Espejo de falla, onduladas": 1.5, "Rugosas o irregulares, planas": 1.5, "Lisas, planas": 1.0,
    "Espejo de falla, planas": 0.5, "Zona con arcilla sin contacto entre paredes": 1.0,
}
JA = {
    "Cerradas, relleno duro e impermeable": 0.75, "Paredes sanas, solo manchas de óxido": 1.0,
    "Paredes ligeramente alteradas": 2.0, "Recubrimiento limoso o arenoso": 3.0,
    "Recubrimiento de arcilla blanda o de baja fricción": 4.0,
    "Relleno arenoso, roca desintegrada (contacto antes de 10 cm)": 4.0,
    "Arcilla sobreconsolidada < 5 mm": 6.0, "Arcilla blanda < 5 mm": 8.0,
    "Arcilla expansiva < 5 mm": 10.0, "Zonas de roca triturada con arcilla (sin contacto)": 8.0,
    "Zona gruesa de arcilla (sin contacto)": 13.0,
}
JW = {
    "Seco o flujo menor (< 5 L/min local)": 1.0, "Flujo medio, lavado ocasional del relleno": 0.66,
    "Flujo grande en roca competente sin relleno": 0.5, "Flujo grande con lavado del relleno": 0.33,
    "Flujo excepcional que decae con el tiempo": 0.15, "Flujo excepcional sostenido": 0.075,
}
SRF = {
    "Varias zonas débiles con arcilla": 10.0, "Zona débil con arcilla (prof. < 50 m)": 5.0,
    "Zona débil con arcilla (prof. > 50 m)": 2.5, "Juntas abiertas, roca suelta": 5.0,
    "Esfuerzo bajo, cerca de superficie (σc/σ1 > 200)": 2.5, "Esfuerzo medio (σc/σ1 200 – 10)": 1.0,
    "Esfuerzo alto, estructura cerrada (σc/σ1 10 – 5)": 1.0,
    "Lajamiento moderado tras más de 1 h (σc/σ1 5 – 3)": 25.0,
    "Lajamiento y estallido en minutos (σc/σ1 3 – 2)": 100.0, "Estallido intenso (σc/σ1 < 2)": 300.0,
    "Fluencia (squeezing) leve": 7.5, "Fluencia (squeezing) intensa": 15.0,
    "Hinchamiento leve": 7.5, "Hinchamiento intenso": 12.5,
}
CLASES_Q = [(400, "Excepcionalmente buena"), (100, "Extremadamente buena"), (40, "Muy buena"), (10, "Buena"),
            (4, "Regular"), (1, "Mala"), (0.1, "Muy mala"), (0.01, "Extremadamente mala"), (0, "Excepcionalmente mala")]

ESR = {
    "Labor minera temporal": 4.0, "Labor minera permanente, túnel de agua, piloto": 1.6,
    "Cámara de almacenamiento, túnel vial o ferroviario menor": 1.3,
    "Casa de máquinas, túnel vial principal, intersecciones": 1.0, "Instalaciones de uso público": 0.8,
}


@dataclass
class ResultadoQ:
    q: float
    calidad: str
    rqd_jn: float
    jr_ja: float
    jw_srf: float
    rmr_estimado: float
    de: float               # diámetro equivalente
    vano_sin_soporte: float  # m
    long_perno: float       # m
    presion_t_m2: float
    requiere_soporte: bool


def calidad_q(q: float) -> str:
    for lim, txt in CLASES_Q:
        if q >= lim:
            return txt
    return "Excepcionalmente mala"


def q_barton(rqd: float, jn: float, jr: float, ja: float, jw: float, srf: float,
             ancho: float, esr: float) -> ResultadoQ:
    rqd = max(rqd, 10)  # Barton: usar RQD = 10 cuando es menor
    q = rqd / jn * jr / ja * jw / srf
    de = ancho / esr
    vano = 2 * esr * q ** 0.4
    lp = 2 + 0.15 * ancho / esr
    pr = 2 * math.sqrt(jn) * q ** (-1 / 3) / (3 * jr) * 10
    return ResultadoQ(q, calidad_q(q), rqd / jn, jr / ja, jw / srf, rmr_desde_q(q), de, vano, lp, pr, ancho > vano)


# ================================================================ Cartilla GSI
ESTRUCTURA = {
    "LF": "Levemente fracturada (3 a 4 familias, bloques grandes)",
    "F": "Moderadamente fracturada (bloques bien trabados, 4 a 6 fract./m)",
    "MF": "Muy fracturada (bloques angulosos, 6 a 12 fract./m)",
    "IF": "Intensamente fracturada (plegada, más de 12 fract./m)",
    "T": "Triturada (zona de falla, roca tipo suelo)",
}
CONDICION = {
    "MB": "Muy buena (muy rugosa, sana, se raya con cuchilla con dificultad)",
    "B": "Buena (rugosa, ligeramente alterada, manchas de óxido)",
    "R": "Regular (lisa, moderadamente alterada, se indenta con golpe de picota)",
    "P": "Pobre (espejo de falla, alterada, rellenos de arcilla blanda)",
    "MP": "Muy pobre (muy alterada, rellenos de arcilla, se excava con picota)",
}
_GSI = {
    "LF": {"MB": 85, "B": 75, "R": 62, "P": 50, "MP": 40},
    "F": {"MB": 75, "B": 65, "R": 55, "P": 42, "MP": 32},
    "MF": {"MB": 65, "B": 55, "R": 45, "P": 35, "MP": 25},
    "IF": {"MB": 52, "B": 45, "R": 35, "P": 25, "MP": 15},
    "T": {"MB": 40, "B": 32, "R": 25, "P": 15, "MP": 8},
}


def gsi_cartilla(estructura: str, condicion: str) -> int:
    return _GSI[estructura][condicion]


def tabla_gsi() -> dict:
    return _GSI


def tipo_roca_gsi(gsi: float) -> str:
    """Tipo de roca por RMR ≈ GSI + 5."""
    return clase_rmr(gsi + 5)[0]
