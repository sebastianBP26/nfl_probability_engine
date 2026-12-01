# src/sack_condicional.py
"""
Probabilidad condicional · ¿un sack te mata la serie?
=====================================================

Por equipo, la probabilidad de conseguir un primero y diez (o touchdown) en una
serie de downs, dado que en esa serie hubo un sack:

    P(A | B) = P(A ∩ B) / P(B)

    A  la serie termina en primero y diez o touchdown (series_success == 1)
    B  en la serie hubo al menos un sack            (max(sack) == 1)

Se mide por SERIE, no por jugada: en la misma jugada del sack casi nunca hay
primero y diez (solo por castigo), así que P(A ∩ B) por jugada ≈ 0.

Universo: series de temporada regular con al menos una jugada de pase o carrera,
sin las que terminan en "QB kneel" o "End of half" (no son un intento real).

Histórico y ajuste por muestra chica
    La liga se compara contra las N temporadas previas (default 10). Por equipo,
    cada temporada tiene apenas 10–40 series con sack, así que P(A|B) se contrae
    hacia el promedio histórico (Bayes empírico, beta-binomial):

        p_ajustada = (n(A∩B) + k·μ) / (n(B) + k)

    μ = P(A|B) de la liga en el histórico. k = cuántas "series de la liga" pesa el
    promedio, y sale del histórico por método de momentos: lo que varían los
    equipos entre sí, menos lo que variarían por puro azar binomial.

Fuente: nflreadpy.load_pbp (columnas sack, series, series_success,
series_result, posteam). Las temporadas cerradas se guardan en
data/processed/sack_series/ para no volver a descargarlas.

Uso:
    python3 src/sack_condicional.py                 # semanas 1 … (última completa)
    python3 src/sack_condicional.py --hasta 11 --formatos size_2 --historia 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekly_content import (  # noqa: E402
    ANCHO_PX, AZUL, AZUL_TXT, BLANCO, ESTILO, FORMATOS, LINEA, MARGEN, NEUTRO, PANEL, ROJO,
    ROJO_TXT, SEASON, TENUE, TEXTO, TEXTO2, Y_LINEA, _a_px, _caja, _capa, _e, _guardar, _hline,
    _lienzo, _logo, _miles, _pildora, _texto, _vline, usar_formato,
)

DER = ANCHO_PX - MARGEN
SIN_INTENTO = ["QB kneel", "End of half"]
TEMA = "Probabilidad condicional"
HISTORIA = 10   # temporadas previas para el histórico y el ajuste
CACHE = ROOT / "data" / "processed" / "sack_series"


# ══════════════════════════════════════════════════════════════════════════════
# 1 · Datos
# ══════════════════════════════════════════════════════════════════════════════
def ultima_semana_completa(pbp: pl.DataFrame, season: int) -> int:
    """Última semana de temporada regular con todos sus partidos en el play-by-play."""
    cal = nfl.load_schedules(season).filter(pl.col("game_type") == "REG")
    por_semana = cal.group_by("week").agg(pl.len().alias("prog"))
    jugados = (pbp.filter(pl.col("season_type") == "REG")
               .group_by("week").agg(pl.col("game_id").n_unique().alias("jug")))
    t = por_semana.join(jugados, on="week", how="left").fill_null(0)
    completas = t.filter(pl.col("jug") >= pl.col("prog"))["week"]
    return int(completas.max())


def _series(pbp: pl.DataFrame, hasta: int | None = None) -> pd.DataFrame:
    """Jugadas -> una fila por serie de downs: equipo, A (convirtió) y B (hubo sack)."""
    filtro = (pl.col("season_type") == "REG") & pl.col("posteam").is_not_null() \
        & pl.col("play_type").is_in(["pass", "run"]) & pl.col("series_result").is_not_null()
    if hasta is not None:
        filtro &= pl.col("week") <= hasta
    ser = (pbp.filter(filtro)
           .group_by(["season", "game_id", "series", "posteam"])
           .agg(pl.col("sack").max().alias("B"),
                pl.col("series_success").max().alias("A"),
                pl.col("series_result").first())
           .filter(~pl.col("series_result").is_in(SIN_INTENTO))
           .with_columns(pl.col("A").cast(pl.Int8), pl.col("B").cast(pl.Int8)))
    return ser.to_pandas()


def series_con_sack(season: int = SEASON, hasta: int | None = None):
    """Series de la temporada en curso, hasta la última semana completa."""
    pbp = nfl.load_pbp(season)
    hasta = hasta or ultima_semana_completa(pbp, season)
    return _series(pbp, hasta), hasta


def series_historicas(seasons) -> pd.DataFrame:
    """Series de temporadas cerradas (temporada regular completa), con caché en disco."""
    CACHE.mkdir(parents=True, exist_ok=True)
    partes, faltan = [], []
    for s in seasons:
        f = CACHE / f"series_{s}.parquet"
        (partes.append(pd.read_parquet(f)) if f.exists() else faltan.append(s))
    if faltan:
        print(f"Descargando play-by-play {faltan} (una sola vez)...")
        nuevas = _series(nfl.load_pbp(faltan))
        for s, d in nuevas.groupby("season"):
            d.to_parquet(CACHE / f"series_{s}.parquet", index=False)
        partes.append(nuevas)
    return pd.concat(partes, ignore_index=True)


def historia_liga(ser: pd.DataFrame) -> pd.DataFrame:
    """P(A), P(B) y P(A|B) de la liga por temporada."""
    g = ser.assign(AyB=ser["A"] * ser["B"]).groupby("season")
    h = g.agg(series=("A", "size"), con_sack=("B", "sum"), a_y_b=("AyB", "sum"),
              p_a=("A", "mean"))
    h["p_b"] = h["con_sack"] / h["series"]
    h["p_a_dado_b"] = h["a_y_b"] / h["con_sack"]
    return h


def fuerza_promedio(ser_hist: pd.DataFrame) -> dict:
    """
    μ y k del ajuste, por método de momentos sobre equipo-temporada:
      var_obs   varianza real de P(A|B) entre equipos en cada temporada
      var_azar  la que habría si todos fueran iguales: promedio de μ(1-μ)/m
      τ²        var_obs - var_azar (diferencias reales entre equipos)
      k         μ(1-μ)/τ² - 1  (fuerza de la beta a priori, en "series")
    """
    eq = (ser_hist[ser_hist["B"] == 1].groupby(["season", "posteam"])["A"]
          .agg(k="sum", m="size").reset_index())
    eq["p"] = eq["k"] / eq["m"]
    por_temp = []
    for _, d in eq.groupby("season"):
        mu_t = d["k"].sum() / d["m"].sum()
        por_temp.append((d["p"].var(ddof=1), (mu_t * (1 - mu_t) / d["m"]).mean()))
    var_obs, var_azar = map(float, np.mean(por_temp, axis=0))
    mu = eq["k"].sum() / eq["m"].sum()
    tau2 = max(var_obs - var_azar, 1e-6)
    return dict(mu=mu, var_obs=var_obs, var_azar=var_azar, tau2=tau2,
                senal=tau2 / var_obs, k=mu * (1 - mu) / tau2 - 1)


def ajustar(t: pd.DataFrame, mu: float, k: float) -> pd.DataFrame:
    """Contrae P(A|B) de cada equipo hacia μ: (n(A∩B) + k·μ) / (n(B) + k)."""
    t = t.copy()
    t["peso_equipo"] = t["con_sack"] / (t["con_sack"] + k)
    t["p_ajustada"] = (t["a_y_b"] + k * mu) / (t["con_sack"] + k)
    return t


def tabla_condicional(ser: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """P(B), P(A ∩ B) y P(A | B) por equipo y para la liga."""
    ser = ser.assign(AyB=ser["A"] * ser["B"])
    t = (ser.groupby("posteam")
         .agg(series=("A", "size"), con_sack=("B", "sum"), a_y_b=("AyB", "sum"),
              p_a=("A", "mean"))
         .astype({"con_sack": int, "a_y_b": int}))
    t["p_b"] = t["con_sack"] / t["series"]
    t["p_a_y_b"] = t["a_y_b"] / t["series"]
    t["p_a_dado_b"] = t["p_a_y_b"] / t["p_b"]
    t = t.sort_values(["p_a_dado_b", "con_sack"], ascending=[False, False])
    n, nb, nab = len(ser), int(ser["B"].sum()), int(ser["AyB"].sum())
    liga = dict(series=n, con_sack=nb, a_y_b=nab, p_a=ser["A"].mean(), p_b=nb / n,
                p_a_y_b=nab / n, p_a_dado_b=nab / nb)
    return t, liga


# ══════════════════════════════════════════════════════════════════════════════
# 2 · Láminas
# ══════════════════════════════════════════════════════════════════════════════
def _pct(p, d=1):
    return f"{100 * p:.{d}f}%"


def graf_formula(liga: dict, hasta: int, ruta: Path):
    """Lámina 1: la fórmula con los números de la liga y el contraste P(A) vs P(A|B)."""
    fig = _lienzo("Probabilidad condicional", "¿Un sack mata la serie?",
                  f"Semanas 1–{hasta} · temporada regular", tema=TEMA)

    # Definiciones
    y = Y_LINEA + 70
    for letra, txt in (("A", "La serie termina en primero y diez (o TD)"),
                       ("B", "En la serie hubo al menos un sack")):
        _caja(fig, MARGEN, y - 30, MARGEN + 60, y + 30, AZUL, radio=10)
        _texto(fig, MARGEN + 30, y, letra, 32, "#FFFFFF", bold=True, ha="center")
        _texto(fig, MARGEN + 88, y, txt, 26, TEXTO)
        y += 84

    # Fórmula con conteos
    y += 30
    _caja(fig, MARGEN, y, DER, y + 330, PANEL, radio=12)
    _texto(fig, 540, y + 56, "P(A | B)  =  P(A ∩ B)  /  P(B)", 40, TEXTO, bold=True,
           ha="center")
    filas = [
        ("P(A ∩ B)", f"{liga['a_y_b']} de {_miles(liga['series'])} series",
         _pct(liga["p_a_y_b"])),
        ("P(B)", f"{liga['con_sack']} de {_miles(liga['series'])} series",
         _pct(liga["p_b"])),
    ]
    yf = y + 130
    for nombre, conteo, valor in filas:
        _texto(fig, MARGEN + 40, yf, nombre, 26, AZUL_TXT, bold=True)
        _texto(fig, 560, yf, conteo, 24, TEXTO2, ha="center")
        _texto(fig, DER - 40, yf, valor, 28, TEXTO, bold=True, ha="right")
        yf += 62
    _hline(fig, MARGEN + 40, DER - 40, yf - 22, LINEA, 2)
    _texto(fig, MARGEN + 40, yf + 18, "P(A | B)", 26, ROJO_TXT, bold=True)
    _texto(fig, 560, yf + 18,
           f"{_pct(liga['p_a_y_b'])} / {_pct(liga['p_b'])}", 24, TEXTO2, ha="center")
    _texto(fig, DER - 40, yf + 18, _pct(liga["p_a_dado_b"]), 30, ROJO_TXT, bold=True,
           ha="right")

    # Contraste: cualquier serie vs serie con sack
    y += 400
    _texto(fig, 540, y, "De cada 100 series, ¿cuántas consiguen 1er y 10 o TD?", 24,
           TEXTO2, ha="center")
    y += 50
    bx0, bx1 = 330, DER
    for etiqueta, p, color, txt in (("Cualquier serie", liga["p_a"], AZUL, AZUL_TXT),
                                    ("Con un sack", liga["p_a_dado_b"], ROJO, ROJO_TXT)):
        _texto(fig, MARGEN, y + 28, etiqueta, 26, TEXTO, bold=True)
        _caja(fig, bx0, y, bx1, y + 56, PANEL)
        _caja(fig, bx0, y, bx0 + (bx1 - bx0) * p, y + 56, color)
        _texto(fig, bx0 + (bx1 - bx0) * p + 14, y + 28, f"{round(100 * p)}", 34, txt,
               bold=True)
        y += 84

    caida = 1 - liga["p_a_dado_b"] / liga["p_a"]
    _texto(fig, 540, y + 20,
           f"Un sack le quita {round(100 * caida)}% de sus opciones a la serie", 22, TEXTO2,
           ha="center")
    _texto(fig, 540, y + 62, "Por serie de downs, no por jugada: en la jugada del sack casi "
           "nunca hay primero y diez", 15, TENUE, ha="center")
    return _guardar(fig, ruta)


def graf_equipos(t: pd.DataFrame, liga: dict, hasta: int, ruta: Path):
    """Lámina 2: P(A|B) de los 32 equipos, con conteos y la línea de la liga."""
    fig = _lienzo("Probabilidad condicional", "Primero y diez tras un sack",
                  f"P(A | B) por equipo · semanas 1–{hasta}", tema=TEMA)
    n = len(t)
    FILA = 30
    top = Y_LINEA + 30
    bx0, bx1 = 250, 800
    tope = max(0.5, float(t["p_a_dado_b"].max()))

    def xb(p):
        return bx0 + (bx1 - bx0) * p / tope

    _texto(fig, 100, top, "#", 15, TENUE, bold=True, ha="center")
    _texto(fig, 160, top, "EQUIPO", 15, TENUE, bold=True)
    _texto(fig, bx0, top, "P(1er Y 10 | SACK)", 15, TENUE, bold=True)
    _texto(fig, DER, top, "CONVIRTIÓ", 15, TENUE, bold=True, ha="right")
    y = top + 22
    _hline(fig, MARGEN, DER, y)
    y0_barras = y

    previo, rango = None, 0
    for i, (team, r) in enumerate(t.iterrows()):
        p = r["p_a_dado_b"]
        rango = rango if p == previo else i + 1
        previo = p
        lider = rango == 1
        yc = y + FILA / 2
        if lider:
            _caja(fig, MARGEN, y + 1, DER, y + FILA, PANEL)
        _texto(fig, 100, yc, f"{rango}", 18, ROJO_TXT if lider else TEXTO2, bold=True,
               ha="center")
        _logo(fig, team, 140, yc, 24)
        _texto(fig, 160, yc, team, 18, TEXTO, bold=lider)
        _caja(fig, bx0, yc - 9, bx1, yc + 9, PANEL if not lider else LINEA)
        if p > 0:
            _caja(fig, bx0, yc - 9, xb(p), yc + 9,
                  AZUL if p >= liga["p_a_dado_b"] else NEUTRO)
        _texto(fig, xb(p) + 8, yc, _pct(p, 0), 16, ROJO_TXT if lider else TEXTO, bold=True)
        _texto(fig, DER, yc, f"{int(r['a_y_b'])} de {int(r['con_sack'])}", 17, TEXTO2, ha="right")
        y += FILA
    _hline(fig, MARGEN, DER, y)

    # Línea de la liga
    xl = xb(liga["p_a_dado_b"])
    _vline(fig, xl, y0_barras, y, ROJO, 2)
    _texto(fig, xl, y + 18, f"Liga {_pct(liga['p_a_dado_b'])}", 16, ROJO_TXT, bold=True,
           ha="center")

    _texto(fig, 540, y + 50, "Barra azul: arriba del promedio de la liga · "
           "CONVIRTIÓ: series con sack que aun así llegaron a primero y diez o TD", 13, TENUE,
           ha="center")
    _texto(fig, 540, y + 72, "Muestras chicas (10–40 series con sack por equipo): "
           "un 0% puede ser mala suerte", 13, TENUE, ha="center")
    return _guardar(fig, ruta)


def _punto(fig, x, y, r, color, borde=None):
    """Círculo de radio r px (diseño) en (x, y); con `borde` queda hueco."""
    X, Y = _a_px(fig, x, y)
    _capa(fig).add_patch(Circle((X, Y), _e(r), facecolor="none" if borde else color,
                                edgecolor=borde or "none", lw=1.4 * _e(1) if borde else 0,
                                zorder=5))


def graf_historia(hist: pd.DataFrame, season: int, hasta: int, prior: dict, ruta: Path):
    """Lámina 3: P(A|B) de la liga por temporada; la actual resaltada."""
    previas = hist[hist.index < season]
    a0, a1 = int(previas.index.min()), int(previas.index.max())
    fig = _lienzo("Probabilidad condicional", "No es cosa de este año",
                  f"P(1er y 10 | sack) de la liga · {a0}–{season}", tema=TEMA)
    FILA = 50
    top = Y_LINEA + 40
    bx0, bx1, tope = 230, 800, 0.30

    def xb(p):
        return bx0 + (bx1 - bx0) * p / tope

    _texto(fig, MARGEN, top, "TEMPORADA", 15, TENUE, bold=True)
    _texto(fig, bx0, top, "P(1ER Y 10 | SACK)", 15, TENUE, bold=True)
    _texto(fig, DER, top, "SERIES CON SACK", 15, TENUE, bold=True, ha="right")
    y = top + 22
    _hline(fig, MARGEN, DER, y)
    y0 = y
    for temp, r in hist.iterrows():
        actual = temp == season
        yc = y + FILA / 2
        if actual:
            _caja(fig, MARGEN, y + 1, DER, y + FILA, PANEL)
        _texto(fig, MARGEN + 8, yc, f"{temp}" + ("*" if actual else ""), 22,
               ROJO_TXT if actual else TEXTO2, bold=actual)
        _caja(fig, bx0, yc - 12, xb(r["p_a_dado_b"]), yc + 12, ROJO if actual else AZUL)
        _texto(fig, xb(r["p_a_dado_b"]) + 10, yc, _pct(r["p_a_dado_b"]), 20,
               ROJO_TXT if actual else TEXTO, bold=True)
        _texto(fig, DER, yc, _miles(r["con_sack"]), 20, TEXTO2, ha="right")
        y += FILA
        _hline(fig, MARGEN, DER, y)

    xm = xb(prior["mu"])
    _vline(fig, xm, y0, y, TEXTO2, 1)
    _texto(fig, xm, y + 18, f"Promedio {a0}–{a1}: {_pct(prior['mu'])}", 15, TEXTO2,
           bold=True, ha="center")

    lo, hi = previas["p_a_dado_b"].min(), previas["p_a_dado_b"].max()
    _pildora(fig, 540, y + 60, f"{100 * lo:.1f}–{100 * hi:.1f}%",
             f"RANGO DE LA LIGA EN {len(previas)} TEMPORADAS", ancho=720, alto=140)
    _texto(fig, 540, y + 236, f"*{season}: semanas 1–{hasta} · temporada regular", 14,
           TENUE, ha="center")
    return _guardar(fig, ruta)


def graf_ajustado(t: pd.DataFrame, prior: dict, hasta: int, a0: int, a1: int, ruta: Path):
    """Lámina 4: lo observado (círculo hueco) contra lo ajustado (punto azul) por equipo."""
    fig = _lienzo("Probabilidad condicional", "Quitando la suerte",
                  f"P(1er y 10 | sack) ajustada por muestra · semanas 1–{hasta}", tema=TEMA)
    t = t.sort_values(["p_ajustada", "con_sack"], ascending=[False, False])
    FILA = 30
    top = Y_LINEA + 30
    bx0, bx1 = 250, 760
    tope = max(0.45, float(t["p_a_dado_b"].max()) + 0.02)

    def xb(p):
        return bx0 + (bx1 - bx0) * p / tope

    _texto(fig, 100, top, "#", 15, TENUE, bold=True, ha="center")
    _texto(fig, 160, top, "EQUIPO", 15, TENUE, bold=True)
    _texto(fig, bx0, top, "OBSERVADO  →  AJUSTADO", 15, TENUE, bold=True)
    _texto(fig, 900, top, "AJUSTADO", 15, TENUE, bold=True, ha="right")
    _texto(fig, DER, top, "OBSERV.", 15, TENUE, bold=True, ha="right")
    y = top + 22
    _hline(fig, MARGEN, DER, y)
    y0 = y
    for i, (team, r) in enumerate(t.iterrows()):
        yc = y + FILA / 2
        lider = i == 0
        if lider:
            _caja(fig, MARGEN, y + 1, DER, y + FILA, PANEL)
        _texto(fig, 100, yc, f"{i + 1}", 18, ROJO_TXT if lider else TEXTO2, bold=True,
               ha="center")
        _logo(fig, team, 140, yc, 24)
        _texto(fig, 160, yc, team, 18, TEXTO, bold=lider)
        xo, xa = xb(r["p_a_dado_b"]), xb(r["p_ajustada"])
        _hline(fig, min(xo, xa), max(xo, xa), yc, LINEA, 3)
        _punto(fig, xo, yc, 6, None, borde=TENUE)
        _punto(fig, xa, yc, 9, AZUL)
        _texto(fig, 900, yc, _pct(r["p_ajustada"]), 18, ROJO_TXT if lider else TEXTO,
               bold=True, ha="right")
        _texto(fig, DER, yc, _pct(r["p_a_dado_b"], 0), 17, TENUE, ha="right")
        y += FILA
    _hline(fig, MARGEN, DER, y)

    xm = xb(prior["mu"])
    _vline(fig, xm, y0, y, ROJO, 2)
    _texto(fig, xm, y + 18, f"Histórico {_pct(prior['mu'])}", 16, ROJO_TXT, bold=True,
           ha="center")
    _texto(fig, 540, y + 50, "Círculo: lo que pasó · punto azul: estimado ajustado = "
           f"(convirtió + {prior['k']:.0f}·{_pct(prior['mu'])}) / (con sack + {prior['k']:.0f})",
           13, TENUE, ha="center")
    _texto(fig, 540, y + 72, f"Con {a0}–{a1}: solo ~{100 * prior['senal']:.0f}% de la diferencia "
           "entre equipos es real; el resto es azar", 13, TENUE, ha="center")
    return _guardar(fig, ruta)


def graf_universo(liga: dict, hasta: int, ruta: Path):
    """Lámina 5: dos cuadrículas de 100 series. Condicionar = cambiar de universo."""
    fig = _lienzo("Probabilidad condicional", "Cambiar de universo",
                  "P(A | B): solo cuentas las series con sack", tema=TEMA)
    LADO, GAP = 38, 4
    ancho = 10 * LADO + 9 * GAP
    y0 = Y_LINEA + 200
    paneles = [(MARGEN, "TODAS LAS SERIES", round(100 * liga["p_a"]), AZUL, AZUL_TXT,
                "P(A)", liga["p_a"]),
               (DER - ancho, "SOLO SERIES CON SACK", round(100 * liga["p_a_dado_b"]), ROJO,
                ROJO_TXT, "P(A | B)", liga["p_a_dado_b"])]
    for x0, titulo, n, color, txt, nombre, p in paneles:
        cx = x0 + ancho / 2
        _texto(fig, cx, y0 - 60, titulo, 20, TEXTO, bold=True, ha="center")
        for i in range(100):
            f, c = divmod(i, 10)
            x, y = x0 + c * (LADO + GAP), y0 + f * (LADO + GAP)
            _caja(fig, x, y, x + LADO, y + LADO, color if i < n else PANEL, radio=4)
        yb = y0 + ancho
        _texto(fig, cx, yb + 60, f"{n} de 100", 44, txt, bold=True, ha="center")
        _texto(fig, cx, yb + 112, f"llegan al 1er y 10 o TD · {nombre} = {_pct(p)}", 18, TEXTO2,
               ha="center")
    _texto(fig, 540, y0 + ancho / 2, "→", 54, TEXTO2, bold=True, ha="center")
    yb = y0 + ancho + 190
    _hline(fig, MARGEN, DER, yb, LINEA)
    _texto(fig, 540, yb + 44, "Saber que hubo sack te cambia la probabilidad", 24, TEXTO,
           bold=True, ha="center")
    _texto(fig, 540, yb + 86, f"{liga['a_y_b']} de {liga['con_sack']} series con sack "
           f"llegaron al 1er y 10 o TD · semanas 1–{hasta}", 17, TENUE, ha="center")
    return _guardar(fig, ruta)


def graf_formula_grande(liga: dict, hasta: int, ruta: Path):
    """Lámina 7: la fórmula sola, grande, con cómo se lee cada símbolo y los conteos."""
    fig = _lienzo("Probabilidad condicional", "La fórmula",
                  "Cómo se lee, símbolo por símbolo", tema=TEMA)

    # P(A | B) = P(A ∩ B) / P(B), con la fracción de verdad
    yc = Y_LINEA + 150
    _texto(fig, 260, yc, "P(A | B)", 76, ROJO_TXT, bold=True, ha="center")
    _texto(fig, 500, yc, "=", 72, TEXTO2, bold=True, ha="center")
    xf = 760
    _texto(fig, xf, yc - 68, "P(A ∩ B)", 64, AZUL_TXT, bold=True, ha="center")
    _hline(fig, xf - 190, xf + 190, yc, TEXTO, 4)
    _texto(fig, xf, yc + 68, "P(B)", 64, TEXTO, bold=True, ha="center")

    # Cómo se lee
    y = yc + 160
    _hline(fig, MARGEN, DER, y, LINEA)
    _texto(fig, MARGEN, y + 44, "CÓMO SE LEE", 18, TENUE, bold=True)
    y += 80
    filas = [("A", AZUL, "La serie termina en primero y diez o TD"),
             ("B", ROJO, "En la serie hubo al menos un sack"),
             ("|", NEUTRO, "«dado»: ya sabes que pasó B"),
             ("∩", NEUTRO, "«y»: pasan A y B a la vez")]
    for simbolo, color, txt in filas:
        _caja(fig, MARGEN, y, DER, y + 90, PANEL, radio=12)
        _caja(fig, MARGEN + 18, y + 12, MARGEN + 84, y + 78, color, radio=10)
        _texto(fig, MARGEN + 51, y + 45, simbolo, 36, BLANCO, bold=True, ha="center")
        _texto(fig, MARGEN + 116, y + 45, txt, 27, TEXTO)
        y += 106

    # Con los conteos
    y += 30
    _hline(fig, MARGEN, DER, y, LINEA)
    _texto(fig, MARGEN, y + 44, f"CON LOS CONTEOS · SEMANAS 1–{hasta}", 18, TENUE, bold=True)
    y += 120
    _texto(fig, 590, y, f"{liga['a_y_b']} / {liga['con_sack']}  =", 60, TEXTO, bold=True,
           ha="right")
    _texto(fig, 620, y, _pct(liga["p_a_dado_b"]), 60, ROJO_TXT, bold=True)
    _texto(fig, 540, y + 62, "series con sack que llegaron a 1er y 10 o TD / series con sack",
           17, TENUE, ha="center")
    return _guardar(fig, ruta)


def graf_top_bottom(t: pd.DataFrame, liga: dict, hasta: int, ruta: Path, n=5):
    """Lámina 6: los n que mejor y peor se levantan de un sack (observado, con conteos)."""
    fig = _lienzo("Probabilidad condicional", "¿Quién se levanta de un sack?",
                  f"P(1er y 10 | sack) · semanas 1–{hasta}", tema=TEMA)
    t = t.sort_values(["p_a_dado_b", "con_sack"], ascending=[False, False])
    rango = t["p_a_dado_b"].rank(ascending=False, method="min").astype(int)
    FILA = 62
    bx0, bx1 = 300, 790
    tope = max(0.45, float(t["p_a_dado_b"].max()) + 0.02)

    def xb(p):
        return bx0 + (bx1 - bx0) * p / tope

    def bloque(y, titulo, color_txt, color_barra, equipos):
        _texto(fig, MARGEN, y, titulo, 20, color_txt, bold=True)
        _texto(fig, DER, y, "CONVIRTIÓ", 15, TENUE, bold=True, ha="right")
        y += 24
        _hline(fig, MARGEN, DER, y)
        for team, r in equipos.iterrows():
            yc = y + FILA / 2
            p = r["p_a_dado_b"]
            _texto(fig, 100, yc, f"{rango[team]}", 24, TEXTO2, bold=True, ha="center")
            _logo(fig, team, 162, yc, 40)
            _texto(fig, 200, yc, team, 26, TEXTO, bold=True)
            _caja(fig, bx0, yc - 13, bx1, yc + 13, PANEL)
            if p > 0:
                _caja(fig, bx0, yc - 13, xb(p), yc + 13, color_barra)
            _texto(fig, xb(p) + 10, yc, _pct(p, 0), 24, color_txt, bold=True)
            _texto(fig, DER, yc, f"{int(r['a_y_b'])} de {int(r['con_sack'])}", 22, TEXTO2,
                   ha="right")
            y += FILA
            _hline(fig, MARGEN, DER, y)
        return y

    y = bloque(Y_LINEA + 50, "LOS QUE MEJOR SE LEVANTAN", AZUL_TXT, AZUL, t.head(n))
    y += 34
    _caja(fig, MARGEN, y, DER, y + 56, PANEL, radio=8)
    _texto(fig, 540, y + 28, f"Promedio de la liga: {_pct(liga['p_a_dado_b'])}", 22, TEXTO,
           bold=True, ha="center")
    y = bloque(y + 56 + 50, "LOS QUE PEOR", ROJO_TXT, ROJO, t.tail(n))
    _texto(fig, 540, y + 40, "Pocos casos por equipo (10–40): buena parte es suerte", 16,
           TENUE, ha="center")
    _texto(fig, 540, y + 66, "Los 32 equipos, con el ajuste por suerte, en el canal", 16,
           TEXTO2, bold=True, ha="center")
    return _guardar(fig, ruta)


# ══════════════════════════════════════════════════════════════════════════════
# 3 · Orquestación
# ══════════════════════════════════════════════════════════════════════════════
def generar(season=SEASON, hasta=None, formatos=None, out=None, historia=HISTORIA):
    ser, hasta = series_con_sack(season, hasta)
    t, liga = tabla_condicional(ser)

    temporadas = list(range(season - historia, season))
    ser_hist = series_historicas(temporadas)
    prior = fuerza_promedio(ser_hist)
    t = ajustar(t, prior["mu"], prior["k"])
    hist = historia_liga(pd.concat([ser_hist, ser], ignore_index=True))

    carpeta = Path(out) if out else ROOT / "canal" / "especiales" / f"sack_condicional_s{hasta}"
    (carpeta / "tablas").mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(carpeta / "tablas" / "sack_condicional.csv")
    hist.round(4).to_csv(carpeta / "tablas" / "historia_liga.csv")

    print(f"Liga · semanas 1–{hasta}: {liga['a_y_b']}/{liga['con_sack']} series con sack "
          f"convirtieron → P(A|B) = {_pct(liga['p_a_dado_b'])} "
          f"(P(A) = {_pct(liga['p_a'])})")
    print(f"Histórico {temporadas[0]}–{temporadas[-1]}: μ = {_pct(prior['mu'])}, "
          f"k = {prior['k']:.0f}, señal = {100 * prior['senal']:.0f}% de la varianza entre equipos")
    rutas = []
    plt.rcParams.update(ESTILO)
    for nombre in formatos or list(FORMATOS):
        with usar_formato(FORMATOS[nombre]):
            d = carpeta / nombre
            rutas.append(graf_formula(liga, hasta, d / "01_formula.png"))
            rutas.append(graf_equipos(t, liga, hasta, d / "02_equipos.png"))
            rutas.append(graf_historia(hist, season, hasta, prior, d / "03_historia.png"))
            rutas.append(graf_ajustado(t, prior, hasta, temporadas[0], temporadas[-1],
                                       d / "04_ajustado.png"))
            rutas.append(graf_universo(liga, hasta, d / "05_universo.png"))
            rutas.append(graf_top_bottom(t, liga, hasta, d / "06_top_bottom.png"))
            rutas.append(graf_formula_grande(liga, hasta, d / "07_formula_grande.png"))
    for r in rutas:
        print("✓", r.relative_to(ROOT))
    return t, liga, rutas


def main(argv=None):
    p = argparse.ArgumentParser(description="P(primero y diez | sack) por equipo")
    p.add_argument("--season", type=int, default=SEASON)
    p.add_argument("--hasta", type=int, default=None,
                   help="Última semana incluida (default: la última completa)")
    p.add_argument("--formatos", nargs="+", choices=list(FORMATOS), default=None)
    p.add_argument("--historia", type=int, default=HISTORIA,
                   help="Temporadas previas para el histórico y el ajuste (default: 10)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    generar(a.season, a.hasta, a.formatos, a.out, a.historia)


if __name__ == "__main__":
    main()
