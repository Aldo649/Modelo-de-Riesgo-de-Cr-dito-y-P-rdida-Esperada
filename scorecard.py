"""Conversión de la PD a un puntaje (scorecard) con la convención de la industria.

    Score = Offset + Factor * ln(momios_buenos),   momios_buenos = (1 - PD) / PD
    Factor = PDO / ln(2)
    Offset = Score_base - Factor * ln(Momios_base)

Con Score_base = 600, Momios_base = 50:1 y PDO = 20, un puntaje de 600 equivale
a 50 buenos por cada malo (PD = 1/51 ≈ 1.96 %) y cada 20 puntos adicionales
duplican los momios.
"""

import numpy as np
import pandas as pd

from . import config as cfg


def factor_offset() -> tuple[float, float]:
    factor = cfg.PDO / np.log(2)
    offset = cfg.SCORE_BASE - factor * np.log(cfg.ODDS_BASE)
    return float(factor), float(offset)


def pd_a_score(pd_pred) -> np.ndarray:
    """Puntaje (mayor = menor riesgo). La PD se recorta para evitar log(0)."""
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-6, 1 - 1e-6)
    factor, offset = factor_offset()
    return offset + factor * np.log((1 - p) / p)


def score_a_pd(score) -> np.ndarray:
    """Operación inversa: del puntaje a la probabilidad de incumplimiento."""
    factor, offset = factor_offset()
    momios = np.exp((np.asarray(score, dtype=float) - offset) / factor)
    return 1 / (1 + momios)


def puntos_por_variable(coeficientes: pd.DataFrame) -> pd.DataFrame:
    """Puntos que suma o resta cada variable por cada +1 desviación estándar
    (variables numéricas) o por pertenecer a la categoría (indicadoras)."""
    factor, _ = factor_offset()
    t = coeficientes[coeficientes["variable"] != "const"].copy()
    t["puntos"] = -factor * t["coeficiente"]
    return t[["variable", "coeficiente", "puntos"]].sort_values("puntos")


def tabla_bandas(score, y, pd_pred, ancho: int = 40) -> pd.DataFrame:
    """Resumen por bandas de puntaje: tamaño, PD media y tasa observada."""
    df = pd.DataFrame({"score": score, "y": np.asarray(y), "pd": np.asarray(pd_pred)})
    piso = int(np.floor(df["score"].min() / ancho) * ancho)
    techo = int(np.ceil(df["score"].max() / ancho) * ancho) + ancho
    df["banda"] = pd.cut(df["score"], bins=range(piso, techo, ancho), right=False)
    t = df.groupby("banda", observed=True).agg(
        creditos=("y", "size"), pd_media=("pd", "mean"), tasa_observada=("y", "mean"))
    t["pct_cartera"] = t["creditos"] / len(df)
    t = t.reset_index()
    t["banda"] = t["banda"].astype(str)
    return t
