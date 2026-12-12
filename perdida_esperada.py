"""Pérdida esperada: EL = PD x LGD x EAD (Basilea) y ECL por etapas (IFRS 9)."""

import numpy as np
import pandas as pd

from . import config as cfg


# ---------------------------------------------------------------------------
# LGD (pérdida dado el incumplimiento)
# ---------------------------------------------------------------------------
def estimar_lgd(entrena: pd.DataFrame) -> pd.DataFrame:
    """LGD por tipo de garantía, ponderada por exposición:

        LGD_g = 1 - (suma de recuperaciones) / (suma de exposiciones al incumplimiento)

    Se calcula únicamente con los créditos incumplidos del conjunto de
    entrenamiento. Ponderar por exposición hace que un crédito grande pese más
    que uno pequeño, como en la práctica regulatoria.
    """
    malos = entrena[entrena[cfg.OBJETIVO] == 1]
    g = malos.groupby("tipo_garantia").agg(
        incumplidos=("saldo_actual", "size"),
        exposicion=("saldo_actual", "sum"),
        recuperado=("recuperacion", "sum"),
        lgd_simple=("lgd_observada", "mean"),
    )
    g["lgd"] = 1 - g["recuperado"] / g["exposicion"]
    return g.reset_index()[["tipo_garantia", "incumplidos", "lgd_simple", "lgd"]]


def asignar_lgd(datos: pd.DataFrame, tabla_lgd: pd.DataFrame) -> pd.Series:
    """Asigna a cada crédito la LGD de su tipo de garantía (si una garantía no
    tiene incumplidos en entrenamiento, se usa la LGD global como respaldo)."""
    mapa = tabla_lgd.set_index("tipo_garantia")["lgd"]
    respaldo = float(mapa.mean())
    return datos["tipo_garantia"].map(mapa).fillna(respaldo)


# ---------------------------------------------------------------------------
# Pérdida esperada (Basilea)
# ---------------------------------------------------------------------------
def calcular_el(datos: pd.DataFrame, pd_pred, lgd: pd.Series) -> pd.DataFrame:
    """EL_i = PD_i x LGD_i x EAD_i. En créditos amortizables con pagos fijos,
    la exposición (EAD) es el saldo insoluto y el factor de conversión es 1."""
    r = pd.DataFrame({
        "id_credito": datos["id_credito"].values,
        "producto": datos["producto"].values,
        "tipo_garantia": datos["tipo_garantia"].values,
        "PD": np.asarray(pd_pred),
        "LGD": lgd.values,
        "EAD": datos["saldo_actual"].values,
    })
    r["EL"] = r["PD"] * r["LGD"] * r["EAD"]
    return r


def perdida_realizada(datos: pd.DataFrame) -> pd.Series:
    """Pérdida efectivamente observada: EAD x LGD observada, solo si hubo incumplimiento."""
    return (datos[cfg.OBJETIVO] * datos["saldo_actual"] * datos["lgd_observada"].fillna(0)).reset_index(drop=True)


def resumen_por(el: pd.DataFrame, realizada: pd.Series, por: str) -> pd.DataFrame:
    """EL esperada contra pérdida realizada, por segmento."""
    df = el.assign(perdida_real=realizada.values)
    t = df.groupby(por).agg(
        creditos=("EL", "size"), exposicion=("EAD", "sum"),
        PD_media=("PD", "mean"), LGD_media=("LGD", "mean"),
        EL=("EL", "sum"), perdida_real=("perdida_real", "sum"))
    t["EL_pct_exposicion"] = t["EL"] / t["exposicion"]
    t["real_pct_exposicion"] = t["perdida_real"] / t["exposicion"]
    return t.reset_index()


# ---------------------------------------------------------------------------
# IFRS 9: pérdida crediticia esperada a 12 meses y a toda la vida
# ---------------------------------------------------------------------------
def asignar_etapas(datos: pd.DataFrame, pd_pred) -> np.ndarray:
    """Clasificación simplificada: Etapa 2 si hay aumento significativo de
    riesgo (PD alta o muchos atrasos recientes); Etapa 1 en otro caso.
    La Etapa 3 (crédito ya deteriorado) no aplica: todos los créditos de la
    cartera están vigentes a la fecha de observación."""
    sicr = (np.asarray(pd_pred) >= cfg.UMBRAL_PD_ETAPA2) | (datos["atrasos_12m"].values >= cfg.UMBRAL_ATRASOS_ETAPA2)
    return np.where(sicr, 2, 1)


def ecl_por_horizonte(datos: pd.DataFrame, pd_pred, lgd: pd.Series, meses_max: int | None) -> np.ndarray:
    """ECL = suma sobre los meses t de  PD_marginal(t) x LGD x EAD(t) x factor de descuento.

    * Riesgo constante por mes: h = 1 - (1 - PD12)^(1/12).
    * PD marginal del mes t = S(t-1) x h, con S(t-1) = (1 - h)^(t-1).
    * EAD(t) = saldo insoluto proyectado al inicio del mes t (amortización francesa).
    * Descuento con la tasa efectiva del propio crédito.
    * meses_max = 12 -> ECL a 12 meses; None -> ECL a toda la vida del crédito.
    """
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-9, 1 - 1e-9)
    h = 1 - (1 - p) ** (1 / 12)
    i = datos["tasa_anual"].values / 12
    saldo = datos["saldo_actual"].values
    cuota = datos["cuota_mensual"].values
    restantes = (datos["plazo_meses"] - datos["meses_transcurridos"]).values
    horizonte = restantes if meses_max is None else np.minimum(restantes, meses_max)
    lgd_v = lgd.values

    ecl = np.zeros(len(datos))
    for t in range(1, int(horizonte.max()) + 1):
        activo = t <= horizonte
        ead_t = np.maximum(saldo * (1 + i) ** (t - 1) - cuota * ((1 + i) ** (t - 1) - 1) / i, 0)
        marginal = (1 - h) ** (t - 1) * h
        ecl += np.where(activo, marginal * lgd_v * ead_t / (1 + i) ** t, 0.0)
    return ecl


def provision_ifrs9(datos: pd.DataFrame, pd_pred, lgd: pd.Series) -> pd.DataFrame:
    """Reserva por crédito: ECL a 12 meses (Etapa 1) o ECL de por vida (Etapa 2)."""
    etapa = asignar_etapas(datos, pd_pred)
    e12 = ecl_por_horizonte(datos, pd_pred, lgd, 12)
    evida = ecl_por_horizonte(datos, pd_pred, lgd, None)
    return pd.DataFrame({
        "id_credito": datos["id_credito"].values,
        "etapa": etapa,
        "EAD": datos["saldo_actual"].values,
        "ECL_12m": e12,
        "ECL_vida": evida,
        "provision": np.where(etapa == 1, e12, evida),
    })
