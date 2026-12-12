"""Carga de datos, partición entrenamiento/prueba y preprocesamiento."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as cfg
from .datos_sinteticos import generar_cartera


def obtener_datos(ruta: Path | None = None, regenerar: bool = False) -> pd.DataFrame:
    """Lee data/creditos.csv; si no existe (o se pide), lo genera y lo guarda."""
    ruta = ruta or cfg.ARCHIVO_DATOS
    if regenerar or not ruta.exists():
        print(f"Generando cartera sintética de {cfg.N_CREDITOS:,} créditos...")
        datos = generar_cartera(cfg.N_CREDITOS, cfg.SEMILLA)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        datos.to_csv(ruta, index=False)
        print(f"Datos guardados en: {ruta}")
    else:
        datos = pd.read_csv(ruta)
        print(f"Datos leídos de: {ruta}")
    return datos


def validar_datos(datos: pd.DataFrame) -> None:
    """Revisa que el archivo tenga las columnas y rangos mínimos esperados."""
    requeridas = (cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS +
                  [cfg.OBJETIVO, "saldo_actual", "tipo_garantia", "lgd_observada", "plazo_meses",
                   "meses_transcurridos", "tasa_anual", "cuota_mensual", "recuperacion", "id_credito"])
    faltantes = [c for c in requeridas if c not in datos.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV: {faltantes}")
    if not set(datos[cfg.OBJETIVO].unique()) <= {0, 1}:
        raise ValueError("La variable objetivo debe contener solo 0 y 1.")
    if datos[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS].isna().any().any():
        raise ValueError("Hay valores faltantes en las variables explicativas.")


def particionar(datos: pd.DataFrame):
    """Partición estratificada: conserva la tasa de incumplimiento en ambos conjuntos."""
    return train_test_split(
        datos, test_size=cfg.TAMANO_PRUEBA, random_state=cfg.SEMILLA,
        stratify=datos[cfg.OBJETIVO],
    )


def crear_preprocesador() -> ColumnTransformer:
    """Estandariza las numéricas y codifica las categóricas con variables
    indicadoras (se omite una categoría por variable para evitar colinealidad)."""
    return ColumnTransformer([
        ("num", StandardScaler(), cfg.VARS_NUMERICAS),
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
         cfg.VARS_CATEGORICAS),
    ])


def nombres_variables(preprocesador: ColumnTransformer) -> list[str]:
    return list(preprocesador.get_feature_names_out())


# ---------------------------------------------------------------------------
# Valor de información (IV) y evidencia de peso (WoE)
# ---------------------------------------------------------------------------
def valor_informacion(datos: pd.DataFrame, variable: str, bins: int = 10) -> float:
    """IV = sum( (%buenos - %malos) * WoE ),  WoE = ln(%buenos / %malos).

    Reglas de lectura habituales: < 0.02 sin poder, 0.02-0.1 débil,
    0.1-0.3 medio, 0.3-0.5 fuerte, > 0.5 sospechosamente alto.
    """
    x = datos[variable]
    if x.dtype.kind in "if" and x.nunique() > 10:
        grupos = pd.qcut(x, q=bins, duplicates="drop")
    else:
        grupos = x
    tabla = datos.groupby(grupos, observed=True)[cfg.OBJETIVO].agg(malos="sum", total="count")
    tabla["buenos"] = tabla["total"] - tabla["malos"]
    # Se suma 0.5 a cada celda (suavizado) para evitar log(0) y divisiones entre 0
    pct_malos = (tabla["malos"] + 0.5) / (tabla["malos"].sum() + 0.5 * len(tabla))
    pct_buenos = (tabla["buenos"] + 0.5) / (tabla["buenos"].sum() + 0.5 * len(tabla))
    woe = np.log(pct_buenos / pct_malos)
    return float(((pct_buenos - pct_malos) * woe).sum())


def tabla_iv(datos: pd.DataFrame) -> pd.DataFrame:
    filas = [(v, valor_informacion(datos, v)) for v in cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS]
    iv = pd.DataFrame(filas, columns=["variable", "IV"]).sort_values("IV", ascending=False)
    iv["poder_predictivo"] = pd.cut(
        iv["IV"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
        labels=["Sin poder", "Débil", "Medio", "Fuerte", "Muy alto"])
    return iv.reset_index(drop=True)
