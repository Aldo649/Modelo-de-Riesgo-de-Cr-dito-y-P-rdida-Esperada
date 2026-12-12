"""Modelos de probabilidad de incumplimiento (PD): regresión logística y
árbol de decisión."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config as cfg
from .preparacion import crear_preprocesador, nombres_variables


def entrenar_logistica(entrena: pd.DataFrame) -> Pipeline:
    """Regresión logística sin penalización apreciable (C muy grande), para que
    los coeficientes sean los de máxima verosimilitud y se puedan interpretar."""
    modelo = Pipeline([
        ("prep", crear_preprocesador()),
        ("clf", LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")),
    ])
    modelo.fit(entrena[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS], entrena[cfg.OBJETIVO])
    return modelo


def tabla_coeficientes(modelo: Pipeline, entrena: pd.DataFrame) -> pd.DataFrame:
    """Coeficientes con errores estándar, valores z, valores p y razones de
    momios (odds ratio) usando statsmodels sobre las mismas variables.

    sklearn no entrega inferencia estadística; statsmodels ajusta el mismo
    modelo por máxima verosimilitud y sí la calcula.
    """
    prep = modelo.named_steps["prep"]
    X = pd.DataFrame(prep.transform(entrena[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS]),
                     columns=nombres_variables(prep))
    ajuste = sm.Logit(entrena[cfg.OBJETIVO].values, sm.add_constant(X)).fit(disp=0)
    ic = ajuste.conf_int()
    tabla = pd.DataFrame({
        "variable": ajuste.params.index,
        "coeficiente": ajuste.params.values,
        "error_estandar": ajuste.bse.values,
        "z": ajuste.tvalues.values,
        "valor_p": ajuste.pvalues.values,
        "odds_ratio": np.exp(ajuste.params.values),
        "or_ic95_inf": np.exp(ic[0].values),
        "or_ic95_sup": np.exp(ic[1].values),
    })
    return tabla.assign(variable=tabla["variable"].str.replace(r"^(num|cat)__", "", regex=True))


def entrenar_arbol(entrena: pd.DataFrame) -> tuple[Pipeline, dict, float]:
    """Árbol de decisión con hiperparámetros elegidos por validación cruzada
    estratificada de 5 pliegues, maximizando el área bajo la curva ROC."""
    base = Pipeline([
        ("prep", crear_preprocesador()),
        ("clf", DecisionTreeClassifier(random_state=cfg.SEMILLA)),
    ])
    rejilla = {
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_samples_leaf": [50, 100, 200],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.SEMILLA)
    busqueda = GridSearchCV(base, rejilla, scoring="roc_auc", cv=cv, n_jobs=1)
    busqueda.fit(entrena[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS], entrena[cfg.OBJETIVO])
    return busqueda.best_estimator_, busqueda.best_params_, float(busqueda.best_score_)


def predecir_pd(modelo: Pipeline, datos: pd.DataFrame) -> np.ndarray:
    """Probabilidad de incumplimiento a 12 meses de cada crédito."""
    return modelo.predict_proba(datos[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS])[:, 1]


def tabla_vif(modelo: Pipeline, entrena: pd.DataFrame) -> pd.DataFrame:
    """Factor de inflación de la varianza: VIF_j = 1 / (1 - R_j^2), donde R_j^2 es el
    coeficiente de determinación de regresar la variable j contra las demás.
    VIF > 5 sugiere colinealidad moderada y VIF > 10 colinealidad severa."""
    prep = modelo.named_steps["prep"]
    X = prep.transform(entrena[cfg.VARS_NUMERICAS + cfg.VARS_CATEGORICAS])
    X = np.column_stack([np.ones(len(X)), X])
    nombres = nombres_variables(prep)
    vif = [variance_inflation_factor(X, j + 1) for j in range(len(nombres))]
    t = pd.DataFrame({"variable": [n.replace("num__", "").replace("cat__", "") for n in nombres],
                      "VIF": vif})
    return t.sort_values("VIF", ascending=False).reset_index(drop=True)
