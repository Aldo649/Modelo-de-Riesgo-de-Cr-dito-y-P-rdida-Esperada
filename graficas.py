"""Gráficas del proyecto (seaborn + matplotlib). Se guardan en salida/figuras/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.tree import plot_tree

from . import config as cfg

sns.set_theme(style="whitegrid", context="notebook")
AZUL, ROJO, VERDE = "#2c6fbb", "#c0392b", "#27ae60"


def _guardar(nombre: str, carpeta: Path):
    plt.tight_layout()
    plt.savefig(carpeta / nombre, dpi=130)
    plt.close()


def exploracion(datos: pd.DataFrame, carpeta: Path):
    """Incumplimiento por producto y por tramo de score de buró."""
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    por_prod = datos.groupby("producto")[cfg.OBJETIVO].mean().sort_values() * 100
    sns.barplot(x=por_prod.values, y=por_prod.index, color=AZUL, ax=ejes[0])
    ejes[0].set_xlabel("Tasa de incumplimiento (%)")
    ejes[0].set_ylabel("")
    ejes[0].set_title("Incumplimiento por producto")
    tramos = pd.cut(datos["score_buro"], [0, 560, 620, 680, 740, 900])
    por_score = datos.groupby(tramos, observed=True)[cfg.OBJETIVO].mean() * 100
    sns.barplot(x=por_score.index.astype(str), y=por_score.values, color=ROJO, ax=ejes[1])
    ejes[1].set_xlabel("Score de buró")
    ejes[1].set_ylabel("Tasa de incumplimiento (%)")
    ejes[1].set_title("Incumplimiento por tramo de score de buró")
    _guardar("01_exploracion.png", carpeta)


def correlaciones(datos: pd.DataFrame, carpeta: Path):
    cols = cfg.VARS_NUMERICAS + [cfg.OBJETIVO]
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(datos[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot_kws={"size": 8})
    plt.title("Matriz de correlación")
    _guardar("02_correlaciones.png", carpeta)


def curvas_roc(y, predicciones: dict, carpeta: Path):
    plt.figure(figsize=(5.5, 5))
    for (nombre, p), color in zip(predicciones.items(), [AZUL, VERDE]):
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, label=nombre, color=color, linewidth=2)
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    plt.xlabel("Tasa de falsos positivos (1 - especificidad)")
    plt.ylabel("Sensibilidad")
    plt.title("Curvas ROC (conjunto de prueba)")
    plt.legend()
    _guardar("03_curvas_roc.png", carpeta)


def distribucion_pd(y, pd_pred, carpeta: Path):
    df = pd.DataFrame({"PD": pd_pred, "Clase": np.where(np.asarray(y) == 1, "Incumplió", "Pagó")})
    plt.figure(figsize=(7, 4))
    sns.kdeplot(data=df, x="PD", hue="Clase", fill=True, common_norm=False,
                palette={"Pagó": VERDE, "Incumplió": ROJO}, clip=(0, 1))
    plt.title("Distribución de la PD según el resultado real")
    plt.xlabel("Probabilidad de incumplimiento estimada")
    _guardar("04_distribucion_pd.png", carpeta)


def calibracion(tabla: pd.DataFrame, carpeta: Path):
    plt.figure(figsize=(5.5, 5))
    m = max(tabla["pd_media"].max(), tabla["tasa_observada"].max()) * 1.05
    plt.plot([0, m], [0, m], "--", color="gray", label="Calibración perfecta")
    plt.plot(tabla["pd_media"], tabla["tasa_observada"], "o-", color=AZUL, label="Deciles de riesgo")
    plt.xlabel("PD media predicha")
    plt.ylabel("Tasa de incumplimiento observada")
    plt.title("Calibración (conjunto de prueba)")
    plt.legend()
    _guardar("05_calibracion.png", carpeta)


def razones_momios(coef: pd.DataFrame, carpeta: Path):
    t = coef[coef["variable"] != "const"].sort_values("odds_ratio")
    plt.figure(figsize=(7, 6))
    y = np.arange(len(t))
    plt.hlines(y, t["or_ic95_inf"], t["or_ic95_sup"], color="gray")
    colores = [ROJO if p < 0.05 else "lightgray" for p in t["valor_p"]]
    plt.scatter(t["odds_ratio"], y, c=colores, zorder=3, edgecolor="black")
    plt.axvline(1, color="black", linestyle="--", linewidth=0.8)
    plt.yticks(y, t["variable"])
    plt.xscale("log")
    plt.xticks([0.2, 0.3, 0.5, 1, 2, 3], ["0.2", "0.3", "0.5", "1", "2", "3"])
    plt.minorticks_off()
    plt.xlabel("Razón de momios (escala log); rojo = significativa al 5 %")
    plt.title("Regresión logística: efecto de cada variable en el riesgo")
    _guardar("06_razones_momios.png", carpeta)


def dibujar_arbol(modelo_arbol, nombres, carpeta: Path):
    arbol = modelo_arbol.named_steps["clf"]
    plt.figure(figsize=(22, 9))
    plot_tree(arbol, feature_names=[n.replace("num__", "").replace("cat__", "") for n in nombres],
              class_names=["Paga", "Incumple"], filled=True, rounded=True, max_depth=3,
              fontsize=10, proportion=True, impurity=False)
    plt.title("Árbol de decisión (primeros 3 niveles)")
    _guardar("07_arbol_decision.png", carpeta)


def distribucion_score(score, y, carpeta: Path):
    df = pd.DataFrame({"Puntaje": score, "Clase": np.where(np.asarray(y) == 1, "Incumplió", "Pagó")})
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Puntaje", hue="Clase", bins=40, stat="density", common_norm=False,
                 palette={"Pagó": VERDE, "Incumplió": ROJO}, alpha=0.55)
    plt.title("Distribución del puntaje del scorecard")
    _guardar("08_distribucion_score.png", carpeta)


def el_vs_real(tabla: pd.DataFrame, columna: str, nombre: str, carpeta: Path, titulo: str):
    t = tabla.melt(id_vars=columna, value_vars=["EL", "perdida_real"],
                   var_name="Concepto", value_name="Monto")
    t["Concepto"] = t["Concepto"].map({"EL": "Pérdida esperada", "perdida_real": "Pérdida realizada"})
    t["Monto"] = t["Monto"] / 1e6
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=t, x=columna, y="Monto", hue="Concepto", palette=[AZUL, ROJO])
    plt.ylabel("Millones de pesos")
    plt.xlabel("")
    plt.title(titulo)
    plt.xticks(rotation=15)
    _guardar(nombre, carpeta)


def lgd_garantia(tabla: pd.DataFrame, real: pd.Series, carpeta: Path):
    t = tabla.set_index("tipo_garantia")["lgd"].to_frame("Estimada (entrenamiento)")
    t["Observada (prueba)"] = real
    t = t.reset_index().melt(id_vars="tipo_garantia", var_name="Fuente", value_name="LGD")
    plt.figure(figsize=(7, 4))
    sns.barplot(data=t, x="tipo_garantia", y="LGD", hue="Fuente", palette=[AZUL, VERDE])
    plt.xlabel("")
    plt.title("LGD por tipo de garantía")
    _guardar("11_lgd_garantia.png", carpeta)
