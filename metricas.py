"""Métricas de discriminación y calibración de un modelo de PD."""

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, confusion_matrix, log_loss, roc_auc_score,
                             roc_curve)


def ks_estadistico(y, pd_pred) -> float:
    """KS = máxima separación entre las distribuciones acumuladas de malos y buenos
    = max(TPR - FPR). Entre 0 y 1; en banca, > 0.30 se considera aceptable."""
    fpr, tpr, _ = roc_curve(y, pd_pred)
    return float(np.max(tpr - fpr))


def resumen_metricas(y, pd_pred) -> dict:
    auc = roc_auc_score(y, pd_pred)
    return {
        "AUC": float(auc),
        "Gini": float(2 * auc - 1),
        "KS": ks_estadistico(y, pd_pred),
        "Brier": float(brier_score_loss(y, pd_pred)),
        "Log-loss": float(log_loss(y, pd_pred)),
        "PD media predicha": float(np.mean(pd_pred)),
        "Tasa observada": float(np.mean(y)),
    }


def umbral_optimo(y, pd_pred) -> float:
    """Punto de corte que maximiza el índice J de Youden (TPR - FPR)."""
    fpr, tpr, umbrales = roc_curve(y, pd_pred)
    return float(umbrales[np.argmax(tpr - fpr)])


def matriz_confusion(y, pd_pred, umbral: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, (pd_pred >= umbral).astype(int)).ravel()
    return {
        "umbral": umbral, "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn),
        "sensibilidad": tp / (tp + fn), "especificidad": tn / (tn + fp),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "exactitud": (tp + tn) / (tp + tn + fp + fn),
    }


def tabla_calibracion(y, pd_pred, grupos: int = 10) -> pd.DataFrame:
    """Compara la PD media predicha con la tasa de incumplimiento observada por decil de riesgo."""
    df = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_pred)})
    df["decil"] = pd.qcut(df["pd"].rank(method="first"), grupos, labels=range(1, grupos + 1)).astype(int)
    t = df.groupby("decil", observed=True).agg(
        creditos=("y", "size"), pd_media=("pd", "mean"), tasa_observada=("y", "mean"),
        incumplimientos=("y", "sum"))
    return t.reset_index()
