"""Generador de la cartera sintética de créditos (proceso generador explícito).

Los datos de crédito reales son confidenciales, así que se simula una cartera
de consumo de una institución financiera mexicana con un proceso generador
conocido: así se sabe qué relaciones existen y se puede verificar que el
modelo las recupera. Todo es reproducible con la semilla de config.py.

Estructura de la simulación:
  1. Perfil del cliente (edad, ingreso, antigüedad, vivienda, score de buró).
  2. Producto y condiciones del crédito (monto, plazo, tasa, garantía).
  3. Saldo vigente a la fecha de observación (tabla de amortización francesa).
  4. Incumplimiento a 12 meses: Bernoulli con logit lineal en los factores
     de riesgo más un término no observable, calibrado a una tasa de ~8 %.
  5. Para los incumplidos, severidad de la pérdida (LGD) con distribución Beta
     cuya media depende del tipo de garantía.
"""

import numpy as np
import pandas as pd

# Parámetros por producto: (probabilidad, múltiplo del ingreso mensual para
# el monto, plazos posibles en meses, tasa anual base, efecto en el logit)
PRODUCTOS = {
    "Personal":    (0.45, (1, 5),   [12, 24, 36, 48],  0.32,  0.00),
    "Auto":        (0.30, (6, 14),  [36, 48, 60],      0.16, -0.25),
    "Hipotecario": (0.15, (20, 50), [120, 180, 240],   0.105, -0.55),
    "Educativo":   (0.10, (2, 8),   [24, 36, 48],      0.12,  0.30),
}

# LGD media por tipo de garantía (la severidad real se extrae de una Beta)
LGD_MEDIA = {"Hipotecaria": 0.20, "Prendaria": 0.42, "Aval": 0.55, "Sin garantía": 0.70}
CONCENTRACION_BETA = 8.0


def _saldo_insoluto(monto, tasa_anual, plazo, k):
    """Saldo tras k pagos en un crédito de pagos fijos (amortización francesa)."""
    i = tasa_anual / 12
    cuota = monto * i / (1 - (1 + i) ** (-plazo))
    saldo = monto * (1 + i) ** k - cuota * ((1 + i) ** k - 1) / i
    return np.maximum(saldo, 0), cuota


def _sigmoide(z):
    return 1 / (1 + np.exp(-z))


def generar_cartera(n: int, semilla: int, tasa_objetivo: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    # 1. Perfil del cliente
    edad = np.clip(rng.normal(40, 11, n), 21, 70).round().astype(int)
    ingreso = np.clip(rng.lognormal(np.log(16000), 0.55, n), 5000, 180000).round(-2)
    antiguedad = np.minimum(edad - 20, rng.exponential(6, n)).round(1)
    vivienda = rng.choice(["Propia", "Rentada", "Familiar"], n, p=[0.45, 0.40, 0.15])
    score_buro = np.clip(
        rng.normal(675, 70, n) + 8 * np.log(ingreso / 16000) + 0.6 * np.minimum(antiguedad, 15),
        400, 850,
    ).round().astype(int)

    # 2. Producto y condiciones
    nombres = list(PRODUCTOS)
    producto = rng.choice(nombres, n, p=[PRODUCTOS[p][0] for p in nombres])
    monto = np.zeros(n)
    plazo = np.zeros(n, dtype=int)
    tasa_base = np.zeros(n)
    efecto_prod = np.zeros(n)
    for p in nombres:
        m = producto == p
        _, (lo, hi), plazos, tb, ef = PRODUCTOS[p]
        monto[m] = ingreso[m] * rng.uniform(lo, hi, m.sum())
        plazo[m] = rng.choice(plazos, m.sum())
        tasa_base[m] = tb
        efecto_prod[m] = ef
    monto = monto.round(-2)
    # Las personas con peor score pagan más tasa
    tasa = np.clip(tasa_base + (680 - score_buro) / 680 * 0.10 + rng.normal(0, 0.01, n), 0.06, 0.60).round(4)

    garantia = np.empty(n, dtype=object)
    garantia[producto == "Hipotecario"] = "Hipotecaria"
    garantia[producto == "Auto"] = "Prendaria"
    garantia[producto == "Educativo"] = "Aval"
    pers = producto == "Personal"
    garantia[pers] = rng.choice(["Sin garantía", "Aval"], pers.sum(), p=[0.70, 0.30])

    # 3. Saldo a la fecha de observación
    transcurridos = np.array([rng.integers(1, pl) for pl in plazo])
    saldo, cuota = _saldo_insoluto(monto, tasa, plazo, transcurridos)
    otras_deudas = ingreso * rng.uniform(0, 0.15, n)
    dti = ((cuota + otras_deudas) / ingreso).round(4)

    # Comportamiento de pago
    lam = np.clip(0.35 + 1.4 * (700 - score_buro) / 200, 0.05, 4)
    atrasos = np.minimum(rng.poisson(lam), 8)
    utilizacion = rng.beta(2, 3, n).round(3)

    # 4. Incumplimiento a 12 meses (logit con término no observable)
    z = (
        -1.00 * (score_buro - 675) / 70
        + 0.45 * atrasos
        + 2.20 * (dti - 0.30)
        + 0.90 * (utilizacion - 0.40)
        - 0.30 * np.minimum(antiguedad, 10) / 5
        - 0.35 * np.log(ingreso / 16000)
        + np.where(vivienda == "Rentada", 0.30, np.where(vivienda == "Familiar", 0.15, 0.0))
        + np.where(edad < 25, 0.35, 0.0)
        + efecto_prod
        + rng.normal(0, 0.5, n)
    )
    # Se busca el intercepto que deja la tasa media de incumplimiento en el objetivo
    lo, hi = -15.0, 5.0
    for _ in range(60):
        b0 = (lo + hi) / 2
        if _sigmoide(z + b0).mean() > tasa_objetivo:
            hi = b0
        else:
            lo = b0
    incumple = (rng.uniform(size=n) < _sigmoide(z + b0)).astype(int)

    # 5. Severidad para los incumplidos: LGD ~ Beta(media por garantía)
    lgd = np.full(n, np.nan)
    for g, media in LGD_MEDIA.items():
        m = (garantia == g) & (incumple == 1)
        lgd[m] = rng.beta(media * CONCENTRACION_BETA, (1 - media) * CONCENTRACION_BETA, m.sum())
    recuperacion = np.where(incumple == 1, saldo * (1 - lgd), np.nan)

    return pd.DataFrame({
        "id_credito": np.arange(1, n + 1),
        "edad": edad,
        "ingreso_mensual": ingreso,
        "antiguedad_laboral": antiguedad,
        "tipo_vivienda": vivienda,
        "producto": producto,
        "tipo_garantia": garantia,
        "monto_original": monto,
        "plazo_meses": plazo,
        "tasa_anual": tasa,
        "meses_transcurridos": transcurridos,
        "saldo_actual": saldo.round(2),
        "cuota_mensual": cuota.round(2),
        "relacion_deuda_ingreso": dti,
        "score_buro": score_buro,
        "atrasos_12m": atrasos,
        "utilizacion_credito": utilizacion,
        "incumplimiento": incumple,
        "recuperacion": np.round(recuperacion, 2),
        "lgd_observada": np.round(lgd, 4),
    })
