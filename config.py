"""Parámetros centrales del proyecto."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "data"
CARPETA_SALIDA = RAIZ / "salida"
CARPETA_FIGURAS = CARPETA_SALIDA / "figuras"
ARCHIVO_DATOS = CARPETA_DATOS / "creditos.csv"

# Semilla global: garantiza que datos, particiones y modelos sean reproducibles
SEMILLA = 2026

# Número de créditos de la cartera sintética
N_CREDITOS = 8000

# Fracción de la cartera reservada para evaluar (prueba)
TAMANO_PRUEBA = 0.30

# Variable objetivo: 1 = el cliente incumple en los siguientes 12 meses
OBJETIVO = "incumplimiento"

# Variables explicativas. La tasa de interés NO se incluye: es una variable de
# precio que la propia institución fija según el riesgo del cliente (circular)
# y además es casi colineal con el producto (VIF = 87 al incluirla).
VARS_NUMERICAS = [
    "edad", "ingreso_mensual", "antiguedad_laboral", "plazo_meses",
    "relacion_deuda_ingreso", "score_buro", "atrasos_12m", "utilizacion_credito",
]
VARS_CATEGORICAS = ["tipo_vivienda", "producto"]

# Escala del scorecard (convención de la industria)
SCORE_BASE = 600      # puntaje que corresponde a las probabilidades base
ODDS_BASE = 50        # momios bueno:malo en el puntaje base (50 a 1)
PDO = 20              # puntos que duplican los momios (points to double the odds)

# Etapas IFRS 9 (simplificación): umbral de aumento significativo de riesgo
UMBRAL_PD_ETAPA2 = 0.20
UMBRAL_ATRASOS_ETAPA2 = 3
