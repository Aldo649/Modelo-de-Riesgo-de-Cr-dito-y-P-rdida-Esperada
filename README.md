# Modelo de Riesgo de Crédito y Pérdida Esperada (Scoring Crediticio)

Sistema que, para cada crédito vigente de una cartera de consumo, **predice la probabilidad de que el cliente deje de pagar en los próximos 12 meses** (*PD*, probabilidad de incumplimiento) y **estima la pérdida financiera esperada** de la institución con la fórmula regulatoria de Basilea:

$$EL = PD \times LGD \times EAD$$

donde *LGD* es la proporción de la deuda que no se recupera si el cliente incumple y *EAD* es la exposición al momento del incumplimiento. Además convierte la PD en un **puntaje (scorecard)** y calcula una **provisión por etapas bajo IFRS 9**.

El fundamento teórico completo (justificación, matemáticas y metodología) está en [`docs/documento_teorico.pdf`](docs/documento_teorico.pdf) (fuente: [`docs/documento_teorico.md`](docs/documento_teorico.md)).

## Objetivo

Construir y evaluar, con herramientas de ciencia de datos (`pandas`, `scikit-learn`, `seaborn`), un modelo de riesgo de crédito que (1) estime la PD con **regresión logística** y con **árbol de decisión** y los compare, (2) estime la LGD por tipo de garantía y la EAD con el saldo insoluto, (3) calcule la pérdida esperada de la cartera y la contraste con la pérdida realmente observada (*backtesting*), y (4) traduzca los resultados a un scorecard y a una provisión IFRS 9.

## Contenido del repositorio

```
riesgo-credito-perdida-esperada/
├── README.md                       ← este archivo
├── main.py                         ← archivo ejecutable: corre todo el análisis
├── requirements.txt                ← librerías y versiones
├── data/
│   ├── creditos.csv                ← cartera de 8,000 créditos (fuente de datos)
│   └── LEEME.md                    ← diccionario de datos
├── docs/
│   ├── documento_teorico.md        ← documento teórico (fuente)
│   └── documento_teorico.pdf       ← documento teórico (PDF)
├── src/riesgo_credito/
│   ├── config.py                   ← parámetros: semilla, variables, escala del scorecard
│   ├── datos_sinteticos.py         ← proceso que genera la cartera
│   ├── preparacion.py              ← carga, partición, preprocesamiento, WoE / IV
│   ├── modelos.py                  ← regresión logística, árbol, coeficientes, VIF
│   ├── metricas.py                 ← AUC, Gini, KS, Brier, calibración, matriz de confusión
│   ├── scorecard.py                ← PD ↔ puntaje, bandas, puntos por variable
│   ├── perdida_esperada.py         ← LGD, EAD, EL, etapas y ECL de IFRS 9
│   ├── graficas.py                 ← figuras con seaborn
│   └── reporte.py                  ← reporte en Markdown
├── tests/test_riesgo.py            ← 19 pruebas automáticas
└── salida/                         ← se genera al ejecutar
    ├── reporte_resultados.md       ← todas las tablas de resultados
    ├── perdida_esperada_prueba.csv ← PD, LGD, EAD, EL, etapa y provisión por crédito
    └── figuras/                    ← 11 gráficas
```

## Requisitos del entorno

| Componente | Versión mínima | Para qué se usa |
|---|---|---|
| Python | 3.10 | Lenguaje (probado con 3.12) |
| pandas | 2.0 | Manejo de datos |
| numpy | 1.24 | Cálculo numérico |
| scikit-learn | 1.3 | Regresión logística, árbol, validación cruzada, métricas |
| statsmodels | 0.14 | Errores estándar, valores p y VIF de la regresión logística |
| seaborn | 0.12 | Gráficas estadísticas |
| matplotlib | 3.7 | Base de las gráficas |
| scipy | 1.10 | Dependencia de scikit-learn y statsmodels |
| Internet | — | Solo para instalar las librerías; el análisis corre sin conexión |

## Instrucciones de ejecución paso a paso

**1. Verificar Python.**

```bash
python --version
```

Debe mostrar 3.10 o mayor (en macOS/Linux puede ser `python3`). Si no lo tiene, descárguelo de <https://www.python.org/downloads/> y, en Windows, marque **"Add Python to PATH"** al instalar.

**2. Descargar el repositorio.**

```bash
git clone https://github.com/<su-usuario>/riesgo-credito-perdida-esperada.git
cd riesgo-credito-perdida-esperada
```

**3. Crear y activar un entorno virtual** (recomendado):

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

**4. Instalar las librerías.**

```bash
pip install -r requirements.txt
```

**5. Ejecutar el análisis.**

```bash
python main.py
```

Tarda unos segundos. Imprime en la terminal el desempeño de ambos modelos y la pérdida esperada contra la realizada, y escribe `salida/reporte_resultados.md`, `salida/perdida_esperada_prueba.csv` y las figuras en `salida/figuras/`. Con la semilla 2026, los resultados son los mismos en cada ejecución.

Opciones:

```bash
python main.py --modelo arbol         # usa el árbol de decisión para la pérdida esperada
python main.py --regenerar-datos      # vuelve a simular data/creditos.csv
python main.py --csv mi_cartera.csv   # analiza otra cartera (mismas columnas que data/LEEME.md)
```

**6. Verificar con las pruebas automáticas.**

```bash
python -m unittest discover -s tests -v
```

Deben pasar las 19 pruebas (`OK`).

**7. (Opcional) Regenerar el PDF del documento teórico.**

```bash
cd docs
pandoc documento_teorico.md -o documento_teorico.pdf --pdf-engine=xelatex
```

## Resultados principales (semilla 2026)

| Concepto | Valor |
|---|---|
| Tasa de incumplimiento a 12 meses | 8.1 % |
| AUC / Gini / KS de la regresión logística (prueba) | 0.783 / 0.565 / 0.448 |
| AUC / Gini / KS del árbol de decisión (prueba) | 0.741 / 0.481 / 0.362 |
| Pérdida esperada de la cartera de prueba | 2.82 % de la exposición |
| Pérdida realizada | 3.01 % de la exposición |

El detalle está en `salida/reporte_resultados.md` y en la sección 7 del documento teórico.

## Sobre los datos

La cartera es **sintética**: los datos reales de crédito son confidenciales. Se simula con un proceso generador explícito (`datos_sinteticos.py`) que incluye relaciones realistas (a menor score de buró y más atrasos, mayor riesgo; los créditos hipotecarios tienen LGD baja y los personales sin garantía, alta). Esto permite verificar que los modelos recuperan las relaciones verdaderas, pero significa que **las cifras no describen a ninguna institución real**. El mismo código funciona con una cartera real si se respeta el formato de `data/LEEME.md`.

## Solución de problemas

| Mensaje | Solución |
|---|---|
| `ModuleNotFoundError: No module named 'sklearn'` (o `seaborn`, `statsmodels`) | Active el entorno virtual y repita el paso 4. |
| `'python' no se reconoce como un comando` | Reinstale Python con *Add Python to PATH* o use `py main.py`. |
| `Faltan columnas en el CSV` | Su archivo no sigue el diccionario de `data/LEEME.md`. |
| Resultados ligeramente distintos a los del README | Versiones distintas de scikit-learn pueden cambiar detalles del árbol; la regresión logística no cambia. |

## Aviso

Proyecto académico. No constituye una metodología aprobada para constituir reservas ni calcular capital regulatorio.
