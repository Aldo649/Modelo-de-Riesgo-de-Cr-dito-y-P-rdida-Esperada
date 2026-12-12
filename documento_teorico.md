---
title: "Modelo de riesgo de crédito y pérdida esperada (scoring crediticio)"
subtitle: "Documento teórico: justificación, objetivos, fundamento actuarial y metodología"
author: "Nombre del estudiante"
date: "Diciembre de 2026"
lang: es
geometry: margin=2.5cm
fontsize: 11pt
mainfont: DejaVu Serif
monofont: DejaVu Sans Mono
linestretch: 1.2
toc: true
numbersections: true
colorlinks: true
header-includes:
  - \usepackage{amsmath}
  - \usepackage{amssymb}
---

\newpage

# Resumen

Se desarrolla un modelo de riesgo de crédito para una cartera de consumo que estima, para cada crédito vigente, la probabilidad de incumplimiento a 12 meses ($PD$) mediante regresión logística y árboles de decisión, estima la severidad de la pérdida ($LGD$) por tipo de garantía, toma como exposición ($EAD$) el saldo insoluto y calcula la pérdida esperada $EL = PD \times LGD \times EAD$ conforme al marco de Basilea. Los resultados se contrastan con la pérdida efectivamente observada (*backtesting*), la PD se traduce a un puntaje (*scorecard*) y se calcula una provisión por etapas bajo IFRS 9. Con una cartera sintética de 8,000 créditos y una tasa de incumplimiento de 8.1 %, la regresión logística alcanzó un AUC de 0.783 y un KS de 0.448 en el conjunto de prueba, superando al árbol de decisión (AUC 0.741); la pérdida esperada resultó de 2.82 % de la exposición frente a 3.01 % realizado. El documento justifica el problema, formula los objetivos, desarrolla los fundamentos estadísticos y actuariales de cada componente, describe la metodología paso a paso, presenta los resultados y discute las limitaciones.

**Palabras clave:** riesgo de crédito, probabilidad de incumplimiento, pérdida esperada, regresión logística, scorecard, Basilea, IFRS 9.

# Introducción y contexto

Toda institución que presta dinero asume el riesgo de que parte de los deudores no pague. Ese riesgo no puede eliminarse, pero sí medirse, y la medición determina tres decisiones centrales: a quién se le otorga crédito y a qué tasa, cuánto dinero se reserva para absorber las pérdidas previsibles (provisiones) y cuánto capital se mantiene para las imprevisibles.

El marco internacional de Basilea descompone la pérdida esperada de una exposición en tres factores: la probabilidad de incumplimiento (*Probability of Default*, PD), la pérdida dado el incumplimiento (*Loss Given Default*, LGD) y la exposición al incumplimiento (*Exposure at Default*, EAD). La normativa contable IFRS 9, que en México tiene su equivalente en la NIF C-16 aplicada por las instituciones de crédito, exige además constituir provisiones basadas en pérdidas esperadas, y no solo en pérdidas ya ocurridas. En la regulación bancaria mexicana, estos mismos factores se conocen como probabilidad de incumplimiento, severidad de la pérdida y exposición al incumplimiento. Son los tres parámetros que un actuario de riesgos estima, valida y documenta.

Este trabajo construye el ciclo completo con datos de una cartera de consumo: de la estimación de la PD hasta la provisión contable, usando Python (`pandas`, `scikit-learn`, `statsmodels`, `seaborn`).

# El porqué: planteamiento del problema

## Problemática

1. **Asimetría de información.** El prestamista no conoce con certeza la intención ni la capacidad de pago del solicitante. Stiglitz y Weiss (1981) mostraron que, sin buenos instrumentos de evaluación, subir la tasa de interés para compensar el riesgo atrae a los peores clientes (selección adversa) y puede reducir las ganancias.
2. **Pérdidas previsibles tratadas como sorpresas.** Si la institución no estima cuánto espera perder, no puede fijar precios adecuados ni reservar lo suficiente. Provisionar de menos compromete la solvencia; provisionar de más encarece el crédito y reduce la rentabilidad.
3. **Heterogeneidad de la cartera.** Un crédito hipotecario con garantía inmobiliaria y un préstamo personal sin garantía tienen perfiles de pérdida muy distintos aunque el cliente sea igual de riesgoso. Un modelo que solo estima la probabilidad de caer en incumplimiento ignora la severidad y la exposición.
4. **Exigencia regulatoria.** Basilea e IFRS 9 requieren estimaciones documentadas, validadas y, en el caso de los modelos de aprobación, interpretables.

## Justificación del enfoque

**Regresión logística.** Es el modelo estándar de la industria para la PD porque (i) su salida es directamente una probabilidad, (ii) cada coeficiente se interpreta como el efecto de una variable sobre los momios de incumplir, lo que permite explicar y auditar cada decisión, (iii) admite inferencia estadística (errores estándar, pruebas de hipótesis) y (iv) se traduce de forma natural a un scorecard.

**Árbol de decisión.** Se incluye como alternativa porque captura relaciones no lineales e interacciones sin especificarlas, produce reglas legibles ("si score < 560 y atrasos ≥ 2, entonces PD = 25 %") y sirve como contraste del desempeño de la regresión logística.

**Descomposición PD × LGD × EAD.** Separar los tres factores permite mejorar cada uno por separado, usar la información adecuada para cada uno (el comportamiento del cliente para la PD, la garantía para la LGD, la amortización para la EAD) y alinearse con el estándar regulatorio.

# El para qué: objetivos e impacto

## Objetivo general

Estimar la probabilidad de que un cliente incumpla un préstamo en los próximos 12 meses y cuantificar la pérdida financiera esperada de la institución, mediante modelos estadísticos validados y la descomposición $EL = PD \times LGD \times EAD$.

## Objetivos específicos

1. Explorar la cartera y medir el poder predictivo de cada variable (valor de información).
2. Estimar la PD con regresión logística (con inferencia estadística) y con un árbol de decisión con hiperparámetros seleccionados por validación cruzada.
3. Evaluar la discriminación (AUC, Gini, KS) y la calibración (Brier, deciles de riesgo) de ambos modelos en datos no vistos.
4. Convertir la PD en un puntaje de scorecard con la convención de la industria.
5. Estimar la LGD por tipo de garantía y la EAD con el saldo insoluto.
6. Calcular la pérdida esperada y contrastarla con la pérdida realizada por producto, garantía y decil de riesgo.
7. Calcular la provisión IFRS 9 por etapas (ECL a 12 meses y de por vida).

## Impacto

| Decisión | Aporte del modelo |
|---|---|
| Originación | Aprobar, rechazar o condicionar un crédito con base en una PD y un puntaje explicables |
| Precio | Fijar una tasa que cubra la pérdida esperada de cada segmento |
| Provisiones | Constituir reservas proporcionales al riesgo real de cada crédito |
| Gestión de cartera | Identificar segmentos donde se concentra la pérdida (por producto, garantía o decil) |
| Cobranza | Priorizar la atención de los créditos con mayor pérdida esperada |

# El cómo: fundamento teórico

## Definición del evento y horizonte

Se define el **incumplimiento** como el evento de que el cliente deje de pagar en los 12 meses posteriores a la fecha de corte. La variable objetivo es $D_i \in \{0, 1\}$, con $D_i = 1$ si el crédito $i$ incumple. Los 12 meses son el horizonte estándar de Basilea y de la ECL a 12 meses de IFRS 9. La PD es

$$PD_i = \Pr(D_i = 1 \mid \mathbf{x}_i),$$

donde $\mathbf{x}_i$ son las características del crédito y del cliente conocidas en la fecha de corte.

## Pérdida esperada

Sea $L_i = D_i \cdot \ell_i \cdot E_i$ la pérdida del crédito $i$, con $E_i$ la exposición y $\ell_i \in [0,1]$ la severidad. Si la severidad es independiente del evento de incumplimiento dado $\mathbf{x}_i$,

$$E[L_i] = \Pr(D_i = 1)\; E[\ell_i]\; E_i = PD_i \times LGD_i \times EAD_i,$$

y por la linealidad de la esperanza la pérdida esperada de la cartera es la suma de las pérdidas esperadas individuales:

$$EL_{\text{cartera}} = \sum_{i=1}^{n} PD_i \cdot LGD_i \cdot EAD_i .$$

La linealidad no requiere independencia entre créditos; esta solo importa para la **pérdida inesperada**. Como $D_i$ es Bernoulli, la varianza de la pérdida de un crédito es $E_i^2\left[PD_i\,E(\ell_i^2) - PD_i^2\,E(\ell_i)^2\right]$, y la de la cartera es la suma de las varianzas solo si los créditos son independientes, lo que en la práctica no ocurre porque comparten el ciclo económico. Esta dependencia es la razón por la que Basilea exige capital adicional por encima de la pérdida esperada (sección de limitaciones).

## Regresión logística

El modelo asume

$$\operatorname{logit}(PD_i) = \ln\frac{PD_i}{1 - PD_i} = \beta_0 + \beta_1 x_{i1} + \cdots + \beta_k x_{ik},$$

es decir,

$$PD_i = \frac{1}{1 + e^{-(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x}_i)}} .$$

**Estimación.** Los coeficientes se obtienen por máxima verosimilitud. Con $D_i \sim \text{Bernoulli}(p_i)$, la log-verosimilitud es

$$\ell(\boldsymbol{\beta}) = \sum_{i=1}^{n}\left[ D_i \ln p_i + (1 - D_i)\ln(1 - p_i)\right],$$

y las ecuaciones de score $\sum_i (D_i - p_i)\mathbf{x}_i = \mathbf{0}$ no tienen solución cerrada; se resuelven con un método iterativo (Newton-Raphson o mínimos cuadrados reponderados). La función es cóncava, así que el máximo es único. En `scikit-learn` se usa `LogisticRegression` con $C = 10^6$ (penalización prácticamente nula) para que los coeficientes sean los de máxima verosimilitud, y se verifica con `statsmodels` que ambos coinciden.

**Interpretación.** El coeficiente $\beta_j$ es el cambio en el logit por unidad de $x_j$, y $e^{\beta_j}$ es la **razón de momios** (*odds ratio*): el factor por el que se multiplican los momios de incumplir. Como las variables numéricas se estandarizan, $e^{\beta_j}$ mide el efecto de aumentar una desviación estándar.

**Inferencia.** Con $\hat{\boldsymbol\beta}$ asintóticamente normal, cuya matriz de covarianzas es el inverso de la información de Fisher, el estadístico de Wald $z_j = \hat\beta_j / \operatorname{EE}(\hat\beta_j)$ contrasta $H_0: \beta_j = 0$, y $\exp\{\hat\beta_j \pm 1.96\,\operatorname{EE}\}$ da el intervalo de confianza al 95 % de la razón de momios.

## Árbol de decisión

Un árbol divide recursivamente el espacio de variables en regiones. En cada nodo se elige la variable y el punto de corte que más reducen la **impureza de Gini**:

$$G(t) = 1 - \sum_{c \in \{0,1\}} \hat{p}_c(t)^2 = 2\,\hat{p}(t)\,[1 - \hat{p}(t)],$$

donde $\hat p(t)$ es la proporción de incumplidos en el nodo $t$. La PD de un crédito es la proporción de incumplidos en la hoja a la que pertenece. Un árbol sin restricciones memoriza los datos de entrenamiento (sobreajuste), así que se controlan dos hiperparámetros: la profundidad máxima y el mínimo de observaciones por hoja, que se eligen por **validación cruzada estratificada de 5 pliegues** maximizando el AUC. El mínimo de observaciones por hoja también evita probabilidades de exactamente 0 o 1. Como limitaciones, el árbol tiene alta varianza (cambios pequeños en los datos pueden producir un árbol distinto) y su PD es una función escalonada, con pocos valores distintos.

## Valor de información y evidencia de peso

Para medir el poder predictivo univariado de una variable se agrupa en tramos y se calcula, con $b_k$ y $g_k$ las proporciones de malos y buenos que caen en el tramo $k$:

$$\text{WoE}_k = \ln\frac{g_k}{b_k}, \qquad \text{IV} = \sum_k (g_k - b_k)\,\text{WoE}_k .$$

El IV es una divergencia de Kullback-Leibler simetrizada entre las distribuciones de buenos y malos. La regla de lectura habitual es: IV $< 0.02$ sin poder, 0.02 a 0.1 débil, 0.1 a 0.3 medio, 0.3 a 0.5 fuerte y $> 0.5$ muy alto (sospechoso en datos reales, porque puede indicar fuga de información). Se suaviza cada celda con 0.5 para evitar $\ln 0$.

## Colinealidad

Cuando dos variables están muy relacionadas, los coeficientes se vuelven inestables. El **factor de inflación de la varianza** es $\text{VIF}_j = 1/(1 - R_j^2)$, donde $R_j^2$ resulta de regresar la variable $j$ contra todas las demás; $\text{VIF} > 10$ indica colinealidad severa. Al incluir la tasa de interés, el VIF llegó a 87, porque la tasa depende del producto. Además, la tasa es una **variable de precio** que la propia institución fija a partir de su evaluación de riesgo, de modo que usarla para predecir el incumplimiento sería circular. Por ambas razones se excluyó de los predictores (se conserva para amortizar y descontar). Con la exclusión, el VIF máximo es 8.2 (plazo y producto hipotecario, que están ligados porque las hipotecas son a plazos largos).

## Métricas de desempeño

**Discriminación** (¿ordena bien a malos y buenos?).

* **AUC**: área bajo la curva ROC. Es la probabilidad de que un incumplido elegido al azar reciba una PD mayor que la de un cumplido elegido al azar (equivalente al estadístico U de Mann-Whitney). El azar da 0.5.
* **Gini** $= 2\,\text{AUC} - 1$.
* **KS** $= \max_t\,[\text{TPR}(t) - \text{FPR}(t)]$, la máxima separación entre las distribuciones acumuladas de malos y buenos. En banca, un KS mayor a 0.30 se considera aceptable.

**Calibración** (¿las probabilidades son correctas en magnitud?). El **puntaje de Brier** es $\frac{1}{n}\sum (p_i - D_i)^2$, y la **pérdida logarítmica** es $-\ell(\boldsymbol\beta)/n$. Se complementan con una tabla por deciles de riesgo que compara la PD media predicha con la tasa observada. Un modelo puede discriminar bien y estar mal calibrado, y para calcular pérdidas se necesita calibración, no solo discriminación.

**Clasificación.** Con un punto de corte $c$, el modelo predice incumplimiento si $PD \ge c$. Se elige el corte que maximiza el índice de Youden $J = \text{sensibilidad} + \text{especificidad} - 1$. Con una tasa base de incumplimiento de 8 %, la precisión es baja aunque el modelo sea bueno, por el teorema de Bayes:

$$\text{Precisión} = \frac{\text{sens}\cdot \pi}{\text{sens}\cdot\pi + (1 - \text{espec})(1 - \pi)}, \qquad \pi = 0.081.$$

Por eso en riesgo de crédito importa más el ordenamiento (AUC, KS) y la calibración que la exactitud.

## Scorecard

La PD se convierte a un puntaje con la convención de la industria. Con momios de buen pago $\text{odds} = (1 - PD)/PD$:

$$\text{Puntaje} = \text{Offset} + \text{Factor}\cdot\ln(\text{odds}), \qquad \text{Factor} = \frac{\text{PDO}}{\ln 2}, \qquad \text{Offset} = S_0 - \text{Factor}\cdot\ln(\text{odds}_0).$$

Con $S_0 = 600$ puntos para momios $50{:}1$ y $\text{PDO} = 20$ (puntos que duplican los momios), resultan Factor $= 28.854$ y Offset $= 487.123$. Como el logit es lineal en las variables, el puntaje total es una suma de contribuciones por variable, $-\text{Factor}\cdot\beta_j\,x_j$, lo que hace al scorecard transparente y auditable. La transformación es monótona, por lo que no cambia el AUC ni el KS.

## Pérdida dado el incumplimiento (LGD)

La LGD se estima únicamente con los créditos incumplidos del conjunto de entrenamiento, agrupados por tipo de garantía $g$, ponderando por exposición:

$$\widehat{LGD}_g = 1 - \frac{\sum_{i \in g} R_i}{\sum_{i \in g} EAD_i},$$

con $R_i$ el monto recuperado. La ponderación evita que créditos pequeños con recuperaciones atípicas distorsionen el resultado. En la simulación, la severidad individual sigue una distribución Beta, que está definida en $[0,1]$ y admite formas asimétricas, como ocurre con la severidad real. Una LGD regulatoria completa incluiría los costos de cobranza, el descuento de los flujos de recuperación al valor presente y un ajuste por recesión (*downturn LGD*); aquí se usa la versión no descontada.

## Exposición al incumplimiento (EAD)

En créditos de pagos fijos, la exposición es el saldo insoluto. Con tasa mensual $i$, plazo $n$, monto $M$, la cuota es

$$C = \frac{M\,i}{1 - (1 + i)^{-n}},$$

y el saldo después de $k$ pagos es

$$B_k = M(1 + i)^k - C\,\frac{(1 + i)^k - 1}{i}.$$

Para créditos amortizables no hay disposiciones futuras, de modo que el factor de conversión crediticia es 1 y $EAD = B_k$ a la fecha de corte.

## Provisión IFRS 9

IFRS 9 clasifica los créditos en tres etapas: **Etapa 1** (riesgo bajo; provisión igual a la ECL a 12 meses), **Etapa 2** (aumento significativo del riesgo desde el origen; provisión igual a la ECL de por vida) y **Etapa 3** (crédito deteriorado). La pérdida esperada a un horizonte de $T$ meses es

$$ECL = \sum_{t=1}^{T} \underbrace{S(t-1)\,h}_{\text{PD marginal}} \times LGD \times EAD_t \times \frac{1}{(1 + i)^t},$$

con riesgo constante por mes $h = 1 - (1 - PD_{12})^{1/12}$, supervivencia $S(t-1) = (1 - h)^{t-1}$, exposición $EAD_t$ igual al saldo proyectado al inicio del mes $t$ y descuento a la tasa efectiva del propio crédito. La ECL a 12 meses usa $T = \min(12, n_{\text{restantes}})$ y la de por vida usa los $n_{\text{restantes}}$ meses del crédito. La diferencia con la fórmula de Basilea es que aquí la exposición se amortiza y los flujos se descuentan, por lo que la ECL a 12 meses es menor que $PD \times LGD \times EAD$ calculado sobre el saldo actual.

**Criterio de etapas (simplificado).** Un crédito pasa a la Etapa 2 si su $PD \ge 20\,\%$ o tiene 3 o más atrasos en los últimos 12 meses. Es una simplificación: IFRS 9 compara la PD actual con la PD al origen y exige información prospectiva (escenarios macroeconómicos). Como todos los créditos de la cartera están vigentes, no hay créditos en Etapa 3.

# Metodología paso a paso

1. **Datos** (`datos_sinteticos.py`, `preparacion.py`). Se simula una cartera de 8,000 créditos con un proceso generador explícito (perfil del cliente, producto, amortización, incumplimiento con logit calibrado a 8 %, severidad Beta por garantía) y se valida el formato del archivo.
2. **Partición.** Estratificada: 70 % para entrenamiento (5,600 créditos) y 30 % para prueba (2,400), con la misma tasa de incumplimiento (8.12 %) en ambos conjuntos. Todo lo que se estima (coeficientes, hiperparámetros, LGD, umbrales) usa solo el entrenamiento; la prueba se reserva para evaluar.
3. **Exploración.** Valor de información de cada variable, matriz de correlación y tasas de incumplimiento por producto y por tramo de score de buró.
4. **Preprocesamiento.** Estandarización de variables numéricas y codificación indicadora de las categóricas (omitiendo una categoría de referencia).
5. **Regresión logística** (`modelos.py`). Ajuste por máxima verosimilitud, tabla de coeficientes con errores estándar, valores p y razones de momios, y diagnóstico de colinealidad (VIF).
6. **Árbol de decisión.** Búsqueda de rejilla (profundidad 3 a 6, mínimo de 50, 100 o 200 por hoja) con validación cruzada de 5 pliegues.
7. **Evaluación** (`metricas.py`). AUC, Gini, KS, Brier y pérdida logarítmica en la prueba; corte de Youden, matriz de confusión y calibración por deciles.
8. **Scorecard** (`scorecard.py`). Conversión de PD a puntaje, puntos por variable y bandas de puntaje.
9. **LGD y EAD** (`perdida_esperada.py`). LGD ponderada por garantía con el entrenamiento; EAD igual al saldo insoluto.
10. **Pérdida esperada y *backtesting*.** $EL_i = PD_i \times LGD_i \times EAD_i$ en la prueba, comparada con la pérdida realizada $D_i \cdot EAD_i \cdot LGD_i^{\text{obs}}$ por producto, garantía y decil.
11. **IFRS 9.** Asignación de etapas y cálculo de ECL a 12 meses y de por vida.
12. **Verificación** (`tests/`). Diecinueve pruebas: reproducibilidad de los datos, la fórmula de amortización, la coincidencia entre `scikit-learn` y `statsmodels`, los signos de los coeficientes, la escala del scorecard (600 puntos para momios 50:1 y 20 puntos duplican los momios), la fórmula $EL$, la LGD ponderada y la relación ECL a 12 meses $\le$ ECL de por vida.

# Resultados

Los resultados corresponden a la ejecución con semilla 2026; el detalle completo se encuentra en `salida/reporte_resultados.md`.

## Poder predictivo de las variables

| Variable | IV | Lectura |
|---|---|---|
| Score de buró | 1.290 | Muy alto |
| Atrasos en 12 meses | 0.673 | Muy alto |
| Antigüedad laboral | 0.115 | Medio |
| Ingreso mensual | 0.059 | Débil |
| Relación deuda-ingreso | 0.047 | Débil |
| Utilización de crédito | 0.044 | Débil |
| Plazo | 0.030 | Débil |
| Edad, producto, vivienda | $\le 0.020$ | Sin poder |

La tasa de interés no aparece en la tabla porque se excluyó de los predictores (sección de colinealidad). Los IV tan altos del score de buró y de los atrasos son esperables en una simulación donde estas variables tienen un efecto fuerte y definido; en datos reales rara vez se superan valores de 0.5.

## Regresión logística

| Variable (estandarizada) | Razón de momios | IC 95 % | Valor p |
|---|---|---|---|
| Score de buró | 0.346 | 0.304 – 0.393 | $< 0.001$ |
| Antigüedad laboral | 0.727 | 0.642 – 0.825 | $< 0.001$ |
| Ingreso mensual | 0.859 | 0.762 – 0.970 | 0.014 |
| Atrasos en 12 meses | 1.384 | 1.269 – 1.509 | $< 0.001$ |
| Relación deuda-ingreso | 1.309 | 1.138 – 1.506 | $< 0.001$ |
| Utilización de crédito | 1.218 | 1.098 – 1.352 | $< 0.001$ |
| Producto Educativo (vs. Auto) | 1.946 | 1.305 – 2.903 | 0.001 |
| Producto Personal (vs. Auto) | 1.492 | 1.099 – 2.025 | 0.010 |
| Edad, plazo, vivienda | No significativas | | $> 0.05$ |

Todos los signos coinciden con la intuición económica: más score y más antigüedad reducen el riesgo, y más atrasos, endeudamiento y utilización lo aumentan. Un aumento de una desviación estándar del score de buró reduce los momios de incumplir en 65 %. Como el proceso generador es conocido, se confirma que el modelo recupera los factores verdaderos. La edad no es significativa porque en la simulación solo importa por debajo de 25 años, un efecto lineal no captura.

## Comparación de modelos (conjunto de prueba)

| Métrica | Regresión logística | Árbol de decisión |
|---|---|---|
| AUC | 0.7825 | 0.7405 |
| Gini | 0.5649 | 0.4810 |
| KS | 0.4481 | 0.3623 |
| Brier | 0.0657 | 0.0696 |
| Pérdida logarítmica | 0.2385 | 0.3060 |
| PD media predicha | 0.0832 | 0.0825 |
| Tasa observada | 0.0813 | 0.0813 |

La regresión logística supera al árbol en todas las métricas. El árbol seleccionó profundidad 5 y mínimo de 100 observaciones por hoja, con un AUC medio de validación cruzada de 0.788, bastante mayor que el 0.741 de la prueba, lo que sugiere variabilidad. Este resultado debe leerse con cautela: los datos se generaron con un logit, que es exactamente la forma funcional que la regresión logística asume, de modo que ese modelo parte con ventaja. En carteras reales con no linealidades marcadas, un árbol o un conjunto de árboles puede ganar.

Con el corte de Youden ($c = 0.0645$), el modelo detecta a 78.5 % de los incumplidos (sensibilidad) y clasifica correctamente a 66.3 % de los cumplidos (especificidad); la precisión es de 17.1 %, como se anticipó por la tasa base.

## Calibración

| Decil de riesgo | PD media | Tasa observada |
|---|---|---|
| 1 | 0.5 % | 0.8 % |
| 3 | 1.6 % | 2.1 % |
| 5 | 3.4 % | 2.9 % |
| 7 | 7.0 % | 9.2 % |
| 9 | 16.0 % | 13.3 % |
| 10 | 36.3 % | 31.3 % |

La PD predicha sigue de cerca la tasa observada en toda la escala. Cada decil contiene solo 240 créditos, así que las diferencias en los deciles bajos (por ejemplo, 2 incumplidos observados contra 1.1 esperados en el decil 1) están dentro de la variación aleatoria. En el decil 10 el modelo sobreestima ligeramente el riesgo (36.3 % contra 31.3 %).

## Scorecard

El puntaje, con 600 puntos para momios 50:1, va de unos 400 a unos 700. La tasa de incumplimiento observada baja de forma monótona con el puntaje:

| Banda de puntaje | % de la cartera | PD media | Tasa observada |
|---|---|---|---|
| 480 – 520 | 7.2 % | 34.1 % | 29.7 % |
| 520 – 560 | 25.0 % | 13.0 % | 12.0 % |
| 560 – 600 | 36.6 % | 4.1 % | 4.8 % |
| 600 – 640 | 24.9 % | 1.2 % | 1.8 % |
| 640 – 680 | 5.1 % | 0.3 % | 0.8 % |

Por cada desviación estándar adicional de score de buró, el cliente suma 30.7 puntos; cada desviación estándar de antigüedad laboral suma 9.2; y cada atraso adicional (en desviaciones estándar) resta 9.4.

## LGD y EAD

| Garantía | Incumplidos (entren.) | LGD estimada | LGD observada (prueba) |
|---|---|---|---|
| Hipotecaria | 65 | 23.3 % | 26.9 % |
| Prendaria | 134 | 41.8 % | 43.8 % |
| Aval | 116 | 54.7 % | 56.6 % |
| Sin garantía | 140 | 74.1 % | 69.0 % |

La LGD se ordena como corresponde a la calidad de la garantía: una hipoteca recupera la mayor parte del saldo y un préstamo sin garantía, la menor. Las diferencias entre la estimada y la observada reflejan el error de muestreo, ya que cada tipo de garantía tiene solo decenas de incumplidos.

## Pérdida esperada contra pérdida realizada

| Concepto (conjunto de prueba, 2,400 créditos) | Monto | % de la exposición |
|---|---|---|
| Exposición total (EAD) | \$252,560,689 | 100 % |
| Pérdida esperada | \$7,112,878 | 2.816 % |
| Pérdida realizada | \$7,602,965 | 3.010 % |
| Diferencia | $-\$490{,}087$ | $-6.4$ % |

Por producto:

| Producto | Exposición | EL | Pérdida realizada | EL / exp. | Real / exp. |
|---|---|---|---|---|---|
| Auto | \$76.5 M | \$2.19 M | \$1.80 M | 2.87 % | 2.36 % |
| Educativo | \$10.6 M | \$0.65 M | \$0.71 M | 6.11 % | 6.69 % |
| Hipotecario | \$130.5 M | \$2.51 M | \$3.30 M | 1.92 % | 2.53 % |
| Personal | \$34.9 M | \$1.77 M | \$1.79 M | 5.06 % | 5.13 % |

A nivel de cartera, el modelo subestima la pérdida en 6.4 %, una diferencia razonable. Los créditos personales y educativos coinciden casi exactamente. El mayor desvío está en el segmento hipotecario, cuya pérdida realizada supera a la esperada en 32 %. Eso se explica por la concentración: 347 hipotecas concentran 52 % de la exposición, así que unos pocos incumplimientos de saldos muy grandes mueven mucho el total. Es la razón por la que la pérdida de una cartera concentrada tiene alta variabilidad y por la que los resultados agregados de un solo periodo no demuestran por sí solos que un modelo esté mal o bien calibrado. Por deciles de riesgo, la pérdida esperada acompaña a la realizada: en el decil 10, la EL es de 12.6 % de la exposición y la pérdida realizada, de 13.5 %.

## Provisión IFRS 9

| Etapa | Créditos | Exposición | ECL 12 meses | ECL de por vida | Provisión |
|---|---|---|---|---|---|
| 1 | 2,110 | \$222.7 M | \$2.77 M | \$5.97 M | \$2.77 M |
| 2 | 290 | \$29.9 M | \$2.55 M | \$4.09 M | \$4.09 M |
| **Total** | 2,400 | \$252.6 M | \$5.32 M | \$10.07 M | **\$6.86 M** |

Aunque solo 12 % de los créditos (12 % de la exposición) está en Etapa 2, concentra 60 % de la provisión, porque son los créditos con mayor PD y se provisionan por toda su vida. La provisión total (2.72 % de la exposición) es de magnitud similar a la pérdida esperada de Basilea (2.82 %); la diferencia viene de que la ECL descuenta flujos y amortiza la exposición y de que parte de la cartera se provisiona a un horizonte mayor.

# Limitaciones

1. **Datos sintéticos.** Las cifras ilustran la metodología, no describen a ninguna institución. Los datos reales presentan valores faltantes, errores de captura, cambios de política y relaciones menos limpias.
2. **Una sola fecha de corte.** No hay validación fuera de tiempo (*out-of-time*) ni análisis por cosechas (*vintages*), que son indispensables para detectar la degradación del modelo.
3. **Sesgo de selección.** Solo se observa el desempeño de los clientes a quienes se les otorgó crédito. Los rechazados quedan fuera (inferencia de rechazados).
4. **Riesgo constante por mes.** La ECL supone una tasa de riesgo constante, mientras que la PD real depende de la edad del crédito y del ciclo económico.
5. **LGD simplificada.** Se estima por garantía, sin descontar recuperaciones, sin costos de cobranza ni ajuste por recesión, y la independencia entre la PD y la LGD es un supuesto (en las recesiones ambas suben a la vez).
6. **Sin información prospectiva.** IFRS 9 exige incorporar escenarios macroeconómicos; aquí la PD es de punto en el tiempo.
7. **Sin capital.** Solo se calcula la pérdida esperada. La pérdida inesperada y el capital regulatorio requieren un modelo de dependencia, por ejemplo el de un factor sistémico de Vasicek, con el que el requerimiento de capital por crédito es $K = LGD\left[\Phi\!\left(\frac{\Phi^{-1}(PD) + \sqrt{\rho}\,\Phi^{-1}(0.999)}{\sqrt{1 - \rho}}\right) - PD\right]$, donde $\rho$ es la correlación de activos.
8. **Equidad.** Variables como la edad o el tipo de vivienda pueden generar discriminación indirecta; en un modelo real debe revisarse su uso conforme a la regulación y a criterios de equidad.

# Trabajo futuro

Validación fuera de tiempo; modelos de conjunto (bosques aleatorios, *gradient boosting*) con explicabilidad mediante valores SHAP; calibración posterior (regresión isotónica o de Platt); LGD con regresión Beta y flujos de recuperación descontados; PD de por vida con modelos de supervivencia (riesgos proporcionales de Cox); escenarios macroeconómicos para IFRS 9; y cálculo de capital con el modelo de factor único.

# Conclusiones

El proyecto recorre el ciclo completo del riesgo de crédito, desde los datos hasta la provisión contable. La regresión logística, con inferencia estadística y signos coherentes con la teoría económica, discrimina bien (AUC de 0.78, KS de 0.45), está razonablemente calibrada y se traduce a un scorecard transparente. La pérdida esperada $PD \times LGD \times EAD$ resultó muy cercana a la realizada en la cartera (diferencia de $-6.4$ %) y, al desagregarla, permite ver dónde se concentra el riesgo: por producto, por garantía y por decil. El contraste entre los segmentos también enseña una lección práctica: en carteras concentradas, la variabilidad muestral de la pérdida es grande y la validación de un modelo requiere varios periodos, no uno solo. La estructura modular permite sustituir la cartera sintética por datos reales sin modificar el código.

# Referencias

* Basel Committee on Banking Supervision. (2006). *International Convergence of Capital Measurement and Capital Standards: A Revised Framework*. Bank for International Settlements.
* Consejo Mexicano de Normas de Información Financiera. (2018). *NIF C-16: Deterioro de instrumentos financieros por cobrar*. CINIF.
* Comisión Nacional Bancaria y de Valores. (2005, última reforma vigente). *Disposiciones de carácter general aplicables a las instituciones de crédito*. Diario Oficial de la Federación.
* Hastie, T., Tibshirani, R., y Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.). Springer.
* Hosmer, D. W., Lemeshow, S., y Sturdivant, R. X. (2013). *Applied Logistic Regression* (3.ª ed.). Wiley.
* IFRS Foundation. (2014). *IFRS 9 Financial Instruments*. IASB.
* Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2.ª ed.). Wiley.
* Stiglitz, J. E., y Weiss, A. (1981). Credit rationing in markets with imperfect information. *The American Economic Review, 71*(3), 393–410.
* Thomas, L. C., Edelman, D. B., y Crook, J. N. (2002). *Credit Scoring and Its Applications*. SIAM.
* Vasicek, O. (2002). The distribution of loan portfolio value. *Risk, 15*(12), 160–162.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
* Seabold, S., y Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.
