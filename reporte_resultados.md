# Resultados de la ejecución

* Cartera: 8,000 créditos; entrenamiento 5,600; prueba 2,400.
* Tasa de incumplimiento a 12 meses: entrenamiento 8.12 %, prueba 8.12 %.
* Modelo usado para la pérdida esperada: **Regresión logística**.

## Valor de información (IV)

| variable | IV | poder_predictivo |
|---|---|---|
| score_buro | 1.2904 | Muy alto |
| atrasos_12m | 0.6732 | Muy alto |
| antiguedad_laboral | 0.1149 | Medio |
| ingreso_mensual | 0.0586 | Débil |
| relacion_deuda_ingreso | 0.0471 | Débil |
| utilizacion_credito | 0.0440 | Débil |
| plazo_meses | 0.0298 | Débil |
| edad | 0.0198 | Sin poder |
| producto | 0.0129 | Sin poder |
| tipo_vivienda | 0.0020 | Sin poder |

## Colinealidad (VIF) de la regresión logística

| variable | VIF |
|---|---|
| plazo_meses | 8.19 |
| producto_Hipotecario | 8.05 |
| tipo_vivienda_Rentada | 2.19 |
| tipo_vivienda_Propia | 2.19 |
| producto_Personal | 2.10 |
| relacion_deuda_ingreso | 1.90 |
| producto_Educativo | 1.39 |
| score_buro | 1.29 |
| atrasos_12m | 1.29 |
| antiguedad_laboral | 1.03 |
| edad | 1.03 |
| utilizacion_credito | 1.00 |
| ingreso_mensual | 1.00 |

## Regresión logística: coeficientes (variables estandarizadas)

| variable | coeficiente | error_estandar | z | valor_p | odds_ratio | or_ic95_inf | or_ic95_sup |
|---|---|---|---|---|---|---|---|
| const | -3.3151 | 0.1773 | -18.70 | 0.0000 | 0.036 | 0.026 | 0.051 |
| edad | -0.0030 | 0.0532 | -0.06 | 0.9547 | 0.997 | 0.898 | 1.107 |
| ingreso_mensual | -0.1515 | 0.0615 | -2.46 | 0.0138 | 0.859 | 0.762 | 0.970 |
| antiguedad_laboral | -0.3183 | 0.0641 | -4.97 | 0.0000 | 0.727 | 0.642 | 0.825 |
| plazo_meses | 0.2228 | 0.1544 | 1.44 | 0.1490 | 1.250 | 0.923 | 1.691 |
| relacion_deuda_ingreso | 0.2692 | 0.0715 | 3.76 | 0.0002 | 1.309 | 1.138 | 1.506 |
| score_buro | -1.0623 | 0.0655 | -16.21 | 0.0000 | 0.346 | 0.304 | 0.393 |
| atrasos_12m | 0.3249 | 0.0441 | 7.36 | 0.0000 | 1.384 | 1.269 | 1.509 |
| utilizacion_credito | 0.1974 | 0.0532 | 3.71 | 0.0002 | 1.218 | 1.098 | 1.352 |
| tipo_vivienda_Propia | 0.0286 | 0.1624 | 0.18 | 0.8601 | 1.029 | 0.748 | 1.415 |
| tipo_vivienda_Rentada | 0.1060 | 0.1644 | 0.64 | 0.5191 | 1.112 | 0.806 | 1.535 |
| producto_Educativo | 0.6659 | 0.2040 | 3.26 | 0.0011 | 1.946 | 1.305 | 2.903 |
| producto_Hipotecario | -0.7218 | 0.4538 | -1.59 | 0.1117 | 0.486 | 0.200 | 1.183 |
| producto_Personal | 0.4000 | 0.1558 | 2.57 | 0.0102 | 1.492 | 1.099 | 2.025 |

## Árbol de decisión

Hiperparámetros elegidos por validación cruzada (5 pliegues): `{'clf__max_depth': 5, 'clf__min_samples_leaf': 100}`; AUC medio de validación cruzada = 0.7884.

## Desempeño en el conjunto de prueba

| Métrica | Regresión logística | Árbol de decisión |
|---|---|---|
| AUC | 0.7825 | 0.7405 |
| Gini | 0.5649 | 0.4810 |
| KS | 0.4481 | 0.3623 |
| Brier | 0.0657 | 0.0696 |
| Log-loss | 0.2385 | 0.3060 |
| PD media predicha | 0.0832 | 0.0825 |
| Tasa observada | 0.0813 | 0.0813 |

### Matriz de confusión del modelo final (corte de Youden = 0.0645)

| | Predice incumplir | Predice pagar |
|---|---|---|
| **Incumplió** | 153 (VP) | 42 (FN) |
| **Pagó** | 742 (FP) | 1463 (VN) |

Sensibilidad 78.5 %, especificidad 66.3 %, precisión 17.1 %, exactitud 67.3 %.

### Calibración por decil de riesgo

| decil | creditos | pd_media | tasa_observada | incumplimientos |
|---|---|---|---|---|
| 1 | 240 | 0.0047 | 0.0083 | 2 |
| 2 | 240 | 0.0104 | 0.0208 | 5 |
| 3 | 240 | 0.0162 | 0.0208 | 5 |
| 4 | 240 | 0.0234 | 0.0458 | 11 |
| 5 | 240 | 0.0335 | 0.0292 | 7 |
| 6 | 240 | 0.0484 | 0.0417 | 10 |
| 7 | 240 | 0.0704 | 0.0917 | 22 |
| 8 | 240 | 0.1019 | 0.1083 | 26 |
| 9 | 240 | 0.1602 | 0.1333 | 32 |
| 10 | 240 | 0.3626 | 0.3125 | 75 |

## Scorecard

Convención: 600 puntos = momios 50:1, y cada 20 puntos duplican los momios (Factor = 28.854, Offset = 487.123).

### Puntos por variable (por +1 desviación estándar o por pertenecer a la categoría)

| variable | coeficiente | puntos |
|---|---|---|
| producto_Educativo | 0.6659 | -19.21 |
| producto_Personal | 0.4000 | -11.54 |
| atrasos_12m | 0.3249 | -9.37 |
| relacion_deuda_ingreso | 0.2692 | -7.77 |
| plazo_meses | 0.2228 | -6.43 |
| utilizacion_credito | 0.1974 | -5.70 |
| tipo_vivienda_Rentada | 0.1060 | -3.06 |
| tipo_vivienda_Propia | 0.0286 | -0.83 |
| edad | -0.0030 | 0.09 |
| ingreso_mensual | -0.1515 | 4.37 |
| antiguedad_laboral | -0.3183 | 9.19 |
| producto_Hipotecario | -0.7218 | 20.83 |
| score_buro | -1.0623 | 30.65 |

### Bandas de puntaje

| banda | creditos | pd_media | tasa_observada | pct_cartera |
|---|---|---|---|---|
| [400, 440) | 2 | 0.9351 | 1.0000 | 0.08% |
| [440, 480) | 27 | 0.6534 | 0.5926 | 1.12% |
| [480, 520) | 172 | 0.3409 | 0.2965 | 7.17% |
| [520, 560) | 599 | 0.1304 | 0.1202 | 24.96% |
| [560, 600) | 879 | 0.0408 | 0.0478 | 36.62% |
| [600, 640) | 597 | 0.0119 | 0.0184 | 24.88% |
| [640, 680) | 123 | 0.0034 | 0.0081 | 5.12% |
| [680, 720) | 1 | 0.0012 | 0.0000 | 0.04% |

## LGD por tipo de garantía (estimada con entrenamiento)

| tipo_garantia | incumplidos | lgd_simple | lgd |
|---|---|---|---|
| Aval | 116 | 0.5442 | 0.5467 |
| Hipotecaria | 65 | 0.2304 | 0.2333 |
| Prendaria | 134 | 0.4112 | 0.4178 |
| Sin garantía | 140 | 0.7304 | 0.7412 |

LGD observada en prueba: Aval = 0.5660, Hipotecaria = 0.2687, Prendaria = 0.4375, Sin garantía = 0.6900.

## Pérdida esperada de la cartera de prueba (Basilea: EL = PD x LGD x EAD)

| Concepto | Monto |
|---|---|
| Exposición total (EAD) | $252,560,689 |
| Pérdida esperada (EL) | $7,112,878 (2.816 % de la exposición) |
| Pérdida realizada | $7,602,965 (3.010 % de la exposición) |
| Diferencia (EL - realizada) | $-490,087 (-6.4 %) |

### Por producto

| producto | creditos | exposicion | PD_media | LGD_media | EL | perdida_real | EL_pct_exposicion | real_pct_exposicion |
|---|---|---|---|---|---|---|---|---|
| Auto | 728 | $76,504,348 | 0.0763 | 0.4178 | $2,192,317 | $1,803,617 | 2.866% | 2.358% |
| Educativo | 232 | $10,642,887 | 0.1078 | 0.5467 | $649,862 | $711,789 | 6.106% | 6.688% |
| Hipotecario | 347 | $130,509,362 | 0.0856 | 0.2333 | $2,505,411 | $3,297,559 | 1.920% | 2.527% |
| Personal | 1093 | $34,904,093 | 0.0818 | 0.6811 | $1,765,288 | $1,790,000 | 5.058% | 5.128% |

### Por tipo de garantía

| tipo_garantia | creditos | exposicion | PD_media | LGD_media | EL | perdida_real | EL_pct_exposicion | real_pct_exposicion |
|---|---|---|---|---|---|---|---|---|
| Aval | 570 | $22,008,683 | 0.0898 | 0.5467 | $1,093,679 | $1,135,696 | 4.969% | 5.160% |
| Hipotecaria | 347 | $130,509,362 | 0.0856 | 0.2333 | $2,505,411 | $3,297,559 | 1.920% | 2.527% |
| Prendaria | 728 | $76,504,348 | 0.0763 | 0.4178 | $2,192,317 | $1,803,617 | 2.866% | 2.358% |
| Sin garantía | 755 | $23,538,297 | 0.0837 | 0.7412 | $1,321,471 | $1,366,093 | 5.614% | 5.804% |

### Por decil de riesgo

| decil_riesgo | creditos | exposicion | PD_media | LGD_media | EL | perdida_real | EL_pct_exposicion | real_pct_exposicion |
|---|---|---|---|---|---|---|---|---|
| 1 | 240 | $32,550,312 | 0.0047 | 0.5034 | $52,263 | $179,552 | 0.161% | 0.552% |
| 2 | 240 | $25,112,906 | 0.0104 | 0.5059 | $94,010 | $106,001 | 0.374% | 0.422% |
| 3 | 240 | $26,194,255 | 0.0162 | 0.5394 | $154,561 | $239,339 | 0.590% | 0.914% |
| 4 | 240 | $25,508,580 | 0.0234 | 0.5210 | $219,249 | $474,451 | 0.860% | 1.860% |
| 5 | 240 | $26,784,082 | 0.0335 | 0.5149 | $318,991 | $290,207 | 1.191% | 1.084% |
| 6 | 240 | $23,544,318 | 0.0484 | 0.5363 | $420,795 | $307,881 | 1.787% | 1.308% |
| 7 | 240 | $23,971,747 | 0.0704 | 0.5304 | $643,204 | $778,468 | 2.683% | 3.247% |
| 8 | 240 | $22,843,415 | 0.1019 | 0.5316 | $902,040 | $878,365 | 3.949% | 3.845% |
| 9 | 240 | $22,426,722 | 0.1602 | 0.5319 | $1,321,309 | $1,168,883 | 5.892% | 5.212% |
| 10 | 240 | $23,624,352 | 0.3626 | 0.5202 | $2,986,455 | $3,179,818 | 12.641% | 13.460% |

## Provisión IFRS 9 (simplificada)

| etapa | creditos | EAD | ECL_12m | ECL_vida | provision |
|---|---|---|---|---|---|
| 1 | 2,110 | $222,700,658 | $2,768,442 | $5,972,558 | $2,768,442 |
| 2 | 290 | $29,860,031 | $2,554,156 | $4,092,446 | $4,092,446 |
| Total | 2,400 | $252,560,689 | $5,322,598 | $10,065,004 | $6,860,889 |

## Figuras

![01_exploracion.png](figuras/01_exploracion.png)

![02_correlaciones.png](figuras/02_correlaciones.png)

![03_curvas_roc.png](figuras/03_curvas_roc.png)

![04_distribucion_pd.png](figuras/04_distribucion_pd.png)

![05_calibracion.png](figuras/05_calibracion.png)

![06_razones_momios.png](figuras/06_razones_momios.png)

![07_arbol_decision.png](figuras/07_arbol_decision.png)

![08_distribucion_score.png](figuras/08_distribucion_score.png)

![09_el_por_producto.png](figuras/09_el_por_producto.png)

![10_el_por_garantia.png](figuras/10_el_por_garantia.png)

![11_lgd_garantia.png](figuras/11_lgd_garantia.png)
