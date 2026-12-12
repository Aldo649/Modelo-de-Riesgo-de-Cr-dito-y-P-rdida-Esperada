# Fuente de datos: `creditos.csv`

Cartera **sintética** de 8,000 créditos de consumo de una institución financiera mexicana (montos en pesos mexicanos). Se genera con `src/riesgo_credito/datos_sinteticos.py` y la semilla 2026, así que es idéntica en cada computadora. Se simula porque los datos de crédito reales son confidenciales; al conocerse el proceso generador, se puede comprobar que los modelos recuperan las relaciones verdaderas. Para usar una cartera real, basta pasar un CSV con las mismas columnas: `python main.py --csv mi_cartera.csv`.

Cada fila es un crédito vigente observado en una fecha de corte; la variable objetivo indica si incumple en los **12 meses siguientes**.

| Columna | Tipo | Descripción |
|---|---|---|
| `id_credito` | entero | Identificador del crédito |
| `edad` | entero | Edad del cliente (años) |
| `ingreso_mensual` | número | Ingreso mensual comprobable (MXN) |
| `antiguedad_laboral` | número | Años en el empleo actual |
| `tipo_vivienda` | texto | Propia, Rentada o Familiar |
| `producto` | texto | Personal, Auto, Hipotecario o Educativo |
| `tipo_garantia` | texto | Hipotecaria, Prendaria, Aval o Sin garantía |
| `monto_original` | número | Monto otorgado (MXN) |
| `plazo_meses` | entero | Plazo total del crédito |
| `tasa_anual` | número | Tasa de interés anual (fracción; 0.18 = 18 %). Se usa para amortizar y descontar, no como variable explicativa |
| `meses_transcurridos` | entero | Pagos realizados a la fecha de corte |
| `saldo_actual` | número | Saldo insoluto a la fecha de corte (MXN): es la exposición (EAD) |
| `cuota_mensual` | número | Pago mensual fijo |
| `relacion_deuda_ingreso` | número | (Cuota + otras deudas mensuales) / ingreso mensual |
| `score_buro` | entero | Calificación del buró de crédito (400 a 850) |
| `atrasos_12m` | entero | Número de atrasos en los últimos 12 meses |
| `utilizacion_credito` | número | Fracción utilizada de las líneas revolventes |
| `incumplimiento` | 0 / 1 | **Variable objetivo**: 1 si incumple en los 12 meses siguientes |
| `recuperacion` | número | Monto recuperado (solo créditos incumplidos; vacío en los demás) |
| `lgd_observada` | número | Severidad observada = 1 - recuperación / saldo (solo incumplidos) |

La tasa de incumplimiento de la cartera es de aproximadamente 8 %. Las columnas `recuperacion` y `lgd_observada` solo existen para los créditos incumplidos y se usan exclusivamente para estimar y evaluar la LGD; nunca son variables explicativas de la PD.
