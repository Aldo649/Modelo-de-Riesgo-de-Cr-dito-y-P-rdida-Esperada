"""Escritura del reporte en Markdown con todos los resultados de la ejecución."""

from pathlib import Path

import pandas as pd


def _md(df: pd.DataFrame, formatos: dict | None = None) -> str:
    """DataFrame -> tabla Markdown (sin depender de la librería tabulate)."""
    formatos = formatos or {}
    cols = list(df.columns)
    lineas = ["| " + " | ".join(str(c) for c in cols) + " |",
              "|" + "|".join("---" for _ in cols) + "|"]
    for i in range(len(df)):
        celdas = []
        for c in cols:
            v = df[c].iloc[i]
            f = formatos.get(c)
            celdas.append(f.format(v) if f and pd.notna(v) else str(v))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def pesos(x: float) -> str:
    return f"${x:,.0f}"


def escribir_reporte(ctx: dict, ruta: Path) -> None:
    m_l, m_a = ctx["met_logistica"], ctx["met_arbol"]
    met = pd.DataFrame({"Métrica": list(m_l), "Regresión logística": list(m_l.values()),
                        "Árbol de decisión": list(m_a.values())})
    cm = ctx["confusion"]
    tot = ctx["totales"]

    texto = f"""# Resultados de la ejecución

* Cartera: {ctx['n_total']:,} créditos; entrenamiento {ctx['n_entrena']:,}; prueba {ctx['n_prueba']:,}.
* Tasa de incumplimiento a 12 meses: entrenamiento {ctx['tasa_entrena']*100:.2f} %, prueba {ctx['tasa_prueba']*100:.2f} %.
* Modelo usado para la pérdida esperada: **{ctx['modelo_final']}**.

## Valor de información (IV)

{_md(ctx['iv'], {'IV': '{:.4f}'})}

## Colinealidad (VIF) de la regresión logística

{_md(ctx['vif'], {'VIF': '{:.2f}'})}

## Regresión logística: coeficientes (variables estandarizadas)

{_md(ctx['coeficientes'], {'coeficiente': '{:.4f}', 'error_estandar': '{:.4f}', 'z': '{:.2f}', 'valor_p': '{:.4f}', 'odds_ratio': '{:.3f}', 'or_ic95_inf': '{:.3f}', 'or_ic95_sup': '{:.3f}'})}

## Árbol de decisión

Hiperparámetros elegidos por validación cruzada (5 pliegues): `{ctx['params_arbol']}`; AUC medio de validación cruzada = {ctx['cv_auc_arbol']:.4f}.

## Desempeño en el conjunto de prueba

{_md(met, {'Regresión logística': '{:.4f}', 'Árbol de decisión': '{:.4f}'})}

### Matriz de confusión del modelo final (corte de Youden = {cm['umbral']:.4f})

| | Predice incumplir | Predice pagar |
|---|---|---|
| **Incumplió** | {cm['VP']} (VP) | {cm['FN']} (FN) |
| **Pagó** | {cm['FP']} (FP) | {cm['VN']} (VN) |

Sensibilidad {cm['sensibilidad']*100:.1f} %, especificidad {cm['especificidad']*100:.1f} %, precisión {cm['precision']*100:.1f} %, exactitud {cm['exactitud']*100:.1f} %.

### Calibración por decil de riesgo

{_md(ctx['calibracion'], {'pd_media': '{:.4f}', 'tasa_observada': '{:.4f}'})}

## Scorecard

Convención: {ctx['score_base']} puntos = momios {ctx['odds_base']}:1, y cada {ctx['pdo']} puntos duplican los momios (Factor = {ctx['factor']:.3f}, Offset = {ctx['offset']:.3f}).

### Puntos por variable (por +1 desviación estándar o por pertenecer a la categoría)

{_md(ctx['puntos'], {'coeficiente': '{:.4f}', 'puntos': '{:.2f}'})}

### Bandas de puntaje

{_md(ctx['bandas'], {'pd_media': '{:.4f}', 'tasa_observada': '{:.4f}', 'pct_cartera': '{:.2%}'})}

## LGD por tipo de garantía (estimada con entrenamiento)

{_md(ctx['lgd'], {'lgd_simple': '{:.4f}', 'lgd': '{:.4f}'})}

LGD observada en prueba: {', '.join(f'{k} = {v:.4f}' for k, v in ctx['lgd_real'].items())}.

## Pérdida esperada de la cartera de prueba (Basilea: EL = PD x LGD x EAD)

| Concepto | Monto |
|---|---|
| Exposición total (EAD) | {pesos(tot['ead'])} |
| Pérdida esperada (EL) | {pesos(tot['el'])} ({tot['el']/tot['ead']*100:.3f} % de la exposición) |
| Pérdida realizada | {pesos(tot['real'])} ({tot['real']/tot['ead']*100:.3f} % de la exposición) |
| Diferencia (EL - realizada) | {pesos(tot['el'] - tot['real'])} ({(tot['el']/tot['real']-1)*100:+.1f} %) |

### Por producto

{_md(ctx['por_producto'], {'exposicion': '${:,.0f}', 'PD_media': '{:.4f}', 'LGD_media': '{:.4f}', 'EL': '${:,.0f}', 'perdida_real': '${:,.0f}', 'EL_pct_exposicion': '{:.3%}', 'real_pct_exposicion': '{:.3%}'})}

### Por tipo de garantía

{_md(ctx['por_garantia'], {'exposicion': '${:,.0f}', 'PD_media': '{:.4f}', 'LGD_media': '{:.4f}', 'EL': '${:,.0f}', 'perdida_real': '${:,.0f}', 'EL_pct_exposicion': '{:.3%}', 'real_pct_exposicion': '{:.3%}'})}

### Por decil de riesgo

{_md(ctx['por_decil'], {'exposicion': '${:,.0f}', 'PD_media': '{:.4f}', 'LGD_media': '{:.4f}', 'EL': '${:,.0f}', 'perdida_real': '${:,.0f}', 'EL_pct_exposicion': '{:.3%}', 'real_pct_exposicion': '{:.3%}'})}

## Provisión IFRS 9 (simplificada)

{_md(ctx['ifrs9'], {'creditos': '{:,.0f}', 'EAD': '${:,.0f}', 'ECL_12m': '${:,.0f}', 'ECL_vida': '${:,.0f}', 'provision': '${:,.0f}'})}

## Figuras

""" + "\n\n".join(f"![{n}](figuras/{n})" for n in ctx["figuras"]) + "\n"
    ruta.write_text(texto, encoding="utf-8")
