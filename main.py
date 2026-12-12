"""Modelo de riesgo de crédito y pérdida esperada (scoring crediticio).

Flujo completo:
  1. Datos y exploración (IV, correlaciones)
  2. Partición entrenamiento / prueba
  3. PD con regresión logística y con árbol de decisión
  4. Evaluación: AUC, Gini, KS, Brier, calibración, matriz de confusión
  5. Scorecard (conversión de PD a puntaje)
  6. LGD por garantía y EAD por saldo insoluto
  7. Pérdida esperada EL = PD x LGD x EAD y comparación contra la pérdida realizada
  8. Provisión IFRS 9 por etapas

Uso:
    python main.py                       # regresión logística como modelo final
    python main.py --modelo arbol        # árbol de decisión como modelo final
    python main.py --regenerar-datos     # vuelve a simular data/creditos.csv
    python main.py --csv mis_datos.csv   # usa otra cartera con las mismas columnas
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # las gráficas se guardan en archivos, sin abrir ventanas

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))


def leer_argumentos():
    p = argparse.ArgumentParser(description="Riesgo de crédito y pérdida esperada")
    p.add_argument("--modelo", choices=["logistica", "arbol"], default="logistica",
                   help="modelo cuya PD se usa para la pérdida esperada")
    p.add_argument("--csv", type=Path, default=None, help="ruta de otra cartera en CSV")
    p.add_argument("--regenerar-datos", action="store_true", help="simular de nuevo data/creditos.csv")
    return p.parse_args()


def main() -> int:
    args = leer_argumentos()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import numpy as np
    import pandas as pd

    from riesgo_credito import config as cfg
    from riesgo_credito import graficas, metricas, modelos, perdida_esperada as pe, scorecard
    from riesgo_credito.preparacion import (nombres_variables, obtener_datos, particionar,
                                            tabla_iv, validar_datos)
    from riesgo_credito.reporte import escribir_reporte

    cfg.CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)
    f = cfg.CARPETA_FIGURAS

    # 1. DATOS Y EXPLORACIÓN
    datos = obtener_datos(args.csv, args.regenerar_datos)
    validar_datos(datos)
    print(f"Créditos: {len(datos):,} | tasa de incumplimiento: {datos[cfg.OBJETIVO].mean()*100:.2f} %")

    # 2. PARTICIÓN
    entrena, prueba = particionar(datos)
    entrena, prueba = entrena.reset_index(drop=True), prueba.reset_index(drop=True)
    print(f"Entrenamiento: {len(entrena):,} | Prueba: {len(prueba):,}")
    iv = tabla_iv(entrena)
    graficas.exploracion(datos, f)
    graficas.correlaciones(datos, f)

    # 3. MODELOS DE PD
    print("\nEntrenando regresión logística...")
    logistica = modelos.entrenar_logistica(entrena)
    coef = modelos.tabla_coeficientes(logistica, entrena)
    vif = modelos.tabla_vif(logistica, entrena)
    print("Entrenando árbol de decisión (validación cruzada)...")
    arbol, params_arbol, cv_auc = modelos.entrenar_arbol(entrena)
    print(f"  Mejores hiperparámetros: {params_arbol} | AUC CV = {cv_auc:.4f}")

    y = prueba[cfg.OBJETIVO].values
    pd_log = modelos.predecir_pd(logistica, prueba)
    pd_arb = modelos.predecir_pd(arbol, prueba)

    # 4. EVALUACIÓN
    met_log = metricas.resumen_metricas(y, pd_log)
    met_arb = metricas.resumen_metricas(y, pd_arb)
    print("\n DESEMPEÑO EN PRUEBA ")
    print(f"{'Métrica':20} {'Logística':>12} {'Árbol':>12}")
    for k in met_log:
        print(f"{k:20} {met_log[k]:>12.4f} {met_arb[k]:>12.4f}")

    usa_log = args.modelo == "logistica"
    pd_final = pd_log if usa_log else pd_arb
    nombre_final = "Regresión logística" if usa_log else "Árbol de decisión"
    umbral = metricas.umbral_optimo(y, pd_final)
    conf = metricas.matriz_confusion(y, pd_final, umbral)
    calib = metricas.tabla_calibracion(y, pd_final)

    graficas.curvas_roc(y, {"Regresión logística": pd_log, "Árbol de decisión": pd_arb}, f)
    graficas.distribucion_pd(y, pd_final, f)
    graficas.calibracion(calib, f)
    graficas.razones_momios(coef, f)
    graficas.dibujar_arbol(arbol, nombres_variables(arbol.named_steps["prep"]), f)

    # 5. SCORECARD
    score = scorecard.pd_a_score(pd_final)
    factor, offset = scorecard.factor_offset()
    puntos = scorecard.puntos_por_variable(coef)
    bandas = scorecard.tabla_bandas(score, y, pd_final)
    graficas.distribucion_score(score, y, f)

    # 6. LGD y EAD
    tabla_lgd = pe.estimar_lgd(entrena)
    lgd_prueba = pe.asignar_lgd(prueba, tabla_lgd)
    malos = prueba[prueba[cfg.OBJETIVO] == 1]
    g = malos.groupby("tipo_garantia")[["recuperacion", "saldo_actual"]].sum()
    lgd_real = (1 - g["recuperacion"] / g["saldo_actual"])
    graficas.lgd_garantia(tabla_lgd, lgd_real, f)

    # 7. PÉRDIDA ESPERADA
    el = pe.calcular_el(prueba, pd_final, lgd_prueba)
    real = pe.perdida_realizada(prueba)
    el["decil_riesgo"] = pd.qcut(el["PD"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    por_producto = pe.resumen_por(el, real, "producto")
    por_garantia = pe.resumen_por(el, real, "tipo_garantia")
    por_decil = pe.resumen_por(el, real, "decil_riesgo")
    graficas.el_vs_real(por_producto, "producto", "09_el_por_producto.png", f,
                        "Pérdida esperada vs. realizada por producto")
    graficas.el_vs_real(por_garantia, "tipo_garantia", "10_el_por_garantia.png", f,
                        "Pérdida esperada vs. realizada por garantía")
    totales = {"ead": el["EAD"].sum(), "el": el["EL"].sum(), "real": float(real.sum())}

    # 8. IFRS 9
    prov = pe.provision_ifrs9(prueba, pd_final, lgd_prueba)
    ifrs9 = prov.groupby("etapa").agg(
        creditos=("id_credito", "size"), EAD=("EAD", "sum"), ECL_12m=("ECL_12m", "sum"),
        ECL_vida=("ECL_vida", "sum"), provision=("provision", "sum")).reset_index()
    total_ifrs = pd.DataFrame([{
        "etapa": "Total", "creditos": ifrs9["creditos"].sum(), "EAD": ifrs9["EAD"].sum(),
        "ECL_12m": ifrs9["ECL_12m"].sum(), "ECL_vida": ifrs9["ECL_vida"].sum(),
        "provision": ifrs9["provision"].sum()}])
    ifrs9 = pd.concat([ifrs9, total_ifrs], ignore_index=True)

    # SALIDAS
    resultado = el.merge(prov[["id_credito", "etapa", "ECL_12m", "ECL_vida", "provision"]], on="id_credito")
    resultado["score"] = score
    resultado["perdida_real"] = real.values
    resultado.to_csv(cfg.CARPETA_SALIDA / "perdida_esperada_prueba.csv", index=False)

    print("\n PÉRDIDA ESPERADA (conjunto de prueba, modelo: " + nombre_final + ") ")
    print(f"Exposición total      : ${totales['ead']:>16,.0f}")
    print(f"Pérdida esperada (EL) : ${totales['el']:>16,.0f}  ({totales['el']/totales['ead']*100:.3f} %)")
    print(f"Pérdida realizada     : ${totales['real']:>16,.0f}  ({totales['real']/totales['ead']*100:.3f} %)")
    print("\nProvisión IFRS 9 por etapa:")
    print(ifrs9.to_string(index=False, formatters={
        c: "{:,.0f}".format for c in ["creditos", "EAD", "ECL_12m", "ECL_vida", "provision"]}))

    ctx = {
        "n_total": len(datos), "n_entrena": len(entrena), "n_prueba": len(prueba),
        "tasa_entrena": entrena[cfg.OBJETIVO].mean(), "tasa_prueba": prueba[cfg.OBJETIVO].mean(),
        "modelo_final": nombre_final, "iv": iv, "coeficientes": coef, "vif": vif,
        "params_arbol": params_arbol, "cv_auc_arbol": cv_auc,
        "met_logistica": met_log, "met_arbol": met_arb, "confusion": conf, "calibracion": calib,
        "score_base": cfg.SCORE_BASE, "odds_base": cfg.ODDS_BASE, "pdo": cfg.PDO,
        "factor": factor, "offset": offset, "puntos": puntos, "bandas": bandas,
        "lgd": tabla_lgd, "lgd_real": lgd_real.to_dict(), "totales": totales,
        "por_producto": por_producto, "por_garantia": por_garantia, "por_decil": por_decil,
        "ifrs9": ifrs9, "figuras": sorted(p.name for p in f.glob("*.png")),
    }
    escribir_reporte(ctx, cfg.CARPETA_SALIDA / "reporte_resultados.md")
    print(f"\nReporte : {cfg.CARPETA_SALIDA / 'reporte_resultados.md'}")
    print(f"Detalle : {cfg.CARPETA_SALIDA / 'perdida_esperada_prueba.csv'}")
    print(f"Figuras : {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
