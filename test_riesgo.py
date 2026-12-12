"""Pruebas automáticas. Ejecutar desde la raíz del repositorio:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from riesgo_credito import config as cfg  # noqa: E402
from riesgo_credito import metricas, modelos, perdida_esperada as pe, scorecard  # noqa: E402
from riesgo_credito.datos_sinteticos import _saldo_insoluto, generar_cartera  # noqa: E402
from riesgo_credito.preparacion import particionar, valor_informacion  # noqa: E402

DATOS = generar_cartera(3000, 7)


class PruebasDatos(unittest.TestCase):
    def test_reproducible(self):
        pd.testing.assert_frame_equal(generar_cartera(500, 1), generar_cartera(500, 1))

    def test_tasa_incumplimiento_objetivo(self):
        self.assertAlmostEqual(DATOS[cfg.OBJETIVO].mean(), 0.08, delta=0.02)

    def test_recuperacion_solo_en_incumplidos(self):
        self.assertTrue(DATOS.loc[DATOS[cfg.OBJETIVO] == 0, "recuperacion"].isna().all())
        self.assertTrue(DATOS.loc[DATOS[cfg.OBJETIVO] == 1, "recuperacion"].notna().all())

    def test_amortizacion(self):
        saldo0, cuota = _saldo_insoluto(100000.0, 0.24, 12, 0)
        saldo_fin, _ = _saldo_insoluto(100000.0, 0.24, 12, 12)
        self.assertAlmostEqual(float(saldo0), 100000.0, places=4)
        self.assertAlmostEqual(float(saldo_fin), 0.0, places=4)
        self.assertGreater(float(cuota), 100000 / 12)

    def test_particion_estratificada(self):
        a, b = particionar(DATOS)
        self.assertAlmostEqual(a[cfg.OBJETIVO].mean(), b[cfg.OBJETIVO].mean(), delta=0.005)
        self.assertEqual(len(a) + len(b), len(DATOS))


class PruebasModelos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entrena, cls.prueba = particionar(DATOS)
        cls.log = modelos.entrenar_logistica(cls.entrena)
        cls.pd = modelos.predecir_pd(cls.log, cls.prueba)

    def test_pd_en_rango(self):
        self.assertTrue(((self.pd >= 0) & (self.pd <= 1)).all())

    def test_discrimina_mejor_que_azar(self):
        auc = metricas.resumen_metricas(self.prueba[cfg.OBJETIVO], self.pd)["AUC"]
        self.assertGreater(auc, 0.70)

    def test_signos_esperados(self):
        c = modelos.tabla_coeficientes(self.log, self.entrena).set_index("variable")["coeficiente"]
        self.assertLess(c["score_buro"], 0)
        self.assertGreater(c["atrasos_12m"], 0)

    def test_coincide_con_statsmodels(self):
        coef = modelos.tabla_coeficientes(self.log, self.entrena).set_index("variable")["coeficiente"]
        sk = self.log.named_steps["clf"].coef_[0]
        nombres = [n.replace("num__", "").replace("cat__", "")
                   for n in self.log.named_steps["prep"].get_feature_names_out()]
        for n, b in zip(nombres, sk):
            self.assertAlmostEqual(b, coef[n], delta=0.01)

    def test_ks_y_gini(self):
        y = np.array([0, 0, 1, 1])
        m = metricas.resumen_metricas(y, np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertEqual(m["AUC"], 1.0)
        self.assertEqual(m["Gini"], 1.0)
        self.assertEqual(m["KS"], 1.0)

    def test_iv_positivo_en_variable_informativa(self):
        self.assertGreater(valor_informacion(DATOS, "score_buro"), 0.1)


class PruebasScorecard(unittest.TestCase):
    def test_punto_base(self):
        pd_base = 1 / (1 + cfg.ODDS_BASE)
        self.assertAlmostEqual(float(scorecard.pd_a_score(pd_base)), cfg.SCORE_BASE, places=6)

    def test_pdo_duplica_momios(self):
        pd_base = 1 / (1 + cfg.ODDS_BASE)
        mas = scorecard.score_a_pd(cfg.SCORE_BASE + cfg.PDO)
        self.assertAlmostEqual((1 - mas) / mas, 2 * (1 - pd_base) / pd_base, places=6)

    def test_inversa(self):
        p = np.array([0.01, 0.1, 0.5, 0.9])
        np.testing.assert_allclose(scorecard.score_a_pd(scorecard.pd_a_score(p)), p, rtol=1e-6)


class PruebasPerdidaEsperada(unittest.TestCase):
    def test_formula_el(self):
        datos = pd.DataFrame({"id_credito": [1], "producto": ["Auto"], "tipo_garantia": ["Prendaria"],
                              "saldo_actual": [200000.0]})
        el = pe.calcular_el(datos, [0.05], pd.Series([0.40]))
        self.assertAlmostEqual(el["EL"].iloc[0], 0.05 * 0.40 * 200000.0)

    def test_lgd_ponderada(self):
        d = pd.DataFrame({"incumplimiento": [1, 1, 0], "tipo_garantia": ["Aval"] * 3,
                          "saldo_actual": [100.0, 300.0, 50.0], "recuperacion": [50.0, 150.0, np.nan],
                          "lgd_observada": [0.5, 0.5, np.nan]})
        self.assertAlmostEqual(pe.estimar_lgd(d)["lgd"].iloc[0], 0.5)

    def test_ecl_12m_menor_o_igual_a_vida(self):
        d = DATOS.head(200).reset_index(drop=True)
        p = np.full(len(d), 0.08)
        lgd = pd.Series(np.full(len(d), 0.5))
        e12 = pe.ecl_por_horizonte(d, p, lgd, 12)
        vida = pe.ecl_por_horizonte(d, p, lgd, None)
        self.assertTrue((e12 <= vida + 1e-9).all())

    def test_ecl_cero_si_pd_cero(self):
        d = DATOS.head(50).reset_index(drop=True)
        e = pe.ecl_por_horizonte(d, np.zeros(len(d)), pd.Series(np.full(len(d), 0.5)), 12)
        self.assertLess(e.max(), 1e-3)

    def test_etapas(self):
        d = pd.DataFrame({"atrasos_12m": [0, 4, 0]})
        np.testing.assert_array_equal(pe.asignar_etapas(d, [0.02, 0.05, 0.30]), [1, 2, 2])


if __name__ == "__main__":
    unittest.main()
