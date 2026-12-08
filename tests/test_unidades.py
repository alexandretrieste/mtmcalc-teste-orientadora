"""Testes das conversões de unidade de exames (RF-UNI-01, RF-UNI-02).

STATUS: CONFERIDO pelo pesquisador em 2026-12-07.
"""

import pytest

from mtmcalc.core.unidades import albumina_g_dl_para_g_l, amonia_ug_dl_para_umol_l


@pytest.mark.parametrize("g_dl, esperado", [
    (3.0, 30.0),    # 3,0 × 10 = 30 g/L (limiar do alerta de VPA livre)
    (2.95, 29.5),   # 2,95 × 10 = 29,5 g/L (abaixo do limiar)
    (4.2, 42.0),    # 4,2 × 10 = 42 g/L
])
def test_albumina(g_dl, esperado):
    assert albumina_g_dl_para_g_l(g_dl) == pytest.approx(esperado)


@pytest.mark.parametrize("ug_dl, esperado", [
    (100.0, 58.716),   # 100 × 10 / 17,031 = 1000 / 17,031 = 58,716
    (216.0, 126.828),  # 2160 / 17,031 = 126,83  → PNCQ 2025: 216 µg/dL = 127 µmol/L
    (300.0, 176.149),  # 3000 / 17,031 = 176,15  → PNCQ 2025: 300 µg/dL = 176 µmol/L
    (144.8, 85.022),   # 1448 / 17,031 = 85,02   → logo acima do limiar crítico de 85 µmol/L do VPA
])
def test_amonia(ug_dl, esperado):
    assert amonia_ug_dl_para_umol_l(ug_dl) == pytest.approx(esperado, abs=0.001)


def test_amonia_concorda_com_pncq():
    # pares publicados pelo PNCQ 2025 (arredondados ao inteiro)
    assert round(amonia_ug_dl_para_umol_l(216)) == 127
    assert round(amonia_ug_dl_para_umol_l(300)) == 176


@pytest.mark.parametrize("funcao", [albumina_g_dl_para_g_l, amonia_ug_dl_para_umol_l])
@pytest.mark.parametrize("valor", [0, -1, float("nan"), float("inf")])
def test_valores_impossiveis(funcao, valor):
    with pytest.raises(ValueError):
        funcao(valor)
