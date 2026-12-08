"""Testes de função renal.

Valores esperados calculados à mão (contas nos comentários).
STATUS: CONFERIDO pelo pesquisador em 2026-12-03.
"""

import pytest

from mtmcalc.core.funcao_renal import cockcroft_gault, creatinina_umol_para_mg_dl


@pytest.mark.parametrize(
    "idade, peso, scr, sexo, esperado",
    [
        # (140 - 60) x 70 / (72 x 1,0) = 5600 / 72 = 77,78
        (60, 70, 1.0, "M", 77.778),
        # 77,78 x 0,85 = 66,11
        (60, 70, 1.0, "F", 66.111),
        # (140 - 80) x 60 / (72 x 1,5) = 3600 / 108 = 33,33
        (80, 60, 1.5, "M", 33.333),
    ],
)
def test_cockcroft_gault(idade, peso, scr, sexo, esperado):
    assert cockcroft_gault(idade, peso, scr, sexo) == pytest.approx(esperado, abs=1e-2)


def test_conversao_creatinina():
    assert creatinina_umol_para_mg_dl(88.42) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "idade, peso, scr",
    [(60, 70, 0), (60, 0, 1.0), (0, 70, 1.0), (150, 70, 1.0), (60, 70, -1)],
)
def test_entradas_impossiveis(idade, peso, scr):
    with pytest.raises(ValueError):
        cockcroft_gault(idade, peso, scr, "M")
