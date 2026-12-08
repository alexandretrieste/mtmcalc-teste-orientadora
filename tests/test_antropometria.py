"""Testes de antropometria.

Valores esperados calculados à mão a partir das fórmulas publicadas (contas
nos comentários). STATUS: CONFERIDO pelo pesquisador em 2026-12-03.
"""

import pytest

from mtmcalc.core.antropometria import imc, peso_ajustado, peso_ideal, peso_ideal_brower, peso_magro


def test_imc():
    # 70 / 1,70² = 70 / 2,89 = 24,22
    assert imc(70, 170) == pytest.approx(24.2215, abs=1e-3)


@pytest.mark.parametrize(
    "altura, sexo, esperado",
    [
        # 170 cm = 66,929 pol -> 50 + 2,3 x 6,929 = 65,94
        (170, "M", 65.937),
        # 45,5 + 2,3 x 6,929 = 61,44
        (170, "F", 61.437),
        # 180 cm = 70,866 pol -> 50 + 2,3 x 10,866 = 74,99
        (180, "M", 74.992),
        # 152,4 cm = 60 pol exatos -> valor base
        (152.4, "M", 50.0),
    ],
)
def test_peso_ideal_devine(altura, sexo, esperado):
    assert peso_ideal(altura, sexo) == pytest.approx(esperado, abs=1e-2)


def test_peso_ajustado_obeso():
    # IBW 65,94; TBW 120 -> 65,94 + 0,4 x (120 - 65,94) = 87,56
    assert peso_ajustado(120, 170, "M") == pytest.approx(87.562, abs=1e-2)


@pytest.mark.parametrize(
    "sexo, esperado",
    [
        # 9270 x 70 / (6680 + 216 x 24,2215) = 648900 / 11911,85 = 54,48
        ("M", 54.475),
        # 9270 x 70 / (8780 + 244 x 24,2215) = 648900 / 14690,03 = 44,17
        ("F", 44.173),
    ],
)
def test_peso_magro_janmahasatian(sexo, esperado):
    assert peso_magro(70, 170, sexo) == pytest.approx(esperado, abs=1e-2)


@pytest.mark.parametrize("peso, altura", [(0, 170), (-70, 170), (70, 0), (float("nan"), 170)])
def test_entradas_impossiveis_sao_rejeitadas(peso, altura):
    with pytest.raises(ValueError):
        imc(peso, altura)


def test_sexo_invalido():
    with pytest.raises(ValueError):
        peso_ideal(170, "X")


def test_altura_que_zera_peso_ideal():
    with pytest.raises(ValueError):
        peso_ideal(50, "F")


# RF-ANT-05 — Brower/ARDS Network (STATUS: CONFERIDO pelo pesquisador em 2026-12-03)
@pytest.mark.parametrize(
    "altura, sexo, esperado",
    [
        # M 175 cm: 50 + 0,91 x (175 - 152,4) = 50 + 0,91 x 22,6 = 50 + 20,566 = 70,566 kg
        (175, "M", 70.566),
        # F 160 cm: 45,5 + 0,91 x (160 - 152,4) = 45,5 + 0,91 x 7,6 = 45,5 + 6,916 = 52,416 kg
        (160, "F", 52.416),
        # Altura de referência 152,4 cm: só a constante
        (152.4, "M", 50.0),
    ],
)
def test_peso_ideal_brower(altura, sexo, esperado):
    assert peso_ideal_brower(altura, sexo) == pytest.approx(esperado, abs=1e-9)


def test_brower_proximo_de_devine():
    # Mesma ideia de Devine em cm (0,91 vs 0,9055 kg/cm): diferença < 0,2 kg até 190 cm.
    assert abs(peso_ideal_brower(190, "M") - peso_ideal(190, "M")) < 0.2


def test_brower_entradas_impossiveis():
    with pytest.raises(ValueError):
        peso_ideal_brower(0, "M")
    with pytest.raises(ValueError):
        peso_ideal_brower(100, "F")  # 45,5 + 0,91 x (-52,4) = -2,184 -> não positivo
    with pytest.raises(ValueError):
        peso_ideal_brower(170, "X")
