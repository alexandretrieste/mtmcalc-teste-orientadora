"""Testes do motor clássico da carbamazepina (RF-CBZ-01..04, RF-ALE-10..15).

STATUS: CONFERIDO pelo pesquisador em 2026-12-04.

Regras usadas nas contas:
  Dose_nova = Dose_atual x C_alvo / C_medida
  Equilíbrio após mudança de dose = 5 x t½ máxima, arredondado para cima:
    adulto 5 x 20 h = 100 h / 24 = 4,17 -> 5 dias;  idoso (>= 65) 5 x 50 h = 250 h / 24 = 10,42 -> 11 dias
  Autoindução: < 21 dias recusa; 21 a < 35 dias alerta; >= 35 dias sem alerta
  Faixa-alvo 4–12 mg/L
"""

import pytest

from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.carbamazepina import (
    ajustar_por_nivel, alerta_coleta_vale, alerta_equilibrio, alerta_nao_linearidade, alertas_comedicacao,
    alertas_nivel, conferir_autoinducao, dias_para_equilibrio, dose_proporcional_mg_dia, faixa_etaria,
)


def _codigos(alertas):
    return {a.codigo for a in alertas}


# ---------------------------------------------------------------- RF-CBZ-01, 02

def test_faixa_etaria():
    assert faixa_etaria(18) is False
    assert faixa_etaria(64.9) is False
    assert faixa_etaria(65) is True


@pytest.mark.parametrize("idade", [0, 12, 17.99])
def test_menor_de_18_fora_do_escopo(idade):
    with pytest.raises(ForaDoEscopo):
        faixa_etaria(idade)


@pytest.mark.parametrize("idade", [-1, 200, float("nan")])
def test_idade_impossivel(idade):
    with pytest.raises(ValueError):
        faixa_etaria(idade)


def test_dias_para_equilibrio():
    assert dias_para_equilibrio(idoso=False) == 5
    assert dias_para_equilibrio(idoso=True) == 11


# ---------------------------------------------------------------- RF-CBZ-03

def test_dose_proporcional_aumento():
    # 600 x 8 / 3 = 1600 mg/dia
    assert dose_proporcional_mg_dia(600, 3, 8) == pytest.approx(1600)


def test_dose_proporcional_reducao():
    # 800 x 8 / 14 = 457,1429 mg/dia
    assert dose_proporcional_mg_dia(800, 14, 8) == pytest.approx(457.1429, abs=1e-4)


@pytest.mark.parametrize("dose, medida, alvo", [(0, 6, 8), (600, 0, 8), (600, 6, -1)])
def test_dose_entradas_impossiveis(dose, medida, alvo):
    with pytest.raises(ValueError):
        dose_proporcional_mg_dia(dose, medida, alvo)


# ---------------------------------------------------------------- RF-ALE-10..15

@pytest.mark.parametrize("conc, codigo", [(3.9, "CBZ_ABAIXO"), (12.1, "CBZ_ACIMA")])
def test_alertas_nivel(conc, codigo):
    [a] = alertas_nivel(conc)
    assert (a.codigo, a.nivel) == (codigo, Nivel.ATENCAO)


@pytest.mark.parametrize("conc", [4.0, 8.0, 12.0])
def test_nivel_na_faixa_sem_alerta(conc):
    assert alertas_nivel(conc) == []


def test_autoinducao():
    with pytest.raises(ForaDoEscopo):
        conferir_autoinducao(20.9)
    assert _codigos(conferir_autoinducao(21)) == {"CBZ_AUTOINDUCAO_INCOMPLETA"}
    assert _codigos(conferir_autoinducao(34.9)) == {"CBZ_AUTOINDUCAO_INCOMPLETA"}
    assert conferir_autoinducao(35) == []
    with pytest.raises(ValueError):
        conferir_autoinducao(-1)


def test_equilibrio_adulto_e_idoso():
    assert _codigos(alerta_equilibrio(4.9, idoso=False)) == {"CBZ_FORA_EQUILIBRIO"}
    assert alerta_equilibrio(5, idoso=False) == []
    assert alerta_equilibrio(10.9, idoso=True)[0].nivel is Nivel.CRITICO
    assert alerta_equilibrio(11, idoso=True) == []


def test_coleta_vale():
    assert alerta_coleta_vale(True) == []
    assert _codigos(alerta_coleta_vale(False)) == {"CBZ_COLETA_FORA_VALE"}
    with pytest.raises(TypeError):
        alerta_coleta_vale(None)


def test_nao_linearidade_so_no_aumento():
    assert _codigos(alerta_nao_linearidade(600, 800)) == {"CBZ_NAO_LINEAR"}
    assert alerta_nao_linearidade(800, 600) == []
    assert alerta_nao_linearidade(600, 600) == []


def test_comedicacoes():
    a = alertas_comedicacao({"valproato", "eritromicina", "fenitoina"})
    assert _codigos(a) == {"CBZ_INTERACAO_VALPROATO", "CBZ_INTERACAO_ERITROMICINA", "CBZ_INTERACAO_FENITOINA"}
    assert all(x.nivel is Nivel.ATENCAO for x in a)
    assert alertas_comedicacao(set()) == []


def test_comedicacao_desconhecida_recusada():
    with pytest.raises(ValueError, match="não reconhecida"):
        alertas_comedicacao({"eritromicna"})


# ---------------------------------------------------------------- RF-CBZ-04: fluxo

def test_fluxo_tipico():
    # Adulto 40 anos, 600 mg/dia, nível 6 mg/L no vale, 60 dias de uso, 14 dias desde a mudança, alvo 8.
    # 600 x 8 / 6 = 800 mg/dia (aumento -> alerta de não linearidade)
    r = ajustar_por_nivel(idade_anos=40, dose_atual_mg_dia=600, conc_medida_mg_l=6, conc_alvo_mg_l=8,
                          dias_desde_inicio=60, dias_desde_mudanca=14, coleta_no_vale=True)
    assert r.dose_mg_dia == pytest.approx(800)
    assert r.idoso is False
    assert _codigos(r.alertas) == {"CBZ_NAO_LINEAR", "CBZ_EPOXIDO"}


def test_fluxo_idoso_com_alertas():
    # 70 anos (idoso), 800 mg/dia, nível 14 fora do vale, 28 dias de uso, 7 dias desde a mudança, valproato.
    # 800 x 8 / 14 = 457,1429 mg/dia (redução -> sem alerta de não linearidade)
    r = ajustar_por_nivel(idade_anos=70, dose_atual_mg_dia=800, conc_medida_mg_l=14, conc_alvo_mg_l=8,
                          dias_desde_inicio=28, dias_desde_mudanca=7, coleta_no_vale=False,
                          comedicacoes={"valproato"})
    assert r.dose_mg_dia == pytest.approx(457.1429, abs=1e-4)
    assert _codigos(r.alertas) == {"CBZ_ACIMA", "CBZ_AUTOINDUCAO_INCOMPLETA", "CBZ_FORA_EQUILIBRIO",
                                   "CBZ_COLETA_FORA_VALE", "CBZ_INTERACAO_VALPROATO", "CBZ_EPOXIDO"}


def test_fluxo_recusa_antes_de_21_dias():
    with pytest.raises(ForaDoEscopo):
        ajustar_por_nivel(idade_anos=40, dose_atual_mg_dia=400, conc_medida_mg_l=6, conc_alvo_mg_l=8,
                          dias_desde_inicio=14, dias_desde_mudanca=14, coleta_no_vale=True)


def test_fluxo_alvo_fora_da_faixa():
    r = ajustar_por_nivel(idade_anos=40, dose_atual_mg_dia=600, conc_medida_mg_l=6, conc_alvo_mg_l=13,
                          dias_desde_inicio=60, dias_desde_mudanca=14, coleta_no_vale=True)
    assert "CBZ_ALVO_FORA_FAIXA" in _codigos(r.alertas)
