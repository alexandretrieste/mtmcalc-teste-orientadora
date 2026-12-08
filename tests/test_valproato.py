"""Testes do motor clássico do ácido valproico (RF-VPA-01..05, RF-ALE-16..24).

STATUS: CONFERIDO pelo pesquisador em 2026-12-04.

Regras usadas nas contas:
  Dose_nova = Dose_atual x C_alvo / C_medida
  Equilíbrio após mudança de dose = 5 x 20 h = 100 h / 24 = 4,17 -> 5 dias (arredonda para cima)
  Conversão: mg/L = µmol/L / 6,93
  Total: < 50 atenção; 50–100 sem alerta; > 100 atenção; >= 120 crítico
  Não linearidade: aumento de dose com total >= 60 mg/L
  Medir livre se: albumina < 30 g/L, TFGe < 50, idade >= 65, hepatopatia crônica, deslocador
  Livre medido: > 12 crítico; < 4 informativo
  Amônia: > 85 µmol/L crítico
"""

import pytest

from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.valproato import (
    ajustar_por_nivel, alerta_amonia, alerta_coleta_vale, alerta_equilibrio, alerta_nao_linearidade,
    alerta_suspeita_toxicidade, alertas_comedicacao, alertas_fracao_livre, alertas_nivel_livre,
    alertas_nivel_total, dias_para_equilibrio, dose_proporcional_mg_dia, faixa_etaria, umol_l_para_mg_l,
)


def _codigos(alertas):
    return {a.codigo for a in alertas}


def _fracao_livre(**kw):
    base = dict(idoso=False, albumina_g_l=40, tfge_ml_min=None, hepatopatia_cronica=False,
                comedicacoes=set(), conc_livre_mg_l=None)
    return alertas_fracao_livre(**{**base, **kw})


# ---------------------------------------------------------------- RF-VPA-01, 02, 04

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
    assert dias_para_equilibrio() == 5


def test_conversao_umol_l():
    # 693 / 6,93 = 100 mg/L;  346 / 6,93 = 49,9278 mg/L
    assert umol_l_para_mg_l(693) == pytest.approx(100)
    assert umol_l_para_mg_l(346) == pytest.approx(49.9278, abs=1e-4)
    with pytest.raises(ValueError):
        umol_l_para_mg_l(0)


# ---------------------------------------------------------------- RF-VPA-03

def test_dose_proporcional_aumento():
    # 1000 x 75 / 40 = 1875 mg/dia
    assert dose_proporcional_mg_dia(1000, 40, 75) == pytest.approx(1875)


def test_dose_proporcional_reducao():
    # 1500 x 75 / 110 = 1022,7273 mg/dia
    assert dose_proporcional_mg_dia(1500, 110, 75) == pytest.approx(1022.7273, abs=1e-4)


@pytest.mark.parametrize("dose, medida, alvo", [(0, 60, 75), (1000, 0, 75), (1000, 60, -1)])
def test_dose_entradas_impossiveis(dose, medida, alvo):
    with pytest.raises(ValueError):
        dose_proporcional_mg_dia(dose, medida, alvo)


# ---------------------------------------------------------------- RF-ALE-16 nível total

@pytest.mark.parametrize("conc, codigo, nivel", [
    (49.9, "VPA_TOTAL_ABAIXO", Nivel.ATENCAO),
    (100.1, "VPA_TOTAL_ACIMA", Nivel.ATENCAO),
    (119.9, "VPA_TOTAL_ACIMA", Nivel.ATENCAO),
    (120, "VPA_TOTAL_CRITICO", Nivel.CRITICO),
])
def test_alertas_nivel_total(conc, codigo, nivel):
    [a] = alertas_nivel_total(conc)
    assert (a.codigo, a.nivel) == (codigo, nivel)


@pytest.mark.parametrize("conc", [50, 75, 100])
def test_nivel_total_na_faixa_sem_alerta(conc):
    assert alertas_nivel_total(conc) == []


# ---------------------------------------------------------------- RF-ALE-17, 18, 19

def test_equilibrio():
    assert alerta_equilibrio(4.9)[0].nivel is Nivel.CRITICO
    assert alerta_equilibrio(5) == []
    with pytest.raises(ValueError):
        alerta_equilibrio(-1)


def test_coleta_vale():
    assert alerta_coleta_vale(True) == []
    assert _codigos(alerta_coleta_vale(False)) == {"VPA_COLETA_FORA_VALE"}
    with pytest.raises(TypeError):
        alerta_coleta_vale(None)


def test_nao_linearidade():
    assert _codigos(alerta_nao_linearidade(60, 1000, 1200)) == {"VPA_NAO_LINEAR"}   # limite: 60 dispara
    assert alerta_nao_linearidade(59.9, 1000, 1200) == []                           # abaixo de 60
    assert alerta_nao_linearidade(80, 1200, 1000) == []                             # redução
    assert alerta_nao_linearidade(80, 1000, 1000) == []                             # sem mudança


# ---------------------------------------------------------------- RF-ALE-20 fração livre

def test_sem_fator_de_risco_sem_alerta():
    assert _fracao_livre() == []
    # limites que NÃO disparam: albumina 30, TFGe 50
    assert _fracao_livre(albumina_g_l=30, tfge_ml_min=50) == []


# Trechos alterados em 2026-12-07 (RF-ALE-36/37): vírgula decimal e nome acentuado na mensagem;
# só o texto mudou, os limiares conferidos são os mesmos. Texto conferido em 2026-12-07.
@pytest.mark.parametrize("kw, trecho", [
    (dict(albumina_g_l=29.9), "albumina 29,9 g/L"),
    (dict(tfge_ml_min=49.9), "TFGe 49,9"),
    (dict(idoso=True), "idade >= 65"),
    (dict(hepatopatia_cronica=True), "hepatopatia crônica"),
    (dict(comedicacoes={"aas"}), "uso de AAS (ácido acetilsalicílico)"),
])
def test_fator_de_risco_recomenda_medir_livre(kw, trecho):
    [a] = _fracao_livre(**kw)
    assert (a.codigo, a.nivel) == ("VPA_MEDIR_LIVRE", Nivel.ATENCAO)
    assert trecho in a.mensagem


def test_livre_ja_medido_nao_recomenda_de_novo():
    assert _fracao_livre(albumina_g_l=25, conc_livre_mg_l=8) == []


def test_albumina_nao_informada():
    assert _codigos(_fracao_livre(albumina_g_l=None)) == {"VPA_ALBUMINA_NAO_INFORMADA"}


def test_fracao_livre_entradas_impossiveis():
    with pytest.raises(ValueError):
        _fracao_livre(albumina_g_l=0)
    with pytest.raises(ValueError):
        _fracao_livre(tfge_ml_min=-5)
    with pytest.raises(TypeError):
        _fracao_livre(hepatopatia_cronica=None)


# ---------------------------------------------------------------- RF-ALE-21, 22, 23

def test_nivel_livre():
    assert alertas_nivel_livre(None) == []
    assert alertas_nivel_livre(4) == []
    assert alertas_nivel_livre(12) == []
    [a] = alertas_nivel_livre(12.1)
    assert (a.codigo, a.nivel) == ("VPA_LIVRE_ACIMA", Nivel.CRITICO)
    [b] = alertas_nivel_livre(3.9)
    assert (b.codigo, b.nivel) == ("VPA_LIVRE_ABAIXO", Nivel.INFORMATIVO)
    with pytest.raises(ValueError):
        alertas_nivel_livre(0)


def test_amonia():
    assert alerta_amonia(None) == []
    assert alerta_amonia(85) == []
    [a] = alerta_amonia(85.1)
    assert (a.codigo, a.nivel) == ("VPA_AMONIA_ALTA", Nivel.CRITICO)
    with pytest.raises(ValueError):
        alerta_amonia(-1)


def test_suspeita_toxicidade():
    assert alerta_suspeita_toxicidade(False, None, None) == []
    [a] = alerta_suspeita_toxicidade(True, None, None)
    assert "VPA livre e amônia" in a.mensagem
    [b] = alerta_suspeita_toxicidade(True, 8, None)
    assert "medir amônia" in b.mensagem
    assert alerta_suspeita_toxicidade(True, 8, 40) == []
    with pytest.raises(TypeError):
        alerta_suspeita_toxicidade(None, None, None)


# ---------------------------------------------------------------- RF-ALE-24 comedicação

def test_comedicacoes():
    a = alertas_comedicacao({"meropenem", "fenitoina", "sertralina", "aas"})
    assert _codigos(a) == {"VPA_INTERACAO_CARBAPENEMICO", "VPA_INTERACAO_FENITOINA",
                           "VPA_INTERACAO_SERTRALINA", "VPA_INTERACAO_AAS"}
    assert all(x.nivel is Nivel.ATENCAO for x in a)
    assert alertas_comedicacao(set()) == []


def test_comedicacao_desconhecida_recusada():
    with pytest.raises(ValueError, match="não reconhecida"):
        alertas_comedicacao({"meropenen"})


# ---------------------------------------------------------------- RF-VPA-05: fluxo

def test_fluxo_tipico():
    # Adulto 40 anos, 1000 mg/dia, total 40 mg/L no vale, 10 dias desde a mudança, alvo 75,
    # albumina 40 g/L, sem fatores de risco.
    # 1000 x 75 / 40 = 1875 mg/dia. Aumento, mas total 40 < 60 -> sem alerta de não linearidade.
    r = ajustar_por_nivel(idade_anos=40, dose_atual_mg_dia=1000, conc_medida_mg_l=40, conc_alvo_mg_l=75,
                          dias_desde_mudanca=10, coleta_no_vale=True, albumina_g_l=40,
                          hepatopatia_cronica=False, suspeita_toxicidade=False)
    assert r.dose_mg_dia == pytest.approx(1875)
    assert r.idoso is False
    assert _codigos(r.alertas) == {"VPA_TOTAL_ABAIXO"}


def test_fluxo_aumento_com_saturacao():
    # 1000 mg/dia, total 60 mg/L, alvo 80 -> 1000 x 80 / 60 = 1333,3333 mg/dia (aumento com total >= 60).
    r = ajustar_por_nivel(idade_anos=40, dose_atual_mg_dia=1000, conc_medida_mg_l=60, conc_alvo_mg_l=80,
                          dias_desde_mudanca=10, coleta_no_vale=True, albumina_g_l=40,
                          hepatopatia_cronica=False, suspeita_toxicidade=False)
    assert r.dose_mg_dia == pytest.approx(1333.3333, abs=1e-4)
    assert _codigos(r.alertas) == {"VPA_NAO_LINEAR"}


def test_fluxo_idoso_hipoalbuminemia_livre_toxico():
    # 72 anos (idoso), 1500 mg/dia, total 70 mg/L (na faixa) no vale, 14 dias desde a mudança,
    # albumina 25 g/L, VPA livre medido 15 mg/L, amônia 95 µmol/L, suspeita de toxicidade, alvo 60.
    # 1500 x 60 / 70 = 1285,7143 mg/dia (redução).
    # Livre já medido -> sem VPA_MEDIR_LIVRE; amônia e livre medidos -> sem VPA_SUSPEITA_TOXICIDADE.
    r = ajustar_por_nivel(idade_anos=72, dose_atual_mg_dia=1500, conc_medida_mg_l=70, conc_alvo_mg_l=60,
                          dias_desde_mudanca=14, coleta_no_vale=True, albumina_g_l=25,
                          hepatopatia_cronica=False, suspeita_toxicidade=True, conc_livre_mg_l=15,
                          amonia_umol_l=95)
    assert r.dose_mg_dia == pytest.approx(1285.7143, abs=1e-4)
    assert r.idoso is True
    assert _codigos(r.alertas) == {"VPA_LIVRE_ACIMA", "VPA_AMONIA_ALTA"}


def test_fluxo_varios_alertas():
    # 50 anos, 2000 mg/dia, total 125 mg/L fora do vale, 3 dias desde a mudança, albumina não informada,
    # TFGe 40, meropenem, suspeita de toxicidade sem livre nem amônia, alvo 110 (fora da faixa).
    # 2000 x 110 / 125 = 1760 mg/dia (redução).
    r = ajustar_por_nivel(idade_anos=50, dose_atual_mg_dia=2000, conc_medida_mg_l=125, conc_alvo_mg_l=110,
                          dias_desde_mudanca=3, coleta_no_vale=False, albumina_g_l=None,
                          hepatopatia_cronica=False, suspeita_toxicidade=True, tfge_ml_min=40,
                          comedicacoes={"meropenem"})
    assert r.dose_mg_dia == pytest.approx(1760)
    assert _codigos(r.alertas) == {"VPA_TOTAL_CRITICO", "VPA_FORA_EQUILIBRIO", "VPA_COLETA_FORA_VALE",
                                   "VPA_ALBUMINA_NAO_INFORMADA", "VPA_MEDIR_LIVRE", "VPA_SUSPEITA_TOXICIDADE",
                                   "VPA_INTERACAO_CARBAPENEMICO", "VPA_ALVO_FORA_FAIXA"}


def test_fluxo_menor_de_18_recusado():
    with pytest.raises(ForaDoEscopo):
        ajustar_por_nivel(idade_anos=16, dose_atual_mg_dia=1000, conc_medida_mg_l=60, conc_alvo_mg_l=75,
                          dias_desde_mudanca=10, coleta_no_vale=True, albumina_g_l=40,
                          hepatopatia_cronica=False, suspeita_toxicidade=False)
