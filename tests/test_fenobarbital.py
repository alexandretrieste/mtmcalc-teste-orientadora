"""Testes do motor clássico do fenobarbital.

STATUS: CONFERIDO pelo pesquisador em 2026-12-02.

Constantes usadas nas contas:
  S (sódico) = 200 / 219 = 0,913242     F (oral) = 0,949     F (IV, IM) = 1,0
  ln 2 = 0,693147
"""

import pytest

from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.fenobarbital import (
    PARAMETROS, FaixaEtaria, ajustar_por_nivel, alerta_equilibrio, alertas_comedicacao, alertas_nivel,
    calcular_ataque, clearance_individual_l_h, dose_ataque_mg, dose_manutencao_mg, faixa_etaria,
    fator_fs, meia_vida_h, volume_distribuicao_l_kg,
)

S_SODICO = 200 / 219


# ---------------------------------------------------------------- faixa etária (RF-FNB-01)

@pytest.mark.parametrize("idade", [18, 40, 90])
def test_adulto_no_escopo(idade):
    assert faixa_etaria(idade) == FaixaEtaria.ADULTO


@pytest.mark.parametrize("idade", [0, 0.05, 10, 17.99])
def test_menor_de_18_fora_do_escopo(idade):
    with pytest.raises(ForaDoEscopo):
        faixa_etaria(idade)


@pytest.mark.parametrize("idade", [-1, 200, float("nan")])
def test_idade_impossivel(idade):
    with pytest.raises(ValueError):
        faixa_etaria(idade)


# ---------------------------------------------------------------- Vd (RF-FNB-09)

def test_vd_padrao_adulto():
    assert volume_distribuicao_l_kg(FaixaEtaria.ADULTO) == 0.60


def test_vd_adulto_ajustavel_dentro_da_faixa():
    assert volume_distribuicao_l_kg(FaixaEtaria.ADULTO, 0.54) == 0.54
    assert volume_distribuicao_l_kg(FaixaEtaria.ADULTO, 0.73) == 0.73


@pytest.mark.parametrize("vd", [0.53, 0.74])
def test_vd_fora_da_faixa_e_recusado(vd):
    with pytest.raises(ForaDoEscopo):
        volume_distribuicao_l_kg(FaixaEtaria.ADULTO, vd)


def test_dias_para_equilibrio_adulto():
    # 5 x 150 h = 750 h = 31,25 dias -> 32
    assert PARAMETROS[FaixaEtaria.ADULTO].dias_para_equilibrio == 32


# ---------------------------------------------------------------- F x S (RF-FNB-02)

@pytest.mark.parametrize(
    "via, formulacao, esperado",
    [
        ("iv", "sodico", 0.913242),     # 1,0 x 200/219
        ("im", "sodico", 0.913242),     # 1,0 x 200/219
        ("oral", "base", 0.949),        # 0,949 x 1,0
        ("oral", "sodico", 0.866667),   # 0,949 x 0,913242
        ("iv", "base", 1.0),
    ],
)
def test_fator_fs(via, formulacao, esperado):
    assert fator_fs(via, formulacao) == pytest.approx(esperado, abs=1e-5)


def test_via_invalida():
    with pytest.raises(ValueError):
        fator_fs("retal", "base")


# ---------------------------------------------------------------- dose de ataque (RF-FNB-03)

@pytest.mark.parametrize(
    "peso, vd, alvo, fs, atual, esperado",
    [
        # adulto 70 kg, Vd 0,60, alvo 20, IV sódico:
        # 0,60 x 70 = 42 L; 42 x 20 = 840 mg; 840 / 0,913242 = 919,80 mg de sal
        (70, 0.60, 20, S_SODICO, 0, 919.80),
        # complementar: nível atual 10 -> 42 x (20 - 10) = 420 mg; 420 / 0,913242 = 459,90 mg
        (70, 0.60, 20, S_SODICO, 10, 459.90),
        # adulto oral base: 840 / 0,949 = 885,14 mg
        (70, 0.60, 20, 0.949, 0, 885.14),
        # adulto 90 kg, Vd 0,73 (limite superior), alvo 25, IV sódico:
        # 0,73 x 90 = 65,7 L; 65,7 x 25 = 1642,5 mg; 1642,5 / 0,913242 = 1798,54 mg
        (90, 0.73, 25, S_SODICO, 0, 1798.54),
    ],
)
def test_dose_ataque(peso, vd, alvo, fs, atual, esperado):
    assert dose_ataque_mg(peso, vd, alvo, fs, atual) == pytest.approx(esperado, abs=0.01)


def test_ataque_nao_se_aplica_se_nivel_ja_no_alvo():
    with pytest.raises(ValueError):
        dose_ataque_mg(70, 0.6, 20, 1.0, conc_atual_mg_l=20)


def test_calcular_ataque_completo_adulto():
    r = calcular_ataque(idade_anos=40, peso_kg=70, conc_alvo_mg_l=20, via="iv", formulacao="sodico")
    assert r.faixa == FaixaEtaria.ADULTO and r.vd_l_kg == 0.60
    assert r.dose_mg == pytest.approx(919.80, abs=0.01)
    # 919,80 / 70 = 13,14 mg/kg (dentro dos 10–20 mg/kg usuais de Trinka 2023)
    assert r.dose_mg_kg == pytest.approx(13.14, abs=0.01)
    assert r.alertas == []


# ---------------------------------------------------------------- CL, manutenção, t½ (RF-FNB-04..06)

def test_clearance_individual():
    # 100 mg/dia oral base, Css 12 mg/L: CL = 0,949 x 100 / 24 / 12 = 94,9 / 288 = 0,329514 L/h
    assert clearance_individual_l_h(100, 24, 12, 0.949) == pytest.approx(0.329514, abs=1e-6)


def test_dose_manutencao_equivale_ao_ajuste_proporcional():
    # mesma via/formulação/intervalo: 0,329514 x 20 x 24 / 0,949 = 166,67 mg (= 100 x 20/12)
    assert dose_manutencao_mg(0.329514, 20, 24, 0.949) == pytest.approx(166.67, abs=0.01)


def test_dose_manutencao_com_troca_para_iv_sodico():
    # 0,329514 x 20 x 24 = 158,167 mg; / 0,913242 = 173,19 mg de sal
    assert dose_manutencao_mg(0.329514, 20, 24, S_SODICO) == pytest.approx(173.19, abs=0.01)


def test_meia_vida():
    # V = 0,60 x 70 = 42 L; t½ = 0,693147 x 42 / 0,329514 = 88,35 h
    assert meia_vida_h(0.329514, 42) == pytest.approx(88.35, abs=0.01)


@pytest.mark.parametrize("args", [(0, 24, 12, 1), (100, 0, 12, 1), (100, 24, 0, 1), (100, 24, 12, 0)])
def test_clearance_entradas_impossiveis(args):
    with pytest.raises(ValueError):
        clearance_individual_l_h(*args)


# ---------------------------------------------------------------- alertas (RF-ALE-02..04)

@pytest.mark.parametrize(
    "conc, codigo",
    [(14.9, "FNB_ABAIXO"), (15, None), (40, None), (40.1, "FNB_ACIMA"), (70, "FNB_ACIMA"), (70.1, "FNB_TOXICO")],
)
def test_alertas_nivel(conc, codigo):
    alertas = alertas_nivel(conc, (15, 40))
    assert [a.codigo for a in alertas] == ([codigo] if codigo else [])


def test_toxico_e_critico():
    assert alertas_nivel(75, (15, 40))[0].nivel == Nivel.CRITICO


@pytest.mark.parametrize(
    "faixa, dias, dispara",
    [(FaixaEtaria.ADULTO, 0, True), (FaixaEtaria.ADULTO, 31, True), (FaixaEtaria.ADULTO, 32, False)],
)
def test_alerta_equilibrio(faixa, dias, dispara):
    assert bool(alerta_equilibrio(faixa, dias)) is dispara


def test_alerta_comedicacao():
    codigos = [a.codigo for a in alertas_comedicacao({"valproato", "fenitoina", "levetiracetam"})]
    assert codigos == ["FNB_INTERACAO_FENITOINA", "FNB_INTERACAO_VALPROATO"]


# ---------------------------------------------------------------- fluxo completo (RF-FNB-08)

def test_ajuste_completo_em_equilibrio_sem_alertas_de_risco():
    r = ajustar_por_nivel(idade_anos=40, peso_kg=70, dose_atual_mg=100, intervalo_atual_h=24,
                          via_atual="oral", formulacao_atual="base", conc_medida_mg_l=12,
                          dias_desde_mudanca=40, conc_alvo_mg_l=20)
    assert r.cl_l_h == pytest.approx(0.329514, abs=1e-6)
    assert r.dose_mg == pytest.approx(166.67, abs=0.01)
    assert r.meia_vida_h == pytest.approx(88.35, abs=0.01)
    assert [a.codigo for a in r.alertas] == ["FNB_ABAIXO"]   # 12 < 15


def test_ajuste_fora_do_equilibrio_com_valproato_e_troca_de_via():
    r = ajustar_por_nivel(idade_anos=40, peso_kg=70, dose_atual_mg=100, intervalo_atual_h=24,
                          via_atual="oral", formulacao_atual="base", conc_medida_mg_l=12,
                          dias_desde_mudanca=10, conc_alvo_mg_l=20, via_nova="iv", formulacao_nova="sodico",
                          comedicacoes={"valproato"})
    assert r.dose_mg == pytest.approx(173.19, abs=0.01)
    codigos = {a.codigo for a in r.alertas}
    assert codigos == {"FNB_ABAIXO", "FNB_FORA_EQUILIBRIO", "FNB_INTERACAO_VALPROATO"}


def test_alvo_fora_da_faixa_gera_alerta():
    r = calcular_ataque(idade_anos=40, peso_kg=70, conc_alvo_mg_l=45, via="iv", formulacao="sodico")
    assert [a.codigo for a in r.alertas] == ["FNB_ALVO_FORA_FAIXA"]
