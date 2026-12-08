"""Testes do motor clássico da digoxina (RF-DIG-01..12, RF-ALE-06..09, RF-ANT-06).

STATUS: CONFERIDO pelo pesquisador em 2026-12-03.

Constantes:
  Koup 1975, Eq. 6: CL(mL/min/1,73 m²) = 1,303 x ClCr_n + Clm; Clm 41 (sem IC) ou 20 (IC)
  Jusko 1974, Eq. 8: V(L/1,73 m²) = 226 + 298 x ClCr_n / (29,1 + ClCr_n)
  Jusko 1974, Eq. 9: SA = 0,060 x peso^0,81
  ClCr_n = ClCr x 1,73 / SA;  mL/min -> L/h: x 0,06
  F: comprimido 0,63; elixir 0,75 (bulas Anvisa).  ln 2 = 0,693147

CASO A: homem, 60 anos, 70 kg, 170 cm (IMC 24,2 -> peso total), creatinina 1,0 mg/dL, sem IC.
  ClCr  = (140 - 60) x 70 / (72 x 1,0) = 5600 / 72 = 77,7778 mL/min
  70^0,81 = 31,2269  ->  SA = 0,060 x 31,2269 = 1,873616 m²
  ClCr_n = 77,7778 x 1,73 / 1,873616 = 71,8160 mL/min/1,73 m²
  CL_n  = 1,303 x 71,8160 + 41 = 134,5762 mL/min/1,73 m²
  CL    = 134,5762 x 1,873616 / 1,73 = 145,7481 mL/min x 0,06 = 8,744884 L/h
  V_n   = 226 + 298 x 71,8160 / (29,1 + 71,8160) = 226 + 212,0691 = 438,0691 L/1,73 m²
  V     = 438,0691 x 1,873616 / 1,73 = 474,4355 L
  t½    = 0,693147 x 474,4355 / 8,744884 = 37,6053 h;  equilíbrio = 5 x 37,6053 / 24 = 7,8344 dias
  Ataque (alvo 0,7, comprimido) = 474,4355 x 0,7 / 0,63 = 527,1505 mcg
  Manutenção (alvo 0,7, 24 h, comprimido) = 8,744884 x 0,7 x 24 / 0,63 = 233,1969 mcg
  Com IC: CL_n = 1,303 x 71,8160 + 20 = 113,5762 -> CL = 113,5762 x 1,873616 / 1,73 x 0,06 = 7,380285 L/h

CASO B: mulher, 70 anos, 100 kg, 160 cm (IMC 39,06 -> peso ideal), creatinina 1,2 mg/dL, com IC.
  Devine (F) = 45,5 + 2,3 x (160 / 2,54 - 60) = 45,5 + 2,3 x 2,99213 = 52,3819 kg
  ClCr  = (140 - 70) x 52,3819 / (72 x 1,2) x 0,85 = 36,0732 mL/min
  52,3819^0,81 = 24,6909  ->  SA = 1,481453 m²
  ClCr_n = 36,0732 x 1,73 / 1,481453 = 42,1253
  CL_n  = 1,303 x 42,1253 + 20 = 74,8892 -> CL = 74,8892 x 1,481453 / 1,73 x 0,06 = 3,847799 L/h
  V_n   = 226 + 298 x 42,1253 / (29,1 + 42,1253) = 402,2482 -> V = 402,2482 x 1,481453 / 1,73 = 344,4578 L
  t½    = 0,693147 x 344,4578 / 3,847799 = 62,0511 h;  equilíbrio = 5 x 62,0511 / 24 = 12,9273 dias
"""

import pytest

from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.antropometria import superficie_corporal_jusko
from mtmcalc.core.digoxina import (
    ajustar_por_nivel, alerta_equilibrio, alerta_potassio, alertas_nivel, biodisponibilidade,
    calcular_apriori, clearance_apriori_l_h, clearance_individual_l_h, conferir_coleta,
    dias_para_equilibrio, dose_ataque_mcg, dose_manutencao_mcg, estimar_apriori, faixa_etaria,
    meia_vida_h, nmol_l_para_ng_ml, peso_calculo_kg, volume_apriori_l,
)

TOL = 1e-4

CASO_A = dict(idade_anos=60, peso_kg=70, altura_cm=170, sexo="M", creatinina_mg_dl=1.0,
              insuficiencia_cardiaca=False)
CASO_B = dict(idade_anos=70, peso_kg=100, altura_cm=160, sexo="F", creatinina_mg_dl=1.2,
              insuficiencia_cardiaca=True)


def _codigos(alertas):
    return {a.codigo for a in alertas}


# ---------------------------------------------------------------- RF-ANT-06

def test_superficie_corporal_jusko():
    # 0,060 x 70^0,81 = 0,060 x 31,2269 = 1,873616
    assert superficie_corporal_jusko(70) == pytest.approx(1.873616, abs=1e-6)


def test_superficie_corporal_peso_impossivel():
    with pytest.raises(ValueError):
        superficie_corporal_jusko(0)


# ---------------------------------------------------------------- RF-DIG-01..03

@pytest.mark.parametrize("idade", [18, 60, 100])
def test_adulto_no_escopo(idade):
    faixa_etaria(idade)


@pytest.mark.parametrize("idade", [0, 10, 17.99])
def test_menor_de_18_fora_do_escopo(idade):
    with pytest.raises(ForaDoEscopo):
        faixa_etaria(idade)


@pytest.mark.parametrize("idade", [-1, 200, float("nan")])
def test_idade_impossivel(idade):
    with pytest.raises(ValueError):
        faixa_etaria(idade)


def test_biodisponibilidade():
    assert biodisponibilidade("comprimido") == 0.63
    assert biodisponibilidade("elixir") == 0.75
    with pytest.raises(ValueError):
        biodisponibilidade("injetavel")


def test_peso_calculo_nao_obeso_usa_peso_total():
    # IMC = 70 / 1,70² = 24,2 < 30
    assert peso_calculo_kg(70, 170, "M") == 70


def test_peso_calculo_obeso_usa_devine():
    # IMC = 100 / 1,60² = 39,06 >= 30 -> Devine (F) 52,3819 kg
    assert peso_calculo_kg(100, 160, "F") == pytest.approx(52.3819, abs=TOL)


def test_peso_calculo_limite_imc_30():
    # 120 / 2,00² = 30,0 (exato) -> obeso -> Devine (M) = 50 + 2,3 x (200/2,54 - 60)
    #   = 50 + 2,3 x 18,74016 = 93,1024 kg
    assert peso_calculo_kg(120, 200, "M") == pytest.approx(93.1024, abs=TOL)
    # 119 / 4 = 29,75 < 30 -> peso total
    assert peso_calculo_kg(119, 200, "M") == 119


# ---------------------------------------------------------------- RF-DIG-04, 05, 09

def test_clearance_apriori_caso_a():
    assert clearance_apriori_l_h(77.7778, 1.873616, False) == pytest.approx(8.744884, abs=TOL)


def test_clearance_apriori_insuficiencia_cardiaca():
    assert clearance_apriori_l_h(77.7778, 1.873616, True) == pytest.approx(7.380285, abs=TOL)


def test_volume_apriori_caso_a():
    assert volume_apriori_l(77.7778, 1.873616) == pytest.approx(474.4355, abs=1e-3)


def test_volume_minimo_em_clcr_quase_zero():
    # ClCr -> 0: V_n -> 226 L/1,73 m²; com SA 1,73: V -> 226 L
    assert volume_apriori_l(1e-9, 1.73) == pytest.approx(226.0, abs=1e-6)


@pytest.mark.parametrize("clcr, sa", [(0, 1.8), (-5, 1.8), (80, 0)])
def test_apriori_entradas_impossiveis(clcr, sa):
    with pytest.raises(ValueError):
        clearance_apriori_l_h(clcr, sa, False)
    with pytest.raises(ValueError):
        volume_apriori_l(clcr, sa)


def test_meia_vida_e_equilibrio():
    t = meia_vida_h(8.744884, 474.4355)
    assert t == pytest.approx(37.6053, abs=TOL)
    assert dias_para_equilibrio(t) == pytest.approx(7.8344, abs=TOL)


def test_estimativa_apriori_caso_a():
    e = estimar_apriori(**CASO_A)
    assert e.peso_calculo_kg == 70
    assert e.clcr_ml_min == pytest.approx(77.7778, abs=TOL)
    assert e.sa_m2 == pytest.approx(1.873616, abs=1e-6)
    assert e.cl_l_h == pytest.approx(8.744884, abs=TOL)
    assert e.volume_l == pytest.approx(474.4355, abs=1e-3)
    assert e.meia_vida_h == pytest.approx(37.6053, abs=TOL)


def test_estimativa_apriori_caso_b_obesa_com_ic():
    e = estimar_apriori(**CASO_B)
    assert e.peso_calculo_kg == pytest.approx(52.3819, abs=TOL)
    assert e.clcr_ml_min == pytest.approx(36.0732, abs=TOL)
    assert e.sa_m2 == pytest.approx(1.481453, abs=1e-6)
    assert e.cl_l_h == pytest.approx(3.847799, abs=TOL)
    assert e.volume_l == pytest.approx(344.4578, abs=1e-3)
    assert e.dias_equilibrio == pytest.approx(12.9273, abs=TOL)


def test_insuficiencia_cardiaca_obrigatoria_booleana():
    with pytest.raises(TypeError):
        estimar_apriori(**{**CASO_A, "insuficiencia_cardiaca": None})


# ---------------------------------------------------------------- RF-DIG-06, 07, 08, 10

def test_dose_ataque():
    # 474,4355 x 0,7 / 0,63 = 527,1505 mcg
    assert dose_ataque_mcg(474.4355, 0.7, 0.63) == pytest.approx(527.1505, abs=1e-3)


def test_dose_ataque_complementar():
    # 474,4355 x (0,7 - 0,3) / 0,63 = 301,2289 mcg
    assert dose_ataque_mcg(474.4355, 0.7, 0.63, 0.3) == pytest.approx(301.2289, abs=1e-3)


def test_dose_ataque_nivel_ja_no_alvo():
    with pytest.raises(ValueError):
        dose_ataque_mcg(474.4355, 0.7, 0.63, 0.8)


def test_dose_manutencao():
    # 8,744884 x 0,7 x 24 / 0,63 = 233,1969 mcg
    assert dose_manutencao_mcg(8.744884, 0.7, 24, 0.63) == pytest.approx(233.1969, abs=1e-3)


def test_clearance_individual():
    # 0,63 x 250 / (24 x 1,2) = 157,5 / 28,8 = 5,46875 L/h
    assert clearance_individual_l_h(250, 24, 1.2, 0.63) == pytest.approx(5.46875, abs=1e-9)


def test_conversao_nmol_l():
    # 1,28 nmol/L / 1,28 = 1,0 ng/mL;  0,64 / 1,28 = 0,5
    assert nmol_l_para_ng_ml(1.28) == pytest.approx(1.0)
    assert nmol_l_para_ng_ml(0.64) == pytest.approx(0.5)


# ---------------------------------------------------------------- RF-ALE-06..09

@pytest.mark.parametrize("conc, codigo, nivel", [
    (1.5, "DIG_CRITICO", Nivel.CRITICO),
    (1.2, "DIG_CRITICO", Nivel.CRITICO),
    (1.19, "DIG_ATENCAO", Nivel.ATENCAO),
    (1.0, "DIG_ATENCAO", Nivel.ATENCAO),
    (0.95, "DIG_ACIMA", Nivel.INFORMATIVO),
    (0.49, "DIG_ABAIXO", Nivel.ATENCAO),
])
def test_alertas_nivel(conc, codigo, nivel):
    [a] = alertas_nivel(conc)
    assert (a.codigo, a.nivel) == (codigo, nivel)


@pytest.mark.parametrize("conc", [0.5, 0.7, 0.9])
def test_nivel_na_faixa_sem_alerta(conc):
    assert alertas_nivel(conc) == []


def test_coleta_antes_de_6h_recusada():
    with pytest.raises(ForaDoEscopo):
        conferir_coleta(5.9)


def test_coleta_entre_6_e_8h_alerta():
    assert _codigos(conferir_coleta(6)) == {"DIG_COLETA_PRECOCE"}
    assert _codigos(conferir_coleta(7.9)) == {"DIG_COLETA_PRECOCE"}


def test_coleta_8h_ou_mais_sem_alerta():
    assert conferir_coleta(8) == []
    assert conferir_coleta(24) == []


def test_potassio():
    assert _codigos(alerta_potassio(3.4)) == {"DIG_HIPOCALEMIA"}
    assert alerta_potassio(3.5) == []
    assert _codigos(alerta_potassio(None)) == {"DIG_POTASSIO_AUSENTE"}
    with pytest.raises(ValueError):
        alerta_potassio(0)


def test_equilibrio():
    assert _codigos(alerta_equilibrio(7, 7.8344)) == {"DIG_FORA_EQUILIBRIO"}
    assert alerta_equilibrio(7.8344, 7.8344) == []
    with pytest.raises(ValueError):
        alerta_equilibrio(-1, 7.8344)


# ---------------------------------------------------------------- RF-DIG-11, 12: fluxos

def test_fluxo_apriori_caso_a():
    r = calcular_apriori(**CASO_A, formulacao="comprimido", intervalo_h=24, conc_alvo_ng_ml=0.7,
                         potassio_mmol_l=4.2)
    assert r.dose_ataque_mcg == pytest.approx(527.1505, abs=1e-2)
    assert r.dose_manutencao_mcg == pytest.approx(233.1969, abs=1e-2)
    assert _codigos(r.alertas) == {"DIG_APRIORI_IMPRECISO", "DIG_MAGNESIO"}


def test_fluxo_apriori_alvo_fora_da_faixa():
    r = calcular_apriori(**CASO_A, formulacao="comprimido", intervalo_h=24, conc_alvo_ng_ml=1.1,
                         potassio_mmol_l=4.2)
    assert "DIG_ALVO_FORA_FAIXA" in _codigos(r.alertas)


def test_fluxo_ajuste_proporcional():
    # Comprimido 250 mcg/24 h, nível 1,2 ng/mL em equilíbrio (10 dias > 7,83), coleta 12 h, alvo 0,7.
    # CL = 0,63 x 250 / (24 x 1,2) = 5,46875 L/h
    # Dose = 5,46875 x 0,7 x 24 / 0,63 = 145,8333 mcg  (= 250 x 0,7 / 1,2)
    r = ajustar_por_nivel(**CASO_A, dose_atual_mcg=250, intervalo_atual_h=24, formulacao_atual="comprimido",
                          conc_medida_ng_ml=1.2, horas_desde_ultima_dose=12, dias_desde_mudanca=10,
                          conc_alvo_ng_ml=0.7, potassio_mmol_l=4.0)
    assert r.cl_l_h == pytest.approx(5.46875, abs=1e-9)
    assert r.dose_mcg == pytest.approx(145.8333, abs=1e-3)
    assert _codigos(r.alertas) == {"DIG_CRITICO", "DIG_MAGNESIO", "DIG_METODO_ANALITICO"}


def test_fluxo_ajuste_troca_para_elixir():
    # Mesmo CL (5,46875 L/h); elixir F 0,75: 5,46875 x 0,7 x 24 / 0,75 = 122,5 mcg
    r = ajustar_por_nivel(**CASO_A, dose_atual_mcg=250, intervalo_atual_h=24, formulacao_atual="comprimido",
                          conc_medida_ng_ml=1.2, horas_desde_ultima_dose=12, dias_desde_mudanca=10,
                          conc_alvo_ng_ml=0.7, formulacao_nova="elixir", potassio_mmol_l=4.0)
    assert r.dose_mcg == pytest.approx(122.5, abs=1e-6)


def test_fluxo_ajuste_alertas_fora_equilibrio_coleta_e_potassio():
    # Caso B: equilíbrio 12,93 dias; nível com 7 dias, coleta 7 h, K+ 3,2.
    r = ajustar_por_nivel(**CASO_B, dose_atual_mcg=125, intervalo_atual_h=24, formulacao_atual="comprimido",
                          conc_medida_ng_ml=0.8, horas_desde_ultima_dose=7, dias_desde_mudanca=7,
                          conc_alvo_ng_ml=0.7, potassio_mmol_l=3.2)
    assert {"DIG_FORA_EQUILIBRIO", "DIG_COLETA_PRECOCE", "DIG_HIPOCALEMIA"} <= _codigos(r.alertas)


def test_fluxo_ajuste_coleta_precoce_recusada():
    with pytest.raises(ForaDoEscopo):
        ajustar_por_nivel(**CASO_A, dose_atual_mcg=250, intervalo_atual_h=24, formulacao_atual="comprimido",
                          conc_medida_ng_ml=1.2, horas_desde_ultima_dose=4, dias_desde_mudanca=10,
                          conc_alvo_ng_ml=0.7)
