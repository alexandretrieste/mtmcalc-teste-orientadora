"""Testes da vancomicina bayesiana (prior de Colin et al., 2019).

STATUS: CONFERIDO pelo pesquisador em 2026-12-04.

A ficha do Colin foi validada pela orientadora em 2026-12-04; os testes usam a
ficha real (test_ficha_real_validada) e conferem que uma ficha em rascunho é recusada.
"""

import copy
from pathlib import Path

import pytest
import yaml

from mtmcalc.core import vancomicina_map as vm
from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.map_bayesiano import Coleta, Dose
from mtmcalc.core.map_bayesiano_2cpt import concentracao_2cpt_mg_l

FICHA = yaml.safe_load((Path(__file__).parent.parent / "priors" / "vancomicina_colin2019.yaml")
                       .read_text(encoding="utf-8"))


@pytest.fixture
def ficha_teste():
    return copy.deepcopy(FICHA)


def test_ficha_real_validada():
    assert FICHA["status"] == "validado"
    assert FICHA["ficha"]["conferido_por"] and FICHA["ficha"]["data_conferencia"]


def test_ficha_rascunho_e_recusada(ficha_teste):
    ficha_teste["status"] = "rascunho"
    with pytest.raises(ValueError, match="não está liberada"):
        vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica=False)


def test_outra_ficha_e_recusada(ficha_teste):
    ficha_teste["id"] = "outra"
    with pytest.raises(ValueError, match="só a ficha"):
        vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica=False)


def test_creatinina_padrao_35_anos():
    # PMA = 35 + 40/52 = 35,7692 anos; log10(35,7692) = 1,553509
    # ln SCRstd = −1,22839 + 1,553509 × 0,67190 + 6,27017 × e^(−3,10940 × 35,77) ≈ −1,22839 + 1,043803 + 0 = −0,184587
    # SCRstd = e^−0,184587 = 0,83145 mg/dL (resumo do artigo: paciente de referência com 0,83)
    assert vm.creatinina_padrao_mg_dl(vm.idade_pos_menstrual_anos(35)) == pytest.approx(0.83145, abs=1e-5)


def test_paciente_de_referencia_do_resumo(ficha_teste):
    # CASO PUBLICADO (Colin 2019, resumo): 35 anos, 70 kg, SCR 0,83 mg/dL →
    # V1 42,9 L, V2 41,7 L, CL 4,10 L/h, Q2 3,22 L/h.
    # Conta: FDecline = 1/(1 + (35,7692/61,6)^2,24) = 1/(1 + 0,29597) = 0,77164; FMat ≈ 1;
    # FSCR = e^(−0,649 × (0,83 − 0,83145)) = 1,00094; CL = 5,31 × 0,77164 × 1,00094 = 4,101
    p = vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica=False)
    assert p.v1_l == pytest.approx(42.9)
    assert p.v2_l == pytest.approx(41.7)
    assert p.cl_l_h == pytest.approx(4.10, abs=0.005)
    assert p.q_l_h == pytest.approx(3.22)


def test_idoso_com_creatinina_alta(ficha_teste):
    # 75 anos, 80 kg, SCR 1,2 mg/dL:
    # PMA = 75,7692; SCRstd = e^(−1,22839 + 1,879502 × 0,67190) = e^0,034447 = 1,03505
    # FDecline = 1/(1 + (75,7692/61,6)^2,24) = 1/(1 + 1,59003) = 0,38610
    # FSCR = e^(−0,649 × (1,2 − 1,03505)) = e^−0,107053 = 0,89848
    # V1 = 42,9 × 80/70 = 49,0286 ; (V1/42,9)^0,75 = 1,142857^0,75 = 1,105334
    # CL = 5,31 × 1,105334 × 0,38610 × 0,89848 = 2,0361 L/h ; Q2 = 3,22 × 1,105334 = 3,5592 L/h
    p = vm.prior_colin(ficha_teste, idade_anos=75, peso_kg=80, creatinina_mg_dl=1.2, neoplasia_hematologica=False)
    assert p.v1_l == pytest.approx(49.0286, abs=1e-4)
    assert p.cl_l_h == pytest.approx(2.0361, abs=1e-3)
    assert p.q_l_h == pytest.approx(3.5592, abs=1e-3)


def test_neoplasia_hematologica_aumenta_cl(ficha_teste):
    # × (1 + 0,294): 4,101 × 1,294 = 5,307 L/h
    p = vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica=True)
    assert p.cl_l_h == pytest.approx(5.307, abs=0.005)
    with pytest.raises(TypeError):
        vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica="não")


def test_prior_variabilidade_e_erro(ficha_teste):
    p = vm.prior_colin(ficha_teste, idade_anos=35, peso_kg=70, creatinina_mg_dl=0.83, neoplasia_hematologica=False)
    assert (p.omega2_cl, p.omega2_v1, p.omega2_q, p.omega2_v2) == (0.0749, 0.0721, 0.0, 0.672)
    assert p.sigma_prop == pytest.approx(0.2145, abs=1e-4)       # √0,046 (Tabela 3: 21,5%)
    assert p.sigma_adit_mg_l == pytest.approx(1.2329, abs=1e-4)  # √1,52  (Tabela 3: 1,23)


def _estimar(ficha, coletas, doses, **mudanca):
    entradas = dict(dados_ficha=ficha, idade_anos=75, peso_kg=80, creatinina_mg_dl=1.2,
                    neoplasia_hematologica=False, doses=doses, coletas=coletas, dose_diaria_mg=2000,
                    auc_alvo_mg_h_l=500)
    return vm.estimar_map_vancomicina(**{**entradas, **mudanca})


def test_map_so_com_vale_antes_do_equilibrio(ficha_teste):
    # 1000 mg de 12/12 h (infusão 1 h), 3 doses; um único vale em 35,5 h (antes da 4ª dose),
    # igual ao previsto pelo paciente típico → η ≈ 0, CL ≈ 2,036 L/h.
    # AUC24 em equilíbrio = 2000/2,036 ≈ 982 (> 600: alerta); dose para 500 = 500 × CL ≈ 1018 mg/dia.
    p = vm.prior_colin(ficha_teste, idade_anos=75, peso_kg=80, creatinina_mg_dl=1.2, neoplasia_hematologica=False)
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(3)]
    vale = concentracao_2cpt_mg_l(35.5, doses, p.cl_l_h, p.v1_l, p.q_l_h, p.v2_l)
    r = _estimar(ficha_teste, [Coleta(35.5, vale)], doses)
    assert r.map.convergiu
    assert r.map.cl_l_h == pytest.approx(p.cl_l_h, rel=0.03)
    assert r.auc24_equilibrio_mg_h_l == pytest.approx(2000 / r.map.cl_l_h)
    assert r.dose_diaria_nova_mg == pytest.approx(500 * r.map.cl_l_h)
    assert r.dose_diaria_auc400_mg == pytest.approx(400 * r.map.cl_l_h)
    assert [a.codigo for a in r.alertas] == ["VAN_AUC_ACIMA", "VAN_MIC_PRESUMIDA", "VAN_MAP_METODO_CREATININA"]


def test_map_vale_mais_baixo_aumenta_cl(ficha_teste):
    # Vale observado na metade do típico, antes do equilíbrio: o CL individual sobe e a previsão se
    # aproxima do observado. Com um só vale precoce, parte da diferença vai para V2 (ω² de V2 = 0,672,
    # o maior do modelo), por isso o CL sobe menos que o dobro: propriedade do modelo, não erro.
    p = vm.prior_colin(ficha_teste, idade_anos=75, peso_kg=80, creatinina_mg_dl=1.2, neoplasia_hematologica=False)
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(3)]
    vale = concentracao_2cpt_mg_l(35.5, doses, p.cl_l_h, p.v1_l, p.q_l_h, p.v2_l)
    r = _estimar(ficha_teste, [Coleta(35.5, vale / 2)], doses)
    assert r.map.cl_l_h > p.cl_l_h
    assert r.map.v2_l > p.v2_l
    assert abs(r.map.prever_mg_l(35.5) - vale / 2) < abs(vale - vale / 2)
    assert r.auc24_equilibrio_mg_h_l < 2000 / p.cl_l_h


def test_adulto_apenas(ficha_teste):
    with pytest.raises(ForaDoEscopo):
        _estimar(ficha_teste, [Coleta(11.5, 10)], [Dose(0, 1000, "iv_infusao", 1)], idade_anos=17)


def test_alerta_metodo_creatinina():
    (a,) = vm.alerta_metodo_creatinina()
    assert a.nivel.value == "informativo" and "Jaffé" in a.mensagem


def _comparar(ficha, doses, pico, vale, **mudanca):
    entradas = dict(dados_ficha=ficha, idade_anos=75, peso_kg=80, creatinina_mg_dl=1.2,
                    neoplasia_hematologica=False, doses=doses, pico=pico, vale=vale, intervalo_h=12,
                    auc_alvo_mg_h_l=500, nefrotoxico_concomitante=False, funcao_renal_instavel=False)
    return vm.comparar_classico_bayesiano(**{**entradas, **mudanca})


def test_lado_a_lado_idoso_na_4a_dose(ficha_teste):
    # Idoso típico (CL 2,036 L/h), 1000 mg 12/12 h em 1 h; níveis simulados pelo modelo e arredondados:
    # pico 33,3 em 38 h (2 h após o início da 4ª dose), vale 20,6 em 47,5 h (11,5 h).
    # Clássico (Pai 2014): ke = ln(33,3/20,6)/9,5 = 0,480266/9,5 = 0,050554 h⁻¹
    #   Cmax = 33,3 × e^(0,050554 × 1) = 35,0267 ; Cmin = 20,6 × e^(−0,050554 × 0,5) = 20,0858
    #   AUC12 = (35,0267 + 20,0858)/2 × 1 + (35,0267 − 20,0858)/0,050554 = 27,556 + 295,542 = 323,098
    #   AUC24 = 646,20 ; nova dose para 500 = 2000 × 500/646,20 = 1547,5 mg/dia
    # Bayesiano: o mesmo intervalo dá AUC24 perto do clássico (curva de 2 cpt × reta log de 1 cpt);
    # em equilíbrio a AUC é bem maior, porque com t½ longo a 4ª dose ainda não está em equilíbrio.
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(4)]
    r = _comparar(ficha_teste, doses, Coleta(38, 33.3), Coleta(47.5, 20.6))
    assert r.numero_dose_monitorada == 4
    assert r.classico.auc24_mg_h_l == pytest.approx(646.20, abs=0.01)
    assert r.classico.dose_diaria_nova_mg == pytest.approx(1547.5, abs=0.1)
    assert r.classico.detalhe.ke_h == pytest.approx(0.050554, abs=1e-6)
    assert abs(r.diferenca_auc_intervalo_pct) < 10
    assert r.bayesiano.auc24_equilibrio_mg_h_l > 1.3 * r.classico.auc24_mg_h_l
    assert r.diferenca_auc_equilibrio_pct == pytest.approx(
        (r.bayesiano.auc24_equilibrio_mg_h_l - 646.196) / 646.196 * 100, abs=0.01)
    # Intervalo monitorado / equilíbrio ≈ 610/954 = 0,64 < 0,90 → alerta de atenção (RF-ALE-35)
    assert [a.codigo for a in r.alertas] == ["VAN_CLASSICO_FORA_EQUILIBRIO"]


def test_lado_a_lado_em_equilibrio_concordam(ficha_teste):
    # Mesmo paciente após 60 doses (30 dias): pico 48,96 (2 h) e vale 33,84 (11,5 h) do modelo.
    # AUC24 verdadeira = 2000/2,03605 = 982,29. Em equilíbrio, os dois métodos ficam a menos de 5%
    # dela (observado: clássico 995,2, +1,3%; bayesiano 947,6, −3,5%). O bayesiano fica um pouco
    # abaixo porque a função objetivo inclui log(variância) com erro proporcional (mesma do NONMEM e
    # do mapbayr), que favorece previsões mais baixas quando há só dois níveis.
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(60)]
    r = _comparar(ficha_teste, doses, Coleta(710, 48.96), Coleta(719.5, 33.84))
    verdadeira = 2000 / 2.03605
    assert r.numero_dose_monitorada == 60
    assert r.classico.auc24_mg_h_l == pytest.approx(verdadeira, rel=0.05)
    assert r.bayesiano.auc24_equilibrio_mg_h_l == pytest.approx(verdadeira, rel=0.05)
    assert r.auc24_bayes_intervalo_monitorado_mg_h_l == pytest.approx(r.bayesiano.auc24_equilibrio_mg_h_l, rel=1e-3)
    assert r.alertas == []                    # razão ≈ 1,00


def test_lado_a_lado_vale_do_intervalo_anterior(ficha_teste):
    # Vale em 35,5 h (antes da 4ª dose, que começa em 36 h): no clássico entra como −0,5 h (RF-VAN-02).
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(4)]
    r = _comparar(ficha_teste, doses, Coleta(38, 33.3), Coleta(35.5, 19.9))
    assert r.numero_dose_monitorada == 4
    assert r.classico.detalhe.vale_de_outro_intervalo


@pytest.mark.parametrize("doses, pico, msg", [
    ([], Coleta(2, 30), "histórico"),
    ([Dose(10, 1000, "iv_infusao", 1)], Coleta(2, 30), "depois de uma dose"),
    ([Dose(0, 1000, "iv_bolus")], Coleta(2, 30), "infusão IV"),
])
def test_lado_a_lado_entradas_invalidas(ficha_teste, doses, pico, msg):
    with pytest.raises(ValueError, match=msg):
        _comparar(ficha_teste, doses, pico, Coleta(11.5, 10))


@pytest.mark.parametrize("intervalo, equilibrio, dispara", [
    (899, 1000, True),     # 0,899 < 0,90
    (900, 1000, False),    # 0,900: no limite, não dispara
    (610, 954, True),      # idoso na 4ª dose: 0,64
    (1050, 1000, False),   # 1,05: dentro de 0,90-1,10
    (1100, 1000, False),   # 1,100: no limite superior, não dispara
    (1101, 1000, True),    # 1,101 > 1,10 (simétrico, após redução de dose)
])
def test_alerta_classico_fora_equilibrio(intervalo, equilibrio, dispara):
    alertas = vm.alerta_classico_fora_equilibrio(intervalo, equilibrio)
    assert bool(alertas) is dispara
    if dispara:
        assert alertas[0].nivel.value == "atencao"
        esperado = "VAN_CLASSICO_ACIMA_EQUILIBRIO" if intervalo > equilibrio else "VAN_CLASSICO_FORA_EQUILIBRIO"
        assert alertas[0].codigo == esperado


def test_lado_a_lado_apos_reducao_de_dose(ficha_teste):
    # Idoso típico: 1500 mg 12/12 h × 6 doses, depois 500 mg 12/12 h; pico e vale da 8ª dose
    # (início 84 h), níveis do modelo arredondados: pico 39,1 em 86 h (2 h), vale 29,1 em 95,5 h (11,5 h).
    # Clássico: ke = ln(39,1/29,1)/9,5 = 0,295384/9,5 = 0,031093 h⁻¹
    #   Cmax = 39,1 × e^0,031093 = 40,3348 ; Cmin = 29,1 × e^(−0,031093 × 0,5) = 28,6511
    #   AUC12 = (40,3348 + 28,6511)/2 + (40,3348 − 28,6511)/0,031093 = 34,493 + 375,767 = 410,260
    #   AUC24 = 820,52 → reduziria para 1000 × 500/820,52 = 609,4 mg/dia
    # Equilíbrio com 500 mg 12/12 h pelo modelo ≈ 1000/2,036 ≈ 491 (MAP: 474): já na faixa; o intervalo
    # monitorado ainda carrega a dose antiga (≈ 788/474 = 1,66 > 1,10) → alerta de superestimação.
    doses = ([Dose(12 * i, 1500, "iv_infusao", 1) for i in range(6)]
             + [Dose(72 + 12 * i, 500, "iv_infusao", 1) for i in range(2)])
    r = _comparar(ficha_teste, doses, Coleta(86, 39.1), Coleta(95.5, 29.1))
    assert r.numero_dose_monitorada == 8
    assert r.classico.auc24_mg_h_l == pytest.approx(820.52, abs=0.01)
    assert r.classico.dose_diaria_nova_mg == pytest.approx(609.4, abs=0.1)
    assert r.bayesiano.auc24_equilibrio_mg_h_l < 600
    assert [a.codigo for a in r.alertas] == ["VAN_CLASSICO_ACIMA_EQUILIBRIO"]
