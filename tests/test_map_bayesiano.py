"""Testes do motor bayesiano MAP de 1 compartimento (RF-MAP-01 a 04).

STATUS: CONFERIDO pelo pesquisador em 2026-12-03.

Todos os casos usam parâmetros SINTÉTICOS (números redondos para conta à mão),
não de nenhum fármaco real. Paciente "padrão" dos exemplos:
CL = 5 L/h, V = 50 L  ->  k = CL/V = 0,1 h^-1.
"""

import math
from pathlib import Path

import pytest
import yaml

from mtmcalc.core.alertas import Nivel
from mtmcalc.core.map_bayesiano import (
    Coleta,
    Dose,
    PriorIndividual,
    concentracao_mg_l,
    estimar_map,
    funcao_objetivo,
    prior_de_ficha,
)

PRIORS = Path(__file__).resolve().parent.parent / "priors"
TOL = 1e-6


# ---------------------------------------------------------------------------
# RF-MAP-01: predição (superposição)
# ---------------------------------------------------------------------------


def test_bolus_iv():
    # 1000 mg em bólus em t=0; t=10 h.
    # C = D/V · e^(-k·t) = 1000/50 · e^(-0,1·10) = 20 · e^(-1) = 20 · 0,367879 = 7,35759 mg/L
    c = concentracao_mg_l(10, [Dose(0, 1000, "iv_bolus")], 5, 50)
    assert c == pytest.approx(7.357589, abs=TOL)


def test_infusao_iv_durante_e_depois():
    # 600 mg em infusão de 1 h -> R = 600 mg/h; R/CL = 600/5 = 120 mg/L.
    # t=0,5 h (durante): C = 120 · (1 - e^(-0,1·0,5)) = 120 · (1 - 0,951229) = 5,85247 mg/L
    # t=3 h (depois):    C = 120 · (1 - e^(-0,1·1)) · e^(-0,1·(3-1))
    #                      = 120 · 0,0951626 · 0,818731 = 9,34950 mg/L
    doses = [Dose(0, 600, "iv_infusao", duracao_h=1)]
    assert concentracao_mg_l(0.5, doses, 5, 50) == pytest.approx(5.852469, abs=TOL)
    assert concentracao_mg_l(3, doses, 5, 50) == pytest.approx(9.349504, abs=TOL)


def test_oral_primeira_ordem():
    # 500 mg oral, F = 0,9, ka = 1 h^-1, k = 0,1; t = 2 h.
    # C = F·D·ka / (V·(ka-k)) · (e^(-k·t) - e^(-ka·t))
    #   = 0,9·500·1 / (50·0,9) · (e^(-0,2) - e^(-2))
    #   = 10 · (0,818731 - 0,135335) = 6,83395 mg/L
    c = concentracao_mg_l(2, [Dose(0, 500, "oral")], 5, 50, ka_h=1, f_oral=0.9)
    assert c == pytest.approx(6.833955, abs=TOL)


def test_oral_ka_igual_k():
    # Caso especial ka = k = 0,1: C = F·D·k·t / V · e^(-k·t)
    # t = 5 h: 0,9·500·0,1·5 / 50 · e^(-0,5) = 4,5 · 0,606531 = 2,72939 mg/L
    c = concentracao_mg_l(5, [Dose(0, 500, "oral")], 5, 50, ka_h=0.1, f_oral=0.9)
    assert c == pytest.approx(2.729388, abs=TOL)


def test_superposicao_duas_doses():
    # 1000 mg bólus em t=0 e em t=12; coleta em t=14.
    # C = 20·e^(-0,1·14) + 20·e^(-0,1·2) = 20·0,246597 + 20·0,818731 = 21,30655 mg/L
    doses = [Dose(0, 1000, "iv_bolus"), Dose(12, 1000, "iv_bolus")]
    assert concentracao_mg_l(14, doses, 5, 50) == pytest.approx(21.306554, abs=TOL)


def test_dose_futura_nao_contribui():
    # Dose em t=12 não entra numa coleta em t=10 (só a de t=0 conta).
    doses = [Dose(0, 1000, "iv_bolus"), Dose(12, 1000, "iv_bolus")]
    assert concentracao_mg_l(10, doses, 5, 50) == pytest.approx(7.357589, abs=TOL)


def test_oral_sem_ka_recusado():
    with pytest.raises(ValueError):
        concentracao_mg_l(2, [Dose(0, 500, "oral")], 5, 50)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tempo_h=0, dose_mg=0, via="iv_bolus"),
        dict(tempo_h=0, dose_mg=-100, via="iv_bolus"),
        dict(tempo_h=0, dose_mg=100, via="retal"),
        dict(tempo_h=0, dose_mg=100, via="iv_infusao"),
        dict(tempo_h=0, dose_mg=100, via="iv_infusao", duracao_h=0),
        dict(tempo_h=0, dose_mg=100, via="oral", duracao_h=1),
        dict(tempo_h=float("nan"), dose_mg=100, via="iv_bolus"),
    ],
)
def test_dose_impossivel(kwargs):
    with pytest.raises(ValueError):
        Dose(**kwargs)


def test_coleta_impossivel():
    with pytest.raises(ValueError):
        Coleta(10, 0)
    with pytest.raises(ValueError):
        Coleta(10, -1)


# ---------------------------------------------------------------------------
# RF-MAP-02: função objetivo
# ---------------------------------------------------------------------------

PRIOR_ADIT = PriorIndividual(cl_l_h=5, v_l=50, omega2_cl=0.09, omega2_v=0.04, sigma_adit_mg_l=1)
BOLUS = [Dose(0, 1000, "iv_bolus")]
UMA_COLETA = [Coleta(10, 9.0)]


def test_ofv_no_valor_tipico_erro_aditivo():
    # η = 0: Cpred = 7,357589 (teste do bólus). Var = 1² = 1, ln(1) = 0.
    # OFV = (9 - 7,357589)² / 1 + 0 + 0 = 1,642411² = 2,697514
    ofv = funcao_objetivo(0, 0, PRIOR_ADIT, BOLUS, UMA_COLETA)
    assert ofv == pytest.approx(2.697514, abs=TOL)


def test_ofv_com_eta():
    # η_CL = -0,1, η_V = 0: CL = 5·e^(-0,1) = 4,524187; k = 0,0904837
    # Cpred = 20·e^(-0,904837) = 20·0,404608 = 8,092153
    # OFV = (9 - 8,092153)² + (-0,1)²/0,09 = 0,824186 + 0,111111 = 0,935297
    ofv = funcao_objetivo(-0.1, 0, PRIOR_ADIT, BOLUS, UMA_COLETA)
    assert ofv == pytest.approx(0.935297, abs=TOL)


def test_ofv_erro_proporcional_inclui_ln_var():
    # σ_prop = 0,1: Var = (0,1 · 7,357589)² = 0,541341; ln(Var) = -0,613706
    # OFV = 1,642411² / 0,541341 + ln(Var) = 4,983021 - 0,613706 = 4,369316
    prior = PriorIndividual(cl_l_h=5, v_l=50, omega2_cl=0.09, omega2_v=0.04, sigma_prop=0.1)
    ofv = funcao_objetivo(0, 0, prior, BOLUS, UMA_COLETA)
    assert ofv == pytest.approx(4.369316, abs=TOL)


# ---------------------------------------------------------------------------
# RF-MAP-03: estimação
# ---------------------------------------------------------------------------


def test_nivel_igual_ao_tipico_mantem_prior():
    # Se o nível medido é exatamente o previsto para o paciente típico e o erro é
    # aditivo, a posteriori é máxima em η = 0 (nada puxa para longe do prior).
    coletas = [Coleta(10, 7.357588823428847)]
    r = estimar_map(PRIOR_ADIT, BOLUS, coletas)
    assert r.convergiu and r.alertas == []
    assert r.eta_cl == pytest.approx(0, abs=1e-5)
    assert r.eta_v == pytest.approx(0, abs=1e-5)
    assert r.cl_l_h == pytest.approx(5, rel=1e-4)


def test_prior_vago_recupera_parametros_verdadeiros():
    # Paciente "verdadeiro": CL = 4 L/h, V = 40 L (k = 0,1). Bólus 1000 mg.
    # C(4) = 25·e^(-0,4) = 16,758001; C(12) = 25·e^(-1,2) = 7,529710.
    # Prior muito largo (ω² = 100) e erro pequeno -> os dados dominam,
    # o MAP deve dar CL ≈ 4 e V ≈ 40.
    prior = PriorIndividual(cl_l_h=5, v_l=50, omega2_cl=100, omega2_v=100, sigma_adit_mg_l=0.01)
    coletas = [Coleta(4, 25 * math.exp(-0.4)), Coleta(12, 25 * math.exp(-1.2))]
    r = estimar_map(prior, BOLUS, coletas)
    assert r.cl_l_h == pytest.approx(4, rel=1e-3)
    assert r.v_l == pytest.approx(40, rel=1e-3)
    assert r.meia_vida_h == pytest.approx(math.log(2) / 0.1, rel=1e-3)  # 6,93 h


def test_prior_forte_ignora_dados():
    # ω² minúsculo -> o prior domina, CL e V ficam no típico.
    prior = PriorIndividual(cl_l_h=5, v_l=50, omega2_cl=1e-8, omega2_v=1e-8, sigma_adit_mg_l=1)
    r = estimar_map(prior, BOLUS, [Coleta(10, 15.0)])
    assert r.cl_l_h == pytest.approx(5, rel=1e-3)
    assert r.v_l == pytest.approx(50, rel=1e-3)


def test_resultado_intermediario_entre_prior_e_dados():
    # Nível medido (9,0) acima do típico (7,36): o MAP deve reduzir o CL
    # (η_CL < 0), e a previsão individual deve ficar entre 7,36 e 9,0.
    r = estimar_map(PRIOR_ADIT, BOLUS, UMA_COLETA)
    assert r.eta_cl < 0
    assert 7.357589 < r.prever_mg_l(10) < 9.0


def test_otimizador_confere_com_busca_em_grade():
    # Verificação independente do otimizador: caso realista com doses orais
    # repetidas e erro proporcional; o mínimo do MAP não pode ser maior que o
    # menor OFV numa grade fina de η.
    prior = PriorIndividual(
        cl_l_h=0.4, v_l=35, omega2_cl=0.29, omega2_v=0.5, sigma_prop=0.1, ka_h=1.9, f_oral=0.96
    )
    doses = [Dose(24 * i, 200, "oral") for i in range(10)]
    coletas = [Coleta(72, 12.0), Coleta(168, 22.0), Coleta(215, 30.0)]
    r = estimar_map(prior, doses, coletas)
    grade = [x / 100 for x in range(-200, 201, 2)]
    melhor = min(
        (funcao_objetivo(a, b, prior, doses, coletas), a, b) for a in grade for b in grade
    )
    assert r.ofv <= melhor[0] + 1e-9
    assert r.eta_cl == pytest.approx(melhor[1], abs=0.03)
    assert r.eta_v == pytest.approx(melhor[2], abs=0.03)


def test_previsao_com_dose_nova():
    # Depois do MAP, prever uma dose futura usa CL e V individuais.
    r = estimar_map(PRIOR_ADIT, BOLUS, UMA_COLETA)
    novo = BOLUS + [Dose(24, 1000, "iv_bolus")]
    k = r.ke_h
    esperado = 1000 / r.v_l * (math.exp(-k * 26) + math.exp(-k * 2))
    assert r.prever_mg_l(26, novo) == pytest.approx(esperado, rel=1e-9)


def test_sem_doses_recusado():
    with pytest.raises(ValueError):
        estimar_map(PRIOR_ADIT, [], UMA_COLETA)


def test_sem_coletas_recusado():
    with pytest.raises(ValueError):
        estimar_map(PRIOR_ADIT, BOLUS, [])


def test_coleta_antes_da_primeira_dose_recusada():
    with pytest.raises(ValueError):
        estimar_map(PRIOR_ADIT, [Dose(5, 1000, "iv_bolus")], [Coleta(3, 9.0)])


def test_dose_oral_sem_ka_no_prior_recusada():
    with pytest.raises(ValueError):
        estimar_map(PRIOR_ADIT, [Dose(0, 500, "oral")], UMA_COLETA)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cl_l_h=0, v_l=50, omega2_cl=0.1, omega2_v=0.1, sigma_prop=0.1),
        dict(cl_l_h=5, v_l=50, omega2_cl=0, omega2_v=0.1, sigma_prop=0.1),
        dict(cl_l_h=5, v_l=50, omega2_cl=0.1, omega2_v=0.1),  # sem erro residual
        dict(cl_l_h=5, v_l=50, omega2_cl=0.1, omega2_v=0.1, sigma_prop=-0.1),
        dict(cl_l_h=5, v_l=50, omega2_cl=0.1, omega2_v=0.1, sigma_prop=0.1, f_oral=1.2),
    ],
)
def test_prior_impossivel(kwargs):
    with pytest.raises(ValueError):
        PriorIndividual(**kwargs)


# ---------------------------------------------------------------------------
# RF-MAP-04: prior a partir de ficha validada
# ---------------------------------------------------------------------------

FICHA_SINTETICA = """
id: sintetico_teste
farmaco: sintetico
status: validado
ficha:
  preenchido_por: Teste
  data_preenchimento: 2026-12-02
  conferido_por: Teste
  data_conferencia: 2026-12-02
referencia:
  citacao: Ficha sintética de teste
  identificador: nenhum
  tabela_ou_pagina: nenhuma
  software_estimacao: outro
populacao:
  descricao: sintética
  contexto: uti
  n_pacientes: 1
  n_amostras: 1
  idade_anos: {min: 18, max: 90, mediana: 50}
  peso_kg: {min: 40, max: 120, mediana: 70}
  clcr_ml_min: {min: 10, max: 150, mediana: 90}
  albumina_g_dl: {min: 2, max: 5, mediana: 4}
  criterios_exclusao: []
  validacao_externa: não
unidades: {dose: mg, concentracao: mg/L, tempo: h}
modelo:
  compartimentos: 1
  vias: [iv_infusao, oral]
  absorcao: primeira_ordem
  eliminacao: linear
  matriz: soro
parametros:
  - {nome: CL, valor: 5, unidade: L/h, fixo: false, origem_se_fixo: null}
  - {nome: V, valor: 50, unidade: L, fixo: false, origem_se_fixo: null}
  - {nome: ka, valor: 1.9, unidade: 1/h, fixo: true, origem_se_fixo: teste}
  - {nome: F, valor: 0.9, unidade: fração, fixo: false, origem_se_fixo: null}
covariaveis:
  - {parametro: CL, covariavel: peso_ideal, forma: potencia, valor_referencia: 70, coeficiente: 0.75, equacao_textual: "CL = 5 x (IBW/70)^0,75"}
  - {parametro: V, covariavel: peso_ideal, forma: potencia, valor_referencia: 70, coeficiente: 1, equacao_textual: "V = 50 x (IBW/70)"}
variabilidade_interindividual:
  - {parametro: CL, valor: 0.3, relatado_como: omega, modelo: exponencial}
  - {parametro: V, valor: 20, relatado_como: cv_pct, modelo: exponencial}
correlacoes_eta: []
variabilidade_interocasiao:
  - {parametro: CL, valor: 0.2, relatado_como: omega, modelo: exponencial}
erro_residual:
  tipo: combinado
  aditivo: {valor: 0.25, relatado_como: variancia}
  proporcional: {valor: 0.1, relatado_como: dp}
notas: ficha sintética usada apenas nos testes
"""


def _ficha(**alteracoes):
    dados = yaml.safe_load(FICHA_SINTETICA)
    dados.update(alteracoes)
    return dados


def test_prior_de_ficha_sintetica():
    # Paciente com IBW = 80 kg.
    # CL = 5 · (80/70)^0,75 = 5 · 1,105335 = 5,526675 L/h
    # V  = 50 · (80/70)^1   = 57,142857 L
    # ω²_CL = 0,3² (IIV) + 0,2² (IOV) = 0,09 + 0,04 = 0,13   (IOV somada)
    # ω²_V  = ln(1 + 0,20²) = ln(1,04) = 0,039221           (CV% log-normal exato)
    # σ_adit = √0,25 = 0,5 mg/L ; σ_prop = 0,1 ; ka = 1,9 ; F = 0,9
    prior, alertas = prior_de_ficha(_ficha(), {"peso_ideal": 80})
    assert prior.cl_l_h == pytest.approx(5.526675, abs=TOL)
    assert prior.v_l == pytest.approx(57.142857, abs=TOL)
    assert prior.omega2_cl == pytest.approx(0.13, abs=TOL)
    assert prior.omega2_v == pytest.approx(0.039221, abs=TOL)
    assert prior.sigma_adit_mg_l == pytest.approx(0.5, abs=TOL)
    assert prior.sigma_prop == pytest.approx(0.1, abs=TOL)
    assert (prior.ka_h, prior.f_oral) == (1.9, 0.9)
    assert [a.codigo for a in alertas] == ["MAP_IOV_COMBINADA"]
    assert alertas[0].nivel is Nivel.INFORMATIVO


def test_ficha_nao_validada_recusada():
    with pytest.raises(ValueError, match="não está liberada"):
        prior_de_ficha(_ficha(status="revisado"), {"peso_ideal": 80})


def test_ficha_stoschus_validada_aceita():
    # A ficha real do fenobarbital foi conferida por segunda pessoa (status
    # "validado"): o motor deve aceitá-la.
    dados = yaml.safe_load((PRIORS / "fenobarbital_stoschus2025.yaml").read_text(encoding="utf-8"))
    prior_de_ficha(dados, {"peso_ideal": 70})


def test_covariavel_ausente_recusada():
    with pytest.raises(ValueError, match="peso_ideal"):
        prior_de_ficha(_ficha(), {})


def test_covariavel_impossivel_recusada():
    with pytest.raises(ValueError):
        prior_de_ficha(_ficha(), {"peso_ideal": 0})


def test_ficha_com_unidade_diferente_recusada():
    with pytest.raises(ValueError, match="unidades"):
        prior_de_ficha(
            _ficha(unidades={"dose": "mg", "concentracao": "ng/mL", "tempo": "h"}),
            {"peso_ideal": 80},
        )


# ---------------------------------------------------------------------------
# RF-MAP-05: vale no estado de equilíbrio
# ---------------------------------------------------------------------------
from mtmcalc.core.map_bayesiano import vale_equilibrio_mg_l  # noqa: E402


def test_vale_equilibrio_oral():
    # CL 5, V 50 (k 0,1), ka 1, F 0,9, 100 mg a cada 24 h.
    # C = F·D·ka/(V·(ka-k)) · [e^(-2,4)/(1-e^(-2,4)) - e^(-24)/(1-e^(-24))]
    #   = 2 · [0,090718/0,909282 - ~0] = 2 · 0,099769 = 0,199538 mg/L
    c = vale_equilibrio_mg_l(100, 24, "oral", 5, 50, ka_h=1, f_oral=0.9)
    assert c == pytest.approx(0.199538, abs=TOL)


def test_vale_equilibrio_infusao():
    # 100 mg em 0,5 h (R = 200 mg/h; R/CL = 40) a cada 24 h.
    # C = 40 · (1 - e^(-0,05)) · e^(-0,1·23,5) / (1 - e^(-2,4))
    #   = 40 · 0,048771 · 0,095369 / 0,909282 = 0,204610 mg/L
    c = vale_equilibrio_mg_l(100, 24, "iv_infusao", 5, 50, duracao_h=0.5)
    assert c == pytest.approx(0.204610, abs=TOL)


def test_vale_equilibrio_bolus():
    # 1000 mg bólus a cada 12 h: C = 20 · e^(-1,2)/(1 - e^(-1,2)) = 20 · 0,301194/0,698806 = 8,620255
    c = vale_equilibrio_mg_l(1000, 12, "iv_bolus", 5, 50)
    assert c == pytest.approx(8.620255, abs=TOL)


@pytest.mark.parametrize("via,extra", [("oral", dict(ka_h=1, f_oral=0.9)),
                                       ("iv_infusao", dict(duracao_h=0.5)),
                                       ("iv_bolus", {})])
def test_vale_equilibrio_confere_com_superposicao(via, extra):
    # Verificação independente: 40 doses (40 x 24 h = 16 t½) somadas uma a uma
    # devem dar o mesmo vale que a fórmula fechada.
    duracao = extra.get("duracao_h")
    doses = [Dose(24 * i, 100, via, duracao) for i in range(40)]
    c_super = concentracao_mg_l(24 * 40, doses, 5, 50, extra.get("ka_h"), extra.get("f_oral"))
    assert vale_equilibrio_mg_l(100, 24, via, 5, 50, **extra) == pytest.approx(c_super, rel=1e-6)


def test_vale_equilibrio_entradas_invalidas():
    with pytest.raises(ValueError):
        vale_equilibrio_mg_l(100, 24, "oral", 5, 50)  # sem ka/F
    with pytest.raises(ValueError):
        vale_equilibrio_mg_l(100, 24, "iv_infusao", 5, 50, duracao_h=30)  # infusão > intervalo
    with pytest.raises(ValueError):
        vale_equilibrio_mg_l(0, 24, "iv_bolus", 5, 50)
