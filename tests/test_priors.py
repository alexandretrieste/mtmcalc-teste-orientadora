import copy
import math
from pathlib import Path

import pytest
import yaml

from mtmcalc.priors import carregar, omega2, validar

PRIORS = Path(__file__).parent.parent / "priors"

FICHA_COMPLETA = {
    "id": "teste_modelo",
    "farmaco": "teste",
    "status": "validado",
    "ficha": {"preenchido_por": "A", "data_preenchimento": "2026-12-02",
              "conferido_por": "B", "data_conferencia": "2026-12-03"},
    "referencia": {"citacao": "X 2020", "identificador": "PMID 1", "tabela_ou_pagina": "Tab 2"},
    "populacao": {"descricao": "adultos", "contexto": "ambulatorio", "n_pacientes": 50},
    "unidades": {"dose": "mg", "concentracao": "mg/L", "tempo": "h"},
    "modelo": {"compartimentos": 1, "vias": ["oral"], "absorcao": "primeira_ordem",
               "eliminacao": "linear", "matriz": "soro"},
    "parametros": [
        {"nome": "CL", "valor": 0.4, "unidade": "L/h", "fixo": False},
        {"nome": "V", "valor": 35, "unidade": "L", "fixo": False},
    ],
    "covariaveis": [{"parametro": "CL", "covariavel": "peso_total", "forma": "potencia",
                     "valor_referencia": 70, "coeficiente": 0.75,
                     "equacao_textual": "CL = 0,4 x (P/70)^0,75"}],
    "variabilidade_interindividual": [
        {"parametro": "CL", "valor": 30, "relatado_como": "cv_pct", "modelo": "exponencial"}],
    "erro_residual": {"tipo": "proporcional",
                      "proporcional": {"valor": 15, "relatado_como": "cv_pct"}},
}


def test_ficha_completa_e_utilizavel():
    rel = validar(FICHA_COMPLETA)
    assert rel.erros == [] and rel.pendencias == []
    assert rel.utilizavel


def test_campo_vazio_vira_pendencia_e_bloqueia_validado():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["parametros"][0]["valor"] = None
    rel = validar(ficha)
    assert "parametros[0].valor" in rel.pendencias
    assert any("exige ficha sem pendências" in e for e in rel.erros)
    assert not rel.utilizavel


def test_covariavel_em_parametro_inexistente():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["covariaveis"][0]["parametro"] = "Vmax"
    assert any("'Vmax' não está em parametros" in e for e in validar(ficha).erros)


def test_opcao_invalida():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["modelo"]["eliminacao"] = "nao_linear"
    assert any("modelo.eliminacao" in e for e in validar(ficha).erros)


def test_validado_exige_conferencia():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["ficha"]["conferido_por"] = None
    assert any("conferido_por" in e for e in validar(ficha).erros)


@pytest.mark.parametrize("campo, valor", [("compartimentos", True), ("vias", "oral")])
def test_tipos_errados_sao_rejeitados(campo, valor):
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["modelo"][campo] = valor
    assert any(f"modelo.{campo}" in e for e in validar(ficha).erros)


def test_parametro_fixo_rejeita_numero_no_lugar_de_booleano():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["parametros"][0]["fixo"] = 1
    assert any("parametros[0].fixo" in e for e in validar(ficha).erros)


def test_erro_combinado_exige_dois_componentes():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["status"] = "rascunho"
    ficha["erro_residual"]["tipo"] = "combinado"
    ficha["erro_residual"]["aditivo"] = {"valor": None, "relatado_como": None}
    rel = validar(ficha)
    assert "erro_residual.aditivo.valor" in rel.pendencias


@pytest.mark.parametrize(
    "valor, relato, esperado",
    [
        (0.09, "omega2", 0.09),
        (0.3, "omega", 0.09),
        (30, "cv_pct", math.log(1 + 0.3**2)),  # ln(1,09) = 0,0862
    ],
)
def test_conversao_omega2(valor, relato, esperado):
    assert omega2(valor, relato) == pytest.approx(esperado)


def test_modelo_em_branco_e_estruturalmente_valido():
    dados = yaml.safe_load((PRIORS / "_modelo.yaml").read_text(encoding="utf-8"))
    rel = validar(dados)
    assert rel.erros == []
    assert rel.pendencias  # está em branco


def test_ficha_fenobarbital_sem_erros_estruturais():
    _, rel = carregar(PRIORS / "fenobarbital_stoschus2025.yaml")
    assert rel.erros == []
    assert rel.status == "validado"
    assert rel.pendencias == []
    assert rel.utilizavel


def test_covariavel_especifica_exige_implementacao():
    ficha = copy.deepcopy(FICHA_COMPLETA)
    ficha["covariaveis"][0].update(forma="especifica", valor_referencia=None, implementacao=None)
    assert "covariaveis[0].implementacao" in validar(ficha).pendencias
    ficha["covariaveis"][0]["implementacao"] = "mtmcalc/core/x.py::f"
    rel = validar(ficha)
    assert rel.erros == [] and rel.pendencias == []


def test_ficha_vancomicina_colin_sem_erros_estruturais():
    _, rel = carregar(PRIORS / "vancomicina_colin2019.yaml")
    assert rel.erros == []
    assert rel.pendencias == []
    assert rel.status == "validado"          # validada pela orientadora em 2026-12-04
    assert rel.utilizavel
