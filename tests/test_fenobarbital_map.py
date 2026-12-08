"""Testes da camada bayesiana do fenobarbital (RF-FNB-10..12, RF-ALE-05).

STATUS: CONFERIDO pelo pesquisador em 2026-12-03.

Usa a ficha real priors/fenobarbital_stoschus2025.yaml (status "validado").

Paciente de referência: homem, 175 cm, 50 anos.
  IBW (Brower) = 50 + 0,91 x (175 - 152,4) = 70,566 kg
"""

from pathlib import Path

import pytest
import yaml

from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.fenobarbital_map import (
    DoseFenobarbital,
    alerta_ibw_fora_da_coorte,
    doses_para_modelo,
    estimar_map_fenobarbital,
)
from mtmcalc.core.map_bayesiano import Coleta, Dose, concentracao_mg_l

FICHA_REAL = yaml.safe_load(
    (Path(__file__).resolve().parent.parent / "priors" / "fenobarbital_stoschus2025.yaml")
    .read_text(encoding="utf-8")
)
S_SODICO = 200 / 219
TOL = 1e-6


# Ataque IV 1000 mg de fenobarbital sódico (infusão 5 min = 0,0833 h) em t=0;
# manutenção oral 100 mg (base) a cada 12 h a partir de t=12; níveis em 48 h e 120 h.
HISTORICO = [DoseFenobarbital(0, 1000, "iv", "sodico", duracao_h=5 / 60)] + [
    DoseFenobarbital(12 + 12 * i, 100, "oral", "base") for i in range(10)
]
COLETAS = [Coleta(48, 20.0), Coleta(120, 24.0)]


def _rodar(**kw):
    args = dict(
        ficha=FICHA_REAL, idade_anos=50, sexo="M", altura_cm=175,
        doses=HISTORICO, coletas=COLETAS, aplicar_fator_sal=True,
    )
    args.update(kw)
    return estimar_map_fenobarbital(**args)


# ---------------------------------------------------------------- RF-FNB-10: conversão das doses

def test_conversao_com_fator_sal():
    # 219 mg de sódico x 200/219 = 200 mg de fenobarbital; base fica igual.
    d = doses_para_modelo(
        [DoseFenobarbital(0, 219, "iv", "sodico", 0.5), DoseFenobarbital(12, 100, "oral", "base")],
        aplicar_fator_sal=True,
    )
    assert d[0].dose_mg == pytest.approx(200.0, abs=1e-9)
    assert (d[0].via, d[0].duracao_h) == ("iv_infusao", 0.5)
    assert d[1] == Dose(12, 100, "oral")


def test_conversao_sem_fator_sal():
    d = doses_para_modelo([DoseFenobarbital(0, 219, "iv", "sodico", 0.5)], aplicar_fator_sal=False)
    assert d[0].dose_mg == 219


def test_conversao_padrao_aplica_fator_sal():
    # Padrão aplicar_fator_sal=True (decisão de 2026-12-03).
    # Ampola de Fenocris 100 mg/mL x 2 mL = 200 mg de fenobarbital sódico, IV.
    # 200 x 200/219 = 40000/219 = 182,6484 mg de fenobarbital base.
    # Oral 100 mg (base) x 1,0 = 100 mg.
    d = doses_para_modelo(
        [DoseFenobarbital(0, 200, "iv", "sodico", 5 / 60), DoseFenobarbital(12, 100, "oral", "base")]
    )
    assert d[0].dose_mg == pytest.approx(182.6484, abs=1e-4)
    assert d[1].dose_mg == 100


def test_fluxo_padrao_igual_a_fator_sal_true():
    # Sem informar aplicar_fator_sal, o fluxo deve dar o mesmo que com True.
    args = dict(
        ficha=FICHA_REAL, idade_anos=50, sexo="M", altura_cm=175,
        doses=HISTORICO, coletas=COLETAS,
    )
    r_padrao = estimar_map_fenobarbital(**args)
    r_true = _rodar()
    assert r_padrao.aplicar_fator_sal is True
    assert r_padrao.cl_l_h == pytest.approx(r_true.cl_l_h, rel=1e-12)
    assert r_padrao.v_l == pytest.approx(r_true.v_l, rel=1e-12)


def test_via_im_nao_coberta():
    with pytest.raises(ValueError, match="não coberta"):
        doses_para_modelo([DoseFenobarbital(0, 200, "im", "sodico")], aplicar_fator_sal=True)


def test_formulacao_invalida():
    with pytest.raises(ValueError):
        doses_para_modelo([DoseFenobarbital(0, 200, "oral", "acido")], aplicar_fator_sal=True)


# ---------------------------------------------------------------- RF-FNB-12: fluxo

def test_prior_individual_do_paciente_referencia():
    # IBW 70,566 kg; medIBW 68,75 kg.
    # CL = 0,38 x (70,566/68,75)^0,75 = 0,38 x 1,019738 = 0,387504 L/h
    # V  = 34,3 x 70,566/68,75        = 34,3 x 1,026415 = 35,206019 L
    # ω²_CL = 0,40² + 0,36² (IOV somada) = 0,16 + 0,1296 = 0,2896
    # ω²_V  = 0,71² = 0,5041 ; σ_prop = 0,082 ; ka = 1,9 ; F = 0,96
    r = _rodar()
    p = r.map.prior
    assert r.ibw_kg == pytest.approx(70.566, abs=TOL)
    assert p.cl_l_h == pytest.approx(0.387504, abs=TOL)
    assert p.v_l == pytest.approx(35.206019, abs=TOL)
    assert p.omega2_cl == pytest.approx(0.2896, abs=TOL)
    assert p.omega2_v == pytest.approx(0.5041, abs=TOL)
    assert (p.sigma_prop, p.ka_h, p.f_oral) == (0.082, 1.9, 0.96)


def test_fluxo_converge_e_traz_alertas_fixos():
    r = _rodar()
    assert r.map.convergiu
    codigos = [a.codigo for a in r.alertas]
    assert codigos[0] == "FNB_MAP_PRIOR_UTI"
    assert "MAP_IOV_COMBINADA" in codigos
    assert "FNB_MAP_IBW_FORA_COORTE" not in codigos       # 70,6 kg está na coorte
    assert not any(c.startswith("FNB_A") for c in codigos)  # último nível 24 mg/L na faixa 15–40
    assert r.meia_vida_h > 0


def test_alerta_de_nivel_da_ultima_coleta():
    r = _rodar(coletas=[Coleta(48, 20.0), Coleta(120, 45.0)])
    assert "FNB_ACIMA" in [a.codigo for a in r.alertas]


def test_menor_de_18_recusado():
    with pytest.raises(ForaDoEscopo):
        _rodar(idade_anos=17)


def test_ficha_nao_validada_recusada():
    # Com status diferente de "validado" o fluxo não pode rodar.
    dados = dict(FICHA_REAL, status="revisado")
    with pytest.raises(ValueError, match="não está liberada"):
        _rodar(ficha=dados)


# ---------------------------------------------------------------- RF-ALE-05

def test_alerta_ibw_fora_da_coorte():
    # Mulher de 155 cm: 45,5 + 0,91 x 2,6 = 47,866 kg < 52,4 -> alerta
    assert alerta_ibw_fora_da_coorte(47.866)[0].nivel is Nivel.ATENCAO
    assert alerta_ibw_fora_da_coorte(85.0)
    assert alerta_ibw_fora_da_coorte(52.4) == []
    assert alerta_ibw_fora_da_coorte(82.4) == []


def test_fluxo_mulher_baixa_dispara_alerta_ibw():
    r = _rodar(sexo="F", altura_cm=155)
    assert "FNB_MAP_IBW_FORA_COORTE" in [a.codigo for a in r.alertas]


# ---------------------------------------------------------------- RF-FNB-11: dose para vale-alvo

def test_dose_para_vale_atinge_o_alvo_por_simulacao():
    # Verificação independente: dar a dose sugerida a cada 12 h por 60 dias e
    # conferir, com a superposição (RF-MAP-01), que o vale final é o alvo.
    r = _rodar()
    dose = r.dose_para_vale_mg(vale_alvo_mg_l=30, intervalo_h=12, via="oral", formulacao="base")
    doses = [Dose(12 * i, dose, "oral") for i in range(120)]
    vale = concentracao_mg_l(12 * 120, doses, r.cl_l_h, r.v_l, 1.9, 0.96)
    assert vale == pytest.approx(30, rel=1e-3)


def test_dose_sodico_maior_que_base_pelo_fator_sal():
    # Com fator de sal: dose do sódico = dose da base x 219/200.
    r = _rodar()
    kw = dict(vale_alvo_mg_l=30, intervalo_h=12, via="iv", duracao_h=5 / 60)
    base = r.dose_para_vale_mg(formulacao="base", **kw)
    sodico = r.dose_para_vale_mg(formulacao="sodico", **kw)
    assert sodico / base == pytest.approx(219 / 200, rel=1e-12)


def test_dose_sem_fator_sal_ignora_formulacao():
    r = _rodar(aplicar_fator_sal=False)
    kw = dict(vale_alvo_mg_l=30, intervalo_h=12, via="oral")
    assert r.dose_para_vale_mg(formulacao="sodico", **kw) == pytest.approx(
        r.dose_para_vale_mg(formulacao="base", **kw), rel=1e-12
    )


def test_dose_para_vale_proporcional_ao_alvo():
    r = _rodar()
    kw = dict(intervalo_h=24, via="oral", formulacao="base")
    assert r.dose_para_vale_mg(vale_alvo_mg_l=40, **kw) == pytest.approx(
        2 * r.dose_para_vale_mg(vale_alvo_mg_l=20, **kw), rel=1e-12
    )


def test_dose_para_vale_entradas_invalidas():
    r = _rodar()
    with pytest.raises(ValueError):
        r.dose_para_vale_mg(vale_alvo_mg_l=0, intervalo_h=12, via="oral", formulacao="base")
    with pytest.raises(ValueError):
        r.dose_para_vale_mg(vale_alvo_mg_l=30, intervalo_h=12, via="im", formulacao="base")
