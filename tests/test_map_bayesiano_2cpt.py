"""Testes do motor MAP de 2 compartimentos.

STATUS: CONFERIDO pelo pesquisador em 2026-12-04.

Parâmetros fictícios (não clínicos): CL 4 L/h, V1 20 L, Q 6 L/h, V2 30 L.
"""

import math

import pytest
from scipy.integrate import solve_ivp

from mtmcalc.core import map_bayesiano as m1
from mtmcalc.core import map_bayesiano_2cpt as m2
from mtmcalc.core.map_bayesiano import Coleta, Dose

CL, V1, Q, V2 = 4.0, 20.0, 6.0, 30.0


def test_macroconstantes_a_mao():
    # k10 = 4/20 = 0,2 ; k12 = 6/20 = 0,3 ; k21 = 6/30 = 0,2
    # soma = 0,7 ; produto k10·k21 = 0,04 ; √(0,49 − 0,16) = √0,33 = 0,574456
    # α = (0,7 + 0,574456)/2 = 0,637228 ; β = (0,7 − 0,574456)/2 = 0,062772
    # A = (0,637228 − 0,2)/(20 × 0,574456) = 0,437228/11,48913 = 0,0380558 L⁻¹
    # B = (0,2 − 0,062772)/(20 × 0,574456) = 0,137228/11,48913 = 0,0119442 L⁻¹
    m = m2.macroconstantes(CL, V1, Q, V2)
    assert m.alfa_h == pytest.approx(0.637228, abs=1e-6)
    assert m.beta_h == pytest.approx(0.062772, abs=1e-6)
    assert m.a_l == pytest.approx(0.0380558, abs=1e-7)
    assert m.b_l == pytest.approx(0.0119442, abs=1e-7)
    assert m.a_l + m.b_l == pytest.approx(1 / V1)        # C(0) = D/V1 no bólus


def test_bolus_a_mao():
    # 1000 mg em bólus, t = 2 h:
    # C = 1000 × (0,0380558 × e^(−1,274456) + 0,0119442 × e^(−0,125544))
    #   = 1000 × (0,0380558 × 0,279573 + 0,0119442 × 0,882018) = 1000 × (0,0106394 + 0,0105350) = 21,17 mg/L
    c = m2.concentracao_2cpt_mg_l(2, [Dose(0, 1000, "iv_bolus")], CL, V1, Q, V2)
    assert c == pytest.approx(21.17, abs=0.01)


def _ode(doses, t_fim):
    """Integra as equações diferenciais do modelo (verificação independente da solução analítica)."""
    def taxa(t):
        return sum(d.dose_mg / d.duracao_h for d in doses if d.tempo_h <= t < d.tempo_h + d.duracao_h)

    def f(t, y):
        a1, a2 = y
        return [taxa(t) - (CL / V1 + Q / V1) * a1 + Q / V2 * a2, Q / V1 * a1 - Q / V2 * a2]

    quebras = sorted({0.0, t_fim, *[d.tempo_h for d in doses], *[d.tempo_h + d.duracao_h for d in doses]})
    y, pontos = [0.0, 0.0], {}
    for t0, t1 in zip(quebras, quebras[1:]):
        sol = solve_ivp(f, (t0, t1), y, rtol=1e-10, atol=1e-12, dense_output=True)
        pontos[(t0, t1)] = sol
        y = sol.y[:, -1]
    return lambda t: next(s.sol(t)[0] for (a, b), s in pontos.items() if a <= t <= b) / V1


def test_infusoes_repetidas_conferem_com_ode():
    # 1000 mg em 1 h a cada 12 h, 4 doses; analítico × integração numérica das EDOs.
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(4)]
    c_ode = _ode(doses, 48)
    for t in (0.5, 1, 2, 11.9, 24.5, 36, 47.5):
        assert m2.concentracao_2cpt_mg_l(t, doses, CL, V1, Q, V2) == pytest.approx(c_ode(t), rel=1e-6)


def test_auc_dose_unica_igual_dose_sobre_cl():
    # AUC de 0 a ∞ de uma dose = D/CL = 1000/4 = 250 mg·h/L (independe da distribuição)
    auc = m2.auc_2cpt_mg_h_l(0, 2000, [Dose(0, 1000, "iv_infusao", 1)], CL, V1, Q, V2)
    assert auc == pytest.approx(250, rel=1e-6)


def test_auc_intervalo_em_equilibrio():
    # Em equilíbrio, AUC de um intervalo = D/CL = 250 (40 doses de 12/12 h; último intervalo)
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(40)]
    assert m2.auc_2cpt_mg_h_l(468, 480, doses, CL, V1, Q, V2) == pytest.approx(250, rel=1e-4)


def test_converge_para_1_compartimento_com_q_minimo():
    # Q → 0: o periférico se desliga e o modelo vira 1 compartimento com V = V1 (RF-MAP-01).
    doses = [Dose(0, 1000, "iv_infusao", 1), Dose(12, 1000, "iv_infusao", 1)]
    for t in (0.5, 3, 13, 20):
        assert m2.concentracao_2cpt_mg_l(t, doses, CL, V1, 1e-9, V2) == \
            pytest.approx(m1.concentracao_mg_l(t, doses, CL, V1), rel=1e-6)


def test_vias_nao_iv_recusadas():
    with pytest.raises(ValueError, match="só vias IV"):
        m2.concentracao_2cpt_mg_l(2, [Dose(0, 500, "oral")], CL, V1, Q, V2)


def _prior(**mudanca):
    base = dict(cl_l_h=CL, v1_l=V1, q_l_h=Q, v2_l=V2, omega2_cl=0.0749, omega2_v1=0.0721, omega2_q=0.0,
                omega2_v2=0.672, sigma_prop=0.215, sigma_adit_mg_l=1.23)
    return m2.Prior2cpt(**{**base, **mudanca})


def test_prior_parametros_estimados_e_validacao():
    assert _prior().estimados() == ("cl", "v1", "v2")      # ω²_Q = 0: Q fixo
    with pytest.raises(ValueError):
        _prior(sigma_prop=0, sigma_adit_mg_l=0)
    with pytest.raises(ValueError):
        _prior(omega2_cl=0, omega2_v1=0, omega2_v2=0)
    with pytest.raises(ValueError):
        _prior(omega2_v2=-0.1)


def test_alometria_compartimental():
    # η_V1 = ln(1,21) → V1i = 20 × 1,21 = 24,2 L; com expoente 0,75:
    # CLi = 4 × 1,21^0,75 = 4 × 1,15369 = 4,6148 L/h (Q e V2 inalterados)
    par = _prior(expoente_cl_v1=0.75).individuais({"v1": math.log(1.21)})
    assert par["v1"] == pytest.approx(24.2)
    assert par["cl"] == pytest.approx(4.6148, abs=1e-4)
    assert par["q"] == pytest.approx(Q) and par["v2"] == pytest.approx(V2)


def test_map_sem_informacao_nova_fica_no_tipico():
    # Concentrações iguais às previstas pelo paciente típico: o MAP não se afasta do prior (η ≈ 0).
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(4)]
    coletas = [Coleta(t, m2.concentracao_2cpt_mg_l(t, doses, CL, V1, Q, V2)) for t in (38, 47.5)]
    r = m2.estimar_map_2cpt(_prior(), doses, coletas)
    assert r.convergiu and r.alertas == []
    for p in ("cl", "v1", "v2"):
        assert abs(r.etas[p]) < 0.05
    assert "q" not in r.etas


def test_map_recupera_clearance_alto_com_dados_ricos():
    # "Paciente verdadeiro" com CL 50% maior (6 L/h); 6 níveis sem erro no último intervalo.
    # Com dados ricos, o CL estimado fica perto de 6 (a penalização do prior puxa levemente para 4).
    doses = [Dose(12 * i, 1000, "iv_infusao", 1) for i in range(4)]
    tempos = (37, 37.5, 39, 42, 45, 47.9)
    coletas = [Coleta(t, m2.concentracao_2cpt_mg_l(t, doses, 6.0, V1, Q, V2)) for t in tempos]
    r = m2.estimar_map_2cpt(_prior(sigma_prop=0.05, sigma_adit_mg_l=0.1), doses, coletas)
    assert r.convergiu
    assert r.cl_l_h == pytest.approx(6.0, rel=0.05)
    assert r.prever_mg_l(47.9) == pytest.approx(coletas[-1].conc_mg_l, rel=0.03)
    # AUC24 do último dia com os parâmetros individuais ≈ dose diária/CLi
    assert r.auc_mg_h_l(24, 48) == pytest.approx(2000 / r.cl_l_h, rel=0.03)


@pytest.mark.parametrize("doses, coletas, msg", [
    ([], [Coleta(2, 10)], "histórico"),
    ([Dose(0, 1000, "iv_infusao", 1)], [], "ao menos uma"),
    ([Dose(0, 1000, "iv_infusao", 1)], [Coleta(0, 10)], "posterior"),
    ([Dose(0, 500, "oral")], [Coleta(2, 10)], "só vias IV"),
])
def test_map_entradas_invalidas(doses, coletas, msg):
    with pytest.raises(ValueError, match=msg):
        m2.estimar_map_2cpt(_prior(), doses, coletas)
