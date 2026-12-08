"""Testes da fenitoína (Michaelis-Menten + fração livre medida ou estimada).

STATUS: aguardando conferência independente pelo pesquisador.

Concentrações em µg/mL (= mg/L); doses em mg/dia do mesmo produto e via.
"""

import pytest

from mtmcalc.core import fenitoina as f
from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel
from mtmcalc.core.unidades import ureia_para_bun_mg_dl


def codigos(alertas):
    return [a.codigo for a in alertas]


ESTAVEL = dict(paciente_critico=False, dialise=False, valproato=False)

# ---------------------------------------------------------------- escopo e unidades


def test_faixa_etaria():
    assert f.faixa_etaria(40) is False
    assert f.faixa_etaria(65) is True
    with pytest.raises(ForaDoEscopo):
        f.faixa_etaria(17)
    with pytest.raises(ValueError):
        f.faixa_etaria(-1)


def test_conversao_umol():
    # 79,2 µmol/L ÷ 3,96 = 20 mg/L (ILAE: 10-20 mg/L = 40-79 µmol/L)
    assert f.umol_l_para_mg_l(79.2) == pytest.approx(20.0)


def test_ureia_para_bun():
    # 60 mg/dL de ureia × 28,014/60,056 = 27,988 mg/dL de BUN
    assert ureia_para_bun_mg_dl(60) == pytest.approx(27.988, abs=1e-3)
    with pytest.raises(ValueError):
        ureia_para_bun_mg_dl(0)


# ---------------------------------------------------------------- fração livre


def test_winter_tozer():
    # Total 8, albumina 2,5 g/dL: corrigida = 8/(0,2 × 2,5 + 0,1) = 8/0,6 = 13,333; livre = 1,3333
    assert f.livre_winter_tozer(8, 2.5) == pytest.approx(1.33333, abs=1e-5)
    # Total 15, albumina 4,5: 15/(0,9 + 0,1) = 15 → livre 1,5 (albumina normal: fu = 0,10)
    assert f.livre_winter_tozer(15, 4.5) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="g/dL"):
        f.livre_winter_tozer(15, 35)   # albumina em g/L por engano


def test_barra():
    # Total 12, 60 anos, albumina 2,5 g/dL, BUN 28, paciente crítico:
    # 1,69 + 0,139 × 12 − 0,008 × 60 − 0,424 × 2,5 + 0,010 × 28 + 0,288
    # = 1,69 + 1,668 − 0,48 − 1,06 + 0,28 + 0,288 = 2,386
    assert f.livre_barra(total_mg_l=12, idade_anos=60, albumina_g_dl=2.5, bun_mg_dl=28,
                         paciente_critico=True) == pytest.approx(2.386)
    # Não crítico: − 0,288 → 2,098
    assert f.livre_barra(total_mg_l=12, idade_anos=60, albumina_g_dl=2.5, bun_mg_dl=28,
                         paciente_critico=False) == pytest.approx(2.098)


def test_barra_nao_positiva_fora_da_validade():
    # Total 1, 90 anos, albumina 5, BUN 5, não crítico:
    # 1,69 + 0,139 − 0,72 − 2,12 + 0,05 = −0,961 → recusa
    with pytest.raises(ForaDoEscopo, match="Barra"):
        f.livre_barra(total_mg_l=1, idade_anos=90, albumina_g_dl=5, bun_mg_dl=5, paciente_critico=False)


def test_fracao_livre_degrau_1_medida_tem_prioridade():
    # Livre 2,4 com total 12 → fu 0,2, mesmo em paciente crítico com valproato.
    r = f.fracao_livre(total_mg_l=12, idade_anos=60, paciente_critico=True, clcr_ml_min=5, dialise=True,
                       valproato=True, livre_medida_mg_l=2.4, albumina_g_dl=2.5, bun_mg_dl=28)
    assert (r.fonte, r.fu, r.alertas) == ("medida", pytest.approx(0.2), [])
    with pytest.raises(ValueError, match="menor que a total"):
        f.fracao_livre(total_mg_l=12, idade_anos=60, livre_medida_mg_l=12, clcr_ml_min=None, **ESTAVEL)


@pytest.mark.parametrize("mudanca", [
    dict(clcr_ml_min=9.9), dict(dialise=True), dict(valproato=True),
    dict(paciente_critico=True, bun_mg_dl=None),
])
def test_fracao_livre_degrau_3_sem_equacao_valida(mudanca):
    base = dict(total_mg_l=12, idade_anos=60, clcr_ml_min=80, albumina_g_dl=2.5, bun_mg_dl=28, **ESTAVEL)
    r = f.fracao_livre(**{**base, **mudanca})
    assert (r.fonte, r.fu) == ("indisponivel", None)
    assert codigos(r.alertas) == ["PHT_MEDIR_LIVRE"]
    assert r.alertas[0].nivel is Nivel.CRITICO


def test_fracao_livre_degrau_2():
    # Crítico com albumina e BUN → Barra (2,386; fu = 2,386/12 = 0,19883), alerta de atenção.
    r = f.fracao_livre(total_mg_l=12, idade_anos=60, paciente_critico=True, clcr_ml_min=80, dialise=False,
                       valproato=False, albumina_g_dl=2.5, bun_mg_dl=28)
    assert r.fonte == "barra" and r.fu == pytest.approx(0.198833, abs=1e-6)
    assert r.alertas[0].nivel is Nivel.ATENCAO
    # Estável com albumina → Winter-Tozer (informativo); ClCr exatamente 10 ainda é válido.
    r = f.fracao_livre(total_mg_l=8, idade_anos=60, clcr_ml_min=10, albumina_g_dl=2.5, **ESTAVEL)
    assert r.fonte == "winter_tozer" and r.livre_mg_l == pytest.approx(1.33333, abs=1e-5)
    assert codigos(r.alertas) == ["PHT_LIVRE_ESTIMADA_WT"]
    # Estável sem albumina → fu padrão 0,10.
    r = f.fracao_livre(total_mg_l=8, idade_anos=60, clcr_ml_min=None, **ESTAVEL)
    assert (r.fonte, r.fu) == ("padrao", 0.10)
    assert codigos(r.alertas) == ["PHT_ALBUMINA_NAO_INFORMADA"]


def test_alvo_total_individual():
    # fu 0,10: alvo livre 1,5 → 15; fu 0,20: → 7,5
    assert f.alvo_total_individual(1.5, 0.10) == pytest.approx(15)
    assert f.alvo_total_individual(1.5, 0.20) == pytest.approx(7.5)
    with pytest.raises(ValueError):
        f.alvo_total_individual(1.5, 1.0)


# ---------------------------------------------------------------- Michaelis-Menten


def test_um_nivel():
    # 300 mg/dia, total 8. Km 5: Vmax = 300 × (5 + 8)/8 = 487,5; alvo 15: 487,5 × 15/(5 + 15) = 365,625
    # Km 6: Vmax = 300 × 14/8 = 525; alvo 15: 525 × 15/21 = 375
    assert f.vmax_um_nivel(dose_mg_dia=300, conc_mg_l=8, km_mg_l=5) == pytest.approx(487.5)
    assert f.dose_michaelis_menten(vmax_mg_dia=487.5, km_mg_l=5, conc_alvo_mg_l=15) == pytest.approx(365.625)
    assert f.vmax_um_nivel(dose_mg_dia=300, conc_mg_l=8, km_mg_l=6) == pytest.approx(525)
    assert f.dose_michaelis_menten(vmax_mg_dia=525, km_mg_l=6, conc_alvo_mg_l=15) == pytest.approx(375)


def test_dois_niveis():
    # 300 mg/dia → 8; 400 mg/dia → 16.
    # Km = (400 − 300)/(300/8 − 400/16) = 100/(37,5 − 25) = 8 mg/L
    # Vmax = 300 + 8 × 300/8 = 600 mg/dia ; alvo 15: 600 × 15/(8 + 15) = 391,304
    # Conferência: 600 × 16/(8 + 16) = 400 ✓; 600 × 8/16 = 300 ✓
    vmax, km = f.vmax_km_dois_niveis(dose1_mg_dia=300, conc1_mg_l=8, dose2_mg_dia=400, conc2_mg_l=16)
    assert (vmax, km) == (pytest.approx(600), pytest.approx(8))


@pytest.mark.parametrize("c2, motivo", [(10, "incoerentes"), (8, "incoerentes")])
def test_dois_niveis_incoerentes(c2, motivo):
    # 400 mg com 10 (= proporcional: 300/8 = 37,5 e 400/10 = 40 → Km negativo) e com 8 (igual) → recusa.
    with pytest.raises(ValueError, match=motivo):
        f.vmax_km_dois_niveis(dose1_mg_dia=300, conc1_mg_l=8, dose2_mg_dia=400, conc2_mg_l=c2)
    with pytest.raises(ValueError, match="doses diferentes"):
        f.vmax_km_dois_niveis(dose1_mg_dia=300, conc1_mg_l=8, dose2_mg_dia=300, conc2_mg_l=10)


# ---------------------------------------------------------------- ataque


def test_ataque():
    # 70 kg × 20 mg/kg = 1.400 mg de fenitoína sódica = 1.400 × 46/50 = 1.288 mg de base. Sem alerta.
    r = f.dose_ataque(idade_anos=40, peso_kg=70, mg_kg=20)
    assert (r.dose_sal_mg, r.dose_base_mg, r.alertas) == (pytest.approx(1400), pytest.approx(1288), [])
    # 90 kg × 20 = 1.800 > 1.500 → atenção, sem corte. 70 × 25 → fora de 15-20.
    r = f.dose_ataque(idade_anos=40, peso_kg=90, mg_kg=20)
    assert r.dose_sal_mg == pytest.approx(1800) and codigos(r.alertas) == ["PHT_ATAQUE_ACIMA_MAXIMO"]
    assert codigos(f.dose_ataque(idade_anos=40, peso_kg=70, mg_kg=25).alertas) == [
        "PHT_ATAQUE_MG_KG", "PHT_ATAQUE_ACIMA_MAXIMO"]   # 70 × 25 = 1.750 > 1.500


# ---------------------------------------------------------------- alertas


@pytest.mark.parametrize("total, esperado", [
    (9.9, ["PHT_NIVEL_ABAIXO"]), (10, []), (20, []), (20.1, ["PHT_NIVEL_ACIMA"]), (30, ["PHT_NIVEL_CRITICO"]),
])
def test_alertas_nivel_pela_total(total, esperado):
    livre = f.FracaoLivre("padrao", total * 0.1, 0.1, [])
    assert codigos(f.alertas_nivel(total_mg_l=total, livre=livre)) == esperado


@pytest.mark.parametrize("livre_valor, esperado", [
    (0.9, ["PHT_NIVEL_ABAIXO"]), (1.0, []), (2.0, []), (2.1, ["PHT_NIVEL_ACIMA"]), (3.0, ["PHT_NIVEL_CRITICO"]),
])
def test_alertas_nivel_pela_livre(livre_valor, esperado):
    # Total 12 "normal", mas a livre manda.
    livre = f.FracaoLivre("medida", livre_valor, livre_valor / 12, [])
    assert codigos(f.alertas_nivel(total_mg_l=12, livre=livre)) == esperado


def test_outros_alertas():
    assert f.alerta_equilibrio(7) == []
    assert codigos(f.alerta_equilibrio(6.9)) == ["PHT_FORA_EQUILIBRIO"]
    assert codigos(f.alerta_idoso(True)) == ["PHT_IDOSO"] and f.alerta_idoso(False) == []
    # Vmax 487,5 mg/dia em 70 kg = 6,96 mg/kg/dia (na faixa 5-9); em 40 kg = 12,2 → informativo.
    assert f.alerta_vmax(487.5, 70) == []
    assert codigos(f.alerta_vmax(487.5, 40)) == ["PHT_VMAX_ATIPICO"]
    assert f.alerta_alvo(1.5) == [] and codigos(f.alerta_alvo(2.5)) == ["PHT_ALVO_FORA_FAIXA"]


# ---------------------------------------------------------------- fluxo


def test_ajuste_um_nivel_estavel_sem_albumina():
    # 300 mg/dia, total 8, alvo livre 1,5 → fu 0,10 → alvo total 15 → 365,625 (Km 5) e 375 (Km 6).
    r = f.ajustar(idade_anos=40, dose_mg_dia=300, total_mg_l=8, dias_desde_mudanca=14, alvo_livre_mg_l=1.5,
                  peso_kg=70, **ESTAVEL)
    assert r.metodo == "um_nivel" and r.alvo_total_mg_l == pytest.approx(15)
    assert r.km_mg_l == (5.0, 6.0)
    assert r.dose_nova_mg_dia == (pytest.approx(365.625), pytest.approx(375))
    assert codigos(r.alertas) == ["PHT_ALBUMINA_NAO_INFORMADA", "PHT_NIVEL_ABAIXO"]


def test_ajuste_dois_niveis():
    # 300 → 8 (anterior); 400 → 16 (atual): Km 8, Vmax 600, alvo total 15 → 391,304 mg/dia.
    r = f.ajustar(idade_anos=40, dose_mg_dia=400, total_mg_l=16, dias_desde_mudanca=14, alvo_livre_mg_l=1.5,
                  dose_anterior_mg_dia=300, total_anterior_mg_l=8, peso_kg=70, **ESTAVEL)
    assert r.metodo == "dois_niveis"
    assert r.vmax_mg_dia == (pytest.approx(600),) and r.km_mg_l == (pytest.approx(8),)
    assert r.dose_nova_mg_dia == (pytest.approx(391.304, abs=1e-3),)
    # Vmax 600/70 = 8,57 mg/kg/dia: na faixa. Total 16 na faixa 10-20.
    assert codigos(r.alertas) == ["PHT_ALBUMINA_NAO_INFORMADA"]


def test_ajuste_paciente_critico_com_barra():
    # Total 12, 60 anos, albumina 2,5, BUN 28, crítico: livre estimada 2,386 (> 2: atenção); fu 0,198833.
    # Alvo livre 1,5 → alvo total = 1,5/0,198833 = 7,5440
    # Km 5: Vmax = 300 × 17/12 = 425; dose = 425 × 7,5440/(5 + 7,5440) = 255,596
    # Km 6: Vmax = 300 × 18/12 = 450; dose = 450 × 7,5440/(6 + 7,5440) = 250,650
    r = f.ajustar(idade_anos=60, dose_mg_dia=300, total_mg_l=12, dias_desde_mudanca=10, alvo_livre_mg_l=1.5,
                  paciente_critico=True, dialise=False, valproato=False, clcr_ml_min=60, albumina_g_dl=2.5,
                  bun_mg_dl=28)
    assert r.livre.fonte == "barra"
    assert r.alvo_total_mg_l == pytest.approx(7.5440, abs=1e-4)
    assert r.dose_nova_mg_dia == (pytest.approx(255.596, abs=1e-3), pytest.approx(250.650, abs=1e-3))
    assert codigos(r.alertas) == ["PHT_LIVRE_ESTIMADA_BARRA", "PHT_NIVEL_ACIMA"]


def test_ajuste_sem_livre_valida_nao_calcula_dose():
    # ClCr 8 sem livre medida → sem dose, alerta crítico; total 12 interpretada só pela faixa total (12: ok).
    r = f.ajustar(idade_anos=70, dose_mg_dia=300, total_mg_l=12, dias_desde_mudanca=3, alvo_livre_mg_l=1.5,
                  clcr_ml_min=8, albumina_g_dl=2.5, **ESTAVEL)
    assert r.metodo == "sem_dose" and r.dose_nova_mg_dia == ()
    assert codigos(r.alertas) == ["PHT_MEDIR_LIVRE", "PHT_FORA_EQUILIBRIO", "PHT_IDOSO"]


def test_ajuste_exige_par_completo_do_nivel_anterior():
    with pytest.raises(ValueError, match="dose anterior e o nível anterior"):
        f.ajustar(idade_anos=40, dose_mg_dia=400, total_mg_l=16, dias_desde_mudanca=14, alvo_livre_mg_l=1.5,
                  dose_anterior_mg_dia=300, **ESTAVEL)
