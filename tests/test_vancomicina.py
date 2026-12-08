"""Testes da vancomicina (motor clássico guiado por AUC24).

STATUS: CONFERIDO pelo pesquisador em 2026-12-04.

Tempos dos níveis contados do INÍCIO da infusão da dose monitorada.
"""

import pytest

from mtmcalc.core import vancomicina as v
from mtmcalc.core._validacao import ForaDoEscopo

def codigos(alertas):
    return [a.codigo for a in alertas]

BASE = dict(nefrotoxico_concomitante=False, funcao_renal_instavel=False)

# ---------------------------------------------------------------- AUC por dois níveis

def test_auc_caso_redondo():
    # Dose 1500 mg a cada 12 h, infusão de 1 h. Pico 40 mg/L em t = 2 h; vale 10 mg/L em t = 10 h.
    # ke   = ln(40/10) / (10 - 2) = 1,386294 / 8 = 0,173287 h-1
    # Cmax = 40 x e^(0,173287 x (2 - 1)) = 40 x 1,189207 = 47,5683 mg/L
    # Cmin = 10 x e^(-0,173287 x (12 - 10)) = 10 x 0,707107 = 7,0711 mg/L
    # AUCinf  = (47,5683 + 7,0711)/2 x 1 = 27,3197
    # AUCelim = (47,5683 - 7,0711)/0,173287 = 40,4972/0,173287 = 233,7005
    # AUC12 = 261,0202 ; AUC24 = 261,0202 x 24/12 = 522,04 mg·h/L
    r = v.auc24_dois_niveis(intervalo_h=12, tempo_infusao_h=1, pico_mg_l=40, tempo_pico_h=2,
                            vale_mg_l=10, tempo_vale_h=10)
    assert r.ke_h == pytest.approx(0.173287, abs=1e-6)
    assert r.cmax_mg_l == pytest.approx(47.5683, abs=1e-4)
    assert r.cmin_mg_l == pytest.approx(7.0711, abs=1e-4)
    assert r.auc_intervalo_mg_h_l == pytest.approx(261.0202, abs=1e-3)
    assert r.auc24_mg_h_l == pytest.approx(522.04, abs=0.01)
    assert r.vale_de_outro_intervalo is False

def test_auc_paciente_simulado_recupera_500():
    # Paciente simulado, 1 compartimento: V = 50 L, CL = 4 L/h (k = 0,08 h-1), 1000 mg a cada 12 h, infusão 1 h.
    # AUC24 verdadeira = (1000/4) x 24/12 = 500 mg·h/L.
    # Cmax real = (1000/1)/(0,08 x 50) x (1 - e^-0,08)/(1 - e^-0,96) = 31,147 mg/L
    # Pico em t = 2 h: 31,147 x e^-0,08 = 28,75; vale em t = 11,5 h: 31,147 x e^(-0,08 x 10,5) = 13,45 (arredondados)
    # ke = ln(28,75/13,45)/9,5 = 0,079964; AUC24 = 499,78 (mesmo caso da calculadora AUC24 v2.0.2)
    r = v.auc24_dois_niveis(intervalo_h=12, tempo_infusao_h=1, pico_mg_l=28.75, tempo_pico_h=2,
                            vale_mg_l=13.45, tempo_vale_h=11.5)
    assert r.auc24_mg_h_l == pytest.approx(499.78, abs=0.01)

def test_vale_do_intervalo_anterior_equivale_ao_fim_do_intervalo():
    # Vale 0,5 h antes da dose monitorada (t = -0,5) = t = 11,5 h no intervalo, em equilíbrio:
    # mesmo resultado do teste anterior (499,78), mas marcado como de outro intervalo.
    r = v.auc24_dois_niveis(intervalo_h=12, tempo_infusao_h=1, pico_mg_l=28.75, tempo_pico_h=2,
                            vale_mg_l=13.45, tempo_vale_h=-0.5)
    assert r.auc24_mg_h_l == pytest.approx(499.78, abs=0.01)
    assert r.vale_de_outro_intervalo is True

@pytest.mark.parametrize("mudanca, motivo", [
    (dict(pico_mg_l=10), "pico deve ser maior"),
    (dict(tempo_pico_h=1), "depois do fim da infusão"),
    (dict(tempo_vale_h=12.5), "depois do fim do intervalo"),
    (dict(tempo_vale_h=-12.5), "mais de um intervalo"),
    (dict(tempo_vale_h=1.5), "posterior ao pico"),
    (dict(tempo_infusao_h=12), "menor que o intervalo"),
    (dict(vale_mg_l=0), "maior que zero"),
])
def test_auc_entradas_impossiveis(mudanca, motivo):
    entradas = dict(intervalo_h=12, tempo_infusao_h=1, pico_mg_l=40, tempo_pico_h=2, vale_mg_l=10, tempo_vale_h=10)
    with pytest.raises(ValueError, match=motivo):
        v.auc24_dois_niveis(**{**entradas, **mudanca})

# ---------------------------------------------------------------- dose, contínua, ataque

def test_dose_proporcional():
    # 3000 mg/dia com AUC 522,04: para 400 -> 3000 x 400/522,04 = 2298,67 mg/dia
    assert v.dose_diaria_proporcional_mg(3000, 522.0404, 400) == pytest.approx(2298.67, abs=0.01)

def test_infusao_continua_auc():
    # AUC24 = 15 x 24 = 360 mg·h/L
    assert v.auc24_infusao_continua(15) == pytest.approx(360)

def test_dose_ataque_e_teto():
    # 80 kg x 25 mg/kg = 2000 mg ; 120 kg x 30 mg/kg = 3600 -> teto 3000 mg
    assert v.dose_ataque_mg(peso_kg=80, mg_kg=25) == pytest.approx(2000)
    assert v.dose_ataque_mg(peso_kg=120, mg_kg=30) == pytest.approx(3000)

def test_calcular_ataque_alertas():
    r = v.calcular_ataque(idade_anos=50, peso_kg=120, mg_kg=30, contexto="obeso")
    assert r.dose_mg == pytest.approx(3000)
    assert codigos(r.alertas) == ["VAN_ATAQUE_MG_KG", "VAN_ATAQUE_TETO"]   # 30 fora de 20–25; 3600 > 3000
    assert v.calcular_ataque(idade_anos=50, peso_kg=80, mg_kg=25, contexto="intermitente").alertas == []
    assert codigos(v.calcular_ataque(idade_anos=50, peso_kg=80, mg_kg=25, contexto="continua").alertas) \
        == ["VAN_ATAQUE_MG_KG"]                                            # 25 fora de 15–20
    with pytest.raises(ValueError):
        v.calcular_ataque(idade_anos=50, peso_kg=80, mg_kg=25, contexto="hemodialise")

# ---------------------------------------------------------------- fluxos

def test_fluxo_intermitente_tipico():
    # Caso redondo: 1500 mg a cada 12 h = 3000 mg/dia; AUC24 522,04 (na faixa).
    # Alvo 500: 3000 x 500/522,04 = 2873,34 ; para 400: 2298,67 ; para 600: 3448,01 mg/dia
    r = v.ajustar_intermitente(idade_anos=60, dose_mg=1500, intervalo_h=12, tempo_infusao_h=1, pico_mg_l=40,
                               tempo_pico_h=2, vale_mg_l=10, tempo_vale_h=10, numero_dose_monitorada=4,
                               auc_alvo_mg_h_l=500, **BASE)
    assert r.dose_diaria_atual_mg == pytest.approx(3000)
    assert r.auc24_mg_h_l == pytest.approx(522.04, abs=0.01)
    assert r.dose_diaria_nova_mg == pytest.approx(2873.34, abs=0.01)
    assert r.dose_diaria_auc400_mg == pytest.approx(2298.67, abs=0.01)
    assert r.dose_diaria_auc600_mg == pytest.approx(3448.01, abs=0.01)
    assert codigos(r.alertas) == ["VAN_MIC_PRESUMIDA"]

def test_fluxo_intermitente_varios_alertas():
    # Pico 0,5 h após a infusão (t = 1,5), 3ª dose, vale do intervalo anterior, alvo 700, obeso 100 kg/170 cm
    # (IMC 34,6) com 3000 mg a cada 12 h = 6000 mg/dia, creatinina 0,8 -> 1,3 (+0,5), nefrotóxico.
    r = v.ajustar_intermitente(idade_anos=45, dose_mg=3000, intervalo_h=12, tempo_infusao_h=1, pico_mg_l=40,
                               tempo_pico_h=1.5, vale_mg_l=10, tempo_vale_h=-1, numero_dose_monitorada=3,
                               auc_alvo_mg_h_l=700, nefrotoxico_concomitante=True, funcao_renal_instavel=False,
                               peso_kg=100, altura_cm=170, creatinina_basal_mg_dl=0.8, creatinina_atual_mg_dl=1.3)
    assert set(codigos(r.alertas)) >= {"VAN_PICO_FORA_JANELA", "VAN_FORA_EQUILIBRIO", "VAN_INTERVALOS_DIFERENTES",
                                       "VAN_MIC_PRESUMIDA", "VAN_LESAO_RENAL", "VAN_OBESO_DOSE_ALTA",
                                       "VAN_MONITORAR", "VAN_ALVO_FORA_FAIXA"}

def test_fluxo_continua():
    # Css 15 mg/L -> AUC 360 (< 400). 2000 mg/dia; alvo 500: 2000 x 500/360 = 2777,78 mg/dia
    r = v.ajustar_continua(idade_anos=70, dose_diaria_mg=2000, css_mg_l=15, auc_alvo_mg_h_l=500, **BASE)
    assert r.auc24_mg_h_l == pytest.approx(360)
    assert r.dose_diaria_nova_mg == pytest.approx(2777.78, abs=0.01)
    assert codigos(r.alertas) == ["VAN_AUC_ABAIXO", "VAN_MIC_PRESUMIDA"]
    assert r.detalhe is None

def test_adulto_apenas():
    with pytest.raises(ForaDoEscopo):
        v.ajustar_continua(idade_anos=17, dose_diaria_mg=2000, css_mg_l=20, auc_alvo_mg_h_l=500, **BASE)

# ---------------------------------------------------------------- alertas um a um

@pytest.mark.parametrize("auc, esperado", [(399, ["VAN_AUC_ABAIXO"]), (400, []), (600, []), (601, ["VAN_AUC_ACIMA"])])
def test_alertas_auc(auc, esperado):
    assert codigos(v.alertas_auc(auc)) == esperado

@pytest.mark.parametrize("tempo_pico, dispara", [(1.9, True), (2.0, False), (4.0, False), (4.1, True)])
def test_janela_pico(tempo_pico, dispara):
    # infusão de 1 h: janela de 1 a 3 h após o fim = t de 2 a 4 h desde o início
    assert bool(v.alerta_janela_pico(tempo_pico, 1)) is dispara

def test_equilibrio():
    assert codigos(v.alerta_equilibrio(3)) == ["VAN_FORA_EQUILIBRIO"]
    assert v.alerta_equilibrio(4) == []
    with pytest.raises(ValueError):
        v.alerta_equilibrio(0)

@pytest.mark.parametrize("basal, atual, dispara", [
    (1.0, 1.5, True),    # +0,5 mg/dL
    (0.6, 0.9, True),    # +50%
    (1.0, 1.4, False),   # +0,4 e +40%
    (0.6, 0.85, False),  # +0,25 e +41,7%
])
def test_lesao_renal(basal, atual, dispara):
    assert bool(v.alerta_lesao_renal(basal, atual)) is dispara
    assert v.alerta_lesao_renal(None, atual) == []

@pytest.mark.parametrize("peso, dose, esperado", [
    (100, 3500, []),                          # IMC 34,6, <= 4000
    (100, 4200, ["VAN_OBESO_MONITORAR"]),     # > 4000
    (100, 4800, ["VAN_OBESO_DOSE_ALTA"]),     # > 4500
    (70, 4800, []),                           # IMC 24,2: não obeso
])
def test_obesidade(peso, dose, esperado):
    assert codigos(v.alertas_obesidade(peso, 170, dose)) == esperado

def test_monitoramento():
    assert v.alerta_monitoramento(False, False) == []
    assert codigos(v.alerta_monitoramento(False, True)) == ["VAN_MONITORAR"]
    with pytest.raises(TypeError):
        v.alerta_monitoramento("sim", False)

def test_intervalos_diferentes():
    assert codigos(v.alerta_intervalos_diferentes(True)) == ["VAN_INTERVALOS_DIFERENTES"]
    assert v.alerta_intervalos_diferentes(False) == []

@pytest.mark.parametrize("conc, esperado", [(12, ["VAN_PRE_DIALISE_ABAIXO"]), (15, []), (20, []),
                                            (22, ["VAN_PRE_DIALISE_ACIMA"])])
def test_pre_dialise(conc, esperado):
    assert codigos(v.alertas_pre_dialise(conc)) == esperado

def test_mic_sempre_informativo():
    (alerta,) = v.alerta_mic()
    assert alerta.nivel.value == "informativo"
    assert "MIC presumida de 1 µg/mL" in alerta.mensagem
