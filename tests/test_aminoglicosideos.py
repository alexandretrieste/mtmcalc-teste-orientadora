"""Testes de gentamicina e amicacina (motor clássico, Sawchuk-Zaske com dois níveis).

STATUS: aguardando conferência independente pelo pesquisador.

Tempos dos níveis contados do INÍCIO da infusão da dose monitorada.
Notação das contas: e^x = exponencial; ln = logaritmo natural.
"""

import pytest

from mtmcalc.core import aminoglicosideos as a
from mtmcalc.core._validacao import ForaDoEscopo
from mtmcalc.core.alertas import Nivel


def codigos(alertas):
    return [x.codigo for x in alertas]


BASE = dict(dialise=False)

# ---------------------------------------------------------------- população e escopo


@pytest.mark.parametrize("idade, critico, esperado", [
    (40, False, "adulto"), (40, True, "critico"), (18, False, "adulto"),
    (17.9, False, "pediatria"), (17.9, True, "pediatria"), (0.1, False, "pediatria"),
])
def test_populacao(idade, critico, esperado):
    assert a.populacao(idade_anos=idade, paciente_critico=critico, **BASE) == esperado


def test_neonato_e_dialise_fora_do_escopo():
    # 1 mês = 1/12 ano = 0,0833; 0,05 ano ≈ 18 dias → neonato.
    with pytest.raises(ForaDoEscopo, match="neonatos"):
        a.populacao(idade_anos=0.05, paciente_critico=False, **BASE)
    with pytest.raises(ForaDoEscopo, match="hemodiálise"):
        a.populacao(idade_anos=50, paciente_critico=False, dialise=True)


@pytest.mark.parametrize("idade", [-1, 131, float("nan"), "40"])
def test_idade_impossivel(idade):
    with pytest.raises(ValueError):
        a.populacao(idade_anos=idade, paciente_critico=False, **BASE)


# ---------------------------------------------------------------- peso


def test_peso_adulto_real_abaixo_de_imc_30():
    # 70 kg, 175 cm: IMC = 70/1,75² = 22,86 → peso real.
    p = a.peso_para_dose_adulto(peso_kg=70, altura_cm=175, sexo="M")
    assert (p.peso_kg, p.descritor, p.alertas) == (70.0, "real", [])


def test_peso_adulto_ajustado_imc_30_a_35():
    # 100 kg, 170 cm, M: IMC = 100/1,7² = 34,60 → ajustado, sem alerta de especialista.
    # IBW Devine: 170/2,54 = 66,929 pol; 50 + 2,3 x 6,929 = 65,937 kg
    # Ajustado = 65,937 + 0,4 x (100 - 65,937) = 65,937 + 13,625 = 79,562 kg
    p = a.peso_para_dose_adulto(peso_kg=100, altura_cm=170, sexo="M")
    assert p.descritor == "ajustado"
    assert p.peso_kg == pytest.approx(79.562, abs=1e-3)
    assert p.alertas == []


def test_peso_adulto_imc_35_pede_especialista():
    # 105 kg, 170 cm: IMC = 36,33 → ajustado + alerta de atenção.
    p = a.peso_para_dose_adulto(peso_kg=105, altura_cm=170, sexo="M")
    assert p.descritor == "ajustado"
    assert codigos(p.alertas) == ["AMG_IMC_ESPECIALISTA"]
    assert p.alertas[0].nivel is Nivel.ATENCAO


def test_peso_adulto_magro_por_opcao():
    # 100 kg, 170 cm, M: IMC 34,602; LBW = 9270 x 100 / (6680 + 216 x 34,602) = 927000/14154,08 = 65,493 kg
    p = a.peso_para_dose_adulto(peso_kg=100, altura_cm=170, sexo="M", usar_peso_magro=True)
    assert p.descritor == "magro"
    assert p.peso_kg == pytest.approx(65.493, abs=1e-3)


def test_peso_pediatria():
    # Não obesa: real. Obesa (IMC > p95): ideal 30 + 0,4 x (50 - 30) = 38 kg.
    assert a.peso_para_dose_pediatria(peso_kg=50, obeso_imc_acima_p95=False).peso_kg == 50
    p = a.peso_para_dose_pediatria(peso_kg=50, obeso_imc_acima_p95=True, peso_ideal_curva_kg=30)
    assert (p.peso_kg, p.descritor) == (pytest.approx(38.0), "ajustado")
    with pytest.raises(ValueError, match="peso ideal"):
        a.peso_para_dose_pediatria(peso_kg=50, obeso_imc_acima_p95=True)


# ---------------------------------------------------------------- 1ª dose


def test_primeira_dose_adulto_genta_na_faixa():
    # 70 kg x 7 mg/kg = 490 mg; faixa adulto 5-7 → sem alerta.
    r = a.primeira_dose(farmaco="gentamicina", idade_anos=50, paciente_critico=False, peso_dose_kg=70, mg_kg=7,
                        **BASE)
    assert r.dose_mg == pytest.approx(490)
    assert r.alertas == []


def test_primeira_dose_amica_critico_abaixo_de_25():
    # Paciente crítico: amica 20 mg/kg < 25 → atenção. 70 x 20 = 1.400 mg.
    r = a.primeira_dose(farmaco="amicacina", idade_anos=50, paciente_critico=True, peso_dose_kg=70, mg_kg=20,
                        **BASE)
    assert r.dose_mg == pytest.approx(1400)
    assert codigos(r.alertas) == ["AMG_PRIMEIRA_DOSE_MG_KG"]
    # O mesmo 20 mg/kg fora da terapia intensiva está na faixa 15-30.
    assert a.primeira_dose(farmaco="amicacina", idade_anos=50, paciente_critico=False, peso_dose_kg=70,
                           mg_kg=20, **BASE).alertas == []


def test_primeira_dose_pediatria_teto_vira_alerta_sem_corte():
    # 8 anos, 50 kg x 7,5 mg/kg = 375 mg > 320 (máximo até 10 anos) → alerta, dose NÃO é cortada.
    r = a.primeira_dose(farmaco="gentamicina", idade_anos=8, paciente_critico=False, peso_dose_kg=50,
                        mg_kg=7.5, **BASE)
    assert r.dose_mg == pytest.approx(375)
    assert codigos(r.alertas) == ["AMG_PRIMEIRA_DOSE_ACIMA_MAXIMO"]


def test_primeira_dose_pediatria_acima_de_10_anos():
    # 14 anos: genta 6-7 mg/kg. 7,5 → fora da faixa. 80 kg x 7,5 = 600 mg:
    # > 560 (não crítico) → alerta de máximo; paciente crítico, máximo 640 → sem alerta de máximo.
    r = a.primeira_dose(farmaco="gentamicina", idade_anos=14, paciente_critico=False, peso_dose_kg=80,
                        mg_kg=7.5, **BASE)
    assert codigos(r.alertas) == ["AMG_PRIMEIRA_DOSE_MG_KG", "AMG_PRIMEIRA_DOSE_ACIMA_MAXIMO"]
    r = a.primeira_dose(farmaco="gentamicina", idade_anos=14, paciente_critico=True, peso_dose_kg=80,
                        mg_kg=7.5, **BASE)
    assert codigos(r.alertas) == ["AMG_PRIMEIRA_DOSE_MG_KG"]


def test_primeira_dose_farmaco_invalido():
    with pytest.raises(ValueError, match="farmaco"):
        a.primeira_dose(farmaco="tobramicina", idade_anos=50, paciente_critico=False, peso_dose_kg=70,
                        mg_kg=7, **BASE)


# ---------------------------------------------------------------- Sawchuk-Zaske


def test_sawchuk_zaske_caso_redondo_primeira_dose():
    # Caso A: genta 480 mg a cada 24 h, infusão 0,5 h, 1ª dose. C1 = 16 em t = 1 h; C2 = 4 em t = 7 h.
    # ke   = ln(16/4)/(7 - 1) = 1,386294/6 = 0,231049 h-1 ; t½ = 0,693147/0,231049 = 3,0000 h
    # Cmax = 16 x e^(0,231049 x 0,5) = 16 x 1,122462 = 17,9594
    # Cmin = 4 x e^(-0,231049 x 17) = 4 x 0,019686 = 0,07875
    # C0 = 0 (1ª dose); e^(-ke x 0,5) = 0,890899 ; 1 - 0,890899 = 0,109101
    # V    = (480/0,5) x 0,109101 / (0,231049 x 17,9594) = 104,737/4,14950 = 25,2409 L
    # CL   = 0,231049 x 25,2409 = 5,8319 L/h
    # AUCτ = (0 + 17,9594)/2 x 0,5 + (17,9594 - 0,07875)/0,231049 = 4,4899 + 77,3889 = 81,8788
    # cauda = (0,07875 - 0)/0,231049 = 0,3408 ; AUC24 = (81,8788 + 0,3408) x 24/24 = 82,2196
    p = a.sawchuk_zaske(dose_mg=480, intervalo_h=24, tempo_infusao_h=0.5, conc1_mg_l=16, tempo1_h=1,
                        conc2_mg_l=4, tempo2_h=7, primeira_dose=True)
    assert p.ke_h == pytest.approx(0.231049, abs=1e-6)
    assert p.meia_vida_h == pytest.approx(3.0, abs=1e-4)
    assert p.cmax_mg_l == pytest.approx(17.9594, abs=1e-4)
    assert p.cmin_mg_l == pytest.approx(0.07875, abs=1e-5)
    assert p.v_l == pytest.approx(25.2409, abs=1e-4)
    assert p.cl_l_h == pytest.approx(5.8319, abs=1e-4)
    assert p.auc_intervalo_mg_h_l == pytest.approx(81.8788, abs=1e-3)
    assert p.auc24_mg_h_l == pytest.approx(82.2196, abs=1e-3)


def test_paciente_simulado_em_equilibrio_recupera_v_e_cl():
    # Paciente simulado 1 compartimento: V = 20 L, CL = 2 L/h (ke = 0,1), 400 mg a cada 24 h, infusão 1 h.
    # Cmax,ss = 400 x (1 - e^-0,1)/(20 x 0,1 x (1 - e^-2,4)) = 400 x 0,095163/(2 x 0,909282) = 20,931367
    # C(1,5) = 20,931367 x e^-0,05 = 19,910532 ; C(10) = 20,931367 x e^-0,9 = 8,510059
    # Esperado: ke 0,1; V 20; CL 2. AUC24 verdadeira = 400/2 = 200; a fórmula com trapézio na infusão
    # dá 199,8431 (subestima 0,08%, como descrito em Pai 2014).
    p = a.sawchuk_zaske(dose_mg=400, intervalo_h=24, tempo_infusao_h=1, conc1_mg_l=19.910532, tempo1_h=1.5,
                        conc2_mg_l=8.510059, tempo2_h=10, primeira_dose=False)
    assert p.ke_h == pytest.approx(0.1, abs=1e-6)
    assert p.v_l == pytest.approx(20.0, abs=1e-4)
    assert p.cl_l_h == pytest.approx(2.0, abs=1e-5)
    assert p.auc24_mg_h_l == pytest.approx(199.8431, abs=1e-3)


def test_paciente_simulado_primeira_dose_projeta_equilibrio():
    # Mesmo paciente, 1ª dose: C fim da infusão = 400 x 0,095163/(20 x 0,1) = 19,032516
    # C(1,5) = 18,104290 ; C(10) = 7,738044. V = 20 e CL = 2 recuperados.
    # AUC0-24 = 180,7596; cauda Cmin/ke = 1,90818/0,1 = 19,0818 → AUC24 em equilíbrio 199,8414
    # (praticamente a mesma do caso em equilíbrio: a 1ª dose já prevê o equilíbrio).
    p = a.sawchuk_zaske(dose_mg=400, intervalo_h=24, tempo_infusao_h=1, conc1_mg_l=18.104290, tempo1_h=1.5,
                        conc2_mg_l=7.738044, tempo2_h=10, primeira_dose=True)
    assert p.v_l == pytest.approx(20.0, abs=1e-4)
    assert p.cl_l_h == pytest.approx(2.0, abs=1e-5)
    assert p.auc_intervalo_mg_h_l == pytest.approx(180.7596, abs=1e-3)
    assert p.auc24_mg_h_l == pytest.approx(199.8414, abs=1e-3)


BASE_SZ = dict(dose_mg=480, intervalo_h=24, tempo_infusao_h=0.5, conc1_mg_l=16, tempo1_h=1, conc2_mg_l=4,
               tempo2_h=7, primeira_dose=True)


@pytest.mark.parametrize("mudanca, motivo", [
    (dict(conc1_mg_l=4), "1º nível deve ser maior"),
    (dict(tempo1_h=0.5), "depois do fim da infusão"),
    (dict(tempo2_h=1), "depois do 1º"),
    (dict(tempo2_h=25), "dentro do intervalo"),
    (dict(tempo_infusao_h=24), "menor que o intervalo"),
    (dict(dose_mg=0), "maior que zero"),
    (dict(conc2_mg_l=-1), "maior que zero"),
])
def test_sawchuk_zaske_entradas_impossiveis(mudanca, motivo):
    with pytest.raises(ValueError, match=motivo):
        a.sawchuk_zaske(**{**BASE_SZ, **mudanca})


def test_projecao_e_dose_para_pico():
    # V 20, ke 0,1, 400 mg/24 h, infusão 1 h: Cmax,ss = 20,931367 (teste acima); Cmin = 20,931367 x e^-2,3
    # = 20,931367 x 0,100259 = 2,098555; AUC24 = 400/(0,1 x 20) = 200.
    pr = a.projetar_equilibrio(ke_h=0.1, v_l=20, dose_mg=400, intervalo_h=24, tempo_infusao_h=1)
    assert pr.cmax_mg_l == pytest.approx(20.931367, abs=1e-5)
    assert pr.cmin_mg_l == pytest.approx(2.098555, abs=1e-5)
    assert pr.auc24_mg_h_l == pytest.approx(200.0)
    # Inversa: a dose que dá Cmax 20,931367 é 400 mg.
    assert a.dose_para_pico_mg(ke_h=0.1, v_l=20, pico_alvo_mg_l=20.931367, intervalo_h=24,
                               tempo_infusao_h=1) == pytest.approx(400, abs=1e-3)


def test_dose_para_auc():
    # 480 mg/dia, AUC 82,2196 → alvo 90: 480 x 90/82,2196 = 525,422 mg a cada 24 h; a cada 48 h: x 2 = 1.050,844.
    assert a.dose_para_auc_mg(dose_diaria_atual_mg=480, auc24_medida_mg_h_l=82.2196, auc24_alvo_mg_h_l=90,
                              intervalo_h=24) == pytest.approx(525.422, abs=1e-3)
    assert a.dose_para_auc_mg(dose_diaria_atual_mg=480, auc24_medida_mg_h_l=82.2196, auc24_alvo_mg_h_l=90,
                              intervalo_h=48) == pytest.approx(1050.844, abs=1e-3)


# ---------------------------------------------------------------- alvos e MIC


def test_mic_padrao_com_aviso_e_mic_medida():
    assert a.mic_usada("gentamicina", None)[0] == 1.0
    mic, al = a.mic_usada("amicacina", None)
    assert mic == 8.0 and codigos(al) == ["AMG_MIC_PRESUMIDA"]
    assert a.mic_usada("amicacina", 4) == (4.0, [])


@pytest.mark.parametrize("farmaco, pop, mic, esperado", [
    ("gentamicina", "adulto", 1, ("auc", 80, 100)),
    ("gentamicina", "critico", 1, ("auc", 80, 120)),
    ("gentamicina", "adulto", 2, ("auc", 160, 200)),     # AUC/MIC 80-100 com MIC 2
    ("gentamicina", "pediatria", 1, ("auc", 80, 100)),
    ("amicacina", "adulto", 8, ("pico", 64, 80)),        # 8 x 8 = 64; 10 x 8 = 80
    ("amicacina", "critico", 4, ("pico", 32, 40)),
    ("amicacina", "pediatria", 2, ("pico", 40, 60)),     # MIC < 4
    ("amicacina", "pediatria", 4, ("pico", 60, 80)),     # MIC >= 4
])
def test_faixa_alvo(farmaco, pop, mic, esperado):
    assert a.faixa_alvo(farmaco, pop, mic) == pytest.approx(esperado)


@pytest.mark.parametrize("farmaco, pop, cmin, esperado", [
    ("gentamicina", "adulto", 0.99, []),
    ("gentamicina", "adulto", 1.0, ["AMG_VALE_ALTO"]),
    ("gentamicina", "critico", 0.5, ["AMG_VALE_ALTO"]),
    ("gentamicina", "critico", 0.49, []),
    ("gentamicina", "pediatria", 1.0, ["AMG_VALE_ALTO"]),
    ("gentamicina", "adulto", 2.0, ["AMG_VALE_CRITICO"]),
    ("amicacina", "adulto", 3.99, []),
    ("amicacina", "adulto", 4.0, ["AMG_VALE_ALTO"]),
    ("amicacina", "critico", 2.5, ["AMG_VALE_ALTO"]),
    ("amicacina", "pediatria", 4.99, []),
    ("amicacina", "pediatria", 5.0, ["AMG_VALE_ALTO"]),
    ("amicacina", "adulto", 10.0, ["AMG_VALE_CRITICO"]),
])
def test_alertas_vale(farmaco, pop, cmin, esperado):
    assert codigos(a.alertas_vale(farmaco, pop, cmin)) == esperado


def test_alerta_vale_critico_tem_nivel_critico():
    assert a.alertas_vale("gentamicina", "adulto", 2.5)[0].nivel is Nivel.CRITICO


def test_alertas_janela_coleta():
    # Adulto, infusão 0,5 h: 1º em t = 1 (0,5 h após o fim) e 2º em t = 7 → sem alerta.
    assert a.alertas_janela_coleta("adulto", tempo_infusao_h=0.5, tempo1_h=1, tempo2_h=7) == []
    # 1º em t = 2 (1,5 h após o fim) e 2º em t = 16 → os dois alertas.
    assert codigos(a.alertas_janela_coleta("adulto", tempo_infusao_h=0.5, tempo1_h=2, tempo2_h=16)) == [
        "AMG_COLETA_1_FORA_JANELA", "AMG_COLETA_2_FORA_JANELA"]
    # Criança: 2 h e 6 h do início → sem alerta; 1 h e 9 h → os dois.
    assert a.alertas_janela_coleta("pediatria", tempo_infusao_h=0.5, tempo1_h=2, tempo2_h=6) == []
    assert codigos(a.alertas_janela_coleta("pediatria", tempo_infusao_h=0.5, tempo1_h=1, tempo2_h=9)) == [
        "AMG_COLETA_1_FORA_JANELA", "AMG_COLETA_2_FORA_JANELA"]


def test_alertas_alvo_escolhido():
    assert a.alertas_alvo_escolhido("gentamicina", "adulto", 1, 90) == []
    assert codigos(a.alertas_alvo_escolhido("gentamicina", "adulto", 1, 110)) == ["AMG_ALVO_FORA_FAIXA"]
    assert a.alertas_alvo_escolhido("gentamicina", "critico", 1, 110) == []
    # Amicacina adulto, MIC 8: < 64 → atenção; > 80 → informativo.
    assert a.alertas_alvo_escolhido("amicacina", "adulto", 8, 60)[0].nivel is Nivel.ATENCAO
    assert a.alertas_alvo_escolhido("amicacina", "adulto", 8, 90)[0].nivel is Nivel.INFORMATIVO


# ---------------------------------------------------------------- fluxo de ajuste


def test_ajuste_gentamicina_adulto_caso_a():
    # Caso A (acima): AUC24 82,2196, alvo 90, MIC 1 (padrão).
    # Dose 24/24 h = 480 x 90/82,2196 = 525,422 mg. Projeção (V 25,2409, ke 0,231049, infusão 0,5 h):
    # Cmax,ss = (525,422/0,5) x 0,109101/(25,2409 x 0,231049 x (1 - e^-5,545177)) = 19,73597
    # Cmin,ss = 19,73597 x e^(-0,231049 x 23,5) = 0,08653 < 1 → fica em 24 h.
    # AUC24 projetada = 525,422/5,8319 = 90,0946 (D/CL; 0,1% acima do alvo porque a AUC medida usa o trapézio
    # na infusão, que subestima levemente).
    # Limites da faixa: 80 → 467,042 mg; 100 → 583,802 mg.
    r = a.ajustar(farmaco="gentamicina", idade_anos=50, paciente_critico=False, dose_mg=480, intervalo_h=24,
                  tempo_infusao_h=0.5, conc1_mg_l=16, tempo1_h=1, conc2_mg_l=4, tempo2_h=7, primeira_dose=True,
                  alvo=90, **BASE)
    assert r.populacao == "adulto" and r.grandeza_alvo == "auc" and r.faixa_alvo == (80, 100)
    assert r.recomendada.intervalo_h == 24
    assert r.recomendada.dose_mg == pytest.approx(525.422, abs=1e-3)
    assert r.recomendada.cmax_mg_l == pytest.approx(19.73597, abs=1e-4)
    assert r.recomendada.cmin_mg_l == pytest.approx(0.08653, abs=1e-5)
    assert r.recomendada.auc24_mg_h_l == pytest.approx(90.0946, abs=1e-3)
    assert r.nos_limites_da_faixa[0].dose_mg == pytest.approx(467.042, abs=1e-3)
    assert r.nos_limites_da_faixa[1].dose_mg == pytest.approx(583.802, abs=1e-3)
    assert [p.intervalo_h for p in r.candidatos_intervalo] == [24, 36, 48]
    # AUC 82,2 dentro de 80-100; vale 0,079 < 1; coletas na janela: só o aviso da MIC.
    assert codigos(r.alertas) == ["AMG_MIC_PRESUMIDA"]


def test_ajuste_gentamicina_meia_vida_longa_escolhe_intervalo():
    # Caso C: 400 mg/24 h, infusão 0,5 h, 1ª dose; C1 = 20 em t = 1; C2 = 10 em t = 7.
    # ke = ln 2/6 = 0,115525 (t½ 6 h); Cmax = 20 x e^0,0577623 = 21,1893; Cmin = 10 x e^(-0,115525 x 17) = 1,40308
    # V = 800 x 0,056126/(0,115525 x 21,1893) = 18,3426 L; CL = 2,1190 L/h
    # AUCτ = 21,1893/2 x 0,5 + (21,1893 - 1,40308)/0,115525 = 5,2973 + 171,2726 = 176,5699
    # AUC24 = 176,5699 + 1,40308/0,115525 = 176,5699 + 12,1453 = 188,7152 → acima de 100: atenção.
    # Vale medido 1,40 >= 1 → atenção. Alvo 90:
    #   24 h: 400 x 90/188,7152 = 190,764 mg → vale previsto 0,71375
    #   36 h: 286,146 mg → vale 0,25491 ; 48 h: 381,527 mg → vale 0,08397
    # Adulto (limite 1): 24 h. Paciente crítico (limite 0,5): 36 h.
    caso = dict(farmaco="gentamicina", idade_anos=70, dose_mg=400, intervalo_h=24, tempo_infusao_h=0.5,
                conc1_mg_l=20, tempo1_h=1, conc2_mg_l=10, tempo2_h=7, primeira_dose=True, alvo=90, **BASE)
    r = a.ajustar(paciente_critico=False, **caso)
    assert r.parametros.auc24_mg_h_l == pytest.approx(188.7152, abs=1e-3)
    assert r.recomendada.intervalo_h == 24
    assert r.recomendada.dose_mg == pytest.approx(190.764, abs=1e-3)
    assert r.recomendada.cmin_mg_l == pytest.approx(0.71375, abs=1e-4)
    assert codigos(r.alertas) == ["AMG_MIC_PRESUMIDA", "AMG_EXPOSICAO_ACIMA", "AMG_VALE_ALTO"]
    r = a.ajustar(paciente_critico=True, **caso)
    assert r.recomendada.intervalo_h == 36
    assert r.recomendada.dose_mg == pytest.approx(286.146, abs=1e-3)
    assert r.recomendada.cmin_mg_l == pytest.approx(0.25491, abs=1e-4)
    # Paciente crítico: faixa 80-120, AUC 188,7 acima; vale 1,40 >= 0,5 atenção.
    assert codigos(r.alertas) == ["AMG_MIC_PRESUMIDA", "AMG_EXPOSICAO_ACIMA", "AMG_VALE_ALTO"]


def test_ajuste_sem_intervalo_seguro_fica_em_48h_com_alerta():
    # C1 = 20 em t = 1, C2 = 15 em t = 7: ke = ln(20/15)/6 = 0,047947 (t½ 14,5 h). Paciente crítico
    # (limite 0,5): com 48 h o vale previsto ainda passa de 0,5 → 48 h + alerta.
    r = a.ajustar(farmaco="gentamicina", idade_anos=80, paciente_critico=True, dose_mg=400, intervalo_h=24,
                  tempo_infusao_h=0.5, conc1_mg_l=20, tempo1_h=1, conc2_mg_l=15, tempo2_h=7, primeira_dose=True,
                  alvo=90, **BASE)
    assert r.recomendada.intervalo_h == 48
    assert r.recomendada.cmin_mg_l >= 0.5
    assert "AMG_SEM_INTERVALO_SEGURO" in codigos(r.alertas)


def test_ajuste_amicacina_adulto_pelo_pico():
    # Caso B: amica 1.500 mg/24 h, infusão 0,5 h, 1ª dose; C1 = 60 em t = 1; C2 = 15 em t = 7.
    # ke = 0,231049; Cmax = 60 x 1,122462 = 67,3477; Cmin = 15 x 0,019686 = 0,29529
    # V = 3000 x 0,109101/(0,231049 x 67,3477) = 327,303/15,56062 = 21,0341 L
    # MIC 8 (padrão): pico-alvo 8-10 x 8 = 64-80 → Cmax 67,3 na faixa. Alvo escolhido 64:
    # D = 64 x 21,0341 x 0,231049 x 0,5 x (1 - e^-5,545177)/0,109101 = 1.419,870 mg (24 h; vale 0,281 < 4)
    # Limites: 64 → 1.419,870 ; 80 → 1.774,837.
    r = a.ajustar(farmaco="amicacina", idade_anos=45, paciente_critico=False, dose_mg=1500, intervalo_h=24,
                  tempo_infusao_h=0.5, conc1_mg_l=60, tempo1_h=1, conc2_mg_l=15, tempo2_h=7, primeira_dose=True,
                  alvo=64, **BASE)
    assert r.grandeza_alvo == "pico" and r.faixa_alvo == (64, 80)
    assert r.parametros.v_l == pytest.approx(21.0341, abs=1e-4)
    assert r.recomendada.intervalo_h == 24
    assert r.recomendada.dose_mg == pytest.approx(1419.870, abs=1e-3)
    assert r.recomendada.cmax_mg_l == pytest.approx(64.0, abs=1e-9)
    assert r.recomendada.cmin_mg_l == pytest.approx(0.28062, abs=1e-5)
    assert r.nos_limites_da_faixa[1].dose_mg == pytest.approx(1774.837, abs=1e-3)
    assert codigos(r.alertas) == ["AMG_MIC_PRESUMIDA"]


def test_ajuste_amicacina_pediatria():
    # Caso B numa criança de 8 anos com MIC medida 2: faixa 40-60 → Cmax 67,35 acima (atenção).
    # Coletas t = 1 h (janela 1,5-2,5 h) → alerta de coleta 1; t = 7 h está em 6-8 h.
    r = a.ajustar(farmaco="amicacina", idade_anos=8, paciente_critico=False, dose_mg=1500, intervalo_h=24,
                  tempo_infusao_h=0.5, conc1_mg_l=60, tempo1_h=1, conc2_mg_l=15, tempo2_h=7, primeira_dose=True,
                  alvo=50, mic_mg_l=2, **BASE)
    assert r.populacao == "pediatria" and r.faixa_alvo == (40, 60)
    assert r.recomendada.cmax_mg_l == pytest.approx(50.0)
    assert codigos(r.alertas) == ["AMG_EXPOSICAO_ACIMA", "AMG_COLETA_1_FORA_JANELA"]


def test_ajuste_gentamicina_pediatria_pico_informativo():
    # Caso A numa criança de 12 anos, coletas 2 h e 7 h do início (na janela).
    # Mesmos C1/C2 deslocados 1 h: C1 = 16 em t = 2, C2 = 4 em t = 8 → ke = ln 4/6 = 0,231049 (igual)
    # Cmax = 16 x e^(0,231049 x 1,5) = 16 x 1,414214 = 22,627 > 20 → informativo de pico pediátrico
    # (o ajuste segue pela AUC).
    r = a.ajustar(farmaco="gentamicina", idade_anos=12, paciente_critico=False, dose_mg=480, intervalo_h=24,
                  tempo_infusao_h=0.5, conc1_mg_l=16, tempo1_h=2, conc2_mg_l=4,
                  tempo2_h=8, primeira_dose=True, alvo=90, **BASE)
    assert r.parametros.cmax_mg_l == pytest.approx(22.627, abs=1e-3)
    assert "AMG_PICO_PEDIATRIA" in codigos(r.alertas)
    assert "AMG_COLETA_1_FORA_JANELA" not in codigos(r.alertas)


def test_ajuste_doses_multiplas_mantem_intervalo():
    # Caso D: genta 120 mg a cada 8 h, infusão 0,5 h, em equilíbrio; C1 = 6 em t = 1; C2 = 2 em t = 7.
    # ke = ln 3/6 = 0,183102; Cmax = 6 x e^0,091551 = 6,5752; Cmin = 2 x e^-0,183102 = 1,66537
    # V = 240 x 0,087485/(0,183102 x (6,5752 - 1,66537 x 0,912515)) = 20,9964/0,92568 = 22,6821 L
    # AUC8 = (1,66537 + 6,5752)/2 x 0,5 + (6,5752 - 1,66537)/0,183102 = 2,0601 + 26,8150 = 28,8751
    # AUC24 = 28,8751 x 3 = 86,6253. Alvo 90: 360 x 90/86,6253 x 8/24 = 124,6749 mg a cada 8 h.
    # Vale medido 1,665 >= 1 → atenção; vale previsto 1,73025 → atenção; 2º nível em 7 h fora de 6-14? Não:
    # 7 está na janela. Informativo de equilíbrio (doses múltiplas, não é a 1ª dose).
    r = a.ajustar(farmaco="gentamicina", idade_anos=50, paciente_critico=False, dose_mg=120, intervalo_h=8,
                  tempo_infusao_h=0.5, conc1_mg_l=6, tempo1_h=1, conc2_mg_l=2, tempo2_h=7, primeira_dose=False,
                  alvo=90, **BASE)
    assert r.parametros.v_l == pytest.approx(22.6821, abs=1e-4)
    assert r.parametros.auc24_mg_h_l == pytest.approx(86.6253, abs=1e-3)
    assert r.candidatos_intervalo == []
    assert r.recomendada.intervalo_h == 8
    assert r.recomendada.dose_mg == pytest.approx(124.6749, abs=1e-3)
    assert r.recomendada.cmin_mg_l == pytest.approx(1.73025, abs=1e-4)
    assert codigos(r.alertas) == ["AMG_MIC_PRESUMIDA", "AMG_VALE_ALTO", "AMG_VALE_ALTO", "AMG_SUPOE_EQUILIBRIO"]
    assert "previsto" in r.alertas[2].mensagem
