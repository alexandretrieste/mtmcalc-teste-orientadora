"""Vancomicina: motor clássico guiado por AUC24.

Escopo: adultos (>= 18 anos), três modos:
- infusão intermitente com dois níveis (pico pós-distribuição e vale),
  AUC por equações de 1ª ordem (Sawchuk-Zaske; Pai 2014, Eq. 1-4);
- infusão contínua: AUC24 = Css x 24;
- hemodiálise intermitente: interpretação do nível pré-diálise (15-20 mg/L).
CRRT e diálise híbrida (SLED) ficam fora. O vale isolado não é usado para
guiar a dose (Rybak 2020, Rec. 3). MIC presumida de 1 mg/L.

Decisão geral do pesquisador (2026-12-04): seguir o consenso de Rybak 2020.

Unidades: dose em mg, concentração em µg/mL (numericamente igual a mg/L; os parâmetros
mantêm o sufixo _mg_l do núcleo), tempo em horas, AUC em µg·h/mL (= mg·h/L),
peso em kg, altura em cm, creatinina em mg/dL.

Tempos dos níveis: contados do INÍCIO da infusão da dose monitorada. Um vale
coletado antes dessa dose (intervalo anterior) entra com tempo negativo e é
transposto para o fim do intervalo, o que só vale em equilíbrio (Rybak 2020,
Rec. 8a: mesmo intervalo de preferência, mas não obrigatório).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .antropometria import imc
from .formatacao import br

REF_RYBAK = ("Rybak MJ et al. Therapeutic monitoring of vancomycin for serious methicillin-resistant "
             "Staphylococcus aureus infections: a revised consensus guideline and review by ASHP, IDSA, PIDS "
             "and SIDP. Am J Health Syst Pharm. 2020;77(11):835-864. doi:10.1093/ajhp/zxaa036")
REF_PAI = ("Pai MP, Neely M, Rodvold KA, Lodise TP. Innovative approaches to optimizing the delivery of "
           "vancomycin in individual patients. Adv Drug Deliv Rev. 2014;77:50-57. "
           "doi:10.1016/j.addr.2014.05.016")

IDADE_MINIMA_ANOS = 18
# AUC24/MIC 400-600 com MIC 1 mg/L (Rybak 2020, Rec. 1 e 5).
FAIXA_AUC_MG_H_L = (400.0, 600.0)
MIC_PRESUMIDA_MG_L = 1.0
# Pico pós-distribuição: 1-2 h após o fim da infusão (Rybak Rec. 8a); erro < 2% até 3 h
# (Pai 2014, p. 55). Janela de 1-3 h: decisão do pesquisador (2026-12-04).
JANELA_PICO_APOS_INFUSAO_H = (1.0, 3.0)
# Equilíbrio a partir da 4ª dose (Rybak 2020, p. 839-840: "after the third or fourth dose").
DOSE_MINIMA_EQUILIBRIO = 4
# Hemodiálise intermitente: pré-diálise 15-20 mg/L (Rybak 2020, Rec. 14).
FAIXA_PRE_DIALISE_MG_L = (15.0, 20.0)
# Dose de ataque (Rybak 2020, Rec. 10, 12 e 13), peso real, teto 3.000 mg.
ATAQUE_MG_KG = {"intermitente": (20.0, 35.0), "obeso": (20.0, 25.0), "continua": (15.0, 20.0)}
ATAQUE_MAXIMO_MG = 3000.0
# Obesidade: IMC >= 30 kg/m² (Rybak 2020, p. 845). Manutenção > 4.000 mg/dia: monitorar
# cedo; em geral não passa de 4.500 mg/dia (Rec. 13).
IMC_OBESIDADE_KG_M2 = 30.0
OBESO_MONITORAR_MG_DIA = 4000.0
OBESO_MAXIMO_USUAL_MG_DIA = 4500.0
# LRA: aumento de SCr >= 0,5 mg/dL ou >= 50% do basal (Rybak 2020, p. 837).
LRA_AUMENTO_ABSOLUTO_MG_DL = 0.5
LRA_AUMENTO_RELATIVO = 0.5


def faixa_etaria(idade_anos: float) -> None:
    """Confere a idade: só adultos (>= 18 anos).

    Requisito: RF-VAN-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de vancomicina cobre apenas adultos (>= 18 anos)")


# ---------------------------------------------------------------- AUC intermitente


@dataclass(frozen=True)
class AUCDoisNiveis:
    ke_h: float
    cmax_mg_l: float          # pico real, no fim da infusão (extrapolado)
    cmin_mg_l: float          # vale real, no fim do intervalo (extrapolado)
    auc_intervalo_mg_h_l: float
    auc24_mg_h_l: float
    vale_de_outro_intervalo: bool


def tempo_vale_no_intervalo_h(tempo_vale_h: float, intervalo_h: float) -> float:
    """Posição do vale dentro do intervalo monitorado.

    Vale coletado antes da dose monitorada (tempo negativo, intervalo
    anterior): em equilíbrio, C(t) = C(t + tau), logo t_vale' = t_vale + tau.
    Requisito: RF-VAN-02.
    """
    if tempo_vale_h < 0:
        if tempo_vale_h < -intervalo_h:
            raise ValueError("vale coletado mais de um intervalo antes da dose monitorada")
        return tempo_vale_h + intervalo_h
    return tempo_vale_h


def auc24_dois_niveis(*, intervalo_h: float, tempo_infusao_h: float, pico_mg_l: float, tempo_pico_h: float,
                      vale_mg_l: float, tempo_vale_h: float) -> AUCDoisNiveis:
    """AUC24 a partir de pico e vale (equações de 1ª ordem, 1 compartimento).

    Tempos contados do início da infusão da dose monitorada (t_vale < 0 = vale
    do intervalo anterior, ver RF-VAN-02).

        ke    = ln(C_pico / C_vale) / (t_vale - t_pico)                (Pai Eq. 1)
        Cmax  = C_pico · e^(ke·(t_pico - t_inf))                       (retroextrapolação)
        Cmin  = C_vale · e^(-ke·(tau - t_vale))                        (extrapolação)
        AUCτ  = (Cmax + Cmin)/2 · t_inf  +  (Cmax - Cmin)/ke           (Pai Eq. 2-4)
        AUC24 = AUCτ · 24/tau                                          (Pai 2014, p. 55)

    Referência: Pai 2014, seção 5.2 (p. 53-55); Rybak 2020, Rec. 8a.
    Requisito: RF-VAN-03.

    Limitações: supõe equilíbrio e eliminação monoexponencial após a
    distribuição; a Eq. 4 subestima levemente a AUC (razão 0,99 vs. bayesiano,
    Pai 2014, Tabela 1). Não reflete mudança de função renal após a coleta.
    """
    tau = exigir_positivo("intervalo_h", intervalo_h)
    t_inf = exigir_positivo("tempo_infusao_h", tempo_infusao_h)
    c_pico = exigir_positivo("pico_mg_l", pico_mg_l)
    c_vale = exigir_positivo("vale_mg_l", vale_mg_l)
    t_pico = exigir_positivo("tempo_pico_h", tempo_pico_h)
    if t_inf >= tau:
        raise ValueError("tempo de infusão deve ser menor que o intervalo")
    if t_pico <= t_inf:
        raise ValueError("o pico deve ser coletado depois do fim da infusão")
    t_vale = tempo_vale_no_intervalo_h(tempo_vale_h, tau)
    if t_vale > tau:
        raise ValueError("vale coletado depois do fim do intervalo")
    if t_vale <= t_pico:
        raise ValueError("o vale deve ser posterior ao pico dentro do intervalo")
    if c_pico <= c_vale:
        raise ValueError("o pico deve ser maior que o vale")

    ke = math.log(c_pico / c_vale) / (t_vale - t_pico)
    cmax = c_pico * math.exp(ke * (t_pico - t_inf))
    cmin = c_vale * math.exp(-ke * (tau - t_vale))
    auc_tau = (cmax + cmin) / 2 * t_inf + (cmax - cmin) / ke
    return AUCDoisNiveis(ke, cmax, cmin, auc_tau, auc_tau * 24 / tau, tempo_vale_h < 0)


# ---------------------------------------------------------------- dose e contínua


def dose_diaria_proporcional_mg(dose_diaria_atual_mg: float, auc_medida_mg_h_l: float,
                                auc_alvo_mg_h_l: float) -> float:
    """Nova dose diária pelo ajuste proporcional à AUC (farmacocinética linear).

        Dose_nova/dia = Dose_atual/dia x AUC_alvo / AUC_medida

    Vale também para a taxa da infusão contínua.
    Referência: Rybak 2020, Rec. 8a e p. 840 ("adjustments of total daily dose").
    Requisito: RF-VAN-04.
    """
    dose = exigir_positivo("dose_diaria_atual_mg", dose_diaria_atual_mg)
    medida = exigir_positivo("auc_medida_mg_h_l", auc_medida_mg_h_l)
    return dose * exigir_positivo("auc_alvo_mg_h_l", auc_alvo_mg_h_l) / medida


def auc24_infusao_continua(css_mg_l: float) -> float:
    """AUC24 na infusão contínua em equilíbrio.

        AUC24 = Css x 24

    Referência: Rybak 2020, Rec. 10.
    Requisito: RF-VAN-05.
    """
    return exigir_positivo("css_mg_l", css_mg_l) * 24


def dose_ataque_mg(*, peso_kg: float, mg_kg: float) -> float:
    """Dose de ataque pelo peso real, limitada a 3.000 mg.

        Dose = min(peso_real x mg/kg, 3.000 mg)

    O mg/kg é escolha clínica (sem padrão): 20-35 mg/kg intermitente,
    20-25 mg/kg em obesos, 15-20 mg/kg antes de infusão contínua (alertas em
    RF-ALE-32). Referência: Rybak 2020, Rec. 10, 12 e 13.
    Requisito: RF-VAN-07.
    """
    return min(exigir_positivo("peso_kg", peso_kg) * exigir_positivo("mg_kg", mg_kg), ATAQUE_MAXIMO_MG)


# ---------------------------------------------------------------- alertas


def alertas_auc(auc24_mg_h_l: float) -> list[Alerta]:
    """AUC24 < 400: atenção (eficácia); > 600: atenção (lesão renal). Sem nível crítico.

    Referência: Rybak 2020, Rec. 1. Níveis confirmados pelo pesquisador (2026-12-04).
    Requisito: RF-ALE-25.
    """
    minimo, maximo = FAIXA_AUC_MG_H_L
    if auc24_mg_h_l < minimo:
        return [Alerta("VAN_AUC_ABAIXO", Nivel.ATENCAO,
                       f"AUC24 {br(auc24_mg_h_l, 0)} µg·h/mL abaixo do alvo ({br(minimo)}–{br(maximo)}): risco de falha "
                       "terapêutica.", REF_RYBAK)]
    if auc24_mg_h_l > maximo:
        return [Alerta("VAN_AUC_ACIMA", Nivel.ATENCAO,
                       f"AUC24 {br(auc24_mg_h_l, 0)} µg·h/mL acima do alvo ({br(minimo)}–{br(maximo)}): risco de lesão "
                       "renal aguda.", REF_RYBAK)]
    return []


def alerta_janela_pico(tempo_pico_h: float, tempo_infusao_h: float) -> list[Alerta]:
    """Pico fora de 1-3 h após o fim da infusão: atenção (cálculo mantido).

    Referência: Rybak 2020, Rec. 8a (1-2 h); Pai 2014, p. 55 (erro < 2% de
    1,75 a 3 h). Janela decidida pelo pesquisador (2026-12-04).
    Requisito: RF-ALE-26.
    """
    apos = tempo_pico_h - tempo_infusao_h
    minimo, maximo = JANELA_PICO_APOS_INFUSAO_H
    if minimo <= apos <= maximo:
        return []
    return [Alerta("VAN_PICO_FORA_JANELA", Nivel.ATENCAO,
                   f"Pico coletado {br(apos, sig=2)} h após o fim da infusão (janela {br(minimo)}–{br(maximo)} h): antes "
                   "de 1 h a distribuição não terminou e a AUC é superestimada.", REF_PAI)]


def alerta_equilibrio(numero_dose_monitorada: int) -> list[Alerta]:
    """Níveis antes da 4ª dose: atenção (equilíbrio não atingido; AUC subestimada).

    Referência: Rybak 2020, p. 839-840; a abordagem bayesiana não exige
    equilíbrio (Rec. 2).
    Requisito: RF-ALE-27.
    """
    if isinstance(numero_dose_monitorada, bool) or not isinstance(numero_dose_monitorada, int) \
            or numero_dose_monitorada < 1:
        raise ValueError("numero_dose_monitorada deve ser um inteiro >= 1")
    if numero_dose_monitorada >= DOSE_MINIMA_EQUILIBRIO:
        return []
    return [Alerta("VAN_FORA_EQUILIBRIO", Nivel.ATENCAO,
                   f"Níveis da {numero_dose_monitorada}ª dose: o equilíbrio é esperado a partir da "
                   f"{DOSE_MINIMA_EQUILIBRIO}ª. As equações supõem equilíbrio e subestimam a AUC; prefira a "
                   "estimativa bayesiana.", REF_RYBAK)]


def alerta_intervalos_diferentes(vale_de_outro_intervalo: bool) -> list[Alerta]:
    """Pico e vale de intervalos diferentes: informativo (supõe equilíbrio).

    Referência: Rybak 2020, Rec. 8a. Decisão do pesquisador (2026-12-04).
    Requisito: RF-ALE-28.
    """
    if not vale_de_outro_intervalo:
        return []
    return [Alerta("VAN_INTERVALOS_DIFERENTES", Nivel.INFORMATIVO,
                   "Vale coletado antes da dose monitorada: o cálculo supõe equilíbrio (mesmo esquema e função "
                   "renal estável). O ideal é pico e vale no mesmo intervalo.", REF_RYBAK)]


def alerta_mic() -> list[Alerta]:
    """MIC presumida de 1 mg/L (sempre exibido).

    Referência: Rybak 2020, Rec. 5.
    Requisito: RF-ALE-29.
    """
    return [Alerta("VAN_MIC_PRESUMIDA", Nivel.INFORMATIVO,
                   "Alvo calculado com MIC presumida de 1 µg/mL. Com MIC > 1 a chance de atingir o alvo é baixa "
                   "com doses usuais (considerar alternativa); com MIC < 1 não reduzir a dose.", REF_RYBAK)]


def alerta_lesao_renal(creatinina_basal_mg_dl: float | None, creatinina_atual_mg_dl: float | None) -> list[Alerta]:
    """Aumento de SCr >= 0,5 mg/dL ou >= 50% do basal: atenção (possível LRA).

    Referência: Rybak 2020, p. 837.
    Requisito: RF-ALE-30.
    """
    if creatinina_basal_mg_dl is None or creatinina_atual_mg_dl is None:
        return []
    basal = exigir_positivo("creatinina_basal_mg_dl", creatinina_basal_mg_dl)
    atual = exigir_positivo("creatinina_atual_mg_dl", creatinina_atual_mg_dl)
    aumento = atual - basal
    if aumento >= LRA_AUMENTO_ABSOLUTO_MG_DL - 1e-9 or aumento >= LRA_AUMENTO_RELATIVO * basal - 1e-9:
        return [Alerta("VAN_LESAO_RENAL", Nivel.ATENCAO,
                       f"Creatinina subiu de {br(basal)} para {br(atual)} mg/dL (>= 0,5 mg/dL ou >= 50%): possível "
                       "lesão renal aguda; a AUC calculada pode não refletir a função renal atual.", REF_RYBAK)]
    return []


def alertas_obesidade(peso_kg: float | None, altura_cm: float | None, dose_diaria_mg: float) -> list[Alerta]:
    """Obeso (IMC >= 30): > 4.000 mg/dia informativo (monitorar cedo); > 4.500 atenção.

    Referência: Rybak 2020, p. 845 e Rec. 13.
    Requisito: RF-ALE-31.
    """
    if peso_kg is None or altura_cm is None:
        return []
    if imc(peso_kg, altura_cm) < IMC_OBESIDADE_KG_M2:
        return []
    if dose_diaria_mg > OBESO_MAXIMO_USUAL_MG_DIA:
        return [Alerta("VAN_OBESO_DOSE_ALTA", Nivel.ATENCAO,
                       f"Obeso com {br(dose_diaria_mg, 0)} mg/dia: manutenção em obesos em geral não passa de "
                       f"{br(OBESO_MAXIMO_USUAL_MG_DIA, 0)} mg/dia.", REF_RYBAK)]
    if dose_diaria_mg > OBESO_MONITORAR_MG_DIA:
        return [Alerta("VAN_OBESO_MONITORAR", Nivel.INFORMATIVO,
                       f"Obeso com {br(dose_diaria_mg, 0)} mg/dia (> {br(OBESO_MONITORAR_MG_DIA, 0)}): monitorar a AUC "
                       "cedo e com frequência.", REF_RYBAK)]
    return []


def alerta_monitoramento(nefrotoxico_concomitante: bool, funcao_renal_instavel: bool) -> list[Alerta]:
    """Nefrotóxico concomitante ou função renal instável: informativo (monitorar).

    Referência: Rybak 2020, Rec. 4.
    Requisito: RF-ALE-32.
    """
    for nome, valor in (("nefrotoxico_concomitante", nefrotoxico_concomitante),
                        ("funcao_renal_instavel", funcao_renal_instavel)):
        if not isinstance(valor, bool):
            raise TypeError(f"{nome} deve ser True ou False")
    motivos = [m for m, v in (("nefrotóxico concomitante", nefrotoxico_concomitante),
                              ("função renal instável", funcao_renal_instavel)) if v]
    if not motivos:
        return []
    return [Alerta("VAN_MONITORAR", Nivel.INFORMATIVO,
                   f"Alto risco ({' e '.join(motivos)}): monitoramento recomendado, com frequência conforme "
                   "julgamento clínico.", REF_RYBAK)]


def alertas_pre_dialise(conc_pre_dialise_mg_l: float) -> list[Alerta]:
    """Hemodiálise intermitente: pré-diálise fora de 15-20 mg/L, atenção.

    Referência: Rybak 2020, Rec. 14 (15-20 mg/L ~ AUC 400-600 nas 24 h prévias).
    Requisito: RF-VAN-06.
    """
    conc = exigir_positivo("conc_pre_dialise_mg_l", conc_pre_dialise_mg_l)
    minimo, maximo = FAIXA_PRE_DIALISE_MG_L
    if conc < minimo:
        return [Alerta("VAN_PRE_DIALISE_ABAIXO", Nivel.ATENCAO,
                       f"Nível pré-diálise {br(conc)} µg/mL abaixo de {br(minimo)}–{br(maximo)} µg/mL.", REF_RYBAK)]
    if conc > maximo:
        return [Alerta("VAN_PRE_DIALISE_ACIMA", Nivel.ATENCAO,
                       f"Nível pré-diálise {br(conc)} µg/mL acima de {br(minimo)}–{br(maximo)} µg/mL.", REF_RYBAK)]
    return []


def alertas_dose_ataque(*, peso_kg: float, mg_kg: float, contexto: str) -> list[Alerta]:
    """mg/kg fora da faixa do contexto (atenção) e dose limitada ao teto (informativo).

    Contextos: 'intermitente' 20-35, 'obeso' 20-25, 'continua' 15-20 mg/kg.
    Referência: Rybak 2020, Rec. 10, 12 e 13.
    Requisito: RF-ALE-33.
    """
    if contexto not in ATAQUE_MG_KG:
        raise ValueError(f"contexto deve ser um de {sorted(ATAQUE_MG_KG)}")
    minimo, maximo = ATAQUE_MG_KG[contexto]
    alertas = []
    if not minimo <= mg_kg <= maximo:
        alertas.append(Alerta("VAN_ATAQUE_MG_KG", Nivel.ATENCAO,
                              f"{br(mg_kg)} mg/kg fora da faixa de ataque para '{contexto}' ({br(minimo)}–{br(maximo)} "
                              "mg/kg, peso real).", REF_RYBAK))
    if peso_kg * mg_kg > ATAQUE_MAXIMO_MG:
        alertas.append(Alerta("VAN_ATAQUE_TETO", Nivel.INFORMATIVO,
                              f"Dose de ataque limitada ao teto de {br(ATAQUE_MAXIMO_MG, 0)} mg "
                              f"(calculada: {br(peso_kg * mg_kg, 0)} mg).", REF_RYBAK))
    return alertas


# ---------------------------------------------------------------- fluxos


@dataclass
class ResultadoAUC:
    auc24_mg_h_l: float
    dose_diaria_atual_mg: float
    dose_diaria_nova_mg: float
    dose_diaria_auc400_mg: float
    dose_diaria_auc600_mg: float
    detalhe: AUCDoisNiveis | None
    alertas: list[Alerta] = field(default_factory=list)


def _alertas_comuns(auc24, dose_dia, *, peso_kg, altura_cm, creatinina_basal_mg_dl, creatinina_atual_mg_dl,
                    nefrotoxico_concomitante, funcao_renal_instavel, auc_alvo):
    minimo, maximo = FAIXA_AUC_MG_H_L
    alvo = [] if minimo <= auc_alvo <= maximo else [
        Alerta("VAN_ALVO_FORA_FAIXA", Nivel.ATENCAO,
               f"AUC-alvo {br(auc_alvo)} fora da faixa ({br(minimo)}–{br(maximo)} µg·h/mL).", REF_RYBAK)]
    return (alertas_auc(auc24) + alerta_mic()
            + alerta_lesao_renal(creatinina_basal_mg_dl, creatinina_atual_mg_dl)
            + alertas_obesidade(peso_kg, altura_cm, dose_dia)
            + alerta_monitoramento(nefrotoxico_concomitante, funcao_renal_instavel) + alvo)


def ajustar_intermitente(*, idade_anos: float, dose_mg: float, intervalo_h: float, tempo_infusao_h: float,
                         pico_mg_l: float, tempo_pico_h: float, vale_mg_l: float, tempo_vale_h: float,
                         numero_dose_monitorada: int, auc_alvo_mg_h_l: float,
                         nefrotoxico_concomitante: bool, funcao_renal_instavel: bool,
                         peso_kg: float | None = None, altura_cm: float | None = None,
                         creatinina_basal_mg_dl: float | None = None,
                         creatinina_atual_mg_dl: float | None = None) -> ResultadoAUC:
    """Infusão intermitente: AUC24 por dois níveis, nova dose diária e alertas.

    Ordem: escopo → AUC (RF-VAN-03) → dose proporcional para o alvo, para 400
    e para 600 (RF-VAN-04) → alertas.
    Requisito: RF-VAN-08.
    """
    faixa_etaria(idade_anos)
    det = auc24_dois_niveis(intervalo_h=intervalo_h, tempo_infusao_h=tempo_infusao_h, pico_mg_l=pico_mg_l,
                            tempo_pico_h=tempo_pico_h, vale_mg_l=vale_mg_l, tempo_vale_h=tempo_vale_h)
    dose_dia = exigir_positivo("dose_mg", dose_mg) * 24 / intervalo_h
    nova = dose_diaria_proporcional_mg(dose_dia, det.auc24_mg_h_l, auc_alvo_mg_h_l)
    d400 = dose_diaria_proporcional_mg(dose_dia, det.auc24_mg_h_l, FAIXA_AUC_MG_H_L[0])
    d600 = dose_diaria_proporcional_mg(dose_dia, det.auc24_mg_h_l, FAIXA_AUC_MG_H_L[1])
    alertas = (alerta_janela_pico(tempo_pico_h, tempo_infusao_h)
               + alerta_equilibrio(numero_dose_monitorada)
               + alerta_intervalos_diferentes(det.vale_de_outro_intervalo)
               + _alertas_comuns(det.auc24_mg_h_l, dose_dia, peso_kg=peso_kg, altura_cm=altura_cm,
                                 creatinina_basal_mg_dl=creatinina_basal_mg_dl,
                                 creatinina_atual_mg_dl=creatinina_atual_mg_dl,
                                 nefrotoxico_concomitante=nefrotoxico_concomitante,
                                 funcao_renal_instavel=funcao_renal_instavel, auc_alvo=auc_alvo_mg_h_l))
    return ResultadoAUC(det.auc24_mg_h_l, dose_dia, nova, d400, d600, det, alertas)


def ajustar_continua(*, idade_anos: float, dose_diaria_mg: float, css_mg_l: float, auc_alvo_mg_h_l: float,
                     nefrotoxico_concomitante: bool, funcao_renal_instavel: bool,
                     peso_kg: float | None = None, altura_cm: float | None = None,
                     creatinina_basal_mg_dl: float | None = None,
                     creatinina_atual_mg_dl: float | None = None) -> ResultadoAUC:
    """Infusão contínua: AUC24 = Css x 24, nova dose diária e alertas.

    Css deve ser medida em equilíbrio (a partir de ~24 h de infusão ou após o
    ataque; Rybak 2020, Rec. 10).
    Requisito: RF-VAN-09.
    """
    faixa_etaria(idade_anos)
    auc = auc24_infusao_continua(css_mg_l)
    dose_dia = exigir_positivo("dose_diaria_mg", dose_diaria_mg)
    alertas = _alertas_comuns(auc, dose_dia, peso_kg=peso_kg, altura_cm=altura_cm,
                              creatinina_basal_mg_dl=creatinina_basal_mg_dl,
                              creatinina_atual_mg_dl=creatinina_atual_mg_dl,
                              nefrotoxico_concomitante=nefrotoxico_concomitante,
                              funcao_renal_instavel=funcao_renal_instavel, auc_alvo=auc_alvo_mg_h_l)
    return ResultadoAUC(auc, dose_dia, dose_diaria_proporcional_mg(dose_dia, auc, auc_alvo_mg_h_l),
                        dose_diaria_proporcional_mg(dose_dia, auc, FAIXA_AUC_MG_H_L[0]),
                        dose_diaria_proporcional_mg(dose_dia, auc, FAIXA_AUC_MG_H_L[1]), None, alertas)


@dataclass
class ResultadoAtaque:
    dose_mg: float
    alertas: list[Alerta] = field(default_factory=list)


def calcular_ataque(*, idade_anos: float, peso_kg: float, mg_kg: float, contexto: str) -> ResultadoAtaque:
    """Dose de ataque (RF-VAN-07) com alertas de faixa e teto (RF-ALE-33).

    Requisito: RF-VAN-10.
    """
    faixa_etaria(idade_anos)
    dose = dose_ataque_mg(peso_kg=peso_kg, mg_kg=mg_kg)
    return ResultadoAtaque(dose, alertas_dose_ataque(peso_kg=peso_kg, mg_kg=mg_kg, contexto=contexto))
