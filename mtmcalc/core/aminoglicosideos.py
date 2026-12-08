"""Gentamicina e amicacina: motor clássico (Sawchuk-Zaske com dois níveis).

Escopo (decisões do pesquisador, 2026-12-07):
- adultos (>= 18 anos), com e sem terapia intensiva (seletor "paciente
  crítico", com as faixas da ESICM 2020), dose 1x/dia ou doses múltiplas;
- crianças de 1 mês a < 18 anos, mesmo cálculo, doses e alvos do Children's
  Health Queensland 2025 (CHQ-PMG-01294 v3.0);
- fora: neonatos (< 1 mês; segunda etapa), hemodiálise e terapia renal
  contínua, cistite em dose única, sinergia em gram-positivos, nomograma de
  Hartford, tobramicina e netilmicina.

Cálculo: 1 compartimento, dois níveis após o fim da infusão da dose
monitorada → ke, Cmax, Cmin, V (Sawchuk-Zaske) e AUC24 (equação com a
infusão, como Pai 2014 na vancomicina). Ajuste: gentamicina pela AUC24
(proporcional), amicacina pelo pico (Cmax/MIC); intervalo 24/36/48 h quando
o vale previsto passa do limite de atenção (só no esquema 1x/dia).

Unidades: dose em mg, concentração em µg/mL (= mg/L; parâmetros com sufixo
_mg_l), tempo em horas, AUC em µg·h/mL (= mg·h/L), peso em kg, altura em cm.
Tempos dos níveis contados do INÍCIO da infusão da dose monitorada.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .antropometria import imc, peso_ajustado, peso_magro
from .formatacao import br

REF_SAWCHUK = ("Sawchuk RJ, Zaske DE. Pharmacokinetics of dosing regimens which utilize multiple intravenous "
               "infusions: gentamicin in burn patients. J Pharmacokinet Biopharm. 1976;4(2):183-195. PMID 950590; "
               "Sawchuk RJ et al. Clin Pharmacol Ther. 1977;21(3):362-369. PMID 837654")
REF_PAI = ("Pai MP, Neely M, Rodvold KA, Lodise TP. Innovative approaches to optimizing the delivery of "
           "vancomycin in individual patients. Adv Drug Deliv Rev. 2014;77:50-57. "
           "doi:10.1016/j.addr.2014.05.016")
REF_ESICM = ("Abdul-Aziz MH, Alffenaar JWC, Bassetti M, et al. Antimicrobial therapeutic drug monitoring in "
             "critically ill adult patients: a Position Paper. Intensive Care Med. 2020;46(6):1127-1153. "
             "doi:10.1007/s00134-020-06050-1 (Tabelas 1 e 4)")
REF_MOORE = ("Moore H, Yeoh D, Hughes C, Raby E, Sandaradura I. Aminoglycosides: an update on indications, "
             "dosing and monitoring. Aust Prescr. 2025;48(4):133-138. doi:10.18773/austprescr.2025.038 "
             "(PMC12377976)")
REF_QUEENSLAND = "Queensland Health. Aminoglycoside dosing and monitoring – Guideline. Abr/2026"
REF_CHQ = ("Children's Health Queensland. CHQ-PMG-01294 Intravenous aminoglycoside therapy (amikacin, "
           "gentamicin, tobramycin), v3.0, 2025")
REF_YAMADA = ("Yamada T, Fujii S, Shigemi A, Takesue Y. A meta-analysis of the target trough concentration of "
              "gentamicin and amikacin for reducing the risk of nephrotoxicity. J Infect Chemother. "
              "2021;27(2):256-261. PMID 33077364")
REF_BRCAST = "BrCAST-EUCAST. Tabela de pontos de corte clínicos, válida a partir de 15/04/2026"
REF_HODIAMONT = ("Hodiamont CJ et al. Clinical pharmacokinetics of gentamicin in various patient populations "
                 "and consequences for optimal dosing for Gram-negative infections: an updated review. "
                 "Clin Pharmacokinet. 2022 (PMC9349143)")

FARMACOS = ("gentamicina", "amicacina")

IDADE_ADULTO_ANOS = 18
IDADE_MINIMA_ANOS = 1 / 12           # 1 mês; abaixo disso: neonato (segunda etapa)
IDADE_LIMITE_PEDIATRIA_DOSE_ANOS = 10  # CHQ: "1 mês a 10 anos" x "> 10 anos"

# MIC padrão com aviso (BrCAST 2026, Enterobacterales): genta 2 e amica 8 são pontos de corte;
# o padrão da gentamicina é MIC 1 (decisão do pesquisador 2026-12-07: alvo AUC 80-100 com MIC 1).
MIC_PADRAO_MG_L = {"gentamicina": 1.0, "amicacina": 8.0}

# Gentamicina: AUC24/MIC (decisão do pesquisador 2026-12-07). Adulto 80-100; paciente crítico
# 80-120; criança 80-100 (CHQ 2025).
FAIXA_AUC_MIC = {"adulto": (80.0, 100.0), "critico": (80.0, 120.0), "pediatria": (80.0, 100.0)}

# Amicacina adulto: Cmax/MIC 8-10 (ESICM 2020, Tab. 1); criança: pico absoluto pelo MIC (CHQ 2025).
FAIXA_CMAX_MIC_AMICACINA_ADULTO = (8.0, 10.0)
FAIXA_PICO_AMICACINA_PEDIATRIA_MG_L = {"mic_menor_4": (40.0, 60.0), "mic_maior_igual_4": (60.0, 80.0)}
MIC_CORTE_PEDIATRIA_AMICACINA_MG_L = 4.0
# Gentamicina em criança: pico 16-20 (CHQ 2025), só informativo (o ajuste é pela AUC).
FAIXA_PICO_GENTAMICINA_PEDIATRIA_MG_L = (16.0, 20.0)

# Vale (Cmin) — atenção a partir de: adulto (Moore 2025), paciente crítico (ESICM 2020, Tab. 4),
# criança (CHQ 2025). Crítico (Yamada 2021): genta >= 2, amica >= 10, em todas as idades.
VALE_ATENCAO_MG_L = {
    "gentamicina": {"adulto": 1.0, "critico": 0.5, "pediatria": 1.0},
    "amicacina": {"adulto": 4.0, "critico": 2.5, "pediatria": 5.0},
}
VALE_CRITICO_MG_L = {"gentamicina": 2.0, "amicacina": 10.0}

# 1ª dose (mg/kg) esperada; fora da faixa → atenção (decisão do pesquisador 2026-12-07).
# Adulto: genta 5-7, amica 15-30 (paciente crítico: amica >= 25).
# Criança (CHQ 2025): genta 7,5 (1 mês-10 anos) ou 6-7 (> 10 anos); amica 20-30 (20 se ClCr < 60).
FAIXA_PRIMEIRA_DOSE_MG_KG = {
    ("gentamicina", "adulto"): (5.0, 7.0),
    ("amicacina", "adulto"): (15.0, 30.0),
    ("amicacina", "critico"): (25.0, 30.0),
    ("gentamicina", "pediatria_ate_10"): (7.5, 7.5),
    ("gentamicina", "pediatria_acima_10"): (6.0, 7.0),
    ("amicacina", "pediatria_ate_10"): (20.0, 30.0),
    ("amicacina", "pediatria_acima_10"): (20.0, 30.0),
}
# Máximo da 1ª dose em criança (CHQ 2025): alerta de atenção, sem teto automático (decisão 2026-12-07).
MAXIMO_PRIMEIRA_DOSE_PEDIATRIA_MG = {
    ("gentamicina", "ate_10"): 320.0,
    ("gentamicina", "acima_10"): 560.0,
    ("gentamicina", "acima_10_critico"): 640.0,
    ("amicacina", "ate_10"): 1500.0,
    ("amicacina", "acima_10"): 1500.0,
    ("amicacina", "acima_10_critico"): 1500.0,
}

# Peso: IMC >= 30 → peso ajustado 0,4; IMC >= 35 → parecer de especialista (decisão 2026-12-07).
IMC_OBESIDADE_KG_M2 = 30.0
IMC_ESPECIALISTA_KG_M2 = 35.0
FATOR_PESO_AJUSTADO = 0.4

# Janelas de coleta (decisão 2026-12-07). Adulto: 1º nível 0,5-1 h após o FIM da infusão
# (Moore 2025; ESICM 2020); 2º nível 6-14 h após o INÍCIO (Queensland 2026).
# Criança: 1,5-2,5 h e 6-8 h após o INÍCIO (CHQ 2025).
JANELA_1_APOS_FIM_ADULTO_H = (0.5, 1.0)
JANELA_2_APOS_INICIO_ADULTO_H = (6.0, 14.0)
JANELA_1_APOS_INICIO_PEDIATRIA_H = (1.5, 2.5)
JANELA_2_APOS_INICIO_PEDIATRIA_H = (6.0, 8.0)

# Intervalos candidatos no esquema 1x/dia (decisão 2026-12-07).
INTERVALOS_ESTENDIDOS_H = (24.0, 36.0, 48.0)


# ---------------------------------------------------------------- escopo e população


def _exigir_farmaco(farmaco: str) -> str:
    if farmaco not in FARMACOS:
        raise ValueError(f"farmaco deve ser um de {FARMACOS}, recebido {farmaco!r}")
    return farmaco


def _exigir_bool(nome: str, valor) -> bool:
    if not isinstance(valor, bool):
        raise TypeError(f"{nome} deve ser True ou False")
    return valor


def populacao(*, idade_anos: float, paciente_critico: bool, dialise: bool) -> str:
    """Classifica o paciente e recusa o que está fora do escopo.

    'pediatria' (1 mês a < 18 anos), 'critico' (adulto em terapia intensiva) ou
    'adulto'. Recusa (ForaDoEscopo): neonato (< 1 mês = 1/12 ano) e
    hemodiálise ou terapia renal contínua.
    Referência: decisões do pesquisador (2026-12-07); CHQ 2025 (> 1 mês).
    Requisito: RF-AMG-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    _exigir_bool("paciente_critico", paciente_critico)
    if _exigir_bool("dialise", dialise):
        raise ForaDoEscopo("hemodiálise e terapia renal substitutiva contínua estão fora do escopo do cálculo "
                           "de aminoglicosídeos")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("neonatos (< 1 mês) ficam para a segunda etapa (módulo neonatal próprio)")
    if idade_anos < IDADE_ADULTO_ANOS:
        return "pediatria"
    return "critico" if paciente_critico else "adulto"


# ---------------------------------------------------------------- peso e 1ª dose


@dataclass(frozen=True)
class PesoDose:
    peso_kg: float
    descritor: str            # 'real', 'ajustado' ou 'magro'
    alertas: list[Alerta]


def peso_para_dose_adulto(*, peso_kg: float, altura_cm: float, sexo: str, usar_peso_magro: bool = False) -> PesoDose:
    """Descritor de peso para a dose do adulto.

        IMC < 30  → peso real
        IMC >= 30 → peso ajustado = IBW + 0,4 x (real - IBW)   (Devine; RF-ANT-03)
        usar_peso_magro=True → peso magro de Janmahasatian (RF-ANT-04), opção do clínico
        IMC >= 35 → alerta: pedir parecer de especialista

    Referência: Hodiamont 2022 (peso ajustado 0,4); Moore 2025 (LBW; IMC >= 35
    → parecer). Decisão do pesquisador (2026-12-07).
    Requisito: RF-AMG-02.
    """
    indice = imc(peso_kg, altura_cm)
    alertas = []
    if indice >= IMC_ESPECIALISTA_KG_M2:
        alertas.append(Alerta("AMG_IMC_ESPECIALISTA", Nivel.ATENCAO,
                              f"IMC {br(indice, 1)} kg/m² (>= {br(IMC_ESPECIALISTA_KG_M2, 0)}): dose de aminoglicosídeo "
                              "em obesidade grave deve ter parecer de especialista.", REF_MOORE))
    if _exigir_bool("usar_peso_magro", usar_peso_magro):
        return PesoDose(peso_magro(peso_kg, altura_cm, sexo), "magro", alertas)
    if indice >= IMC_OBESIDADE_KG_M2:
        return PesoDose(peso_ajustado(peso_kg, altura_cm, sexo, FATOR_PESO_AJUSTADO), "ajustado", alertas)
    return PesoDose(float(peso_kg), "real", alertas)


def peso_para_dose_pediatria(*, peso_kg: float, obeso_imc_acima_p95: bool,
                             peso_ideal_curva_kg: float | None = None) -> PesoDose:
    """Descritor de peso para a dose da criança.

        não obesa → peso real
        IMC > p95 para a idade (marcado pelo clínico) → peso ajustado =
            peso ideal (da curva de crescimento, informado) + 0,4 x (real - ideal)

    Não embute curvas da OMS: o peso ideal vem do clínico.
    Referência: CHQ 2025 (obesidade, peso ajustado 0,4). Decisão do
    pesquisador (2026-12-07).
    Requisito: RF-AMG-03.
    """
    real = exigir_positivo("peso_kg", peso_kg)
    if not _exigir_bool("obeso_imc_acima_p95", obeso_imc_acima_p95):
        return PesoDose(real, "real", [])
    if peso_ideal_curva_kg is None:
        raise ValueError("criança obesa (IMC > p95): informe o peso ideal da curva de crescimento")
    ideal = exigir_positivo("peso_ideal_curva_kg", peso_ideal_curva_kg)
    return PesoDose(ideal + FATOR_PESO_AJUSTADO * (real - ideal), "ajustado", [])


def _subgrupo_pediatria(idade_anos: float, paciente_critico: bool) -> str:
    if idade_anos <= IDADE_LIMITE_PEDIATRIA_DOSE_ANOS:
        return "ate_10"
    return "acima_10_critico" if paciente_critico else "acima_10"


@dataclass
class ResultadoPrimeiraDose:
    dose_mg: float
    peso_dose_kg: float
    alertas: list[Alerta] = field(default_factory=list)


def primeira_dose(*, farmaco: str, idade_anos: float, paciente_critico: bool, dialise: bool,
                  peso_dose_kg: float, mg_kg: float) -> ResultadoPrimeiraDose:
    """1ª dose = peso de dose x mg/kg escolhido pelo clínico (sem padrão).

        Dose = peso_dose x mg/kg       (sem teto automático)

    Alertas de atenção: mg/kg fora da faixa da população (adulto: genta 5-7,
    amica 15-30, amica no paciente crítico 25-30; criança: genta 7,5 até 10
    anos ou 6-7 acima, amica 20-30) e, na criança, dose acima do máximo do
    CHQ (genta 320 / 560 / 640 mg; amica 1.500 mg).
    Referência: Moore 2025; BrCAST 2026; ESICM 2020; CHQ 2025. Decisões do
    pesquisador (2026-12-07).
    Requisito: RF-AMG-04.
    Requisito: RF-ALE-38.
    """
    _exigir_farmaco(farmaco)
    pop = populacao(idade_anos=idade_anos, paciente_critico=paciente_critico, dialise=dialise)
    peso = exigir_positivo("peso_dose_kg", peso_dose_kg)
    mgkg = exigir_positivo("mg_kg", mg_kg)
    dose = peso * mgkg
    if pop == "pediatria":
        sub = _subgrupo_pediatria(idade_anos, paciente_critico)
        chave_faixa = "pediatria_ate_10" if sub == "ate_10" else "pediatria_acima_10"
        ref = REF_CHQ
    else:
        sub = None
        chave_faixa = pop if (farmaco, pop) in FAIXA_PRIMEIRA_DOSE_MG_KG else "adulto"
        ref = REF_ESICM if pop == "critico" else REF_MOORE
    minimo, maximo = FAIXA_PRIMEIRA_DOSE_MG_KG[(farmaco, chave_faixa)]
    alertas = []
    if not minimo - 1e-9 <= mgkg <= maximo + 1e-9:
        faixa = f"{br(minimo)} mg/kg" if minimo == maximo else f"{br(minimo)}–{br(maximo)} mg/kg"
        alertas.append(Alerta("AMG_PRIMEIRA_DOSE_MG_KG", Nivel.ATENCAO,
                              f"{br(mgkg)} mg/kg de {farmaco} fora do esperado para a população ({faixa}).", ref))
    if sub is not None:
        teto = MAXIMO_PRIMEIRA_DOSE_PEDIATRIA_MG[(farmaco, sub)]
        if dose > teto + 1e-9:
            alertas.append(Alerta("AMG_PRIMEIRA_DOSE_ACIMA_MAXIMO", Nivel.ATENCAO,
                                  f"1ª dose de {br(dose, 0)} mg acima do máximo pediátrico de {br(teto, 0)} mg.", REF_CHQ))
    return ResultadoPrimeiraDose(dose, peso, alertas)


# ---------------------------------------------------------------- Sawchuk-Zaske


@dataclass(frozen=True)
class ParametrosIndividuais:
    ke_h: float
    meia_vida_h: float
    v_l: float
    cl_l_h: float
    cmax_mg_l: float          # no fim da infusão (retroextrapolado)
    cmin_mg_l: float          # no fim do intervalo (extrapolado)
    conc_pre_dose_mg_l: float  # 0 na 1ª dose; = Cmin em equilíbrio
    auc_intervalo_mg_h_l: float
    auc24_mg_h_l: float        # em equilíbrio


def sawchuk_zaske(*, dose_mg: float, intervalo_h: float, tempo_infusao_h: float, conc1_mg_l: float,
                  tempo1_h: float, conc2_mg_l: float, tempo2_h: float, primeira_dose: bool) -> ParametrosIndividuais:
    """Parâmetros individuais a partir de dois níveis após a infusão (1 compartimento).

    Tempos contados do início da infusão da dose monitorada.

        ke    = ln(C1/C2) / (t2 - t1)                              t½ = ln 2 / ke
        Cmax  = C1 · e^(ke·(t1 - t_inf))                           (fim da infusão)
        Cmin  = C2 · e^(-ke·(τ - t2))                              (fim do intervalo)
        C0    = 0 na 1ª dose; = Cmin em equilíbrio                  (concentração pré-dose)
        V     = (D/t_inf)·(1 - e^(-ke·t_inf)) / (ke·[Cmax - C0·e^(-ke·t_inf)])   (Sawchuk-Zaske)
        CL    = ke · V
        AUCτ  = (C0 + Cmax)/2 · t_inf + (Cmax - Cmin)/ke           (Pai 2014, Eq. 2-4)
        AUC24 (equilíbrio) = [AUCτ + (Cmin - C0)/ke] · 24/τ

    O termo (Cmin - C0)/ke é zero em equilíbrio; na 1ª dose soma a cauda após
    o fim do intervalo (AUC0-τ + C(τ)/ke = AUC0-∞ da dose única = AUCτ em
    equilíbrio, farmacocinética linear).

    Referência: Sawchuk & Zaske 1976; Sawchuk 1977; Pai 2014 (seção 5.2);
    Canterbury DHB 2022 (equações log-lineares).
    Requisito: RF-AMG-05.

    Limitações: supõe 1 compartimento após a distribuição; fora da 1ª dose
    supõe equilíbrio (mesmo esquema e função renal estável). O método log-linear
    subestima a AUC em ~10% (Queensland 2026). Não reflete mudança de função
    renal após a coleta.
    """
    dose = exigir_positivo("dose_mg", dose_mg)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    t_inf = exigir_positivo("tempo_infusao_h", tempo_infusao_h)
    c1 = exigir_positivo("conc1_mg_l", conc1_mg_l)
    c2 = exigir_positivo("conc2_mg_l", conc2_mg_l)
    t1 = exigir_positivo("tempo1_h", tempo1_h)
    t2 = exigir_positivo("tempo2_h", tempo2_h)
    _exigir_bool("primeira_dose", primeira_dose)
    if t_inf >= tau:
        raise ValueError("tempo de infusão deve ser menor que o intervalo")
    if t1 <= t_inf:
        raise ValueError("o 1º nível deve ser coletado depois do fim da infusão")
    if t2 <= t1:
        raise ValueError("o 2º nível deve ser coletado depois do 1º")
    if t2 > tau:
        raise ValueError("o 2º nível deve ser coletado dentro do intervalo da dose monitorada")
    if c1 <= c2:
        raise ValueError("o 1º nível deve ser maior que o 2º")

    ke = math.log(c1 / c2) / (t2 - t1)
    cmax = c1 * math.exp(ke * (t1 - t_inf))
    cmin = c2 * math.exp(-ke * (tau - t2))
    c0 = 0.0 if primeira_dose else cmin
    e_inf = math.exp(-ke * t_inf)
    v = (dose / t_inf) * (1 - e_inf) / (ke * (cmax - c0 * e_inf))
    auc_tau = (c0 + cmax) / 2 * t_inf + (cmax - cmin) / ke
    auc24 = (auc_tau + (cmin - c0) / ke) * 24 / tau
    return ParametrosIndividuais(ke, math.log(2) / ke, v, ke * v, cmax, cmin, c0, auc_tau, auc24)


@dataclass(frozen=True)
class Projecao:
    dose_mg: float
    intervalo_h: float
    cmax_mg_l: float
    cmin_mg_l: float
    auc24_mg_h_l: float


def projetar_equilibrio(*, ke_h: float, v_l: float, dose_mg: float, intervalo_h: float,
                        tempo_infusao_h: float) -> Projecao:
    """Concentrações em equilíbrio de um novo esquema (infusão intermitente, 1 compartimento).

        Cmax,ss = (D/t_inf)·(1 - e^(-ke·t_inf)) / (V·ke·(1 - e^(-ke·τ)))
        Cmin,ss = Cmax,ss · e^(-ke·(τ - t_inf))
        AUC24   = (D · 24/τ) / (ke·V)

    Referência: Sawchuk 1977; Canterbury DHB 2022.
    Requisito: RF-AMG-06.
    """
    ke = exigir_positivo("ke_h", ke_h)
    v = exigir_positivo("v_l", v_l)
    dose = exigir_positivo("dose_mg", dose_mg)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    t_inf = exigir_positivo("tempo_infusao_h", tempo_infusao_h)
    if t_inf >= tau:
        raise ValueError("tempo de infusão deve ser menor que o intervalo")
    cmax = (dose / t_inf) * (1 - math.exp(-ke * t_inf)) / (v * ke * (1 - math.exp(-ke * tau)))
    return Projecao(dose, tau, cmax, cmax * math.exp(-ke * (tau - t_inf)), dose * 24 / tau / (ke * v))


def dose_para_pico_mg(*, ke_h: float, v_l: float, pico_alvo_mg_l: float, intervalo_h: float,
                      tempo_infusao_h: float) -> float:
    """Dose que leva o Cmax em equilíbrio ao alvo (Sawchuk-Zaske, inversa de RF-AMG-06).

        D = Cmax_alvo · V · ke · t_inf · (1 - e^(-ke·τ)) / (1 - e^(-ke·t_inf))

    Referência: Sawchuk 1977.
    Requisito: RF-AMG-07.
    """
    ke = exigir_positivo("ke_h", ke_h)
    v = exigir_positivo("v_l", v_l)
    alvo = exigir_positivo("pico_alvo_mg_l", pico_alvo_mg_l)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    t_inf = exigir_positivo("tempo_infusao_h", tempo_infusao_h)
    return alvo * v * ke * t_inf * (1 - math.exp(-ke * tau)) / (1 - math.exp(-ke * t_inf))


def dose_para_auc_mg(*, dose_diaria_atual_mg: float, auc24_medida_mg_h_l: float, auc24_alvo_mg_h_l: float,
                     intervalo_h: float) -> float:
    """Dose por administração para a AUC24-alvo (ajuste proporcional, farmacocinética linear).

        Dose/dia nova = Dose/dia atual x AUC_alvo / AUC_medida
        Dose por administração = Dose/dia nova x τ/24

    Com τ = 48 h a dose por administração dobra, para manter a AUC média de 24 h
    (Canterbury DHB 2022: AUC48 = 2 x AUC24).
    Referência: Canterbury DHB 2022 (p. 13); decisão do pesquisador (2026-12-07).
    Requisito: RF-AMG-08.
    """
    dia = exigir_positivo("dose_diaria_atual_mg", dose_diaria_atual_mg)
    medida = exigir_positivo("auc24_medida_mg_h_l", auc24_medida_mg_h_l)
    alvo = exigir_positivo("auc24_alvo_mg_h_l", auc24_alvo_mg_h_l)
    return dia * alvo / medida * exigir_positivo("intervalo_h", intervalo_h) / 24


# ---------------------------------------------------------------- alvos e alertas


def mic_usada(farmaco: str, mic_mg_l: float | None) -> tuple[float, list[Alerta]]:
    """MIC medida, ou a padrão com aviso (genta 1; amica 8 = ponto de corte BrCAST 2026).

    Requisito: RF-AMG-09.
    Requisito: RF-ALE-39.
    """
    _exigir_farmaco(farmaco)
    if mic_mg_l is not None:
        return exigir_positivo("mic_mg_l", mic_mg_l), []
    padrao = MIC_PADRAO_MG_L[farmaco]
    return padrao, [Alerta("AMG_MIC_PRESUMIDA", Nivel.INFORMATIVO,
                           f"Alvo calculado com MIC presumida de {br(padrao)} µg/mL para {farmaco}. Informe a MIC "
                           "medida quando houver.", REF_BRCAST)]


def faixa_alvo(farmaco: str, pop: str, mic_mg_l: float) -> tuple[str, float, float]:
    """Faixa-alvo da grandeza usada no ajuste: ('auc', min, max) ou ('pico', min, max).

        Gentamicina: AUC24 = (80-100) x MIC; paciente crítico (80-120) x MIC.
        Amicacina adulto: pico = (8-10) x MIC.
        Amicacina criança: pico 40-60 (MIC < 4) ou 60-80 (MIC >= 4).

    Referência: ESICM 2020 (Tab. 1); Moore 2025; CHQ 2025. Decisões do
    pesquisador (2026-12-07).
    Requisito: RF-AMG-10.
    """
    _exigir_farmaco(farmaco)
    mic = exigir_positivo("mic_mg_l", mic_mg_l)
    if farmaco == "gentamicina":
        minimo, maximo = FAIXA_AUC_MIC[pop]
        return "auc", minimo * mic, maximo * mic
    if pop == "pediatria":
        chave = "mic_menor_4" if mic < MIC_CORTE_PEDIATRIA_AMICACINA_MG_L else "mic_maior_igual_4"
        return ("pico",) + FAIXA_PICO_AMICACINA_PEDIATRIA_MG_L[chave]
    minimo, maximo = FAIXA_CMAX_MIC_AMICACINA_ADULTO
    return "pico", minimo * mic, maximo * mic


def alertas_vale(farmaco: str, pop: str, cmin_mg_l: float, *, previsto: bool = False) -> list[Alerta]:
    """Vale (Cmin no fim do intervalo): >= limite de atenção → atenção; >= crítico → crítico.

        Atenção: genta 1 (paciente crítico 0,5; criança 1); amica 4 (crítico 2,5; criança 5).
        Crítico: genta 2; amica 10 (nefrotoxicidade).

    Referência: Moore 2025; ESICM 2020 (Tab. 4); CHQ 2025; Yamada 2021.
    Requisito: RF-ALE-40.
    """
    atencao = VALE_ATENCAO_MG_L[farmaco][pop]
    critico = VALE_CRITICO_MG_L[farmaco]
    rotulo = "Vale previsto" if previsto else "Vale"
    if cmin_mg_l >= critico:
        return [Alerta("AMG_VALE_CRITICO", Nivel.CRITICO,
                       f"{rotulo} de {farmaco} {br(cmin_mg_l)} µg/mL (>= {br(critico)}): risco alto de nefrotoxicidade.",
                       REF_YAMADA)]
    if cmin_mg_l >= atencao:
        ref = REF_CHQ if pop == "pediatria" else (REF_ESICM if pop == "critico" else REF_MOORE)
        return [Alerta("AMG_VALE_ALTO", Nivel.ATENCAO,
                       f"{rotulo} de {farmaco} {br(cmin_mg_l)} µg/mL (limite < {br(atencao)}): risco de "
                       "nefrotoxicidade e ototoxicidade.", ref)]
    return []


def alertas_exposicao(farmaco: str, pop: str, mic_mg_l: float, *, auc24_mg_h_l: float,
                      cmax_mg_l: float) -> list[Alerta]:
    """Exposição medida fora da faixa-alvo (RF-AMG-10): atenção, abaixo ou acima.

    Na gentamicina em criança, pico fora de 16-20 µg/mL: informativo (CHQ 2025).
    Requisito: RF-ALE-41.
    """
    grandeza, minimo, maximo = faixa_alvo(farmaco, pop, mic_mg_l)
    valor, nome, unidade = ((auc24_mg_h_l, "AUC24", "µg·h/mL") if grandeza == "auc"
                            else (cmax_mg_l, "Pico (Cmax)", "µg/mL"))
    ref = REF_CHQ if pop == "pediatria" else REF_ESICM
    alertas = []
    if valor < minimo:
        alertas.append(Alerta("AMG_EXPOSICAO_ABAIXO", Nivel.ATENCAO,
                              f"{nome} {br(valor)} {unidade} abaixo do alvo ({br(minimo)}–{br(maximo)}): risco de falha "
                              "terapêutica.", ref))
    elif valor > maximo:
        alertas.append(Alerta("AMG_EXPOSICAO_ACIMA", Nivel.ATENCAO,
                              f"{nome} {br(valor)} {unidade} acima do alvo ({br(minimo)}–{br(maximo)}): risco de "
                              "toxicidade.", ref))
    if farmaco == "gentamicina" and pop == "pediatria":
        pmin, pmax = FAIXA_PICO_GENTAMICINA_PEDIATRIA_MG_L
        if not pmin <= cmax_mg_l <= pmax:
            alertas.append(Alerta("AMG_PICO_PEDIATRIA", Nivel.INFORMATIVO,
                                  f"Pico (Cmax) {br(cmax_mg_l)} µg/mL fora de {br(pmin)}–{br(pmax)} µg/mL (referência "
                                  "pediátrica; o ajuste é pela AUC).", REF_CHQ))
    return alertas


def alertas_alvo_escolhido(farmaco: str, pop: str, mic_mg_l: float, alvo: float) -> list[Alerta]:
    """Alvo escolhido pelo clínico fora da faixa (RF-AMG-10).

    Gentamicina e amicacina em criança: fora da faixa → atenção. Amicacina
    adulto: abaixo de 8 x MIC → atenção; acima de 10 x MIC → informativo.
    Requisito: RF-ALE-42.
    """
    grandeza, minimo, maximo = faixa_alvo(farmaco, pop, mic_mg_l)
    nome = "AUC24-alvo" if grandeza == "auc" else "Pico-alvo"
    if alvo < minimo - 1e-9:
        return [Alerta("AMG_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                       f"{nome} {br(alvo)} abaixo da faixa ({br(minimo)}–{br(maximo)}).", REF_ESICM)]
    if alvo > maximo + 1e-9:
        nivel = Nivel.INFORMATIVO if (farmaco == "amicacina" and pop != "pediatria") else Nivel.ATENCAO
        return [Alerta("AMG_ALVO_FORA_FAIXA", nivel,
                       f"{nome} {br(alvo)} acima da faixa ({br(minimo)}–{br(maximo)}).", REF_ESICM)]
    return []


def alertas_janela_coleta(pop: str, *, tempo_infusao_h: float, tempo1_h: float, tempo2_h: float) -> list[Alerta]:
    """Níveis fora da janela de coleta: atenção (cálculo mantido).

        Adulto: 1º 0,5-1 h após o FIM da infusão; 2º 6-14 h após o INÍCIO.
        Criança: 1º 1,5-2,5 h; 2º 6-8 h, ambos após o INÍCIO.

    Referência: Moore 2025; ESICM 2020 (Tab. 4); Queensland 2026; CHQ 2025.
    Decisão do pesquisador (2026-12-07).
    Requisito: RF-ALE-43.
    """
    if pop == "pediatria":
        janela1, t1_ref, ref = JANELA_1_APOS_INICIO_PEDIATRIA_H, tempo1_h, REF_CHQ
        janela2, desc1 = JANELA_2_APOS_INICIO_PEDIATRIA_H, "após o início da infusão"
    else:
        janela1, t1_ref, ref = JANELA_1_APOS_FIM_ADULTO_H, tempo1_h - tempo_infusao_h, REF_MOORE
        janela2, desc1 = JANELA_2_APOS_INICIO_ADULTO_H, "após o fim da infusão"
    alertas = []
    if not janela1[0] - 1e-9 <= t1_ref <= janela1[1] + 1e-9:
        alertas.append(Alerta("AMG_COLETA_1_FORA_JANELA", Nivel.ATENCAO,
                              f"1º nível coletado {br(t1_ref, sig=2)} h {desc1} (janela {br(janela1[0])}–"
                              f"{br(janela1[1])} h).", ref))
    if not janela2[0] - 1e-9 <= tempo2_h <= janela2[1] + 1e-9:
        alertas.append(Alerta("AMG_COLETA_2_FORA_JANELA", Nivel.ATENCAO,
                              f"2º nível coletado {br(tempo2_h, sig=2)} h após o início da infusão (janela "
                              f"{br(janela2[0])}–{br(janela2[1])} h).",
                              REF_CHQ if pop == "pediatria" else REF_QUEENSLAND))
    return alertas


def alerta_primeira_dose_equilibrio(primeira_dose: bool, intervalo_h: float) -> list[Alerta]:
    """Níveis de dose que não é a 1ª em esquema de doses múltiplas (< 24 h): informativo.

    O cálculo supõe equilíbrio fora da 1ª dose; com intervalos curtos ele pode
    não ter sido atingido nas primeiras doses.
    Requisito: RF-ALE-44.
    """
    if primeira_dose or intervalo_h >= 24:
        return []
    return [Alerta("AMG_SUPOE_EQUILIBRIO", Nivel.INFORMATIVO,
                    "Níveis fora da 1ª dose em doses múltiplas: o cálculo supõe equilíbrio (mesmo esquema e função "
                    "renal estável).", REF_SAWCHUK)]


# ---------------------------------------------------------------- fluxo de ajuste


@dataclass
class ResultadoAjuste:
    farmaco: str
    populacao: str
    mic_mg_l: float
    parametros: ParametrosIndividuais
    grandeza_alvo: str                  # 'auc' ou 'pico'
    faixa_alvo: tuple[float, float]
    recomendada: Projecao
    nos_limites_da_faixa: tuple[Projecao, Projecao]
    candidatos_intervalo: list[Projecao]
    alertas: list[Alerta] = field(default_factory=list)


def _dose_para_alvo(farmaco_grandeza: str, par: ParametrosIndividuais, *, dose_dia: float, alvo: float,
                    intervalo_h: float, tempo_infusao_h: float) -> float:
    if farmaco_grandeza == "auc":
        return dose_para_auc_mg(dose_diaria_atual_mg=dose_dia, auc24_medida_mg_h_l=par.auc24_mg_h_l,
                                auc24_alvo_mg_h_l=alvo, intervalo_h=intervalo_h)
    return dose_para_pico_mg(ke_h=par.ke_h, v_l=par.v_l, pico_alvo_mg_l=alvo, intervalo_h=intervalo_h,
                             tempo_infusao_h=tempo_infusao_h)


def ajustar(*, farmaco: str, idade_anos: float, paciente_critico: bool, dialise: bool, dose_mg: float,
            intervalo_h: float, tempo_infusao_h: float, conc1_mg_l: float, tempo1_h: float, conc2_mg_l: float,
            tempo2_h: float, primeira_dose: bool, alvo: float, mic_mg_l: float | None = None) -> ResultadoAjuste:
    """Dois níveis → parâmetros, exposição, nova dose, intervalo e alertas.

    1. população e escopo (RF-AMG-01); 2. Sawchuk-Zaske (RF-AMG-05);
    3. MIC e faixa-alvo (RF-AMG-09, RF-AMG-10); 4. nova dose pelo alvo do
    clínico (`alvo` = AUC24 na gentamicina, pico na amicacina): genta pela
    AUC (RF-AMG-08), amica pelo pico (RF-AMG-07); 5. intervalo:
    - esquema 1x/dia (intervalo atual >= 24 h): menor de 24/36/48 h em que o
      vale previsto fica abaixo do limite de atenção; se nenhum, 48 h com
      alerta de atenção;
    - doses múltiplas (< 24 h): mantém o intervalo atual;
    6. projeção em equilíbrio (RF-AMG-06) e alertas.

    Referência: decisões do pesquisador (2026-12-07).
    Requisito: RF-AMG-11.
    """
    _exigir_farmaco(farmaco)
    pop = populacao(idade_anos=idade_anos, paciente_critico=paciente_critico, dialise=dialise)
    par = sawchuk_zaske(dose_mg=dose_mg, intervalo_h=intervalo_h, tempo_infusao_h=tempo_infusao_h,
                        conc1_mg_l=conc1_mg_l, tempo1_h=tempo1_h, conc2_mg_l=conc2_mg_l, tempo2_h=tempo2_h,
                        primeira_dose=primeira_dose)
    alvo = exigir_positivo("alvo", alvo)
    mic, alertas = mic_usada(farmaco, mic_mg_l)
    grandeza, minimo, maximo = faixa_alvo(farmaco, pop, mic)
    dose_dia = dose_mg * 24 / intervalo_h

    def projecao(alvo_, tau):
        d = _dose_para_alvo(grandeza, par, dose_dia=dose_dia, alvo=alvo_, intervalo_h=tau,
                            tempo_infusao_h=tempo_infusao_h)
        return projetar_equilibrio(ke_h=par.ke_h, v_l=par.v_l, dose_mg=d, intervalo_h=tau,
                                   tempo_infusao_h=tempo_infusao_h)

    limite_vale = VALE_ATENCAO_MG_L[farmaco][pop]
    if intervalo_h >= 24:
        candidatos = [projecao(alvo, tau) for tau in INTERVALOS_ESTENDIDOS_H]
        aceitos = [p for p in candidatos if p.cmin_mg_l < limite_vale]
        if aceitos:
            recomendada = aceitos[0]
        else:
            recomendada = candidatos[-1]
            alertas.append(Alerta("AMG_SEM_INTERVALO_SEGURO", Nivel.ATENCAO,
                                  f"Nenhum intervalo até {br(INTERVALOS_ESTENDIDOS_H[-1], 0)} h deixa o vale previsto "
                                  f"abaixo de {br(limite_vale)} µg/mL: considere parecer de especialista ou "
                                  "estimativa bayesiana.", REF_SAWCHUK))
    else:
        candidatos = []
        recomendada = projecao(alvo, intervalo_h)
    limites = (projecao(minimo, recomendada.intervalo_h), projecao(maximo, recomendada.intervalo_h))

    alertas += (alertas_exposicao(farmaco, pop, mic, auc24_mg_h_l=par.auc24_mg_h_l, cmax_mg_l=par.cmax_mg_l)
                + alertas_vale(farmaco, pop, par.cmin_mg_l)
                + alertas_vale(farmaco, pop, recomendada.cmin_mg_l, previsto=True)
                + alertas_alvo_escolhido(farmaco, pop, mic, alvo)
                + alertas_janela_coleta(pop, tempo_infusao_h=tempo_infusao_h, tempo1_h=tempo1_h, tempo2_h=tempo2_h)
                + alerta_primeira_dose_equilibrio(primeira_dose, intervalo_h))
    return ResultadoAjuste(farmaco, pop, mic, par, grandeza, (minimo, maximo), recomendada, limites, candidatos,
                           alertas)
