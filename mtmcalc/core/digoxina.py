"""Digoxina: motor clássico (modelo linear de 1 compartimento).

Escopo: adultos (>= 18 anos). Três cálculos:
- estimativa a priori (sem nível): CL por Koup 1975 e V por Jusko 1974, ambos
  dependentes do ClCr, para a dose de ataque e a de manutenção inicial;
- ajuste da manutenção pelo nível em estado de equilíbrio (proporcional);
- alertas de nível, de horário da coleta, de potássio e de equilíbrio.

Unidades: dose em mcg (0,25 mg = 250 mcg), concentração em ng/mL (= mcg/L),
volume em L, clearance em L/h (as equações originais estão em mL/min/1,73 m²
e L/1,73 m² e são convertidas aqui), tempo em h, peso em kg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .antropometria import imc, peso_ideal, superficie_corporal_jusko
from .funcao_renal import cockcroft_gault
from .formatacao import br

IDADE_MINIMA_ANOS = 18
SA_REFERENCIA_M2 = 1.73

REF_KOUP = ("Koup JR, Jusko WJ, Elwood CM, Kohli RK. Digoxin pharmacokinetics: role of renal failure "
            "in dosage regimen design. Clin Pharmacol Ther. 1975;18(1):9-21. doi:10.1002/cpt19751819 "
            "(PMID 1149366)")
REF_JUSKO = ("Jusko WJ, Szefler SJ, Goldfarb AL. Pharmacokinetic design of digoxin dosage regimens in "
             "relation to renal function. J Clin Pharmacol. 1974;14(10):525-535. "
             "doi:10.1002/j.1552-4604.1974.tb01367.x (PMID 4430731)")
REF_BULA = ("Bula do profissional de digoxina, genéricos registrados na Anvisa (Teuto exp. 0681692251, "
            "21/05/2025; Pharlab exp. 0596082266, 17/06/2026; Prati-Donaduzzi exp. 1592234211, 26/04/2021)")
REF_ALVO = ("Diretriz Brasileira de Cardiogeriatria 2026 (SBC); Heidenreich PA et al. 2022 AHA/ACC/HFSA "
            "Guideline for the Management of Heart Failure; Gona SR et al. 2023 (PMC10350506)")
REF_LARSSON = ("Larsson A et al. New monitoring recommendations for digoxin during the last two decades. "
               "2025 (PMC12261267)")
REF_PLANILHA = "Planilha-mestra do projeto, aba 'Equações TDM (Base)', linha Digoxina"


class Formulacao(str, Enum):
    COMPRIMIDO = "comprimido"
    ELIXIR = "elixir"


# Biodisponibilidade oral (bulas da Anvisa: "comprimido ... aproximadamente 63%, elixir 75%").
BIODISPONIBILIDADE = {Formulacao.COMPRIMIDO: 0.63, Formulacao.ELIXIR: 0.75}

# Koup 1975, Eq. 6 (p. 17): CL = 1,303 x ClCr + Clm (mL/min/1,73 m²).
KOUP_INCLINACAO = 1.303
KOUP_CLM_SEM_IC = 41.0   # mL/min/1,73 m²
KOUP_CLM_COM_IC = 20.0   # mL/min/1,73 m²: IC moderada a grave (Koup 1975, p. 17 e Método 4)

# Jusko 1974, Eq. 8 (p. 530): V = VA + VN x ClCr / (KD + ClCr) (L/1,73 m²).
JUSKO_VA_L = 226.0
JUSKO_VN_L = 298.0
JUSKO_KD_ML_MIN = 29.1

# Peso de cálculo: peso ideal (Devine) nos obesos; decisão do pesquisador (2026-12-03),
# a partir de Jusko 1974 (p. 527) e Koup 1975 (p. 17): digoxina não se distribui na gordura.
IMC_OBESIDADE_KG_M2 = 30.0

# Faixa-alvo e limiares: SBC 2026, AHA/ACC/HFSA 2022 e planilha-mestra (decisões do pesquisador).
FAIXA_ALVO_NG_ML = (0.5, 0.9)
LIMIAR_ATENCAO_NG_ML = 1.0    # alerta amarelo
LIMIAR_CRITICO_NG_ML = 1.2    # alerta vermelho

# Coleta: bula "6 horas ou mais após a última dose"; planilha ">= 6-8 h".
COLETA_MINIMA_H = 6.0
COLETA_RECOMENDADA_H = 8.0

POTASSIO_MINIMO_MMOL_L = 3.5   # decisão do pesquisador (2026-12-03)

# ng/mL x 1,28 = nmol/L (bulas da Anvisa).
NMOL_L_POR_NG_ML = 1.28

ML_MIN_PARA_L_H = 60 / 1000


def faixa_etaria(idade_anos: float) -> None:
    """Confere a idade: o cálculo cobre só adultos (>= 18 anos).

    Decisão do pesquisador (2026-12-03), igual ao fenobarbital.
    Requisito: RF-DIG-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de digoxina cobre apenas adultos (>= 18 anos)")


def biodisponibilidade(formulacao: str) -> float:
    """F por formulação oral: comprimido 0,63; elixir 0,75.

    Referência: bulas do profissional de digoxina na Anvisa (ver REF_BULA).
    Jusko 1974 dava 0,6 e 0,75 para o Lanoxin da época.
    Requisito: RF-DIG-02.
    """
    try:
        return BIODISPONIBILIDADE[Formulacao(formulacao)]
    except ValueError:
        raise ValueError(f"formulação inválida: {formulacao!r} (use 'comprimido' ou 'elixir')") from None


def peso_calculo_kg(peso_kg: float, altura_cm: float, sexo: str) -> float:
    """Peso usado no Cockcroft-Gault e na superfície corporal.

    IMC >= 30 kg/m²: peso ideal de Devine (RF-ANT-02), se menor que o peso total.
    Demais: peso total.

    Base: digoxina não se distribui no tecido adiposo; Jusko 1974 (p. 527, 533)
    e Koup 1975 (p. 17) usam peso magro ("lean body weight") nos obesos. O peso
    magro deles é o peso desejável de tabela; o de Devine é a aproximação
    escolhida pelo pesquisador (2026-12-03), com o limiar de IMC 30.
    Requisito: RF-DIG-03.
    """
    peso = exigir_positivo("peso_kg", peso_kg)
    if imc(peso, altura_cm) >= IMC_OBESIDADE_KG_M2:
        return min(peso, peso_ideal(altura_cm, sexo))
    return peso


def _clcr_normalizado(clcr_ml_min: float, sa_m2: float) -> float:
    return clcr_ml_min * SA_REFERENCIA_M2 / sa_m2


def clearance_apriori_l_h(clcr_ml_min: float, sa_m2: float, insuficiencia_cardiaca: bool) -> float:
    """Clearance total de digoxina estimado pela função renal (a priori).

    CL (mL/min/1,73 m²) = 1,303 x ClCr(mL/min/1,73 m²) + Clm
    Clm = 41 mL/min/1,73 m²; 20 com insuficiência cardíaca moderada a grave.
    ClCr normalizado = ClCr x 1,73 / SA; o resultado volta para mL/min
    multiplicando por SA / 1,73 e para L/h multiplicando por 0,06.

    Referência: Koup et al., Clin Pharmacol Ther 1975, Eq. 6 (p. 17).
    Requisito: RF-DIG-04.

    Limitações: regressão em 10 pessoas (6 com insuficiência renal grave e
    4 normais); Clm = 20 na IC é correção "em parte empírica" (p. 19). O
    próprio artigo conclui que o ClCr prediz mal o CL da digoxina: a
    estimativa é ponto de partida e precisa de confirmação por nível sérico.
    """
    clcr = exigir_positivo("clcr_ml_min", clcr_ml_min)
    sa = exigir_positivo("sa_m2", sa_m2)
    clm = KOUP_CLM_COM_IC if insuficiencia_cardiaca else KOUP_CLM_SEM_IC
    cl_normalizado = KOUP_INCLINACAO * _clcr_normalizado(clcr, sa) + clm
    return cl_normalizado * sa / SA_REFERENCIA_M2 * ML_MIN_PARA_L_H


def volume_apriori_l(clcr_ml_min: float, sa_m2: float) -> float:
    """Volume de distribuição de digoxina estimado pela função renal (a priori).

    V (L/1,73 m²) = 226 + 298 x ClCr / (29,1 + ClCr),  ClCr em mL/min/1,73 m²
    V (L) = V(L/1,73 m²) x SA / 1,73

    Referência: Jusko et al., J Clin Pharmacol 1974, Eq. 8 (p. 530).
    Requisito: RF-DIG-05.

    Limitações: parâmetros ajustados num grupo muito pequeno ("must be used
    with caution", p. 532); Koup 1975 não achou relação consistente entre ClCr
    e V em 7 pacientes com insuficiência renal.
    """
    clcr_n = _clcr_normalizado(exigir_positivo("clcr_ml_min", clcr_ml_min), exigir_positivo("sa_m2", sa_m2))
    v_normalizado = JUSKO_VA_L + JUSKO_VN_L * clcr_n / (JUSKO_KD_ML_MIN + clcr_n)
    return v_normalizado * sa_m2 / SA_REFERENCIA_M2


def dose_ataque_mcg(volume_l: float, conc_alvo_ng_ml: float, f: float, conc_atual_ng_ml: float = 0.0) -> float:
    """Dose de ataque total (mcg).

    DA = V x (C_alvo - C_atual) / F

    Referência: Jusko 1974, Eq. 3 e texto (p. 526-527): carga corporal
    X = C x V, dividida por F. A bula orienta fracionar a dose de ataque.
    Requisito: RF-DIG-06.
    """
    v = exigir_positivo("volume_l", volume_l)
    alvo = exigir_positivo("conc_alvo_ng_ml", conc_alvo_ng_ml)
    f = exigir_positivo("f", f)
    if conc_atual_ng_ml < 0:
        raise ValueError("conc_atual_ng_ml não pode ser negativa")
    if conc_atual_ng_ml >= alvo:
        raise ValueError("concentração atual já atinge o alvo: dose de ataque não se aplica")
    return v * (alvo - conc_atual_ng_ml) / f


def dose_manutencao_mcg(cl_l_h: float, conc_alvo_ng_ml: float, intervalo_h: float, f: float) -> float:
    """Dose de manutenção (mcg por administração).

    Dose = CL x C_alvo x tau / F

    Referência: Koup 1975, Eq. 4 (C_ss = F x Dose / (Cl_B x tau)), isolando a dose.
    Requisito: RF-DIG-07.
    """
    cl = exigir_positivo("cl_l_h", cl_l_h)
    alvo = exigir_positivo("conc_alvo_ng_ml", conc_alvo_ng_ml)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    return cl * alvo * tau / exigir_positivo("f", f)


def clearance_individual_l_h(dose_mcg: float, intervalo_h: float, conc_ss_ng_ml: float, f: float) -> float:
    """Clearance individual a partir de um nível em estado de equilíbrio.

    CL = F x Dose / (tau x C_ss)

    Referência: Koup 1975, Eq. 4, isolando o clearance.
    Requisito: RF-DIG-08.

    Limitação: usa o nível como concentração média do intervalo; aceitável
    porque a coleta é feita na fase de platô (>= 6 h após a dose) e a
    meia-vida (30-40 h, maior na insuficiência renal) supera o intervalo.
    """
    dose = exigir_positivo("dose_mcg", dose_mcg)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    css = exigir_positivo("conc_ss_ng_ml", conc_ss_ng_ml)
    return exigir_positivo("f", f) * dose / (tau * css)


def meia_vida_h(cl_l_h: float, volume_l: float) -> float:
    """Meia-vida estimada: t½ = ln2 x V / CL.

    Referência: Jusko 1974, Eq. 6 (t½ = 0,693 / k_el), com k_el = CL / V.
    Requisito: RF-DIG-09.
    """
    return math.log(2) * exigir_positivo("volume_l", volume_l) / exigir_positivo("cl_l_h", cl_l_h)


def dias_para_equilibrio(meia_vida_horas: float) -> float:
    """Tempo até o estado de equilíbrio: 5 meias-vidas, em dias.

    Decisão do pesquisador (2026-12-03): 5 t½ da estimativa a priori do
    paciente (Jusko 1974, p. 527, fala em "more than four elimination half-lives").
    Requisito: RF-DIG-13.
    """
    return 5 * exigir_positivo("meia_vida_horas", meia_vida_horas) / 24


def nmol_l_para_ng_ml(conc_nmol_l: float) -> float:
    """Converte digoxina de nmol/L para ng/mL: ng/mL = nmol/L / 1,28.

    Referência: bulas da Anvisa ("multiplicar ng/mL por 1,28"). Larsson 2025
    usa 1,281; a diferença é desprezível.
    Requisito: RF-DIG-10.
    """
    return exigir_positivo("conc_nmol_l", conc_nmol_l) / NMOL_L_POR_NG_ML


# ---------------------------------------------------------------- alertas


def alertas_nivel(conc_ng_ml: float) -> list[Alerta]:
    """Classifica o nível pela faixa-alvo e pelos limiares de alerta.

    >= 1,2 ng/mL: crítico (vermelho). >= 1,0: atenção (amarelo).
    > 0,9 e < 1,0: informativo, acima da faixa-alvo (decisão do pesquisador,
    2026-12-03). < 0,5: atenção, abaixo da faixa.
    Faixa 0,5-0,9 ng/mL: SBC 2026 e AHA/ACC/HFSA 2022; limiares da planilha-mestra.
    Requisito: RF-ALE-06.
    """
    minimo, maximo = FAIXA_ALVO_NG_ML
    if conc_ng_ml >= LIMIAR_CRITICO_NG_ML:
        return [Alerta("DIG_CRITICO", Nivel.CRITICO,
                       f"Nível {br(conc_ng_ml)} ng/mL >= {br(LIMIAR_CRITICO_NG_ML)} ng/mL: associado a maior mortalidade.",
                       REF_ALVO)]
    if conc_ng_ml >= LIMIAR_ATENCAO_NG_ML:
        return [Alerta("DIG_ATENCAO", Nivel.ATENCAO,
                       f"Nível {br(conc_ng_ml)} ng/mL >= {br(LIMIAR_ATENCAO_NG_ML)} ng/mL, acima da faixa-alvo "
                       f"({br(minimo)}–{br(maximo)} ng/mL).", REF_ALVO)]
    if conc_ng_ml > maximo:
        return [Alerta("DIG_ACIMA", Nivel.INFORMATIVO,
                       f"Nível {br(conc_ng_ml)} ng/mL acima da faixa-alvo ({br(minimo)}–{br(maximo)} ng/mL).", REF_ALVO)]
    if conc_ng_ml < minimo:
        return [Alerta("DIG_ABAIXO", Nivel.ATENCAO,
                       f"Nível {br(conc_ng_ml)} ng/mL abaixo da faixa-alvo ({br(minimo)}–{br(maximo)} ng/mL).", REF_ALVO)]
    return []


def conferir_coleta(horas_desde_ultima_dose: float) -> list[Alerta]:
    """Horário da coleta em relação à última dose.

    < 6 h: o cálculo é recusado (ForaDoEscopo): o nível ainda está na fase de
    distribuição e superestima a concentração de equilíbrio.
    6 a < 8 h: alerta de atenção. >= 8 h: sem alerta.
    Referências: bulas da Anvisa ("6 horas ou mais após a última dose");
    planilha-mestra (">= 6-8 h"); decisão do pesquisador (2026-12-03).
    Requisito: RF-ALE-07.
    """
    horas = exigir_positivo("horas_desde_ultima_dose", horas_desde_ultima_dose)
    if horas < COLETA_MINIMA_H:
        raise ForaDoEscopo(
            f"coleta {br(horas)} h após a dose: o nível só é interpretável com >= {br(COLETA_MINIMA_H)} h")
    if horas < COLETA_RECOMENDADA_H:
        return [Alerta("DIG_COLETA_PRECOCE", Nivel.ATENCAO,
                       f"Coleta {br(horas)} h após a dose: o ideal é >= {br(COLETA_RECOMENDADA_H)} h; "
                       "o nível pode estar superestimado.", f"{REF_BULA}; {REF_PLANILHA}")]
    return []


def alerta_potassio(potassio_mmol_l: float | None) -> list[Alerta]:
    """Hipocalemia aumenta o risco de toxicidade da digoxina.

    K+ < 3,5 mmol/L: atenção. Sem valor informado: atenção para dosar.
    Limiar: decisão do pesquisador (2026-12-03); planilha-mestra e Gona 2023.
    Requisito: RF-ALE-08.
    """
    if potassio_mmol_l is None:
        return [Alerta("DIG_POTASSIO_AUSENTE", Nivel.ATENCAO,
                       "Potássio sérico não informado: hipocalemia aumenta o risco de toxicidade.",
                       f"{REF_PLANILHA}; Gona 2023 (PMC10350506)")]
    k = exigir_positivo("potassio_mmol_l", potassio_mmol_l)
    if k < POTASSIO_MINIMO_MMOL_L:
        return [Alerta("DIG_HIPOCALEMIA", Nivel.ATENCAO,
                       f"Potássio {br(k)} mmol/L < {br(POTASSIO_MINIMO_MMOL_L)} mmol/L: risco aumentado de "
                       "toxicidade mesmo com nível na faixa.", f"{REF_PLANILHA}; Gona 2023 (PMC10350506)")]
    return []


def alerta_equilibrio(dias_desde_mudanca: float, dias_equilibrio: float) -> list[Alerta]:
    """Alerta se o nível foi coletado antes do estado de equilíbrio estimado.

    Critério: 5 meias-vidas a priori do paciente (RF-DIG-09). O cálculo segue,
    mas o ajuste proporcional superestima a dose necessária.
    Requisito: RF-ALE-09.
    """
    if dias_desde_mudanca < 0:
        raise ValueError("dias_desde_mudanca não pode ser negativo")
    if dias_desde_mudanca >= dias_equilibrio:
        return []
    return [Alerta("DIG_FORA_EQUILIBRIO", Nivel.CRITICO,
                   f"Nível coletado com {br(dias_desde_mudanca)} dias desde o início ou a última mudança de dose; "
                   f"o equilíbrio estimado para este paciente exige {br(dias_equilibrio, 1)} dias. "
                   "O nível ainda deve subir: o ajuste proporcional superestima a dose necessária.",
                   f"{REF_JUSKO} (Eq. 6)")]


ALERTA_MAGNESIO = Alerta(
    "DIG_MAGNESIO", Nivel.INFORMATIVO,
    "Conferir o magnésio sérico: hipomagnesemia aumenta o risco de toxicidade.", REF_PLANILHA)

ALERTA_METODO = Alerta(
    "DIG_METODO_ANALITICO", Nivel.INFORMATIVO,
    "Resultados variam entre plataformas laboratoriais (ex.: +13–17% na troca Abbott -> Roche); "
    "comparar níveis do mesmo método.", REF_LARSSON)

ALERTA_APRIORI = Alerta(
    "DIG_APRIORI_IMPRECISO", Nivel.INFORMATIVO,
    "Estimativa a priori (Koup 1975; Jusko 1974) derivada de amostras pequenas e de baixa precisão "
    "individual: confirmar com nível sérico em estado de equilíbrio.", f"{REF_KOUP}; {REF_JUSKO}")


# ---------------------------------------------------------------- fluxos


@dataclass
class EstimativaApriori:
    peso_calculo_kg: float
    clcr_ml_min: float
    sa_m2: float
    cl_l_h: float
    volume_l: float
    meia_vida_h: float
    dias_equilibrio: float


def estimar_apriori(*, idade_anos: float, peso_kg: float, altura_cm: float, sexo: str,
                    creatinina_mg_dl: float, insuficiencia_cardiaca: bool) -> EstimativaApriori:
    """Peso de cálculo → ClCr (Cockcroft-Gault) → SA → CL e V a priori → t½.

    Requisito: RF-DIG-11.
    """
    faixa_etaria(idade_anos)
    if not isinstance(insuficiencia_cardiaca, bool):
        raise TypeError("insuficiencia_cardiaca deve ser True ou False")
    peso = peso_calculo_kg(peso_kg, altura_cm, sexo)
    clcr = cockcroft_gault(idade_anos, peso, creatinina_mg_dl, sexo)
    sa = superficie_corporal_jusko(peso)
    cl = clearance_apriori_l_h(clcr, sa, insuficiencia_cardiaca)
    v = volume_apriori_l(clcr, sa)
    t12 = meia_vida_h(cl, v)
    return EstimativaApriori(peso, clcr, sa, cl, v, t12, dias_para_equilibrio(t12))


@dataclass
class ResultadoApriori:
    estimativa: EstimativaApriori
    dose_ataque_mcg: float
    dose_manutencao_mcg: float
    alertas: list[Alerta] = field(default_factory=list)


def calcular_apriori(*, idade_anos: float, peso_kg: float, altura_cm: float, sexo: str,
                     creatinina_mg_dl: float, insuficiencia_cardiaca: bool,
                     formulacao: str, intervalo_h: float, conc_alvo_ng_ml: float,
                     potassio_mmol_l: float | None = None) -> ResultadoApriori:
    """Início de tratamento sem nível: dose de ataque e de manutenção a priori.

    Requisito: RF-DIG-14.
    """
    est = estimar_apriori(idade_anos=idade_anos, peso_kg=peso_kg, altura_cm=altura_cm, sexo=sexo,
                          creatinina_mg_dl=creatinina_mg_dl, insuficiencia_cardiaca=insuficiencia_cardiaca)
    f = biodisponibilidade(formulacao)
    ataque = dose_ataque_mcg(est.volume_l, conc_alvo_ng_ml, f)
    manutencao = dose_manutencao_mcg(est.cl_l_h, conc_alvo_ng_ml, intervalo_h, f)
    alertas = ([ALERTA_APRIORI] + _alerta_alvo(conc_alvo_ng_ml) + alerta_potassio(potassio_mmol_l)
               + [ALERTA_MAGNESIO])
    return ResultadoApriori(est, ataque, manutencao, alertas)


@dataclass
class ResultadoAjuste:
    cl_l_h: float
    dose_mcg: float
    estimativa: EstimativaApriori
    alertas: list[Alerta] = field(default_factory=list)


def ajustar_por_nivel(*, idade_anos: float, peso_kg: float, altura_cm: float, sexo: str,
                      creatinina_mg_dl: float, insuficiencia_cardiaca: bool,
                      dose_atual_mcg: float, intervalo_atual_h: float, formulacao_atual: str,
                      conc_medida_ng_ml: float, horas_desde_ultima_dose: float,
                      dias_desde_mudanca: float, conc_alvo_ng_ml: float,
                      formulacao_nova: str | None = None, intervalo_novo_h: float | None = None,
                      potassio_mmol_l: float | None = None) -> ResultadoAjuste:
    """Ajuste da manutenção pelo nível: coleta → CL individual → nova dose, com alertas.

    Dose_nova = CL_ind x C_alvo x tau_novo / F_nova, com CL_ind = F_atual x Dose_atual / (tau x C).
    Mantidos formulação e intervalo, equivale a Dose_atual x C_alvo / C_medida.
    A estimativa a priori serve só para o critério de equilíbrio (RF-ALE-09).
    Requisito: RF-DIG-12.
    """
    alertas_coleta = conferir_coleta(horas_desde_ultima_dose)
    est = estimar_apriori(idade_anos=idade_anos, peso_kg=peso_kg, altura_cm=altura_cm, sexo=sexo,
                          creatinina_mg_dl=creatinina_mg_dl, insuficiencia_cardiaca=insuficiencia_cardiaca)
    cl = clearance_individual_l_h(dose_atual_mcg, intervalo_atual_h, conc_medida_ng_ml,
                                  biodisponibilidade(formulacao_atual))
    dose = dose_manutencao_mcg(cl, conc_alvo_ng_ml, intervalo_novo_h or intervalo_atual_h,
                               biodisponibilidade(formulacao_nova or formulacao_atual))
    alertas = (alertas_nivel(conc_medida_ng_ml) + alertas_coleta
               + alerta_equilibrio(dias_desde_mudanca, est.dias_equilibrio)
               + alerta_potassio(potassio_mmol_l) + _alerta_alvo(conc_alvo_ng_ml)
               + [ALERTA_MAGNESIO, ALERTA_METODO])
    return ResultadoAjuste(cl, dose, est, alertas)


def _alerta_alvo(conc_alvo_ng_ml: float) -> list[Alerta]:
    minimo, maximo = FAIXA_ALVO_NG_ML
    if minimo <= conc_alvo_ng_ml <= maximo:
        return []
    return [Alerta("DIG_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                   f"Concentração-alvo {br(conc_alvo_ng_ml)} ng/mL fora da faixa-alvo ({br(minimo)}–{br(maximo)} ng/mL).",
                   REF_ALVO)]
