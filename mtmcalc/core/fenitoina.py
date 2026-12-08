"""Fenitoína: motor clássico (Michaelis-Menten + fração livre medida ou estimada).

Escopo (decisões do pesquisador, 2026-12-07): adultos (>= 18 anos); idoso
>= 65 com alerta. Pediatria fica para depois.

Fração livre em três degraus (decisão do pesquisador, 2026-12-07):
1. fenitoína livre medida (padrão-ouro): fu = livre/total do próprio paciente;
2. sem livre medida:
   - paciente crítico (terapia intensiva): estimativa de Barra 2020, com alerta;
   - estável, com albumina: Winter-Tozer original (Krasowski 2012);
   - estável, sem albumina: fu = 0,10 (90% ligada; ILAE 2008);
3. ClCr < 10 mL/min, diálise ou valproato: nenhuma equação (fora da validade
   de Barra 2020 e das coortes de Winter-Tozer) → alerta crítico para medir
   a livre; dose só com a livre medida.

Ajuste da manutenção por Michaelis-Menten sobre a concentração TOTAL, com o
alvo total individual = alvo livre / fu. Um nível: Km populacional 5 e 6 mg/L
(ILAE 2008); dois níveis em doses diferentes: Vmax e Km do paciente.

Unidades: concentração em µg/mL (= mg/L; parâmetros com sufixo _mg_l),
dose em mg/dia do MESMO produto e via (sem troca de formulação: F e S se
cancelam no Vmax aparente), albumina em g/dL, ureia em mg/dL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .formatacao import br

REF_ILAE = ("Patsalos PN et al. Antiepileptic drugs—best practice guidelines for therapeutic drug monitoring: "
            "a position paper by the subcommission on therapeutic drug monitoring, ILAE Commission on "
            "Therapeutic Strategies. Epilepsia. 2008;49(7):1239-1276. doi:10.1111/j.1528-1167.2008.01561.x")
REF_BARRA = ("Barra ME, Phillips KM, Chung DY, Rosenthal ES. A Novel Correction Equation Avoids High-Magnitude "
             "Errors in Interpreting Therapeutic Drug Monitoring of Phenytoin Among Critically Ill Patients. "
             "Ther Drug Monit. 2020;42(4):617-625. PMID 32049893 (PMC7377971)")
REF_KRASOWSKI = ("Krasowski MD, Penrod LE. Clinical decision support of therapeutic drug monitoring of "
                 "phenytoin: measured versus adjusted phenytoin plasma concentrations. BMC Med Inform Decis "
                 "Mak. 2012;12:7. doi:10.1186/1472-6947-12-7")
REF_SUMARNO = ("Sumarno, Kusumastuti K, Khotib J. An analysis of the Michaelis-Menten pharmacokinetics of "
               "phenytoin in epileptic Indonesian adults. Pharmacy Education. 2023;23(4):311-315. "
               "doi:10.46542/pe.2023.234.311315 (equação de Shargel & Yu, 2022)")
REF_GLAUSER = ("Glauser T et al. Evidence-Based Guideline: Treatment of Convulsive Status Epilepticus in Children "
               "and Adults. Epilepsy Curr. 2016;16(1):48-61. PMID 26900382 (Figura 1)")
REF_BULA_HIDANTAL = ("Hidantal (fenitoína), Cosmed: bula do comprimido 100 mg (fenitoína base) e do injetável "
                     "50 mg/mL de fenitoína sódica = 46 mg de base (2025)")
REF_BULA_HIPOLABOR = "Fenitoína sódica injetável 50 mg/mL, Hipolabor: bula do profissional (ataque 10-15, até 20-30 mg/kg)"

IDADE_MINIMA_ANOS = 18
IDADE_IDOSO_ANOS = 65

UMOL_L_POR_MG_L = 3.96          # ILAE 2008, Tabela 1 (10-20 mg/L = 40-79 µmol/L)

FAIXA_TOTAL_MG_L = (10.0, 20.0)  # ILAE 2008
FAIXA_LIVRE_MG_L = (1.0, 2.0)    # Barra 2020; ILAE 2008
TOTAL_CRITICO_MG_L = 30.0        # bula Hidantal: ataxia ~30 µg/mL (decisão do pesquisador 2026-12-07)
LIVRE_CRITICO_MG_L = 3.0         # mesma proporção de 10% (decisão do pesquisador 2026-12-07)
FU_PADRAO = 0.10                 # ~90% ligada à albumina (ILAE 2008)

KM_POPULACIONAL_MG_L = (5.0, 6.0)          # ILAE 2008 (Bauer & Blouin 1982; Wilder 2001)
VMAX_POPULACIONAL_MG_KG_DIA = (5.0, 9.0)   # ILAE 2008
CLCR_MINIMO_EQUACOES_ML_MIN = 10.0         # Barra 2020 (exclusão)
DIAS_EQUILIBRIO = 7                         # bula Hidantal: 7-10 dias com 300 mg/dia

FAIXA_ATAQUE_MG_KG = (15.0, 20.0)  # Glauser 2016 (20 mg EF/kg); bula Hipolabor (10-15; até 20-30)
ATAQUE_MAXIMO_MG = 1500.0          # Glauser 2016 (máx. 1.500 mg EF = fenitoína sódica)
FRACAO_BASE_NO_SAL = 46.0 / 50.0   # bula Hidantal injetável: 50 mg sódica = 46 mg base


# ---------------------------------------------------------------- escopo e unidades


def faixa_etaria(idade_anos: float) -> bool:
    """Confere a idade (só adultos, >= 18) e devolve True se idoso (>= 65).

    Referência: ILAE 2008 (Vmax ~20% menor e faixa possivelmente mais baixa
    em idosos). Decisão do pesquisador (2026-12-07).
    Requisito: RF-PHT-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de fenitoína cobre apenas adultos (>= 18 anos)")
    return idade_anos >= IDADE_IDOSO_ANOS


def umol_l_para_mg_l(conc_umol_l: float) -> float:
    """Converte fenitoína de µmol/L para mg/L (= µg/mL).

        mg/L = µmol/L ÷ 3,96

    Referência: ILAE 2008, Tabela 1 (fator de conversão; 10-20 mg/L = 40-79 µmol/L).
    Requisito: RF-PHT-02.
    """
    return exigir_positivo("conc_umol_l", conc_umol_l) / UMOL_L_POR_MG_L


# ---------------------------------------------------------------- fração livre


def livre_winter_tozer(total_mg_l: float, albumina_g_dl: float) -> float:
    """Fenitoína livre estimada pela equação de Winter-Tozer (Sheiner-Tozer) original.

        total corrigida = total / (0,2 × albumina + 0,1)        (albumina em g/dL)
        livre estimada  = total corrigida / 10                  (fração livre de 10%)

    Referência: Krasowski 2012 (equação impressa); origem em Winter & Tozer,
    Applied Pharmacokinetics, 3ª ed., 1992. Coeficiente 0,2 = original (Barra 2020).
    Requisito: RF-PHT-03.

    Limitações: derivada em ambulatoriais com epilepsia, ensaio a 37 °C;
    subestima a livre em pacientes críticos (Barra 2020) e não vale com
    ClCr < 10, diálise ou valproato.
    """
    total = exigir_positivo("total_mg_l", total_mg_l)
    albumina = exigir_positivo("albumina_g_dl", albumina_g_dl)
    if albumina > 7:
        raise ValueError(f"albumina {br(albumina)} g/dL fora do possível (use g/dL)")
    return total / (0.2 * albumina + 0.1) / 10


def livre_barra(*, total_mg_l: float, idade_anos: float, albumina_g_dl: float, bun_mg_dl: float,
                paciente_critico: bool) -> float:
    """Fenitoína livre estimada pela equação populacional de Barra 2020.

        livre = 1,69 + 0,139·total − 0,008·idade − 0,424·albumina + 0,010·BUN + 0,288·(crítico: 1; não: 0)

    (total e livre em µg/mL; idade em anos; albumina em g/dL; BUN em mg/dL).
    Referência: Barra 2020, Tabela 3 ("Population Derived Estimation Equation").
    Requisito: RF-PHT-04.

    Limitações: um único hospital (EUA), ensaio a 37 °C, n = 81 (treino) e 52
    (teste); excluiu valproato, terapia renal substitutiva e ClCr < 10. Erro
    médio na validação em pacientes críticos: −0,32 µg/mL. Estimativa não
    positiva → fora da validade (ForaDoEscopo).
    """
    total = exigir_positivo("total_mg_l", total_mg_l)
    idade = exigir_positivo("idade_anos", idade_anos)
    albumina = exigir_positivo("albumina_g_dl", albumina_g_dl)
    bun = exigir_positivo("bun_mg_dl", bun_mg_dl)
    if not isinstance(paciente_critico, bool):
        raise TypeError("paciente_critico deve ser True ou False")
    if albumina > 7:
        raise ValueError(f"albumina {br(albumina)} g/dL fora do possível (use g/dL)")
    livre = 1.69 + 0.139 * total - 0.008 * idade - 0.424 * albumina + 0.010 * bun + 0.288 * paciente_critico
    if livre <= 0:
        raise ForaDoEscopo("a equação de Barra 2020 deu fenitoína livre não positiva: fora da validade; meça a "
                           "fenitoína livre")
    return livre


@dataclass(frozen=True)
class FracaoLivre:
    fonte: str                 # 'medida', 'barra', 'winter_tozer', 'padrao' ou 'indisponivel'
    livre_mg_l: float | None
    fu: float | None
    alertas: list[Alerta]


def fracao_livre(*, total_mg_l: float, idade_anos: float, paciente_critico: bool, clcr_ml_min: float | None,
                 dialise: bool, valproato: bool, livre_medida_mg_l: float | None = None,
                 albumina_g_dl: float | None = None, bun_mg_dl: float | None = None) -> FracaoLivre:
    """Escolhe a fonte da fenitoína livre pelos três degraus (ver o módulo).

        fu = livre / total

    Degrau 1: livre medida. Degrau 3 (sem equação válida): ClCr < 10,
    diálise ou valproato → 'indisponivel' + alerta crítico. Degrau 2:
    paciente crítico → Barra (exige albumina e BUN; sem eles, 'indisponivel'
    + alerta crítico); estável com albumina → Winter-Tozer; estável sem
    albumina → fu padrão 0,10 com alerta informativo.
    Referência: Barra 2020; Krasowski 2012; ILAE 2008. Decisão do pesquisador (2026-12-07).
    Requisito: RF-PHT-05.
    """
    total = exigir_positivo("total_mg_l", total_mg_l)
    for nome, v in (("paciente_critico", paciente_critico), ("dialise", dialise), ("valproato", valproato)):
        if not isinstance(v, bool):
            raise TypeError(f"{nome} deve ser True ou False")
    if livre_medida_mg_l is not None:
        livre = exigir_positivo("livre_medida_mg_l", livre_medida_mg_l)
        if livre >= total:
            raise ValueError("a fenitoína livre deve ser menor que a total")
        return FracaoLivre("medida", livre, livre / total, [])

    motivos = []
    if clcr_ml_min is not None and exigir_positivo("clcr_ml_min", clcr_ml_min) < CLCR_MINIMO_EQUACOES_ML_MIN:
        motivos.append(f"ClCr {br(clcr_ml_min)} mL/min, abaixo de {br(CLCR_MINIMO_EQUACOES_ML_MIN, 0)}")
    if dialise:
        motivos.append("diálise")
    if valproato:
        motivos.append("valproato concomitante (deslocamento da albumina e inibição do metabolismo)")
    if paciente_critico and (albumina_g_dl is None or bun_mg_dl is None):
        motivos.append("paciente crítico sem albumina e ureia para a estimativa")
    if motivos:
        return FracaoLivre("indisponivel", None, None, [Alerta(
            "PHT_MEDIR_LIVRE", Nivel.CRITICO,
            f"Fenitoína total não interpretável ({'; '.join(motivos)}): nenhuma equação de estimativa é válida. "
            "Meça a fenitoína livre; a dose só é calculada com a livre medida.", REF_BARRA)])

    if paciente_critico:
        livre = livre_barra(total_mg_l=total, idade_anos=idade_anos, albumina_g_dl=albumina_g_dl,
                            bun_mg_dl=bun_mg_dl, paciente_critico=True)
        return FracaoLivre("barra", livre, livre / total, [Alerta(
            "PHT_LIVRE_ESTIMADA_BARRA", Nivel.ATENCAO,
            f"Fenitoína livre ESTIMADA em {br(livre)} µg/mL (Barra 2020; erro médio de −0,32 µg/mL em pacientes "
            "críticos, hospital único, ensaio a 37 °C). Prefira medir a fenitoína livre.", REF_BARRA)])
    if albumina_g_dl is not None:
        livre = livre_winter_tozer(total, albumina_g_dl)
        return FracaoLivre("winter_tozer", livre, livre / total, [Alerta(
            "PHT_LIVRE_ESTIMADA_WT", Nivel.INFORMATIVO,
            f"Fenitoína livre estimada em {br(livre)} µg/mL (total corrigida {br(livre * 10)} µg/mL) pela "
            "Winter-Tozer (albumina; ensaio a 37 °C). A livre medida é preferível.", REF_KRASOWSKI)])
    return FracaoLivre("padrao", total * FU_PADRAO, FU_PADRAO, [Alerta(
        "PHT_ALBUMINA_NAO_INFORMADA", Nivel.INFORMATIVO,
        "Albumina não informada: interpretação pela total com fração livre presumida de 10%.", REF_ILAE)])


def alvo_total_individual(alvo_livre_mg_l: float, fu: float) -> float:
    """Concentração total que corresponde ao alvo livre, na fração livre do paciente.

        alvo total = alvo livre / fu

    Ex.: fu 0,10 → alvo livre 1-2 = total 10-20; fu 0,20 → total 5-10.
    Referência: a total depende da fração livre e a livre não (Cheng 2016,
    a partir de Perucca 1980); faixas do ILAE 2008. Decisão do pesquisador (2026-12-07).
    Requisito: RF-PHT-06.
    """
    fu = exigir_positivo("fu", fu)
    if fu >= 1:
        raise ValueError("fu deve ser menor que 1")
    return exigir_positivo("alvo_livre_mg_l", alvo_livre_mg_l) / fu


# ---------------------------------------------------------------- Michaelis-Menten


def vmax_um_nivel(*, dose_mg_dia: float, conc_mg_l: float, km_mg_l: float) -> float:
    """Vmax do paciente a partir de um nível em equilíbrio e Km populacional.

        R = Vmax·C/(Km + C)   →   Vmax = R·(Km + C)/C

    Referência: Sumarno 2023 (forma R = Vmax − Km·R/C; Shargel & Yu 2022);
    Km populacional 5-6 mg/L (ILAE 2008).
    Requisito: RF-PHT-07.
    """
    r = exigir_positivo("dose_mg_dia", dose_mg_dia)
    c = exigir_positivo("conc_mg_l", conc_mg_l)
    return r * (exigir_positivo("km_mg_l", km_mg_l) + c) / c


def dose_michaelis_menten(*, vmax_mg_dia: float, km_mg_l: float, conc_alvo_mg_l: float) -> float:
    """Dose diária que leva ao alvo em equilíbrio.

        R = Vmax·C_alvo/(Km + C_alvo)

    Referência: Sumarno 2023; Shargel & Yu 2022.
    Requisito: RF-PHT-08.
    """
    vmax = exigir_positivo("vmax_mg_dia", vmax_mg_dia)
    km = exigir_positivo("km_mg_l", km_mg_l)
    alvo = exigir_positivo("conc_alvo_mg_l", conc_alvo_mg_l)
    return vmax * alvo / (km + alvo)


def vmax_km_dois_niveis(*, dose1_mg_dia: float, conc1_mg_l: float, dose2_mg_dia: float,
                        conc2_mg_l: float) -> tuple[float, float]:
    """Vmax e Km individuais com dois níveis em equilíbrio em doses diferentes.

    Da forma linear R = Vmax − Km·(R/C) aplicada aos dois pares:
        Km   = (R2 − R1) / (R1/C1 − R2/C2)
        Vmax = R1 + Km·R1/C1

    Referência: Sumarno 2023 (equação de Shargel & Yu 2022; Vmax = intercepto, −Km = inclinação).
    Requisito: RF-PHT-09.

    Níveis incoerentes com a cinética saturável (Km <= 0: a dose maior não
    deu concentração mais que proporcional) → ValueError.
    """
    r1 = exigir_positivo("dose1_mg_dia", dose1_mg_dia)
    c1 = exigir_positivo("conc1_mg_l", conc1_mg_l)
    r2 = exigir_positivo("dose2_mg_dia", dose2_mg_dia)
    c2 = exigir_positivo("conc2_mg_l", conc2_mg_l)
    if r1 == r2:
        raise ValueError("os dois níveis precisam ser de doses diferentes")
    denominador = r1 / c1 - r2 / c2
    km = (r2 - r1) / denominador if denominador != 0 else 0.0
    if km <= 0:
        raise ValueError("níveis incoerentes com Michaelis-Menten (Km não positivo): a dose maior deve dar "
                         "concentração mais que proporcionalmente maior; confira equilíbrio, adesão e coleta")
    return r1 + km * r1 / c1, km


# ---------------------------------------------------------------- ataque


@dataclass
class ResultadoAtaque:
    dose_sal_mg: float
    dose_base_mg: float
    alertas: list[Alerta] = field(default_factory=list)


def dose_ataque(*, idade_anos: float, peso_kg: float, mg_kg: float) -> ResultadoAtaque:
    """Dose de ataque IV em fenitoína sódica = peso real × mg/kg escolhido pelo clínico.

        Dose (sal) = peso × mg/kg ; equivalente em base = dose × 46/50

    Alertas de atenção: mg/kg fora de 15-20 e dose acima de 1.500 mg (sem
    corte). Referência: Glauser 2016 (20 mg EF/kg, máx. 1.500 mg EF); bula
    Hipolabor (10-15, até 20-30 mg/kg); bula Hidantal injetável (S = 0,92).
    Decisão do pesquisador (2026-12-07).
    Requisito: RF-PHT-10.
    Requisito: RF-ALE-45.
    """
    faixa_etaria(idade_anos)
    peso = exigir_positivo("peso_kg", peso_kg)
    mgkg = exigir_positivo("mg_kg", mg_kg)
    dose = peso * mgkg
    alertas = []
    minimo, maximo = FAIXA_ATAQUE_MG_KG
    if not minimo <= mgkg <= maximo:
        alertas.append(Alerta("PHT_ATAQUE_MG_KG", Nivel.ATENCAO,
                              f"{br(mgkg)} mg/kg fora da faixa usual de ataque ({br(minimo)}–{br(maximo)} mg/kg, peso real).",
                              REF_GLAUSER))
    if dose > ATAQUE_MAXIMO_MG:
        alertas.append(Alerta("PHT_ATAQUE_ACIMA_MAXIMO", Nivel.ATENCAO,
                              f"Dose de ataque de {br(dose, 0)} mg acima do máximo de {br(ATAQUE_MAXIMO_MG, 0)} mg.",
                              REF_GLAUSER))
    return ResultadoAtaque(dose, dose * FRACAO_BASE_NO_SAL, alertas)


# ---------------------------------------------------------------- alertas


def alertas_nivel(*, total_mg_l: float, livre: FracaoLivre) -> list[Alerta]:
    """Nível fora da faixa: pela livre (medida ou estimada) quando houver; senão pela total.

        Livre: < 1 atenção; > 2 atenção; >= 3 crítico.
        Total (sem livre): < 10 atenção; > 20 atenção; >= 30 crítico.

    Referência: ILAE 2008; Barra 2020; bula Hidantal (ataxia ~30).
    Decisão do pesquisador (2026-12-07).
    Requisito: RF-ALE-46.
    """
    if livre.livre_mg_l is not None and livre.fonte != "padrao":
        valor, nome, (minimo, maximo), critico = (livre.livre_mg_l, "Fenitoína livre", FAIXA_LIVRE_MG_L,
                                                  LIVRE_CRITICO_MG_L)
        if livre.fonte != "medida":
            nome += " estimada"
    else:
        valor, nome, (minimo, maximo), critico = total_mg_l, "Fenitoína total", FAIXA_TOTAL_MG_L, TOTAL_CRITICO_MG_L
    if valor >= critico:
        return [Alerta("PHT_NIVEL_CRITICO", Nivel.CRITICO,
                       f"{nome} {br(valor)} µg/mL (>= {br(critico)}): risco de toxicidade (ataxia, letargia).",
                       REF_BULA_HIDANTAL)]
    if valor > maximo:
        return [Alerta("PHT_NIVEL_ACIMA", Nivel.ATENCAO,
                       f"{nome} {br(valor)} µg/mL acima da faixa ({br(minimo)}–{br(maximo)}).", REF_ILAE)]
    if valor < minimo:
        return [Alerta("PHT_NIVEL_ABAIXO", Nivel.ATENCAO,
                       f"{nome} {br(valor)} µg/mL abaixo da faixa ({br(minimo)}–{br(maximo)}).", REF_ILAE)]
    return []


def alerta_equilibrio(dias_desde_mudanca: float) -> list[Alerta]:
    """Menos de 7 dias desde a última mudança de dose: atenção (equilíbrio incerto).

    Referência: bula Hidantal (equilíbrio em 7-10 dias com 300 mg/dia); ILAE
    2008 (t½ 30-100 h, maior com níveis altos).
    Requisito: RF-ALE-47.
    """
    dias = exigir_positivo("dias_desde_mudanca", dias_desde_mudanca)
    if dias >= DIAS_EQUILIBRIO:
        return []
    return [Alerta("PHT_FORA_EQUILIBRIO", Nivel.ATENCAO,
                   f"{br(dias)} dias desde a última mudança de dose (equilíbrio em 7–10 dias ou mais com níveis "
                   "altos): Michaelis-Menten supõe equilíbrio; a dose calculada pode estar errada.",
                   REF_BULA_HIDANTAL)]


def alerta_idoso(idoso: bool) -> list[Alerta]:
    """Idoso (>= 65): informativo (Vmax ~20% menor; faixa possivelmente mais baixa).

    Referência: ILAE 2008.
    Requisito: RF-ALE-48.
    """
    if not idoso:
        return []
    return [Alerta("PHT_IDOSO", Nivel.INFORMATIVO,
                   "Idoso: Vmax em média 20% menor e faixa terapêutica possivelmente mais baixa; aumentos de dose "
                   "geram saltos maiores de concentração.", REF_ILAE)]


def alerta_vmax(vmax_mg_dia: float, peso_kg: float | None) -> list[Alerta]:
    """Vmax do paciente fora de 5-9 mg/kg/dia (população adulta): informativo.

    O Vmax é aparente (inclui F e o fator de sal do produto usado).
    Referência: ILAE 2008.
    Requisito: RF-ALE-49.
    """
    if peso_kg is None:
        return []
    por_kg = vmax_mg_dia / exigir_positivo("peso_kg", peso_kg)
    minimo, maximo = VMAX_POPULACIONAL_MG_KG_DIA
    if minimo <= por_kg <= maximo:
        return []
    return [Alerta("PHT_VMAX_ATIPICO", Nivel.INFORMATIVO,
                   f"Vmax do paciente {br(por_kg)} mg/kg/dia fora da faixa populacional ({br(minimo)}–{br(maximo)}): "
                   "confira adesão, equilíbrio, interações e o horário da coleta.", REF_ILAE)]


def alerta_alvo(alvo_livre_mg_l: float) -> list[Alerta]:
    """Alvo livre escolhido fora de 1-2 µg/mL: atenção.

    Referência: ILAE 2008; Barra 2020 (estado de mal: livre 1,5-2).
    Requisito: RF-ALE-50.
    """
    minimo, maximo = FAIXA_LIVRE_MG_L
    if minimo <= alvo_livre_mg_l <= maximo:
        return []
    return [Alerta("PHT_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                   f"Alvo livre {br(alvo_livre_mg_l)} µg/mL fora da faixa ({br(minimo)}–{br(maximo)}).", REF_ILAE)]


# ---------------------------------------------------------------- fluxo


@dataclass
class ResultadoAjuste:
    livre: FracaoLivre
    alvo_total_mg_l: float | None
    metodo: str                         # 'um_nivel', 'dois_niveis' ou 'sem_dose'
    vmax_mg_dia: tuple[float, ...]      # um nível: (Km 5, Km 6); dois níveis: (Vmax,)
    km_mg_l: tuple[float, ...]
    dose_nova_mg_dia: tuple[float, ...]
    alertas: list[Alerta] = field(default_factory=list)


def ajustar(*, idade_anos: float, dose_mg_dia: float, total_mg_l: float, dias_desde_mudanca: float,
            alvo_livre_mg_l: float, paciente_critico: bool, dialise: bool, valproato: bool,
            clcr_ml_min: float | None = None, livre_medida_mg_l: float | None = None,
            albumina_g_dl: float | None = None, bun_mg_dl: float | None = None, peso_kg: float | None = None,
            dose_anterior_mg_dia: float | None = None, total_anterior_mg_l: float | None = None) -> ResultadoAjuste:
    """Nível (ou dois níveis) em equilíbrio → fração livre, alvo total individual e nova dose.

    1. escopo (RF-PHT-01); 2. fração livre do nível atual (RF-PHT-05);
    3. alvo total = alvo livre / fu (RF-PHT-06); 4. Michaelis-Menten:
    com nível anterior em outra dose → Vmax e Km do paciente (RF-PHT-09);
    senão → Vmax com Km 5 e 6 (RF-PHT-07); nova dose (RF-PHT-08);
    5. sem fração livre válida (degrau 3) → sem dose; 6. alertas.

    A fração livre do nível atual é aplicada aos dois níveis (supõe ligação
    estável entre as coletas). Dose em mg/dia do mesmo produto e via.
    Referência: decisões do pesquisador (2026-12-07).
    Requisito: RF-PHT-11.
    """
    idoso = faixa_etaria(idade_anos)
    dose = exigir_positivo("dose_mg_dia", dose_mg_dia)
    total = exigir_positivo("total_mg_l", total_mg_l)
    alvo_livre = exigir_positivo("alvo_livre_mg_l", alvo_livre_mg_l)
    livre = fracao_livre(total_mg_l=total, idade_anos=idade_anos, paciente_critico=paciente_critico,
                         clcr_ml_min=clcr_ml_min, dialise=dialise, valproato=valproato,
                         livre_medida_mg_l=livre_medida_mg_l, albumina_g_dl=albumina_g_dl, bun_mg_dl=bun_mg_dl)
    alertas = (list(livre.alertas) + alertas_nivel(total_mg_l=total, livre=livre)
               + alerta_equilibrio(dias_desde_mudanca) + alerta_idoso(idoso) + alerta_alvo(alvo_livre))
    if (dose_anterior_mg_dia is None) != (total_anterior_mg_l is None):
        raise ValueError("para o método de dois níveis informe a dose anterior e o nível anterior")
    if livre.fu is None:
        return ResultadoAjuste(livre, None, "sem_dose", (), (), (), alertas)

    alvo_total = alvo_total_individual(alvo_livre, livre.fu)
    if dose_anterior_mg_dia is not None:
        vmax, km = vmax_km_dois_niveis(dose1_mg_dia=dose_anterior_mg_dia, conc1_mg_l=total_anterior_mg_l,
                                       dose2_mg_dia=dose, conc2_mg_l=total)
        vmaxes, kms, metodo = (vmax,), (km,), "dois_niveis"
    else:
        kms = KM_POPULACIONAL_MG_L
        vmaxes = tuple(vmax_um_nivel(dose_mg_dia=dose, conc_mg_l=total, km_mg_l=k) for k in kms)
        metodo = "um_nivel"
    novas = tuple(dose_michaelis_menten(vmax_mg_dia=v, km_mg_l=k, conc_alvo_mg_l=alvo_total)
                  for v, k in zip(vmaxes, kms))
    alertas += alerta_vmax(vmaxes[0], peso_kg)
    return ResultadoAjuste(livre, alvo_total, metodo, vmaxes, kms, novas, alertas)
