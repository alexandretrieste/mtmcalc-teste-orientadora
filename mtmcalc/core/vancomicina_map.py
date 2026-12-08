"""Vancomicina: estimativa bayesiana (MAP) com o prior de Colin et al., 2019.

Camada específica do fármaco sobre o motor genérico `map_bayesiano_2cpt`:
- confere o escopo (adultos);
- calcula as covariáveis do modelo de Colin (idade pós-menstrual, creatinina
  padronizada para a idade, maturação, queda com a idade, creatinina);
- monta o prior a partir da ficha `validado` e estima CL, V1 e V2 individuais
  (Q2 sem variabilidade no modelo);
- calcula a AUC24 em equilíbrio (dose diária / CL individual) e a dose diária
  para o alvo, para 400 e para 600;
- devolve alertas de AUC, MIC e método da creatinina.

Vantagem sobre o clássico: não exige equilíbrio nem os dois níveis no mesmo
intervalo; aceita só o vale (Rybak 2020, Rec. 2 e 8b).

Unidades: dose em mg, concentração em µg/mL (= mg/L; parâmetros com sufixo
_mg_l), tempo em h, creatinina em mg/dL, peso em kg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alertas import Alerta, Nivel
from .map_bayesiano import Coleta, Dose
from .map_bayesiano_2cpt import Prior2cpt, ResultadoMAP2cpt, estimar_map_2cpt
from .vancomicina import FAIXA_AUC_MG_H_L, ResultadoAUC, ajustar_intermitente, alerta_mic, alertas_auc, faixa_etaria
from mtmcalc.priors import validar as _validar_ficha
from ._validacao import exigir_positivo
from .formatacao import br

REF_COLIN = ("Colin PJ, Allegaert K, Thomson AH, et al. Vancomycin pharmacokinetics throughout life: results "
             "from a pooled population analysis and evaluation of current dosing recommendations. "
             "Clin Pharmacokinet. 2019;58(6):767-780. doi:10.1007/s40262-018-0727-5")

ID_FICHA = "vancomicina_colin2019"
SEMANAS_POR_ANO = 52
# Idade gestacional a termo, 40 semanas (ESM2: GA = 40; PMA = idade + 40/52 anos).
TERMO_ANOS = 40 / 52
# Coeficientes da creatinina padronizada (ESM2, LnSCRstd; Eq. 5 impressa arredondada).
_SCRSTD = (-1.22839, 0.67190, 6.27017, -3.10940)
# Razão mínima AUC(intervalo monitorado)/AUC(equilíbrio) para considerar o clássico em
# equilíbrio: 90% (≈ 3,3 meias-vidas; decisão do pesquisador 2026-12-04).
RAZAO_EQUILIBRIO_MINIMA = 0.90
# Simétrico, para o intervalo monitorado acima do equilíbrio (ex.: após redução de dose):
# razão > 1,10 (decisão do pesquisador 2026-12-04).
RAZAO_EQUILIBRIO_MAXIMA = 1.10


def idade_pos_menstrual_anos(idade_anos: float) -> float:
    """Idade pós-menstrual (PMA) de um adulto nascido a termo.

        PMA (anos) = idade (anos) + 40/52

    Referência: Colin 2019 (covariável PMA); ESM2 (GA = 40 semanas).
    Requisito: RF-VAN-11.
    """
    return exigir_positivo("idade_anos", idade_anos) + TERMO_ANOS


def creatinina_padrao_mg_dl(pma_anos: float) -> float:
    """Creatinina sérica padronizada para a idade (SCRstd).

        SCRstd = e^(−1,22839 + log10(PMA)·0,67190 + 6,27017·e^(−3,10940·PMA)),  PMA em anos

    Referência: Colin 2019, Eq. 5 (coeficientes completos do ESM2).
    Requisito: RF-VAN-12.
    """
    pma = exigir_positivo("pma_anos", pma_anos)
    a, b, c, d = _SCRSTD
    return math.exp(a + math.log10(pma) * b + c * math.exp(d * pma))


def _parametros(dados: dict) -> dict[str, float]:
    return {p["nome"]: float(p["valor"]) for p in dados["parametros"]}


def fatores_cl_colin(pma_anos: float, creatinina_mg_dl: float, parametros: dict[str, float]) -> tuple[float, float, float]:
    """Fatores de CL do modelo de Colin: maturação, queda com a idade e creatinina.

        FMat     = PMA(sem)^γ1 / (PMA(sem)^γ1 + PMA50^γ1)                       (Eq. 11)
        FDecline = PMA(anos)^−γ2 / (PMA(anos)^−γ2 + AGE50^−γ2)                  (Eq. 12, sinal do ESM2)
        FSCR     = e^(−θSCR·(SCR − SCRstd))                                     (Eq. 13)

    Sem divisão pelo valor aos 35 anos: é a forma que reproduz o caso do resumo
    (CL 4,10 L/h), ver notas da ficha.
    Requisito: RF-VAN-13.
    """
    pma = exigir_positivo("pma_anos", pma_anos)
    scr = exigir_positivo("creatinina_mg_dl", creatinina_mg_dl)
    p = parametros
    sem = pma * SEMANAS_POR_ANO
    fmat = sem ** p["gama1"] / (sem ** p["gama1"] + p["PMA50"] ** p["gama1"])
    fdecline = pma ** -p["gama2"] / (pma ** -p["gama2"] + p["AGE50"] ** -p["gama2"])
    fscr = math.exp(-p["theta_SCR"] * (scr - creatinina_padrao_mg_dl(pma)))
    return fmat, fdecline, fscr


def prior_colin(dados: dict, *, idade_anos: float, peso_kg: float, creatinina_mg_dl: float,
                neoplasia_hematologica: bool) -> Prior2cpt:
    """Prior do paciente a partir da ficha de Colin 2019 (só com status `validado`).

        V1tip = θV1·(peso/70); V2tip = θV2·(peso/70)
        CLtip = θCL·(V1tip/θV1)^0,75·FMat·FDecline·FSCR·(1 + θSTDY10·neoplasia)
        Q2tip = θQ2·(V2tip/θV2)^0,75
        Alometria compartimental com V1 e V2 individuais (expoente 0,75; RF-MAP-09).

    Referência: Colin 2019, Eq. 6-10 e Tabela 3; ESM2 ($OMEGA, $SIGMA).
    Requisito: RF-VAN-14.
    """
    if dados.get("id") != ID_FICHA:
        raise ValueError(f"esta função usa só a ficha '{ID_FICHA}', recebida '{dados.get('id')}'")
    if not _validar_ficha(dados).utilizavel:
        raise ValueError(f"ficha '{ID_FICHA}' não está liberada para o motor bayesiano "
                         f"(status: {dados.get('status')}; é preciso 'validado' sem erros nem pendências)")
    if not isinstance(neoplasia_hematologica, bool):
        raise TypeError("neoplasia_hematologica deve ser True ou False")
    p = _parametros(dados)
    fsize = exigir_positivo("peso_kg", peso_kg) / 70
    fmat, fdecline, fscr = fatores_cl_colin(idade_pos_menstrual_anos(idade_anos), creatinina_mg_dl, p)
    v1, v2 = p["V1"] * fsize, p["V2"] * fsize
    cl = (p["CL"] * (v1 / p["V1"]) ** 0.75 * fmat * fdecline * fscr
          * (1 + p["theta_STDY10"] * neoplasia_hematologica))
    q = p["Q2"] * (v2 / p["V2"]) ** 0.75
    omega = {v["parametro"]: float(v["valor"]) for v in dados["variabilidade_interindividual"]}
    erro = dados["erro_residual"]
    return Prior2cpt(cl_l_h=cl, v1_l=v1, q_l_h=q, v2_l=v2,
                     omega2_cl=omega.get("CL", 0.0), omega2_v1=omega.get("V1", 0.0),
                     omega2_q=omega.get("Q2", 0.0), omega2_v2=omega.get("V2", 0.0),
                     sigma_prop=math.sqrt(float(erro["proporcional"]["valor"])),
                     sigma_adit_mg_l=math.sqrt(float(erro["aditivo"]["valor"])),
                     expoente_cl_v1=0.75, expoente_q_v2=0.75)


def alerta_metodo_creatinina() -> list[Alerta]:
    """Método da creatinina do modelo não informado (sempre exibido).

    Decisão do pesquisador (2026-12-04): limitação conhecida, alerta informativo,
    sem corrigir o valor.
    Requisito: RF-ALE-34.
    """
    return [Alerta("VAN_MAP_METODO_CREATININA", Nivel.INFORMATIVO,
                   "O modelo de Colin 2019 não informa o método da creatinina (Jaffé ou enzimático); "
                   "a creatinina do laboratório local é usada sem correção.", REF_COLIN)]


@dataclass
class ResultadoMAPVancomicina:
    map: ResultadoMAP2cpt
    auc24_equilibrio_mg_h_l: float
    dose_diaria_nova_mg: float
    dose_diaria_auc400_mg: float
    dose_diaria_auc600_mg: float
    alertas: list[Alerta] = field(default_factory=list)


def estimar_map_vancomicina(*, dados_ficha: dict, idade_anos: float, peso_kg: float, creatinina_mg_dl: float,
                            neoplasia_hematologica: bool, doses: list[Dose], coletas: list[Coleta],
                            dose_diaria_mg: float, auc_alvo_mg_h_l: float) -> ResultadoMAPVancomicina:
    """AUC24 bayesiana e nova dose diária.

        AUC24 (equilíbrio) = dose diária / CL individual                         (Colin 2019, Eq. 4)
        Dose diária nova   = AUC_alvo × CL individual

    `doses`: histórico completo (infusões IV com horário e duração);
    `coletas`: um ou mais níveis (o vale basta; Rybak 2020, Rec. 8b);
    `dose_diaria_mg`: esquema atual, para a AUC24 em equilíbrio.
    Requisito: RF-VAN-15.
    """
    faixa_etaria(idade_anos)
    prior = prior_colin(dados_ficha, idade_anos=idade_anos, peso_kg=peso_kg, creatinina_mg_dl=creatinina_mg_dl,
                        neoplasia_hematologica=neoplasia_hematologica)
    res = estimar_map_2cpt(prior, doses, coletas)
    dose_dia = exigir_positivo("dose_diaria_mg", dose_diaria_mg)
    alvo = exigir_positivo("auc_alvo_mg_h_l", auc_alvo_mg_h_l)
    auc = dose_dia / res.cl_l_h
    minimo, maximo = FAIXA_AUC_MG_H_L
    alertas = list(res.alertas) + alertas_auc(auc) + alerta_mic() + alerta_metodo_creatinina()
    return ResultadoMAPVancomicina(res, auc, alvo * res.cl_l_h, minimo * res.cl_l_h, maximo * res.cl_l_h, alertas)


def alerta_classico_fora_equilibrio(auc24_intervalo_mg_h_l: float, auc24_equilibrio_mg_h_l: float) -> list[Alerta]:
    """Clássico fora do equilíbrio, avaliado pelo bayesiano.

        razão = AUC24 bayesiana do intervalo monitorado / AUC24 bayesiana em equilíbrio
        razão < 0,90 → atenção (o intervalo monitorado ainda não atingiu ≈ 90% do equilíbrio,
        ≈ 3,3 meias-vidas; a AUC clássica subestima a de equilíbrio)
        razão > 1,10 → atenção (o intervalo monitorado ainda reflete uma dose maior, ex.: após
        redução; a AUC clássica superestima a de equilíbrio)

    Critérios e nível: decisões do pesquisador (2026-12-04). Motivação: a regra da 4ª dose
    (Rybak 2020, p. 839-840) falha com meia-vida longa (ex.: idoso, CL baixo).
    Requisito: RF-ALE-35.
    """
    razao = exigir_positivo("auc24_intervalo_mg_h_l", auc24_intervalo_mg_h_l) / exigir_positivo(
        "auc24_equilibrio_mg_h_l", auc24_equilibrio_mg_h_l)
    if razao > RAZAO_EQUILIBRIO_MAXIMA:
        return [Alerta("VAN_CLASSICO_ACIMA_EQUILIBRIO", Nivel.ATENCAO,
                       f"Pelo bayesiano, o intervalo monitorado está em {razao:.0%} do equilíbrio (> 110%): a AUC24 "
                       f"clássica superestima a de equilíbrio (estimada em {br(auc24_equilibrio_mg_h_l, 0)} µg·h/mL). "
                       "Não reduzir a dose só pelo resultado clássico.", REF_COLIN)]
    if razao >= RAZAO_EQUILIBRIO_MINIMA:
        return []
    return [Alerta("VAN_CLASSICO_FORA_EQUILIBRIO", Nivel.ATENCAO,
                   f"Pelo bayesiano, o intervalo monitorado está em {razao:.0%} do equilíbrio (< 90%): a AUC24 "
                   f"clássica subestima a de equilíbrio (estimada em {br(auc24_equilibrio_mg_h_l, 0)} µg·h/mL). "
                   "Não aumentar a dose só pelo resultado clássico.", REF_COLIN)]


@dataclass
class ComparacaoVancomicina:
    """Clássico (Pai 2014, dois níveis) e bayesiano (Colin 2019) para o mesmo paciente."""

    classico: ResultadoAUC
    bayesiano: ResultadoMAPVancomicina
    numero_dose_monitorada: int
    auc24_bayes_intervalo_monitorado_mg_h_l: float
    diferenca_auc_equilibrio_pct: float
    diferenca_auc_intervalo_pct: float
    alertas: list[Alerta] = field(default_factory=list)


def comparar_classico_bayesiano(*, dados_ficha: dict, idade_anos: float, peso_kg: float, creatinina_mg_dl: float,
                                neoplasia_hematologica: bool, doses: list[Dose], pico: Coleta, vale: Coleta,
                                intervalo_h: float, auc_alvo_mg_h_l: float, nefrotoxico_concomitante: bool,
                                funcao_renal_instavel: bool, altura_cm: float | None = None,
                                creatinina_basal_mg_dl: float | None = None) -> ComparacaoVancomicina:
    """Clássico e bayesiano lado a lado, com os mesmos dois níveis e o mesmo histórico.

    - Dose monitorada = a última dose iniciada até o horário do pico; os tempos do
      clássico são contados do início dela (o vale pode ser do intervalo anterior,
      tempo negativo, como em RF-VAN-02).
    - Clássico: AUC24 do intervalo monitorado (Pai 2014, Eq. 4); só equivale à de
      equilíbrio se o intervalo estiver em equilíbrio (Rybak 2020, p. 839-840).
    - Bayesiano: AUC24 em equilíbrio = dose diária/CL individual; e AUC24 do
      intervalo monitorado = ∫ C dt nesse intervalo × 24/τ, comparável ao clássico.
    - Diferença (%) = (bayesiano − clássico)/clássico × 100. Só exibida, sem
      escolher um método (Objetivo 4 da dissertação).
    - Alerta se o intervalo monitorado estiver abaixo de 90% ou acima de 110% do equilíbrio (RF-ALE-35).
    Requisito: RF-VAN-16.
    """
    if not doses:
        raise ValueError("informe o histórico de doses")
    tau = exigir_positivo("intervalo_h", intervalo_h)
    ordenadas = sorted(doses, key=lambda d: d.tempo_h)
    anteriores = [i for i, d in enumerate(ordenadas) if d.tempo_h <= pico.tempo_h]
    if not anteriores:
        raise ValueError("o pico precisa ser coletado depois de uma dose do histórico")
    indice = anteriores[-1]
    monitorada = ordenadas[indice]
    if monitorada.via != "iv_infusao" or not monitorada.duracao_h:
        raise ValueError("a dose monitorada precisa ser uma infusão IV com duração")
    inicio = monitorada.tempo_h
    classico = ajustar_intermitente(
        idade_anos=idade_anos, dose_mg=monitorada.dose_mg, intervalo_h=tau, tempo_infusao_h=monitorada.duracao_h,
        pico_mg_l=pico.conc_mg_l, tempo_pico_h=pico.tempo_h - inicio, vale_mg_l=vale.conc_mg_l,
        tempo_vale_h=vale.tempo_h - inicio, numero_dose_monitorada=indice + 1, auc_alvo_mg_h_l=auc_alvo_mg_h_l,
        nefrotoxico_concomitante=nefrotoxico_concomitante, funcao_renal_instavel=funcao_renal_instavel,
        peso_kg=peso_kg, altura_cm=altura_cm, creatinina_basal_mg_dl=creatinina_basal_mg_dl,
        creatinina_atual_mg_dl=creatinina_mg_dl)
    bayes = estimar_map_vancomicina(
        dados_ficha=dados_ficha, idade_anos=idade_anos, peso_kg=peso_kg, creatinina_mg_dl=creatinina_mg_dl,
        neoplasia_hematologica=neoplasia_hematologica, doses=ordenadas, coletas=[vale, pico],
        dose_diaria_mg=classico.dose_diaria_atual_mg, auc_alvo_mg_h_l=auc_alvo_mg_h_l)
    auc_intervalo = bayes.map.auc_mg_h_l(inicio, inicio + tau) * 24 / tau
    c = classico.auc24_mg_h_l
    return ComparacaoVancomicina(classico, bayes, indice + 1, auc_intervalo,
                                 (bayes.auc24_equilibrio_mg_h_l - c) / c * 100, (auc_intervalo - c) / c * 100,
                                 alerta_classico_fora_equilibrio(auc_intervalo, bayes.auc24_equilibrio_mg_h_l))
