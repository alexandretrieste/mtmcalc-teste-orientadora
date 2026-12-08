"""Carbamazepina: motor clássico (ajuste proporcional pelo nível de vale).

Escopo: adultos (>= 18 anos). Só o ajuste da dose diária a partir de um nível
de vale em estado de equilíbrio, depois da autoindução. Não há dose de ataque
nem estimativa a priori: a carbamazepina é titulada (PCDT 2013: 200 mg/dia
por semana em adultos). A troca de formulação não é coberta, porque exigiria
valores de F que dependem da formulação (ILAE 2008).

Unidades: dose diária em mg, concentração em µg/mL (= mg/L; parâmetros com sufixo _mg_l), tempo em dias.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .formatacao import br, nome_exibicao

IDADE_MINIMA_ANOS = 18
IDADE_IDOSO_ANOS = 65   # decisão do pesquisador (2026-12-03); o ILAE 2008 não define o corte

REF_ILAE = ("Patsalos PN et al. Antiepileptic drugs—best practice guidelines for therapeutic drug "
            "monitoring: a position paper by the subcommission on therapeutic drug monitoring, ILAE "
            "Commission on Therapeutic Strategies. Epilepsia. 2008;49(7):1239-1276. "
            "doi:10.1111/j.1528-1167.2008.01561.x")
REF_PCDT = "Brasil. Ministério da Saúde. PCDT Epilepsia. Portaria SAS/MS nº 1.319, de 25/11/2013"
REF_YIN = ("Yin et al. Applying physiologically based pharmacokinetic modeling to carbamazepine. "
           "2024 (PMC11206836), conforme fichamento da planilha-mestra do projeto")

# Faixa-alvo (ILAE 2008, Tabela 1 e p. 1246; PCDT 2013, item 9). Sem limiar crítico na fonte.
FAIXA_ALVO_MG_L = (4.0, 12.0)

# Autoindução: no início, o equilíbrio "may be up to 5 weeks" (ILAE 2008, Tabela 1, nota b).
# < 21 dias recusa; 21 a < 35 dias alerta (decisão do pesquisador, 2026-12-03).
AUTOINDUCAO_MINIMO_DIAS = 21
AUTOINDUCAO_COMPLETA_DIAS = 35

# Meia-vida em uso contínuo (ILAE 2008, p. 1245): adultos 8–20 h; idosos 30–50 h.
MEIA_VIDA_MAX_ADULTO_H = 20.0
MEIA_VIDA_MAX_IDOSO_H = 50.0


def faixa_etaria(idade_anos: float) -> bool:
    """Confere a idade (só adultos, >= 18 anos) e diz se o paciente é idoso (>= 65).

    Decisões do pesquisador (2026-12-03).
    Requisito: RF-CBZ-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de carbamazepina cobre apenas adultos (>= 18 anos)")
    return idade_anos >= IDADE_IDOSO_ANOS


def dias_para_equilibrio(idoso: bool) -> int:
    """Dias até o equilíbrio depois de uma mudança de dose (tratamento já induzido).

    5 x meia-vida máxima, arredondado para cima:
      adultos 5 x 20 h = 100 h -> 5 dias;  idosos 5 x 50 h = 250 h -> 11 dias.
    Meias-vidas: ILAE 2008, p. 1245. Critério de 5 t½ máximas: decisão do
    pesquisador (2026-12-03), igual ao fenobarbital.
    Requisito: RF-CBZ-02.
    """
    meia_vida = MEIA_VIDA_MAX_IDOSO_H if idoso else MEIA_VIDA_MAX_ADULTO_H
    return -(-int(5 * meia_vida) // 24)


def dose_proporcional_mg_dia(dose_atual_mg_dia: float, conc_medida_mg_l: float, conc_alvo_mg_l: float) -> float:
    """Nova dose diária pelo ajuste proporcional.

    Dose_nova = Dose_atual x C_alvo / C_medida

    Referência: modelo linear em estado de equilíbrio pós-autoindução
    (planilha-mestra; ILAE 2008). Mesma formulação e mesmo fracionamento.
    Requisito: RF-CBZ-03.

    Limitação: a carbamazepina não é perfeitamente linear (autoindução
    dependente de dose e F menor em doses altas, Yin 2024): ao aumentar a dose,
    o nível tende a subir menos que o proporcional (alerta RF-ALE-14).
    """
    dose = exigir_positivo("dose_atual_mg_dia", dose_atual_mg_dia)
    medida = exigir_positivo("conc_medida_mg_l", conc_medida_mg_l)
    return dose * exigir_positivo("conc_alvo_mg_l", conc_alvo_mg_l) / medida


# ---------------------------------------------------------------- alertas


def alertas_nivel(conc_mg_l: float) -> list[Alerta]:
    """Nível fora da faixa 4–12 mg/L: atenção (abaixo ou acima).

    Referência: ILAE 2008 (Tabela 1); PCDT 2013. Sem limiar crítico na fonte.
    Requisito: RF-ALE-10.
    """
    minimo, maximo = FAIXA_ALVO_MG_L
    if conc_mg_l > maximo:
        return [Alerta("CBZ_ACIMA", Nivel.ATENCAO,
                       f"Nível {br(conc_mg_l)} µg/mL acima da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    if conc_mg_l < minimo:
        return [Alerta("CBZ_ABAIXO", Nivel.ATENCAO,
                       f"Nível {br(conc_mg_l)} µg/mL abaixo da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    return []


def conferir_autoinducao(dias_desde_inicio: float) -> list[Alerta]:
    """Tempo de tratamento em relação à autoindução.

    < 21 dias: o cálculo é recusado (ForaDoEscopo): o nível superestima o de
    equilíbrio e a dose calculada ficaria subterapêutica (ILAE 2008, p. 1244).
    21 a < 35 dias: alerta de atenção (equilíbrio pode levar até 5 semanas,
    ILAE 2008, Tabela 1, nota b). >= 35 dias: sem alerta.
    Limiares: decisão do pesquisador (2026-12-03).
    Requisito: RF-ALE-11.
    """
    if isinstance(dias_desde_inicio, bool) or not isinstance(dias_desde_inicio, (int, float)):
        raise TypeError("dias_desde_inicio deve ser numérico")
    if dias_desde_inicio != dias_desde_inicio or dias_desde_inicio < 0:
        raise ValueError("dias_desde_inicio deve ser >= 0")
    if dias_desde_inicio < AUTOINDUCAO_MINIMO_DIAS:
        raise ForaDoEscopo(
            f"{br(dias_desde_inicio)} dias de tratamento: a autoindução ainda não terminou; "
            f"o ajuste pelo nível exige >= {AUTOINDUCAO_MINIMO_DIAS} dias")
    if dias_desde_inicio < AUTOINDUCAO_COMPLETA_DIAS:
        return [Alerta("CBZ_AUTOINDUCAO_INCOMPLETA", Nivel.ATENCAO,
                       f"{br(dias_desde_inicio)} dias de tratamento: a autoindução pode levar até "
                       f"{AUTOINDUCAO_COMPLETA_DIAS} dias (5 semanas); o nível pode ainda cair.", REF_ILAE)]
    return []


def alerta_equilibrio(dias_desde_mudanca: float, idoso: bool) -> list[Alerta]:
    """Alerta crítico se o nível foi coletado antes do equilíbrio após mudança de dose.

    Critério: RF-CBZ-02 (adultos 5 dias; idosos 11 dias).
    Requisito: RF-ALE-12.
    """
    if dias_desde_mudanca < 0:
        raise ValueError("dias_desde_mudanca não pode ser negativo")
    dias = dias_para_equilibrio(idoso)
    if dias_desde_mudanca >= dias:
        return []
    return [Alerta("CBZ_FORA_EQUILIBRIO", Nivel.CRITICO,
                   f"Nível coletado {br(dias_desde_mudanca)} dias após a última mudança de dose; o equilíbrio "
                   f"exige {dias} dias{' (idoso)' if idoso else ''}. O ajuste proporcional não é confiável.",
                   REF_ILAE)]


def alerta_coleta_vale(coleta_no_vale: bool) -> list[Alerta]:
    """Alerta se a coleta não foi no vale (antes da dose da manhã).

    Referência: ILAE 2008, p. 1246 ("samples ... should be drawn before the morning dose").
    Requisito: RF-ALE-13.
    """
    if not isinstance(coleta_no_vale, bool):
        raise TypeError("coleta_no_vale deve ser True ou False")
    if coleta_no_vale:
        return []
    return [Alerta("CBZ_COLETA_FORA_VALE", Nivel.ATENCAO,
                   "Coleta fora do vale: a meia-vida é curta e o nível depende do horário; "
                   "o ajuste proporcional tende a subestimar a dose.", REF_ILAE)]


def alerta_nao_linearidade(dose_atual_mg_dia: float, dose_nova_mg_dia: float) -> list[Alerta]:
    """Ao aumentar a dose, o nível tende a subir menos que o proporcional.

    Referência: Yin 2024 (autoindução dependente de dose; F cai de 95% para
    81% entre 50 e 800 mg). Decisão do pesquisador (2026-12-03).
    Requisito: RF-ALE-14.
    """
    if dose_nova_mg_dia <= dose_atual_mg_dia:
        return []
    return [Alerta("CBZ_NAO_LINEAR", Nivel.ATENCAO,
                   "Aumento de dose: o nível pode subir menos que o proporcional (autoindução dependente "
                   "de dose); repetir o nível após o novo equilíbrio.", REF_YIN)]


# Comedicações com efeito descrito no ILAE 2008 (p. 1245-1246).
INDUTORES = {
    "fenitoina": "aumenta o clearance da carbamazepina em até 2 vezes",
    "fenobarbital": "aumenta o clearance da carbamazepina em até 2 vezes",
    "primidona": "aumenta o clearance da carbamazepina em até 2 vezes",
    "felbamato": "pode reduzir o nível da carbamazepina em 13–30%",
    "oxcarbazepina": "pode reduzir o nível da carbamazepina em 13–30%",
}
INIBIDORES = {nome: "inibidor do CYP3A4: pode aumentar de forma importante o nível da carbamazepina"
              for nome in ("estiripentol", "eritromicina", "diltiazem", "verapamil", "isoniazida",
                           "fluoxetina", "danazol", "cimetidina", "metronidazol", "propoxifeno")}
OUTRAS = {
    "valproato": "aumenta o epóxido de carbamazepina em cerca de 50% (inibe a epóxido hidrolase): "
                 "toxicidade possível com nível de carbamazepina na faixa",
    "lamotrigina": "interação farmacodinâmica: pode ser necessário nível de carbamazepina mais baixo",
}
COMEDICACOES = {**INDUTORES, **INIBIDORES, **OUTRAS}


def alertas_comedicacao(comedicacoes: set[str]) -> list[Alerta]:
    """Alerta de atenção para cada comedicação com interação descrita no ILAE 2008.

    Nomes fora da lista geram ValueError, para que a interface use só os nomes
    conhecidos (um nome digitado errado não pode passar sem alerta).
    Requisito: RF-ALE-15.
    """
    desconhecidas = set(comedicacoes) - COMEDICACOES.keys()
    if desconhecidas:
        raise ValueError(f"comedicação não reconhecida: {sorted(desconhecidas)}")
    return [Alerta(f"CBZ_INTERACAO_{nome.upper()}", Nivel.ATENCAO, f"{nome_exibicao(nome)}: {COMEDICACOES[nome]}.",
                   REF_ILAE)
            for nome in sorted(comedicacoes)]


ALERTA_EPOXIDO = Alerta(
    "CBZ_EPOXIDO", Nivel.INFORMATIVO,
    "O metabólito ativo (carbamazepina-10,11-epóxido) contribui para efeitos e toxicidade e não é medido "
    "no nível total; limite superior de referência ~8 µg/mL.", REF_ILAE)


# ---------------------------------------------------------------- fluxo


@dataclass
class ResultadoAjuste:
    dose_mg_dia: float
    idoso: bool
    alertas: list[Alerta] = field(default_factory=list)


def ajustar_por_nivel(*, idade_anos: float, dose_atual_mg_dia: float, conc_medida_mg_l: float,
                      conc_alvo_mg_l: float, dias_desde_inicio: float, dias_desde_mudanca: float,
                      coleta_no_vale: bool, comedicacoes: set[str] = frozenset()) -> ResultadoAjuste:
    """Ajuste da dose diária pelo nível de vale, com alertas.

    Ordem: escopo → autoindução (recusa < 21 dias) → dose proporcional → alertas
    de nível, autoindução, equilíbrio, coleta, não linearidade, comedicação,
    alvo e epóxido.
    Requisito: RF-CBZ-04.
    """
    idoso = faixa_etaria(idade_anos)
    alertas_inducao = conferir_autoinducao(dias_desde_inicio)
    dose = dose_proporcional_mg_dia(dose_atual_mg_dia, conc_medida_mg_l, conc_alvo_mg_l)
    alertas = (alertas_nivel(conc_medida_mg_l) + alertas_inducao
               + alerta_equilibrio(dias_desde_mudanca, idoso)
               + alerta_coleta_vale(coleta_no_vale)
               + alerta_nao_linearidade(dose_atual_mg_dia, dose)
               + alertas_comedicacao(set(comedicacoes))
               + _alerta_alvo(conc_alvo_mg_l) + [ALERTA_EPOXIDO])
    return ResultadoAjuste(dose, idoso, alertas)


def _alerta_alvo(conc_alvo_mg_l: float) -> list[Alerta]:
    minimo, maximo = FAIXA_ALVO_MG_L
    if minimo <= conc_alvo_mg_l <= maximo:
        return []
    return [Alerta("CBZ_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                   f"Concentração-alvo {br(conc_alvo_mg_l)} µg/mL fora da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).",
                   REF_ILAE)]
