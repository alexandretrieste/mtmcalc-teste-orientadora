"""Fenobarbital: motor clássico (modelo linear de 1 compartimento, 1ª ordem).

Escopo: adultos (>= 18 anos). Motor clássico: dose de ataque e ajuste da
manutenção a partir de um nível sérico. A dose de manutenção inicial sem nível (a priori) é feita
pelo motor bayesiano.

Unidades: dose em mg da formulação administrada (do sal, se sódico),
concentração em µg/mL (= mg/L; parâmetros com sufixo _mg_l), tempo em h, peso em kg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .formatacao import br

IDADE_MINIMA_ANOS = 18

REF_TRINKA = ("Trinka E. Phenobarbital in Status epilepticus – Rediscovery of an effective drug. "
              "Epilepsy Behav. 2023;141:109104. doi:10.1016/j.yebeh.2023.109104")
REF_NELSON = ("Nelson E et al. Phenobarbital pharmacokinetics and bioavailability in adults. "
              "J Clin Pharmacol. 1982;22(2-3):141-148. PMID 7068937")
REF_METHANEETHORN = ("Methaneethorn J, Leelakanok N. Pharmacokinetic variability of phenobarbital: "
                     "a systematic review of population pharmacokinetic analysis. "
                     "Eur J Clin Pharmacol. 2021;77(3):291-309. PMID 33078242")
REF_STOSCHUS = "Stoschus et al., 2025 (PMC12605696)"
REF_ILAE = "Patsalos PN et al. ILAE Best Practice Guidelines for TDM of AEDs, 2008"


class FaixaEtaria(str, Enum):
    ADULTO = "adulto"        # >= 18 anos (única faixa no escopo atual)


class Via(str, Enum):
    IV = "iv"
    IM = "im"
    ORAL = "oral"


class Formulacao(str, Enum):
    BASE = "base"
    SODICO = "sodico"


@dataclass(frozen=True)
class ParametrosPopulacao:
    """Parâmetros por faixa etária (decisões do pesquisador, 2026-12-02)."""

    vd_padrao_l_kg: float
    vd_min_l_kg: float
    vd_max_l_kg: float
    meia_vida_max_h: float     # usada no critério de estado de equilíbrio
    fonte_vd: str
    fonte_meia_vida: str

    @property
    def dias_para_equilibrio(self) -> int:
        """5 meias-vidas (limite superior da faixa), arredondado para cima."""
        return math.ceil(5 * self.meia_vida_max_h / 24)


PARAMETROS: dict[FaixaEtaria, ParametrosPopulacao] = {
    FaixaEtaria.ADULTO: ParametrosPopulacao(
        0.60, 0.54, 0.73, 150,
        f"Padrão 0,60 L/kg: {REF_NELSON}. Faixa 0,54–0,73 L/kg: {REF_TRINKA} (seção 2)",
        f"50–150 h: {REF_TRINKA} (seção 2); média 139 h: {REF_NELSON}"),
}

# Fator de sal: frasco de 219 mg/mL de fenobarbital sódico = 200 mg de fenobarbital (Trinka 2023, Tabela 2).
FATOR_SAL = {Formulacao.BASE: 1.0, Formulacao.SODICO: 200 / 219}

# Biodisponibilidade por via.
BIODISPONIBILIDADE = {
    Via.IV: 1.0,      # Trinka 2023, Tabela 1: 100%
    Via.IM: 1.0,      # Trinka 2023, Tabela 1: 101 ± 11%
    Via.ORAL: 0.949,  # Nelson 1982: 94,9% (comprimidos)
}

# Faixas-alvo em mg/L (planilha-mestra; ILAE 2008; Stoschus 2025 para SRSE).
FAIXAS_ALVO = {"padrao": (15.0, 40.0), "srse": (18.0, 40.0)}
LIMIAR_TOXICO_MG_L = 70.0  # Trinka 2023: acima de 70 mcg/mL, sedação grave quase sempre


def faixa_etaria(idade_anos: float) -> FaixaEtaria:
    """Confere a idade e recusa populações fora do escopo.

    Escopo atual: somente adultos (>= 18 anos), por decisão do pesquisador.
    Pediatria, neonatos e prematuros estão fora do escopo.

    Requisito: RF-FNB-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de fenobarbital cobre apenas adultos (>= 18 anos)")
    return FaixaEtaria.ADULTO


def volume_distribuicao_l_kg(faixa: FaixaEtaria, vd_informado_l_kg: float | None = None) -> float:
    """Vd da faixa etária: o padrão, ou o valor informado se estiver na faixa permitida.

    Requisito: RF-FNB-09.
    """
    p = PARAMETROS[FaixaEtaria(faixa)]
    if vd_informado_l_kg is None:
        return p.vd_padrao_l_kg
    vd = exigir_positivo("vd_informado_l_kg", vd_informado_l_kg)
    if not p.vd_min_l_kg <= vd <= p.vd_max_l_kg:
        raise ForaDoEscopo(
            f"Vd {br(vd)} L/kg fora da faixa permitida para {faixa.value}: "
            f"{br(p.vd_min_l_kg)}–{br(p.vd_max_l_kg)} L/kg")
    return vd


def fator_fs(via: str, formulacao: str) -> float:
    """Produto F x S: fração da dose administrada que chega à circulação como fenobarbital.

    F por via (IV 1,0 e IM 1,0: Trinka 2023; oral 0,949: Nelson 1982).
    S por formulação (base 1,0; sódico 200/219 = 0,913: Trinka 2023, Tabela 2).

    Requisito: RF-FNB-02.
    """
    try:
        return BIODISPONIBILIDADE[Via(via)] * FATOR_SAL[Formulacao(formulacao)]
    except ValueError:
        raise ValueError(f"via ({via!r}) ou formulação ({formulacao!r}) inválida") from None


def dose_ataque_mg(peso_kg: float, vd_l_kg: float, conc_alvo_mg_l: float,
                   fs: float, conc_atual_mg_l: float = 0.0) -> float:
    """Dose de ataque (mg da formulação).

    DA = Vd x peso x (C_alvo - C_atual) / (F x S)

    Com C_atual > 0, calcula a dose de ataque complementar.
    Referência: modelo de 1 compartimento; Vd conforme RF-FNB-01.
    Requisito: RF-FNB-03.
    """
    peso = exigir_positivo("peso_kg", peso_kg)
    vd = exigir_positivo("vd_l_kg", vd_l_kg)
    alvo = exigir_positivo("conc_alvo_mg_l", conc_alvo_mg_l)
    fs = exigir_positivo("fs", fs)
    if conc_atual_mg_l < 0:
        raise ValueError("conc_atual_mg_l não pode ser negativa")
    if conc_atual_mg_l >= alvo:
        raise ValueError("concentração atual já atinge o alvo: dose de ataque não se aplica")
    return vd * peso * (alvo - conc_atual_mg_l) / fs


def clearance_individual_l_h(dose_mg: float, intervalo_h: float, conc_ss_mg_l: float, fs: float) -> float:
    """Clearance individual a partir de um nível em estado de equilíbrio.

    CL = F x S x Dose / tau / Css

    Limitação: assume estado de equilíbrio e usa o nível medido como
    concentração média do intervalo. Isso é aceitável porque a meia-vida
    (dezenas a centenas de horas) é muito maior que o intervalo de dose.
    Requisito: RF-FNB-04.
    """
    dose = exigir_positivo("dose_mg", dose_mg)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    css = exigir_positivo("conc_ss_mg_l", conc_ss_mg_l)
    return exigir_positivo("fs", fs) * dose / tau / css


def dose_manutencao_mg(cl_l_h: float, conc_alvo_mg_l: float, intervalo_h: float, fs: float) -> float:
    """Dose de manutenção (mg da formulação, por administração) para atingir o alvo.

    Dose = CL x C_alvo x tau / (F x S)

    Equivale ao ajuste proporcional (Dose_nova = Dose_atual x C_alvo / C_medida)
    quando via, formulação e intervalo não mudam, e também cobre a troca de via
    ou de formulação.
    Requisito: RF-FNB-05.
    """
    cl = exigir_positivo("cl_l_h", cl_l_h)
    alvo = exigir_positivo("conc_alvo_mg_l", conc_alvo_mg_l)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    return cl * alvo * tau / exigir_positivo("fs", fs)


def meia_vida_h(cl_l_h: float, volume_l: float) -> float:
    """Meia-vida individual estimada: t½ = ln2 x V / CL.

    V = Vd populacional x peso, por isso é uma estimativa.
    Requisito: RF-FNB-06.
    """
    return math.log(2) * exigir_positivo("volume_l", volume_l) / exigir_positivo("cl_l_h", cl_l_h)


def alertas_nivel(conc_mg_l: float, faixa_alvo_mg_l: tuple[float, float]) -> list[Alerta]:
    """Compara o nível com a faixa-alvo e o limiar tóxico.

    Requisito: RF-ALE-02.
    """
    minimo, maximo = faixa_alvo_mg_l
    if conc_mg_l > LIMIAR_TOXICO_MG_L:
        return [Alerta("FNB_TOXICO", Nivel.CRITICO,
                       f"Nível {br(conc_mg_l)} µg/mL acima de {br(LIMIAR_TOXICO_MG_L)} µg/mL: sedação grave quase sempre.",
                       REF_TRINKA)]
    if conc_mg_l > maximo:
        return [Alerta("FNB_ACIMA", Nivel.ATENCAO,
                       f"Nível {br(conc_mg_l)} µg/mL acima da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    if conc_mg_l < minimo:
        return [Alerta("FNB_ABAIXO", Nivel.ATENCAO,
                       f"Nível {br(conc_mg_l)} µg/mL abaixo da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    return []


def alerta_equilibrio(faixa: FaixaEtaria, dias_desde_mudanca: float) -> list[Alerta]:
    """Alerta se o nível foi coletado antes do estado de equilíbrio da faixa etária.

    Critério: 5 meias-vidas, usando o limite superior da faixa de meia-vida
    (decisão do pesquisador). O cálculo segue, mas a estimativa de CL tende a
    ficar alta e a dose sugerida, alta demais.
    Requisito: RF-ALE-03.
    """
    if dias_desde_mudanca < 0:
        raise ValueError("dias_desde_mudanca não pode ser negativo")
    p = PARAMETROS[FaixaEtaria(faixa)]
    if dias_desde_mudanca >= p.dias_para_equilibrio:
        return []
    return [Alerta("FNB_FORA_EQUILIBRIO", Nivel.CRITICO,
                   f"Nível coletado com {br(dias_desde_mudanca)} dias desde o início ou a última mudança de dose; "
                   f"o estado de equilíbrio ({faixa.value}) exige {br(p.dias_para_equilibrio)} dias. "
                   "O nível ainda deve subir: o ajuste proporcional superestima a dose necessária.",
                   p.fonte_meia_vida)]


COMEDICACOES_RELEVANTES = {
    "valproato": "O valproato reduz o clearance do fenobarbital e eleva seus níveis.",
    "fenitoina": "A fenitoína altera o clearance do fenobarbital.",
}


def alertas_comedicacao(comedicacoes: set[str]) -> list[Alerta]:
    """Alerta de interação com comedicações que alteram o clearance do fenobarbital.

    Requisito: RF-ALE-04.
    """
    return [Alerta(f"FNB_INTERACAO_{nome.upper()}", Nivel.ATENCAO,
                   f"{COMEDICACOES_RELEVANTES[nome]} Reavaliar o nível após início, suspensão ou mudança de dose.",
                   REF_METHANEETHORN)
            for nome in sorted(comedicacoes) if nome in COMEDICACOES_RELEVANTES]


@dataclass
class ResultadoAtaque:
    dose_mg: float
    dose_mg_kg: float
    vd_l_kg: float
    faixa: FaixaEtaria
    alertas: list[Alerta] = field(default_factory=list)


def calcular_ataque(*, idade_anos: float, peso_kg: float,
                    conc_alvo_mg_l: float, via: str, formulacao: str,
                    conc_atual_mg_l: float = 0.0, vd_informado_l_kg: float | None = None,
                    faixa_alvo: str = "padrao") -> ResultadoAtaque:
    """Dose de ataque completa: faixa etária → Vd → F x S → dose.

    Requisito: RF-FNB-07.
    """
    faixa = faixa_etaria(idade_anos)
    vd = volume_distribuicao_l_kg(faixa, vd_informado_l_kg)
    dose = dose_ataque_mg(peso_kg, vd, conc_alvo_mg_l, fator_fs(via, formulacao), conc_atual_mg_l)
    return ResultadoAtaque(dose, dose / peso_kg, vd, faixa,
                           _alerta_alvo(conc_alvo_mg_l, FAIXAS_ALVO[faixa_alvo]))


@dataclass
class ResultadoAjuste:
    cl_l_h: float
    meia_vida_h: float
    dose_mg: float
    faixa: FaixaEtaria
    alertas: list[Alerta] = field(default_factory=list)


def ajustar_por_nivel(*, idade_anos: float, peso_kg: float,
                      dose_atual_mg: float, intervalo_atual_h: float, via_atual: str, formulacao_atual: str,
                      conc_medida_mg_l: float, dias_desde_mudanca: float, conc_alvo_mg_l: float,
                      via_nova: str | None = None, formulacao_nova: str | None = None,
                      intervalo_novo_h: float | None = None, vd_informado_l_kg: float | None = None,
                      faixa_alvo: str = "padrao", comedicacoes: set[str] = frozenset()) -> ResultadoAjuste:
    """Ajuste da manutenção a partir de um nível: CL individual → nova dose, com alertas.

    Via, formulação e intervalo novos são opcionais; se omitidos, mantêm os atuais.
    Requisito: RF-FNB-08.
    """
    faixa = faixa_etaria(idade_anos)
    peso = exigir_positivo("peso_kg", peso_kg)
    vd = volume_distribuicao_l_kg(faixa, vd_informado_l_kg)
    cl = clearance_individual_l_h(dose_atual_mg, intervalo_atual_h, conc_medida_mg_l,
                                  fator_fs(via_atual, formulacao_atual))
    fs_novo = fator_fs(via_nova or via_atual, formulacao_nova or formulacao_atual)
    dose = dose_manutencao_mg(cl, conc_alvo_mg_l, intervalo_novo_h or intervalo_atual_h, fs_novo)
    faixa_mg_l = FAIXAS_ALVO[faixa_alvo]
    alertas = (alertas_nivel(conc_medida_mg_l, faixa_mg_l)
               + alerta_equilibrio(faixa, dias_desde_mudanca)
               + alertas_comedicacao(set(comedicacoes))
               + _alerta_alvo(conc_alvo_mg_l, faixa_mg_l))
    return ResultadoAjuste(cl, meia_vida_h(cl, vd * peso), dose, faixa, alertas)


def _alerta_alvo(conc_alvo_mg_l: float, faixa_mg_l: tuple[float, float]) -> list[Alerta]:
    minimo, maximo = faixa_mg_l
    if minimo <= conc_alvo_mg_l <= maximo:
        return []
    return [Alerta("FNB_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                   f"Concentração-alvo {br(conc_alvo_mg_l)} µg/mL fora da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).",
                   REF_ILAE)]
