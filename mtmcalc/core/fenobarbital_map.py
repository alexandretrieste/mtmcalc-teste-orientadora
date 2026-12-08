"""Fenobarbital: estimativa bayesiana (MAP) com o prior de Stoschus et al., 2025.

Camada específica do fármaco sobre o motor genérico `map_bayesiano`:
- confere o escopo (adultos);
- calcula o peso ideal pela fórmula usada no artigo (Brower/ARDS Network);
- converte o histórico de doses (via, formulação) para a quantidade do modelo;
- monta o prior a partir da ficha validada, estima CL e V individuais;
- sugere a dose de manutenção para um vale-alvo no equilíbrio;
- devolve alertas de nível e de aplicabilidade do prior.

O prior de Stoschus 2025 foi desenvolvido em UTI neurointensiva (estado de mal
epiléptico refratário/super-refratário), só com doses IV (infusão de 5 min) e
orais/enterais. Dose IM não é coberta.

Unidades: dose em mg da formulação administrada, concentração em µg/mL (= mg/L; parâmetros com sufixo _mg_l), tempo em h.
O modelo de Stoschus 2025 é tratado como em mg de fenobarbital base (ver
`doses_para_modelo`); a dose de fenobarbital sódico é convertida por S.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .alertas import Alerta, Nivel
from .antropometria import peso_ideal_brower
from .fenobarbital import (
    FAIXAS_ALVO,
    FATOR_SAL,
    Formulacao,
    alertas_nivel,
    faixa_etaria,
)
from .formatacao import br
from .map_bayesiano import (
    Coleta,
    Dose,
    ResultadoMAP,
    estimar_map,
    prior_de_ficha,
    vale_equilibrio_mg_l,
)

REF_STOSCHUS_2025 = (
    "Stoschus M et al. Optimizing phenobarbital dosing in critically ill patients with "
    "refractory and superrefractory status epilepticus using a population pharmacokinetic "
    "model. Epilepsia. 2025;66(10):3757-3768. doi:10.1111/epi.18517"
)

# Faixa de IBW da coorte de Stoschus 2025 (Resultados: 52,4–82,4 kg). Os autores
# alertam contra extrapolar fora dela.
IBW_COORTE_MIN_KG = 52.4
IBW_COORTE_MAX_KG = 82.4

# Vias do histórico (nomes da camada clínica) -> vias do motor.
_VIAS = {"iv": "iv_infusao", "oral": "oral"}


@dataclass(frozen=True)
class DoseFenobarbital:
    """Uma administração do histórico.

    via: "iv" (infusão; informar duracao_h) ou "oral" (inclui enteral por sonda).
    formulacao: "base" ou "sodico".
    """

    tempo_h: float
    dose_mg: float
    via: str
    formulacao: str
    duracao_h: float | None = None


def doses_para_modelo(
    doses: list[DoseFenobarbital], *, aplicar_fator_sal: bool = True
) -> list[Dose]:
    """Converte o histórico para a quantidade usada pelo modelo populacional.

    quantidade_modelo = dose_mg x S, se aplicar_fator_sal; senão dose_mg.
    S: base 1,0; sódico 200/219 (Trinka 2023, Tabela 2; ver RF-FNB-02).
    A biodisponibilidade oral (F) é aplicada pelo motor com o valor do prior.

    Padrão `aplicar_fator_sal=True` (decisão do pesquisador, 2026-12-03): o
    modelo de Stoschus 2025 é tratado como em mg de fenobarbital base. O artigo
    e o Apêndice S1 não dizem a unidade; as evidências indiretas são:
    1. Na Alemanha (local do estudo, LMU Munique) a posologia do injetável é
       dada em base: "1 Ampulle enthält 219 mg Phenobarbital-Natrium (entspr.
       200 mg Phenobarbital)"; "1 Ampulle = 200 mg Phenobarbital"
       (Fachinformation Luminal Injektionslösung, DESITIN, Zul.-Nr.
       6245807.00.00, Stand 04.2023). Comprimidos também são em base.
    2. F estimado = 0,96 (Stoschus 2025, Tabela 2), próximo de 0,949 (Nelson
       1982, citado no artigo); com IV em mg de sal e oral em base, o F
       estimado seria inflado por 219/200 (~1,04).
    No Brasil o injetável é rotulado em sal (Fenocris, Cristália: 100 mg de
    fenobarbital sódico = 91,35 mg de fenobarbital) e comprimido/gotas em base;
    por isso a dose sódica precisa ser convertida. Limitação: sem confirmação
    direta dos autores. `aplicar_fator_sal=False` fica disponível para análise
    de sensibilidade.
    Requisito: RF-FNB-10.
    """
    convertidas = []
    for d in doses:
        if d.via not in _VIAS:
            raise ValueError(
                f"via '{d.via}' não coberta pelo prior de Stoschus 2025 (apenas 'iv' e 'oral')"
            )
        try:
            s = FATOR_SAL[Formulacao(d.formulacao)]
        except ValueError:
            raise ValueError(f"formulação inválida: {d.formulacao!r}") from None
        fator = s if aplicar_fator_sal else 1.0
        convertidas.append(
            Dose(d.tempo_h, d.dose_mg * fator, _VIAS[d.via], d.duracao_h)
        )
    return convertidas


def alerta_ibw_fora_da_coorte(ibw_kg: float) -> list[Alerta]:
    """Alerta se o peso ideal do paciente está fora da faixa da coorte do prior.

    Faixa: 52,4–82,4 kg (Stoschus 2025, Resultados). Fora dela a estimativa é
    extrapolação do modelo.
    Requisito: RF-ALE-05.
    """
    if IBW_COORTE_MIN_KG <= ibw_kg <= IBW_COORTE_MAX_KG:
        return []
    return [
        Alerta(
            "FNB_MAP_IBW_FORA_COORTE",
            Nivel.ATENCAO,
            f"Peso ideal {br(ibw_kg, 1)} kg fora da faixa da coorte do modelo "
            f"({br(IBW_COORTE_MIN_KG)}–{br(IBW_COORTE_MAX_KG)} kg): estimativa extrapolada.",
            REF_STOSCHUS_2025,
        )
    ]


ALERTA_APLICABILIDADE = Alerta(
    "FNB_MAP_PRIOR_UTI",
    Nivel.INFORMATIVO,
    "Prior de Stoschus 2025: adultos em UTI neurointensiva com estado de mal epiléptico "
    "refratário/super-refratário (n = 37), sem validação externa. Não usar para pacientes "
    "ambulatoriais.",
    REF_STOSCHUS_2025,
)


@dataclass
class ResultadoMAPFenobarbital:
    ibw_kg: float
    aplicar_fator_sal: bool
    map: ResultadoMAP
    alertas: list[Alerta] = field(default_factory=list)

    @property
    def cl_l_h(self) -> float:
        return self.map.cl_l_h

    @property
    def v_l(self) -> float:
        return self.map.v_l

    @property
    def meia_vida_h(self) -> float:
        return self.map.meia_vida_h

    def dose_para_vale_mg(
        self,
        *,
        vale_alvo_mg_l: float,
        intervalo_h: float,
        via: str,
        formulacao: str,
        duracao_h: float | None = None,
    ) -> float:
        """Dose de manutenção (mg da formulação) para atingir o vale-alvo no equilíbrio.

        Dose_modelo = 1 mg x vale_alvo / vale(1 mg)   (linearidade; RF-MAP-05)
        Dose_formulação = Dose_modelo / S, se aplicar_fator_sal; senão Dose_modelo.
        Requisito: RF-FNB-11.
        """
        if via not in _VIAS:
            raise ValueError(f"via '{via}' não coberta pelo prior (apenas 'iv' e 'oral')")
        if vale_alvo_mg_l <= 0:
            raise ValueError("vale_alvo_mg_l deve ser maior que zero")
        prior = self.map.prior
        vale_unitario = vale_equilibrio_mg_l(
            1.0, intervalo_h, _VIAS[via], self.cl_l_h, self.v_l,
            prior.ka_h, prior.f_oral, duracao_h,
        )
        dose_modelo = vale_alvo_mg_l / vale_unitario
        s = FATOR_SAL[Formulacao(formulacao)] if self.aplicar_fator_sal else 1.0
        return dose_modelo / s


def estimar_map_fenobarbital(
    *,
    ficha: dict,
    idade_anos: float,
    sexo: str,
    altura_cm: float,
    doses: list[DoseFenobarbital],
    coletas: list[Coleta],
    aplicar_fator_sal: bool = True,
    faixa_alvo: str = "padrao",
) -> ResultadoMAPFenobarbital:
    """Fluxo bayesiano do fenobarbital: escopo → IBW → prior → MAP → alertas.

    1. faixa_etaria (RF-FNB-01): só adultos.
    2. IBW pela fórmula de Brower/ARDS Network (RF-ANT-05), a mesma do artigo.
    3. Prior da ficha validada com IBW como covariável (RF-MAP-04).
    4. Histórico convertido (RF-FNB-10) e estimativa MAP (RF-MAP-03).
    5. Alertas: aplicabilidade do prior, IBW fora da coorte (RF-ALE-05),
       nível da última coleta (RF-ALE-02) e os do motor.

    Referência: Stoschus et al., Epilepsia 2025 (PMC12605696).
    Requisito: RF-FNB-12.
    """
    faixa_etaria(idade_anos)
    ibw = peso_ideal_brower(altura_cm, sexo)
    prior, alertas_prior = prior_de_ficha(ficha, {"peso_ideal": ibw})
    resultado = estimar_map(
        prior, doses_para_modelo(doses, aplicar_fator_sal=aplicar_fator_sal), coletas
    )
    ultima = max(coletas, key=lambda c: c.tempo_h)
    alertas = (
        [ALERTA_APLICABILIDADE]
        + alerta_ibw_fora_da_coorte(ibw)
        + alertas_nivel(ultima.conc_mg_l, FAIXAS_ALVO[faixa_alvo])
        + alertas_prior
        + resultado.alertas
    )
    return ResultadoMAPFenobarbital(ibw, aplicar_fator_sal, resultado, alertas)
