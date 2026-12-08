"""Motor bayesiano (MAP) para modelo de 2 compartimentos com eliminação linear.

Estimativa máxima a posteriori dos parâmetros individuais (CL, V1, Q, V2) a
partir de um prior populacional, do histórico completo de doses IV e das
concentrações medidas. Complementa `map_bayesiano` (1 compartimento) e reusa
as classes de entrada `Dose` e `Coleta`.

Escopo desta versão:
- 2 compartimentos (central e periférico), eliminação a partir do central.
- Vias: bólus IV e infusão IV de duração conhecida (soluções analíticas com
  superposição). Sem via oral.
- Variabilidade interindividual exponencial em CL, V1, Q e V2, sem
  correlação; ω² = 0 fixa o parâmetro no valor típico (η não estimado).
- Alometria compartimental opcional: CL proporcional a (V1i/V1tip)^a e Q a
  (V2i/V2tip)^b, com V1i e V2i individuais (forma do modelo de Colin 2019).

Este módulo não decide nada clínico: faixas-alvo, escolha do prior e alertas
ficam na camada de cada fármaco.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

from mtmcalc.core._validacao import exigir_positivo
from mtmcalc.core.alertas import Alerta, Nivel
from mtmcalc.core.map_bayesiano import REF_MAP, Coleta, Dose
from .formatacao import br

REF_EQUACOES_2CPT = (
    "Gibaldi M, Perrier D. Pharmacokinetics. 2nd ed. New York: Marcel Dekker; 1982 "
    "(cap. 2: modelo de 2 compartimentos, bólus e infusão de ordem zero; superposição)"
)

PARAMETROS = ("cl", "v1", "q", "v2")


def _exigir_nao_negativo(nome: str, valor: float) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        raise ValueError(f"{nome} deve ser um número finito")
    if valor < 0:
        raise ValueError(f"{nome} não pode ser negativo")
    return float(valor)


# ---------------------------------------------------------------------------
# RF-MAP-06/07: predição de concentração
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Macroconstantes:
    """α, β e coeficientes A, B (por mg de dose, em 1/L) do modelo de 2 compartimentos."""

    alfa_h: float
    beta_h: float
    a_l: float
    b_l: float


def macroconstantes(cl_l_h: float, v1_l: float, q_l_h: float, v2_l: float) -> Macroconstantes:
    """Macroconstantes do modelo de 2 compartimentos.

    k10 = CL/V1; k12 = Q/V1; k21 = Q/V2
    α, β = [(k10 + k12 + k21) ± √((k10 + k12 + k21)² − 4·k10·k21)] / 2
    A = (α − k21) / (V1·(α − β));  B = (k21 − β) / (V1·(α − β))

    Referência: Gibaldi & Perrier 1982, cap. 2.
    Requisito: RF-MAP-06.
    """
    cl = exigir_positivo("cl_l_h", cl_l_h)
    v1 = exigir_positivo("v1_l", v1_l)
    q = exigir_positivo("q_l_h", q_l_h)
    v2 = exigir_positivo("v2_l", v2_l)
    k10, k12, k21 = cl / v1, q / v1, q / v2
    soma = k10 + k12 + k21
    raiz = math.sqrt(soma * soma - 4 * k10 * k21)
    alfa = (soma + raiz) / 2
    beta = k10 * k21 / alfa          # = (soma − raiz)/2, numericamente estável
    return Macroconstantes(alfa, beta, (alfa - k21) / (v1 * (alfa - beta)), (k21 - beta) / (v1 * (alfa - beta)))


def concentracao_2cpt_mg_l(tempo_h: float, doses: list[Dose], cl_l_h: float, v1_l: float,
                           q_l_h: float, v2_l: float) -> float:
    """Concentração central no tempo t, por superposição das doses.

    Δt = t − t_dose (doses com Δt < 0 não contribuem).
    - Bólus IV:  C = D·[A·e^(−α·Δt) + B·e^(−β·Δt)]
    - Infusão IV (duração T, taxa R = D/T):
        Δt ≤ T:  C = R·[A/α·(1 − e^(−α·Δt)) + B/β·(1 − e^(−β·Δt))]
        Δt > T:  C = R·[A/α·(1 − e^(−α·T))·e^(−α·(Δt−T)) + B/β·(1 − e^(−β·T))·e^(−β·(Δt−T))]

    Referência: Gibaldi & Perrier 1982, cap. 2.
    Requisito: RF-MAP-07.

    Limitações: linear; só vias IV.
    """
    if not math.isfinite(tempo_h):
        raise ValueError("tempo_h deve ser finito")
    m = macroconstantes(cl_l_h, v1_l, q_l_h, v2_l)
    total = 0.0
    for d in doses:
        if d.via not in ("iv_bolus", "iv_infusao"):
            raise ValueError(f"o modelo de 2 compartimentos aceita só vias IV, não '{d.via}'")
        dt = tempo_h - d.tempo_h
        if dt < 0:
            continue
        if d.via == "iv_bolus":
            total += d.dose_mg * (m.a_l * math.exp(-m.alfa_h * dt) + m.b_l * math.exp(-m.beta_h * dt))
            continue
        taxa, t_inf = d.dose_mg / d.duracao_h, d.duracao_h
        if dt <= t_inf:
            total += taxa * (m.a_l / m.alfa_h * (1 - math.exp(-m.alfa_h * dt))
                             + m.b_l / m.beta_h * (1 - math.exp(-m.beta_h * dt)))
        else:
            total += taxa * (m.a_l / m.alfa_h * (1 - math.exp(-m.alfa_h * t_inf)) * math.exp(-m.alfa_h * (dt - t_inf))
                             + m.b_l / m.beta_h * (1 - math.exp(-m.beta_h * t_inf)) * math.exp(-m.beta_h * (dt - t_inf)))
    return total


def auc_2cpt_mg_h_l(inicio_h: float, fim_h: float, doses: list[Dose], cl_l_h: float, v1_l: float,
                    q_l_h: float, v2_l: float) -> float:
    """AUC da concentração central entre dois tempos (integração numérica adaptativa).

    AUC = ∫ C(t) dt, de inicio_h a fim_h (pontos de início e fim de cada
    infusão passados ao integrador, onde a curva muda de forma).
    Requisito: RF-MAP-08.
    """
    if not fim_h > inicio_h:
        raise ValueError("fim_h deve ser maior que inicio_h")
    quebras = sorted({t for d in doses for t in (d.tempo_h, d.tempo_h + (d.duracao_h or 0))
                      if inicio_h < t < fim_h})
    valor, _ = quad(concentracao_2cpt_mg_l, inicio_h, fim_h, args=(doses, cl_l_h, v1_l, q_l_h, v2_l),
                    points=quebras or None, limit=500, epsabs=1e-9, epsrel=1e-10)
    return valor


# ---------------------------------------------------------------------------
# RF-MAP-09/10: prior individual e função objetivo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prior2cpt:
    """Prior já ajustado às covariáveis do paciente (valores típicos; ver RF-MAP-09).

    omega2_*: variância de η (exponencial); 0 = parâmetro fixo no típico.
    expoente_cl_v1 / expoente_q_v2: alometria compartimental (0 = ausente).
    """

    cl_l_h: float
    v1_l: float
    q_l_h: float
    v2_l: float
    omega2_cl: float
    omega2_v1: float
    omega2_q: float
    omega2_v2: float
    sigma_prop: float = 0.0
    sigma_adit_mg_l: float = 0.0
    expoente_cl_v1: float = 0.0
    expoente_q_v2: float = 0.0

    def __post_init__(self):
        for nome in ("cl_l_h", "v1_l", "q_l_h", "v2_l"):
            exigir_positivo(nome, getattr(self, nome))
        for nome in ("omega2_cl", "omega2_v1", "omega2_q", "omega2_v2", "sigma_prop", "sigma_adit_mg_l",
                     "expoente_cl_v1", "expoente_q_v2"):
            _exigir_nao_negativo(nome, getattr(self, nome))
        if self.sigma_prop == 0 and self.sigma_adit_mg_l == 0:
            raise ValueError("o modelo de erro precisa de sigma_prop ou sigma_adit_mg_l > 0")
        if not self.estimados():
            raise ValueError("ao menos um ω² precisa ser > 0")

    def estimados(self) -> tuple[str, ...]:
        """Parâmetros com η estimado (ω² > 0), na ordem CL, V1, Q, V2."""
        return tuple(p for p in PARAMETROS if getattr(self, f"omega2_{p}") > 0)

    def individuais(self, etas: dict[str, float]) -> dict[str, float]:
        """Parâmetros individuais a partir dos η (ausentes = 0).

        V1i = V1tip·e^η_V1; V2i = V2tip·e^η_V2
        CLi = CLtip·(V1i/V1tip)^a·e^η_CL; Qi = Qtip·(V2i/V2tip)^b·e^η_Q
        Requisito: RF-MAP-09.
        """
        e = {p: etas.get(p, 0.0) for p in PARAMETROS}
        v1 = self.v1_l * math.exp(e["v1"])
        v2 = self.v2_l * math.exp(e["v2"])
        cl = self.cl_l_h * (v1 / self.v1_l) ** self.expoente_cl_v1 * math.exp(e["cl"])
        q = self.q_l_h * (v2 / self.v2_l) ** self.expoente_q_v2 * math.exp(e["q"])
        return {"cl": cl, "v1": v1, "q": q, "v2": v2}


def funcao_objetivo_2cpt(etas: dict[str, float], prior: Prior2cpt, doses: list[Dose],
                         coletas: list[Coleta]) -> float:
    """Função objetivo MAP (−2·log da posteriori, sem constantes).

    Var_j = σ_adit² + (σ_prop·Cpred_j)²
    OFV = Σ_j [(Cobs_j − Cpred_j)²/Var_j + ln(Var_j)] + Σ_p η_p²/ω²_p (p estimados)

    Referência: Sheiner & Beal, J Pharm Sci 1982;71(12):1344-8 (mesma forma do RF-MAP-02).
    Requisito: RF-MAP-10.
    """
    ofv = sum(etas[p] ** 2 / getattr(prior, f"omega2_{p}") for p in prior.estimados())
    par = prior.individuais(etas)
    for c in coletas:
        pred = concentracao_2cpt_mg_l(c.tempo_h, doses, par["cl"], par["v1"], par["q"], par["v2"])
        var = prior.sigma_adit_mg_l ** 2 + (prior.sigma_prop * pred) ** 2
        if var <= 0:
            return math.inf
        ofv += (c.conc_mg_l - pred) ** 2 / var + math.log(var)
    return ofv


# ---------------------------------------------------------------------------
# RF-MAP-11: estimação
# ---------------------------------------------------------------------------


@dataclass
class ResultadoMAP2cpt:
    cl_l_h: float
    v1_l: float
    q_l_h: float
    v2_l: float
    etas: dict[str, float]
    ofv: float
    convergiu: bool
    prior: Prior2cpt
    doses: list[Dose]
    coletas: list[Coleta]
    alertas: list[Alerta] = field(default_factory=list)

    def prever_mg_l(self, tempo_h: float, doses: list[Dose] | None = None) -> float:
        return concentracao_2cpt_mg_l(tempo_h, doses if doses is not None else self.doses,
                                      self.cl_l_h, self.v1_l, self.q_l_h, self.v2_l)

    def auc_mg_h_l(self, inicio_h: float, fim_h: float, doses: list[Dose] | None = None) -> float:
        return auc_2cpt_mg_h_l(inicio_h, fim_h, doses if doses is not None else self.doses,
                               self.cl_l_h, self.v1_l, self.q_l_h, self.v2_l)


def estimar_map_2cpt(prior: Prior2cpt, doses: list[Dose], coletas: list[Coleta]) -> ResultadoMAP2cpt:
    """Estima os η (ω² > 0) minimizando a função objetivo (RF-MAP-10).

    Nelder-Mead (scipy) a partir de η = 0 e de ±1·ω em cada eixo; vale o
    menor OFV. Falha de convergência volta com alerta crítico.
    Referência: Sheiner & Beal 1982.
    Requisito: RF-MAP-11.
    """
    if not doses:
        raise ValueError("o MAP exige o histórico completo de doses (lista vazia)")
    if not coletas:
        raise ValueError("o MAP exige ao menos uma concentração medida")
    if any(d.via not in ("iv_bolus", "iv_infusao") for d in doses):
        raise ValueError("o modelo de 2 compartimentos aceita só vias IV")
    primeira = min(d.tempo_h for d in doses)
    for c in coletas:
        if c.tempo_h <= primeira:
            raise ValueError(f"coleta em t={br(c.tempo_h)} h não é posterior à primeira dose (t={br(primeira)} h)")

    nomes = prior.estimados()

    def objetivo(x):
        return funcao_objetivo_2cpt(dict(zip(nomes, map(float, x))), prior, doses, coletas)

    inicios = [np.zeros(len(nomes))]
    for i, p in enumerate(nomes):
        w = math.sqrt(getattr(prior, f"omega2_{p}"))
        for sinal in (1, -1):
            x0 = np.zeros(len(nomes))
            x0[i] = sinal * w
            inicios.append(x0)
    melhor = None
    for x0 in inicios:
        res = minimize(objetivo, x0, method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000, "maxfev": 40000})
        if melhor is None or res.fun < melhor.fun:
            melhor = res

    etas = dict(zip(nomes, map(float, melhor.x)))
    convergiu = bool(melhor.success) and math.isfinite(melhor.fun)
    alertas = [] if convergiu else [Alerta(
        codigo="MAP_SEM_CONVERGENCIA", nivel=Nivel.CRITICO,
        mensagem="A estimativa bayesiana não convergiu; não usar o resultado. Conferir histórico de doses e coletas.",
        referencia=REF_MAP)]
    par = prior.individuais(etas)
    return ResultadoMAP2cpt(par["cl"], par["v1"], par["q"], par["v2"], etas, float(melhor.fun), convergiu,
                            prior, list(doses), list(coletas), alertas)
