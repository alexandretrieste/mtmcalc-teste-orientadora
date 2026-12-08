"""Motor bayesiano (MAP) para modelo de 1 compartimento com eliminação linear.

Estimativa máxima a posteriori (MAP) dos parâmetros individuais (CL, V) a
partir de um prior populacional (ficha PopPK validada), do histórico completo
de doses e das concentrações medidas.

Escopo desta versão:
- 1 compartimento, eliminação linear (soluções analíticas com superposição).
- Vias: bólus IV, infusão IV de duração conhecida, oral com absorção de
  1ª ordem (ka e F fixos no valor típico da ficha).
- Variabilidade interindividual exponencial em CL e V, sem correlação.
- Variabilidade interocasião somada à interindividual (simplificação; ver
  RF-MAP-04).

Este módulo não decide nada clínico: faixas-alvo, escolha do prior e alertas
de aplicabilidade ficam na camada de cada fármaco.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from mtmcalc.core._validacao import exigir_positivo
from mtmcalc.core.alertas import Alerta, Nivel
from mtmcalc.priors import omega2 as _omega2
from mtmcalc.priors import validar as _validar_ficha
from .formatacao import br

VIAS_MAP = {"iv_bolus", "iv_infusao", "oral"}

REF_EQUACOES_1CPT = (
    "Gibaldi M, Perrier D. Pharmacokinetics. 2nd ed. New York: Marcel Dekker; 1982 "
    "(cap. 1 e 2: bólus, infusão de ordem zero e absorção de 1ª ordem; superposição)"
)
REF_MAP = (
    "Sheiner LB, Beal SL. Bayesian individualization of pharmacokinetics: simple "
    "implementation and comparison with non-Bayesian methods. J Pharm Sci. "
    "1982;71(12):1344-1348"
)


# ---------------------------------------------------------------------------
# Entradas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dose:
    """Uma administração do histórico de doses.

    `dose_mg` é a quantidade na mesma base usada pelo modelo populacional
    (a camada do fármaco aplica o fator de sal quando couber). `tempo_h` é o
    início da administração, em horas, numa escala comum às coletas.
    """

    tempo_h: float
    dose_mg: float
    via: str
    duracao_h: float | None = None

    def __post_init__(self):
        _exigir_finito("tempo_h", self.tempo_h)
        exigir_positivo("dose_mg", self.dose_mg)
        if self.via not in VIAS_MAP:
            raise ValueError(f"via '{self.via}' não suportada; opções: {sorted(VIAS_MAP)}")
        if self.via == "iv_infusao":
            if self.duracao_h is None:
                raise ValueError("infusão IV exige duracao_h")
            exigir_positivo("duracao_h", self.duracao_h)
        elif self.duracao_h is not None:
            raise ValueError(f"duracao_h só se aplica a 'iv_infusao', não a '{self.via}'")


@dataclass(frozen=True)
class Coleta:
    """Uma concentração medida (mg/L) no tempo `tempo_h`."""

    tempo_h: float
    conc_mg_l: float

    def __post_init__(self):
        _exigir_finito("tempo_h", self.tempo_h)
        exigir_positivo("conc_mg_l", self.conc_mg_l)


@dataclass(frozen=True)
class PriorIndividual:
    """Prior já ajustado às covariáveis do paciente.

    cl_l_h, v_l: valores típicos para este paciente (θ x efeito das covariáveis).
    omega2_cl, omega2_v: variâncias de eta (modelo exponencial).
    sigma_prop: desvio-padrão do erro proporcional (fração; 0 se ausente).
    sigma_adit_mg_l: desvio-padrão do erro aditivo (mg/L; 0 se ausente).
    ka_h, f_oral: necessários só se houver dose oral.
    """

    cl_l_h: float
    v_l: float
    omega2_cl: float
    omega2_v: float
    sigma_prop: float = 0.0
    sigma_adit_mg_l: float = 0.0
    ka_h: float | None = None
    f_oral: float | None = None

    def __post_init__(self):
        for nome in ("cl_l_h", "v_l", "omega2_cl", "omega2_v"):
            exigir_positivo(nome, getattr(self, nome))
        for nome in ("sigma_prop", "sigma_adit_mg_l"):
            valor = getattr(self, nome)
            _exigir_finito(nome, valor)
            if valor < 0:
                raise ValueError(f"{nome} não pode ser negativo")
        if self.sigma_prop == 0 and self.sigma_adit_mg_l == 0:
            raise ValueError("o modelo de erro precisa de sigma_prop ou sigma_adit_mg_l > 0")
        if self.ka_h is not None:
            exigir_positivo("ka_h", self.ka_h)
        if self.f_oral is not None:
            exigir_positivo("f_oral", self.f_oral)
            if self.f_oral > 1:
                raise ValueError("f_oral não pode ser maior que 1")


# ---------------------------------------------------------------------------
# RF-MAP-01: predição de concentração
# ---------------------------------------------------------------------------


def concentracao_mg_l(
    tempo_h: float,
    doses: list[Dose],
    cl_l_h: float,
    v_l: float,
    ka_h: float | None = None,
    f_oral: float | None = None,
) -> float:
    """Concentração no tempo t, somando a contribuição de cada dose (superposição).

    k = CL / V; Δt = t − t_dose (doses com Δt < 0 não contribuem).
    - Bólus IV:      C = D/V · e^(−k·Δt)
    - Infusão IV (duração T, taxa R = D/T):
        Δt ≤ T:      C = R/CL · (1 − e^(−k·Δt))
        Δt > T:      C = R/CL · (1 − e^(−k·T)) · e^(−k·(Δt − T))
    - Oral (1ª ordem):
        ka ≠ k:      C = F·D·ka / (V·(ka − k)) · (e^(−k·Δt) − e^(−ka·Δt))
        ka = k:      C = F·D·k·Δt / V · e^(−k·Δt)

    Referência: Gibaldi & Perrier, Pharmacokinetics, 2ª ed., 1982.
    Requisito: RF-MAP-01.

    Limitações: modelo linear de 1 compartimento; não representa saturação nem
    distribuição multicompartimental.
    """
    _exigir_finito("tempo_h", tempo_h)
    exigir_positivo("cl_l_h", cl_l_h)
    exigir_positivo("v_l", v_l)
    k = cl_l_h / v_l
    total = 0.0
    for d in doses:
        dt = tempo_h - d.tempo_h
        if dt < 0:
            continue
        if d.via == "iv_bolus":
            total += d.dose_mg / v_l * math.exp(-k * dt)
        elif d.via == "iv_infusao":
            taxa = d.dose_mg / d.duracao_h
            if dt <= d.duracao_h:
                total += taxa / cl_l_h * (1 - math.exp(-k * dt))
            else:
                total += (
                    taxa / cl_l_h
                    * (1 - math.exp(-k * d.duracao_h))
                    * math.exp(-k * (dt - d.duracao_h))
                )
        else:  # oral
            if ka_h is None or f_oral is None:
                raise ValueError("dose oral exige ka_h e f_oral")
            if math.isclose(ka_h, k, rel_tol=1e-9):
                total += f_oral * d.dose_mg * k * dt / v_l * math.exp(-k * dt)
            else:
                total += (
                    f_oral * d.dose_mg * ka_h / (v_l * (ka_h - k))
                    * (math.exp(-k * dt) - math.exp(-ka_h * dt))
                )
    return total


# ---------------------------------------------------------------------------
# RF-MAP-02: função objetivo bayesiana
# ---------------------------------------------------------------------------


def funcao_objetivo(
    eta_cl: float,
    eta_v: float,
    prior: PriorIndividual,
    doses: list[Dose],
    coletas: list[Coleta],
) -> float:
    """Função objetivo MAP (−2·log da posteriori, sem constantes).

    CLi = CLtip · e^(η_CL);  Vi = Vtip · e^(η_V)
    Var_j = σ_adit² + (σ_prop · Cpred_j)²
    OFV = Σ_j [ (Cobs_j − Cpred_j)² / Var_j + ln(Var_j) ]
          + η_CL²/ω²_CL + η_V²/ω²_V

    O termo ln(Var_j) é o da verossimilhança normal completa (mesma forma usada
    por NONMEM POSTHOC e mapbayr); com erro só aditivo ele é constante.

    Referência: Sheiner & Beal, J Pharm Sci 1982;71(12):1344-8.
    Requisito: RF-MAP-02.
    """
    cl = prior.cl_l_h * math.exp(eta_cl)
    v = prior.v_l * math.exp(eta_v)
    ofv = eta_cl**2 / prior.omega2_cl + eta_v**2 / prior.omega2_v
    for c in coletas:
        pred = concentracao_mg_l(c.tempo_h, doses, cl, v, prior.ka_h, prior.f_oral)
        var = prior.sigma_adit_mg_l**2 + (prior.sigma_prop * pred) ** 2
        if var <= 0:
            return math.inf
        ofv += (c.conc_mg_l - pred) ** 2 / var + math.log(var)
    return ofv


# ---------------------------------------------------------------------------
# RF-MAP-03: estimação
# ---------------------------------------------------------------------------


@dataclass
class ResultadoMAP:
    cl_l_h: float
    v_l: float
    eta_cl: float
    eta_v: float
    ofv: float
    convergiu: bool
    prior: PriorIndividual
    doses: list[Dose]
    coletas: list[Coleta]
    alertas: list[Alerta] = field(default_factory=list)

    @property
    def ke_h(self) -> float:
        return self.cl_l_h / self.v_l

    @property
    def meia_vida_h(self) -> float:
        return math.log(2) / self.ke_h

    def prever_mg_l(self, tempo_h: float, doses: list[Dose] | None = None) -> float:
        """Concentração prevista com os parâmetros individuais (histórico + doses novas)."""
        return concentracao_mg_l(
            tempo_h,
            doses if doses is not None else self.doses,
            self.cl_l_h,
            self.v_l,
            self.prior.ka_h,
            self.prior.f_oral,
        )


def estimar_map(
    prior: PriorIndividual, doses: list[Dose], coletas: list[Coleta]
) -> ResultadoMAP:
    """Estima (η_CL, η_V) minimizando a função objetivo (RF-MAP-02).

    Minimização numérica (Nelder-Mead, scipy) a partir de 5 pontos iniciais
    (η = 0 e ±1·ω em cada eixo); vale o menor OFV. Falha de convergência não
    é silenciosa: o resultado volta com alerta crítico.

    Referência: Sheiner & Beal, J Pharm Sci 1982;71(12):1344-8.
    Requisito: RF-MAP-03.

    Entradas obrigatórias: histórico completo de doses e ao menos uma coleta
    posterior à primeira dose.
    """
    if not doses:
        raise ValueError("o MAP exige o histórico completo de doses (lista vazia)")
    if not coletas:
        raise ValueError("o MAP exige ao menos uma concentração medida")
    primeira = min(d.tempo_h for d in doses)
    for c in coletas:
        if c.tempo_h <= primeira:
            raise ValueError(
                f"coleta em t={br(c.tempo_h)} h não é posterior à primeira dose (t={br(primeira)} h)"
            )
    if any(d.via == "oral" for d in doses) and (prior.ka_h is None or prior.f_oral is None):
        raise ValueError("há dose oral, mas o prior não traz ka_h e f_oral")

    def objetivo(x):
        return funcao_objetivo(float(x[0]), float(x[1]), prior, doses, coletas)

    w_cl, w_v = math.sqrt(prior.omega2_cl), math.sqrt(prior.omega2_v)
    inicios = [(0.0, 0.0), (w_cl, 0.0), (-w_cl, 0.0), (0.0, w_v), (0.0, -w_v)]
    melhor = None
    for x0 in inicios:
        res = minimize(
            objetivo,
            np.array(x0),
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000},
        )
        if melhor is None or res.fun < melhor.fun:
            melhor = res

    eta_cl, eta_v = float(melhor.x[0]), float(melhor.x[1])
    convergiu = bool(melhor.success) and math.isfinite(melhor.fun)
    alertas = []
    if not convergiu:
        alertas.append(
            Alerta(
                codigo="MAP_SEM_CONVERGENCIA",
                nivel=Nivel.CRITICO,
                mensagem=(
                    "A estimativa bayesiana não convergiu; não usar o resultado. "
                    "Conferir histórico de doses e coletas."
                ),
                referencia=REF_MAP,
            )
        )
    return ResultadoMAP(
        cl_l_h=prior.cl_l_h * math.exp(eta_cl),
        v_l=prior.v_l * math.exp(eta_v),
        eta_cl=eta_cl,
        eta_v=eta_v,
        ofv=float(melhor.fun),
        convergiu=convergiu,
        prior=prior,
        doses=list(doses),
        coletas=list(coletas),
        alertas=alertas,
    )


# ---------------------------------------------------------------------------
# RF-MAP-04: prior individual a partir de uma ficha validada
# ---------------------------------------------------------------------------

_UNIDADES_ESPERADAS = {"CL": "L/h", "V": "L", "ka": "1/h", "F": "fração"}


def prior_de_ficha(
    dados: dict, covariaveis: dict[str, float]
) -> tuple[PriorIndividual, list[Alerta]]:
    """Monta o prior do paciente a partir de uma ficha PopPK com status `validado`.

    - Covariável em potência: P = θ · (x / x_ref)^coef, para cada linha da ficha.
    - IIV: ω² convertido do relato da ficha (RF-PRI-02); só modelo exponencial.
    - IOV: somada à IIV do mesmo parâmetro, ω²_total = ω²_IIV + ω²_IOV
      (simplificação do piloto: as ocasiões não são estimadas separadamente;
      alarga o prior; decisão do pesquisador em 2026-12-02; discussão do tema
      em Abrantes JA et al., Br J Clin Pharmacol. 2019;85(6):1326-1336).
    - Erro residual: σ em desvio-padrão (dp → valor; variância → raiz;
      cv_pct → valor/100).

    Recusa (ValueError) ficha não validada, modelo fora do escopo deste motor
    (≠ 1 compartimento linear, correlação entre etas, covariável não-potência,
    unidades diferentes de mg, mg/L, h) e covariável ausente.

    Requisito: RF-MAP-04.
    """
    rel = _validar_ficha(dados)
    if not rel.utilizavel:
        raise ValueError(
            f"ficha '{dados.get('id')}' não está liberada para o motor bayesiano "
            f"(status: {rel.status}; é preciso 'validado' sem erros nem pendências)"
        )
    unidades = dados["unidades"]
    if (unidades.get("dose"), unidades.get("concentracao"), unidades.get("tempo")) != (
        "mg",
        "mg/L",
        "h",
    ):
        raise ValueError(f"unidades da ficha não suportadas por este motor: {unidades}")
    modelo = dados["modelo"]
    if modelo["compartimentos"] != 1 or modelo["eliminacao"] != "linear":
        raise ValueError("este motor só cobre 1 compartimento com eliminação linear")
    if dados.get("correlacoes_eta"):
        raise ValueError("correlação entre etas ainda não é suportada")

    params = {p["nome"]: p for p in dados["parametros"]}
    for nome in ("CL", "V"):
        if nome not in params:
            raise ValueError(f"a ficha não traz o parâmetro {nome}")
    for nome, p in params.items():
        esperado = _UNIDADES_ESPERADAS.get(nome)
        if esperado and p["unidade"] != esperado:
            raise ValueError(f"unidade de {nome} é '{p['unidade']}', esperado '{esperado}'")
    tipicos = {nome: float(p["valor"]) for nome, p in params.items()}

    for cov in dados.get("covariaveis") or []:
        if cov["forma"] != "potencia":
            raise ValueError(f"covariável de forma '{cov['forma']}' ainda não é suportada")
        nome_cov = cov["covariavel"]
        if nome_cov not in covariaveis:
            raise ValueError(f"falta o valor da covariável '{nome_cov}' do paciente")
        x = exigir_positivo(nome_cov, covariaveis[nome_cov])
        tipicos[cov["parametro"]] *= (x / float(cov["valor_referencia"])) ** float(
            cov["coeficiente"]
        )

    omegas: dict[str, float] = {}
    for v in dados["variabilidade_interindividual"]:
        if v["modelo"] != "exponencial":
            raise ValueError("só IIV exponencial é suportada")
        omegas[v["parametro"]] = _omega2(float(v["valor"]), v["relatado_como"], v["modelo"])
    for nome in ("CL", "V"):
        if nome not in omegas:
            raise ValueError(f"a ficha não traz IIV para {nome}")

    alertas: list[Alerta] = []
    for v in dados.get("variabilidade_interocasiao") or []:
        if v["modelo"] != "exponencial":
            raise ValueError("só IOV exponencial é suportada")
        alvo = v["parametro"]
        omegas[alvo] = omegas.get(alvo, 0.0) + _omega2(
            float(v["valor"]), v["relatado_como"], v["modelo"]
        )
        alertas.append(
            Alerta(
                codigo="MAP_IOV_COMBINADA",
                nivel=Nivel.INFORMATIVO,
                mensagem=(
                    f"Variabilidade interocasião de {alvo} somada à interindividual "
                    "(simplificação: ocasiões não estimadas separadamente)."
                ),
                referencia="Abrantes JA et al. Br J Clin Pharmacol. 2019;85(6):1326-1336",
            )
        )

    erro = dados["erro_residual"]
    if erro["tipo"] not in ("proporcional", "aditivo", "combinado"):
        raise ValueError(f"erro residual '{erro['tipo']}' ainda não é suportado")
    sigma_prop = sigma_adit = 0.0
    if erro["tipo"] in ("proporcional", "combinado"):
        sigma_prop = _sigma(erro["proporcional"])
    if erro["tipo"] in ("aditivo", "combinado"):
        sigma_adit = _sigma(erro["aditivo"])

    prior = PriorIndividual(
        cl_l_h=tipicos["CL"],
        v_l=tipicos["V"],
        omega2_cl=omegas["CL"],
        omega2_v=omegas["V"],
        sigma_prop=sigma_prop,
        sigma_adit_mg_l=sigma_adit,
        ka_h=tipicos.get("ka"),
        f_oral=tipicos.get("F"),
    )
    return prior, alertas


def _sigma(componente: dict) -> float:
    valor = float(componente["valor"])
    relato = componente["relatado_como"]
    if relato == "dp":
        return valor
    if relato == "variancia":
        return math.sqrt(valor)
    if relato == "cv_pct":
        return valor / 100
    raise ValueError(f"relato de erro residual inválido: {relato!r}")


def _exigir_finito(nome: str, valor) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise TypeError(f"{nome} deve ser numérico, recebido {type(valor).__name__}")
    if not math.isfinite(valor):
        raise ValueError(f"{nome} deve ser um número finito")
    return float(valor)


# ---------------------------------------------------------------------------
# RF-MAP-05: vale no estado de equilíbrio para um regime repetido
# ---------------------------------------------------------------------------


def vale_equilibrio_mg_l(
    dose_mg: float,
    intervalo_h: float,
    via: str,
    cl_l_h: float,
    v_l: float,
    ka_h: float | None = None,
    f_oral: float | None = None,
    duracao_h: float | None = None,
) -> float:
    """Concentração de vale (imediatamente antes da próxima dose) no equilíbrio.

    k = CL/V; τ = intervalo; acumulação = 1/(1 − e^(−k·τ)).
    - Bólus IV:   C = D/V · e^(−k·τ) / (1 − e^(−k·τ))
    - Infusão IV (duração T < τ, R = D/T):
                  C = R/CL · (1 − e^(−k·T)) · e^(−k·(τ−T)) / (1 − e^(−k·τ))
    - Oral (ka ≠ k):
                  C = F·D·ka/(V·(ka−k)) · [e^(−k·τ)/(1 − e^(−k·τ)) − e^(−ka·τ)/(1 − e^(−ka·τ))]

    O vale é proporcional à dose (modelo linear), o que permite calcular a
    dose para um vale-alvo: D = D_ref · alvo / vale(D_ref).

    Referência: Gibaldi & Perrier, Pharmacokinetics, 2ª ed., 1982 (doses múltiplas).
    Requisito: RF-MAP-05.
    """
    dose = exigir_positivo("dose_mg", dose_mg)
    tau = exigir_positivo("intervalo_h", intervalo_h)
    cl = exigir_positivo("cl_l_h", cl_l_h)
    v = exigir_positivo("v_l", v_l)
    k = cl / v
    acum_k = 1 / (1 - math.exp(-k * tau))
    if via == "iv_bolus":
        return dose / v * math.exp(-k * tau) * acum_k
    if via == "iv_infusao":
        if duracao_h is None:
            raise ValueError("infusão IV exige duracao_h")
        t_inf = exigir_positivo("duracao_h", duracao_h)
        if t_inf >= tau:
            raise ValueError("a duração da infusão precisa ser menor que o intervalo")
        return dose / t_inf / cl * (1 - math.exp(-k * t_inf)) * math.exp(-k * (tau - t_inf)) * acum_k
    if via == "oral":
        if ka_h is None or f_oral is None:
            raise ValueError("dose oral exige ka_h e f_oral")
        if math.isclose(ka_h, k, rel_tol=1e-9):
            raise ValueError("ka igual a k: caso não suportado no vale de equilíbrio")
        acum_ka = 1 / (1 - math.exp(-ka_h * tau))
        return (
            f_oral * dose * ka_h / (v * (ka_h - k))
            * (math.exp(-k * tau) * acum_k - math.exp(-ka_h * tau) * acum_ka)
        )
    raise ValueError(f"via '{via}' não suportada; opções: {sorted(VIAS_MAP)}")
