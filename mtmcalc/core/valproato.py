"""Ácido valproico (valproato): motor clássico (ajuste proporcional pelo nível de vale).

Escopo: adultos (>= 18 anos). Só o ajuste da dose diária a partir de um nível
total de vale em estado de equilíbrio, com mesma formulação e mesmo
fracionamento. Não há dose de ataque nem estimativa a priori.

A ligação do valproato às proteínas é saturável: a fração livre (ativa) sobe
com a concentração e com albumina baixa, idade, insuficiência renal,
hepatopatia e fármacos que deslocam o valproato da albumina. Nesses casos o
nível total subestima o livre. O software não estima o livre por fórmula
(as fórmulas falham justamente nesses pacientes; Doré 2017): ele recomenda
medir o VPA livre e interpreta o valor medido, sem ajustar dose por ele.

Unidades: dose diária em mg, concentração em µg/mL (= mg/L; parâmetros com sufixo _mg_l), albumina em g/L,
TFGe em mL/min/1,73 m², amônia em µmol/L, tempo em dias.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ._validacao import ForaDoEscopo, exigir_positivo
from .alertas import Alerta, Nivel
from .formatacao import br, nome_exibicao

IDADE_MINIMA_ANOS = 18
IDADE_IDOSO_ANOS = 65   # decisão do pesquisador (2026-12-04)

REF_ILAE = ("Patsalos PN et al. Antiepileptic drugs—best practice guidelines for therapeutic drug "
            "monitoring: a position paper by the subcommission on therapeutic drug monitoring, ILAE "
            "Commission on Therapeutic Strategies. Epilepsia. 2008;49(7):1239-1276. "
            "doi:10.1111/j.1528-1167.2008.01561.x")
REF_PATSALOS_2018 = ("Patsalos PN, Spencer EP, Berry DJ. Therapeutic drug monitoring of antiepileptic drugs "
                     "in epilepsy: a 2018 update. Ther Drug Monit. 2018;40(5):526-548. "
                     "doi:10.1097/FTD.0000000000000546")
REF_AGNP = ("Hiemke C et al. Consensus guidelines for therapeutic drug monitoring in neuropsychopharmacology: "
            "update 2017. Pharmacopsychiatry. 2018;51(1-02):9-62. doi:10.1055/s-0043-116492")
REF_WALLENBURG = ("Wallenburg E et al. Monitoring protein-unbound valproic acid serum concentrations in "
                  "clinical practice. Ther Drug Monit. 2017;39(3):269-272. doi:10.1097/FTD.0000000000000405")
REF_DORE = ("Doré M et al. Clinical importance of monitoring unbound valproic acid concentration in patients "
            "with hypoalbuminemia. Pharmacotherapy. 2017;37(8):900-907. doi:10.1002/phar.1965")
REF_NASREDDINE = ("Nasreddine W et al. Determinants of free serum valproate concentration: a prospective study "
                  "in patients on divalproex sodium monotherapy. Seizure. 2018;59:24-27. "
                  "doi:10.1016/j.seizure.2018.04.012")
REF_LANDMARK = ("Johannessen Landmark C et al. A precision approach to therapeutic drug monitoring of valproate "
                "to evaluate markers of toxicity. Epilepsia. 2025;66(10):3741-3756. doi:10.1111/epi.18508")

# Faixa total (ILAE 2008, p. 1257; Patsalos 2018; PCDT 2013; AGNP 2018, Tabela 4).
FAIXA_TOTAL_MG_L = (50.0, 100.0)
# Nível de alerta laboratorial (AGNP 2018, Tabela 4).
ALERTA_LABORATORIAL_MG_L = 120.0
# Faixa do VPA livre (Wallenburg 2017, Fig. 1; diretriz holandesa). Decisão do pesquisador (2026-12-04).
FAIXA_LIVRE_MG_L = (4.0, 12.0)
# Gatilhos para medir o VPA livre (diretriz holandesa, citada em Wallenburg 2017).
ALBUMINA_BAIXA_G_L = 30.0
TFGE_BAIXA_ML_MIN = 50.0
# Início da perda de linearidade da ligação proteica (Nasreddine 2018).
TOTAL_INICIO_SATURACAO_MG_L = 60.0
# Amônia "clinically significant high level" (Landmark 2025). Decisão do pesquisador (2026-12-04).
AMONIA_ALTA_UMOL_L = 85.0
# Meia-vida máxima em adultos sem indutores (ILAE 2008, p. 1257: 11–20 h).
MEIA_VIDA_MAX_H = 20.0
# 50–100 mg/L = 346–693 µmol/L (ILAE 2008, p. 1257): fator 6,93.
UMOL_L_POR_MG_L = 6.93


def faixa_etaria(idade_anos: float) -> bool:
    """Confere a idade (só adultos, >= 18 anos) e diz se o paciente é idoso (>= 65).

    Decisões do pesquisador (2026-12-04). O ILAE 2008 (p. 1257) descreve fração
    livre aumentada no idoso, sem definir o corte.
    Requisito: RF-VPA-01.
    """
    if isinstance(idade_anos, bool) or not isinstance(idade_anos, (int, float)) or idade_anos != idade_anos:
        raise ValueError("idade_anos deve ser numérico")
    if idade_anos < 0 or idade_anos > 130:
        raise ValueError(f"idade_anos fora do possível: {br(idade_anos)}")
    if idade_anos < IDADE_MINIMA_ANOS:
        raise ForaDoEscopo("o cálculo de ácido valproico cobre apenas adultos (>= 18 anos)")
    return idade_anos >= IDADE_IDOSO_ANOS


def dias_para_equilibrio() -> int:
    """Dias até o equilíbrio depois de uma mudança de dose.

    5 x meia-vida máxima, arredondado para cima: 5 x 20 h = 100 h -> 5 dias.
    Meia-vida 11–20 h: ILAE 2008, p. 1257 (Patsalos 2018: 12–16 h). Critério
    de 5 t½ máximas, como na carbamazepina e no fenobarbital.
    Requisito: RF-VPA-02.
    """
    return -(-int(5 * MEIA_VIDA_MAX_H) // 24)


def dose_proporcional_mg_dia(dose_atual_mg_dia: float, conc_medida_mg_l: float, conc_alvo_mg_l: float) -> float:
    """Nova dose diária pelo ajuste proporcional ao nível total.

    Dose_nova = Dose_atual x C_alvo / C_medida

    Referência: modelo linear clássico (planilha-mestra; ILAE 2008).
    Mesma formulação e mesmo fracionamento.
    Requisito: RF-VPA-03.

    Limitação: a ligação proteica é saturável (ILAE 2008, p. 1257): ao aumentar
    a dose, o total sobe menos que o proporcional e o livre sobe mais
    (alerta RF-ALE-19).
    """
    dose = exigir_positivo("dose_atual_mg_dia", dose_atual_mg_dia)
    medida = exigir_positivo("conc_medida_mg_l", conc_medida_mg_l)
    return dose * exigir_positivo("conc_alvo_mg_l", conc_alvo_mg_l) / medida


def umol_l_para_mg_l(conc_umol_l: float) -> float:
    """Converte valproato de µmol/L para mg/L (÷ 6,93).

    Referência: ILAE 2008, p. 1257 (50–100 mg/L = 346–693 µmol/L).
    Requisito: RF-VPA-04.
    """
    return exigir_positivo("conc_umol_l", conc_umol_l) / UMOL_L_POR_MG_L


# ---------------------------------------------------------------- alertas


def alertas_nivel_total(conc_mg_l: float) -> list[Alerta]:
    """Nível total: >= 120 mg/L crítico; > 100 atenção; < 50 atenção.

    Referências: faixa 50–100 (ILAE 2008; Patsalos 2018); nível de alerta
    laboratorial 120 mg/L (AGNP 2018, Tabela 4).
    Requisito: RF-ALE-16.
    """
    minimo, maximo = FAIXA_TOTAL_MG_L
    if conc_mg_l >= ALERTA_LABORATORIAL_MG_L:
        return [Alerta("VPA_TOTAL_CRITICO", Nivel.CRITICO,
                       f"Nível total {br(conc_mg_l)} µg/mL >= {br(ALERTA_LABORATORIAL_MG_L)} µg/mL "
                       "(nível de alerta laboratorial).", REF_AGNP)]
    if conc_mg_l > maximo:
        return [Alerta("VPA_TOTAL_ACIMA", Nivel.ATENCAO,
                       f"Nível total {br(conc_mg_l)} µg/mL acima da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    if conc_mg_l < minimo:
        return [Alerta("VPA_TOTAL_ABAIXO", Nivel.ATENCAO,
                       f"Nível total {br(conc_mg_l)} µg/mL abaixo da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).", REF_ILAE)]
    return []


def alerta_equilibrio(dias_desde_mudanca: float) -> list[Alerta]:
    """Alerta crítico se o nível foi coletado antes do equilíbrio após mudança de dose.

    Critério: RF-VPA-02 (5 dias).
    Requisito: RF-ALE-17.
    """
    if dias_desde_mudanca < 0:
        raise ValueError("dias_desde_mudanca não pode ser negativo")
    dias = dias_para_equilibrio()
    if dias_desde_mudanca >= dias:
        return []
    return [Alerta("VPA_FORA_EQUILIBRIO", Nivel.CRITICO,
                   f"Nível coletado {br(dias_desde_mudanca)} dias após a última mudança de dose; o equilíbrio "
                   f"exige {dias} dias. O ajuste proporcional não é confiável.", REF_ILAE)]


def alerta_coleta_vale(coleta_no_vale: bool) -> list[Alerta]:
    """Alerta se a coleta não foi no vale (antes da dose da manhã).

    Referência: ILAE 2008, p. 1257; Patsalos 2018 (vale, de manhã, em jejum).
    Requisito: RF-ALE-18.
    """
    if not isinstance(coleta_no_vale, bool):
        raise TypeError("coleta_no_vale deve ser True ou False")
    if coleta_no_vale:
        return []
    return [Alerta("VPA_COLETA_FORA_VALE", Nivel.ATENCAO,
                   "Coleta fora do vale: a meia-vida é curta e o nível depende do horário; "
                   "o ajuste proporcional tende a subestimar a dose.", REF_ILAE)]


def alerta_nao_linearidade(conc_medida_mg_l: float, dose_atual_mg_dia: float,
                           dose_nova_mg_dia: float) -> list[Alerta]:
    """Aumento de dose com nível total >= 60 mg/L: ligação proteica saturando.

    A fração livre fica em ~10% até 60 mg/L e depois sobe; aumentar a dose em
    passos menores a partir de 60 (Nasreddine 2018, resumo). Fração livre de 7%
    com total de 50 e de 30% com total de 150 (Wallenburg 2017, introdução).
    Requisito: RF-ALE-19.
    """
    if dose_nova_mg_dia <= dose_atual_mg_dia or conc_medida_mg_l < TOTAL_INICIO_SATURACAO_MG_L:
        return []
    return [Alerta("VPA_NAO_LINEAR", Nivel.ATENCAO,
                   f"Aumento de dose com nível total >= {br(TOTAL_INICIO_SATURACAO_MG_L)} µg/mL: a ligação às "
                   "proteínas satura, o total sobe menos que o proporcional e o livre sobe mais. "
                   "Considerar aumento em passos menores.", REF_NASREDDINE)]


# Fármacos que deslocam o valproato da albumina (Wallenburg 2017; Doré 2017; Pretorius 2024).
DESLOCADORES = {
    "aas": "desloca o valproato da albumina: fração livre aumentada",
    "aine": "desloca o valproato da albumina",
    "propofol": "emulsão lipídica: aumenta a fração livre do valproato",
    "emulsao_lipidica": "ácidos graxos livres aumentam a fração livre do valproato",
    "varfarina": "alta ligação proteica: pode deslocar o valproato da albumina",
}


def alertas_fracao_livre(*, idoso: bool, albumina_g_l: float | None, tfge_ml_min: float | None,
                         hepatopatia_cronica: bool, comedicacoes: set[str],
                         conc_livre_mg_l: float | None) -> list[Alerta]:
    """Fatores de risco de fração livre aumentada: recomenda medir o VPA livre.

    Gatilhos (diretriz holandesa, citada em Wallenburg 2017): albumina < 30 g/L,
    TFGe < 50 mL/min/1,73 m², idoso (>= 65, decisão do pesquisador), hepatopatia
    crônica, fármacos que deslocam da albumina. Se o VPA livre já foi medido,
    não recomenda de novo (a interpretação fica em RF-ALE-21). Albumina não
    informada gera alerta informativo (é o principal determinante; Doré 2017).
    Requisito: RF-ALE-20.
    """
    if not isinstance(hepatopatia_cronica, bool):
        raise TypeError("hepatopatia_cronica deve ser True ou False")
    if albumina_g_l is not None:
        exigir_positivo("albumina_g_l", albumina_g_l)
    if tfge_ml_min is not None:
        exigir_positivo("tfge_ml_min", tfge_ml_min)

    motivos = []
    if albumina_g_l is not None and albumina_g_l < ALBUMINA_BAIXA_G_L:
        motivos.append(f"albumina {br(albumina_g_l)} g/L (< {br(ALBUMINA_BAIXA_G_L)})")
    if tfge_ml_min is not None and tfge_ml_min < TFGE_BAIXA_ML_MIN:
        motivos.append(f"TFGe {br(tfge_ml_min)} mL/min/1,73 m² (< {br(TFGE_BAIXA_ML_MIN)})")
    if idoso:
        motivos.append(f"idade >= {IDADE_IDOSO_ANOS}")
    if hepatopatia_cronica:
        motivos.append("hepatopatia crônica")
    motivos += [f"uso de {nome_exibicao(nome, inicio_maiusculo=False)}" for nome in sorted(set(comedicacoes) & DESLOCADORES.keys())]

    alertas = []
    if albumina_g_l is None:
        alertas.append(Alerta("VPA_ALBUMINA_NAO_INFORMADA", Nivel.INFORMATIVO,
                              "Albumina não informada: não é possível avaliar o risco de fração livre "
                              "aumentada.", REF_DORE))
    if motivos and conc_livre_mg_l is None:
        alertas.append(Alerta("VPA_MEDIR_LIVRE", Nivel.ATENCAO,
                              "Risco de fração livre aumentada (" + "; ".join(motivos) + "): o nível total pode "
                              "estar na faixa com o livre tóxico. Medir o VPA livre.", REF_WALLENBURG))
    return alertas


def alertas_nivel_livre(conc_livre_mg_l: float | None) -> list[Alerta]:
    """Interpreta o VPA livre medido: > 12 mg/L crítico; < 4 mg/L informativo.

    Faixa 4–12 mg/L (Wallenburg 2017, Fig. 1). Com livre > 12, 77,6% tinham
    toxicidade clínica (Wallenburg 2017). Não há ajuste de dose pelo livre.
    Requisito: RF-ALE-21.
    """
    if conc_livre_mg_l is None:
        return []
    livre = exigir_positivo("conc_livre_mg_l", conc_livre_mg_l)
    minimo, maximo = FAIXA_LIVRE_MG_L
    if livre > maximo:
        return [Alerta("VPA_LIVRE_ACIMA", Nivel.CRITICO,
                       f"VPA livre {br(livre)} µg/mL acima de {br(maximo)} µg/mL: risco de toxicidade mesmo com o "
                       "total na faixa. O ajuste proporcional pelo total não considera o livre.", REF_WALLENBURG)]
    if livre < minimo:
        return [Alerta("VPA_LIVRE_ABAIXO", Nivel.INFORMATIVO,
                       f"VPA livre {br(livre)} µg/mL abaixo de {br(minimo)} µg/mL.", REF_WALLENBURG)]
    return []


def alerta_amonia(amonia_umol_l: float | None) -> list[Alerta]:
    """Amônia > 85 µmol/L: alerta crítico de hiperamonemia associada ao valproato.

    Referência: Landmark 2025 (> 85 µmol/L, sinais de toxicidade em 14 de 16
    pacientes). Decisão do pesquisador (2026-12-04).
    Requisito: RF-ALE-22.
    """
    if amonia_umol_l is None:
        return []
    amonia = exigir_positivo("amonia_umol_l", amonia_umol_l)
    if amonia <= AMONIA_ALTA_UMOL_L:
        return []
    return [Alerta("VPA_AMONIA_ALTA", Nivel.CRITICO,
                   f"Amônia {br(amonia)} µmol/L (> {br(AMONIA_ALTA_UMOL_L)}): hiperamonemia associada ao "
                   "valproato; avaliar sinais de toxicidade e redução de dose.", REF_LANDMARK)]


def alerta_suspeita_toxicidade(suspeita_toxicidade: bool, conc_livre_mg_l: float | None,
                               amonia_umol_l: float | None) -> list[Alerta]:
    """Suspeita de toxicidade: medir total, depois livre, depois amônia.

    Referência: Landmark 2025 (Discussão). Lista o que ainda falta medir.
    Requisito: RF-ALE-23.
    """
    if not isinstance(suspeita_toxicidade, bool):
        raise TypeError("suspeita_toxicidade deve ser True ou False")
    if not suspeita_toxicidade:
        return []
    faltam = [nome for nome, valor in (("VPA livre", conc_livre_mg_l), ("amônia", amonia_umol_l)) if valor is None]
    if not faltam:
        return []
    return [Alerta("VPA_SUSPEITA_TOXICIDADE", Nivel.ATENCAO,
                   "Suspeita de toxicidade: medir " + " e ".join(faltam) + " (sequência total → livre → amônia).",
                   REF_LANDMARK)]


# Comedicações que alteram o nível do valproato (Patsalos 2018, "Drug-Drug Pharmacokinetic Interactions").
REDUTORES = {nome: "reduz o nível do valproato" for nome in (
    "carbamazepina", "eslicarbazepina", "etossuximida", "lamotrigina", "metsuximida", "fenobarbital",
    "fenitoina", "primidona", "tiagabina", "topiramato", "amicacina", "cisplatina", "diflunisal",
    "efavirenz", "metotrexato", "naproxeno", "contraceptivo_oral", "rifampicina", "ritonavir")}
CARBAPENEMICOS = {nome: "carbapenêmico: reduz o nível do valproato" for nome in (
    "doripenem", "ertapenem", "imipenem", "meropenem", "panipenem")}
AUMENTAM = {nome: "inibe o metabolismo do valproato: aumenta o nível" for nome in (
    "clobazam", "felbamato", "estiripentol", "bupropiona", "clorpromazina", "cimetidina", "eritromicina",
    "guanfacina", "isoniazida", "litio", "sertralina", "verapamil")}
COMEDICACOES = {**REDUTORES, **CARBAPENEMICOS, **AUMENTAM, **DESLOCADORES}


def alertas_comedicacao(comedicacoes: set[str]) -> list[Alerta]:
    """Alerta para cada comedicação com interação descrita.

    Redutores, carbapenêmicos e inibidores: Patsalos 2018. Deslocadores da
    albumina: Wallenburg 2017; Doré 2017. Nomes fora da lista geram
    ValueError, para que um nome digitado errado não passe sem alerta.
    Requisito: RF-ALE-24.
    """
    desconhecidas = set(comedicacoes) - COMEDICACOES.keys()
    if desconhecidas:
        raise ValueError(f"comedicação não reconhecida: {sorted(desconhecidas)}")
    alertas = []
    for nome in sorted(comedicacoes):
        codigo = "VPA_INTERACAO_CARBAPENEMICO" if nome in CARBAPENEMICOS else f"VPA_INTERACAO_{nome.upper()}"
        referencia = REF_WALLENBURG if nome in DESLOCADORES else REF_PATSALOS_2018
        alertas.append(Alerta(codigo, Nivel.ATENCAO, f"{nome_exibicao(nome)}: {COMEDICACOES[nome]}.", referencia))
    return alertas


# ---------------------------------------------------------------- fluxo


@dataclass
class ResultadoAjuste:
    dose_mg_dia: float
    idoso: bool
    alertas: list[Alerta] = field(default_factory=list)


def ajustar_por_nivel(*, idade_anos: float, dose_atual_mg_dia: float, conc_medida_mg_l: float,
                      conc_alvo_mg_l: float, dias_desde_mudanca: float, coleta_no_vale: bool,
                      albumina_g_l: float | None, hepatopatia_cronica: bool, suspeita_toxicidade: bool,
                      tfge_ml_min: float | None = None, conc_livre_mg_l: float | None = None,
                      amonia_umol_l: float | None = None,
                      comedicacoes: set[str] = frozenset()) -> ResultadoAjuste:
    """Ajuste da dose diária pelo nível total de vale, com alertas.

    Ordem: escopo → dose proporcional → alertas de nível total, equilíbrio,
    coleta, não linearidade, fração livre, VPA livre medido, amônia,
    suspeita de toxicidade, comedicação e alvo.
    Requisito: RF-VPA-05.
    """
    idoso = faixa_etaria(idade_anos)
    dose = dose_proporcional_mg_dia(dose_atual_mg_dia, conc_medida_mg_l, conc_alvo_mg_l)
    comedicacoes = set(comedicacoes)
    alertas_interacao = alertas_comedicacao(comedicacoes)
    alertas = (alertas_nivel_total(conc_medida_mg_l)
               + alerta_equilibrio(dias_desde_mudanca)
               + alerta_coleta_vale(coleta_no_vale)
               + alerta_nao_linearidade(conc_medida_mg_l, dose_atual_mg_dia, dose)
               + alertas_fracao_livre(idoso=idoso, albumina_g_l=albumina_g_l, tfge_ml_min=tfge_ml_min,
                                      hepatopatia_cronica=hepatopatia_cronica, comedicacoes=comedicacoes,
                                      conc_livre_mg_l=conc_livre_mg_l)
               + alertas_nivel_livre(conc_livre_mg_l)
               + alerta_amonia(amonia_umol_l)
               + alerta_suspeita_toxicidade(suspeita_toxicidade, conc_livre_mg_l, amonia_umol_l)
               + alertas_interacao
               + _alerta_alvo(conc_alvo_mg_l))
    return ResultadoAjuste(dose, idoso, alertas)


def _alerta_alvo(conc_alvo_mg_l: float) -> list[Alerta]:
    minimo, maximo = FAIXA_TOTAL_MG_L
    if minimo <= conc_alvo_mg_l <= maximo:
        return []
    return [Alerta("VPA_ALVO_FORA_FAIXA", Nivel.ATENCAO,
                   f"Concentração-alvo {br(conc_alvo_mg_l)} µg/mL fora da faixa-alvo ({br(minimo)}–{br(maximo)} µg/mL).",
                   REF_ILAE)]
