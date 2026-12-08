"""Descritores de tamanho corporal usados nas doses e nas covariáveis.

Unidades: peso em kg, altura em cm.
"""

from ._validacao import Sexo, exigir_positivo, exigir_sexo
from .formatacao import br

CM_POR_POLEGADA = 2.54


def imc(peso_kg: float, altura_cm: float) -> float:
    """Índice de massa corporal (kg/m²).

    Requisito: RF-ANT-01.
    """
    peso = exigir_positivo("peso_kg", peso_kg)
    altura_m = exigir_positivo("altura_cm", altura_cm) / 100
    return peso / altura_m**2


def peso_ideal(altura_cm: float, sexo: str) -> float:
    """Peso corporal ideal (IBW), fórmula de Devine.

    IBW (M) = 50   + 2,3 x (altura em polegadas - 60)
    IBW (F) = 45,5 + 2,3 x (altura em polegadas - 60)

    Referência: Devine BJ. Gentamicin therapy. Drug Intell Clin Pharm.
    1974;8:650-655.
    Requisito: RF-ANT-02.

    Limitação: derivada para adultos; abaixo de 152,4 cm (60 pol) o termo
    fica negativo e o resultado perde validade clínica (a camada de alertas
    deve sinalizar).
    """
    altura_pol = exigir_positivo("altura_cm", altura_cm) / CM_POR_POLEGADA
    base = 50.0 if exigir_sexo(sexo) is Sexo.MASCULINO else 45.5
    resultado = base + 2.3 * (altura_pol - 60)
    if resultado <= 0:
        raise ValueError(f"altura {br(altura_cm)} cm resulta em peso ideal não positivo")
    return resultado


def peso_ajustado(peso_kg: float, altura_cm: float, sexo: str, fator: float = 0.4) -> float:
    """Peso corporal ajustado (ABW) para obesos.

    ABW = IBW + fator x (TBW - IBW), com fator padrão 0,4.

    Referência: Hodiamont CJ et al. Clin Pharmacokinet. 2022 (PMC9349143),
    que usa ABW com fator 0,4 para aminoglicosídeos em obesos.
    Requisito: RF-ANT-03.

    Observação: se TBW < IBW o resultado fica menor que o IBW; a escolha do
    descritor de peso cabe à regra clínica de cada fármaco, não a esta função.
    """
    tbw = exigir_positivo("peso_kg", peso_kg)
    fator = exigir_positivo("fator", fator)
    ibw = peso_ideal(altura_cm, sexo)
    return ibw + fator * (tbw - ibw)


def peso_magro(peso_kg: float, altura_cm: float, sexo: str) -> float:
    """Peso magro (LBW), fórmula de Janmahasatian.

    LBW (M) = 9270 x TBW / (6680 + 216 x IMC)
    LBW (F) = 9270 x TBW / (8780 + 244 x IMC)

    Referência: Janmahasatian S et al. Quantification of lean bodyweight.
    Clin Pharmacokinet. 2005;44(10):1051-1065. Adotada por Moore et al.,
    2025 (PMC12377976) para a dose de aminoglicosídeos.
    Requisito: RF-ANT-04.
    """
    tbw = exigir_positivo("peso_kg", peso_kg)
    indice = imc(peso_kg, altura_cm)
    if exigir_sexo(sexo) is Sexo.MASCULINO:
        return 9270 * tbw / (6680 + 216 * indice)
    return 9270 * tbw / (8780 + 244 * indice)


def peso_ideal_brower(altura_cm: float, sexo: str) -> float:
    """Peso corporal predito/ideal (IBW) pela fórmula do ARDS Network.

    IBW (M) = 50   + 0,91 x (altura em cm - 152,4)
    IBW (F) = 45,5 + 0,91 x (altura em cm - 152,4)

    Referência: The Acute Respiratory Distress Syndrome Network (Brower RG et
    al.). Ventilation with lower tidal volumes as compared with traditional
    tidal volumes for acute lung injury and the acute respiratory distress
    syndrome. N Engl J Med. 2000;342(18):1301-1308 (Métodos, "Ventilator
    procedures"). É a fórmula de IBW usada por Stoschus et al., 2025
    (fenobarbital), que precisa ser reproduzida exatamente no prior.
    Requisito: RF-ANT-05.

    Limitação: equivale à de Devine convertida para cm (0,91 vs. 0,9055 kg/cm);
    abaixo de 152,4 cm o termo fica negativo.
    """
    altura = exigir_positivo("altura_cm", altura_cm)
    base = 50.0 if exigir_sexo(sexo) is Sexo.MASCULINO else 45.5
    resultado = base + 0.91 * (altura - 152.4)
    if resultado <= 0:
        raise ValueError(f"altura {br(altura_cm)} cm resulta em peso ideal não positivo")
    return resultado


def superficie_corporal_jusko(peso_kg: float) -> float:
    """Superfície corporal (m²) a partir só do peso, relação usada por Jusko 1974.

    SA = 0,060 x W^0,81   (W = peso em kg)

    Referência: Jusko WJ, Szefler SJ, Goldfarb AL. Pharmacokinetic design of
    digoxin dosage regimens in relation to renal function. J Clin Pharmacol.
    1974;14(10):525-535, Eq. 9 (p. 530), que a atribui a Wagner JG,
    Biopharmaceutics and Relevant Pharmacokinetics, 1971, p. 22.
    Requisito: RF-ANT-06.

    Limitação: o artigo não declara a unidade de W; kg é a única coerente
    (70 kg -> 1,87 m²). Não usa a altura, portanto difere das fórmulas que a
    usam (ex.: Du Bois). Usada aqui para normalizar as equações de digoxina
    por 1,73 m², com a mesma relação usada no ajuste do volume de Jusko 1974.
    """
    return 0.060 * exigir_positivo("peso_kg", peso_kg) ** 0.81
