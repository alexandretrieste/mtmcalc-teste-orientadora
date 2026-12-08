"""Formatação de números e nomes nos textos exibidos ao usuário (padrão brasileiro).

Só apresentação: nada aqui altera um valor calculado. Os identificadores
internos (nomes de comedicação, vias, formulações, códigos de alerta) seguem
sem acento; o texto mostrado ao usuário passa por `nome_exibicao`.
"""

from __future__ import annotations

# Nomes internos (identificadores, sem acento) → texto de exibição.
# Os que não estão aqui são exibidos com "_" → espaço e a 1ª letra maiúscula.
NOMES_EXIBICAO = {
    "iv": "IV",
    "im": "IM",
    "oral": "Oral",
    "base": "Base",
    "sodico": "Sódico",
    "fenitoina": "Fenitoína",
    "litio": "Lítio",
    "emulsao_lipidica": "Emulsão lipídica",
    "aas": "AAS (ácido acetilsalicílico)",
    "aine": "AINE (anti-inflamatório não esteroide)",
}


_TROCA_SEPARADORES = str.maketrans({",": ".", ".": ","})


def br(valor: float, casas: int | None = None, *, sig: int | None = None) -> str:
    """Número no padrão brasileiro: vírgula decimal.

    - `casas=None` e `sig=None`: forma curta, sem zeros à direita e sem ponto
      de milhar: |valor| ≥ 1 → até 2 casas decimais; |valor| < 1 → 3
      algarismos significativos. Ex.: 0.9 → "0,9"; 40.0 → "40";
      88.0747 → "88,07"; 0.01234 → "0,0123"; 4500 → "4500".
    - `casas=N`: N casas decimais fixas, com ponto de milhar
      (4500 com 0 casas → "4.500"; 3.26 com 1 casa → "3,3").
    - `sig=N`: N algarismos significativos (formato `.Ng`).

    Só muda o texto exibido; o valor usado no cálculo não é arredondado.
    Requisito: RF-ALE-36.
    """
    if casas is not None and sig is not None:
        raise ValueError("use casas ou sig, não os dois")
    if casas is not None:
        return f"{valor:,.{casas}f}".translate(_TROCA_SEPARADORES)
    if sig is not None:
        texto = f"{valor:.{sig}g}"
    elif abs(valor) >= 1:
        texto = f"{valor:.2f}".rstrip("0").rstrip(".")
    else:
        texto = f"{valor:.3g}"
    if texto == "-0":
        texto = "0"
    return texto.replace(".", ",")


def nome_exibicao(nome: str, inicio_maiusculo: bool = True) -> str:
    """Texto de exibição, com acentos, para um identificador interno.

    Ex.: "fenitoina" → "Fenitoína"; "contraceptivo_oral" → "Contraceptivo oral".
    Com `inicio_maiusculo=False`, para uso no meio da frase, a 1ª letra vai
    para minúscula, exceto em siglas ("AAS", "AINE"): "fenitoína", "AAS (...)".
    Requisito: RF-ALE-37.
    """
    texto = NOMES_EXIBICAO.get(nome, nome.replace("_", " ").capitalize())
    if inicio_maiusculo or texto[:2].isupper():
        return texto
    return texto[0].lower() + texto[1:]
