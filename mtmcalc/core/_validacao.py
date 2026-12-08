"""Verificações de entrada compartilhadas pelo núcleo de cálculo."""

from enum import Enum
from .formatacao import br


class ForaDoEscopo(ValueError):
    """Situação clínica que o software não cobre (ex.: prematuros). O cálculo é recusado."""


class Sexo(str, Enum):
    MASCULINO = "M"
    FEMININO = "F"


def exigir_positivo(nome: str, valor: float) -> float:
    """Garante valor numérico finito e > 0 (rejeita entradas impossíveis)."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise TypeError(f"{nome} deve ser numérico, recebido {type(valor).__name__}")
    if valor != valor or valor in (float("inf"), float("-inf")):
        raise ValueError(f"{nome} deve ser um número finito")
    if valor <= 0:
        raise ValueError(f"{nome} deve ser maior que zero, recebido {br(valor)}")
    return float(valor)


def exigir_sexo(sexo) -> Sexo:
    try:
        return Sexo(sexo)
    except ValueError:
        raise ValueError(f"sexo deve ser 'M' ou 'F', recebido {sexo!r}") from None
