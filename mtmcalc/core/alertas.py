"""Alertas clínicos estruturados.

Situações de risco não interrompem o cálculo: o resultado volta acompanhado
de alertas, que a interface deve exibir sempre.
"""

from dataclasses import dataclass
from enum import Enum


class Nivel(str, Enum):
    INFORMATIVO = "informativo"
    ATENCAO = "atencao"
    CRITICO = "critico"


@dataclass(frozen=True)
class Alerta:
    """Alerta exibido junto do resultado.

    Requisito: RF-ALE-01.
    """

    codigo: str
    nivel: Nivel
    mensagem: str
    referencia: str
