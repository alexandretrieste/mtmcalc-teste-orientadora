"""Estimativa da função renal."""

from ._validacao import Sexo, exigir_positivo, exigir_sexo
from .formatacao import br

UMOL_L_POR_MG_DL_CREATININA = 88.42


def creatinina_umol_para_mg_dl(creatinina_umol_l: float) -> float:
    """Converte creatinina sérica de µmol/L para mg/dL (fator 88,42).

    Requisito: RF-REN-02.
    """
    return exigir_positivo("creatinina_umol_l", creatinina_umol_l) / UMOL_L_POR_MG_DL_CREATININA


def cockcroft_gault(idade_anos: float, peso_kg: float, creatinina_mg_dl: float, sexo: str) -> float:
    """Clearance de creatinina estimado (mL/min), equação de Cockcroft-Gault.

    ClCr = (140 - idade) x peso / (72 x SCr)   [x 0,85 se feminino]

    Referência: Cockcroft DW, Gault MH. Prediction of creatinine clearance
    from serum creatinine. Nephron. 1976;16(1):31-41.
    Requisito: RF-REN-01.

    O peso usado (TBW, IBW, ABW ou LBW) é decidido pela regra clínica de cada
    fármaco e passado aqui já escolhido. A equação não é validada para
    menores de 18 anos nem para função renal instável; esses alertas ficam
    na camada de segurança clínica.
    """
    idade = exigir_positivo("idade_anos", idade_anos)
    if idade >= 140:
        raise ValueError(f"idade_anos fora do domínio da equação: {br(idade_anos)}")
    peso = exigir_positivo("peso_kg", peso_kg)
    scr = exigir_positivo("creatinina_mg_dl", creatinina_mg_dl)
    clcr = (140 - idade) * peso / (72 * scr)
    if exigir_sexo(sexo) is Sexo.FEMININO:
        clcr *= 0.85
    return clcr
