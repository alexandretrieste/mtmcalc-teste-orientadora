"""Conversões de unidade de exames laboratoriais para a unidade usada no núcleo.

Os laboratórios brasileiros liberam vários exames em unidades diferentes das
usadas nas equações e nas referências do núcleo (PNCQ 2025). A interface
converte com estas funções e exibe o valor convertido.
"""

from ._validacao import exigir_positivo

REF_PNCQ_2025 = ("PNCQ. Valores críticos de exames laboratoriais que necessitam de imediata tomada de decisão, "
                 "em atendimento à RDC 978:2025 da ANVISA. Atualizado em ago/2025")
REF_IUPAC = "IUPAC. Standard atomic weights (CIAAW): N 14,007; H 1,008 → NH3 17,031 g/mol"

G_L_POR_G_DL = 10.0
MASSA_MOLAR_AMONIA_G_MOL = 17.031
# Ureia CH4N2O: 12,011 + 4 × 1,008 + 2 × 14,007 + 15,999 = 60,056 g/mol; N2 = 28,014 g/mol (IUPAC).
MASSA_MOLAR_UREIA_G_MOL = 60.056
MASSA_N_NA_UREIA_G_MOL = 28.014


def ureia_para_bun_mg_dl(ureia_mg_dl: float) -> float:
    """Converte ureia sérica (mg/dL, como os laboratórios brasileiros liberam) em BUN (mg/dL).

    BUN = ureia × 28,014 / 60,056   (massa do nitrogênio na molécula de ureia)
    Fator resultante ≈ 0,4665 (ureia ÷ 2,144). Ex.: 60 mg/dL de ureia = 28,0 mg/dL de BUN.

    Massas molares: pesos atômicos padrão da IUPAC (C 12,011; H 1,008;
    N 14,007; O 15,999). BUN (blood urea nitrogen) é a unidade usada por
    equações americanas, como a de Barra 2020 para fenitoína livre.
    Requisito: RF-UNI-03.
    """
    return exigir_positivo("ureia_mg_dl", ureia_mg_dl) * MASSA_N_NA_UREIA_G_MOL / MASSA_MOLAR_UREIA_G_MOL


def albumina_g_dl_para_g_l(albumina_g_dl: float) -> float:
    """Converte albumina de g/dL para g/L.

    g/L = g/dL × 10   (1 dL = 0,1 L; conversão por definição de unidade)
    Ex.: 3,0 g/dL = 30 g/L.
    Requisito: RF-UNI-01.
    """
    return exigir_positivo("albumina_g_dl", albumina_g_dl) * G_L_POR_G_DL


def amonia_ug_dl_para_umol_l(amonia_ug_dl: float) -> float:
    """Converte amônia de µg/dL para µmol/L.

    µmol/L = µg/dL × 10 / 17,031   (× 10: dL → L; ÷ massa molar do NH3 em g/mol = µg/µmol)
    Fator resultante ≈ 0,5872. Ex.: 100 µg/dL = 58,7 µmol/L.

    Massa molar: pesos atômicos padrão da IUPAC (REF_IUPAC). Concordância com
    os pares publicados pelo PNCQ 2025 (Tabela 1, Amoníaco): 216 µg/dL → 126,8
    (PNCQ: 127 µmol/L); 300 µg/dL → 176,1 (PNCQ: 176 µmol/L). Com a massa do
    íon amônio (18,04) os pares não fechariam (216 → 119,7), o que confirma o
    uso do NH3.
    Requisito: RF-UNI-02.
    """
    return exigir_positivo("amonia_ug_dl", amonia_ug_dl) * G_L_POR_G_DL / MASSA_MOLAR_AMONIA_G_MOL
