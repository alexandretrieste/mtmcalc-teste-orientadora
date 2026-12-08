"""Testes da formatação brasileira dos textos exibidos (RF-ALE-36, RF-ALE-37).

STATUS: CONFERIDO pelo pesquisador em 2026-12-07.

Regra: vírgula decimal; ponto de milhar só quando há casas fixas.
"""

import pytest

from mtmcalc.core.alertas import Nivel
from mtmcalc.core.carbamazepina import alertas_comedicacao as alertas_cbz
from mtmcalc.core.digoxina import alerta_potassio
from mtmcalc.core.formatacao import br, nome_exibicao
from mtmcalc.core.valproato import alertas_comedicacao as alertas_vpa


# ---------------------------------------------------------------- RF-ALE-36: números

@pytest.mark.parametrize("valor, esperado", [
    (0.9, "0,9"),       # decimal com vírgula
    (1.25, "1,25"),
    (40.0, "40"),       # inteiro sem ",0"
    (3.5, "3,5"),
    (4500.0, "4500"),   # forma curta não põe ponto de milhar
    (-1.5, "-1,5"),
    (88.0747, "88,07"),     # valor convertido (amônia 150 µg/dL): até 2 casas quando >= 1
    (1.131222, "1,13"),     # creatinina 100 µmol/L ÷ 88,42 = 1,1310 → "1,13"
    (0.01234, "0,0123"),    # < 1: 3 algarismos significativos
    (0.0, "0"),
])
def test_br_forma_curta(valor, esperado):
    assert br(valor) == esperado


@pytest.mark.parametrize("valor, casas, esperado", [
    (4500.0, 0, "4.500"),     # ponto de milhar com casas fixas
    (646.4, 0, "646"),        # 646,4 arredonda para 646
    (8.36, 1, "8,4"),         # 8,36 arredonda para 8,4
    (1234.567, 2, "1.234,57"),
])
def test_br_casas_fixas(valor, casas, esperado):
    assert br(valor, casas) == esperado


def test_br_algarismos_significativos():
    assert br(1.234, sig=2) == "1,2"
    assert br(0.456, sig=2) == "0,46"


def test_br_recusa_casas_e_sig_juntos():
    with pytest.raises(ValueError):
        br(1.0, 1, sig=2)


def test_mensagem_de_alerta_com_virgula():
    # digoxina: K+ 3,2 < 3,5 dispara alerta; a mensagem deve trazer "3,2" e "3,5", nunca "3.2"
    [a] = alerta_potassio(3.2)
    assert "3,2" in a.mensagem and "3,5" in a.mensagem
    assert "3.2" not in a.mensagem and "3.5" not in a.mensagem


def test_recusa_de_entrada_com_virgula():
    from mtmcalc.core.funcao_renal import cockcroft_gault
    with pytest.raises(ValueError, match="-1,5"):
        cockcroft_gault(60, -1.5, 1.0, "M")


# ---------------------------------------------------------------- RF-ALE-37: nomes acentuados

@pytest.mark.parametrize("nome, esperado", [
    ("fenitoina", "Fenitoína"),
    ("litio", "Lítio"),
    ("emulsao_lipidica", "Emulsão lipídica"),
    ("sodico", "Sódico"),
    ("contraceptivo_oral", "Contraceptivo oral"),   # fora da tabela: "_" → espaço, 1ª maiúscula
    ("aas", "AAS (ácido acetilsalicílico)"),
])
def test_nome_exibicao(nome, esperado):
    assert nome_exibicao(nome) == esperado


def test_nome_exibicao_no_meio_da_frase():
    assert nome_exibicao("fenitoina", inicio_maiusculo=False) == "fenitoína"
    assert nome_exibicao("aas", inicio_maiusculo=False) == "AAS (ácido acetilsalicílico)"   # sigla fica


def test_alerta_carbamazepina_com_acento():
    [a] = alertas_cbz({"fenitoina"})
    assert a.codigo == "CBZ_INTERACAO_FENITOINA"   # código interno continua sem acento
    assert a.mensagem.startswith("Fenitoína:")


def test_alerta_valproato_com_acento_sem_repeticao():
    [a] = alertas_vpa({"aine"})
    assert a.nivel is Nivel.ATENCAO
    assert a.mensagem == "AINE (anti-inflamatório não esteroide): desloca o valproato da albumina."
