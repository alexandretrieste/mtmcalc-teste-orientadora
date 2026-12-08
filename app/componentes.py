"""Componentes de tela compartilhados pela interface do mtmcalc.

Só apresentação: nenhuma regra clínica aqui. Toda conta, faixa e alerta vem
de mtmcalc.core.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from mtmcalc import __version__
from mtmcalc.core.alertas import Alerta, Nivel
from mtmcalc.core.formatacao import nome_exibicao
from mtmcalc.core.map_bayesiano import Coleta

PASTA_PRIORS = Path(__file__).resolve().parent.parent / "priors"

AVISO = (
    "**PROTÓTIPO DE PESQUISA — não usar em decisões clínicas reais.** "
    "Software não registrado na ANVISA. Resultados sem validação clínica."
)

_ORDEM = {Nivel.CRITICO: 0, Nivel.ATENCAO: 1, Nivel.INFORMATIVO: 2}
_ROTULO = {Nivel.CRITICO: "Crítico", Nivel.ATENCAO: "Atenção", Nivel.INFORMATIVO: "Informativo"}

PLACEHOLDER_COMEDICACOES = "Selecione as comedicações"


def rotulo(nome: str) -> str:
    """Texto de tela, com acentos, para um nome interno do núcleo (tabela única no núcleo)."""
    return nome_exibicao(nome)


def aviso_prototipo() -> None:
    st.error(AVISO, icon="⚠️")


def rodape() -> None:
    st.divider()
    st.caption(f"mtmcalc {__version__} · {AVISO.replace('**', '')}")


def num(valor: float, casas: int = 1) -> str:
    """Número com vírgula decimal e ponto de milhar (padrão brasileiro)."""
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ------------------------------------------------------------------ números digitados


_NUMERO = re.compile(r"-?\d+(\.\d+)?")


def ler_numero(texto: str | None) -> float | None:
    """Lê um número digitado no padrão brasileiro ("1,25"); aceita também "1.25".

    Vazio → None. Separador de milhar não é aceito: "1.000" é ambíguo (mil ou
    um?) e é recusado em vez de adivinhado.
    """
    t = (texto or "").strip().replace(" ", "")
    if not t:
        return None
    if "," in t and "." in t:
        raise ValueError(f"“{texto}”: não use separador de milhar (escreva 1000 ou 1000,5)")
    if t.count(",") > 1 or t.count(".") > 1:
        raise ValueError(f"“{texto}” não é um número")
    if "." in t and re.fullmatch(r"-?\d{1,3}\.\d{3}", t):
        raise ValueError(f"“{texto}” é ambíguo: use vírgula para decimais (ex.: 1,5) e não use separador de milhar")
    t = t.replace(",", ".")
    if not _NUMERO.fullmatch(t):
        raise ValueError(f"“{texto}” não é um número")
    valor = float(t)
    if not math.isfinite(valor):
        raise ValueError(f"“{texto}” não é um número")
    return valor


def formatar_entrada(valor: float | None) -> str:
    """Valor padrão de um campo, escrito com vírgula e sem separador de milhar."""
    if valor is None:
        return ""
    return f"{valor:g}".replace(".", ",")


_CAMPOS = "_campos_numericos"


def _validar(texto: str | None, obrigatorio: bool, minimo: float | None, inteiro: bool) -> tuple[float | None, str]:
    """(valor, erro). erro vazio = válido."""
    try:
        valor = ler_numero(texto)
    except ValueError as e:
        return None, str(e)
    if valor is None:
        return None, "campo obrigatório" if obrigatorio else ""
    if minimo is not None and valor < minimo:
        return None, f"deve ser ≥ {formatar_entrada(minimo)}"
    if inteiro and not valor.is_integer():
        return None, "deve ser um número inteiro"
    return valor, ""


def campo_num(rotulo_campo: str, chave: str, padrao: float | None = None, *, coluna=None,
              obrigatorio: bool = True, minimo: float | None = 0.0, inteiro: bool = False,
              ajuda: str | None = None, vazio: str = "não informado") -> float | None:
    """Campo numérico que aceita vírgula decimal.

    Opcional: deixar vazio = `vazio` (retorna None). Texto inválido mostra o
    erro logo abaixo do campo e bloqueia o botão de cálculo da página (ver
    `botao`), para que um valor mal digitado nunca vire "não informado".
    """
    alvo = coluna if coluna is not None else st
    rot = rotulo_campo if obrigatorio else f"{rotulo_campo} (opcional)"
    texto = alvo.text_input(rot, value=formatar_entrada(padrao), key=chave, help=ajuda,
                            placeholder="" if obrigatorio else f"vazio = {vazio}")
    st.session_state.setdefault(_CAMPOS, {})[chave] = (rotulo_campo, obrigatorio, minimo, inteiro)
    valor, erro = _validar(texto, obrigatorio, minimo, inteiro)
    if erro:
        alvo.error(erro, icon="✏️")
    return valor


def botao(rotulo_botao: str, chave: str) -> bool:
    """Botão de cálculo. Só devolve True se todos os campos numéricos da página são válidos.

    A página é o prefixo da chave (dig_, fnb_, cbz_, vpa_, van_). A validação
    relê o valor guardado de cada campo, inclusive dos que estão em outras abas.
    """
    if not st.button(rotulo_botao, key=chave, type="primary"):
        return False
    pagina = chave.split("_")[0] + "_"
    problemas = []
    for k, (rot, obrig, minimo, inteiro) in st.session_state.get(_CAMPOS, {}).items():
        if k.startswith(pagina) and k in st.session_state:
            _, erro = _validar(st.session_state[k], obrig, minimo, inteiro)
            if erro:
                problemas.append(f"**{rot}**: {erro}")
    if problemas:
        st.error("Corrija antes de calcular:\n\n- " + "\n- ".join(problemas), icon="✏️")
        return False
    return True


def numero_da_tabela(valor, coluna: str, linha: int, obrigatorio: bool = True) -> float | None:
    """Lê uma célula de tabela editável digitada como texto."""
    texto = None if valor is None or (isinstance(valor, float) and math.isnan(valor)) else str(valor)
    try:
        v = ler_numero(texto)
    except ValueError as e:
        raise ValueError(f"linha {linha}, {coluna}: {e}") from None
    if v is None and obrigatorio:
        raise ValueError(f"linha {linha}, {coluna}: campo obrigatório")
    return v


def linha_vazia(*valores) -> bool:
    return all(v is None or (isinstance(v, float) and math.isnan(v)) or not str(v).strip() for v in valores)


# ------------------------------------------------------------------ alertas e erros


def mostrar_alertas(alertas: list[Alerta]) -> None:
    """Exibe todos os alertas, do mais grave ao informativo, com a referência.

    O código interno de cada alerta (ex.: FNB_ABAIXO) serve à rastreabilidade
    e fica num quadro recolhido, fora do texto clínico.
    """
    if not alertas:
        st.success("Nenhum alerta.")
        return
    st.markdown(f"#### Alertas ({len(alertas)})")
    ordenados = sorted(alertas, key=lambda a: _ORDEM[a.nivel])
    for a in ordenados:
        texto = f"**{_ROTULO[a.nivel]}** — {a.mensagem}\n\n*Ref.: {a.referencia}*"
        if a.nivel == Nivel.CRITICO:
            st.error(texto, icon="🛑")
        elif a.nivel == Nivel.ATENCAO:
            st.warning(texto, icon="⚠️")
        else:
            st.info(texto, icon="ℹ️")
    with st.expander("Códigos internos dos alertas (rastreabilidade)"):
        st.caption("Identificadores usados na documentação técnica do software; não têm significado clínico.")
        st.markdown("\n".join(f"- `{a.codigo}` — {_ROTULO[a.nivel]}" for a in ordenados))


@contextmanager
def tratar_erros():
    """Erros de entrada do núcleo (ValueError, TypeError) aparecem como mensagem, sem travar a tela."""
    try:
        yield
    except (ValueError, TypeError) as e:
        st.error(f"Cálculo recusado: {e}", icon="🚫")


def carregar_ficha(nome_arquivo: str) -> dict:
    return yaml.safe_load((PASTA_PRIORS / nome_arquivo).read_text(encoding="utf-8"))


def tabela_coletas(chave: str, exemplo: list[tuple[float, float]], unidade: str = "µg/mL") -> pd.DataFrame:
    """Tabela editável de coletas (texto, aceita vírgula). Ler com `ler_coletas`."""
    return st.data_editor(
        pd.DataFrame([(formatar_entrada(t), formatar_entrada(c)) for t, c in exemplo], columns=["tempo_h", "conc"]),
        num_rows="dynamic", key=chave, width="stretch",
        column_config={
            "tempo_h": st.column_config.TextColumn("Tempo da coleta (h)", help="Horas desde a 1ª dose do histórico"),
            "conc": st.column_config.TextColumn(f"Concentração ({unidade})"),
        },
    )


def ler_coletas(df: pd.DataFrame) -> list[Coleta]:
    coletas = []
    for i, r in enumerate(df.itertuples(), start=1):
        if linha_vazia(r.tempo_h, r.conc):
            continue
        coletas.append(Coleta(numero_da_tabela(r.tempo_h, "Tempo", i), numero_da_tabela(r.conc, "Concentração", i)))
    return coletas
