"""Leitura e validação das fichas de prior PopPK (arquivos YAML em priors/).

Uso no terminal:
    python -m mtmcalc.priors priors/

Cada ficha recebe dois tipos de apontamento:
- ERRO: estrutura inválida (campo com valor fora das opções, referência a
  parâmetro inexistente etc.). Precisa ser corrigido.
- PENDÊNCIA: campo obrigatório ainda vazio (null). Normal em fichas com
  status "rascunho".

Regras de status:
- rascunho  -> pode ter pendências.
- revisado  -> sem pendências.
- validado  -> sem pendências e com conferência registrada (ficha.conferido_por).
  Só fichas "validado" podem ser usadas pelo motor bayesiano.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

STATUS = {"rascunho", "revisado", "validado"}
CONTEXTOS = {"uti", "enfermaria", "ambulatorio", "misto", "neonatal", "pediatrico"}
VIAS = {"oral", "iv_infusao", "iv_bolus", "im"}
ABSORCAO = {"primeira_ordem", "ordem_zero", "nenhuma"}
ELIMINACAO = {"linear", "michaelis_menten"}
MATRIZES = {"soro", "plasma", "sangue_total"}
# "especifica": função própria do modelo (ex.: maturação sigmoide), implementada na camada do
# fármaco e descrita em equacao_textual + implementacao (caminho da função).
FORMAS_COVARIAVEL = {"potencia", "linear", "exponencial", "categorica", "especifica"}
RELATO_IIV = {"cv_pct", "omega2", "omega"}
MODELOS_IIV = {"exponencial", "proporcional", "aditivo"}
TIPOS_ERRO = {"aditivo", "proporcional", "combinado", "exponencial"}
RELATO_ERRO_ADITIVO = {"dp", "variancia"}
RELATO_ERRO_PROPORCIONAL = {"cv_pct", "dp", "variancia"}


@dataclass
class Relatorio:
    arquivo: str
    status: str | None = None
    erros: list[str] = field(default_factory=list)
    pendencias: list[str] = field(default_factory=list)

    @property
    def utilizavel(self) -> bool:
        return self.status == "validado" and not self.erros and not self.pendencias


def _obter(dados: dict, caminho: str):
    atual = dados
    for parte in caminho.split("."):
        if not isinstance(atual, dict) or parte not in atual:
            return _AUSENTE
        atual = atual[parte]
    return atual


_AUSENTE = object()


def _exigir(dados, caminho, rel: Relatorio, opcoes: set | None = None,
            numero_positivo=False, prefixo: str = ""):
    rotulo = f"{prefixo}.{caminho}" if prefixo else caminho
    valor = _obter(dados, caminho) if isinstance(dados, dict) else _AUSENTE
    if valor is _AUSENTE:
        rel.erros.append(f"campo ausente: {rotulo}")
        return None
    if valor is None or valor == "" or valor == []:
        rel.pendencias.append(rotulo)
        return None
    # bool é subclasse de int em Python: impede que true/false passe como 1/0
    tipo_errado = isinstance(valor, bool) != any(isinstance(o, bool) for o in (opcoes or ()))
    if opcoes is not None and (valor not in opcoes or tipo_errado):
        rel.erros.append(f"{rotulo}: '{valor}' não é uma opção válida {sorted(opcoes, key=str)}")
    if numero_positivo and (isinstance(valor, bool) or not isinstance(valor, (int, float)) or valor <= 0):
        rel.erros.append(f"{rotulo}: deve ser um número > 0, recebido {valor!r}")
    return valor


def validar(dados: dict, arquivo: str = "<memória>") -> Relatorio:
    """Valida a estrutura de uma ficha de prior PopPK.

    Requisito: RF-PRI-01.
    """
    rel = Relatorio(arquivo=arquivo)
    if not isinstance(dados, dict):
        rel.erros.append("arquivo não contém uma ficha (mapa YAML)")
        return rel

    rel.status = _exigir(dados, "status", rel, STATUS)
    for caminho in ("id", "farmaco", "ficha.preenchido_por", "ficha.data_preenchimento",
                    "referencia.citacao", "referencia.identificador",
                    "referencia.tabela_ou_pagina", "populacao.descricao",
                    "unidades.dose", "unidades.concentracao", "unidades.tempo"):
        _exigir(dados, caminho, rel)
    _exigir(dados, "populacao.contexto", rel, CONTEXTOS)
    _exigir(dados, "populacao.n_pacientes", rel, numero_positivo=True)
    _exigir(dados, "modelo.compartimentos", rel, {1, 2, 3})
    _exigir(dados, "modelo.absorcao", rel, ABSORCAO)
    _exigir(dados, "modelo.eliminacao", rel, ELIMINACAO)
    _exigir(dados, "modelo.matriz", rel, MATRIZES)

    vias = _exigir(dados, "modelo.vias", rel)
    if vias is not None:
        if not isinstance(vias, list):
            rel.erros.append("modelo.vias: deve ser uma lista, ex.: [oral, iv_infusao]")
        else:
            for via in vias:
                if via not in VIAS:
                    rel.erros.append(f"modelo.vias: '{via}' não é uma opção válida {sorted(VIAS)}")

    nomes = _validar_parametros(dados, rel)
    _validar_covariaveis(dados, rel, nomes)
    for bloco in ("variabilidade_interindividual", "variabilidade_interocasiao"):
        _validar_variabilidade(dados, bloco, rel, nomes)
    _validar_erro_residual(dados, rel)

    if rel.status in {"revisado", "validado"} and rel.pendencias:
        rel.erros.append(f"status '{rel.status}' exige ficha sem pendências")
    if rel.status == "validado":
        for caminho in ("ficha.conferido_por", "ficha.data_conferencia"):
            valor = _obter(dados, caminho)
            if valor in (None, "", _AUSENTE):
                rel.erros.append(f"status 'validado' exige {caminho} preenchido")
    return rel


def _lista(dados, caminho, rel: Relatorio, obrigatoria: bool) -> list:
    valor = _obter(dados, caminho)
    if valor is _AUSENTE or valor is None:
        if obrigatoria:
            rel.erros.append(f"campo ausente: {caminho}")
        return []
    if not isinstance(valor, list):
        rel.erros.append(f"{caminho}: deve ser uma lista")
        return []
    return valor


def _validar_parametros(dados, rel: Relatorio) -> set[str]:
    nomes: set[str] = set()
    parametros = _lista(dados, "parametros", rel, obrigatoria=True)
    if not parametros and "parametros" in dados:
        rel.erros.append("parametros: informe ao menos um parâmetro")
    for i, p in enumerate(parametros):
        base = f"parametros[{i}]"
        nome = _exigir(p, "nome", rel, prefixo=base)
        if nome is not None:
            if nome in nomes:
                rel.erros.append(f"{base}.nome: parâmetro '{nome}' repetido")
            nomes.add(nome)
        _exigir(p, "valor", rel, numero_positivo=True, prefixo=base)
        _exigir(p, "unidade", rel, prefixo=base)
        _exigir(p, "fixo", rel, {True, False}, prefixo=base)
        if p.get("fixo") is True and not p.get("origem_se_fixo"):
            rel.pendencias.append(f"{base}.origem_se_fixo")
    return nomes


def _validar_covariaveis(dados, rel: Relatorio, nomes: set[str]) -> None:
    for i, c in enumerate(_lista(dados, "covariaveis", rel, obrigatoria=False)):
        base = f"covariaveis[{i}]"
        alvo = _exigir(c, "parametro", rel, prefixo=base)
        if alvo is not None and alvo not in nomes:
            rel.erros.append(f"{base}.parametro: '{alvo}' não está em parametros")
        _exigir(c, "covariavel", rel, prefixo=base)
        forma = _exigir(c, "forma", rel, FORMAS_COVARIAVEL, prefixo=base)
        _exigir(c, "coeficiente", rel, prefixo=base)
        _exigir(c, "equacao_textual", rel, prefixo=base)
        if forma in {"potencia", "linear"}:
            _exigir(c, "valor_referencia", rel, numero_positivo=True, prefixo=base)
        if forma == "especifica":
            _exigir(c, "implementacao", rel, prefixo=base)


def _validar_variabilidade(dados, bloco: str, rel: Relatorio, nomes: set[str]) -> None:
    obrigatoria = bloco == "variabilidade_interindividual"
    for i, v in enumerate(_lista(dados, bloco, rel, obrigatoria=obrigatoria)):
        base = f"{bloco}[{i}]"
        alvo = _exigir(v, "parametro", rel, prefixo=base)
        if alvo is not None and alvo not in nomes:
            rel.erros.append(f"{base}.parametro: '{alvo}' não está em parametros")
        _exigir(v, "valor", rel, numero_positivo=True, prefixo=base)
        _exigir(v, "relatado_como", rel, RELATO_IIV, prefixo=base)
        _exigir(v, "modelo", rel, MODELOS_IIV, prefixo=base)


def _validar_erro_residual(dados, rel: Relatorio) -> None:
    tipo = _exigir(dados, "erro_residual.tipo", rel, TIPOS_ERRO)
    if tipo in {"aditivo", "combinado"}:
        _exigir(dados, "erro_residual.aditivo.valor", rel, numero_positivo=True)
        _exigir(dados, "erro_residual.aditivo.relatado_como", rel, RELATO_ERRO_ADITIVO)
    if tipo in {"proporcional", "combinado", "exponencial"}:
        _exigir(dados, "erro_residual.proporcional.valor", rel, numero_positivo=True)
        _exigir(dados, "erro_residual.proporcional.relatado_como", rel, RELATO_ERRO_PROPORCIONAL)


def omega2(valor: float, relatado_como: str, modelo: str = "exponencial") -> float:
    """Converte a variabilidade relatada no artigo para variância de eta (omega²).

    - omega2: já é a variância.
    - omega:  desvio-padrão de eta -> eleva ao quadrado.
    - cv_pct: em modelo exponencial, omega² = ln(1 + CV²) (forma exata,
      log-normal). Atenção: muitos artigos relatam "CV%" como
      sqrt(omega²) x 100 (aproximação). A ficha deve registrar qual foi usado;
      na dúvida, conferir no rodapé da tabela do artigo.

    Requisito: RF-PRI-02.
    """
    if relatado_como == "omega2":
        return valor
    if relatado_como == "omega":
        return valor**2
    if relatado_como == "cv_pct":
        cv = valor / 100
        if modelo == "exponencial":
            return math.log(1 + cv**2)
        return cv**2
    raise ValueError(f"relatado_como inválido: {relatado_como!r}")


def carregar(caminho: Path) -> tuple[dict | None, Relatorio]:
    try:
        dados = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        rel = Relatorio(arquivo=str(caminho))
        rel.erros.append(f"YAML inválido: {e}")
        return None, rel
    return dados, validar(dados, str(caminho))


def main(argv: list[str]) -> int:
    pasta = Path(argv[0] if argv else "priors")
    arquivos = sorted(p for p in pasta.glob("*.yaml") if not p.name.startswith("_"))
    if not arquivos:
        print(f"Nenhuma ficha encontrada em {pasta} (arquivos iniciados por '_' são ignorados).")
        return 1
    houve_erro = False
    for arquivo in arquivos:
        _, rel = carregar(arquivo)
        houve_erro |= bool(rel.erros)
        situacao = "PRONTA PARA USO" if rel.utilizavel else "NÃO UTILIZÁVEL AINDA"
        print(f"\n=== {arquivo.name}  [status: {rel.status}]  -> {situacao}")
        for e in rel.erros:
            print(f"  ERRO      {e}")
        for p in rel.pendencias:
            print(f"  PENDENTE  {p}")
        if not rel.erros and not rel.pendencias:
            print("  sem apontamentos")
    return 1 if houve_erro else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
