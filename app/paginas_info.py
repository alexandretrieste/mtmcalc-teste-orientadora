"""Páginas informativas da interface: fórmulas, referências e versões.

Só apresentação. Fórmulas e referências são lidas do próprio núcleo (docstrings
e constantes REF_), para que a tela mostre o que o código usa.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import streamlit as st

import mtmcalc.core as nucleo
from mtmcalc import __version__


def _modulos():
    for info in pkgutil.iter_modules(nucleo.__path__):
        if not info.name.startswith("_"):
            yield importlib.import_module(f"mtmcalc.core.{info.name}")


def funcoes_clinicas() -> list[tuple[str, str, str]]:
    """(módulo, nome, docstring) de cada função do núcleo com 'Requisito:' na docstring."""
    itens = []
    for mod in _modulos():
        for nome, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__:
                continue
            doc = inspect.getdoc(fn) or ""
            if "Requisito:" in doc:
                itens.append((mod.__name__.split(".")[-1], nome, doc))
    return sorted(itens)


def referencias() -> list[tuple[str, set[str]]]:
    """Citações (constantes REF_ do núcleo) e os módulos que as usam."""
    refs: dict[str, set[str]] = {}
    for mod in _modulos():
        for nome, valor in vars(mod).items():
            if nome.startswith("REF_") and isinstance(valor, str):
                refs.setdefault(valor, set()).add(mod.__name__.split(".")[-1])
    return sorted(refs.items(), key=lambda kv: kv[0])


def pagina_formulas() -> None:
    st.header("Fórmulas")
    st.caption("Geradas das docstrings do núcleo de cálculo: a fórmula mostrada é a que o código usa.")
    por_modulo: dict[str, list[tuple[str, str]]] = {}
    for modulo, nome, doc in funcoes_clinicas():
        por_modulo.setdefault(modulo, []).append((nome, doc))
    for modulo, funcoes in por_modulo.items():
        with st.expander(f"{modulo} ({len(funcoes)})"):
            for nome, doc in funcoes:
                st.markdown(f"**`{nome}`**")
                st.code(doc, language=None)


def pagina_referencias() -> None:
    st.header("Referências")
    st.caption("Citações completas usadas nos alertas e nas fórmulas do núcleo.")
    for ref, modulos in referencias():
        st.markdown(f"- {ref}")
        st.caption("Usada em: " + ", ".join(sorted(modulos)))


def pagina_versoes() -> None:
    st.header("Versões")
    st.markdown(f"Versão atual: **{__version__}**.")
    st.info("O histórico de mudanças começa na versão 1.0.0, a primeira publicação.")
