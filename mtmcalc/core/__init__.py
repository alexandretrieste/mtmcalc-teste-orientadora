"""Núcleo de cálculo farmacocinético.

Regras deste pacote:
- Python puro, sem dependência de interface.
- Toda função clínica cita sua referência e seu requisito na docstring.
- Entradas fisicamente impossíveis geram ValueError; alertas de faixa
  clínica ficam numa camada separada.
"""
