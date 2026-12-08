"""Teste da tela: abre cada fármaco e clica em todos os cálculos com os valores de exemplo.

Rodar: .venv/Scripts/python app/teste_interface.py
Falha se algum cálculo lançar exceção não tratada.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

A = str(Path(__file__).resolve().parent / "app.py")
FARMACOS = ["Digoxina", "Fenobarbital", "Carbamazepina", "Ácido valproico", "Vancomicina", "Gentamicina", "Amicacina", "Fenitoína"]
for f in FARMACOS:
    at = AppTest.from_file(A, default_timeout=120).run()
    at.sidebar.radio[0].set_value(f).run()
    assert not at.exception, at.exception
    botoes = [b.key for b in at.button]
    for k in botoes:
        at.button(key=k).click().run()
        assert not at.exception, (f, k, at.exception)
        erros = [e.value for e in at.error if "PROTÓTIPO" not in e.value]
        metr = [(m.label, m.value) for m in at.metric]
        print(f, k, "| erros:", erros, "| métricas:", metr[:8], "| alertas:", len(at.warning)+len(at.info))
for pagina in ["Fórmulas", "Referências", "Versões"]:
    at = AppTest.from_file(A, default_timeout=120).run()
    at.sidebar.radio[0].set_value(pagina).run()
    assert not at.exception, (pagina, at.exception)
    print(pagina, "| títulos:", [h.value for h in at.markdown][:3])
print("OK: todas as telas calcularam sem exceção.")
