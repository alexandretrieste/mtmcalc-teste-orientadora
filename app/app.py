"""Interface do mtmcalc (Streamlit, MVP).

PROTÓTIPO DE PESQUISA — não usar em decisões clínicas reais.

Rodar:  .venv/Scripts/python -m streamlit run app/app.py

A interface só coleta entradas, chama mtmcalc.core e exibe resultados e
alertas. Nenhuma regra clínica mora aqui. Números são digitados e exibidos no
padrão brasileiro (vírgula decimal).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paginas_info  # noqa: E402
from componentes import (PLACEHOLDER_COMEDICACOES, aviso_prototipo, botao, campo_num, carregar_ficha,  # noqa: E402
                         formatar_entrada, ler_coletas, linha_vazia, mostrar_alertas, num, numero_da_tabela,
                         rodape, rotulo, tabela_coletas, tratar_erros)

from mtmcalc.core import (aminoglicosideos, carbamazepina, digoxina, fenitoina, fenobarbital, valproato,  # noqa: E402
                          vancomicina)
from mtmcalc.core import fenobarbital_map, vancomicina_map  # noqa: E402
from mtmcalc.core.funcao_renal import cockcroft_gault, creatinina_umol_para_mg_dl  # noqa: E402
from mtmcalc.core.map_bayesiano import Coleta, Dose  # noqa: E402
from mtmcalc.core.unidades import albumina_g_dl_para_g_l, amonia_ug_dl_para_umol_l, ureia_para_bun_mg_dl  # noqa: E402

st.set_page_config(page_title="mtmcalc — protótipo de pesquisa", page_icon="💊", layout="wide")

SEXOS = {"M": "Masculino", "F": "Feminino"}


# ------------------------------------------------------------------ entradas comuns


def campo_idade(chave: str, padrao: float = 60.0, coluna=None) -> float | None:
    return campo_num("Idade (anos)", chave, padrao, coluna=coluna)


def campo_sexo(chave: str) -> str:
    return st.radio("Sexo", list(SEXOS), format_func=SEXOS.get, horizontal=True, key=chave)


def campo_creatinina(chave: str, rotulo_campo: str = "Creatinina sérica", padrao: float | None = 1.0,
                     permitir_vazio: bool = False) -> float | None:
    c1, c2 = st.columns([2, 1])
    unidade = c2.radio("Unidade", ["mg/dL", "µmol/L"], key=f"{chave}_u", horizontal=True,
                       help="1 mg/dL = 88,42 µmol/L")
    valor = campo_num(f"{rotulo_campo} ({unidade})", chave, None if permitir_vazio else padrao, coluna=c1,
                      obrigatorio=not permitir_vazio)
    if valor is None:
        return None
    return creatinina_umol_para_mg_dl(valor) if unidade == "µmol/L" and valor else valor


def metrica(coluna, rotulo_metrica: str, valor: str) -> None:
    coluna.metric(rotulo_metrica, valor)


def escolha(coluna, rotulo_campo: str, opcoes: list[str], chave: str, manter: bool = False, **kw) -> str | None:
    """Caixa de seleção com rótulos acentuados; devolve o nome interno (ou None em "manter")."""
    opcoes = (["(manter)"] if manter else []) + opcoes
    v = coluna.selectbox(rotulo_campo, opcoes, key=chave, format_func=lambda o: o if o == "(manter)" else rotulo(o),
                         **kw)
    return None if v == "(manter)" else v


def comedicacoes(coluna, nomes, chave: str) -> set[str]:
    return set(coluna.multiselect("Comedicações", sorted(nomes, key=rotulo), key=chave, format_func=rotulo,
                                  placeholder=PLACEHOLDER_COMEDICACOES))


# ------------------------------------------------------------------ digoxina


def pagina_digoxina() -> None:
    st.header("Digoxina")
    st.caption("Só adultos. Concentrações em ng/mL. Peso: IMC ≥ 30 → peso ideal (Devine).")
    with st.expander("Paciente", expanded=True):
        c = st.columns(4)
        idade = campo_idade("dig_idade", 70.0, coluna=c[0])
        with c[1]:
            sexo = campo_sexo("dig_sexo")
        peso = campo_num("Peso (kg)", "dig_peso", 70.0, coluna=c[2])
        altura = campo_num("Altura (cm)", "dig_alt", 170.0, coluna=c[3])
        c = st.columns([2, 1, 1])
        with c[0]:
            creat = campo_creatinina("dig_cr")
        ic = c[1].checkbox("Insuficiência cardíaca moderada a grave", key="dig_ic")
        k = campo_num("K⁺ (mEq/L = mmol/L)", "dig_k", coluna=c[2], obrigatorio=False)
    alvo_padrao = sum(digoxina.FAIXA_ALVO_NG_ML) / 2
    formulacoes = [f.value for f in digoxina.Formulacao]
    aba_ini, aba_aj = st.tabs(["Início (a priori)", "Ajuste por nível"])

    with aba_ini:
        c = st.columns(3)
        form = escolha(c[0], "Formulação", formulacoes, "dig_f")
        tau = campo_num("Intervalo (h)", "dig_tau", 24.0, coluna=c[1])
        alvo = campo_num("Concentração-alvo (ng/mL)", "dig_alvo", alvo_padrao, coluna=c[2])
        if botao("Calcular", "dig_b1"):
            with tratar_erros():
                r = digoxina.calcular_apriori(idade_anos=idade, peso_kg=peso, altura_cm=altura, sexo=sexo,
                                              creatinina_mg_dl=creat, insuficiencia_cardiaca=ic, formulacao=form,
                                              intervalo_h=tau, conc_alvo_ng_ml=alvo, potassio_mmol_l=k)
                _estimativa_digoxina(r.estimativa)
                c = st.columns(2)
                metrica(c[0], "Dose de ataque", f"{num(r.dose_ataque_mcg, 0)} mcg")
                metrica(c[1], f"Manutenção a cada {num(tau, 0)} h", f"{num(r.dose_manutencao_mcg, 0)} mcg")
                mostrar_alertas(r.alertas)

    with aba_aj:
        c = st.columns(4)
        dose = campo_num("Dose atual (mcg)", "dig_d", 125.0, coluna=c[0])
        tau = campo_num("Intervalo atual (h)", "dig_tau2", 24.0, coluna=c[1])
        form = escolha(c[2], "Formulação atual", formulacoes, "dig_f2")
        unidade = c[3].radio("Unidade do nível", ["ng/mL", "nmol/L"], horizontal=True, key="dig_un",
                             help="1 ng/mL = 1,28 nmol/L")
        c = st.columns(4)
        nivel = campo_num(f"Nível medido ({unidade})", "dig_n", 0.4, coluna=c[0])
        horas = campo_num("Horas desde a última dose", "dig_h", 12.0, coluna=c[1])
        dias = campo_num("Dias desde a última mudança de dose", "dig_dias", 14.0, coluna=c[2])
        alvo = campo_num("Concentração-alvo (ng/mL)", "dig_alvo2", alvo_padrao, coluna=c[3])
        c = st.columns(2)
        form_nova = escolha(c[0], "Nova formulação", formulacoes, "dig_fn", manter=True)
        tau_novo = campo_num("Novo intervalo (h)", "dig_tn", coluna=c[1], obrigatorio=False, vazio="manter")
        if botao("Calcular", "dig_b2"):
            with tratar_erros():
                nivel_ng = digoxina.nmol_l_para_ng_ml(nivel) if unidade == "nmol/L" else nivel
                r = digoxina.ajustar_por_nivel(
                    idade_anos=idade, peso_kg=peso, altura_cm=altura, sexo=sexo, creatinina_mg_dl=creat,
                    insuficiencia_cardiaca=ic, dose_atual_mcg=dose, intervalo_atual_h=tau, formulacao_atual=form,
                    conc_medida_ng_ml=nivel_ng, horas_desde_ultima_dose=horas, dias_desde_mudanca=dias,
                    conc_alvo_ng_ml=alvo, formulacao_nova=form_nova, intervalo_novo_h=tau_novo, potassio_mmol_l=k)
                if unidade == "nmol/L":
                    st.caption(f"Nível convertido: {num(nivel_ng, 2)} ng/mL")
                c = st.columns(2)
                metrica(c[0], "CL individual", f"{num(r.cl_l_h, 2)} L/h")
                metrica(c[1], f"Nova dose a cada {num(tau_novo or tau, 0)} h", f"{num(r.dose_mcg, 0)} mcg")
                with st.expander("Estimativa a priori (usada só no critério de equilíbrio)"):
                    _estimativa_digoxina(r.estimativa)
                mostrar_alertas(r.alertas)


def _estimativa_digoxina(e) -> None:
    c = st.columns(7)
    metrica(c[0], "Peso de cálculo", f"{num(e.peso_calculo_kg)} kg")
    metrica(c[1], "ClCr (C-G)", f"{num(e.clcr_ml_min)} mL/min")
    metrica(c[2], "SC (Jusko)", f"{num(e.sa_m2, 2)} m²")
    metrica(c[3], "CL", f"{num(e.cl_l_h, 2)} L/h")
    metrica(c[4], "V", f"{num(e.volume_l, 0)} L")
    metrica(c[5], "t½", f"{num(e.meia_vida_h, 0)} h")
    metrica(c[6], "Equilíbrio", f"{num(e.dias_equilibrio)} dias")


# ------------------------------------------------------------------ fenobarbital


_NOMES_FAIXA_FNB = {"padrao": "Padrão", "srse": "Mal refratário"}


def _rotulo_faixa_fnb(chave: str) -> str:
    minimo, maximo = fenobarbital.FAIXAS_ALVO[chave]
    return f"{_NOMES_FAIXA_FNB.get(chave, chave)}: {num(minimo, 0)}–{num(maximo, 0)} µg/mL"


def _faixa_fnb(coluna, chave: str) -> str:
    return coluna.selectbox("Faixa-alvo", list(fenobarbital.FAIXAS_ALVO), format_func=_rotulo_faixa_fnb, key=chave,
                            help="Mal refratário = estado de mal epiléptico refratário (SRSE).")


def pagina_fenobarbital() -> None:
    st.header("Fenobarbital")
    st.caption("Só adultos (≥ 18 anos). Concentrações em µg/mL.")
    vias = [v.value for v in fenobarbital.Via]
    forms = [f.value for f in fenobarbital.Formulacao]
    aba_at, aba_aj, aba_map = st.tabs(["Dose de ataque", "Ajuste por nível", "Bayesiano (MAP)"])

    with aba_at:
        c = st.columns([1, 1, 1.6, 1])
        idade = campo_idade("fnb_i1", 50.0, coluna=c[0])
        peso = campo_num("Peso (kg)", "fnb_p1", 70.0, coluna=c[1])
        faixa = _faixa_fnb(c[2], "fnb_fx1")
        alvo = campo_num("Concentração-alvo (µg/mL)", "fnb_a1", 20.0, coluna=c[3])
        c = st.columns(4)
        via = escolha(c[0], "Via", vias, "fnb_v1")
        form = escolha(c[1], "Formulação", forms, "fnb_f1")
        atual = campo_num("Nível atual (µg/mL)", "fnb_c1", 0.0, coluna=c[2])
        vd = campo_num("Vd informado (L/kg)", "fnb_vd1", coluna=c[3], obrigatorio=False, vazio="padrão")
        if botao("Calcular", "fnb_b1"):
            with tratar_erros():
                r = fenobarbital.calcular_ataque(idade_anos=idade, peso_kg=peso, conc_alvo_mg_l=alvo, via=via,
                                                 formulacao=form, conc_atual_mg_l=atual, vd_informado_l_kg=vd,
                                                 faixa_alvo=faixa)
                c = st.columns(3)
                metrica(c[0], "Dose de ataque", f"{num(r.dose_mg, 0)} mg")
                metrica(c[1], "Dose por peso", f"{num(r.dose_mg_kg)} mg/kg")
                metrica(c[2], "Vd usado", f"{num(r.vd_l_kg, 2)} L/kg")
                mostrar_alertas(r.alertas)

    with aba_aj:
        c = st.columns([1, 1, 1.6, 1])
        idade = campo_idade("fnb_i2", 50.0, coluna=c[0])
        peso = campo_num("Peso (kg)", "fnb_p2", 70.0, coluna=c[1])
        faixa = _faixa_fnb(c[2], "fnb_fx2")
        alvo = campo_num("Concentração-alvo (µg/mL)", "fnb_a2", 20.0, coluna=c[3])
        c = st.columns(4)
        dose = campo_num("Dose atual (mg)", "fnb_d2", 100.0, coluna=c[0])
        tau = campo_num("Intervalo atual (h)", "fnb_t2", 24.0, coluna=c[1])
        via = escolha(c[2], "Via atual", vias, "fnb_v2", index=vias.index("oral"))
        form = escolha(c[3], "Formulação atual", forms, "fnb_f2")
        c = st.columns(4)
        nivel = campo_num("Nível medido (µg/mL)", "fnb_n2", 12.0, coluna=c[0])
        dias = campo_num("Dias desde a última mudança", "fnb_dias2", 35.0, coluna=c[1])
        via_n = escolha(c[2], "Nova via", vias, "fnb_vn", manter=True)
        form_n = escolha(c[3], "Nova formulação", forms, "fnb_fn", manter=True)
        c = st.columns(3)
        tau_n = campo_num("Novo intervalo (h)", "fnb_tn", coluna=c[0], obrigatorio=False, vazio="manter")
        vd = campo_num("Vd informado (L/kg)", "fnb_vd2", coluna=c[1], obrigatorio=False, vazio="padrão")
        comed = comedicacoes(c[2], fenobarbital.COMEDICACOES_RELEVANTES, "fnb_cm")
        if botao("Calcular", "fnb_b2"):
            with tratar_erros():
                r = fenobarbital.ajustar_por_nivel(
                    idade_anos=idade, peso_kg=peso, dose_atual_mg=dose, intervalo_atual_h=tau, via_atual=via,
                    formulacao_atual=form, conc_medida_mg_l=nivel, dias_desde_mudanca=dias, conc_alvo_mg_l=alvo,
                    via_nova=via_n, formulacao_nova=form_n, intervalo_novo_h=tau_n,
                    vd_informado_l_kg=vd, faixa_alvo=faixa, comedicacoes=comed)
                c = st.columns(3)
                metrica(c[0], "CL individual", f"{num(r.cl_l_h, 3)} L/h")
                metrica(c[1], "t½", f"{num(r.meia_vida_h, 0)} h")
                metrica(c[2], f"Nova dose a cada {num(tau_n or tau, 0)} h", f"{num(r.dose_mg, 0)} mg")
                mostrar_alertas(r.alertas)

    with aba_map:
        st.caption("Prior: Stoschus 2025 (UTI, estado de mal refratário). Informe o **histórico completo** de doses; "
                   "tempos em horas desde a 1ª dose.")
        c = st.columns([1, 1, 1, 1.6])
        idade = campo_idade("fnb_i3", 50.0, coluna=c[0])
        with c[1]:
            sexo = campo_sexo("fnb_s3")
        altura = campo_num("Altura (cm)", "fnb_alt3", 175.0, coluna=c[2])
        faixa = _faixa_fnb(c[3], "fnb_fx3")
        st.markdown("**Doses** (exemplo fictício)")
        exemplo = [(0.0, 1000.0, "iv", "sodico", 5 / 60)] + [(12.0 + 12 * i, 100.0, "oral", "base", None)
                                                             for i in range(10)]
        df = st.data_editor(
            pd.DataFrame([(formatar_entrada(t), formatar_entrada(d), rotulo(v), rotulo(f), formatar_entrada(dur))
                          for t, d, v, f, dur in exemplo],
                         columns=["tempo_h", "dose_mg", "via", "formulacao", "duracao_h"]),
            num_rows="dynamic", key="fnb_doses", width="stretch",
            column_config={
                "tempo_h": st.column_config.TextColumn("Início (h)"),
                "dose_mg": st.column_config.TextColumn("Dose (mg da formulação)"),
                "via": st.column_config.SelectboxColumn("Via", options=[rotulo("iv"), rotulo("oral")],
                                                        required=True),
                "formulacao": st.column_config.SelectboxColumn("Formulação", options=[rotulo(f) for f in forms],
                                                               required=True),
                "duracao_h": st.column_config.TextColumn("Duração da infusão (h, só IV)"),
            })
        st.markdown("**Coletas**")
        df_coletas = tabela_coletas("fnb_coletas", [(48.0, 20.0), (120.0, 24.0)])
        st.markdown("**Nova dose para um vale-alvo**")
        c = st.columns(5)
        vale = campo_num("Vale-alvo (µg/mL)", "fnb_va", 25.0, coluna=c[0])
        tau = campo_num("Intervalo (h)", "fnb_vt", 12.0, coluna=c[1])
        via = escolha(c[2], "Via", ["oral", "iv"], "fnb_vv")
        form = escolha(c[3], "Formulação", forms, "fnb_vf")
        dur = campo_num("Duração (h, só IV)", "fnb_vd", coluna=c[4], obrigatorio=False, vazio="não se aplica")
        if botao("Estimar", "fnb_b3"):
            with tratar_erros():
                interno = {rotulo(n): n for n in vias + forms}
                doses = []
                for i, r in enumerate(df.itertuples(), start=1):
                    if linha_vazia(r.tempo_h, r.dose_mg, r.duracao_h):
                        continue
                    if r.via not in interno or r.formulacao not in interno:
                        raise ValueError(f"linha {i} das doses: escolha a via e a formulação")
                    doses.append(fenobarbital_map.DoseFenobarbital(
                        numero_da_tabela(r.tempo_h, "Início", i, ), numero_da_tabela(r.dose_mg, "Dose", i),
                        interno[r.via], interno[r.formulacao],
                        numero_da_tabela(r.duracao_h, "Duração", i, obrigatorio=False)))
                coletas = ler_coletas(df_coletas)
                if not doses or not coletas:
                    raise ValueError("informe ao menos uma dose e uma coleta")
                r = fenobarbital_map.estimar_map_fenobarbital(
                    ficha=carregar_ficha("fenobarbital_stoschus2025.yaml"), idade_anos=idade, sexo=sexo,
                    altura_cm=altura, doses=doses, coletas=coletas, faixa_alvo=faixa)
                c = st.columns(5)
                metrica(c[0], "Peso ideal (Brower)", f"{num(r.ibw_kg)} kg")
                metrica(c[1], "CL individual", f"{num(r.cl_l_h, 3)} L/h")
                metrica(c[2], "V individual", f"{num(r.v_l)} L")
                metrica(c[3], "t½", f"{num(r.meia_vida_h, 0)} h")
                metrica(c[4], "Convergiu", "sim" if r.map.convergiu else "NÃO")
                nova = r.dose_para_vale_mg(vale_alvo_mg_l=vale, intervalo_h=tau, via=via, formulacao=form,
                                           duracao_h=dur)
                st.metric(f"Dose para vale de {num(vale)} µg/mL a cada {num(tau, 0)} h "
                          f"({rotulo(via)}, {rotulo(form).lower()})", f"{num(nova, 0)} mg")
                _curva_1cpt(r.map, coletas)
                mostrar_alertas(r.alertas)


def _curva_1cpt(res, coletas) -> None:
    fim = max([c.tempo_h for c in coletas] + [d.tempo_h for d in res.doses]) * 1.1 + 1
    pontos = [fim * i / 300 for i in range(301)]
    curva = pd.DataFrame({"tempo_h": pontos, "prevista": [res.prever_mg_l(t) for t in pontos]})
    _grafico(curva, coletas)


def _grafico(curva: pd.DataFrame, coletas) -> None:
    obs = pd.DataFrame({"tempo_h": [c.tempo_h for c in coletas], "medida": [c.conc_mg_l for c in coletas]})
    st.markdown("**Concentração prevista (parâmetros individuais) e níveis medidos** — µg/mL × horas")
    st.vega_lite_chart(
        {"config": {"locale": {"number": {"decimal": ",", "thousands": ".", "grouping": [3],
                                          "currency": ["R$", ""]}}},
         "layer": [
             {"data": {"values": curva.to_dict("records")}, "mark": {"type": "line"},
              "encoding": {"x": {"field": "tempo_h", "type": "quantitative", "title": "Tempo (h)"},
                           "y": {"field": "prevista", "type": "quantitative", "title": "Concentração (µg/mL)"}}},
             {"data": {"values": obs.to_dict("records")}, "mark": {"type": "point", "filled": True, "size": 80,
                                                                   "color": "#c0392b"},
              "encoding": {"x": {"field": "tempo_h", "type": "quantitative"},
                           "y": {"field": "medida", "type": "quantitative"},
                           "tooltip": [{"field": "tempo_h", "title": "Tempo (h)", "format": ",.1f"},
                                       {"field": "medida", "title": "Medida (µg/mL)", "format": ",.1f"}]}},
         ]},
        width="stretch")


# ------------------------------------------------------------------ carbamazepina


def pagina_carbamazepina() -> None:
    minimo, completa = carbamazepina.AUTOINDUCAO_MINIMO_DIAS, carbamazepina.AUTOINDUCAO_COMPLETA_DIAS
    ajuda_autoinducao = (f"Autoindução: com menos de {minimo} dias de tratamento o cálculo é recusado; de {minimo} "
                         f"a {completa} dias, é feito com alerta (ILAE 2008).")
    st.header("Carbamazepina", help=ajuda_autoinducao)
    st.caption("Só adultos. Ajuste proporcional pelo nível de **vale**, em µg/mL.")
    c = st.columns(4)
    idade = campo_idade("cbz_i", 40.0, coluna=c[0])
    dose = campo_num("Dose diária atual (mg/dia)", "cbz_d", 800.0, coluna=c[1])
    nivel = campo_num("Nível de vale (µg/mL)", "cbz_n", 5.0, coluna=c[2])
    alvo = campo_num("Concentração-alvo (µg/mL)", "cbz_a", 8.0, coluna=c[3])
    c = st.columns(4)
    inicio = campo_num("Dias desde o início do tratamento", "cbz_ini", 60.0, coluna=c[0], ajuda=ajuda_autoinducao)
    mud = campo_num("Dias desde a última mudança de dose", "cbz_mud", 14.0, coluna=c[1])
    vale = c[2].checkbox("Coleta no vale (antes da próxima dose)", value=True, key="cbz_v")
    comed = comedicacoes(c[3], carbamazepina.COMEDICACOES, "cbz_cm")
    if botao("Calcular", "cbz_b"):
        with tratar_erros():
            r = carbamazepina.ajustar_por_nivel(idade_anos=idade, dose_atual_mg_dia=dose, conc_medida_mg_l=nivel,
                                                conc_alvo_mg_l=alvo, dias_desde_inicio=inicio,
                                                dias_desde_mudanca=mud, coleta_no_vale=vale, comedicacoes=comed)
            c = st.columns(2)
            metrica(c[0], "Nova dose diária", f"{num(r.dose_mg_dia, 0)} mg/dia")
            metrica(c[1], "Idoso (≥ 65)", "sim" if r.idoso else "não")
            mostrar_alertas(r.alertas)


# ------------------------------------------------------------------ valproato


def pagina_valproato() -> None:
    tmin, tmax = valproato.FAIXA_TOTAL_MG_L
    lmin, lmax = valproato.FAIXA_LIVRE_MG_L
    st.header("Ácido valproico", help=(
        f"A nova dose é calculada **só pelo VPA total** (faixa {num(tmin, 0)}–{num(tmax, 0)} µg/mL). "
        f"Se o **VPA livre** medido for informado, ele é comparado com a faixa de {num(lmin, 0)}–{num(lmax, 0)} "
        "µg/mL e gera alerta, mas **não altera a dose calculada**."))
    st.caption("Só adultos. Ajuste proporcional pelo nível **total** de vale, em µg/mL.")
    c = st.columns(4)
    idade = campo_idade("vpa_i", 40.0, coluna=c[0])
    dose = campo_num("Dose diária atual (mg/dia)", "vpa_d", 1000.0, coluna=c[1])
    unidade = c[2].radio("Unidade do nível", ["µg/mL", "µmol/L"], horizontal=True, key="vpa_u",
                         help=f"1 µg/mL = {num(valproato.UMOL_L_POR_MG_L, 2)} µmol/L")
    nivel = campo_num(f"Nível total de vale ({unidade})", "vpa_n", 40.0, coluna=c[3])
    c = st.columns(4)
    alvo = campo_num("Concentração-alvo total (µg/mL)", "vpa_a", 75.0, coluna=c[0])
    mud = campo_num("Dias desde a última mudança de dose", "vpa_mud", 7.0, coluna=c[1])
    vale = c[2].checkbox("Coleta no vale", value=True, key="vpa_v")
    hepato = c[3].checkbox("Hepatopatia crônica", key="vpa_h")
    c = st.columns(4)
    u_alb = c[0].radio("Unidade da albumina", ["g/dL", "g/L"], horizontal=True, key="vpa_alb_u",
                       help="1 g/dL = 10 g/L")
    alb_lido = campo_num(f"Albumina ({u_alb})", "vpa_alb", coluna=c[0], obrigatorio=False)
    tfge = campo_num("TFGe (mL/min/1,73 m²)", "vpa_tfg", coluna=c[1], obrigatorio=False)
    livre = campo_num("VPA livre medido (µg/mL)", "vpa_liv", coluna=c[2], obrigatorio=False, vazio="não medido",
                      ajuda="Só interpretado (alerta); não altera a dose calculada.")
    u_am = c[3].radio("Unidade da amônia", ["µmol/L", "µg/dL"], horizontal=True, key="vpa_am_u",
                      help="1 µg/dL = 0,587 µmol/L (NH₃ 17,031 g/mol; pares do PNCQ 2025)")
    amonia_lida = campo_num(f"Amônia ({u_am})", "vpa_am", coluna=c[3], obrigatorio=False, vazio="não medida")
    c = st.columns([1, 3])
    suspeita = c[0].checkbox("Suspeita de toxicidade", key="vpa_tox")
    comed = comedicacoes(c[1], valproato.COMEDICACOES, "vpa_cm")
    if botao("Calcular", "vpa_b"):
        with tratar_erros():
            nivel_mg_l = valproato.umol_l_para_mg_l(nivel) if unidade == "µmol/L" else nivel
            alb = albumina_g_dl_para_g_l(alb_lido) if u_alb == "g/dL" and alb_lido is not None else alb_lido
            amonia = (amonia_ug_dl_para_umol_l(amonia_lida) if u_am == "µg/dL" and amonia_lida is not None
                      else amonia_lida)
            r = valproato.ajustar_por_nivel(idade_anos=idade, dose_atual_mg_dia=dose, conc_medida_mg_l=nivel_mg_l,
                                            conc_alvo_mg_l=alvo, dias_desde_mudanca=mud, coleta_no_vale=vale,
                                            albumina_g_l=alb, hepatopatia_cronica=hepato,
                                            suspeita_toxicidade=suspeita, tfge_ml_min=tfge,
                                            conc_livre_mg_l=livre, amonia_umol_l=amonia, comedicacoes=comed)
            convertidos = []
            if unidade == "µmol/L":
                convertidos.append(f"nível total {num(nivel_mg_l)} µg/mL")
            if u_alb == "g/dL" and alb is not None:
                convertidos.append(f"albumina {num(alb)} g/L")
            if u_am == "µg/dL" and amonia is not None:
                convertidos.append(f"amônia {num(amonia)} µmol/L")
            if convertidos:
                st.caption("Valores convertidos usados no cálculo: " + "; ".join(convertidos) + ".")
            c = st.columns(2)
            metrica(c[0], "Nova dose diária", f"{num(r.dose_mg_dia, 0)} mg/dia")
            metrica(c[1], "Idoso (≥ 65)", "sim" if r.idoso else "não")
            mostrar_alertas(r.alertas)


# ------------------------------------------------------------------ vancomicina


def _paciente_vanco(prefixo: str, creatinina: bool = True):
    c = st.columns(4)
    idade = campo_idade(f"{prefixo}_i", 60.0, coluna=c[0])
    peso = campo_num("Peso real (kg)", f"{prefixo}_p", 70.0, coluna=c[1])
    altura = campo_num("Altura (cm)", f"{prefixo}_alt", 170.0, coluna=c[2], obrigatorio=False)
    alvo = campo_num("AUC24-alvo (µg·h/mL)", f"{prefixo}_alvo", 500.0, coluna=c[3])
    cr_atual = cr_basal = None
    if creatinina:
        c = st.columns(2)
        with c[0]:
            cr_atual = campo_creatinina(f"{prefixo}_cr", "Creatinina atual")
        with c[1]:
            cr_basal = campo_creatinina(f"{prefixo}_crb", "Creatinina basal", permitir_vazio=True)
    c = st.columns(2)
    nefro = c[0].checkbox("Nefrotóxico concomitante", key=f"{prefixo}_nef")
    instavel = c[1].checkbox("Função renal instável", key=f"{prefixo}_inst")
    return idade, peso, altura, alvo, cr_atual, cr_basal, nefro, instavel


def _resultado_auc(r) -> None:
    c = st.columns(5)
    metrica(c[0], "AUC24", f"{num(r.auc24_mg_h_l, 0)} µg·h/mL")
    metrica(c[1], "Dose diária atual", f"{num(r.dose_diaria_atual_mg, 0)} mg/dia")
    metrica(c[2], "Nova dose diária (alvo)", f"{num(r.dose_diaria_nova_mg, 0)} mg/dia")
    metrica(c[3], "Para AUC 400", f"{num(r.dose_diaria_auc400_mg, 0)} mg/dia")
    metrica(c[4], "Para AUC 600", f"{num(r.dose_diaria_auc600_mg, 0)} mg/dia")


def pagina_vancomicina() -> None:
    st.header("Vancomicina")
    st.caption("Só adultos. AUC24/MIC 400–600 (MIC presumida 1). Concentrações em µg/mL.")
    abas = st.tabs(["Dose de ataque", "Intermitente (pico e vale)", "Infusão contínua", "Hemodiálise",
                    "Clássico × bayesiano"])

    with abas[0]:
        contextos = {"intermitente": "Intermitente (20–35 mg/kg)", "obeso": "Obeso (20–25 mg/kg)",
                     "continua": "Infusão contínua (15–20 mg/kg)"}
        c = st.columns([1, 1, 1.4, 1])
        idade = campo_idade("van_at_i", 60.0, coluna=c[0])
        peso = campo_num("Peso real (kg)", "van_at_p", 70.0, coluna=c[1])
        ctx = c[2].selectbox("Contexto", list(contextos), format_func=contextos.get, key="van_at_c")
        mgkg = campo_num("mg/kg (escolha clínica)", "van_at_mgkg", 25.0, coluna=c[3])
        if botao("Calcular", "van_at_b"):
            with tratar_erros():
                r = vancomicina.calcular_ataque(idade_anos=idade, peso_kg=peso, mg_kg=mgkg, contexto=ctx)
                st.metric("Dose de ataque", f"{num(r.dose_mg, 0)} mg")
                mostrar_alertas(r.alertas)

    with abas[1]:
        st.caption("Tempos contados do **início** da infusão da dose monitorada. Vale do intervalo anterior: "
                   "tempo negativo.")
        idade, peso, altura, alvo, cr, crb, nefro, inst = _paciente_vanco("van_in")
        c = st.columns(4)
        dose = campo_num("Dose (mg)", "van_in_d", 1000.0, coluna=c[0])
        tau = campo_num("Intervalo (h)", "van_in_tau", 12.0, coluna=c[1])
        tinf = campo_num("Tempo de infusão (h)", "van_in_tinf", 1.0, coluna=c[2])
        ndose = campo_num("Nº da dose monitorada", "van_in_n", 4, coluna=c[3], minimo=1, inteiro=True)
        c = st.columns(4)
        pico = campo_num("Pico (µg/mL)", "van_in_pico", 33.3, coluna=c[0])
        tpico = campo_num("Tempo do pico (h)", "van_in_tp", 2.0, coluna=c[1], minimo=None)
        vale = campo_num("Vale (µg/mL)", "van_in_vale", 20.6, coluna=c[2])
        tvale = campo_num("Tempo do vale (h)", "van_in_tv", 11.5, coluna=c[3], minimo=None)
        if botao("Calcular", "van_in_b"):
            with tratar_erros():
                r = vancomicina.ajustar_intermitente(
                    idade_anos=idade, dose_mg=dose, intervalo_h=tau, tempo_infusao_h=tinf, pico_mg_l=pico,
                    tempo_pico_h=tpico, vale_mg_l=vale, tempo_vale_h=tvale, numero_dose_monitorada=int(ndose),
                    auc_alvo_mg_h_l=alvo, nefrotoxico_concomitante=nefro, funcao_renal_instavel=inst,
                    peso_kg=peso, altura_cm=altura, creatinina_basal_mg_dl=crb, creatinina_atual_mg_dl=cr)
                _resultado_auc(r)
                d = r.detalhe
                c = st.columns(3)
                metrica(c[0], "Ke", f"{num(d.ke_h, 3)} h⁻¹")
                metrica(c[1], "Cmax (fim da infusão)", f"{num(d.cmax_mg_l)} µg/mL")
                metrica(c[2], "Cmin (fim do intervalo)", f"{num(d.cmin_mg_l)} µg/mL")
                mostrar_alertas(r.alertas)

    with abas[2]:
        idade, peso, altura, alvo, cr, crb, nefro, inst = _paciente_vanco("van_ct")
        c = st.columns(2)
        dose = campo_num("Dose diária (mg/dia)", "van_ct_d", 2000.0, coluna=c[0])
        css = campo_num("Css em equilíbrio (µg/mL)", "van_ct_css", 20.0, coluna=c[1])
        if botao("Calcular", "van_ct_b"):
            with tratar_erros():
                r = vancomicina.ajustar_continua(
                    idade_anos=idade, dose_diaria_mg=dose, css_mg_l=css, auc_alvo_mg_h_l=alvo,
                    nefrotoxico_concomitante=nefro, funcao_renal_instavel=inst, peso_kg=peso, altura_cm=altura,
                    creatinina_basal_mg_dl=crb, creatinina_atual_mg_dl=cr)
                _resultado_auc(r)
                mostrar_alertas(r.alertas)

    with abas[3]:
        st.caption("Hemodiálise intermitente: interpretação do nível pré-diálise (15–20 µg/mL). CRRT e SLED fora "
                   "do escopo.")
        conc = campo_num("Nível pré-diálise (µg/mL)", "van_hd", 17.0)
        if botao("Interpretar", "van_hd_b"):
            with tratar_erros():
                mostrar_alertas(vancomicina.alertas_pre_dialise(conc))

    with abas[4]:
        _vanco_bayes()


def _vanco_bayes() -> None:
    st.caption("Prior: Colin 2019 (2 compartimentos). Os mesmos pico e vale alimentam o clássico (Pai 2014) e o "
               "bayesiano. Tempos em horas desde a 1ª dose do histórico. Exemplo fictício.")
    idade, peso, altura, alvo, cr, crb, nefro, inst = _paciente_vanco("van_by")
    neo = st.checkbox("Neoplasia hematológica", key="van_by_neo")
    c = st.columns([3, 2])
    with c[0]:
        st.markdown("**Doses** (infusões IV)")
        df = st.data_editor(
            pd.DataFrame([(formatar_entrada(12.0 * i), "1000", "1") for i in range(4)],
                         columns=["tempo_h", "dose_mg", "duracao_h"]),
            num_rows="dynamic", key="van_by_doses", width="stretch",
            column_config={"tempo_h": st.column_config.TextColumn("Início (h)"),
                           "dose_mg": st.column_config.TextColumn("Dose (mg)"),
                           "duracao_h": st.column_config.TextColumn("Duração (h)")})
    with c[1]:
        tau = campo_num("Intervalo (h)", "van_by_tau", 12.0)
        cc = st.columns(2)
        tp = campo_num("Tempo do pico (h)", "van_by_tp", 38.0, coluna=cc[0], minimo=None)
        cp = campo_num("Pico (µg/mL)", "van_by_cp", 33.3, coluna=cc[1])
        tv = campo_num("Tempo do vale (h)", "van_by_tv", 47.5, coluna=cc[0], minimo=None)
        cv = campo_num("Vale (µg/mL)", "van_by_cv", 20.6, coluna=cc[1])
    if botao("Comparar", "van_by_b"):
        with tratar_erros():
            doses = [Dose(numero_da_tabela(r.tempo_h, "Início", i), numero_da_tabela(r.dose_mg, "Dose", i),
                          "iv_infusao", numero_da_tabela(r.duracao_h, "Duração", i))
                     for i, r in enumerate(df.itertuples(), start=1)
                     if not linha_vazia(r.tempo_h, r.dose_mg, r.duracao_h)]
            if not doses:
                raise ValueError("informe ao menos uma dose")
            r = vancomicina_map.comparar_classico_bayesiano(
                dados_ficha=carregar_ficha("vancomicina_colin2019.yaml"), idade_anos=idade, peso_kg=peso,
                creatinina_mg_dl=cr, neoplasia_hematologica=neo, doses=doses, pico=Coleta(tp, cp),
                vale=Coleta(tv, cv), intervalo_h=tau, auc_alvo_mg_h_l=alvo, nefrotoxico_concomitante=nefro,
                funcao_renal_instavel=inst, altura_cm=altura, creatinina_basal_mg_dl=crb)
            st.markdown(f"Dose monitorada: **{r.numero_dose_monitorada}ª**")
            esq, dir_ = st.columns(2)
            with esq:
                st.subheader("Clássico (Pai 2014)")
                st.metric("AUC24 do intervalo monitorado", f"{num(r.classico.auc24_mg_h_l, 0)} µg·h/mL")
                st.metric("Nova dose diária", f"{num(r.classico.dose_diaria_nova_mg, 0)} mg/dia")
                st.caption(f"AUC 400: {num(r.classico.dose_diaria_auc400_mg, 0)} · AUC 600: "
                           f"{num(r.classico.dose_diaria_auc600_mg, 0)} mg/dia")
            with dir_:
                b = r.bayesiano
                st.subheader("Bayesiano (Colin 2019)")
                st.metric("AUC24 em equilíbrio", f"{num(b.auc24_equilibrio_mg_h_l, 0)} µg·h/mL",
                          f"{num(r.diferenca_auc_equilibrio_pct)}% vs. clássico", delta_color="off")
                st.metric("AUC24 do intervalo monitorado", f"{num(r.auc24_bayes_intervalo_monitorado_mg_h_l, 0)} "
                          "µg·h/mL", f"{num(r.diferenca_auc_intervalo_pct)}% vs. clássico", delta_color="off")
                st.metric("Nova dose diária", f"{num(b.dose_diaria_nova_mg, 0)} mg/dia")
                st.caption(f"AUC 400: {num(b.dose_diaria_auc400_mg, 0)} · AUC 600: "
                           f"{num(b.dose_diaria_auc600_mg, 0)} mg/dia · CL {num(b.map.cl_l_h, 2)} L/h · "
                           f"V1 {num(b.map.v1_l)} L · convergiu: {'sim' if b.map.convergiu else 'NÃO'}")
            fim = max(d.tempo_h for d in doses) + tau
            pontos = [fim * i / 400 for i in range(401)]
            _grafico(pd.DataFrame({"tempo_h": pontos, "prevista": [b.map.prever_mg_l(t) for t in pontos]}),
                     [Coleta(tp, cp), Coleta(tv, cv)])
            st.markdown("##### Alertas do clássico")
            mostrar_alertas(r.classico.alertas)
            st.markdown("##### Alertas do bayesiano e da comparação")
            mostrar_alertas(r.bayesiano.alertas + r.alertas)


# ------------------------------------------------------------------ aminoglicosídeos

_EXEMPLO_AMG = {
    # Exemplos fictícios (casos A e B dos testes do núcleo).
    "gentamicina": dict(prefixo="gen", mgkg=7.0, dose=480.0, c1=16.0, c2=4.0, alvo=90.0),
    "amicacina": dict(prefixo="ami", mgkg=25.0, dose=1500.0, c1=60.0, c2=15.0, alvo=64.0),
}


def _populacao_amg(prefixo: str):
    c = st.columns(3)
    idade = campo_idade(f"{prefixo}_pac_i", 50.0, coluna=c[0])
    critico = c[1].checkbox("Paciente crítico (terapia intensiva)", key=f"{prefixo}_pac_uti",
                            help="Usa as faixas da ESICM 2020 para paciente crítico.")
    dialise = c[2].checkbox("Hemodiálise ou terapia renal contínua", key=f"{prefixo}_pac_hd",
                            help="Fora do escopo: o cálculo é recusado.")
    return idade, critico, dialise


def _peso_e_primeira_dose(farmaco: str, ex: dict, idade, critico, dialise) -> None:
    p = ex["prefixo"]
    crianca = idade is not None and idade < aminoglicosideos.IDADE_ADULTO_ANOS
    c = st.columns(4)
    peso = campo_num("Peso real (kg)", f"{p}_pd_p", 70.0, coluna=c[0])
    if crianca:
        st.caption("Criança (1 mês a 18 anos): doses do Children's Health Queensland 2025.")
        obesa = c[1].checkbox("IMC > p95 para a idade", key=f"{p}_pd_p95")
        ideal = campo_num("Peso ideal da curva de crescimento (kg)", f"{p}_pd_ideal", None, coluna=c[2],
                          obrigatorio=False, vazio="não informado (obrigatório se IMC > p95)")
    else:
        altura = campo_num("Altura (cm)", f"{p}_pd_alt", 170.0, coluna=c[1])
        with c[2]:
            sexo = campo_sexo(f"{p}_pd_sexo")
        magro = c[3].checkbox("Usar peso magro (Janmahasatian)", key=f"{p}_pd_lbw",
                              help="Opcional. Padrão: peso real; ajustado (0,4) se IMC ≥ 30.")
    mgkg = campo_num("mg/kg (escolha clínica)", f"{p}_pd_mgkg", ex["mgkg"])
    if botao("Calcular 1ª dose", f"{p}_pd_b"):
        with tratar_erros():
            aminoglicosideos.populacao(idade_anos=idade, paciente_critico=critico, dialise=dialise)
            if crianca:
                pd_ = aminoglicosideos.peso_para_dose_pediatria(peso_kg=peso, obeso_imc_acima_p95=obesa,
                                                               peso_ideal_curva_kg=ideal)
            else:
                pd_ = aminoglicosideos.peso_para_dose_adulto(peso_kg=peso, altura_cm=altura, sexo=sexo,
                                                            usar_peso_magro=magro)
            r = aminoglicosideos.primeira_dose(farmaco=farmaco, idade_anos=idade, paciente_critico=critico,
                                               dialise=dialise, peso_dose_kg=pd_.peso_kg, mg_kg=mgkg)
            c = st.columns(3)
            metrica(c[0], "Peso de dose", f"{num(pd_.peso_kg)} kg")
            metrica(c[1], "Descritor de peso", {"real": "Real", "ajustado": "Ajustado (0,4)",
                                                "magro": "Magro"}[pd_.descritor])
            metrica(c[2], "1ª dose", f"{num(r.dose_mg, 0)} mg")
            mostrar_alertas(pd_.alertas + r.alertas)


def _ajuste_amg(farmaco: str, ex: dict, idade, critico, dialise) -> None:
    p = ex["prefixo"]
    st.caption("Dois níveis **depois do fim da infusão**, tempos contados do **início** da infusão da dose "
               "monitorada. Adulto: 1º 0,5–1 h após o fim da infusão, 2º 6–14 h após o início. Criança: 1,5–2,5 h "
               "e 6–8 h após o início.")
    c = st.columns(4)
    dose = campo_num("Dose (mg)", f"{p}_aj_d", ex["dose"], coluna=c[0])
    tau = campo_num("Intervalo (h)", f"{p}_aj_tau", 24.0, coluna=c[1])
    tinf = campo_num("Tempo de infusão (h)", f"{p}_aj_tinf", 0.5, coluna=c[2])
    primeira = c[3].checkbox("Níveis da 1ª dose", value=True, key=f"{p}_aj_1a",
                             help="Desmarcado: o cálculo supõe equilíbrio (mesmo esquema, função renal estável).")
    c = st.columns(4)
    c1 = campo_num("1º nível (µg/mL)", f"{p}_aj_c1", ex["c1"], coluna=c[0])
    t1 = campo_num("Tempo do 1º nível (h)", f"{p}_aj_t1", 1.0, coluna=c[1])
    c2 = campo_num("2º nível (µg/mL)", f"{p}_aj_c2", ex["c2"], coluna=c[2])
    t2 = campo_num("Tempo do 2º nível (h)", f"{p}_aj_t2", 7.0, coluna=c[3])
    c = st.columns(2)
    if farmaco == "gentamicina":
        alvo = campo_num("AUC24-alvo (µg·h/mL)", f"{p}_aj_alvo", ex["alvo"], coluna=c[0],
                         ajuda="AUC24/MIC 80–100 (paciente crítico 80–120) × MIC.")
    else:
        alvo = campo_num("Pico-alvo (µg/mL)", f"{p}_aj_alvo", ex["alvo"], coluna=c[0],
                         ajuda="Adulto: 8–10 × MIC. Criança: 40–60 (MIC < 4) ou 60–80 (MIC ≥ 4).")
    mic = campo_num("MIC medida (µg/mL)", f"{p}_aj_mic", None, coluna=c[1], obrigatorio=False,
                    vazio=f"MIC padrão {formatar_entrada(aminoglicosideos.MIC_PADRAO_MG_L[farmaco])}")
    if botao("Calcular", f"{p}_aj_b"):
        with tratar_erros():
            r = aminoglicosideos.ajustar(
                farmaco=farmaco, idade_anos=idade, paciente_critico=critico, dialise=dialise, dose_mg=dose,
                intervalo_h=tau, tempo_infusao_h=tinf, conc1_mg_l=c1, tempo1_h=t1, conc2_mg_l=c2, tempo2_h=t2,
                primeira_dose=primeira, alvo=alvo, mic_mg_l=mic)
            pr = r.parametros
            st.markdown("##### Parâmetros do paciente")
            c = st.columns(4)
            metrica(c[0], "Ke", f"{num(pr.ke_h, 3)} h⁻¹")
            metrica(c[1], "Meia-vida", f"{num(pr.meia_vida_h)} h")
            metrica(c[2], "Volume (V)", f"{num(pr.v_l)} L")
            metrica(c[3], "Clearance (CL)", f"{num(pr.cl_l_h, 2)} L/h")
            c = st.columns(4)
            metrica(c[0], "Cmax (fim da infusão)", f"{num(pr.cmax_mg_l)} µg/mL")
            metrica(c[1], "Cmin (fim do intervalo)", f"{num(pr.cmin_mg_l, 2)} µg/mL")
            metrica(c[2], "AUC24 (equilíbrio)", f"{num(pr.auc24_mg_h_l, 0)} µg·h/mL")
            unidade = "µg·h/mL" if r.grandeza_alvo == "auc" else "µg/mL"
            nome = "AUC24" if r.grandeza_alvo == "auc" else "Pico"
            metrica(c[3], f"Faixa-alvo ({nome})",
                    f"{num(r.faixa_alvo[0], 0)}–{num(r.faixa_alvo[1], 0)} {unidade}")
            st.markdown("##### Esquema sugerido")
            rec = r.recomendada
            c = st.columns(4)
            metrica(c[0], "Dose", f"{num(rec.dose_mg, 0)} mg a cada {num(rec.intervalo_h, 0)} h")
            metrica(c[1], "Cmax previsto", f"{num(rec.cmax_mg_l)} µg/mL")
            metrica(c[2], "Vale previsto", f"{num(rec.cmin_mg_l, 2)} µg/mL")
            metrica(c[3], "AUC24 prevista", f"{num(rec.auc24_mg_h_l, 0)} µg·h/mL")
            linhas = [("Alvo escolhido", rec)] + [
                (f"Limite {'inferior' if i == 0 else 'superior'} da faixa", x)
                for i, x in enumerate(r.nos_limites_da_faixa)]
            linhas += [(f"Alvo escolhido, intervalo {num(x.intervalo_h, 0)} h", x) for x in r.candidatos_intervalo]
            st.dataframe(pd.DataFrame(
                [(n, num(x.dose_mg, 0), num(x.intervalo_h, 0), num(x.cmax_mg_l), num(x.cmin_mg_l, 2),
                  num(x.auc24_mg_h_l, 0)) for n, x in linhas],
                columns=["Esquema", "Dose (mg)", "Intervalo (h)", "Cmax (µg/mL)", "Vale (µg/mL)",
                         "AUC24 (µg·h/mL)"]), hide_index=True, width="stretch")
            st.caption("Projeções em equilíbrio, 1 compartimento, mesmo tempo de infusão. Escolha de intervalo "
                       "(24/36/48 h) só no esquema de 1×/dia.")
            mostrar_alertas(r.alertas)


def pagina_aminoglicosideo(farmaco: str) -> None:
    ex = _EXEMPLO_AMG[farmaco]
    st.header(rotulo(farmaco))
    st.caption("Adultos e crianças de 1 mês a 18 anos (neonatos fora). Sawchuk-Zaske com dois níveis. "
               "Concentrações em µg/mL. Exemplos fictícios.")
    idade, critico, dialise = _populacao_amg(ex["prefixo"])
    aba_dose, aba_aj = st.tabs(["Peso e 1ª dose", "Ajuste por 2 níveis"])
    with aba_dose:
        _peso_e_primeira_dose(farmaco, ex, idade, critico, dialise)
    with aba_aj:
        _ajuste_amg(farmaco, ex, idade, critico, dialise)


# ------------------------------------------------------------------ fenitoína

_FONTE_LIVRE = {
    "medida": "Fenitoína livre medida",
    "barra": "Estimada por Barra 2020 (paciente crítico)",
    "winter_tozer": "Estimada por Winter-Tozer (albumina)",
    "padrao": "Fração livre presumida de 10% (sem albumina)",
    "indisponivel": "Indisponível: meça a fenitoína livre",
}


def _ataque_fenitoina() -> None:
    st.caption("Fenitoína **sódica** IV (injetável 50 mg/mL = 46 mg/mL de base). Peso real.")
    c = st.columns(3)
    idade = campo_idade("pht_at_i", 40.0, coluna=c[0])
    peso = campo_num("Peso real (kg)", "pht_at_p", 70.0, coluna=c[1])
    mgkg = campo_num("mg/kg (escolha clínica)", "pht_at_mgkg", 20.0, coluna=c[2],
                     ajuda="Usual 15–20 mg/kg; máximo 1.500 mg (Glauser 2016).")
    if botao("Calcular ataque", "pht_at_b"):
        with tratar_erros():
            r = fenitoina.dose_ataque(idade_anos=idade, peso_kg=peso, mg_kg=mgkg)
            c = st.columns(2)
            metrica(c[0], "Dose de ataque (fenitoína sódica)", f"{num(r.dose_sal_mg, 0)} mg")
            metrica(c[1], "Equivalente em fenitoína base", f"{num(r.dose_base_mg, 0)} mg")
            mostrar_alertas(r.alertas)


def _ajuste_fenitoina() -> None:
    st.caption("Nível em equilíbrio. Dose em mg/dia do **mesmo produto e via** (sem troca de formulação).")
    c = st.columns(4)
    idade = campo_idade("pht_aj_i", 40.0, coluna=c[0])
    peso = campo_num("Peso real (kg)", "pht_aj_p", 70.0, coluna=c[1], obrigatorio=False,
                     ajuda="Usado no ClCr (Cockcroft-Gault) e para comparar o Vmax com 5–9 mg/kg/dia.")
    with c[2]:
        sexo = campo_sexo("pht_aj_sexo")
    mud = campo_num("Dias desde a última mudança de dose", "pht_aj_mud", 14.0, coluna=c[3])
    c = st.columns(4)
    dose = campo_num("Dose diária atual (mg/dia)", "pht_aj_d", 300.0, coluna=c[0])
    unidade = c[1].radio("Unidade dos níveis", ["µg/mL", "µmol/L"], horizontal=True, key="pht_aj_u",
                         help=f"1 µg/mL = {num(fenitoina.UMOL_L_POR_MG_L, 2)} µmol/L (ILAE 2008)")
    total_lido = campo_num(f"Fenitoína total ({unidade})", "pht_aj_t", 8.0, coluna=c[2])
    livre_lido = campo_num(f"Fenitoína livre medida ({unidade})", "pht_aj_l", None, coluna=c[3],
                           obrigatorio=False, vazio="não medida")
    c = st.columns(4)
    critico = c[0].checkbox("Paciente crítico (terapia intensiva)", key="pht_aj_uti")
    dialise = c[1].checkbox("Diálise", key="pht_aj_hd")
    vpa = c[2].checkbox("Valproato concomitante", key="pht_aj_vpa")
    alvo = campo_num("Alvo de fenitoína livre (µg/mL)", "pht_aj_alvo", 1.5, coluna=c[3],
                     ajuda="Faixa 1–2 µg/mL (= total 10–20 com fração livre de 10%).")
    c = st.columns(3)
    u_alb = c[0].radio("Unidade da albumina", ["g/dL", "g/L"], horizontal=True, key="pht_aj_alb_u",
                       help="1 g/dL = 10 g/L")
    alb_lido = campo_num(f"Albumina ({u_alb})", "pht_aj_alb", None, coluna=c[0], obrigatorio=False)
    ureia = campo_num("Ureia (mg/dL)", "pht_aj_ur", None, coluna=c[1], obrigatorio=False,
                      ajuda="Convertida em BUN (× 0,4665) para a equação de Barra 2020.")
    with c[2]:
        cr = campo_creatinina("pht_aj_cr", permitir_vazio=True)
    anterior = st.checkbox("Tenho um nível anterior, em equilíbrio, com outra dose (método de 2 níveis)",
                           key="pht_aj_2n")
    dose_ant = total_ant_lido = None
    if anterior:
        c = st.columns(2)
        dose_ant = campo_num("Dose diária anterior (mg/dia)", "pht_aj_d0", 200.0, coluna=c[0])
        total_ant_lido = campo_num(f"Fenitoína total anterior ({unidade})", "pht_aj_t0", 4.0, coluna=c[1])
    if botao("Calcular", "pht_aj_b"):
        with tratar_erros():
            conv = (lambda v: fenitoina.umol_l_para_mg_l(v) if v is not None and unidade == "µmol/L" else v)
            total, livre, total_ant = conv(total_lido), conv(livre_lido), conv(total_ant_lido)
            alb = alb_lido / 10 if alb_lido is not None and u_alb == "g/L" else alb_lido
            bun = ureia_para_bun_mg_dl(ureia) if ureia is not None else None
            clcr = None
            if cr is not None:
                if peso is None:
                    raise ValueError("para calcular o ClCr informe o peso")
                clcr = cockcroft_gault(idade, peso, cr, sexo)
            r = fenitoina.ajustar(
                idade_anos=idade, dose_mg_dia=dose, total_mg_l=total, dias_desde_mudanca=mud,
                alvo_livre_mg_l=alvo, paciente_critico=critico, dialise=dialise, valproato=vpa,
                clcr_ml_min=clcr, livre_medida_mg_l=livre, albumina_g_dl=alb, bun_mg_dl=bun, peso_kg=peso,
                dose_anterior_mg_dia=dose_ant, total_anterior_mg_l=total_ant)
            usados = []
            if unidade == "µmol/L":
                usados.append(f"total {num(total)} µg/mL")
            if alb is not None and u_alb == "g/L":
                usados.append(f"albumina {num(alb)} g/dL")
            if bun is not None:
                usados.append(f"BUN {num(bun)} mg/dL")
            if clcr is not None:
                usados.append(f"ClCr {num(clcr, 0)} mL/min (Cockcroft-Gault, peso real)")
            if usados:
                st.caption("Valores usados no cálculo: " + "; ".join(usados) + ".")
            st.markdown("##### Fração livre")
            c = st.columns(4)
            metrica(c[0], "Fonte", _FONTE_LIVRE[r.livre.fonte])
            metrica(c[1], "Fenitoína livre", "—" if r.livre.livre_mg_l is None else f"{num(r.livre.livre_mg_l, 2)} µg/mL")
            metrica(c[2], "Fração livre (fu)", "—" if r.livre.fu is None else num(r.livre.fu, 3))
            metrica(c[3], "Alvo total individual", "—" if r.alvo_total_mg_l is None
                    else f"{num(r.alvo_total_mg_l)} µg/mL")
            if r.metodo == "sem_dose":
                st.error("Nova dose não calculada: sem fenitoína livre válida (veja os alertas).", icon="🚫")
            else:
                st.markdown("##### Nova dose (Michaelis-Menten)")
                rotulo_m = "Km populacional (ILAE 2008)" if r.metodo == "um_nivel" else "2 níveis (Vmax e Km do paciente)"
                st.dataframe(pd.DataFrame(
                    [(rotulo_m, num(k), num(v, 0), num(d, 0)) for k, v, d in
                     zip(r.km_mg_l, r.vmax_mg_dia, r.dose_nova_mg_dia)],
                    columns=["Método", "Km (µg/mL)", "Vmax (mg/dia)", "Nova dose (mg/dia)"]),
                    hide_index=True, width="stretch")
                st.caption("Cinética saturável: pequenos aumentos de dose podem gerar grandes aumentos de nível. "
                           "Repita o nível após o novo equilíbrio (7–10 dias ou mais).")
            mostrar_alertas(r.alertas)


def pagina_fenitoina() -> None:
    st.header("Fenitoína")
    st.caption("Só adultos. Faixa total 10–20 µg/mL (livre 1–2). Exemplos fictícios.")
    aba_at, aba_aj = st.tabs(["Dose de ataque", "Ajuste por nível"])
    with aba_at:
        _ataque_fenitoina()
    with aba_aj:
        _ajuste_fenitoina()


# ------------------------------------------------------------------ navegação

PAGINAS = {
    "Digoxina": pagina_digoxina,
    "Fenobarbital": pagina_fenobarbital,
    "Carbamazepina": pagina_carbamazepina,
    "Ácido valproico": pagina_valproato,
    "Vancomicina": pagina_vancomicina,
    "Gentamicina": lambda: pagina_aminoglicosideo("gentamicina"),
    "Amicacina": lambda: pagina_aminoglicosideo("amicacina"),
    "Fenitoína": pagina_fenitoina,
    "Fórmulas": paginas_info.pagina_formulas,
    "Referências": paginas_info.pagina_referencias,
    "Versões": paginas_info.pagina_versoes,
}

aviso_prototipo()
with st.sidebar:
    st.title("mtmcalc")
    st.caption("Calculadora de Monitoramento Terapêutico de Medicamentos")
    escolhido = st.radio("Fármaco", list(PAGINAS))
    st.divider()
PAGINAS[escolhido]()
rodape()
