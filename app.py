# -*- coding: utf-8 -*-
"""
Dashboard - Monitoramento e Previsão da Demanda Hospitalar do SUS em Chapecó (2015-2025)
ABEX VI: Projeto Integrado III - Trabalho Final (AV2)
Integrantes: Arthur Bonetti; Pedro Henrique Gasparetto; Matheus Valdameri Bichara; Murilo Schneider

Executar localmente:  streamlit run app.py
Os dados vêm de data/ (cópia da pasta Base_Final, gerada pelo notebook de análise).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
AZUL, LARANJA, LIMITE, CINZA, TINTA, TINTA2 = "#2a6fb0", "#c9762b", "#dc3c3d", "#8a8a8a", "#191919", "#666666"
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
LIMITE_OCUP = 85.0

st.set_page_config(page_title="Demanda Hospitalar SUS - Chapecó", page_icon=":material/local_hospital:", layout="wide")
st.markdown("""
<style>
 .block-container {padding-top: 1.6rem; padding-bottom: 1rem; max-width: 1300px;}
 [data-testid="stMetricValue"] {font-size: 1.65rem;}
 [data-testid="stMetricLabel"] p {font-size: .85rem; color: #555;}
 h1 {font-size: 1.6rem !important;} h3 {font-size: 1.1rem !important; margin-top: .4rem;}
 .nota {color:#666; font-size:.82rem;}
 .kpi {padding:.2rem 0 .4rem 0;}
 .kpi .rot {font-size:.85rem; color:#555; margin-bottom:.1rem;}
 .kpi .val {font-size:1.75rem; font-weight:600; color:#191919; line-height:1.2; font-variant-numeric: tabular-nums;}
 .kpi .obs {font-size:.8rem; color:#666; margin-top:.15rem;}
 .kpi .obs.alerta {color:#b3261e;} .kpi .obs.ok {color:#1f6b45;}
 .kpi.hero .rot {font-size:.9rem; color:#333; font-weight:600;}
 .kpi.hero .val {font-size:2.6rem; font-weight:700; letter-spacing:-.01em;}
 .kpi.hero .obs {font-size:.85rem;}
 .kpi.apoio .val {font-size:1.45rem;}
 .kpi.apoio .rot, .kpi.apoio .obs {white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
 .kpis-gap {height:.6rem;}
 .sub-sidebar {color:#555; font-size:.92rem; margin-top:-.6rem; margin-bottom:.9rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def carregar():
    fato = pd.read_csv(DATA / "fato_mensal_chapeco.csv", dtype={"competencia": str})
    fato["data"] = pd.to_datetime(fato["competencia"], format="%Y%m")
    reg = pd.read_csv(DATA / "dim_municipios_regional.csv", dtype={"cod_municipio": str})
    prev = pd.read_csv(DATA / "ml_previsoes_teste.csv", dtype={"competencia": str})
    prev["data"] = pd.to_datetime(prev["competencia"], format="%Y%m")
    met = pd.read_csv(DATA / "ml_metricas_teste.csv")
    p26 = pd.read_csv(DATA / "ml_previsao_2026.csv", dtype={"competencia": str})
    p26["data"] = pd.to_datetime(p26["competencia"], format="%Y%m")
    return fato, reg, prev, met, p26


fato, reg, prev, met, p26 = carregar()


def layout(fig, h=340, titulo=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if titulo else 10, b=10), template="plotly_white",
                      title=dict(text=titulo, font=dict(size=14, color=TINTA), x=0, xanchor="left") if titulo else None,
                      legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11, color=TINTA2)),
                      hovermode="x unified", font=dict(family="Inter, Segoe UI, sans-serif", color=TINTA2))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor="#e7e7e7", zeroline=False)
    return fig


def kpi(col, rotulo, valor, obs="", estado="", hero=False):
    """Cartão de KPI sem seta de variação: a observação diz a comparação por extenso.
    estado: 'alerta' (acima do limite) ou 'ok' (dentro da meta); vazio = neutro."""
    col.markdown(f"<div class='kpi {'hero' if hero else 'apoio'}'><div class='rot'>{rotulo}</div><div class='val'>{valor}</div>"
                 f"<div class='obs {estado}'>{obs}</div></div>", unsafe_allow_html=True)


def br(v, casas=1):
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ------------------------------------------------------------------ navegação e filtros
PAGINAS = ["1. Visão geral", "2. Sazonalidade", "3. Regional", "4. Previsão (Machine Learning)", "5. Sobre os dados"]
qp = st.query_params.get("pagina")
idx = int(qp) - 1 if qp and qp.isdigit() and 1 <= int(qp) <= len(PAGINAS) else 0
with st.sidebar:
    st.markdown("### Demanda hospitalar SUS")
    st.markdown("<div class='sub-sidebar'>Chapecó (SC), 2015-2025</div>", unsafe_allow_html=True)
    pagina = st.radio("Página", PAGINAS, index=idx)
    st.divider()
    st.markdown("**Filtros**")
    anos = st.slider("Período (anos)", 2015, 2025, (2015, 2025))
    sem2021 = st.toggle("Excluir 2021 (pandemia)", value=False,
                        help="2021 é um choque atípico: a ocupação chegou a 142% e a mortalidade dobrou.")
    st.divider()

f = fato[fato["ano"].between(*anos)]
if sem2021:
    f = f[f["ano"] != 2021]

# ================================================================== 1. VISÃO GERAL
if pagina == PAGINAS[0]:
    st.title("Os leitos SUS de Chapecó operam perto do limite: metade dos meses passou de 85% de ocupação")
    st.markdown(f"<span class='nota'>Período selecionado: {anos[0]}-{anos[1]}"
                f"{' (sem 2021)' if sem2021 else ''} · {len(f)} meses · ocupação estimada = leitos ocupados por dia "
                f"(dias de permanência ÷ dias do mês) ÷ leitos SUS no CNES</span>", unsafe_allow_html=True)
    ult = fato.iloc[-1]
    c = st.columns([1.55, 1, 1, 1, 1], gap="medium")   # um número em destaque, os demais de apoio
    ocup = f["ocupacao_pct"].mean()
    dif = ocup - LIMITE_OCUP
    leitos_24 = int(fato.loc[fato["competencia"] == "202412", "leitos_sus"].iloc[0])
    kpi(c[0], "Ocupação estimada média", f"{br(ocup)}%",
        f"{br(abs(dif))} p.p. {'acima' if dif > 0 else 'abaixo'} do limite de 85%", "alerta" if dif > 0 else "", hero=True)
    kpi(c[1], "Meses acima de 85%", f"{int(f['acima_limite_85'].sum())} de {len(f)}",
        f"{br(f['acima_limite_85'].mean() * 100)}% do período")
    kpi(c[2], "Leitos ocupados por dia", br(f["leitos_ocupados_dia"].mean(), 0), "média do período")
    kpi(c[3], "Mortalidade hospitalar", f"{br(f['obitos'].sum() / f['internacoes'].sum() * 100, 2)}%",
        "mediana sem 2021: 4,32%")
    kpi(c[4], "Leitos SUS (dez/2025)", str(int(ult["leitos_sus"])), f"eram {leitos_24} em dez/2024")
    st.markdown("<div class='kpis-gap'></div>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_scatter(x=f["data"], y=f["ocupacao_pct"], name="Ocupação mensal", line=dict(color=AZUL, width=1),
                    opacity=.55, hovertemplate="%{y:.1f}%")
    fig.add_scatter(x=f["data"], y=f["ocupacao_media_3m"], name="Média móvel de 3 meses",
                    line=dict(color=AZUL, width=2.5), hovertemplate="%{y:.1f}%")
    ac = f[f["acima_limite_85"]]
    fig.add_scatter(x=ac["data"], y=ac["ocupacao_pct"], mode="markers", name="Acima de 85%",
                    marker=dict(color=LIMITE, size=8, line=dict(color="white", width=2)), hoverinfo="skip")
    fig.add_scatter(x=[f["data"].min(), f["data"].max()], y=[LIMITE_OCUP] * 2, mode="lines",
                    name="Limite operacional (85%)", line=dict(color=LIMITE, dash="dash", width=1.5), hoverinfo="skip")
    fig.update_yaxes(title="Ocupação estimada (%)", ticksuffix="%")
    st.plotly_chart(layout(fig, 360, "Ocupação estimada dos leitos SUS por mês"), use_container_width=True)

    a, b = st.columns([1.1, 1])
    with a:
        anual = f.groupby("ano").agg(int=("internacoes", "sum"), meses=("acima_limite_85", "sum"),
                                     ocup=("ocupacao_pct", "mean")).reset_index()
        fig = go.Figure(go.Bar(x=anual["ano"], y=anual["meses"], marker_color=AZUL, marker_cornerradius=4,
                               text=anual["meses"], textposition="outside", hovertemplate="%{y} meses acima de 85%"))
        fig.update_yaxes(title="meses", range=[0, 12.5])
        st.plotly_chart(layout(fig, 280, "Meses por ano com ocupação acima de 85%"), use_container_width=True)
    with b:
        fig = go.Figure(go.Bar(x=anual["ano"], y=anual["int"], marker_color=AZUL, marker_cornerradius=4,
                               hovertemplate="%{y:,.0f} internações"))
        fig.update_yaxes(title="internações")
        st.plotly_chart(layout(fig, 280, "Internações SUS no ano (hospitais de Chapecó)"), use_container_width=True)
    st.markdown("<span class='nota'>Leitura: os excessos acima de 85% se repetem quase todo ano, e não só na "
                "pandemia. A ocupação é uma estimativa: o SIH/SUS registra os dias de permanência no mês da alta, "
                "por isso alguns meses passam de 100%. Use a média móvel de 3 meses para decidir.</span>",
                unsafe_allow_html=True)

# ================================================================== 2. SAZONALIDADE
elif pagina == PAGINAS[1]:
    st.title("A demanda tem calendário: o inverno (jun-out) pressiona os leitos, abril e dezembro aliviam")
    base = f if sem2021 else f[f["ano"] != 2021]
    st.markdown(f"<span class='nota'>Índice sazonal = média do mês do calendário ÷ média geral do período "
                f"({anos[0]}-{anos[1]}, sempre sem 2021 para não contaminar o inverno com o choque pandêmico). "
                f"1,00 = mês médio.</span>", unsafe_allow_html=True)
    medida = st.segmented_control("Medida", ["Internações", "Leitos ocupados por dia"], default="Leitos ocupados por dia")
    col = "internacoes" if medida == "Internações" else "leitos_ocupados_dia"
    ind = base.groupby("mes")[col].mean() / base[col].mean()
    cores = [LARANJA if v >= 1 else AZUL for v in ind.values]
    fig = go.Figure(go.Bar(x=MESES, y=ind.values - 1, base=1, marker_color=cores, marker_cornerradius=4,
                           text=[br(v, 2) for v in ind.values], textposition="outside",
                           hovertemplate="%{x}: índice %{text}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=CINZA, width=1))
    fig.update_yaxes(title="índice sazonal", range=[min(ind) - .04, max(ind) + .05])
    st.plotly_chart(layout(fig, 320, f"Índice sazonal - {medida.lower()} (laranja = acima do mês médio)"),
                    use_container_width=True)

    a, b = st.columns([1.35, 1])
    with a:
        hm = f.pivot_table(index="ano", columns="mes", values="ocupacao_pct")
        fig = go.Figure(go.Heatmap(z=hm.values, x=MESES, y=hm.index.astype(str), colorscale=[
            [0, "#f2f7fd"], [.45, "#9dc8f7"], [.7, "#2370cd"], [1, "#0e3d7e"]], zmin=60, zmax=115,
            colorbar=dict(title="%", ticksuffix="%", thickness=12), xgap=2, ygap=2,
            hovertemplate="%{y} %{x}: %{z:.1f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(layout(fig, 360, "Ocupação estimada por ano e mês"), use_container_width=True)
    with b:
        cont = f.groupby("mes")["acima_limite_85"].sum()
        fig = go.Figure(go.Bar(x=MESES, y=cont.values, marker_color=AZUL, marker_cornerradius=4,
                               hovertemplate="%{x}: %{y} meses acima de 85%<extra></extra>"))
        fig.update_yaxes(title="nº de meses")
        st.plotly_chart(layout(fig, 360, "Quantas vezes cada mês passou de 85%"), use_container_width=True)
    st.markdown("<span class='nota'>Decisão apoiada: planejar escala de equipes, leitos extras e cirurgias "
                "eletivas para concentrar folga entre junho e outubro; abril e dezembro são as melhores janelas "
                "para manutenção e mutirões eletivos.</span>", unsafe_allow_html=True)

# ================================================================== 3. REGIONAL
elif pagina == PAGINAS[2]:
    st.title("Chapecó lidera em volume pelo porte, mas está na mediana regional quando se divide pela população")
    ano_r = st.segmented_control("Ano", [2024, 2025], default=2025)
    r = reg[reg["ano"] == ano_r].sort_values("internacoes_por_1000_hab")
    a, b = st.columns(2)
    with a:
        rr = r.sort_values("internacoes")
        fig = go.Figure(go.Bar(y=rr["municipio"], x=rr["internacoes"], orientation="h", marker_cornerradius=4,
                               marker_color=[LARANJA if m == "Chapecó" else AZUL for m in rr["municipio"]],
                               hovertemplate="%{y}: %{x:,.0f} internações<extra></extra>"))
        fig.update_xaxes(title="internações no ano")
        layout(fig, 340, f"Volume bruto de internações SUS, {ano_r}")
        fig.update_layout(margin=dict(t=64), title=dict(y=0.97, yanchor="top"))   # alinhado ao gráfico ao lado
        st.plotly_chart(fig, use_container_width=True)
    with b:
        med = r["internacoes_por_1000_hab"].median()
        pos = list(range(len(r)))            # eixo numérico: permite desenhar a mediana só entre as barras
        fig = go.Figure(go.Bar(y=pos, x=r["internacoes_por_1000_hab"], orientation="h", width=0.62, showlegend=False,
                               marker_cornerradius=4, customdata=r["municipio"],
                               marker_color=[LARANJA if m == "Chapecó" else AZUL for m in r["municipio"]],
                               hovertemplate="%{customdata}: %{x:.1f} por 1.000 hab.<extra></extra>"))
        # Mediana: fio cinza contínuo que some só onde uma barra passa da mediana (efeito de linha atrás das barras)
        h = 0.31                                   # metade da largura da barra
        topo = len(r) - 0.35
        cortes = [(k - h, k + h) for k, v in enumerate(r["internacoes_por_1000_hab"]) if v > med + 0.05]
        ys, xs, ini = [], [], -0.6
        for a, b in cortes:
            ys += [ini, a, None]; xs += [med, med, None]; ini = b
        ys += [ini, topo]; xs += [med, med]
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#7d7d7d", width=1.5), hoverinfo="skip",
                        showlegend=False)
        fig.add_annotation(x=med, y=len(r) - 0.35, yanchor="bottom", xanchor="center", showarrow=False,
                           text=f"mediana regional {br(med)}", font=dict(size=11, color=TINTA2))
        fig.update_yaxes(tickvals=pos, ticktext=list(r["municipio"]), range=[-0.6, len(r) + 0.15],
                         showgrid=False)
        fig.update_xaxes(title="internações por 1.000 habitantes (Censo 2022)")
        layout(fig, 340, f"Internações por 1.000 habitantes, {ano_r}")
        fig.update_layout(margin=dict(t=64), title=dict(y=0.97, yanchor="top"), hovermode="closest")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(r[["municipio", "regiao", "internacoes", "dias_permanencia", "permanencia_media_dias",
                    "populacao_ibge_2022", "internacoes_por_1000_hab"]].sort_values("internacoes", ascending=False)
                 .rename(columns={"municipio": "Município", "regiao": "Região", "internacoes": "Internações",
                                  "dias_permanencia": "Dias de permanência", "permanencia_media_dias": "Perm. média (dias)",
                                  "populacao_ibge_2022": "População (2022)", "internacoes_por_1000_hab": "Por 1.000 hab."}),
                 hide_index=True, use_container_width=True)
    st.markdown("<span class='nota'>Joaçaba (Hospital Universitário Santa Terezinha) tem a maior taxa por "
                "habitante; o salto de 2025 deve ser confirmado na fonte. O saldo de 'pacientes de fora' da série "
                "mensal mede invasão − evasão, e não o fluxo bruto (ver página 5).</span>", unsafe_allow_html=True)

# ================================================================== 4. PREVISÃO
elif pagina == PAGINAS[3]:
    st.title("Previsão com 3 a 6 meses de antecedência: o modelo erra 25-37% menos que repetir o último mês")
    c1, c2 = st.columns([1, 1])
    alvo_nome = c1.segmented_control("Alvo", ["Leitos ocupados por dia", "Internações no mês"],
                                     default="Leitos ocupados por dia")
    alvo = "leitos_ocupados_dia" if alvo_nome.startswith("Leitos") else "internacoes"
    h = c2.segmented_control("Horizonte (meses à frente)", [1, 3, 6], default=3)
    m = met[(met["alvo"] == alvo) & (met["h"] == h)]
    esc = m[m["escolhido_cv"]].iloc[0]
    pers = m[m["modelo"] == "Persistência"].iloc[0]
    mm12 = m[m["modelo"] == "Média móvel 12m"].iloc[0]
    sar = m[m["modelo"] == "SARIMAX"].iloc[0]
    un = "leitos/dia" if alvo.startswith("leitos") else "internações"
    k = st.columns([1.55, 1, 1, 1], gap="medium")
    ganho = (1 - esc["MAE"] / pers["MAE"]) * 100
    kpi(k[0], "Erro médio do modelo (Ridge)", f"{br(esc['MAE'])} {un}",
        f"{br(abs(ganho))}% {'menor' if ganho > 0 else 'maior'} que a persistência", "ok" if ganho > 0 else "", hero=True)
    kpi(k[1], "Persistência", f"{br(pers['MAE'])} {un}", "repete o último mês")
    kpi(k[2], "Média móvel de 12 meses", f"{br(mm12['MAE'])} {un}", f"SARIMAX: {br(sar['MAE'])} {un}")
    kpi(k[3], "MAPE do modelo", f"{br(esc['MAPE'])}%",
        "dentro da meta de 20%" if esc["MAPE"] < 20 else "acima da meta de 20%", "ok" if esc["MAPE"] < 20 else "alerta")

    g = prev[(prev["alvo"] == alvo) & (prev["h"] == h)]
    real = g[g["modelo"] == "Persistência"]
    fig = go.Figure()
    fig.add_scatter(x=real["data"], y=real["real"], name="Real", line=dict(color=TINTA, width=2.5))
    fig.add_scatter(x=real["data"], y=g[g["modelo"] == esc["modelo"]]["previsto"], name="Modelo escolhido (Ridge)",
                    line=dict(color=AZUL, width=2), mode="lines+markers", marker=dict(size=8, line=dict(color="white", width=2)))
    fig.add_scatter(x=real["data"], y=real["previsto"], name="Persistência (baseline)",
                    line=dict(color=LARANJA, width=2, dash="dash"))
    fig.update_yaxes(title=un); fig.update_xaxes(tickformat="%m/%Y")
    st.plotly_chart(layout(fig, 330, f"Teste 2024-2025 - real × previsto com {h} {'mês' if h == 1 else 'meses'} de antecedência"),
                    use_container_width=True)

    a, b = st.columns([1.35, 1])
    with a:
        hist = fato[fato["ano"] >= 2023]
        p = p26[p26["alvo"] == alvo]
        fig = go.Figure()
        fig.add_scatter(x=hist["data"], y=hist[alvo], name="Real", line=dict(color=TINTA, width=2))
        fig.add_scatter(x=pd.concat([p["data"], p["data"][::-1]]), y=pd.concat([p["lim_sup_80"], p["lim_inf_80"][::-1]]),
                        fill="toself", fillcolor="rgba(42,111,176,.18)", line=dict(width=0), name="Faixa de 80%", mode="lines",
                        hoverinfo="skip")
        fig.add_scatter(x=p["data"], y=p["previsto"], name="Previsão 2026", mode="lines+markers",
                        line=dict(color=AZUL, width=2.5), marker=dict(size=8, line=dict(color="white", width=2)))
        if alvo.startswith("leitos"):
            fig.add_scatter(x=pd.concat([hist["data"], p["data"]]),
                            y=pd.concat([hist["leitos_sus"], p["leitos_sus_ref"]]) * .85, name="85% dos leitos SUS", mode="lines",
                            line=dict(color=LIMITE, dash="dash", width=1.5, shape="hv"))
        fig.update_yaxes(title=un); fig.update_xaxes(tickformat="%m/%Y")
        st.plotly_chart(layout(fig, 340, "Previsão para jan-jun/2026 (modelo direto por horizonte)"),
                        use_container_width=True)
    with b:
        p = p26[p26["alvo"] == alvo].copy()
        p["Mês"] = [f"{MESES[d.month - 1]}/{d.year}" for d in p["data"]]
        cols = {"previsto": "Previsto", "lim_inf_80": "Inf. 80%", "lim_sup_80": "Sup. 80%"}
        if alvo.startswith("leitos"):
            cols = {"previsto": "Previsto", "lim_sup_80": "Sup. 80%", "ocupacao_projetada_pct": "Ocup. %",
                    "leitos_para_85pct": "Leitos ≤85%"}
        st.markdown("**Tabela da previsão 2026**")
        tab = p[["Mês"] + list(cols)].rename(columns=cols).copy()
        for c_ in cols.values():
            tab[c_] = tab[c_].map(lambda v: br(v, 0) if "Leitos" in c_ else br(v, 1))
        st.dataframe(tab, hide_index=True, use_container_width=True)
    with st.expander("Comparação de todos os modelos no teste (MAE)"):
        tab = met[met["alvo"] == alvo].pivot_table(index=["tipo", "modelo"], columns="h", values="MAE").round(1)
        tab.columns = [f"h = {c}" for c in tab.columns]
        st.dataframe(tab.sort_values(f"h = {h}"), use_container_width=True)

# ================================================================== 5. SOBRE
else:
    st.title("Sobre os dados, os indicadores e as limitações")
    st.markdown("""
**Pergunta orientadora.** Quantos leitos SUS por dia Chapecó vai precisar nos próximos 3 a 6 meses, e em quais meses a
ocupação deve ultrapassar o limite operacional de 85%?

**Público-alvo.** Direção técnica e de operações do Hospital Regional do Oeste, Secretaria Municipal de Saúde de
Chapecó e equipes de planejamento da macrorregião Oeste (modalidade: dados públicos).

**Fontes (dados públicos, sem identificação de pacientes):**
- SIH/SUS, internações por local de internação (Chapecó) e por residência - TabNet/DATASUS, jan/2015-dez/2025;
- CNES, leitos de internação SUS por especialidade - TabNet/DATASUS;
- IBGE, população do Censo Demográfico 2022 (base regional).

| Indicador | Fórmula | Referência |
|---|---|---|
| I1 Leitos ocupados por dia | dias de permanência ÷ dias do mês | leitos SUS (CNES) |
| I2 Ocupação estimada | I1 ÷ leitos SUS × 100 | limite de 85% |
| I3 Índice sazonal | média do mês ÷ média geral (sem 2021) | 1,00 |
| I4 Mortalidade hospitalar | óbitos ÷ internações × 100 | mediana fora da pandemia (4,32%) |
| I5 Internações por 1.000 hab. | internações ÷ população × 1.000 | mediana regional |
| I6 Erro de previsão (MAPE) | média de \\|real − previsto\\| ÷ real | meta < 20% |

**Limitações.**
1. A ocupação é uma *proxy*: o SIH/SUS registra todos os dias de permanência no mês da alta (faturamento), por isso
   alguns meses passam de 100%. Não substitui um censo diário de leitos.
2. A coluna "pacientes de fora" da série mensal mede o **saldo** (não-residentes atendidos em Chapecó − residentes
   atendidos fora), e não o fluxo bruto, porque a consulta por residência não filtrou o local de internação.
3. Os leitos do CNES são cadastrados; nem todos estão necessariamente operacionais.
4. São 132 meses, com o choque de 2020-2021; meses recentes ainda podem ser retificados no SIH/SUS.
""")
    st.download_button("Baixar a série mensal com indicadores (CSV)", fato.drop(columns=["data"]).to_csv(index=False).encode("utf-8"),
                       "fato_mensal_chapeco.csv", "text/csv")
