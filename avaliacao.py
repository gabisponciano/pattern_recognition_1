"""Protocolo de avaliação comum a todos os classificadores (OBS 1 a 4 do TC1).

Os modelos seguem a interface do scikit-learn: fit(X, y) e predict(X), com y codificado em inteiros.
"""
import copy
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RAIZ = Path(__file__).parent
DADOS = RAIZ / "wall+following+robot+navigation+data"
ATRIBUTOS = ["SD_front", "SD_left", "SD_right", "SD_back"]
SPLITS = {"20/80": 0.2, "30/70": 0.3, "50/50": 0.5, "70/30": 0.7, "80/20": 0.8}
RODADAS = 100
TEMPOS = {"t_treino_ms": "Tempo médio de treinamento (ms)", "t_teste_ms": "Tempo médio de teste (ms)"}
STATS = {"mean": "média", "std": "desvio", "max": "máxima", "min": "mínima", "median": "mediana"}


def carregar(processada):
    """Retorna X, y (inteiros) e os nomes das classes."""
    if processada:
        df = pd.read_csv(DADOS / "sensor_readings_4_processed.csv")
    else:
        df = pd.read_csv(DADOS / "sensor_readings_4.data", header=None, names=ATRIBUTOS + ["Class"])
    classes, y = np.unique(df["Class"], return_inverse=True)
    return df[ATRIBUTOS].to_numpy(), y, classes


def separar(y, frac, rng):
    """Divisão estratificada: mesma proporção de cada classe no treino e no teste."""
    tr = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:round(frac * np.sum(y == c))]
                         for c in np.unique(y)])
    return tr, np.setdiff1d(np.arange(len(y)), tr)


def avaliar(modelos, X, y, classes, rodadas=RODADAS, seed=42):
    """Executa `rodadas` treino-teste independentes por split. Na mesma rodada, todos os modelos usam a mesma divisão."""
    rng = np.random.default_rng(seed)
    k = len(classes)
    registros, confusoes = [], {}
    # aquecimento fora da medição: a 1ª chamada paga imports e caches (ex.: threadpoolctl varre as DLLs no Windows).
    # Usa X[tr]/X[te] como a medição (cópias em ordem C, que acionam o mesmo caminho do sklearn) e um rng à parte.
    tr, te = separar(y, 0.5, np.random.default_rng(0))
    for base in modelos.values():
        copy.deepcopy(base).fit(X[tr], y[tr]).predict(X[te])
    for split, frac in SPLITS.items():
        for r in range(rodadas):
            tr, te = separar(y, frac, rng)
            for nome, base in modelos.items():
                modelo = copy.deepcopy(base)
                t0 = time.perf_counter()
                modelo.fit(X[tr], y[tr])
                t1 = time.perf_counter()
                pred = modelo.predict(X[te])
                t2 = time.perf_counter()

                cm = np.bincount(y[te] * k + pred, minlength=k * k).reshape(k, k)
                confusoes[split, nome, r] = cm
                registros.append({
                    "split": split, "modelo": nome, "rodada": r,
                    "acuracia": cm.trace() / cm.sum(),
                    "t_treino_ms": (t1 - t0) * 1e3, "t_teste_ms": (t2 - t1) * 1e3,
                    **dict(zip(classes, cm.diagonal() / cm.sum(axis=1))),  # taxa de acerto por classe
                })
    return pd.DataFrame(registros), confusoes


def _cores(res):
    """Um modelo: azul único. Vários (ordens m do 1-NN): tons de azul, do m menor ao maior."""
    tons = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b"]
    n = res["modelo"].nunique()
    return tons[:n] if n > 1 else ["#2a78d6"]


def _legenda(ax):
    """Legenda fora do gráfico; com um só modelo ela é dispensável."""
    if len(ax.get_legend_handles_labels()[1]) > 1:
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1), title="modelo", frameon=False)
    elif ax.get_legend():
        ax.get_legend().remove()


def tempos(res):
    """OBS 1: média e desvio-padrão dos tempos de treino e de teste (ms), por split e modelo."""
    t = res.rename(columns={"t_treino_ms": "treino (ms)", "t_teste_ms": "teste (ms)"})
    return (t.groupby(["split", "modelo"], sort=False)[["treino (ms)", "teste (ms)"]]
            .agg(["mean", "std"]).rename(columns=STATS))


def grafico_tempos(res):
    """OBS 1: tempo médio de treino e de teste por split (escalas independentes)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained")
    for ax, coluna, titulo in zip(axes, ["t_treino_ms", "t_teste_ms"], ["Treinamento", "Teste"]):
        sns.barplot(res, x="split", y=coluna, hue="modelo", palette=_cores(res), errorbar=None, saturation=1,
                    legend=ax is axes[1], ax=ax)
        if res["modelo"].nunique() == 1:
            ax.bar_label(ax.containers[0], fmt="%.3f", padding=2)
        ax.set(title=f"{titulo} — tempo médio por rodada", xlabel="Separação treino/teste", ylabel="Tempo (ms)")
        _legenda(ax)
    sns.despine(fig)


def estatisticas(res):
    """OBS 2: estatísticas da acurácia por split e modelo."""
    return res.groupby(["split", "modelo"], sort=False)["acuracia"].agg(list(STATS)).rename(columns=STATS)


def matrizes_confusao(res, confusoes, classes, splits=SPLITS):
    """OBS 2: matrizes de confusão da melhor e da pior rodada de cada modelo. Uma figura por split."""
    modelos = res["modelo"].unique()
    for split in splits:
        fig, axes = plt.subplots(len(modelos), 2, figsize=(12, 4.5 * len(modelos)), squeeze=False,
                                 layout="constrained")
        fig.suptitle(f"Separação treino/teste {split}", fontsize=14, fontweight="bold")
        for linha, nome in zip(axes, modelos):
            sub = res[(res["split"] == split) & (res["modelo"] == nome)]
            for ax, (rotulo, i) in zip(linha, [("Melhor", sub["acuracia"].idxmax()),
                                               ("Pior", sub["acuracia"].idxmin())]):
                sns.heatmap(confusoes[split, nome, sub.loc[i, "rodada"]], annot=True, fmt="d", cmap="Blues",
                            cbar=False, xticklabels=classes, yticklabels=classes, ax=ax)
                ax.set(title=f"{nome} | {rotulo} rodada (acc = {sub.loc[i, 'acuracia']:.4f})",
                       xlabel="Predito", ylabel="Real")
                ax.tick_params(axis="x", rotation=20)
                ax.tick_params(axis="y", rotation=0)


METRICAS = {"máxima": ("#1baf7a", "^", "-"), "média": ("#2a78d6", "o", "-"),  # mediana depois da média: fica por cima
             "mediana": ("#eb6834", "s", "--"), "mínima": ("#eda100", "v", "-")}


def grafico_estatisticas(res):
    """OBS 2: todas as estatísticas da acurácia por split num só gráfico (máxima, mediana, média ± desvio, mínima).
    Com vários modelos, um painel por modelo na mesma escala."""
    est, splits = estatisticas(res), list(SPLITS)
    modelos, x = res["modelo"].unique(), range(len(splits))
    ncol = min(len(modelos), 3)
    nlin = -(-len(modelos) // ncol)
    fig, axes = plt.subplots(nlin, ncol, figsize=(9, 4.5) if ncol == 1 else (5 * ncol, 3.6 * nlin), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, nome in zip(axes.flat, modelos):
        e = est.xs(nome, level="modelo").loc[splits]
        for stat, (cor, marcador, estilo) in METRICAS.items():
            ax.plot(x, e[stat], color=cor, marker=marcador, ls=estilo, lw=2, ms=5 if stat == "mediana" else 8,
                    label=stat)
            if stat == "média":
                ax.fill_between(x, e["média"] - e["desvio"], e["média"] + e["desvio"], color=cor, alpha=0.15, lw=0,
                                label="média ± desvio")
        ax.set(title=nome if len(modelos) > 1 else "", xticks=x, xticklabels=splits,
               xlabel="Separação treino/teste", ylabel="Acurácia")
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.flat[len(modelos):]:
        ax.axis("off")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.suptitle("Estatísticas da acurácia em 100 rodadas, por separação treino/teste")
    sns.despine(fig)


def efeito_split(res, stat):
    """OBS 3: gráfico e tabela (modelo × split) de uma estatística da acurácia (um dos valores de STATS)
    ou de um tempo médio (uma das chaves de TEMPOS)."""
    serie = res.groupby(["split", "modelo"])[stat].mean() if stat in TEMPOS else estatisticas(res)[stat]
    tabela = serie.unstack("split").loc[res["modelo"].unique(), list(SPLITS)]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sns.lineplot(tabela.T.reset_index().melt("split"), x="split", y="value", hue="modelo", palette=_cores(res),
                 style="modelo", markers=True, dashes=False, markersize=8, linewidth=2, ax=ax)
    if len(tabela) == 1:
        for x, v in enumerate(tabela.iloc[0]):
            ax.annotate(f"{v:.4f}", (x, v), xytext=(0, 10), textcoords="offset points", ha="center",
                        bbox={"fc": "white", "ec": "none", "pad": 0.5})
        ax.margins(y=0.25)
    rotulo = {"desvio": "Desvio-padrão da acurácia", "mediana": "Mediana da acurácia", **TEMPOS}.get(
        stat, f"Acurácia {stat}")
    ax.set(title=f"{rotulo} por separação treino/teste", xlabel="Separação treino/teste", ylabel=rotulo)
    ax.grid(axis="y", alpha=0.3)
    _legenda(ax)
    sns.despine(fig)
    return tabela


def por_classe(res, classes):
    """OBS 4: estatísticas da taxa de acerto de cada classe, por split e modelo."""
    longo = res.melt(id_vars=["split", "modelo"], value_vars=list(classes), var_name="classe", value_name="acerto")
    return longo.groupby(["classe", "split", "modelo"], sort=False)["acerto"].agg(list(STATS)).rename(columns=STATS)


def grafico_por_classe(res, classes):
    """OBS 4: taxa de acerto média ± desvio por classe (colunas, da mais difícil à mais fácil) e split (linhas).
    Um painel por modelo, todos na mesma escala de cor."""
    ordem = list(res[list(classes)].mean().sort_values().index)
    g = res.groupby(["modelo", "split"], sort=False)[ordem]
    media, desvio = g.mean(), g.std()
    modelos = res["modelo"].unique()
    ncol = min(len(modelos), 3)
    nlin = -(-len(modelos) // ncol)
    fig, axes = plt.subplots(nlin, ncol, figsize=(5.5 * ncol, 3.2 * nlin), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    vmin, vmax = media.to_numpy().min(), media.to_numpy().max()
    for ax, nome in zip(axes.flat, modelos):
        m, s = media.loc[nome], desvio.loc[nome]
        rotulos = m.map("{:.3f}".format) + "\n±" + s.map("{:.3f}".format)
        sns.heatmap(m, annot=rotulos, fmt="", cmap="Blues", vmin=vmin, vmax=vmax, cbar=False, ax=ax)
        ax.set(title=nome, xlabel="", ylabel="split")
        ax.tick_params(axis="x", rotation=20)
        ax.tick_params(axis="y", rotation=0)
    for ax in axes.flat[len(modelos):]:
        ax.axis("off")
    fig.colorbar(axes.flat[0].collections[0], ax=axes, label="taxa de acerto média")
    fig.suptitle("Taxa de acerto por classe (média ± desvio em todas as rodadas)")


def resumo(res, classes):
    """Conclusões numéricas explícitas da avaliação."""
    media = res.groupby(["split", "modelo"], sort=False)["acuracia"].mean()
    (split, modelo), acc = media.idxmax(), media.max()
    print(f"Melhor configuração: {modelo} com split {split} -> acurácia média {acc:.4f}")

    tempos = res.groupby("modelo", sort=False)[["t_treino_ms", "t_teste_ms"]].mean()
    print("\nTempo médio por rodada (ms):")
    for nome, t in tempos.iterrows():
        print(f"  {nome}: treino {t['t_treino_ms']:.3f} | teste {t['t_teste_ms']:.3f}")

    print("\nEfeito do split (acurácia média 20/80 -> 80/20):")
    for nome, s in media.unstack("split").iterrows():
        print(f"  {nome}: {s['20/80']:.4f} -> {s['80/20']:.4f} ({s['80/20'] - s['20/80']:+.4f})")

    acerto = res[list(classes)].mean().sort_values()
    print("\nTaxa de acerto média por classe (todas as rodadas):")
    for classe, v in acerto.items():
        print(f"  {classe}: {v:.4f}")
    print(f"Classe mais fácil: {acerto.index[-1]} | mais difícil: {acerto.index[0]}")


def salvar(res, versao, classificador):
    """Grava os resultados por rodada em resultados/<versao>/<classificador>.csv (usado em comparacao.ipynb)."""
    destino = RAIZ / "resultados" / versao / f"{classificador}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(destino, index=False)


def _tex(v):
    """Formata um rótulo ou valor para LaTeX."""
    if isinstance(v, float):
        return f"{v:.4f}"
    v = re.sub(r"([&%_#$])", r"\\\1", str(v))
    return f"${v}$" if v.startswith("m = ") else v


NOTA_DESTAQUE = {"min": "menor valor de cada coluna", "max": "maior valor de cada coluna",
                 "auto": "melhor valor de cada coluna (maior acurácia; menor desvio-padrão e tempo)"}


def _melhores(tabela, destaque, decimais):
    """Máscara do melhor valor de cada coluna, comparando os valores já arredondados (empates incluídos).
    destaque: "min", "max" ou "auto" (menor para tempos e desvio-padrão, maior para as demais colunas)."""
    t = tabela.round(decimais)
    mascara = []
    for j, col in enumerate(t.columns):
        col = col if isinstance(col, tuple) else (col,)
        menor = destaque == "min" or (destaque == "auto" and any("(ms)" in str(c) or c == "desvio" for c in col))
        s = t.iloc[:, j]
        mascara.append(s.eq(s.min() if menor else s.max()).to_numpy())
    return np.column_stack(mascara)


def salvar_latex(tabela, nome, legenda, pasta, titulo, ajustar=False, destaque=None):
    """Grava a tabela em resultados/latex/<pasta>/<nome>.tex e a devolve para exibição no notebook.
    Requer \\usepackage{booktabs} e, nas tabelas com mais de 40 linhas, \\usepackage{longtable}.
    ajustar=True reduz a tabela à largura do texto (tabelas largas); requer \\usepackage{graphicx}.
    destaque ("min", "max" ou "auto"): melhor valor de cada coluna em negrito."""
    t = tabela
    if t.index.nlevels > 1 and "modelo" in t.index.names and t.index.get_level_values("modelo").nunique() == 1:
        t = t.droplevel("modelo")  # um só modelo: já identificado na legenda
    melhor = _melhores(t, destaque, 4) if destaque else np.zeros(t.shape, bool)
    n_idx = t.index.nlevels
    alinhamento = "l" * n_idx + "r" * t.shape[1]

    indices = ["treino/teste" if n == "split" else _tex(n) for n in t.index.names]
    if t.columns.nlevels == 2:  # cabeçalho agrupado (ex.: treino/teste)
        grupos, inicio, topo, regras = t.columns.get_level_values(0), n_idx + 1, [""] * n_idx, ""
        for g in grupos.unique():
            n = int((grupos == g).sum())
            topo.append(rf"\multicolumn{{{n}}}{{c}}{{{_tex(g)}}}")
            regras += rf"\cmidrule(lr){{{inicio}-{inicio + n - 1}}}"
            inicio += n
        cabecalho = [" & ".join(topo) + r" \\", regras]
    else:
        cabecalho = []
    cabecalho.append(" & ".join(indices + [_tex(c) for c in t.columns.get_level_values(-1)]) + r" \\")

    corpo, anterior = [], None
    for chave, valores, negrito in zip(t.index, t.to_numpy(), melhor):
        chave = chave if isinstance(chave, tuple) else (chave,)
        rotulos = [_tex(c) for c in chave]
        if anterior is not None:
            if n_idx > 1 and chave[0] != anterior[0]:
                corpo.append(r"\midrule")
            for i in range(n_idx - 1):  # não repete os níveis iguais aos da linha anterior
                if chave[:i + 1] == anterior[:i + 1]:
                    rotulos[i] = ""
        celulas = [rf"\textbf{{{_tex(float(v))}}}" if b else _tex(float(v)) for v, b in zip(valores, negrito)]
        corpo.append(" & ".join(rotulos + celulas) + r" \\")
        anterior = chave

    nota = f" Em negrito, o {NOTA_DESTAQUE[destaque]}." if destaque else ""
    legenda = rf"\caption{{{_tex(f'{legenda} ({titulo}).{nota}')}}}"
    rotulo = rf"\label{{tab:{f'{pasta}/{nome}'.replace('/', '-').replace('_', '-')}}}"
    if len(t) > 40:
        linhas = [rf"\begin{{longtable}}{{{alinhamento}}}", legenda + rotulo + r" \\", r"\toprule", *cabecalho,
                  r"\midrule", r"\endfirsthead", r"\toprule", *cabecalho, r"\midrule", r"\endhead",
                  r"\bottomrule", r"\endfoot", *corpo, r"\end{longtable}"]
    else:
        tabular = [rf"\begin{{tabular}}{{{alinhamento}}}", r"\toprule", *cabecalho, r"\midrule", *corpo,
                   r"\bottomrule", r"\end{tabular}"]
        if ajustar:
            tabular = [r"\resizebox{\textwidth}{!}{%", *tabular, "}"]
        linhas = [r"\begin{table}[htbp]", r"\centering", legenda, rotulo, *tabular, r"\end{table}"]
    destino = RAIZ / "resultados" / "latex" / pasta / f"{nome}.tex"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("LaTeX:", destino.relative_to(RAIZ).as_posix())
    return tabela.round(4)


def salvar_tabela_imagem(tabela, nome, titulo, pasta, decimais=3, destaque=None):
    """Desenha a tabela como figura (pronta para colar no relatório) e grava em resultados/tabelas/<pasta>/<nome>.png.
    Colunas com dois níveis: o primeiro vira um cabeçalho agrupado. Índice com vários níveis: uma coluna por nível,
    sem repetir o rótulo do primeiro nível.
    destaque ("min", "max" ou "auto"): melhor valor de cada coluna em negrito."""
    melhor = _melhores(tabela, destaque, decimais) if destaque else None
    n_idx = tabela.index.nlevels
    cab = ["treino/teste" if n == "split" else str(n or "") for n in tabela.index.names]
    cab += [str(c) for c in tabela.columns.get_level_values(-1)]
    corpo, faixa, anterior = [], [], None  # faixa: sombreamento alternado por linha ou por grupo do 1º nível
    for chave, vals in zip(tabela.index, tabela.to_numpy()):
        chave = [str(c) for c in (chave if isinstance(chave, tuple) else (chave,))]
        mesmo_grupo = n_idx > 1 and anterior and chave[0] == anterior[0]
        corpo.append(([""] + chave[1:] if mesmo_grupo else chave) + [f"{v:.{decimais}f}" for v in vals])
        faixa.append(faixa[-1] if mesmo_grupo else (not faixa[-1] if faixa else False))
        anterior = chave
    n_lin = len(corpo) + 1
    colunas = list(zip(cab, *corpo))
    larguras = [1.15 * max(map(len, c)) + 3 for c in colunas[:n_idx]]  # rótulos em negrito
    larguras += [max(map(len, c)) + 3 for c in colunas[n_idx:]]
    total = sum(larguras)

    fig, ax = plt.subplots(figsize=(total * 0.1, 0.32 * (n_lin + 2.5)))
    ax.axis("off")
    topo = n_lin / (n_lin + 1) if tabela.columns.nlevels == 2 else 1  # faixa no alto para o cabeçalho agrupado
    tb = ax.table(cellText=corpo, colLabels=cab, cellLoc="center", bbox=[0, 0, 1, topo])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    for (r, c), cel in tb.get_celld().items():
        cel.set_width(larguras[c] / total)
        cel.set_edgecolor("#d0d0d0")
        if r == 0:
            cel.set_facecolor("#e8eef7")
            cel.set_text_props(weight="bold")
        elif faixa[r - 1]:
            cel.set_facecolor("#f3f3f3")
        if c == 0 and r > 0:  # só o 1º nível do índice: o negrito dos valores marca os melhores
            cel.set_text_props(weight="bold")
        if melhor is not None and r > 0 and c >= n_idx and melhor[r - 1, c - n_idx]:
            cel.set_text_props(weight="bold")

    if tabela.columns.nlevels == 2:
        grupos = list(tabela.columns.get_level_values(0))
        x, i = sum(larguras[:n_idx]) / total, n_idx
        for g in dict.fromkeys(grupos):
            w = sum(larguras[i:i + grupos.count(g)]) / total
            i += grupos.count(g)
            ax.text(x + w / 2, (1 + topo) / 2, g, ha="center", va="center", weight="bold", fontsize=11,
                    transform=ax.transAxes)
            ax.plot([x + 0.005, x + w - 0.005], [topo + 0.004] * 2, color="#555555", lw=1.2,
                    transform=ax.transAxes, clip_on=False)
            x += w
    ax.set_title(titulo, fontsize=12, weight="bold", pad=6)
    if destaque:
        ax.text(0, -0.01, f"Em negrito: {NOTA_DESTAQUE[destaque]}.",
                transform=ax.transAxes, va="top", fontsize=9, style="italic", color="#444444")

    destino = RAIZ / "resultados" / "tabelas" / pasta / f"{nome}.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=200, bbox_inches="tight", facecolor="white")
    print("Imagem:", destino.relative_to(RAIZ).as_posix())


def por_classe_imagem(res, classes, pasta, titulo, destaque="auto"):
    """OBS 4: estatísticas por classe como imagem (classe × split), uma imagem por modelo."""
    tabela = por_classe(res, classes)
    modelos = res["modelo"].unique()
    for nome in modelos:
        sufixo = "" if len(modelos) == 1 else "_" + re.sub(r"\W", "", nome.replace("/", "_"))  # "m = 1/2" -> "_m1_2"
        rotulo = titulo if len(modelos) == 1 else f"{titulo}, {nome}"
        salvar_tabela_imagem(tabela.xs(nome, level="modelo"), f"obs4_por_classe{sufixo}",
                             f"Taxa de acerto por classe em 100 rodadas — {rotulo}", pasta, decimais=4,
                             destaque=destaque)
