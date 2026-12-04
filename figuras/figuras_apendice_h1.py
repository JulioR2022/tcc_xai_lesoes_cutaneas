"""Figuras individuais da H1 (uma por arquitetura) para o apêndice da monografia.

Lê os mesmos arquivos que o xai_analise.ipynb (resultados/xai/<arq>/...) e a tabela
resultados/xai/tabelas/h1_tabela.csv (técnica escolhida e nível de referência da sanidade),
e grava em resultados/xai/figuras/apendice_h1/:
    h1_sanidade_<arq>.png, h1_faithfulness_<arq>.png, h1_morf_<arq>.png

Uso (a partir da raiz do repositório): python figuras/figuras_apendice_h1.py
"""
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raiz do repositório
OUT = os.path.join(RAIZ, "resultados", "xai")
DEST = os.path.join(OUT, "figuras", "apendice_h1")
os.makedirs(DEST, exist_ok=True)

# modelo (arquivos) -> nome exibido; mesma ordem das tabelas da H1
MODELOS = [("convnext_C27", "ConvNeXt"), ("vit_N42", "ViT"), ("vgg19bn_B34", "VGG19-BN"),
           ("mobilenetv2_16", "MobileNetV2"), ("googlenet_05", "GoogLeNet"), ("xception_01", "Xception")]
TECNICAS = {"gradcampp": "Grad-CAM++", "layercam": "LayerCAM", "scorecam": "Score-CAM",
            "legrad": "LeGrad", "grad_rollout": "Gradient Rollout", "rollout": "Attention Rollout"}
ORDEM = {"cnn": ["gradcampp", "layercam", "scorecam"], "vit": ["legrad", "grad_rollout", "rollout"]}
COR_ESCOLHIDA, COR_OUTRA = "#eb6834", "#9ecae1"
DPI = 200

H1 = pd.read_csv(os.path.join(OUT, "tabelas", "h1_tabela.csv")).set_index(["arquitetura", "tecnica"])


def carregar(modelo, tec):
    pasta = os.path.join(OUT, modelo.split("_")[0])
    base = os.path.join(pasta, f"{modelo}_{tec}")
    df = pd.read_csv(base + "_ham.csv")
    z = np.load(base + "_ham.npz", allow_pickle=False)
    # mesmo tratamento do notebook: mapa todo zero = falha (faith_corr = ganho_aopc = 0)
    vazio = z["mapas"].reshape(len(z["mapas"]), -1).max(1) <= 0
    df.loc[vazio, ["faith_corr", "ganho_aopc"]] = 0.0
    san = pd.read_csv(base + "_sanidade.csv")
    curva = san.groupby(["etapa", "camada"], sort=False)["spearman"].mean().reset_index()
    return dict(df=df, morf=z["curva_morf"], aleatoria=z["curva_aleatoria"], curva_san=curva)


def virgula(v, _pos):
    return f"{v:g}".replace(".", ",").replace("-", "−")


def salvar(fig, nome, x_numerico=False):
    for ax in fig.axes:   # vírgula decimal nos eixos numéricos, como no texto
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgula))
        if x_numerico:
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgula))
    fig.savefig(os.path.join(DEST, nome), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("gravado", nome)


for modelo, nome in MODELOS:
    tecs = ORDEM["vit" if modelo.startswith("vit") else "cnn"]
    dados = {t: carregar(modelo, t) for t in tecs}
    escolhida = next(t for t in tecs if H1.loc[(modelo, t), "escolhida"])

    # ---------- sanidade: randomização em cascata
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in tecs:
        c = dados[t]["curva_san"]
        rotulo = TECNICAS[t] + (" (escolhida)" if t == escolhida else "")
        l, = ax.plot(c["etapa"], c["spearman"], "o-", label=rotulo, lw=2.2 if t == escolhida else 1.4)
        ax.axhline(H1.loc[(modelo, t), "sanidade_ref"], color=l.get_color(), ls=":", lw=1.2)
    c = dados[tecs[0]]["curva_san"]
    ax.axvline(int(c["etapa"].max()) // 2, color="gray", ls="--", lw=0.9)
    ax.set_xticks(c["etapa"])
    ax.set_xticklabels(c["camada"], rotation=60, ha="right", fontsize=8)
    ax.set_xlabel("Etapa da randomização em cascata (camada reinicializada)")
    ax.set_ylabel("Spearman médio com o mapa original")
    ax.set_title(f"{nome}: teste de sanidade")
    ax.grid(alpha=.3)
    ax.legend()
    salvar(fig, f"h1_sanidade_{modelo}.png")

    # ---------- Correlação de Fidelidade (uma caixa = 599 imagens)
    fig, ax = plt.subplots(figsize=(7, 5))
    grupos = [dados[t]["df"]["faith_corr"].dropna() for t in tecs]
    bp = ax.boxplot(grupos, tick_labels=[TECNICAS[t] for t in tecs], showmeans=True, patch_artist=True,
                    meanprops=dict(marker="^", markerfacecolor="white", markeredgecolor="k"))
    for b, t in zip(bp["boxes"], tecs):
        b.set_facecolor(COR_ESCOLHIDA if t == escolhida else COR_OUTRA)
    ax.axhline(0, color="gray", ls="--", lw=1)
    for i, g in enumerate(grupos, start=1):
        ax.annotate(f"mediana {g.median():.3f}".replace(".", ","), (i + 0.15, g.median()), xytext=(3, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8)
        ax.text(i, ax.get_ylim()[0], f"n={len(g)}", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(0.5, len(tecs) + 0.75)
    ax.set_ylabel("Correlação de Pearson por imagem")
    ax.set_title(f"{nome}: Correlação de Fidelidade (laranja = técnica escolhida)")
    ax.grid(alpha=.3, axis="y")
    salvar(fig, f"h1_faithfulness_{modelo}.png")

    # ---------- curvas MoRF médias (mapa x aleatório)
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in tecs:
        cm = dados[t]["morf"]
        x = np.linspace(0, 1, cm.shape[1])
        aopc = f"{dados[t]['df']['aopc'].median():.3f}".replace(".", ",")
        rotulo = f"{TECNICAS[t]} (AOPC mediana {aopc})" + (" — escolhida" if t == escolhida else "")
        ax.plot(x, cm.mean(0), "o-", ms=3, label=rotulo, lw=2.2 if t == escolhida else 1.4)
    ale = dados[tecs[0]]["aleatoria"]
    ax.plot(np.linspace(0, 1, ale.shape[1]), ale.mean(0), "k--", label="Ordem aleatória")
    ax.set_xlabel("Fração de regiões removidas")
    ax.set_ylabel("Probabilidade média da classe predita")
    ax.set_title(f"{nome}: curvas MoRF")
    ax.grid(alpha=.3)
    ax.legend()
    salvar(fig, f"h1_morf_{modelo}.png", x_numerico=True)
