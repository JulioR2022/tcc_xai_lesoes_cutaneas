"""Figuras da H2.1 (Seção 4.3.2): concentração normalizada por classe, só acertos, para uma CNN (ConvNeXt) e o ViT.

Lê os *_ham_foco.csv gerados pelo xai_analise.ipynb.

Uso (a partir da raiz do repositório): python figuras/figuras_h2_classes.py
"""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raiz do repositório
sys.path.insert(0, os.path.join(RAIZ, "src"))
OUT = os.path.join(RAIZ, "resultados", "xai")
ROOT = os.path.join(RAIZ, "dados", "ham10000", "dataset_organizado_dividido", "test")
DEST = os.path.join(OUT, "figuras")
os.makedirs(DEST, exist_ok=True)
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
COR_CLASSE = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
MODELOS = [("convnext", "convnext_C27", "layercam", "ConvNeXt (LayerCAM)", "h2_classes_convnext.png"),
           ("vit", "vit_N42", "legrad", "ViT (LeGrad)", "h2_classes_vit.png")]
virgula = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))

dados = {}
for arq, mod, tec, nome, arquivo in MODELOS:
    d = pd.read_csv(os.path.join(OUT, arq, f"{mod}_{tec}_ham_foco.csv"))
    d = d[d["acertou"]]
    dados[mod] = [d.loc[d.classe_real == c, "concentracao_norm"].dropna() for c in CLASSES]

for arq, mod, tec, nome, arquivo in MODELOS:
    grupos = dados[mod]
    lo = min(g.min() for g in grupos) - 0.05   # eixo Y só cobre os valores do próprio modelo
    hi = max(g.max() for g in grupos) + 0.05
    fig, ax = plt.subplots(figsize=(8, 5))
    rotulos = [f"{c}\n(n = {len(g)})" for c, g in zip(CLASSES, grupos)]
    bp = ax.boxplot(grupos, tick_labels=rotulos, showmeans=True, patch_artist=True, widths=0.6,
                    medianprops=dict(color="black"),
                    meanprops=dict(marker="^", markerfacecolor="white", markeredgecolor="black"),
                    flierprops=dict(marker="o", markersize=3, alpha=0.5))
    for b, c in zip(bp["boxes"], CLASSES):
        b.set_facecolor(COR_CLASSE[c]); b.set_alpha(0.8)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(virgula)
    ax.set_ylabel("Concentração normalizada")
    ax.set_xlabel("Classe real")
    ax.set_title(nome)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(DEST, arquivo), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvo", arquivo, [f"{c} {g.median():.3f}" for c, g in zip(CLASSES, grupos)])
