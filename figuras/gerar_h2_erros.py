"""Regera as figuras h2_erros_<modelo>.png (3 erros de maior confianca por sentido de confusao, mapa da
predita ao lado do mapa da classe real) com espacamento que evita a sobreposicao dos titulos, e gera
os recortes com os pares escolhidos para o texto (h2_erros_sel_<modelo>.png).

Uso (a partir da raiz do repositório): python figuras/gerar_h2_erros.py
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import datasets

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raiz do repositório
sys.path.insert(0, os.path.join(RAIZ, "src"))
AQUI = os.path.join(RAIZ, "resultados", "xai")
from xai_utils import carregar_resultados, medidas_foco

ROOT = os.path.join(RAIZ, "dados", "ham10000", "dataset_organizado_dividido", "test")
FIG = os.path.join(AQUI, "figuras", "apendice_h2")
os.makedirs(FIG, exist_ok=True)
MEDIDA = "concentracao_norm"
SENTIDOS = [("nv", "mel"), ("mel", "nv"), ("bkl", "mel"), ("mel", "bkl")]
NOMES = {"convnext": "ConvNeXt", "googlenet": "GoogLeNet", "mobilenetv2": "MobileNetV2",
         "vgg19bn": "VGG19-BN", "vit": "ViT", "xception": "Xception"}
TECNICA_NOME = {"layercam": "LayerCAM", "gradcampp": "Grad-CAM++", "legrad": "LeGrad"}
MODELOS = [("convnext", "C27", "layercam"), ("googlenet", "05", "gradcampp"),
           ("mobilenetv2", "16", "layercam"), ("vgg19bn", "B34", "layercam"),
           ("vit", "N42", "legrad"), ("xception", "01", "gradcampp")]
# pares escolhidos para o texto: (linha, par), contados a partir de 1 na figura completa
SELECAO = {"googlenet": [(1, 2), (3, 1), (3, 3)], "mobilenetv2": [(1, 1), (1, 3), (3, 1)]}

z = np.load(os.path.join(AQUI, "mascaras_teste_ham.npz"))
MASCARAS, IDS = z["mascaras"], z["imagens"]
data = datasets.ImageFolder(ROOT)


FONTE = 15


def overlay(ax, i, mapa, titulo):
    img = np.array(Image.open(data.samples[i][0]).convert("RGB").resize((384, 384)))
    m = np.kron(mapa, np.ones((384 // mapa.shape[0], 384 // mapa.shape[1])))
    ax.imshow(img); ax.imshow(m, cmap="jet", alpha=0.45)
    ax.contour(MASCARAS[i], levels=[0.5], colors="white", linewidths=1.5)
    ax.set_title(titulo, fontsize=FONTE, pad=5); ax.axis("off")


def desenhar_par(ax_p, ax_r, d, mapas, real_mapas, foco_real, i, real, pred):
    # linha 1: o erro (real -> predita, confianca); linha 2: de qual classe e o mapa e sua concentracao
    overlay(ax_p, i, mapas[i], f"$\\bf{{{real} \\rightarrow {pred}}}$ (conf. {d.confianca[i]:.2f})\n"
                               f"mapa de {pred} (predita) | conc. {d[MEDIDA][i]:.2f}")
    overlay(ax_r, i, real_mapas[i], f"\nmapa de {real} (real) | conc. {foco_real[i]:.2f}")


def figura(pares, d, mapas, real_mapas, foco_real, ncols_pares, titulo, nome):
    nrows = int(np.ceil(len(pares) / ncols_pares))
    fig, axs = plt.subplots(nrows, 2 * ncols_pares, figsize=(4.5 * 2 * ncols_pares, 5.2 * nrows), squeeze=False)
    for ax in axs.ravel(): ax.axis("off")
    for k, par in enumerate(pares):
        r, c = divmod(k, ncols_pares)
        if par is None: continue
        desenhar_par(axs[r, 2 * c], axs[r, 2 * c + 1], d, mapas, real_mapas, foco_real, *par)
    if titulo: fig.suptitle(titulo, fontsize=FONTE + 3)
    fig.tight_layout(rect=[0, 0, 1, 1 - (0.5 / fig.get_figheight() if titulo else 0)], h_pad=2.0, w_pad=1.0)
    fig.savefig(os.path.join(FIG, nome), dpi=130, bbox_inches="tight"); plt.close(fig)
    print("salvo", nome)


for arq, teste, tec in MODELOS:
    df, mapas, real, _ = carregar_resultados(os.path.join(AQUI, arq, f"{arq}_{teste}_{tec}"))
    assert (df["imagem"].values == IDS).all()
    df[MEDIDA] = medidas_foco(mapas, MASCARAS)[MEDIDA].values
    idx = np.array(sorted(real))
    fr = medidas_foco(np.stack([real[i] for i in idx]), MASCARAS[idx])[MEDIDA].values
    foco_real = dict(zip(idx, fr))

    grade = []   # grade[linha][par] = (i, real, pred)
    for rc, pc in SENTIDOS:
        e = df[(df.classe_real == rc) & (df.classe_predita == pc)].nlargest(3, "confianca")
        grade.append([(i, rc, pc) for i in e.index] + [None] * (3 - len(e)))

    nome = NOMES[arq]; tn = TECNICA_NOME[tec]
    figura([p for linha in grade for p in linha], df, mapas, real, foco_real, 3,
           f"{nome} ({tn}): 3 erros de maior confiança em cada confusão (uma linha por sentido; contorno = máscara)",
           f"h2_erros_{arq}_{teste}.png")
    if arq in SELECAO:
        sel = [grade[l - 1][p - 1] for l, p in SELECAO[arq]]
        figura(sel, df, mapas, real, foco_real, 1, None, f"h2_erros_sel_{arq}_{teste}.png")
