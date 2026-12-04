"""Regera as figuras h2_tipicos_<modelo>.png: para cada classe, o acerto cuja concentracao normalizada
e a mediana da classe. Grade 4 + 3 (centralizada), titulos curtos e fonte legivel quando a figura e
reduzida a largura do texto da monografia.

Uso (a partir da raiz do repositório): python figuras/gerar_h2_tipicos.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MODELOS = [("convnext", "C27", "layercam"), ("googlenet", "05", "gradcampp"),
           ("mobilenetv2", "16", "layercam"), ("vgg19bn", "B34", "layercam"),
           ("vit", "N42", "legrad"), ("xception", "01", "gradcampp")]
FONTE = 14

z = np.load(os.path.join(AQUI, "mascaras_teste_ham.npz"))
MASCARAS, IDS = z["mascaras"], z["imagens"]
data = datasets.ImageFolder(ROOT)


def overlay(ax, i, mapa):
    img = np.array(Image.open(data.samples[i][0]).convert("RGB").resize((384, 384)))
    m = np.kron(mapa, np.ones((384 // mapa.shape[0], 384 // mapa.shape[1])))
    ax.imshow(img); ax.imshow(m, cmap="jet", alpha=0.45)
    ax.contour(MASCARAS[i], levels=[0.5], colors="white", linewidths=1.5)
    ax.axis("off")


for arq, teste, tec in MODELOS:
    df, mapas, _, _ = carregar_resultados(os.path.join(AQUI, arq, f"{arq}_{teste}_{tec}"))
    assert (df["imagem"].values == IDS).all()
    vazio = mapas.reshape(len(mapas), -1).max(1) <= 0
    df[MEDIDA] = medidas_foco(mapas, MASCARAS)[MEDIDA].values
    df.loc[vazio, MEDIDA] = np.nan

    fig = plt.figure(figsize=(11.5, 6.6))
    gs = GridSpec(2, 8, figure=fig, hspace=0.32, wspace=0.28)
    # linha 1: 4 classes; linha 2: 3 classes, deslocadas meia imagem para ficarem centralizadas
    eixos = [fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(4)] + \
            [fig.add_subplot(gs[1, 2 * k + 1:2 * k + 3]) for k in range(3)]
    for ax, c in zip(eixos, CLASSES):
        ac = df[df.acertou & (df.classe_real == c)].dropna(subset=[MEDIDA])
        if not len(ac): ax.axis("off"); continue
        i = (ac[MEDIDA] - ac[MEDIDA].median()).abs().idxmin()
        overlay(ax, i, mapas[i])
        ax.set_title(f"$\\bf{{{c}}}$\nconc. {df[MEDIDA][i]:.2f} | conf. {df.confianca[i]:.2f}", fontsize=FONTE, pad=5)
    nome = f"h2_tipicos_{arq}_{teste}.png"
    fig.savefig(os.path.join(FIG, nome), dpi=150, bbox_inches="tight"); plt.close(fig)
    print("salvo", nome)
