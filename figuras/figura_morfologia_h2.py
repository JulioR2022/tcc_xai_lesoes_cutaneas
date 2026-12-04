"""Figura 3x2 da morfologia dos mapas (Seção 4.3.1): mesma imagem do teste, técnica escolhida de cada arquitetura.

Critério de escolha da imagem: acertada pelos seis modelos e cuja concentração normalizada, em cada modelo,
fica o mais perto possível da mediana daquele modelo (soma de |percentil - 0,5|).

Uso (a partir da raiz do repositório): python figuras/figura_morfologia_h2.py
"""
import os
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raiz do repositório
sys.path.insert(0, os.path.join(RAIZ, "src"))
OUT = os.path.join(RAIZ, "resultados", "xai")
ROOT = os.path.join(RAIZ, "dados", "ham10000", "dataset_organizado_dividido", "test")
DEST = os.path.join(OUT, "figuras", "h2_morfologia_mapas.png")
IMG_SIZE = 384

# ordem: maior para menor concentração normalizada mediana (Tabela 13)
MODELOS = [("xception", "xception_01", "gradcampp", "Xception (Grad-CAM++)"),
           ("convnext", "convnext_C27", "layercam", "ConvNeXt (LayerCAM)"),
           ("mobilenetv2", "mobilenetv2_16", "layercam", "MobileNetV2 (LayerCAM)"),
           ("googlenet", "googlenet_05", "gradcampp", "GoogLeNet (Grad-CAM++)"),
           ("vgg19bn", "vgg19bn_B34", "layercam", "VGG19-BN (LayerCAM)"),
           ("vit", "vit_N42", "legrad", "ViT (LeGrad)")]

focos, mapas = {}, {}
for arq, mod, tec, _ in MODELOS:
    pref = os.path.join(OUT, arq, f"{mod}_{tec}_ham")
    df = pd.read_csv(pref + "_foco.csv")
    z = np.load(pref + ".npz", allow_pickle=True)
    assert (df["imagem"].values == z["imagens"].astype(str)).all()
    focos[mod], mapas[mod] = df, z["mapas"]

ref = focos[MODELOS[0][1]]
ok = np.ones(len(ref), bool)
score = np.zeros(len(ref))
for _, mod, _, _ in MODELOS:
    df = focos[mod]
    assert (df["imagem"].values == ref["imagem"].values).all()
    ok &= df["acertou"].values.astype(bool) & ~df["mapa_vazio"].values.astype(bool)
    score += np.abs(df["concentracao_norm"].rank(pct=True).values - 0.5)
score[~ok] = np.inf
i = int(np.argmin(score))
id_img, classe = ref.loc[i, "imagem"], ref.loc[i, "classe_real"]
print(f"imagem escolhida: {id_img} ({classe}), score={score[i]:.3f}, fracao da imagem ocupada pela lesao={ref.loc[i, 'area_lesao']:.3f}")
for _, mod, _, nome in MODELOS:
    print(f"  {nome}: conc_norm={focos[mod].loc[i, 'concentracao_norm']:.3f} (mediana {focos[mod]['concentracao_norm'].median():.3f}), conf={focos[mod].loc[i, 'confianca']:.2f}")

img = np.asarray(Image.open(os.path.join(ROOT, classe, id_img + ".jpg")).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
zm = np.load(os.path.join(OUT, "mascaras_teste_ham.npz"))
masc = dict(zip(zm["imagens"].astype(str), zm["mascaras"]))[id_img]

fig, axs = plt.subplots(2, 3, figsize=(9, 6.4))
for ax, (_, mod, _, nome) in zip(axs.flat, MODELOS):
    m = np.asarray(Image.fromarray(mapas[mod][i].astype(np.float32)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    ax.imshow(img)
    im = ax.imshow(m, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.contour(masc, levels=[0.5], colors="white", linewidths=1.2)
    ax.set_title(nome, fontsize=11)
    ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.88, top=0.95, bottom=0.02, wspace=0.04, hspace=0.12)
cax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Relevância normalizada", fontsize=10)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
os.makedirs(os.path.dirname(DEST), exist_ok=True)
fig.savefig(DEST, dpi=200, bbox_inches="tight")
print("salvo em", DEST)
