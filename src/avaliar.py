"""Regera as tabelas de classificação da monografia para os seis modelos selecionados (teste do HAM10000).

Grava em resultados/classificacao/:
  - metricas_teste.csv        acurácia micro/macro, precision, recall e F1 (macro e weighted)   -> Tabela 7
  - acuracia_por_classe.csv   acurácia (recall) de cada classe, em %                             -> Tabela 8
  - complexidade.csv          parâmetros, GMACs e GFLOPs para entrada 384x384                    -> Tabela 9
  - matriz_confusao_<arq>.png matriz de confusão normalizada por linha, com a contagem entre parênteses

Dois modos:
  python src/avaliar.py                  # padrão: usa as predições salvas em resultados/xai/<arq>/*_ham.csv
                                         # (as mesmas da monografia); não precisa dos pesos nem de GPU
  python src/avaliar.py --pesos          # recalcula as predições a partir de pesos/<prefixo>_teste<teste>.pth
  python src/avaliar.py --pesos vit      # só alguns modelos

A complexidade não depende dos pesos treinados (só da arquitetura), então é calculada nos dois modos.
Com --pesos em outra GPU, imagens no limite entre duas classes podem trocar de classe (no TCC, 1 imagem da
Xception troca entre a GPU do Colab e uma RTX 3060), mudando as métricas na terceira ou quarta casa decimal.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchmetrics.classification import (MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision,
                                         MulticlassRecall)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xai_utils  # noqa: E402

# arquitetura -> (teste selecionado, nome na monografia)
MODELOS = {
    "convnext": ("C27", "ConvNeXt-Base"),
    "vit": ("N42", "ViT-B/16"),
    "vgg19bn": ("B34", "VGG19-BN"),
    "mobilenetv2": ("16", "MobileNetV2"),
    "googlenet": ("05", "GoogLeNet"),
    "xception": ("01", "Xception"),
}
SAIDA = os.path.join(xai_utils.RAIZ, "resultados", "classificacao")


def construir(arq):
    """Arquitetura com a cabeça de 7 classes, sem pesos treinados (para a complexidade)."""
    if arq == "vit":
        import timm
        return timm.create_model("vit_base_patch16_224", pretrained=False, img_size=xai_utils.IMG_SIZE,
                                 num_classes=len(xai_utils.CLASSES)).eval()
    return xai_utils.ARQS[arq][0](len(xai_utils.CLASSES)).eval()


def carregar(arq, teste):
    if arq == "vit":
        return xai_utils.load_vit_timm(xai_utils.caminho_pesos("vit", teste), img_size=xai_utils.IMG_SIZE,
                                       num_classes=len(xai_utils.CLASSES), device=xai_utils.DEVICE)
    return xai_utils.carregar_cnn(arq, teste)


def predicoes_salvas(arq, teste):
    """Classe real e predita de cada imagem do teste, lidas do _ham.csv da rodada de XAI (iguais em todas as técnicas)."""
    pasta = xai_utils.pasta_modelo(arq, teste)
    csv = sorted(f for f in os.listdir(pasta) if f.startswith(f"{arq}_{teste}_") and f.endswith("_ham.csv"))[0]
    d = pd.read_csv(os.path.join(pasta, csv))
    idx = {c: i for i, c in enumerate(xai_utils.CLASSES)}
    return torch.tensor(d.classe_predita.map(idx).values), torch.tensor(d.classe_real.map(idx).values)


@torch.no_grad()
def predizer(model, data, batch_size=16):
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, alvos = [], []
    for X, y in loader:
        # fp32, sem autocast: as mesmas predições usadas na análise de XAI (com AMP, 1 imagem da GoogLeNet
        # e 1 da MobileNetV2 trocam de classe e as métricas mudam na terceira casa decimal)
        preds.append(model(X.to(xai_utils.DEVICE)).float().argmax(1).cpu())
        alvos.append(y)
    return torch.cat(preds), torch.cat(alvos)


def metricas(pred, alvo, n):
    m = {
        "acc_micro": MulticlassAccuracy(n, average="micro"), "acc_macro": MulticlassAccuracy(n, average="macro"),
        "precision_macro": MulticlassPrecision(n, average="macro"),
        "precision_weighted": MulticlassPrecision(n, average="weighted"),
        "recall_macro": MulticlassRecall(n, average="macro"), "recall_weighted": MulticlassRecall(n, average="weighted"),
        "f1_macro": MulticlassF1Score(n, average="macro"), "f1_weighted": MulticlassF1Score(n, average="weighted"),
    }
    return {k: float(f(pred, alvo)) for k, f in m.items()}, (100 * MulticlassAccuracy(n, average="none")(pred, alvo)).tolist()


def complexidade(model):
    from calflops import calculate_flops
    flops, macs, _ = calculate_flops(model=model, input_shape=(1, 3, xai_utils.IMG_SIZE, xai_utils.IMG_SIZE),
                                     print_results=False, print_detailed=False, output_as_string=False)
    return {"parametros": sum(p.numel() for p in model.parameters()), "gmacs": macs / 1e9, "gflops": flops / 1e9}


def matriz_confusao(pred, alvo, classes, titulo, caminho):
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(alvo.tolist(), pred.tolist()):
        cm[t, p] += 1
    pct = 100 * cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 60 else "black")
    ax.set_xticks(range(n), classes)
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("Classe predita")
    ax.set_ylabel("Classe real")
    ax.set_title(titulo)
    fig.colorbar(im, ax=ax, label="% da classe real")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main():
    usar_pesos = "--pesos" in sys.argv
    arqs = [a for a in sys.argv[1:] if not a.startswith("--")] or list(MODELOS)
    os.makedirs(SAIDA, exist_ok=True)
    classes = xai_utils.CLASSES
    data = xai_utils.carregar_teste() if usar_pesos else None
    tab_met, tab_cls, tab_cx = [], [], []
    for arq in arqs:
        teste, nome = MODELOS[arq]
        if usar_pesos:
            model = carregar(arq, teste)
            pred, alvo = predizer(model, data)
            del model
            torch.cuda.empty_cache()
        else:
            pred, alvo = predicoes_salvas(arq, teste)
        met, por_classe = metricas(pred, alvo, len(classes))
        tab_met.append({"modelo": nome, "teste": teste, **met})
        tab_cls.append({"modelo": nome, **dict(zip(classes, por_classe))})
        tab_cx.append({"modelo": nome, **complexidade(construir(arq))})
        matriz_confusao(pred, alvo, classes, f"{nome} - teste HAM10000 (n = {len(alvo)})",
                        os.path.join(SAIDA, f"matriz_confusao_{arq}.png"))
        print(f"{nome:14s} acc micro {met['acc_micro']:.4f} | acc macro {met['acc_macro']:.4f} | "
              f"F1 macro {met['f1_macro']:.4f}", flush=True)
    pd.DataFrame(tab_met).to_csv(os.path.join(SAIDA, "metricas_teste.csv"), index=False, float_format="%.4f")
    pd.DataFrame(tab_cls).to_csv(os.path.join(SAIDA, "acuracia_por_classe.csv"), index=False, float_format="%.1f")
    pd.DataFrame(tab_cx).to_csv(os.path.join(SAIDA, "complexidade.csv"), index=False, float_format="%.2f")
    print("tabelas e matrizes gravadas em", SAIDA)


if __name__ == "__main__":
    main()
