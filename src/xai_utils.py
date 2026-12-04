"""xai_utils: tudo o que a parte de XAI precisa, num arquivo só (fácil de subir no Google Colab).

Contém as técnicas de explicabilidade (Grad-CAM++, Score-CAM e LayerCAM via pytorch-grad-cam; Attention Rollout,
Gradient Rollout e LeGrad implementados aqui para o ViT), as métricas da H1 (AOPC com ganho sobre a ordem aleatória,
Correlação de Fidelidade e teste de sanidade por randomização em cascata), as medidas de foco da H2 (concentração
normalizada e dispersão) e a leitura/gravação dos resultados.

Divisão de trabalho:
    GPU (Colab ou local) -> rodar(...)            gera mapas, AOPC, Correlação de Fidelidade e sanidade (CSV + NPZ)
    CPU (local)          -> notebooks/xai/xai_analise.ipynb lê esses arquivos (carregar_resultados, medidas_foco)

Uso:
    import xai_utils
    xai_utils.configurar(pesos=".../pesos", teste=".../test", saida=".../resultados/xai")   # só se fugir do padrão
    xai_utils.verificar("convnext", "C27")            # confere arquivos, bibliotecas e GPU antes de gastar tempo
    xai_utils.rodar("convnext", "C27")                # as três técnicas + sanidade
    xai_utils.rodar("vit", "N42", ["legrad"])         # só uma técnica

Uso como script (a partir da raiz do repositório):
    python src/xai_utils.py convnext C27
    python src/xai_utils.py vit N42 legrad --sem-sanidade

Modelos selecionados (maior acurácia macro no teste do HAM10000):
    convnext C27 | vit N42 | vgg19bn B34 | mobilenetv2 16 | googlenet 05 | xception 01

Saída: <saida>/<arq>/<arq>_<teste>_<tecnica>_ham.csv / _ham.npz / _sanidade.csv e log_gerar_<arq>_<teste>.txt
"""

import copy
import gc
import importlib
import math
import os
import platform
import random
import re
import sys
import time
import traceback
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torch import nn
from torchvision import datasets, models, transforms
from torchvision.transforms.functional import gaussian_blur


# =====================================================================================================
# 0. Configuração: caminhos, constantes e verificação
# =====================================================================================================

DEVICE = "cuda"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_SIZE = 384
GRADE = 24                      # grade dos mapas (CAMs das CNNs são reduzidos para 24x24, a mesma do ViT)
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
N_SANIDADE_SCORECAM = 35        # Score-CAM é caro (um forward por canal): sanidade numa amostra de 5 por classe

# caminhos padrão, relativos à raiz do repositório; no Colab (ou em outra organização de pastas), troque com configurar()
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMINHOS = {
    "pesos": os.path.join(RAIZ, "pesos"),                                                    # <pesos>/<prefixo>_teste<teste>.pth
    "teste": os.path.join(RAIZ, "dados", "ham10000", "dataset_organizado_dividido", "test"),  # ImageFolder com as 7 classes
    "saida": os.path.join(RAIZ, "resultados", "xai"),
}


def configurar(pesos=None, teste=None, saida=None):
    """Troca os caminhos (ex.: para o Google Drive no Colab). Só muda o que for passado."""
    for k, v in (("pesos", pesos), ("teste", teste), ("saida", saida)):
        if v is not None:
            CAMINHOS[k] = v
    print("caminhos:", CAMINHOS)


def pasta_modelo(arq, teste):
    """Pasta de saída de um modelo: <saida>/<arq>/."""
    return os.path.join(CAMINHOS["saida"], arq)


def caminho_pesos(arq, teste):
    prefixo = "vit" if arq == "vit" else ARQS[arq][1]
    return os.path.join(CAMINHOS["pesos"], f"{prefixo}_teste{teste}.pth")


def versoes():
    """Versões das bibliotecas e GPU: vão para o log, para comparar rodadas do Colab com as locais."""
    from importlib import metadata
    linhas = [f"python {platform.python_version()} | torch {torch.__version__}"]
    for pacote in ("torchvision", "timm", "grad-cam", "numpy", "scipy", "pandas"):
        try:
            linhas.append(f"{pacote} {metadata.version(pacote)}")
        except metadata.PackageNotFoundError:
            linhas.append(f"{pacote} (não instalado)")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sem GPU"
    if torch.cuda.is_available():
        gpu += f" ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)"
    return " | ".join(linhas) + f" | {gpu}"


def verificar(arq, teste):
    """Confere tudo o que o rodar() precisa ANTES de gastar GPU. Levanta erro listando o que falta."""
    problemas = []
    if arq != "vit" and arq not in ARQS:
        problemas.append(f"arquitetura '{arq}' desconhecida (opções: vit, {', '.join(ARQS)})")
    libs = {"timm": "timm"} if arq == "vit" else {"pytorch_grad_cam": "grad-cam"}
    for mod, pip in libs.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            problemas.append(f"biblioteca '{mod}' não instalada (pip install {pip})")
    if not torch.cuda.is_available():
        problemas.append("GPU (cuda) não disponível: no Colab, Ambiente de execução > Alterar tipo > GPU")
    if arq == "vit" or arq in ARQS:
        p = caminho_pesos(arq, teste)
        if not os.path.isfile(p):
            problemas.append(f"pesos não encontrados: {p}")
    raiz = CAMINHOS["teste"]
    if not os.path.isdir(raiz):
        problemas.append(f"conjunto de teste não encontrado: {raiz}")
    else:
        achadas = sorted(d for d in os.listdir(raiz) if os.path.isdir(os.path.join(raiz, d)))
        if achadas != CLASSES:
            problemas.append(f"classes do teste diferentes do esperado: {achadas} (esperado {CLASSES})")
    if problemas:
        raise RuntimeError("verificação falhou:\n  - " + "\n  - ".join(problemas))
    n = sum(len(fs) for _, _, fs in os.walk(raiz))
    print(f"ok: {arq} {teste} | pesos {caminho_pesos(arq, teste)} | teste {raiz} ({n} arquivos) | saída {pasta_modelo(arq, teste)}")
    print("   ", versoes())


class _Tee:
    """Escreve na tela e no arquivo de log ao mesmo tempo (a saída da célula do Colab pode se perder)."""

    def __init__(self, arquivo, tela):
        self.f = open(arquivo, "a", encoding="utf-8")
        self.tela = tela

    def write(self, s):
        self.tela.write(s)
        self.f.write(s)

    def flush(self):
        self.tela.flush()
        self.f.flush()


@contextmanager
def _log(arquivo):
    os.makedirs(os.path.dirname(arquivo) or ".", exist_ok=True)
    antigo = sys.stdout
    tee = _Tee(arquivo, antigo)
    sys.stdout = tee
    try:
        print(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} =====")
        print(versoes())
        yield
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = antigo
        tee.f.close()


# =====================================================================================================
# 1. Transformação das imagens (cópia do create_transform do functions.py, modo "stretch")
#    ATENÇÃO: tem que continuar idêntica à do treino (mesmo redimensionamento e normalização).
# =====================================================================================================

def criar_transform(height=IMG_SIZE, width=IMG_SIZE, mean=MEAN, std=STD):
    return transforms.Compose([
        transforms.Resize(size=(height, width)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def carregar_teste(raiz=None):
    """ImageFolder do teste do HAM com a transformação do treino (a ordem das imagens é a das máscaras)."""
    return datasets.ImageFolder(raiz or CAMINHOS["teste"], transform=criar_transform())


# =====================================================================================================
# 2. Métricas de fidelidade (H1): AOPC MoRF (Samek et al., 2015) e Correlação de Fidelidade (Bhatt et al., 2020)
#    Use um modelo SEM os hooks das técnicas, senão cada forward guarda matrizes de atenção e a VRAM estoura.
# =====================================================================================================

def region_relevance(maps, image_size, region):
    """(B, g, g) na grade do modelo -> (B, H/region, W/region) na grade de perturbacao."""
    H, W = image_size
    gh, gw = H // region, W // region
    if maps.shape[-2:] == (gh, gw):
        return maps
    up = F.interpolate(maps[:, None].float(), size=(H, W), mode="bilinear", align_corners=False)
    return F.avg_pool2d(up, kernel_size=region)[:, 0]


def make_baseline(x, kind="mean", mean=None, std=None, blur_sigma=10.0):
    """Imagem de referencia (no espaco normalizado) usada no lugar das regioes removidas.

    mean : media do dataset de normalizacao (= 0 apos a normalizacao)
    black: pixel preto (0 antes da normalizacao)
    blur : a propria imagem borrada (gaussiano)
    """
    if kind == "mean":
        return torch.zeros_like(x)
    if kind == "black":
        m = torch.tensor(mean, device=x.device)[None, :, None, None]
        s = torch.tensor(std, device=x.device)[None, :, None, None]
        return ((0 - m) / s).expand_as(x).clone()
    if kind == "blur":
        k = int(2 * round(3 * blur_sigma) + 1)
        return gaussian_blur(x, kernel_size=k, sigma=blur_sigma)
    raise ValueError(f"baseline desconhecido: {kind}")


@torch.no_grad()
def aopc_morf(model, X, maps, target=None, steps=20, region=16, max_frac=1.0,
              baseline="mean", mean=None, std=None, batch_size=32, random_order=False, generator=None):
    """AOPC (MoRF) para um lote: AOPC = 1/(L+1) * sum_k ( f(x^(0)) - f(x^(k)) ).

    X: (B, 3, H, W) normalizado | maps: (B, g, g) | target: (B,) ou None (predita)
    random_order=True ignora o mapa e remove regioes em ordem aleatoria (referencia de comparacao).
    Retorna dict com aopc (B,), aopc_norm (B,), probs (B, steps+1), frac (steps+1,), target (B,).
    """
    model.eval()
    device = next(model.parameters()).device
    X = X.to(device)
    B, _, H, W = X.shape
    gh, gw = H // region, W // region
    R = gh * gw

    if target is None:
        target = model(X).argmax(1)
    target = target.to(device)

    rel = region_relevance(maps.to(device), (H, W), region).reshape(B, R)
    if random_order:
        rel = torch.rand(B, R, device=device, generator=generator)
    order = rel.argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(R, device=device).expand(B, R))  # rank[b, regiao]

    n_removed = torch.round(torch.linspace(0, max_frac * R, steps + 1, device=device)).long()  # (L+1,)
    base = make_baseline(X, baseline, mean, std)

    probs = torch.empty(B, steps + 1, device=device)
    for b in range(B):
        masks = (rank[b][None, :] < n_removed[:, None]).float().reshape(steps + 1, 1, gh, gw)
        masks = F.interpolate(masks, scale_factor=region, mode="nearest")  # (L+1, 1, H, W)
        x_pert = X[b:b + 1] * (1 - masks) + base[b:b + 1] * masks
        p = []
        for i in range(0, steps + 1, batch_size):
            logits = model(x_pert[i:i + batch_size])
            p.append(logits.float().softmax(1)[:, target[b]])
        probs[b] = torch.cat(p)

    aopc = (probs[:, :1] - probs).mean(dim=1)
    # AOPC normalizada: queda relativa a confianca inicial de cada imagem, (f(x0) - f(xk)) / f(x0)
    aopc_norm = ((probs[:, :1] - probs) / probs[:, :1].clamp(min=1e-8)).mean(dim=1)
    return {
        "aopc": aopc.cpu(),
        "aopc_norm": aopc_norm.cpu(),
        "probs": probs.cpu(),
        "frac": (n_removed.float() / R).cpu(),
        "target": target.cpu(),
    }


@torch.no_grad()
def faithfulness_correlation(model, X, maps, target=None, n_subsets=50, subset_frac=0.05, subset_size=None,
                             region=16, baseline="mean", mean=None, std=None, batch_size=32, generator=None):
    """Correlacao de Fidelidade: rho = Pearson(R_k, dP_k) sobre K subconjuntos sorteados de regioes.

    R_k = relevancia somada do mapa em S_k; dP_k = f(x) - f(x com S_k substituido pelo baseline).
    Mesmo `generator` com a mesma semente e a mesma ordem de imagens -> subconjuntos identicos entre tecnicas.
    Retorna dict com faith_corr (B,), rel_sum (B, K), drop (B, K), p0 (B,), target (B,), subset_size.
    """
    model.eval()
    device = next(model.parameters()).device
    X = X.to(device)
    B, _, H, W = X.shape
    gh, gw = H // region, W // region
    R = gh * gw
    if subset_size is None:
        subset_size = max(1, int(round(subset_frac * R)))

    logits0 = model(X).float()
    if target is None:
        target = logits0.argmax(1)
    target = target.to(device)
    p0 = logits0.softmax(1).gather(1, target[:, None])[:, 0]

    rel = region_relevance(maps.to(device), (H, W), region).reshape(B, R).float()
    base = make_baseline(X, baseline, mean, std)

    rel_sum = torch.empty(B, n_subsets, device=device)
    drop = torch.empty(B, n_subsets, device=device)
    for b in range(B):
        # K subconjuntos de `subset_size` regioes, sem repeticao dentro de cada subconjunto
        scores = torch.rand(n_subsets, R, device=device, generator=generator)
        idx = scores.topk(subset_size, dim=1).indices                       # (K, s)
        sel = torch.zeros(n_subsets, R, device=device).scatter_(1, idx, 1.0)  # (K, R) 1 = perturbada
        rel_sum[b] = sel @ rel[b]

        masks = sel.reshape(n_subsets, 1, gh, gw)
        masks = F.interpolate(masks, scale_factor=region, mode="nearest")    # (K, 1, H, W)
        p = []
        for i in range(0, n_subsets, batch_size):
            m = masks[i:i + batch_size]
            x_pert = X[b:b + 1] * (1 - m) + base[b:b + 1] * m
            p.append(model(x_pert).float().softmax(1)[:, target[b]])
        drop[b] = p0[b] - torch.cat(p)

    faith = _pearson_rows(rel_sum, drop)
    return {
        "faith_corr": faith.cpu(),
        "rel_sum": rel_sum.cpu(),
        "drop": drop.cpu(),
        "p0": p0.cpu(),
        "target": target.cpu(),
        "subset_size": subset_size,
    }


def _pearson_rows(a, b):
    """Pearson linha a linha entre (B, K) e (B, K); nan quando uma das linhas e constante."""
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    den = a.norm(dim=1) * b.norm(dim=1)
    r = (a * b).sum(1) / den
    return torch.where(den > 1e-12, r, torch.full_like(r, math.nan))


# =====================================================================================================
# 3. ViT: carregamento no timm e técnicas (Attention Rollout, Gradient Attention Rollout, LeGrad)
# =====================================================================================================

def convert_torchvision_to_timm(tv_state_dict):
    """Renomeia as chaves de um state_dict do torchvision vit_b_16 para o timm (mesma arquitetura)."""
    new_sd = {}
    for k, v in tv_state_dict.items():
        if k == "class_token":
            new_k = "cls_token"
        elif k == "conv_proj.weight":
            new_k = "patch_embed.proj.weight"
        elif k == "conv_proj.bias":
            new_k = "patch_embed.proj.bias"
        elif k == "encoder.pos_embedding":
            new_k = "pos_embed"
        elif k.startswith("encoder.ln."):
            new_k = k.replace("encoder.ln.", "norm.")
        elif k.startswith("heads.head."):
            # cabeca: Linear direto (heads.head.weight) ou Sequential(Dropout, Linear) (heads.head.1.weight)
            new_k = "head." + k.split(".")[-1]
        else:
            m = re.match(r"encoder\.layers\.encoder_layer_(\d+)\.(.+)", k)
            if m is None:
                raise KeyError(f"Chave sem mapeamento: {k}")
            i, rest = m.groups()
            rest = (
                rest.replace("ln_1.", "norm1.")
                .replace("ln_2.", "norm2.")
                .replace("self_attention.in_proj_weight", "attn.qkv.weight")
                .replace("self_attention.in_proj_bias", "attn.qkv.bias")
                .replace("self_attention.out_proj.", "attn.proj.")
                .replace("mlp.0.", "mlp.fc1.")
                .replace("mlp.3.", "mlp.fc2.")
            )
            new_k = f"blocks.{i}.{rest}"
        new_sd[new_k] = v
    return new_sd


def load_vit_timm(weights_path, img_size=384, num_classes=7, head_dropout=0.0, device="cpu"):
    """Cria o ViT-B/16 do timm e carrega os pesos treinados no torchvision (strict=True)."""
    import timm
    model = timm.create_model("vit_base_patch16_224", pretrained=False, img_size=img_size,
                              num_classes=num_classes, drop_rate=head_dropout)
    tv_sd = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(convert_torchvision_to_timm(tv_sd), strict=True)
    return model.to(device).eval()


class AttentionRollout:
    """Attention Rollout (Abnar & Zuidema, 2020): media das cabecas, A = 0.5*W + 0.5*I, produto recursivo,
    mapa = linha do [CLS] sem a coluna do proprio [CLS]. head_fusion max/min e discard_ratio > 0 sao
    variacoes do jacobgil/vit-explain, so para experimentos."""

    def __init__(self, model, head_fusion="mean", discard_ratio=0.0):
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.attentions = []
        self.handles = []
        for block in model.blocks:
            # fused_attn=False: a matriz de atencao passa a existir explicitamente (attn_drop)
            block.attn.fused_attn = False
            self.handles.append(block.attn.attn_drop.register_forward_hook(self._hook))

    def _hook(self, module, inputs, output):
        self.attentions.append(output.detach().float())  # (B, heads, N, N), apos o softmax

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _fuse_heads(self, attn):
        if self.head_fusion == "mean":
            return attn.mean(dim=1)
        if self.head_fusion == "max":
            return attn.amax(dim=1)
        if self.head_fusion == "min":
            return attn.amin(dim=1)
        raise ValueError(f"head_fusion desconhecido: {self.head_fusion}")

    def _rollout(self, attentions):
        B, N = attentions[0].shape[0], attentions[0].shape[-1]
        eye = torch.eye(N, device=attentions[0].device).expand(B, N, N)
        rollout = eye.clone()
        per_layer = []
        for attn in attentions:
            w = self._fuse_heads(attn)  # (B, N, N)
            if self.discard_ratio > 0:
                thr = torch.quantile(w.reshape(B, -1), self.discard_ratio, dim=1)[:, None, None]
                drop = w < thr
                drop[:, :, 0] = False
                w = w.masked_fill(drop, 0.0)
            a = 0.5 * w + 0.5 * eye
            a = a / a.sum(dim=-1, keepdim=True)  # renormaliza (necessario so com discard/max/min)
            rollout = a @ rollout
            per_layer.append(rollout)
        return per_layer

    @torch.no_grad()
    def __call__(self, x, return_per_layer=False):
        """x: (B, 3, H, W) normalizado. Retorna (mapas (B, grid, grid) em [0, 1], logits)."""
        self.attentions = []
        self.model.eval()
        logits = self.model(x)
        per_layer = self._rollout(self.attentions)
        self.attentions = []  # libera as matrizes de atencao da VRAM

        grid = self.model.patch_embed.grid_size
        n_prefix = self.model.num_prefix_tokens

        def to_map(r):
            m = r[:, 0, n_prefix:].reshape(-1, *grid)  # linha do [CLS] -> patches
            m_min = m.flatten(1).min(1).values[:, None, None]
            m_max = m.flatten(1).max(1).values[:, None, None]
            return (m - m_min) / (m_max - m_min + 1e-8)

        if return_per_layer:
            return [to_map(r) for r in per_layer], logits
        return to_map(per_layer[-1]), logits


def upsample_map(mask, size):
    """(B, g, g) -> (B, H, W) por interpolacao bilinear."""
    return F.interpolate(mask[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


class GradAttentionRollout:
    """Gradient Attention Rollout (jacobgil/vit-explain, com correcoes): W^l = media das cabecas de
    ReLU(A^l * dy^c/dA^l), A~^l = (W^l + I)/2 normalizada por linha, rollout = produto; depende da classe c."""

    def __init__(self, model, discard_ratio=0.0):
        self.model = model
        self.discard_ratio = discard_ratio
        self.attentions = []
        self.handles = []
        for block in model.blocks:
            block.attn.fused_attn = False
            self.handles.append(block.attn.attn_drop.register_forward_hook(self._hook))

    def _hook(self, module, inputs, output):
        self.attentions.append(output)  # sem detach: precisamos do gradiente em relacao a ela

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _discard(self, w):
        B = w.shape[0]
        thr = torch.quantile(w.reshape(B, -1), self.discard_ratio, dim=1)[:, None, None]
        drop = w < thr
        drop[:, :, 0] = False  # preserva a atencao para o [CLS]
        return w.masked_fill(drop, 0.0)

    def __call__(self, x, target=None):
        """x: (B, 3, H, W) normalizado. target: None (predita), int ou tensor (B,).
        Retorna (mapas (B, grid, grid) em [0, 1], logits, target)."""
        self.model.eval()
        self.attentions = []
        with torch.enable_grad():
            logits = self.model(x)
            B = x.shape[0]
            if target is None:
                target = logits.argmax(dim=1)
            elif isinstance(target, int):
                target = torch.full((B,), target, device=x.device, dtype=torch.long)
            target = target.to(x.device)
            score = logits.gather(1, target[:, None]).sum()  # amostras independentes
            grads = torch.autograd.grad(score, self.attentions)

        attns = [a.detach().float() for a in self.attentions]
        self.attentions = []  # libera o grafo e as matrizes da VRAM

        N = attns[0].shape[-1]
        eye = torch.eye(N, device=x.device).expand(B, N, N)
        rollout = eye.clone()
        for a, g in zip(attns, grads):
            w = (a * g.float()).mean(dim=1).clamp(min=0)  # (B, N, N)
            if self.discard_ratio > 0:
                w = self._discard(w)
            a_res = (w + eye) / 2
            a_res = a_res / a_res.sum(dim=-1, keepdim=True)
            rollout = a_res @ rollout

        grid = self.model.patch_embed.grid_size
        n_prefix = self.model.num_prefix_tokens
        m = rollout[:, 0, n_prefix:].reshape(B, *grid)
        m_min = m.flatten(1).min(1).values[:, None, None]
        m_max = m.flatten(1).max(1).values[:, None, None]
        return (m - m_min) / (m_max - m_min + 1e-8), logits.detach(), target


class LeGrad:
    """LeGrad (Bousselham et al.) adaptado para o ViT de classificacao: para cada camada l >= start_layer,
    s^l = head(norm([CLS]^l))[c], E^l = media de ReLU(ds^l/dA^l) sobre cabecas e queries; mapa = min-max(media E^l)."""

    def __init__(self, model, start_layer=0, pool="cls"):
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool deve ser 'cls' ou 'mean', recebido: {pool}")
        self.model = model
        self.pool = pool
        n_blocks = len(model.blocks)
        self.start_layer = start_layer if start_layer >= 0 else n_blocks + start_layer
        self.attn_maps = {}
        self.block_outs = {}
        self.handles = []
        for i, block in enumerate(model.blocks):
            block.attn.fused_attn = False
            self.handles.append(block.attn.attn_drop.register_forward_hook(self._attn_hook(i)))
            self.handles.append(block.register_forward_hook(self._block_hook(i)))

    def _attn_hook(self, i):
        def hook(module, inputs, output):
            self.attn_maps[i] = output  # sem detach: precisamos do gradiente em relacao a ele
        return hook

    def _block_hook(self, i):
        def hook(module, inputs, output):
            self.block_outs[i] = output
        return hook

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _layer_score(self, z):
        """pool="cls": usa o [CLS] (na camada final s^l e o proprio logit); pool="mean": media dos tokens."""
        z = z[:, 0] if self.pool == "cls" else z.mean(dim=1)
        return self.model.head(self.model.norm(z))

    def __call__(self, x, target=None, return_per_layer=False):
        """x: (B, 3, H, W) normalizado. target: None (predita), int ou tensor (B,).
        Retorna (mapas (B, grid, grid) em [0, 1] ou lista por camada, logits, target)."""
        self.model.eval()
        self.attn_maps, self.block_outs = {}, {}
        x = x.clone().requires_grad_(True)  # garante grafo ate as matrizes de atencao

        with torch.enable_grad():
            logits = self.model(x)
            B = x.shape[0]
            if target is None:
                target = logits.argmax(dim=1)
            elif isinstance(target, int):
                target = torch.full((B,), target, device=x.device, dtype=torch.long)
            target = target.to(x.device)

            grid = self.model.patch_embed.grid_size
            n_prefix = self.model.num_prefix_tokens
            layers = list(range(self.start_layer, len(self.model.blocks)))
            per_layer = []
            for l in layers:
                scores = self._layer_score(self.block_outs[l])            # (B, C)
                s = scores.gather(1, target[:, None]).sum()               # amostras independentes
                grad = torch.autograd.grad(s, self.attn_maps[l], retain_graph=(l != layers[-1]))[0]
                e = grad.clamp(min=0).mean(dim=1).mean(dim=1)             # media cabecas e queries -> (B, N)
                per_layer.append(e[:, n_prefix:].reshape(B, *grid).detach().float())

        self.attn_maps, self.block_outs = {}, {}

        def min_max(m):
            m_min = m.flatten(1).min(1).values[:, None, None]
            m_max = m.flatten(1).max(1).values[:, None, None]
            return (m - m_min) / (m_max - m_min + 1e-8)

        logits = logits.detach()
        if return_per_layer:
            return [min_max(m) for m in per_layer], logits, target
        return min_max(torch.stack(per_layer).mean(0)), logits, target


# =====================================================================================================
# 4. Teste de sanidade: randomização em cascata dos parâmetros (Adebayo et al., 2018)
#    A técnica entra como make_explainer(model) -> explain(X, target) -> mapas (B, g, g).
# =====================================================================================================

def vit_cascade(model):
    """Etapas para o ViT do timm, da saida para a entrada:
    head -> norm final + blocks[11] -> blocks[10] -> ... -> blocks[0] -> embeddings (patch, posicao, [CLS])."""
    n = len(model.blocks)
    etapas = [("head", ["head"])]
    etapas.append((f"blocks.{n - 1}", ["norm", f"blocks.{n - 1}"]))
    etapas += [(f"blocks.{i}", [f"blocks.{i}"]) for i in range(n - 2, -1, -1)]
    etapas.append(("embed", ["patch_embed", "pos_embed", "cls_token"]))
    return etapas


def sequential_cascade(model, expand=("features",)):
    """Etapas para CNNs do torchvision, da saida para a entrada: filhos de primeiro nivel em ordem reversa,
    com os listados em `expand` (ex.: `features`) virando uma etapa por submodulo. Modulos sem parametros
    sao pulados. Para nomes proprios, monte a lista manualmente: [("etapa", ["caminho.do.modulo", ...]), ...]."""
    etapas = []
    for name, child in model.named_children():
        if name in expand:
            for sub_name, sub in child.named_children():
                if any(True for _ in sub.parameters()):
                    etapas.append((f"{name}.{sub_name}", [f"{name}.{sub_name}"]))
        elif any(True for _ in child.parameters()):
            etapas.append((name, [name]))
    return etapas[::-1]


def _resolve(model, path):
    obj = model
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() and isinstance(obj, (nn.Sequential, nn.ModuleList)) else getattr(obj, part)
    return obj


@torch.no_grad()
def reinit(obj, std_param=0.02):
    """Reinicializa um modulo (inicializacao padrao do PyTorch em cada submodulo) ou um nn.Parameter solto
    (pos_embed, cls_token: normal truncada com desvio `std_param`, como no timm)."""
    if isinstance(obj, nn.Parameter):
        nn.init.trunc_normal_(obj, std=std_param)
        return
    for m in obj.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()  # Linear/Conv: kaiming uniforme; LayerNorm/BatchNorm: pesos 1, vies 0
        else:
            # parametros proprios de modulos sem reset_parameters (ex.: layer_scale da ConvNeXt)
            for p in m.parameters(recurse=False):
                nn.init.trunc_normal_(p, std=std_param)


def spearman_maps(a, b):
    """Spearman imagem a imagem entre dois lotes de mapas (B, g, g). Mapa constante -> nan."""
    a = a.reshape(a.shape[0], -1).cpu().numpy()
    b = b.reshape(b.shape[0], -1).cpu().numpy()
    out = np.empty(a.shape[0])
    for i in range(a.shape[0]):
        if np.ptp(a[i]) < 1e-12 or np.ptp(b[i]) < 1e-12:
            out[i] = np.nan
        else:
            out[i] = spearmanr(a[i], b[i]).statistic
    return out


def sanity_cascade(model, X, make_explainer, etapas, target=None, batch_size=4, seed=42,
                   image_ids=None, return_maps=False):
    """Randomizacao em cascata. model sem hooks (nao e alterado: o teste usa uma copia).

    target: (N,) classe-alvo; None = classe predita pelo modelo ORIGINAL (fixa em todas as etapas).
    Retorna DataFrame longo (imagem, etapa, camada, spearman, constante), etapa 0 = original (spearman = 1).
    Com return_maps=True retorna (df, {camada: maps (N, g, g)}).
    """
    device = next(model.parameters()).device
    m = copy.deepcopy(model).eval()
    explain = make_explainer(m)
    N = X.shape[0]
    ids = list(range(N)) if image_ids is None else list(image_ids)

    if target is None:
        with torch.no_grad():
            target = torch.cat([m(X[i:i + batch_size].to(device)).argmax(1).cpu() for i in range(0, N, batch_size)])
    target = torch.as_tensor(target)

    def gerar():
        out = []
        for i in range(0, N, batch_size):
            maps = explain(X[i:i + batch_size].to(device), target[i:i + batch_size].to(device))
            out.append(maps.detach().float().cpu())
        return torch.cat(out)

    orig = gerar()
    linhas = [{"imagem": ids[i], "etapa": 0, "camada": "original", "spearman": 1.0, "constante": False}
              for i in range(N)]
    mapas = {"original": orig} if return_maps else None

    torch.manual_seed(seed)  # reinicializacoes reprodutiveis
    for k, (nome, caminhos) in enumerate(etapas, start=1):
        for c in caminhos:
            reinit(_resolve(m, c))
        maps = gerar()
        rho = spearman_maps(orig, maps)
        for i in range(N):
            const = bool(np.isnan(rho[i]))
            # mapa que virou constante perdeu toda a estrutura do original: conta como correlacao 0
            linhas.append({"imagem": ids[i], "etapa": k, "camada": nome,
                           "spearman": 0.0 if const else float(rho[i]), "constante": const})
        if return_maps:
            mapas[nome] = maps

    df = pd.DataFrame(linhas)
    return (df, mapas) if return_maps else df


def summarize(df):
    """Spearman medio, desvio e fracao de mapas constantes por etapa (para a curva da cascata)."""
    return (df.groupby(["etapa", "camada"], sort=False)
              .agg(spearman_medio=("spearman", "mean"), spearman_std=("spearman", "std"),
                   frac_constante=("constante", "mean"))
              .reset_index())


# =====================================================================================================
# 5. Pipeline: máscaras, medidas de foco, geração e leitura dos resultados
# =====================================================================================================

def isic_id(path):
    """'.../mel/ISIC_0024351.jpg' -> 'ISIC_0024351'."""
    return os.path.splitext(os.path.basename(path))[0]


def gerar_mascaras(dataset, mask_dir, out_path, size=(384, 384)):
    """Alinha a mascara de cada imagem do ImageFolder `dataset`, na mesma ordem (stretch para `size`,
    interpolacao nearest para continuar binaria). Grava `mascaras` (N, H, W) uint8 e `imagens` (ids ISIC)."""
    ids, masks = [], []
    for path, _ in dataset.samples:
        i = isic_id(path)
        m = Image.open(os.path.join(mask_dir, f"{i}_segmentation.png")).convert("L")
        m = m.resize((size[1], size[0]), Image.NEAREST)  # PIL usa (largura, altura)
        masks.append((np.array(m) > 127).astype(np.uint8))
        ids.append(i)
    masks = np.stack(masks)
    np.savez_compressed(out_path, mascaras=masks, imagens=np.array(ids))
    return masks, ids


def mascara_na_grade(masks, grid):
    """(N, H, W) binaria -> (N, gh, gw) com a fracao de lesao em cada celula (media por celula)."""
    m = torch.as_tensor(masks, dtype=torch.float32)[:, None]
    return F.adaptive_avg_pool2d(m, grid)[:, 0].numpy()


def medidas_foco(mapas, masks):
    """mapas (N, g, g) >= 0; masks (N, H, W) binaria ou ja na grade (N, g, g).
    Retorna DataFrame com fracao_lesao, area_lesao, concentracao (razao), concentracao_norm e dispersao."""
    mapas = np.asarray(mapas, dtype=np.float64)
    N, gh, gw = mapas.shape
    if masks.shape[1:] != (gh, gw):
        masks = mascara_na_grade(masks, (gh, gw))
    masks = np.asarray(masks, dtype=np.float64).reshape(N, -1)
    p = mapas.reshape(N, -1).clip(min=0)
    p = p / p.sum(1, keepdims=True)
    fracao = (p * masks).sum(1)
    area = masks.mean(1)
    s = -np.sort(-p, axis=1)
    n50 = (np.cumsum(s, axis=1) < 0.5).sum(1) + 1  # menor numero de celulas com 50% da relevancia
    with np.errstate(divide="ignore", invalid="ignore"):
        conc = np.where(area > 0, fracao / area, np.nan)
        # concentracao normalizada: 0 = acaso (fracao = area), 1 = toda a relevancia na lesao, negativo = entorno
        conc_norm = np.where((area > 0) & (area < 1), (fracao - area) / (1 - area), np.nan)
    return pd.DataFrame({"fracao_lesao": fracao, "area_lesao": area, "concentracao": conc,
                         "concentracao_norm": conc_norm, "dispersao": n50 / p.shape[1]})


def gerar_resultados(model_eval, make_explainer, model_explain, dataset, out_prefix, mean, std,
                     mapa_classe_real=True, lote=8, aopc_steps=20, region=16, fc_subsets=50, fc_frac=0.05,
                     batch_size=16, seed=42, device="cuda", log_every=50):
    """Gera os mapas e as metricas da H1 para todas as imagens de `dataset` e grava CSV + NPZ.

    model_eval     : modelo sem hooks (predicao, AOPC e Correlacao de Fidelidade)
    model_explain  : instancia sobre a qual `make_explainer` registra seus hooks
    mapa_classe_real: nos erros, gera tambem o mapa da classe real (H2, secao 2.3); False para tecnicas
                      que nao dependem da classe (Attention Rollout).
    As sementes dos sorteios sao as mesmas para todas as tecnicas: os sorteios saem identicos, imagem a imagem.
    """
    explain = make_explainer(model_explain)
    kw = dict(region=region, baseline="mean", mean=mean, std=std, batch_size=batch_size)
    g_rand = torch.Generator(device=device).manual_seed(seed)
    g_fc = torch.Generator(device=device).manual_seed(seed)

    linhas, mapas, mapas_real, curvas, curvas_ale = [], [], {}, [], []
    N = len(dataset)
    t0 = time.time()
    for ini in range(0, N, lote):
        idx = list(range(ini, min(ini + lote, N)))
        X = torch.stack([dataset[i][0] for i in idx]).to(device)
        y = torch.tensor([dataset.targets[i] for i in idx], device=device)

        with torch.no_grad():
            prob = model_eval(X).float().softmax(1)
        pred = prob.argmax(1)
        m = explain(X, pred).detach().float()

        a = aopc_morf(model_eval, X, m, target=pred, steps=aopc_steps, **kw)
        ar = aopc_morf(model_eval, X, torch.zeros_like(m), target=pred, steps=aopc_steps,
                       random_order=True, generator=g_rand, **kw)
        fc = faithfulness_correlation(model_eval, X, m, target=pred, n_subsets=fc_subsets,
                                      subset_frac=fc_frac, generator=g_fc, **kw)

        erro = (pred != y).nonzero()[:, 0]
        if mapa_classe_real and len(erro):
            mr = explain(X[erro], y[erro]).detach().float().cpu()
            for j, e in enumerate(erro.tolist()):
                mapas_real[idx[e]] = mr[j].numpy()

        for j, i in enumerate(idx):
            linhas.append({
                "imagem": isic_id(dataset.samples[i][0]),
                "classe_real": dataset.classes[y[j]],
                "classe_predita": dataset.classes[pred[j]],
                "acertou": bool(pred[j] == y[j]),
                "confianca": prob[j, pred[j]].item(),
                "prob_classe_real": prob[j, y[j]].item(),
                "aopc": a["aopc"][j].item(),
                "aopc_aleatorio": ar["aopc"][j].item(),
                "ganho_aopc": (a["aopc"][j] - ar["aopc"][j]).item(),
                "aopc_norm": a["aopc_norm"][j].item(),
                "faith_corr": fc["faith_corr"][j].item(),
            })
        mapas.append(m.cpu().numpy())
        curvas.append(a["probs"].numpy()); curvas_ale.append(ar["probs"].numpy())
        feitos = idx[-1] + 1
        if log_every and (feitos % log_every < lote or feitos == N):
            el = time.time() - t0
            print(f"  {feitos}/{N} imagens | {el/60:.1f} min | restam ~{el/feitos*(N-feitos)/60:.1f} min", flush=True)

    df = pd.DataFrame(linhas)
    mapas = np.concatenate(mapas).astype(np.float32)
    idx_real = np.array(sorted(mapas_real), dtype=np.int64)
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    df.to_csv(out_prefix + "_ham.csv", index=False)
    np.savez_compressed(out_prefix + "_ham.npz", mapas=mapas, imagens=df["imagem"].values,
                        idx_classe_real=idx_real,
                        curva_morf=np.concatenate(curvas).astype(np.float32),        # (N, L+1) prob. por passo
                        curva_aleatoria=np.concatenate(curvas_ale).astype(np.float32),
                        mapas_classe_real=(np.stack([mapas_real[i] for i in idx_real]).astype(np.float32)
                                           if len(idx_real) else np.zeros((0,) + mapas.shape[1:], np.float32)))
    if hasattr(explain, "__self__") and hasattr(explain.__self__, "remove_hooks"):
        explain.__self__.remove_hooks()
    return df, mapas


def carregar_resultados(out_prefix):
    """Le CSV + NPZ de uma combinacao. Retorna (df, mapas, mapas_classe_real {indice: mapa}, curvas)
    com curvas = (curva_morf, curva_aleatoria), cada uma (N, L+1)."""
    df = pd.read_csv(out_prefix + "_ham.csv")
    z = np.load(out_prefix + "_ham.npz", allow_pickle=False)
    real = {int(i): z["mapas_classe_real"][k] for k, i in enumerate(z["idx_classe_real"])}
    return df, z["mapas"], real, (z["curva_morf"], z["curva_aleatoria"])


# =====================================================================================================
# 6. CNNs: modelos (mesma cabeça dos notebooks de treino) e técnicas (Grad-CAM++, Score-CAM, LayerCAM)
# =====================================================================================================

def _convnext(n):
    m = models.convnext_base(weights=None)
    m.classifier[2] = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.classifier[2].in_features, n))
    return m


def _vgg(n):
    m = models.vgg19_bn(weights=None)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, n)
    return m


def _mobilenetv2(n):
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier[1].in_features, n))
    return m


def _googlenet(n):
    # transform_input=True: o treino partiu dos pesos do ImageNet, que ligam essa opção no torchvision;
    # sem ela a entrada fica errada (acurácia no teste cai de ~0.78 para ~0.60).
    # aux_logits=False: as cabeças auxiliares só agem no treino; os pesos delas são descartados em carregar_cnn
    # (se ficassem, a sanidade "randomizaria" módulos que não afetam a saída).
    m = models.googlenet(weights=None, aux_logits=False, transform_input=True, init_weights=False)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n))
    return m


def _xception(n):
    # legacy_xception do timm com a cabeça do treino (Dropout + Linear em fc.1); entrada 384, normalização do ImageNet.
    import timm
    m = timm.create_model("legacy_xception", pretrained=False, num_classes=n)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, n))
    return m


def _xception_alvo(model):
    # act4: ReLU após conv4/bn4, última saída espacial antes do global_pool (2048 canais, 12x12 com entrada 384).
    # Como é pós-ReLU (>= 0), evita os mapas zerados que aparecem com ativações com sinal (ver ConvNeXt).
    return [model.act4]


def _vgg_cascade(model):
    """Uma etapa por conv + BatchNorm (16) e a cabeca: 17 etapas, da saida para a entrada."""
    feats = list(model.features.named_children())
    etapas, atual = [], []
    for nome, mod in feats:
        if isinstance(mod, nn.Conv2d):
            atual = [f"features.{nome}"]
            etapas.append(atual)
        elif isinstance(mod, nn.BatchNorm2d):
            atual.append(f"features.{nome}")
    etapas = [(c[0], c) for c in etapas]
    return [("classifier", ["classifier"])] + etapas[::-1]


ARQS = {
    # arq: (construtor, prefixo do arquivo de pesos, camada-alvo dos CAMs, cascata da sanidade)
    "convnext": (_convnext, "convnext", lambda m: [m.features[-1]], sequential_cascade),
    "vgg19bn": (_vgg, "vgg", lambda m: [m.features[-1]], _vgg_cascade),
    "mobilenetv2": (_mobilenetv2, "mobilenet", lambda m: [m.features[-1]], sequential_cascade),
    # inception5b: último bloco antes do avgpool (saída concatenada de ramos com ReLU, logo >= 0)
    "googlenet": (_googlenet, "googlenet", lambda m: [m.inception5b], sequential_cascade),
    "xception": (_xception, "xception", _xception_alvo, sequential_cascade),
}


def carregar_cnn(arq, teste):
    build = ARQS[arq][0]
    m = build(len(CLASSES))
    sd = torch.load(caminho_pesos(arq, teste), map_location="cpu", weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    if arq == "googlenet":   # cabeças auxiliares do treino (não existem no modelo de inferência)
        sd = {k: v for k, v in sd.items() if not k.startswith(("aux1.", "aux2."))}
    m.load_state_dict(sd)
    return m.to(DEVICE).eval()


def _cam_explainer(cls, arq, por_imagem=False, amp=False, batch_scorecam=None, camadas=None, reshape_transform=None):
    """camadas: função model -> [camadas-alvo]; padrão = a de ARQS (só a análise de camada alternativa muda)."""
    from pytorch_grad_cam import ScoreCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    def make(model):
        cam = cls(model=model, target_layers=(camadas or ARQS[arq][2])(model), reshape_transform=reshape_transform)
        if cls is ScoreCAM:
            # padrão para 6 GB (VGG em 384 estoura com lotes maiores); na GPU do Colab dá para aumentar
            cam.batch_size = batch_scorecam or (8 if arq == "vgg19bn" else 16)

        def explain(X, target):
            outs = []
            partes = [slice(i, i + 1) for i in range(len(X))] if por_imagem else [slice(None)]
            for s in partes:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    c = cam(input_tensor=X[s], targets=[ClassifierOutputTarget(int(k)) for k in target[s]])
                outs.append(torch.from_numpy(c).float())
            c = torch.cat(outs)[:, None]
            return F.adaptive_avg_pool2d(c, GRADE)[:, 0].to(X.device)   # CAM 384x384 -> grade 24x24
        explain.__self__ = cam  # gerar_resultados remove os hooks no fim
        cam.remove_hooks = cam.activations_and_grads.release
        return explain
    return make


def tecnicas_cnn(arq, batch_scorecam=None):
    """nome: (make_explainer, lote de imagens padrão)."""
    import pytorch_grad_cam.score_cam as _sc
    from pytorch_grad_cam import GradCAMPlusPlus, LayerCAM, ScoreCAM
    _sc.tqdm.tqdm = lambda it, *a, **k: it   # o Score-CAM do pacote imprime uma barra por imagem
    return {
        "gradcampp": (_cam_explainer(GradCAMPlusPlus, arq), 4),
        "scorecam": (_cam_explainer(ScoreCAM, arq, por_imagem=True, amp=True, batch_scorecam=batch_scorecam), 2),
        "layercam": (_cam_explainer(LayerCAM, arq), 4),
    }


def _sanidade_cnn(arq, nome, make, model_eval, data, df, prefixo, lote_sanidade=2):
    t0 = time.time()
    idx = np.arange(len(data))
    if nome == "scorecam":
        rng = np.random.default_rng(42)
        alvo = np.array(data.targets)
        idx = np.sort(np.concatenate([rng.choice(np.where(alvo == c)[0], N_SANIDADE_SCORECAM // 7, replace=False)
                                      for c in range(7)]))
    X = torch.stack([data[i][0] for i in idx])
    pred = torch.tensor([data.class_to_idx[c] for c in df.classe_predita.values[idx]])
    ids = [os.path.basename(data.samples[i][0]) for i in idx]
    s = sanity_cascade(model_eval, X, make, ARQS[arq][3](model_eval), target=pred, batch_size=lote_sanidade,
                       image_ids=ids)
    s["classe_real"] = [data.classes[data.targets[i]] for i in idx] * (len(s) // len(idx))
    s.to_csv(f"{prefixo}_{nome}_sanidade.csv", index=False)
    curva = s.groupby(["etapa", "camada"], sort=False).spearman.mean()
    meio = curva.index.get_level_values(0).max() // 2
    print(f"   sanidade ({len(idx)} imagens, {(time.time()-t0)/60:.1f} min): meio ({curva.index[meio][1]}) = "
          f"{curva.iloc[meio]:.3f} | ultima = {curva.iloc[-1]:.3f}", flush=True)
    gc.collect(); torch.cuda.empty_cache()


def _resultado_existente(prefixo_tec, data):
    """Para retomar: devolve o df do _ham.csv se o CSV e o NPZ desta técnica já existem e estão completos
    (mesmas imagens, na mesma ordem do teste); senão None e a geração é refeita."""
    csv, npz = prefixo_tec + "_ham.csv", prefixo_tec + "_ham.npz"
    if not (os.path.isfile(csv) and os.path.isfile(npz)):
        print(f"   retomar: {os.path.basename(csv)} ou {os.path.basename(npz)} não existe, gerando do zero", flush=True)
        return None
    try:
        df = pd.read_csv(csv)
        with np.load(npz, allow_pickle=False) as z:
            n_mapas = z["mapas"].shape[0]
    except Exception as e:
        print(f"   retomar: não consegui ler os arquivos existentes ({e}), gerando do zero", flush=True)
        return None
    ids = [isic_id(p) for p, _ in data.samples]          # mesmo id que o gerar_resultados grava
    if len(df) != len(ids) or n_mapas != len(ids) or list(df["imagem"]) != ids:
        print(f"   retomar: arquivos existentes incompletos ou fora de ordem ({len(df)} linhas, {n_mapas} mapas, esperado {len(ids)}), "
              "gerando do zero", flush=True)
        return None
    print(f"   retomar: usando {os.path.basename(csv)} e {os.path.basename(npz)} já gerados (pula mapas e métricas)",
          flush=True)
    return df


def rodar_cnn(arq, teste, nomes=None, sanidade=True, lote=None, batch_metricas=None, lote_sanidade=None,
              batch_scorecam=None, retomar=False):
    prefixo = os.path.join(pasta_modelo(arq, teste), f"{arq}_{teste}")
    os.makedirs(pasta_modelo(arq, teste), exist_ok=True)
    data = carregar_teste()
    model_eval = carregar_cnn(arq, teste)
    tecs = tecnicas_cnn(arq, batch_scorecam)
    batch_metricas = batch_metricas or (8 if arq == "vgg19bn" else 16)   # padrão para 6 GB
    for nome in nomes or list(tecs):
        make, lote_padrao = tecs[nome]
        lote_tec = lote or lote_padrao
        print(f"== {arq} {teste} | {nome} | lote {lote_tec}, batch_metricas {batch_metricas}, "
              f"lote_sanidade {lote_sanidade or 2}" + (f", batch_scorecam {batch_scorecam or (8 if arq == 'vgg19bn' else 16)}"
                                                     if nome == "scorecam" else ""), flush=True)
        t0 = time.time()
        df = _resultado_existente(f"{prefixo}_{nome}", data) if retomar else None
        if df is None:
            df, _ = gerar_resultados(model_eval, make, carregar_cnn(arq, teste), data, f"{prefixo}_{nome}",
                                     MEAN, STD, mapa_classe_real=True, lote=lote_tec, device=DEVICE,
                                     batch_size=batch_metricas)
        print(f"   acuracia {df.acertou.mean():.4f} | ganho_aopc mediano {df.ganho_aopc.median():.3f} | "
              f"faith_corr mediana {df.faith_corr.median():.3f} | {(time.time()-t0)/60:.1f} min", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        if sanidade:
            _sanidade_cnn(arq, nome, make, model_eval, data, df, prefixo, lote_sanidade or 2)


# =====================================================================================================
# 6c. Correlação de Fidelidade com outras porcentagens (análise de sensibilidade), a partir dos mapas JÁ SALVOS.
#     Não gera mapas: só o modelo roda (forward nas imagens perturbadas). Os sorteios não dependem da técnica,
#     então as quedas de probabilidade são calculadas uma vez por imagem e reaproveitadas por todas as técnicas.
# =====================================================================================================

ARQS_FAITH = ["convnext", "vit", "vgg19bn", "mobilenetv2", "googlenet", "xception"]


def tecnicas_salvas(arq, teste):
    """Técnicas com <arq>_<teste>_<técnica>_ham.npz na pasta do modelo (só o primeiro nível, sem subpastas)."""
    pasta, ini = pasta_modelo(arq, teste), f"{arq}_{teste}_"
    if not os.path.isdir(pasta):
        return []
    return sorted(f[len(ini):-len("_ham.npz")] for f in os.listdir(pasta) if f.startswith(ini) and f.endswith("_ham.npz"))


def _modelo_avaliacao(arq, teste):
    return load_vit_timm(caminho_pesos("vit", teste), img_size=IMG_SIZE, num_classes=len(CLASSES), device=DEVICE) \
        if arq == "vit" else carregar_cnn(arq, teste)


def amostra_estratificada(n_por_classe, seed=42, data=None):
    """Índices do teste com até n_por_classe imagens de cada classe (para testes rápidos de tempo)."""
    data = data or carregar_teste()
    rng = np.random.default_rng(seed)
    t = np.array(data.targets)
    return np.sort(np.concatenate([rng.choice(np.where(t == c)[0], min(n_por_classe, int((t == c).sum())), replace=False)
                                   for c in range(len(CLASSES))]))


@torch.no_grad()
def faith_porcentagens(arq, teste, fracs=(0.02, 0.05, 0.10), n_subsets=50, idx=None, batch_metricas=None,
                       region=16, seed=42, saida=None, log_every=None, sufixo=""):
    """Recalcula a Correlação de Fidelidade (Pearson entre a relevância somada do mapa e a queda da probabilidade,
    sobre `n_subsets` subconjuntos sorteados de regiões) para cada porcentagem em `fracs`, usando os mapas salvos.

    - Sorteio por imagem com semente própria (seed, índice da imagem): não depende do lote nem de quais imagens
      entram, então uma rodada com poucas imagens dá os mesmos valores que a rodada completa para essas imagens.
    - Subconjuntos aninhados: para cada sorteio, os 2% estão contidos nos 5%, que estão contidos nos 10%.
    - Mesmo baseline do resto da análise ("mean" = 0 no espaço normalizado) e mesma classe-alvo (a predita).
    - Os 5% NÃO repetem exatamente os sorteios da rodada original (que dependiam do lote): os valores por imagem
      mudam, a mediana deve ficar muito próxima. Por isso a comparação entre porcentagens usa só esta rodada.

    Grava <saida>/<arq>_<teste>_faith_porcentagens<sufixo>.csv (uma linha por imagem × porcentagem × técnica)
    e o log; padrão de saida: <pasta do modelo>/faith_porcentagens/. Retorna (df, resumo).
    """
    pasta = pasta_modelo(arq, teste)
    saida = saida or os.path.join(pasta, "faith_porcentagens")
    os.makedirs(saida, exist_ok=True)
    tecs = tecnicas_salvas(arq, teste)
    assert tecs, f"nenhum _ham.npz em {pasta}"
    data = carregar_teste()
    ids = [isic_id(p) for p, _ in data.samples]
    mapas, salvos = {}, {}
    for t in tecs:
        df_t, m, _, _ = carregar_resultados(os.path.join(pasta, f"{arq}_{teste}_{t}"))
        assert list(df_t["imagem"]) == ids, f"ordem das imagens diferente em {t}"
        mapas[t] = torch.from_numpy(m).float()
        salvos[t] = df_t
    pred_salva = salvos[tecs[0]]["classe_predita"].tolist()
    idx = list(range(len(data))) if idx is None else [int(i) for i in idx]
    batch_metricas = batch_metricas or (8 if arq == "vgg19bn" else 16)
    log_every = log_every or max(1, len(idx) // 10)
    gh, gw = IMG_SIZE // region, IMG_SIZE // region
    R = gh * gw
    tamanhos = {f: max(1, int(round(f * R))) for f in fracs}

    with _log(os.path.join(saida, f"log_faith_porcentagens_{arq}_{teste}{sufixo}.txt")):
        print(f"== {arq} {teste} | técnicas {tecs} | {len(idx)} imagens | porcentagens "
              + ", ".join(f"{f:.0%} ({s} de {R} regiões)" for f, s in tamanhos.items())
              + f" | {n_subsets} sorteios | batch_metricas {batch_metricas}", flush=True)
        model = _modelo_avaliacao(arq, teste)
        linhas, divergentes = [], 0
        t0 = time.time()
        for k, i in enumerate(idx):
            x = data[i][0][None].to(DEVICE)
            prob0 = model(x).float().softmax(1)[0]
            alvo = int(prob0.argmax())
            divergentes += data.classes[alvo] != pred_salva[i]
            base = make_baseline(x, "mean")
            g = torch.Generator(device=DEVICE).manual_seed(seed * 1_000_003 + i)
            ordem = torch.rand(n_subsets, R, device=DEVICE, generator=g).argsort(dim=1, descending=True)
            rel = {t: region_relevance(mapas[t][i:i + 1].to(DEVICE), (IMG_SIZE, IMG_SIZE), region).reshape(R)
                   for t in tecs}
            for f, s in tamanhos.items():
                sel = torch.zeros(n_subsets, R, device=DEVICE).scatter_(1, ordem[:, :s], 1.0)   # 1 = perturbada
                masks = F.interpolate(sel.reshape(n_subsets, 1, gh, gw), scale_factor=region, mode="nearest")
                p = []
                for j in range(0, n_subsets, batch_metricas):
                    mk = masks[j:j + batch_metricas]
                    p.append(model(x * (1 - mk) + base * mk).float().softmax(1)[:, alvo])
                queda = prob0[alvo] - torch.cat(p)
                for t in tecs:
                    r = _pearson_rows((sel @ rel[t])[None], queda[None])[0].item()
                    linhas.append(dict(idx_teste=i, imagem=ids[i], frac=f, n_regioes=s, tecnica=t, faith_corr=r,
                                       mapa_vazio=bool(mapas[t][i].max() <= 0)))
            feitos = k + 1
            if feitos % log_every == 0 or feitos == len(idx):
                el = time.time() - t0
                print(f"  {feitos}/{len(idx)} imagens | {el/60:.1f} min | {el/feitos:.2f} s/imagem | "
                      f"restam ~{el/feitos*(len(idx)-feitos)/60:.1f} min | 599 imagens levariam ~{el/feitos*599/60:.0f} min",
                      flush=True)
        dt = time.time() - t0
        df = pd.DataFrame(linhas)
        df.to_csv(os.path.join(saida, f"{arq}_{teste}_faith_porcentagens{sufixo}.csv"), index=False)
        if divergentes:
            print(f"   ATENÇÃO: {divergentes} imagens com classe predita diferente da salva (pesos ou versão diferentes?)")
        resumo = resumo_faith_porcentagens(df, salvos)
        print(resumo.round(3).to_string())
        print(f"fim: {arq} {teste} | {len(idx)} imagens em {dt/60:.1f} min ({dt/len(idx):.2f} s/imagem)", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    return df, resumo


def resumo_faith_porcentagens(df, salvos=None):
    """Por técnica × porcentagem: mediana (mapa vazio ou NaN contam como 0, como na análise), % > 0 e Wilcoxon
    unilateral (> 0). Com `salvos` ({técnica: df do _ham.csv}), compara com a faith_corr salva nas mesmas imagens."""
    from scipy.stats import wilcoxon
    linhas = []
    for (t, f), g in df.groupby(["tecnica", "frac"]):
        v = g["faith_corr"].where(~g["mapa_vazio"], 0.0).fillna(0.0)
        lin = dict(tecnica=t, frac=f, n=len(v), mediana=v.median(), frac_pos=(v > 0).mean(),
                   p_wilcoxon=wilcoxon(v, alternative="greater").pvalue if (v != 0).sum() > 1 else np.nan)
        if salvos is not None and t in salvos:
            s = salvos[t].loc[g["idx_teste"].values, "faith_corr"].fillna(0.0)
            s = s.where(~g["mapa_vazio"].values, 0.0)
            lin["mediana_salva"] = s.median()
        linhas.append(lin)
    return pd.DataFrame(linhas).set_index(["tecnica", "frac"])


# =====================================================================================================
# 7. ViT: técnicas, escolha do START_LAYER do LeGrad, sanidade e execução
# =====================================================================================================

def tecnicas_vit(start_layer):
    """nome: (make_explainer, depende da classe?, lote da sanidade)."""
    return {
        "rollout": (lambda m: (lambda r: (lambda x, t: r(x)[0]))(AttentionRollout(m)), False, 4),
        "legrad": (lambda m: (lambda lg: (lambda x, t: lg(x, target=t)[0]))(LeGrad(m, start_layer=start_layer)),
                   True, 2),
        "grad_rollout": (lambda m: (lambda g: (lambda x, t: g(x, target=t)[0]))(GradAttentionRollout(m)), True, 2),
    }


def escolher_start_layer(pesos, data, prefixo, batch_metricas=16):
    """START_LAYER do LeGrad: 0, 6 ou 10, o de maior ganho_aopc mediano numa amostra fixa de 7 por classe.
    Feito uma vez por teste e guardado em <prefixo>_legrad_start_layer.csv."""
    sl_csv = f"{prefixo}_legrad_start_layer.csv"
    if os.path.exists(sl_csv):
        return int(pd.read_csv(sl_csv).sort_values("ganho_mediano").iloc[-1]["start_layer"])
    rng = random.Random(42); idx = []
    for c in range(7):
        idx += rng.sample([i for i, t in enumerate(data.targets) if t == c], 7)
    X = torch.stack([data[i][0] for i in idx])
    me = load_vit_timm(pesos, 384, 7, device=DEVICE)
    with torch.no_grad():
        pred = torch.cat([me(X[i:i + 8].to(DEVICE)).argmax(1).cpu() for i in range(0, len(X), 8)])
    kw = dict(region=16, baseline="mean", mean=MEAN, std=STD, batch_size=batch_metricas)
    g = torch.Generator(device=DEVICE).manual_seed(42)
    rand = aopc_morf(me, X, torch.zeros(len(X), 24, 24), target=pred, random_order=True, generator=g, **kw)["aopc"]
    res = {}
    for sl in (0, 6, 10):
        m = load_vit_timm(pesos, 384, 7, device=DEVICE); lg = LeGrad(m, start_layer=sl)
        mp = torch.cat([lg(X[i:i + 4].to(DEVICE), target=pred[i:i + 4].to(DEVICE))[0].detach().float().cpu()
                        for i in range(0, len(X), 4)])
        res[sl] = float(np.median((aopc_morf(me, X, mp, target=pred, **kw)["aopc"] - rand).numpy()))
        print(f"   START_LAYER {sl:2d}: ganho_aopc mediano {res[sl]:.3f}", flush=True)
        del m, lg; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame({"start_layer": list(res), "ganho_mediano": list(res.values())}).to_csv(sl_csv, index=False)
    del me; gc.collect(); torch.cuda.empty_cache()
    return max(res, key=res.get)


def _sanidade_vit(pesos, data, df, make, lote, arquivo):
    t0 = time.time()
    X = torch.stack([data[i][0] for i in range(len(data))])
    pred = torch.tensor([data.class_to_idx[c] for c in df.classe_predita])
    ids = [os.path.basename(p) for p, _ in data.samples]
    base = load_vit_timm(pesos, 384, 7, device=DEVICE)
    s = sanity_cascade(base, X, make, vit_cascade(base), target=pred, batch_size=lote, image_ids=ids)
    s["classe_real"] = [data.classes[t] for t in data.targets] * (len(s) // len(data))
    s.to_csv(arquivo, index=False)
    curva = s.groupby(["etapa", "camada"], sort=False).spearman.mean()
    print(f"   sanidade ({(time.time()-t0)/60:.1f} min): blocks.6 = {curva.xs('blocks.6', level=1).item():.3f} | "
          f"ultima = {curva.iloc[-1]:.3f}", flush=True)
    del base; gc.collect(); torch.cuda.empty_cache()


def rodar_vit(teste, nomes=None, sanidade=True, lote=None, batch_metricas=None, lote_sanidade=None, retomar=False):
    arq = "vit"
    pesos = caminho_pesos(arq, teste)
    prefixo = os.path.join(pasta_modelo(arq, teste), f"{arq}_{teste}")
    os.makedirs(pasta_modelo(arq, teste), exist_ok=True)
    data = carregar_teste()
    nomes = nomes or ["rollout", "legrad", "grad_rollout"]
    lote, batch_metricas = lote or 4, batch_metricas or 16          # padrão para 6 GB
    start_layer = escolher_start_layer(pesos, data, prefixo, batch_metricas) if "legrad" in nomes else 10
    tecs = tecnicas_vit(start_layer)
    model_eval = load_vit_timm(pesos, img_size=384, num_classes=7, device=DEVICE)
    for nome in nomes:
        make, por_classe, lote_san_padrao = tecs[nome]
        lote_san = lote_sanidade or lote_san_padrao
        print(f"== {arq} {teste} | {nome}" + (f" (START_LAYER={start_layer})" if nome == "legrad" else "")
              + f" | lote {lote}, batch_metricas {batch_metricas}, lote_sanidade {lote_san}", flush=True)
        df = _resultado_existente(f"{prefixo}_{nome}", data) if retomar else None
        if df is None:
            model_explain = load_vit_timm(pesos, img_size=384, num_classes=7, device=DEVICE)
            df, _ = gerar_resultados(model_eval, make, model_explain, data, f"{prefixo}_{nome}",
                                     MEAN, STD, mapa_classe_real=por_classe, lote=lote, batch_size=batch_metricas,
                                     device=DEVICE)
            del model_explain
        print(f"   acuracia {df.acertou.mean():.4f} | ganho_aopc mediano {df.ganho_aopc.median():.3f} | "
              f"faith_corr mediana {df.faith_corr.median():.3f}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        if sanidade:
            _sanidade_vit(pesos, data, df, make, lote_san, f"{prefixo}_{nome}_sanidade.csv")


# =====================================================================================================
# 8. Ponto de entrada único
# =====================================================================================================

def rodar(arq, teste, tecnicas=None, sanidade=True, lote=None, batch_metricas=None, lote_sanidade=None,
          batch_scorecam=None, retomar=False):
    """Roda a etapa de GPU de um modelo: verifica, gera CSV + NPZ de cada técnica e a sanidade, com log.

    arq     : "vit", "convnext", "vgg19bn", "mobilenetv2", "googlenet" ou "xception"
    teste   : número do teste dos pesos (ex.: "C27", "B34", "16", "N42")
    tecnicas: lista de nomes (padrão: todas da arquitetura)
              ViT: rollout, legrad, grad_rollout | CNNs: gradcampp, scorecam, layercam
    sanidade: False pula a randomização em cascata
    retomar : True reaproveita o _ham.csv/_ham.npz de uma técnica se já existirem completos (ex.: a sessão caiu
              durante a sanidade) e roda só a sanidade. Só use se esses arquivos vieram da MESMA configuração
              (mesmos pesos e mesmo lote); na dúvida, deixe False e gere de novo.

    Lotes (None = padrão pensado para 6 GB de VRAM; aumente na GPU do Colab para ficar mais rápido):
    lote          : imagens processadas juntas (mapas + métricas). Padrão: 4 (Score-CAM: 2).
                    USE O MESMO VALOR EM TODAS AS TÉCNICAS DO MESMO MODELO: os sorteios da AOPC aleatória e da
                    Correlação de Fidelidade só saem idênticos entre as técnicas com o mesmo lote.
    batch_metricas: imagens perturbadas por forward na AOPC e na Correlação de Fidelidade. Padrão: 16 (VGG: 8).
                    Não muda os sorteios (feitos por imagem); é o que mais acelera a etapa das métricas.
    lote_sanidade : imagens por vez na randomização em cascata. Padrão: CNNs 2; ViT 4 (rollout) ou 2.
    batch_scorecam: só Score-CAM, máscaras por forward dentro da técnica. Padrão: 16 (VGG: 8).
    """
    if isinstance(tecnicas, str):
        tecnicas = [tecnicas]
    verificar(arq, teste)
    log = os.path.join(pasta_modelo(arq, teste), f"log_gerar_{arq}_{teste}.txt")
    with _log(log):
        t0 = time.time()
        if arq == "vit":
            rodar_vit(teste, tecnicas, sanidade, lote, batch_metricas, lote_sanidade, retomar)
        else:
            rodar_cnn(arq, teste, tecnicas, sanidade, lote, batch_metricas, lote_sanidade, batch_scorecam, retomar)
        print(f"fim: {arq} {teste} em {(time.time() - t0) / 60:.1f} min | arquivos em {pasta_modelo(arq, teste)}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    rodar(args[0], args[1], args[2:] or None, sanidade="--sem-sanidade" not in sys.argv)
