# Treinamento e avaliação dos modelos

## Pipeline comum

Todas as arquiteturas usam o mesmo pipeline (`src/functions.py`):

- **Entrada:** 384×384, redimensionamento direto sem preservar a proporção (`stretch`), normalização do ImageNet
  (média `[0.485, 0.456, 0.406]`, desvio `[0.229, 0.224, 0.225]`).
- **Data augmentation (online, só no treino):** espelhamento horizontal e vertical e rotação aleatória
  (`create_transform_augmentation`). Padrão: probabilidade 0,2 e até 15°; VGG19-BN: 0,5 e até 30°.
- **Balanceamento:** `WeightedRandomSampler` com peso de cada imagem = 1 / n_classe^0,5 (`SAMPLER_EXPONENT = 0.5`).
- **Loss:** `CrossEntropyLoss` com *label smoothing*; em parte dos modelos, peso 1,5 só na classe melanoma.
- **Fine-tuning em uma etapa:** pesos do ImageNet, nova camada de classificação com 7 saídas, blocos iniciais
  congelados (com as estatísticas do BatchNorm fixas), resto do backbone com LR reduzido (`LR * BACKBONE_LR_FACTOR`)
  e cabeça com o LR completo.
- **Precisão mista (AMP)**, *batch* 16, semente 42 (`functions.set_seed`).
- **Early stopping com reversão** (`functions.train`): a cada época avalia na validação e guarda os pesos de menor
  `val_loss`. Após `PATIENCE` épocas sem melhora, volta aos melhores pesos e multiplica o LR por `FATOR_LR`; depois de
  `LR_PATIENCE` reduções sem melhora, encerra com os pesos da melhor época. O laço grava `checkpoint.pth` e
  `opitimizer.pth` na pasta de execução (ignorados pelo git).

## Modelos selecionados

Para cada arquitetura foram feitos vários experimentos; o selecionado é o de maior **acurácia macro no teste**.
Cada notebook de `notebooks/treino/` traz a configuração exata do teste selecionado.

| Notebook | Modelo (pesos ImageNet) | Otimizador | LR | Patience | LR Patience | Fator LR | Dropout | Label smoothing | Peso mel |
|---|---|---|---|---|---|---|---|---|---|
| `convnext_base_C27` | torchvision `convnext_base` (IMAGENET1K_V1) | AdamW (wd 0,05) | 0,0008 | 3 | 0 | 0,3 | 0,5 | 0,2 | 1,5 |
| `vit_b16_N42` | torchvision `vit_b_16` (IMAGENET1K_V1) | AdamW (wd 0,05) | 0,0005 | 3 | 2 | 0,1 | 0,5 | 0,1 | — |
| `vgg19bn_B34` | torchvision `vgg19_bn` | Lion (wd 0,01) | 0,00005 | 3 | 2 | 0,1 | 0,2 | 0,1 | — |
| `mobilenetv2_16` | torchvision `mobilenet_v2` | Lion (wd 0,01) | 0,00009 | 3 | 0 | 0,3 | 0,2 | 0,1 | 1,5 |
| `googlenet_05` | torchvision `googlenet` (IMAGENET1K_V1) | Lion | 0,00009 | 2 | 3 | 0,2 | 0,5 | 0,1* | —* |
| `xception_01` | timm `legacy_xception` | Lion (wd 0,05*) | 0,0005 | 3 | 2 | 0,1 | 0,4 | 0,1* | 1,5* |

\* valores não registrados no TCC (ver observações abaixo).

Congelamento e LR do corpo:

| Modelo | Congelado | LR do corpo |
|---|---|---|
| ConvNeXt-Base | `features[:4]` (stem, stage 1, downsample, stage 2); *stochastic depth* 0,4 | LR × 0,1 (`features[4:]` e LayerNorm da cabeça) |
| ViT-B/16 | `conv_proj`, `class_token` e `encoder.layers[:2]`; `pos_embedding` interpolado de 224 para 384 e treinável | LR × 0,1 (blocos 2–11, `encoder.ln` e `pos_embedding`) |
| VGG19-BN | `features[:7]` | LR × 0,05 (`features[7:]` e `classifier[:6]`) |
| MobileNetV2 | `features[:3]` | LR × 0,5 |
| GoogLeNet | stem (`conv1` a `maxpool2`)* | LR × 0,1* |
| Xception | stem + `block1` a `block5`* | LR × 0,1* |

### Observações

- **GoogLeNet (teste 05):** o notebook original não foi preservado; `googlenet_05.ipynb` foi reconstruído. Estão
  garantidos os hiperparâmetros da Tabela 6 (Lion, LR 0,00009, Patience 2, LR Patience 3, Fator LR 0,2, dropout 0,5) e a
  arquitetura dos pesos (cabeças auxiliares com Dropout 0,8 + Linear, somadas à loss com peso 0,3 cada;
  `transform_input=True`, que o torchvision liga ao usar os pesos do ImageNet). Congelamento, fator do LR do corpo,
  *weight decay*, *label smoothing* e peso da melanoma são suposições por analogia com as outras CNNs.
- **Xception (teste 01):** o notebook foi sobrescrito por testes posteriores. Os hiperparâmetros da Tabela 6 estão
  garantidos; os demais foram mantidos como no notebook de treino da Xception, que entre os testes só alterou os
  valores da Tabela 6. O antigo nome `xception` do timm hoje se chama `legacy_xception`.
- O treino em GPU não é bit a bit determinístico entre placas e versões do PyTorch: retreinar dá resultados
  próximos, não idênticos aos da monografia.

## Avaliação

O fim de cada notebook avalia no teste (599 imagens): acurácia micro e macro, *precision*, *recall* e F1 (macro e
*weighted*), métricas por classe, matriz de confusão e complexidade (parâmetros, GMACs e GFLOPs com o `calflops`,
entrada 1×3×384×384, só a propagação direta).

`src/avaliar.py` regera as Tabelas 7, 8 e 9 da monografia para os seis modelos de uma vez:

```bash
python src/avaliar.py            # predições salvas na rodada de XAI (resultados/xai/<arq>/*_ham.csv): valores exatos
python src/avaliar.py --pesos    # recalcula a partir de pesos/<prefixo>_teste<id>.pth, em fp32
```

As métricas da monografia vêm das predições em fp32 da rodada de XAI. A avaliação no fim dos notebooks de treino usa
AMP, que pode trocar a classe de imagens no limite (no TCC, 1 imagem da GoogLeNet e 1 da MobileNetV2), e outra GPU
pode trocar outras (1 imagem da Xception entre o Colab e uma RTX 3060). Essas trocas mudam as métricas na terceira ou
quarta casa decimal.

A complexidade só depende da arquitetura, então `avaliar.py` a calcula mesmo sem os pesos.

| Modelo | Parâmetros | GMACs | GFLOPs |
|---|---|---|---|
| VGG19-BN | 139.609.927 | 57,45 | 115,09 |
| ViT-B/16 | 86.095.879 | 49,35 | 98,77 |
| ConvNeXt-Base | 87.573.639 | 45,12 | 90,40 |
| Xception | 20.821.295 | 13,43 | 26,95 |
| GoogLeNet | 5.607.079 | 4,40 | 8,84 |
| MobileNetV2 | 2.232.839 | 0,88 | 1,80 |

## Nomes dos pesos

Os notebooks salvam `pesos/<prefixo>_teste<id>.pth` (só o `state_dict`), e é esse nome que a XAI procura:

| Arquitetura (`ARQ` na XAI) | Arquivo |
|---|---|
| `convnext` | `pesos/convnext_testeC27.pth` |
| `vit` | `pesos/vit_testeN42.pth` |
| `vgg19bn` | `pesos/vgg_testeB34.pth` |
| `mobilenetv2` | `pesos/mobilenet_teste16.pth` |
| `googlenet` | `pesos/googlenet_teste05.pth` |
| `xception` | `pesos/xception_teste01.pth` |

Na XAI, o ViT treinado no torchvision é convertido para o `vit_base_patch16_224` do timm
(`xai_utils.convert_torchvision_to_timm`), que expõe as matrizes de atenção usadas pelas técnicas.
