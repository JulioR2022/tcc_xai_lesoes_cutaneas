# Base de dados: HAM10000

## Origem

A **HAM10000** (*Human Against Machine with 10000 training images*; Tschandl et al., 2018) tem 10.015 imagens
dermatoscópicas coloridas de 600×450 pixels, em 7 classes:

| Classe | Diagnóstico | Imagens |
|---|---|---|
| `akiec` | Ceratose actínica e carcinoma intraepitelial (doença de Bowen) | 327 |
| `bcc` | Carcinoma basocelular | 514 |
| `bkl` | Ceratose benigna | 1.099 |
| `df` | Dermatofibroma | 115 |
| `mel` | Melanoma | 1.113 |
| `nv` | Nevo melanocítico | 6.705 |
| `vasc` | Lesão vascular | 142 |

Download no repositório oficial do [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T):

- `HAM10000_images_part_1.zip` e `HAM10000_images_part_2.zip` (imagens);
- `HAM10000_metadata` (colunas usadas: `image_id`, `lesion_id`, `dx`; aceita `.csv` ou `.tab`);
- `HAM10000_segmentations_lesion_tschandl.zip` (máscaras binárias de segmentação revisadas por dermatologista,
  usadas nas medidas de foco da H2; só são necessárias para regerar `resultados/xai/mascaras_teste_ham.npz`, que já está
  no repositório).

A mesma base também está no Kaggle (`kmader/skin-cancer-mnist-ham10000`), com os mesmos nomes de arquivo e metadata.

## Preparo (`dados/preparar_ham10000.py`)

```bash
python dados/preparar_ham10000.py --imagens <pasta> --metadata <caminho>/HAM10000_metadata.csv
# opcional: --mascaras <pasta-das-mascaras>   regera resultados/xai/mascaras_teste_ham.npz
# opcional: --somente-verificar <pasta>       compara a divisão sorteada com uma pasta já existente, sem copiar
```

1. **Redução da classe majoritária (`nv`).** Mantém 1 imagem por lesão (`lesion_id`), sorteada, e depois sorteia
   2.500 das 5.403 lesões únicas. As demais classes ficam inalteradas: a base passa de 10.015 para 5.810 imagens.
2. **Divisão por lesão.** Em cada classe, as **lesões** (não as imagens) são divididas em treino (70%), validação (20%)
   e teste (10%) com `train_test_split`. Todas as fotos de uma lesão ficam no mesmo subconjunto, o que evita vazamento
   de dados (a HAM10000 tem várias fotos da mesma lesão). O script confere que nenhuma lesão aparece em dois subconjuntos.

Os sorteios usam semente 42 e dependem só dos nomes dos arquivos e do metadata, então a divisão é a mesma em qualquer
máquina. O script foi conferido contra a divisão usada no TCC: os arquivos de cada pasta são idênticos.

Resultado (Tabela 2 da monografia):

| Classe | Treino | Validação | Teste | Total |
|---|---|---|---|---|
| akiec | 226 | 69 | 32 | 327 |
| bcc | 350 | 108 | 56 | 514 |
| bkl | 764 | 218 | 117 | 1.099 |
| df | 82 | 22 | 11 | 115 |
| mel | 769 | 224 | 120 | 1.113 |
| nv | 1.749 | 500 | 251 | 2.500 |
| vasc | 103 | 27 | 12 | 142 |
| **Total** | **4.043** | **1.168** | **599** | **5.810** |

Estrutura gerada (formato `ImageFolder` do torchvision):

```
dados/ham10000/dataset_organizado_dividido/
├── train/{akiec,bcc,bkl,df,mel,nv,vasc}/ISIC_*.jpg
├── val/...
└── test/...
```

## O que acontece durante o treino

O pré-processamento e o balanceamento restante são feitos *online*, nos notebooks de treino (ver
[treinamento.md](treinamento.md)): redimensionamento para 384×384 sem preservar a proporção, normalização com a média
e o desvio-padrão do ImageNet, *data augmentation* só no treino (espelhamentos e rotação) e `WeightedRandomSampler`.

## Máscaras de lesão (H2)

`resultados/xai/mascaras_teste_ham.npz` guarda, na ordem do `ImageFolder` do teste, a máscara de cada uma das 599
imagens redimensionada para 384×384 por vizinho mais próximo (continua binária), e os ids ISIC (`imagens`). A
análise reduz as máscaras à grade 24×24 dos mapas pela média de cada célula (fração da célula ocupada pela lesão).
Regerar as máscaras com `--mascaras` produz um arquivo idêntico ao incluído.
