# Classificação de lesões cutâneas com CNNs e ViT e avaliação de explicações (XAI)

Código, resultados intermediários e instruções para reproduzir o Trabalho de Conclusão de Curso de
**Guilherme Silva Dutra** e **Júlio Roberto da Silva Neto** (Engenharia de Software, Universidade de Brasília, 2026),
orientado pelo **Prof. Dr. Fabiano Araujo Soares**.

O trabalho treina seis arquiteturas na base **HAM10000** (7 classes de lesões dermatoscópicas), compara o desempenho
e o custo computacional e avalia as explicações geradas por técnicas de XAI em duas hipóteses:

- **H1 (confiabilidade):** os mapas de saliência são fiéis ao modelo (Correlação de Fidelidade, AOPC) e sensíveis aos
  pesos aprendidos (teste de sanidade)? Escolhe-se a técnica mais confiável de cada arquitetura.
- **H2 (foco espacial):** com a técnica escolhida, a relevância se concentra na lesão? O foco muda entre as classes
  (H2.1), entre acertos e erros e nas confusões clínicas (H2.2) e entre o mapa da classe predita e o da classe real (H2.3)?

## Resultados principais

Modelos selecionados (maior acurácia macro no teste, 599 imagens) — Tabelas 7 e 9 da monografia:

| Modelo | Teste | Acc. micro | Acc. macro | F1 macro | Parâmetros | GFLOPs (384×384) |
|---|---|---|---|---|---|---|
| ConvNeXt-Base | C27 | 0,7963 | **0,8313** | 0,8025 | 87,6 M | 90,40 |
| ViT-B/16 | N42 | 0,7963 | 0,8274 | **0,8250** | 86,1 M | 98,77 |
| VGG19-BN | B34 | 0,8063 | 0,8068 | 0,8025 | 139,6 M | 115,09 |
| MobileNetV2 | 16 | **0,8080** | 0,7963 | 0,8023 | 2,2 M | 1,80 |
| GoogLeNet | 05 | 0,7780 | 0,7643 | 0,7723 | 5,6 M | 8,84 |
| Xception | 01 | 0,7529 | 0,7425 | 0,7297 | 20,8 M | 26,95 |

Técnica de XAI escolhida na H1 e foco na lesão (H2, concentração normalizada mediana: 0 = acaso, 1 = toda a
relevância na lesão):

| Modelo | Técnica escolhida | Correlação de Fidelidade (mediana) | Concentração normalizada (mediana) |
|---|---|---|---|
| ConvNeXt-Base | LayerCAM | 0,147 | 0,747 |
| ViT-B/16 | LeGrad | 0,131 | 0,152 |
| VGG19-BN | LayerCAM | 0,363 | 0,315 |
| MobileNetV2 | LayerCAM | 0,258 | 0,639 |
| GoogLeNet | Grad-CAM++ | 0,547 | 0,497 |
| Xception | Grad-CAM++ | 0,481 | 0,766 |

Os valores completos estão em [resultados/](resultados/).

## Estrutura do repositório

```
├── dados/
│   └── preparar_ham10000.py        # redução da classe NV + divisão por lesão (70/20/10), semente 42
├── src/
│   ├── functions.py                # transforms, dataloaders, laço de treino com early stopping, métricas, gráficos
│   ├── xai_utils.py                # técnicas de XAI, AOPC, Correlação de Fidelidade, sanidade, medidas de foco
│   └── avaliar.py                  # regera as tabelas de classificação (métricas, acurácia por classe, complexidade)
├── notebooks/
│   ├── treino/                     # um notebook por arquitetura, com a configuração do teste selecionado
│   └── xai/
│       ├── 01_gerar_mapas.ipynb    # mapas + métricas da H1 + sanidade (GPU; local ou Colab)
│       ├── 02_faith_porcentagens.ipynb  # estabilidade da Correlação de Fidelidade (2%, 5%, 10%)
│       └── 03_analise_h1_h2.ipynb  # análise estatística da H1 e da H2 (sem GPU)
├── figuras/                        # scripts das figuras da monografia (H1, H2 e apêndices)
├── resultados/
│   ├── classificacao/              # Tabelas 7, 8 e 9 e matrizes de confusão
│   └── xai/                        # saídas da XAI por modelo (CSV por imagem, mapas .npz, sanidade) e tabelas/
└── docs/                           # documentação detalhada de cada etapa
```

## Como reproduzir

Há dois níveis de reprodução:

1. **Conferir as tabelas e figuras a partir dos resultados incluídos** (sem GPU, minutos): passos 0, 4 e 5.
   As saídas da XAI do TCC (mapas, métricas por imagem e sanidade, ~38 MB) já estão em `resultados/xai/`.
2. **Refazer tudo do zero** (GPU com CUDA, dezenas de horas): passos 0 a 5.

Os pesos treinados (~1,3 GB) não estão no repositório; para a reprodução completa eles são gerados no passo 2.

### 0. Ambiente

```bash
git clone https://github.com/GuiDutra21/tcc-xai-lesoes-cutaneas.git
cd tcc-xai-lesoes-cutaneas
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # ajuste à sua GPU/CUDA
pip install -r requirements.txt
```

### 1. Base de dados

Baixe do [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) (repositório oficial da HAM10000):
`HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip`, `HAM10000_metadata` e, para refazer as máscaras,
`HAM10000_segmentations_lesion_tschandl.zip`. Descompacte e rode:

```bash
python dados/preparar_ham10000.py --imagens <pasta-com-as-imagens> --metadata <caminho>/HAM10000_metadata.csv
```

O script cria `dados/ham10000/dataset_organizado_dividido/{train,val,test}/<classe>/` com 4.043 / 1.168 / 599
imagens e confere as contagens com a Tabela 2 da monografia. Detalhes em [docs/dados.md](docs/dados.md).

### 2. Treino (GPU)

Rode os notebooks de [notebooks/treino/](notebooks/treino/). Cada um treina, salva os pesos em
`pesos/<prefixo>_teste<id>.pth` e avalia no teste. Hiperparâmetros e observações em
[docs/treinamento.md](docs/treinamento.md).

### 3. XAI (GPU)

Rode [notebooks/xai/01_gerar_mapas.ipynb](notebooks/xai/01_gerar_mapas.ipynb) para cada arquitetura × técnica
(18 combinações) e, opcionalmente, [02_faith_porcentagens.ipynb](notebooks/xai/02_faith_porcentagens.ipynb).
Os arquivos vão para `resultados/xai/<arq>/`. Detalhes em [docs/xai.md](docs/xai.md).

### 4. Tabelas de classificação

```bash
python src/avaliar.py            # a partir das predições salvas em resultados/xai (iguais às da monografia)
python src/avaliar.py --pesos    # recalcula as predições a partir de pesos/ (precisa do passo 2)
```

### 5. Análise da H1 e da H2 e figuras

Rode [notebooks/xai/03_analise_h1_h2.ipynb](notebooks/xai/03_analise_h1_h2.ipynb): regera as tabelas de
`resultados/xai/tabelas/` (devem sair idênticas às incluídas) e as figuras em `resultados/xai/figuras/`.
Depois, os scripts de [figuras/](figuras/) geram as figuras finais da monografia (rodar da raiz do repositório):

```bash
python figuras/figuras_apendice_h1.py   # sanidade, Correlação de Fidelidade e curvas MoRF por arquitetura
python figuras/figuras_h2_classes.py    # foco por classe da ConvNeXt e do ViT (H2.1)
python figuras/figura_morfologia_h2.py  # mesma imagem nas seis arquiteturas
python figuras/gerar_h2_faixas.py       # acertos x erros por faixa de confiança (H2.2)
python figuras/gerar_h2_tipicos.py      # exemplo típico de cada classe (precisa da base)
python figuras/gerar_h2_erros.py        # erros de alta confiança: mapa predito x mapa real (precisa da base)
```

## Correspondência com a monografia

| Monografia | Onde está no repositório |
|---|---|
| Tabela 2 (divisão treino/validação/teste) | `dados/preparar_ham10000.py` |
| Tabela 6 (hiperparâmetros) | célula de configuração de cada notebook em `notebooks/treino/`; [docs/treinamento.md](docs/treinamento.md) |
| Tabelas 7, 8 e 9 e matrizes de confusão | `src/avaliar.py` → `resultados/classificacao/` |
| Tabelas 10 a 13 (H1: sanidade, fidelidade, AOPC e aprovação) | `03_analise_h1_h2.ipynb` → `resultados/xai/tabelas/h1_tabela.csv` |
| Estabilidade da Correlação de Fidelidade (2%, 5%, 10%) | `02_faith_porcentagens.ipynb` → `resultados/xai/tabelas/faith_porcentagens_resumo.csv` |
| Tabela 14 (perfil global do foco) | `h2_perfil_global.csv` |
| Tabela 15 (H2.1: foco por classe, Kruskal-Wallis) | `h2_concentracao_por_classe.csv`, `h2_testes_classe.csv` |
| Tabelas 16 a 23 (H2.2: acertos × erros, faixas de confiança e confusões) | `h2_acertos_erros.csv`, `h2_confusoes.csv` |
| Tabelas 24 e 25 (H2.3: mapa da classe real nos erros, Wilcoxon pareado) | `h2_mapa_classe_real.csv`, `h2_mapa_classe_real_por_classe.csv` |
| Figuras dos resultados e dos apêndices | `03_analise_h1_h2.ipynb` e `figuras/` → `resultados/xai/figuras/` |

## Observações sobre a reprodutibilidade

- **Sementes fixas** (42) no preparo dos dados, no treino e nos sorteios da XAI. Mesmo assim, o treino em GPU não é
  bit a bit determinístico entre placas e versões do PyTorch: retreinar dá resultados próximos, não idênticos.
- **Predições salvas:** as métricas da monografia vêm das predições em precisão total (fp32) gravadas na rodada de
  XAI (`resultados/xai/<arq>/*_ham.csv`). Recalcular a partir dos pesos em outra GPU pode trocar a classe de imagens
  no limite (no TCC, 1 imagem da Xception muda entre a GPU do Colab e uma RTX 3060).
- **GoogLeNet (teste 05):** o notebook de treino original não foi preservado. `notebooks/treino/googlenet_05.ipynb`
  foi reconstruído com os hiperparâmetros da Tabela 6 e a arquitetura dos pesos; os valores não registrados estão
  marcados como suposição no notebook.
- **Xception (teste 01):** o notebook foi sobrescrito por testes posteriores; os hiperparâmetros da Tabela 6 estão
  garantidos, e os demais foram mantidos como no notebook de treino da Xception.
- **Estabilidade da Correlação de Fidelidade:** a tabela incluída cobre cinco modelos; para a Xception, rode
  `02_faith_porcentagens.ipynb` com o teste 01.

## Licença

Este projeto está licenciado sob a [Licença MIT](LICENSE) para o código. A base HAM10000 tem termos de uso próprios; consulte os termos no Harvard Dataverse antes de redistribuir as imagens.
