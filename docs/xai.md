# Explicabilidade (XAI): geração, métricas e análise da H1 e da H2

Todo o código está em `src/xai_utils.py`. A geração (GPU) é feita por `notebooks/xai/01_gerar_mapas.ipynb`, e a
análise estatística (sem GPU) por `notebooks/xai/03_analise_h1_h2.ipynb`.

## Configuração comum

- **Imagens:** as 599 do teste, com o pré-processamento do treino (384×384 `stretch`, normalização do ImageNet).
- **Classe explicada:** a predita. Nos erros, as técnicas que dependem da classe também geram o mapa da **classe real** (H2.3).
- **Grade comum:** todos os mapas são reduzidos por *average pooling* adaptativo para 24×24 células (16×16 pixels cada).
- **Perturbação:** a região perturbada é trocada pela média do conjunto, que vale 0 após a normalização.
- **Semente 42** em todos os sorteios. Os sorteios da AOPC aleatória e da Correlação de Fidelidade dependem do
  tamanho do lote (`LOTE`): o TCC usou `LOTE = 8` em todas as combinações, o que garante que as técnicas de um mesmo
  modelo sejam avaliadas sobre as mesmas perturbações. Mantenha esse valor para reproduzir os arquivos.

## Técnicas (18 combinações)

| Arquitetura | Técnicas | Camada-alvo |
|---|---|---|
| VGG19-BN | Grad-CAM++, Score-CAM, LayerCAM | `features[-1]` |
| GoogLeNet | Grad-CAM++, Score-CAM, LayerCAM | `inception5b` |
| MobileNetV2 | Grad-CAM++, Score-CAM, LayerCAM | `features[-1]` |
| Xception | Grad-CAM++, Score-CAM, LayerCAM | `act4` |
| ConvNeXt-Base | Grad-CAM++, Score-CAM, LayerCAM | `features[-1]` |
| ViT-B/16 | Attention Rollout, Gradient Rollout, LeGrad | atenção de todos os blocos |

- As técnicas CAM usam a biblioteca `grad-cam` 1.5.7. As do ViT estão implementadas em `xai_utils.py`
  (`AttentionRollout`, `GradAttentionRollout`, `LeGrad`) sobre o ViT do timm.
- **Attention Rollout:** combina as camadas com `0,5·W + 0,5·I`; não depende da classe (sem mapa da classe real).
- **LeGrad:** agrega a partir do bloco 6 (`START_LAYER = 6`, contado de zero), escolhido numa amostra piloto de 49
  imagens (7 por classe) pelo maior ganho de AOPC mediano: 0 → 0,258; **6 → 0,310**; 10 → 0,290
  (`resultados/xai/vit/vit_N42_legrad_start_layer.csv`).
- **Mapas degenerados da ConvNeXt:** em `features[-1]` as ativações têm sinal (a camada termina numa conexão residual,
  sem ReLU). O Grad-CAM++ e o Score-CAM aplicam a ReLU só no fim, então algumas imagens geram mapa todo zero:
  122/599 (Grad-CAM++), 143/599 (Score-CAM) e 1/599 (LayerCAM). Na H1 eles contam como falha (Correlação de Fidelidade
  e ganho de AOPC iguais a 0); na H2 ficam de fora das medidas de foco (por isso a ConvNeXt tem 598 imagens válidas).

## Métricas da H1

| Métrica | Como é calculada | Parâmetros |
|---|---|---|
| **AOPC (MoRF) e ganho** | remove as regiões em ordem decrescente de relevância, acumulando, e mede a queda da probabilidade da classe predita; repete em ordem aleatória. `ganho = AOPC_mapa − AOPC_aleatório` | 20 passos até a oclusão total |
| **Correlação de Fidelidade** | sorteia subconjuntos de regiões, perturba cada um a partir da imagem original e calcula o Pearson entre a relevância somada do mapa no subconjunto e a queda da probabilidade | 50 subconjuntos de 5% das regiões (29 de 576); estabilidade com 2% e 10% em `02_faith_porcentagens.ipynb` |
| **Sanidade (randomização em cascata)** | reinicializa as camadas de uma cópia do modelo, da saída para a entrada, e mede o Spearman entre o mapa de cada etapa e o original | todas as 599 imagens; Score-CAM em 35 (5 por classe) pelo custo |

**Nível de referência da sanidade:** Spearman médio (e desvio-padrão) entre os mapas de 3.000 pares aleatórios de
imagens diferentes no modelo original.

**Critério de aprovação** (os dois ao mesmo tempo):

1. **Sanidade:** `d = (ρ_meio − ref) / dp_ref ≤ 0,2`, sendo `ρ_meio` o Spearman médio na metade da cascata.
2. **Fidelidade:** mediana da Correlação de Fidelidade > 0, Wilcoxon contra zero unilateral com p < 0,05.

**Escolha:** entre as aprovadas, a de maior mediana da Correlação de Fidelidade; diferenças menores que 0,01 contam como
empate, desempatado pelo maior ganho de AOPC mediano. A AOPC fica só como desempate porque a remoção acumulada tira
a imagem da distribuição de treino e derruba a confiança de forma parecida com o mapa e com a ordem aleatória.

| Modelo | Escolhida | Observação |
|---|---|---|
| ConvNeXt-Base | LayerCAM | Score-CAM reprovado (Correlação de Fidelidade mediana 0, mapas degenerados) |
| ViT-B/16 | LeGrad | Gradient Rollout e Attention Rollout reprovados na sanidade |
| VGG19-BN | LayerCAM | |
| MobileNetV2 | LayerCAM | Score-CAM reprovado na sanidade |
| GoogLeNet | Grad-CAM++ | empate na fidelidade com as outras duas, desempate pela AOPC |
| Xception | Grad-CAM++ | empate na fidelidade com LayerCAM, desempate pela AOPC |

## Medidas de foco da H2

Com o mapa normalizado para somar 1 (`R_i`) e a máscara na grade 24×24 (`M_i` = fração da célula ocupada pela lesão):

- fração da relevância na lesão `f = Σ R_i·M_i` e área da lesão `a = (1/576) Σ M_i`;
- **concentração normalizada** `(f − a) / (1 − a)`: medida principal. 1 = toda a relevância na lesão, 0 = acaso
  (`f = a`), negativo = relevância preferencialmente na pele ao redor;
- **dispersão:** menor fração das 576 células que acumula 50% da relevância (menor = mapa mais compacto).

## Testes da H2 (α = 0,05)

| Análise | Comparação | Teste | Efeito |
|---|---|---|---|
| H2.1 | concentração entre as 7 classes, só acertos | Kruskal-Wallis | ε² |
| H2.2 | acertos × erros, geral e por faixa de confiança `[0;0,5)`, `[0,5;0,8)`, `[0,8;1]` | Mann-Whitney bilateral | r |
| H2.2 | erros de cada confusão (`nv↔mel`, `bkl↔mel`) × acertos da mesma classe real | Mann-Whitney bilateral | r |
| H2.3 | mapa da classe predita × mapa da classe real nos erros, em todos os erros e por classe real (classes com < 5 erros só descritivas) | Wilcoxon pareado bilateral | r |

A inspeção visual escolhe as imagens automaticamente: por classe, o acerto de concentração normalizada mediana; por
sentido de confusão, os três erros de maior confiança.

## Arquivos gerados (`resultados/xai/<arq>/`)

| Arquivo | Conteúdo |
|---|---|
| `<arq>_<teste>_<tec>_ham.csv` | por imagem: `imagem`, `classe_real`, `classe_predita`, `acertou`, `confianca`, `prob_classe_real`, `aopc`, `aopc_aleatorio`, `ganho_aopc`, `aopc_norm`, `faith_corr` |
| `<arq>_<teste>_<tec>_ham.npz` | `mapas` (599×24×24), `imagens`, `curva_morf` e `curva_aleatoria` (599×21), `idx_classe_real` e `mapas_classe_real` (erros) |
| `<arq>_<teste>_<tec>_sanidade.csv` | por imagem × etapa da cascata: `etapa`, `camada`, `spearman` |
| `<arq>_<teste>_<tec>_ham_foco.csv` | o `_ham.csv` + `mapa_vazio`, `fracao_lesao`, `area_lesao`, `concentracao`, `concentracao_norm`, `dispersao` (gerado pela análise) |
| `log_gerar_<arq>_<teste>.txt` | log da geração, com versões das bibliotecas e GPU |
| `faith_porcentagens/` | Correlação de Fidelidade com 2%, 5% e 10% (por imagem × técnica) |

As tabelas da análise ficam em `resultados/xai/tabelas/` (ver a correspondência com a monografia no README).

## Como rodar

```bash
# geração (GPU): uma técnica por vez, ou todas as de um modelo
python src/xai_utils.py convnext C27 layercam
python src/xai_utils.py vit N42                 # as três técnicas do ViT + sanidade
```

ou `01_gerar_mapas.ipynb` (com `COLAB = True` no Google Colab: clona o repositório e usa o Google Drive para os pesos,
o teste e a saída). Os lotes padrão do script são pensados para 6 GB de VRAM; para reproduzir os sorteios do TCC passe
`lote=8` (o notebook já usa esse valor).

Tempo aproximado (Colab, T4/L4/A100): de minutos (MobileNetV2, LayerCAM) a algumas horas (Score-CAM e sanidade nos
modelos grandes). Versões usadas: Python 3.13, torch 2.14.1, torchvision 0.29.1, timm 1.0.31, grad-cam 1.5.7.

Depois, sem GPU:

```bash
jupyter notebook notebooks/xai/03_analise_h1_h2.ipynb
```

As tabelas regeneradas a partir dos arquivos incluídos são idênticas às do repositório (conferido).
