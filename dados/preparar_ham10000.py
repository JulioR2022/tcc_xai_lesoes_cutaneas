"""Prepara a base HAM10000 exatamente como no TCC: redução da classe NV e divisão por lesão.

Etapas (Seção "Pipeline Experimental" da monografia):
  1. Redução da classe majoritária (nv): mantém 1 imagem por lesão (lesion_id) e sorteia 2.500 delas.
     As demais classes ficam inalteradas. Resultado: 10.015 -> 5.810 imagens.
  2. Divisão estratificada por classe em treino (70%), validação (20%) e teste (10%), sorteando LESÕES,
     e não imagens: todas as fotos de uma mesma lesão caem no mesmo subconjunto (sem vazamento).

Os sorteios usam semente 42 e dependem só dos nomes dos arquivos e do metadata, então o resultado é o mesmo
em qualquer máquina. O script confere, no fim, se as contagens batem com a Tabela 2 da monografia.

Entrada (download oficial, ver README):
  --imagens   pasta com as imagens ISIC_*.jpg (busca recursiva: pode apontar para a pasta que contém
              HAM10000_images_part_1 e HAM10000_images_part_2)
  --metadata  HAM10000_metadata.csv (ou .tab do Harvard Dataverse; precisa das colunas image_id, lesion_id e dx)

Saída:
  <destino>/dataset_organizado_dividido/{train,val,test}/{akiec,bcc,bkl,df,mel,nv,vasc}/ISIC_*.jpg

Uso (a partir da raiz do repositório):
  python dados/preparar_ham10000.py --imagens /caminho/HAM10000 --metadata /caminho/HAM10000_metadata.csv
  python dados/preparar_ham10000.py ... --mascaras /caminho/HAM10000_segmentations_lesion_tschandl
      (opcional: regera resultados/xai/mascaras_teste_ham.npz a partir das máscaras de segmentação)
  python dados/preparar_ham10000.py ... --somente-verificar dados/ham10000/dataset_organizado_dividido
      (não copia nada: só compara a divisão sorteada com uma pasta já existente)
"""

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NV_ALVO = 2500
TESTE_SIZE = 0.10
VAL_SIZE = 0.20
SEED = 42

# Tabela 2 da monografia (imagens por classe e subconjunto)
ESPERADO = {
    "akiec": (226, 69, 32), "bcc": (350, 108, 56), "bkl": (764, 218, 117), "df": (82, 22, 11),
    "mel": (769, 224, 120), "nv": (1749, 500, 251), "vasc": (103, 27, 12),
}


def ler_metadata(caminho):
    sep = "\t" if str(caminho).endswith(".tab") else ","
    meta = pd.read_csv(caminho, sep=sep)
    meta.columns = [c.strip().strip('"') for c in meta.columns]
    faltando = {"image_id", "lesion_id", "dx"} - set(meta.columns)
    if faltando:
        sys.exit(f"metadata sem as colunas {faltando}: {caminho}")
    return meta.set_index("image_id")


def reduzir_nv(nomes_nv, meta, alvo=NV_ALVO, seed=SEED):
    """Reproduz o undersampling do TCC sobre a lista de arquivos da classe nv.

    A sequência de chamadas ao `random` é a mesma do notebook original: random.seed(seed); uma
    random.choice por lesão (na ordem em que as lesões aparecem nos arquivos ordenados); random.shuffle
    das imagens mantidas; ficam as `alvo` primeiras.
    """
    random.seed(seed)
    por_lesao = defaultdict(list)
    for nome in sorted(nomes_nv):
        stem = Path(nome).stem
        lid = meta.loc[stem, "lesion_id"] if stem in meta.index else stem
        por_lesao[lid].append(nome)
    mantidas = [random.choice(fotos) for fotos in por_lesao.values()]
    print(f"[nv] {len(nomes_nv)} imagens, {len(por_lesao)} lesões únicas -> 1 imagem por lesão")
    if len(mantidas) <= alvo:
        return sorted(mantidas)
    random.shuffle(mantidas)
    return sorted(mantidas[:alvo])


def dividir_por_lesao(nomes, meta, seed=SEED):
    """Divide os arquivos de UMA classe em train/val/test sorteando lesões (mesma lógica do notebook original)."""
    nomes = sorted(nomes)
    img_lesao = {}
    for nome in nomes:
        stem = Path(nome).stem
        img_lesao[nome] = meta.loc[stem, "lesion_id"] if stem in meta.index else stem
    lesoes = sorted(set(img_lesao.values()))
    train_les, temp_les = train_test_split(lesoes, test_size=TESTE_SIZE + VAL_SIZE, random_state=seed)
    val_les, test_les = train_test_split(temp_les, test_size=TESTE_SIZE / (TESTE_SIZE + VAL_SIZE),
                                         random_state=seed)
    grupos = {"train": set(train_les), "val": set(val_les), "test": set(test_les)}
    return {s: [n for n in nomes if img_lesao[n] in les] for s, les in grupos.items()}, grupos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagens", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--destino", type=Path, default=Path(__file__).resolve().parent / "ham10000")
    ap.add_argument("--mascaras", type=Path, default=None)
    ap.add_argument("--somente-verificar", type=Path, default=None)
    args = ap.parse_args()

    meta = ler_metadata(args.metadata)
    arquivos = {p.name: p for p in args.imagens.rglob("ISIC_*.jpg") if not p.name.startswith("._")}
    if not arquivos:
        sys.exit(f"nenhuma imagem ISIC_*.jpg encontrada em {args.imagens}")

    # organiza por classe (dx do metadata)
    por_classe = defaultdict(list)
    for nome in arquivos:
        stem = Path(nome).stem
        if stem in meta.index:
            por_classe[meta.loc[stem, "dx"]].append(nome)
    print("imagens por classe:", {c: len(por_classe[c]) for c in CLASSES}, "| total", sum(map(len, por_classe.values())))

    # 1. redução da classe nv
    por_classe["nv"] = reduzir_nv(por_classe["nv"], meta)

    # 2. divisão por lesão, classe a classe
    divisao, lesoes_por_split = {}, defaultdict(set)
    for c in CLASSES:
        divisao[c], grupos = dividir_por_lesao(por_classe[c], meta)
        for s, les in grupos.items():
            lesoes_por_split[s].update(les)
        n = {s: len(v) for s, v in divisao[c].items()}
        print(f"{c:6s}: {n['train']:5d} treino | {n['val']:4d} validação | {n['test']:4d} teste")

    assert not (lesoes_por_split["train"] & lesoes_por_split["val"]), "vazamento treino/validação"
    assert not (lesoes_por_split["train"] & lesoes_por_split["test"]), "vazamento treino/teste"
    assert not (lesoes_por_split["val"] & lesoes_por_split["test"]), "vazamento validação/teste"
    print("ok: nenhuma lesão aparece em mais de um subconjunto")

    obtido = {c: tuple(len(divisao[c][s]) for s in ("train", "val", "test")) for c in CLASSES}
    if obtido != ESPERADO:
        print("ATENÇÃO: contagens diferentes da Tabela 2 da monografia:")
        for c in CLASSES:
            if obtido[c] != ESPERADO[c]:
                print(f"  {c}: obtido {obtido[c]}, esperado {ESPERADO[c]}")
    else:
        print("ok: contagens iguais às da Tabela 2 da monografia (4043 / 1168 / 599)")

    if args.somente_verificar:
        dif = 0
        for c in CLASSES:
            for s in ("train", "val", "test"):
                existente = {p.name for p in (args.somente_verificar / s / c).glob("*.jpg")}
                sorteado = set(divisao[c][s])
                if existente != sorteado:
                    dif += 1
                    print(f"  diferente: {s}/{c} (+{len(sorteado - existente)} / -{len(existente - sorteado)})")
        print("ok: divisão idêntica à pasta existente" if dif == 0 else f"{dif} pastas diferentes")
        return

    saida = args.destino / "dataset_organizado_dividido"
    if saida.exists() and any(saida.rglob("*.jpg")):
        sys.exit(f"a pasta de destino já tem imagens: {saida} (apague-a ou use outro --destino)")
    for c in CLASSES:
        for s, nomes in divisao[c].items():
            d = saida / s / c
            d.mkdir(parents=True, exist_ok=True)
            for nome in nomes:
                shutil.copy2(arquivos[nome], d / nome)
    print(f"imagens copiadas para {saida}")

    if args.mascaras:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from torchvision import datasets
        import xai_utils
        mask_dir = next((p.parent for p in args.mascaras.rglob("ISIC_*_segmentation.png")), None)
        if mask_dir is None:
            sys.exit(f"nenhuma máscara ISIC_*_segmentation.png em {args.mascaras}")
        out = Path(xai_utils.CAMINHOS["saida"]) / "mascaras_teste_ham.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        xai_utils.gerar_mascaras(datasets.ImageFolder(saida / "test"), str(mask_dir), str(out))
        print(f"máscaras do teste gravadas em {out}")


if __name__ == "__main__":
    main()
