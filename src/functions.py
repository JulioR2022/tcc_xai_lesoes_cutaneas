import os
import random
import torch
import zipfile
import numpy as np
from tqdm import tqdm
from torch import nn
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from timeit import default_timer as timer
from torchvision import datasets, transforms
from calflops import calculate_flops
import torchvision

def extract_dataset(path_zip, path_destiny):
    """Extract a local .zip file to the destination folder."""
    os.makedirs(path_destiny, exist_ok=True)
    with zipfile.ZipFile(path_zip, 'r') as zip_ref:
        zip_ref.extractall(path_destiny)

    message = f'Content extracted to: {path_destiny}'
    message += '\n' + os.listdir(path_destiny).__str__()
    return message

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility.

    Must be called at the very top of the notebook, before creating
    datasets, model and dataloaders. Re-call it before training if you
    re-execute only the train cell.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Seed each DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def count_images(path: str, extensions={'.jpg', '.jpeg', '.png', '.bmp', '.webp'}):
    """Count the total number of images in a directory."""
    total = 0
    for root, _, files in os.walk(path):
        total += sum(1 for file in files if os.path.splitext(file)[1].lower() in extensions)
    return total

def mean_std(dataset_root, height=224, width=224, batch_size=16, num_workers=2):
    
    stats_transform = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(root=dataset_root, transform=stats_transform)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_images = 0

    for images, _ in loader:
        b = images.size(0)
        images = images.view(b, images.size(1), -1)  # (B, C, H*W)
        mean += images.mean(dim=2).sum(dim=0)
        std += images.std(dim=2).sum(dim=0)
        total_images += b

    mean /= total_images
    std /= total_images
    print(mean)
    print(std)
    return mean.tolist(), std.tolist()

RESIZE_MODES = ("stretch", "crop", "pad", "random_crop")

class PadToAspect:
    """Pad a PIL image (centered) so it matches the target aspect ratio."""
    def __init__(self, height, width, fill=0):
        self.ratio = width / height
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        if w / h > self.ratio:
            new_w, new_h = w, round(w / self.ratio)
        else:
            new_w, new_h = round(h * self.ratio), h
        pad_left = (new_w - w) // 2
        pad_top = (new_h - h) // 2
        padding = (pad_left, pad_top, new_w - w - pad_left, new_h - h - pad_top)
        return transforms.functional.pad(img, padding, fill=self.fill)

def resize_ops(height, width, resize_mode="stretch", train=False, crop_scale=(0.7, 1.0)):
    """Return the resize transforms for the chosen mode.

    stretch: resize straight to (height, width), distorting the aspect ratio
    crop: resize keeping the aspect ratio and center crop the excess
    pad: pad to the target aspect ratio, then resize (nothing is cut)
    random_crop: RandomResizedCrop on train and the same as crop on val/test
    """
    if resize_mode not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}, got {resize_mode!r}")

    if resize_mode == "stretch":
        return [transforms.Resize(size=(height, width))]
    if resize_mode == "pad":
        return [PadToAspect(height, width), transforms.Resize(size=(height, width))]
    if resize_mode == "random_crop" and train:
        ratio = width / height
        return [transforms.RandomResizedCrop(size=(height, width), scale=crop_scale,
                                             ratio=(ratio * 0.9, ratio * 1.1))]
    # crop, and random_crop on val/test
    return [transforms.Resize(size=max(height, width)), transforms.CenterCrop(size=(height, width))]

def create_transform_augmentation(
    dataset_root,
    height=224,
    width=224,
    mean=None,
    std=None,
    params=None,
    resize_mode="stretch",
):
    """Create the transforms with data augmentation"""
    if params is None:
        params = {
            "h_flip_size": 0.2,
            "v_flip_size": 0.2,
            "rotation": 15,
            "color_jitter": 0,
        }
    if not mean or not std:
        mean, std = mean_std(dataset_root)

    color_jitter = params.get("color_jitter", 0)
    crop_scale = params.get("crop_scale", (0.7, 1.0))

    transfom = transforms.Compose([
    *resize_ops(height, width, resize_mode),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
    ])

    train_transform = transforms.Compose([
    *resize_ops(height, width, resize_mode, train=True, crop_scale=crop_scale),
    transforms.RandomHorizontalFlip(p=params["h_flip_size"]),
    transforms.RandomVerticalFlip(p=params["v_flip_size"],),
    transforms.RandomRotation(degrees=params["rotation"]),
    transforms.ColorJitter(
        brightness=color_jitter,
        contrast=color_jitter,
        saturation=color_jitter,
        hue=0,
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
    ])
        
    return train_transform, transfom, transfom

def create_transform(
    dataset_root,
    height=224,
    width=224,
    mean=None,
    std=None,
    resize_mode="stretch",
):
    """Create the transforms"""
    if not mean or not std:
        mean, std = mean_std(dataset_root)

    transform = transforms.Compose([
    *resize_ops(height, width, resize_mode),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
    ])
    
    return transform, transform, transform

class SelectiveAugmentationImageFolder(Dataset):
    """Apply augmentation only to selected class names in an ImageFolder dataset."""

    def __init__(self, root, base_transform, augmented_transform, classes_to_augment):
        self.dataset = datasets.ImageFolder(root=root, transform=None, target_transform=None)
        self.base_transform = base_transform
        self.augmented_transform = augmented_transform
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        self.samples = self.dataset.samples
        self.targets = self.dataset.targets

        classes_to_augment = set(classes_to_augment)
        unknown_classes = sorted(classes_to_augment - set(self.class_to_idx.keys()))
        if unknown_classes:
            available = ", ".join(self.class_to_idx.keys())
            unknown = ", ".join(unknown_classes)
            raise ValueError(
                f"Unknown classes in classes_to_augment: {unknown}. "
                f"Available classes: {available}"
            )

        self.augmented_class_indices = {
            self.class_to_idx[class_name] for class_name in classes_to_augment
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, target = self.samples[index]
        image = self.dataset.loader(image_path)

        use_aug = target in self.augmented_class_indices
        transform = self.augmented_transform if use_aug else self.base_transform
        if transform is not None:
            image = transform(image)

        return image, target


def create_dataset(
    dir,
    transform,
    classes_to_augment=None,
    augmented_transform=None,
):
    """Use ImageFolder to create dataset(s).

    If classes_to_augment is provided, transform is used as base transform for all
    classes and augmented_transform is applied only to the selected classes.
    """
    if classes_to_augment:
        if augmented_transform is None:
            raise ValueError(
                "augmented_transform must be provided when classes_to_augment is set"
            )
        return SelectiveAugmentationImageFolder(
            root=dir,
            base_transform=transform,
            augmented_transform=augmented_transform,
            classes_to_augment=classes_to_augment,
        )

    dataset = datasets.ImageFolder(
        root=dir,
        transform=transform,
        target_transform=None,
    )
    return dataset

def compute_sample_weights(dataset, exponent=1.0):
    """Weight each sample by 1 / n_class**exponent.

    exponent=1 is inverse frequency. exponent=0.5 is the milder square-root version.
    """
    class_counts = torch.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        class_counts[label] += 1

    class_weights = 1.0 / class_counts.pow(exponent)

    sample_weights = torch.tensor([
        class_weights[label] for _, label in dataset.samples
    ])

    return sample_weights

def create_dataloader(
    train_data,
    test_data,
    val_data,
    device,
    num_works=0,
    batch_size=16,
    oversample=False,
    seed=42,
    sampler_exponent=1.0,
):
    """Create the dataloader for the training, val and test datasets."""
    if num_works is None:
        num_works = 0

    pin = device == 'cuda'
    persistent = num_works > 0

    g = torch.Generator()
    g.manual_seed(seed)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_works,
        pin_memory=pin,
        persistent_workers=persistent,
        worker_init_fn=seed_worker,
    )
    if num_works > 0:
        loader_kwargs['prefetch_factor'] = 2

    if oversample:
        from torch.utils.data import WeightedRandomSampler
        sample_weights = compute_sample_weights(train_data, exponent=sampler_exponent)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_data),
            replacement=True,
            generator=g,
        )
        train_dataloader = DataLoader(
            dataset=train_data,
            sampler=sampler,
            **loader_kwargs,
        )
    else:
        train_dataloader = DataLoader(
            dataset=train_data,
            shuffle=True,
            generator=g,
            **loader_kwargs,
        )

    test_dataloader = DataLoader(
        dataset=test_data,
        shuffle=False,
        **loader_kwargs,
    )
    
    val_dataloader = DataLoader(
        dataset=val_data,
        shuffle=False,
        **loader_kwargs,
    )

    return train_dataloader, test_dataloader, val_dataloader


def count_parameters(model: torch.nn.Module):
    """Count model parameters, optionally only trainable ones."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def get_model_complexity(
    model: torch.nn.Module,
    input_shape=(1, 3, 224, 224),
    include_backpropagation=False,
    print_results=False,
    print_detailed=False,
):
    """Return trainable params, total params, GMACs, and GFLOPs using calflops."""

    trainable_params = count_parameters(model)

    flops, macs, params = calculate_flops(
        model=model,
        input_shape=input_shape,
        include_backPropagation=include_backpropagation,
        print_results=print_results,
        print_detailed=print_detailed,
        output_as_string=False,
    )

    return {
        "params_trainable": trainable_params,
        "params_total": sum(p.numel() for p in model.parameters()),
        "gmacs": macs / 1e9,
        "gflops": flops / 1e9,
    }

def train_step(
    device,
    model,
    dataloader,
    loss_fn,
    optimizer,
    non_blocking,
    metrics,           
    scaler=None,
    use_amp=False,
):
    model.train()
    train_loss = 0.0

    # Reset metrics
    for metric in metrics.values():
        metric.reset()

    for X, y in dataloader:
        X = X.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
            logits = model(X)
            if isinstance(logits, torchvision.models.GoogLeNetOutputs):
                loss_main = loss_fn(logits.logits, y)
                loss_aux1 = loss_fn(logits.aux_logits1, y)
                loss_aux2 = loss_fn(logits.aux_logits2, y)
                loss = loss_main + 0.3 *loss_aux1 + 0.3 * loss_aux2
            else:
                loss = loss_fn(logits, y)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        train_loss += loss.item()
        raw_logits = logits.logits if isinstance(logits, torchvision.models.GoogLeNetOutputs) else logits
        preds = torch.argmax(raw_logits, dim=1)

        for metric in metrics.values():
            metric.update(preds, y)

    return {
        'loss': train_loss / len(dataloader),
        'acc_micro': metrics['acc_micro'].compute().item(),
        'acc_macro': metrics['acc_macro'].compute().item(),
        'precision_weighted': metrics['precision_weighted'].compute().item(),
        'precision_macro': metrics['precision_macro'].compute().item(),
        'recall_weighted': metrics['recall_weighted'].compute().item(),
        'recall_macro': metrics['recall_macro'].compute().item(),
        'f1_weighted': metrics['f1_weighted'].compute().item(),
        'f1_macro': metrics['f1_macro'].compute().item(),
        'acc_por_classe': metrics['acc_por_classe'].compute().detach().cpu().tolist(),
        'precision_por_classe': metrics['precision_por_classe'].compute().detach().cpu().tolist(),
        'recall_por_classe': metrics['recall_por_classe'].compute().detach().cpu().tolist(),
        'f1_por_classe': metrics['f1_por_classe'].compute().detach().cpu().tolist(),
    }

def evaluate_step(
    device,
    model,
    dataloader,
    loss_fn,
    non_blocking,
    metrics,           
    use_amp=False,
):
    model.eval()
    eval_loss = 0.0

    for metric in metrics.values():
        metric.reset()

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                logits = model(X)
                loss = loss_fn(logits, y)

            eval_loss += loss.item()
            preds = torch.argmax(logits, dim=1)

            for metric in metrics.values():
                metric.update(preds, y)

    return {
        'loss': eval_loss / len(dataloader),
        'acc_micro': metrics['acc_micro'].compute().item(),
        'acc_macro': metrics['acc_macro'].compute().item(),
        'precision_weighted': metrics['precision_weighted'].compute().item(),
        'precision_macro': metrics['precision_macro'].compute().item(),
        'recall_weighted': metrics['recall_weighted'].compute().item(),
        'recall_macro': metrics['recall_macro'].compute().item(),
        'f1_weighted': metrics['f1_weighted'].compute().item(),
        'f1_macro': metrics['f1_macro'].compute().item(),
        'acc_por_classe': metrics['acc_por_classe'].compute().detach().cpu().tolist(),
        'precision_por_classe': metrics['precision_por_classe'].compute().detach().cpu().tolist(),
        'recall_por_classe': metrics['recall_por_classe'].compute().detach().cpu().tolist(),
        'f1_por_classe': metrics['f1_por_classe'].compute().detach().cpu().tolist(),
    }

def train(
    device,
    metrics,
    model: torch.nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    val_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_factor: float,
    loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
    use_amp: bool = True,
    patience:int = 3,
    lr_patience: int = 3
):
    non_blocking = device == 'cuda'
    use_amp = use_amp and device == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history = []
    best_val_loss = float('inf')
    count_patience = 1
    lr_count = 0
    epoch = 0
    best_epoch = 0

    while True:
        epoch_start = timer()
        epoch += 1

        train_metrics = train_step(
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            non_blocking=non_blocking,
            scaler=scaler,
            use_amp=use_amp,
            device=device,
            metrics=metrics,  
        )

        val_metrics = evaluate_step(
            model=model,
            dataloader=val_dataloader,
            loss_fn=loss_fn,
            non_blocking=non_blocking,
            use_amp=use_amp,
            device=device,
            metrics=metrics,
        )
        epoch_time = timer() - epoch_start
        
        print(
            f"Epoch: {epoch} | "
            f"Train_loss={train_metrics['loss']:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"Train_acc_micro={train_metrics['acc_micro']:.4f} | val_acc_micro={val_metrics['acc_micro']:.4f} | "
            f"Train_acc_macro={train_metrics['acc_macro']:.4f} | val_acc_macro={val_metrics['acc_macro']:.4f} | "
            f"epoch_time: {epoch_time:.2f}"
        )

        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
        })
        # scheduler.step(val_metrics['loss'])
        if val_metrics['loss'] < best_val_loss:
            torch.save({
                'model': model.state_dict(),
                'scaler': scaler.state_dict(),
            }, 'checkpoint.pth')
            
            torch.save({'optimizer': optimizer.state_dict()}, 'opitimizer.pth')
            best_val_loss = val_metrics['loss']
            count_patience = 1
            best_epoch = epoch
        else:
            count_patience += 1
            if count_patience > patience:
                lr_count += 1
                
                # Carrega na CPU: sem map_location os tensores vão direto para a GPU
                # e ficam ocupando memória até o fim do treino
                checkpoint = torch.load('checkpoint.pth', weights_only=True, map_location='cpu')
                opt_saved = torch.load('opitimizer.pth', weights_only=True, map_location='cpu')

                # Libera gradientes e o estado atual do otimizador ANTES de carregar o salvo:
                # o load_state_dict cria o estado novo na GPU enquanto o antigo ainda existe,
                # e esse pico estoura a VRAM (no Windows o driver passa a usar a RAM e fica lento)
                optimizer.zero_grad(set_to_none=True)
                optimizer.state.clear()
                torch.cuda.empty_cache()

                optimizer.load_state_dict(opt_saved['optimizer'])
                for group in optimizer.param_groups:
                    group['lr'] *= lr_factor
                
                torch.save({
                    'optimizer': optimizer.state_dict(),
                }, 'opitimizer.pth')
                
                model.load_state_dict(checkpoint['model'])
                scaler.load_state_dict(checkpoint['scaler'])
                del checkpoint, opt_saved
                torch.cuda.empty_cache()

                history = history[:best_epoch]
                
                epoch = best_epoch
                lrs = ", ".join(f"{group['lr']:.6e}" for group in optimizer.param_groups)
                print(f"Voltando para epoca {epoch} com lr=[{lrs}]")
                
                count_patience = 1

                if lr_count > lr_patience:
                    print(f"Utima epoca valida:")
                    
                    last_valid_metrics = history[-1]
                    print(
                        f"Epoch: {last_valid_metrics['epoch']} | "
                        f"Train_loss={last_valid_metrics['train']['loss']:.4f} | val_loss={last_valid_metrics['val']['loss']:.4f} | "
                        f"Train_acc_micro={last_valid_metrics['train']['acc_micro']:.4f} | val_acc_micro={last_valid_metrics['val']['acc_micro']:.4f} | "
                        f"Train_acc_macro={last_valid_metrics['train']['acc_macro']:.4f} | val_acc_macro={last_valid_metrics['val']['acc_macro']:.4f}"
                    )
                    return history

def compute_class_weights(dataset, device):
    """Calculate weights inversely proportional to the size of each class."""
    class_counts = torch.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        class_counts[label] += 1

    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()  # normaliza
    return class_weights.to(device)

def _setup_ax(ax, title, ylabel, epochs):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Época", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(1, epochs)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_confusion_matrix(
    model,
    dataloader,
    class_names,
    device,
    title,
    use_amp=False,
    save_dir=None,
    show=True,
):
    """
    Matriz de confusão de um conjunto de teste.
    Linhas = classe real, colunas = classe predita. Valores absolutos.
    """
    from sklearn.metrics import confusion_matrix

    non_blocking = device == "cuda"
    use_amp = use_amp and device == "cuda"
    y_true = []
    y_pred = []

    model.eval()
    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device, non_blocking=non_blocking)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(X)
            preds = torch.argmax(logits, dim=1)
            y_true.append(y.detach().cpu())
            y_pred.append(preds.detach().cpu())

    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predito", fontsize=11)
    ax.set_ylabel("Real", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(int(cm[i, j])),
                ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        safe = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")
        fig.savefig(os.path.join(save_dir, f"{safe}.png"), dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return cm


# ─────────────────────────────────────────────
#  1. Gráficos globais (micro + macro)
# ─────────────────────────────────────────────
def plot_global_metrics(history, save_dir=None, show=True):
    """
    Gera 5 figuras (loss, accuracy, precision, recall, f1) com curvas
    weighted e macro de treino e val sobrepostas.
    
    Nota: accuracy usa micro/macro; precision, recall e f1 usam weighted/macro.

    Parâmetros
    ----------
    history   : lista retornada por functions.train()
    save_dir  : str ou None  – se informado, salva os arquivos em PNG nesse diretório
    show      : bool         – se True chama plt.show()
    """
    epochs   = [h["epoch"] for h in history]
    n_epochs = max(epochs)

    # ── Extrai séries ──
    series = {
        "loss": {
            "train": [h["train"]["loss"] for h in history],
            "val":  [h["val"]["loss"]  for h in history],
        },
        # accuracy ainda usa micro/macro
        "acc": {
            "train_weighted": [h["train"]["acc_micro"]    for h in history],
            "train_macro":    [h["train"]["acc_macro"]    for h in history],
            "val_weighted":  [h["val"]["acc_micro"]     for h in history],
            "val_macro":     [h["val"]["acc_macro"]     for h in history],
        },
    }

    # precision, recall, f1 → weighted/macro
    for m in ["precision", "recall", "f1"]:
        series[m] = {
            "train_weighted": [h["train"][f"{m}_weighted"] for h in history],
            "train_macro":    [h["train"][f"{m}_macro"]    for h in history],
            "val_weighted":  [h["val"][f"{m}_weighted"]  for h in history],
            "val_macro":     [h["val"][f"{m}_macro"]     for h in history],
        }

    # ── Loss (figura separada, sem micro/macro) ──
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, series["loss"]["train"],
            color="#2563EB", linewidth=2, marker="o", markersize=3, label="Treino")
    ax.plot(epochs, series["loss"]["val"],
            color="#DC2626", linewidth=2, marker="o", markersize=3,
            linestyle="--", label="val")
    ax.set_title("Loss", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Época", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_xlim(1, n_epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if save_dir:
        import os; os.makedirs(save_dir, exist_ok=True)
        fig.savefig(f"{save_dir}/global_loss.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    # ── Métricas globais (acc, precision, recall, f1) ──
    # Label da legenda varia: acc mostra "micro", demais mostram "weighted"
    legend_first = {
        "acc":       "micro",
        "precision": "weighted",
        "recall":    "weighted",
        "f1":        "weighted",
    }
    labels_map = {
        "acc":       "Acurácia",
        "precision": "Precisão",
        "recall":    "Recall",
        "f1":        "F1-score",
    }

    for metric_key, metric_label in labels_map.items():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        lbl = legend_first[metric_key]

        s = series[metric_key]
        ax.plot(epochs, s["train_weighted"], color=COLORS["train_weighted"],
                label=f"Treino {lbl}", **LINE_STYLES["train_weighted"])
        ax.plot(epochs, s["train_macro"],    color=COLORS["train_macro"],
                label="Treino macro",  **LINE_STYLES["train_macro"])
        ax.plot(epochs, s["val_weighted"],  color=COLORS["val_weighted"],
                label=f"Val {lbl}",  **LINE_STYLES["val_weighted"])
        ax.plot(epochs, s["val_macro"],     color=COLORS["val_macro"],
                label="Val macro",   **LINE_STYLES["val_macro"])

        _setup_ax(ax, metric_label, metric_label, n_epochs)
        fig.tight_layout()

        if save_dir:
            fig.savefig(f"{save_dir}/global_{metric_key}.png", dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    print("[plot_global_metrics] Concluído.")  # acc=micro/macro | precision,recall,f1=weighted/macro


# ─────────────────────────────────────────────
#  2. Gráficos por classe
# ─────────────────────────────────────────────
def plot_per_class_metrics(history, class_names, save_dir=None, show=True):
    """
    Gera uma figura por classe com 4 subplots:
    accuracy, precision, recall, f1  (treino e val sobrepostos).

    Parâmetros
    ----------
    history     : lista retornada por functions.train()
    class_names : lista de strings com os nomes das classes (mesma ordem do dataset)
    save_dir    : str ou None
    show        : bool
    """
    epochs   = [h["epoch"] for h in history]
    n_epochs = max(epochs)
    n_classes = len(class_names)

    # Pré-extrai séries por classe  → shape [n_classes][n_epochs]
    per_class = {
        "acc":       {"train": [], "val": []},
        "precision": {"train": [], "val": []},
        "recall":    {"train": [], "val": []},
        "f1":        {"train": [], "val": []},
    }

    for c_idx in range(n_classes):
        per_class["acc"]["train"].append(
            [h["train"]["acc_por_classe"][c_idx]       for h in history])
        per_class["acc"]["val"].append(
            [h["val"]["acc_por_classe"][c_idx]        for h in history])
        per_class["precision"]["train"].append(
            [h["train"]["precision_por_classe"][c_idx] for h in history])
        per_class["precision"]["val"].append(
            [h["val"]["precision_por_classe"][c_idx]  for h in history])
        per_class["recall"]["train"].append(
            [h["train"]["recall_por_classe"][c_idx]    for h in history])
        per_class["recall"]["val"].append(
            [h["val"]["recall_por_classe"][c_idx]     for h in history])
        per_class["f1"]["train"].append(
            [h["train"]["f1_por_classe"][c_idx]        for h in history])
        per_class["f1"]["val"].append(
            [h["val"]["f1_por_classe"][c_idx]         for h in history])

    subplot_cfg = [
        ("acc",       "Acurácia"),
        ("precision", "Precisão"),
        ("recall",    "Recall"),
        ("f1",        "F1-score"),
    ]

    for c_idx, class_name in enumerate(class_names):
        color = CLASS_PALETTE[c_idx % len(CLASS_PALETTE)]

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        fig.suptitle(f"Classe: {class_name.upper()}", fontsize=14,
                     fontweight="bold", y=1.01)

        for ax, (metric_key, metric_label) in zip(axes.flat, subplot_cfg):
            train_vals = per_class[metric_key]["train"][c_idx]
            val_vals  = per_class[metric_key]["val"][c_idx]

            ax.plot(epochs, train_vals,
                    color=color, linewidth=2, marker="o", markersize=3,
                    linestyle="-",  label="Treino")
            ax.plot(epochs, val_vals,
                    color=color, linewidth=2, marker="s", markersize=3,
                    linestyle="--", label="Val", alpha=0.7)

            _setup_ax(ax, metric_label, metric_label, n_epochs)

        fig.tight_layout()

        if save_dir:
            import os; os.makedirs(save_dir, exist_ok=True)
            fig.savefig(f"{save_dir}/class_{class_name}.png", dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    print(f"[plot_per_class_metrics] {n_classes} figuras geradas.")


# ─────────────────────────────────────────────
#  3. Painel comparativo por métrica (todas as
#     classes num único gráfico)
# ─────────────────────────────────────────────
def plot_all_classes_per_metric(history, class_names, split="val",
                                save_dir=None, show=True):
    """
    Para cada métrica (acc, precision, recall, f1) gera um gráfico com
    uma linha por classe – útil para comparar o desempenho entre classes.

    Parâmetros
    ----------
    split : "train" | "val"
    """
    epochs   = [h["epoch"] for h in history]
    n_epochs = max(epochs)
    n_classes = len(class_names)

    suffix = "por_classe"
    metrics_map = {
        "acc":       f"acc_{suffix}",
        "precision": f"precision_{suffix}",
        "recall":    f"recall_{suffix}",
        "f1":        f"f1_{suffix}",
    }
    labels_map = {
        "acc": "Acurácia", "precision": "Precisão",
        "recall": "Recall", "f1": "F1-score",
    }

    for metric_key, history_key in metrics_map.items():
        fig, ax = plt.subplots(figsize=(9, 5))

        for c_idx, class_name in enumerate(class_names):
            vals = [h[split][history_key][c_idx] for h in history]
            ax.plot(epochs, vals,
                    color=CLASS_PALETTE[c_idx % len(CLASS_PALETTE)],
                    linewidth=1.8, marker="o", markersize=3,
                    label=class_name)

        title = f"{labels_map[metric_key]} por classe — {split.capitalize()}"
        _setup_ax(ax, title, labels_map[metric_key], n_epochs)
        ax.legend(fontsize=9, loc="lower right", ncol=2, framealpha=0.8)
        fig.tight_layout()

        if save_dir:
            import os; os.makedirs(save_dir, exist_ok=True)
            fig.savefig(f"{save_dir}/all_classes_{split}_{metric_key}.png", dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    print(f"[plot_all_classes_per_metric] Concluído para split='{split}'.")


# ─────────────────────────────────────────────
#  4. Explicabilidade (XAI): Grad-CAM++, Score-CAM, LayerCAM
# ─────────────────────────────────────────────
