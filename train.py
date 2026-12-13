from __future__ import annotations
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import statistics
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from model import CFSG, fuat_objective


CFSG, fuat_objective = _load_model()
METRICS = ("accuracy", "recall", "precision", "f1")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _source_batch(batch, device):
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Source batches must return (eeg, label).")
    x, y = batch[0].to(device), batch[1].to(device).long()
    return x, y


def _target_batch(batch, device):
    if isinstance(batch, (tuple, list)):
        if len(batch) != 1:
            raise ValueError(
                "The target adaptation loader must contain EEG only; "
                "target labels must not be provided."
            )
        batch = batch[0]
    if not torch.is_tensor(batch):
        raise TypeError("Target adaptation batches must be EEG tensors only.")
    return batch.to(device)


def train_stage1(
    model,
    source_train_loader,
    source_val_loader,
    save_path="checkpoints/cfsg_stage1_best.pth",
    epochs=500,
    learning_rate=1e-3,
    seed=0,
    device=None,
):
    """Stage I: supervised source-domain training and best validation checkpoint."""
    set_seed(seed)
    device = _device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_count = 0

        for batch in source_train_loader:
            x, y = _source_batch(batch, device)

            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = F.cross_entropy(output["logits"], y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += (output["logits"].argmax(dim=1) == y).sum().item()
            train_count += y.numel()

        val_accuracy = evaluate(model, source_val_loader, device)["accuracy"]
        print(
            f"[Stage I] Epoch {epoch:03d}/{epochs} | "
            f"loss={train_loss / max(len(source_train_loader), 1):.4f} | "
            f"train_acc={train_correct / max(train_count, 1):.4f} | "
            f"val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "seed": seed,
                },
                save_path,
            )

    checkpoint = torch.load(save_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, str(save_path)


def train_stage2(
    model,
    source_loader,
    target_unlabeled_loader,
    save_path="checkpoints/cfsg_stage2_final.pth",
    epochs=200,
    learning_rate=1e-3,
    lambda_alignment=0.1,
    lambda_entropy=0.05,
    lambda_rule=0.01,
    minimum_source_weight=0.05,
    seed=0,
    device=None,
):
    """
    Stage II: FUAT adaptation using labeled source batches and unlabeled
    target batches. Target labels are not accepted or used.
    """
    set_seed(seed)
    device = _device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        target_iterator = iter(target_unlabeled_loader)
        epoch_loss = 0.0

        for source_batch in source_loader:
            try:
                target_batch = next(target_iterator)
            except StopIteration:
                target_iterator = iter(target_unlabeled_loader)
                target_batch = next(target_iterator)

            source_x, source_y = _source_batch(source_batch, device)
            target_x = _target_batch(target_batch, device)

            optimizer.zero_grad(set_to_none=True)
            source_output = model(source_x)
            target_output = model(target_x)

            loss_pack = fuat_objective(
                source_logits=source_output["logits"],
                source_labels=source_y,
                source_rule_activation=source_output["graph_activation"],
                target_rule_activation=target_output["graph_activation"],
                source_offset_regularization=source_output["offset_regularization"],
                target_offset_regularization=target_output["offset_regularization"],
                lambda_alignment=lambda_alignment,
                lambda_entropy=lambda_entropy,
                lambda_rule=lambda_rule,
                minimum_source_weight=minimum_source_weight,
            )

            loss_pack.total.backward()
            optimizer.step()
            epoch_loss += loss_pack.total.item()

        print(
            f"[Stage II] Epoch {epoch:03d}/{epochs} | "
            f"loss={epoch_loss / max(len(source_loader), 1):.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "final_epoch": epochs,
            "seed": seed,
        },
        save_path,
    )
    return model, str(save_path)


@torch.no_grad()
def evaluate(model, test_loader, device=None):
    device = _device(device)
    model = model.to(device)
    model.eval()

    y_true, y_pred = [], []
    for batch in test_loader:
        x, y = _source_batch(batch, device)
        output = model(x)
        y_true.append(y.cpu())
        y_pred.append(output["logits"].argmax(dim=1).cpu())

    y_true = torch.cat(y_true)
    y_pred = torch.cat(y_pred)

    tp = ((y_true == 1) & (y_pred == 1)).sum().item()
    tn = ((y_true == 0) & (y_pred == 0)).sum().item()
    fp = ((y_true == 0) & (y_pred == 1)).sum().item()
    fn = ((y_true == 1) & (y_pred == 0)).sum().item()

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": int(y_true.numel()),
    }


def subject_dirs(root, expected):
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {root}")
    paths = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(paths) != expected or len({p.resolve() for p in paths}) != expected:
        raise ValueError(f"{root}: expected {expected} distinct subject folders, got {len(paths)}. "
                         "Use the 12 eligible target subjects only.")
    for path in paths:
        for name in ("x.pt", "y.pt"):
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
    return paths


def read_tensor(path):
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{path}: expected a single tensor.")
    return tensor


def read_windows(path):
    x = read_tensor(path / "x.pt")
    if x.dtype != torch.float32 or x.ndim != 3 or x.shape[1:] != (18, 750) or not len(x):
        raise ValueError(f"{path}: expected nonempty float32 [N,18,750], got {x.dtype} {x.shape}")
    if any(not torch.isfinite(chunk).all() for chunk in x.split(256)):
        raise ValueError(f"{path}: EEG contains NaN or infinity.")
    return x


def labeled(path, x):
    y = read_tensor(path / "y.pt")
    if y.dtype != torch.int64 or y.shape != (len(x),) or not ((y == 0) | (y == 1)).all():
        raise ValueError(f"{path}: expected {len(x)} aligned int64 labels in {{0,1}}.")
    return TensorDataset(x, y)


def training_loader(datasets, batch_size, seed):
    data = ConcatDataset(datasets)
    if len(data) < 2:
        raise ValueError("Training requires at least two windows for BatchNorm.")
    return DataLoader(data, batch_size=min(batch_size, len(data)), shuffle=True,
                      drop_last=True, generator=torch.Generator().manual_seed(seed))


def evaluation_loader(dataset, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    source_paths = subject_dirs(args.root / "SEED-VLA", 20)
    target_paths = subject_dirs(args.root / "SEED-VRW", 12)
    device = _device(args.device)
    output = args.output / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print(f"Results: {output.resolve()} | device: {device}", flush=True)
    settings = dict(vars(args), device=str(device), torch_version=str(torch.__version__))
    (output / "config.json").write_text(json.dumps(settings, default=str, indent=2))
    source = {p: labeled(p, read_windows(p)) for p in source_paths}
    target = {p: TensorDataset(read_windows(p)) for p in target_paths}
    batch = args.batch_size
    folds, seed_rows = [], []
    for seed in args.seeds:
        set_seed(seed)
        folder = output / f"seed_{seed}"
        folder.mkdir()
        shuffled = source_paths.copy()
        random.Random(seed).shuffle(shuffled)
        train_ids, val_ids = sorted(shuffled[:16]), sorted(shuffled[16:])
        split = {"source_train": [p.name for p in train_ids],
                 "source_validation": [p.name for p in val_ids],
                 "target_folds": {p.name: [q.name for q in target_paths if q != p]
                                  for p in target_paths}}
        (folder / "splits.json").write_text(json.dumps(split, indent=2))
        train_data = [source[p] for p in train_ids]
        val_data = ConcatDataset([source[p] for p in val_ids])
        print(f"Seed {seed} | 16 source training subjects, 4 validation subjects")
        source_model, checkpoint = train_stage1(
            CFSG(), training_loader(train_data, batch, seed), evaluation_loader(val_data, batch),
            save_path=folder / "stage1_best.pt", epochs=args.epochs1,
            learning_rate=args.lr, seed=seed, device=device)
        del source_model
        initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
        current = []
        for fold, test in enumerate(target_paths, 1):
            print(f"Seed {seed} | fold {fold}/12 | held out: {test.name}", flush=True)
            # Independent model and Adam state for every target subject.
            set_seed(seed)
            model = CFSG()
            model.load_state_dict(initial["model_state_dict"])
            adaptation = [target[p] for p in target_paths if p != test]
            train_stage2(
                model, training_loader(train_data, batch, seed),
                training_loader(adaptation, batch, seed + 1),
                save_path=folder / f"stage2_fold_{fold:02d}.pt", epochs=args.epochs2,
                learning_rate=args.lr, seed=seed, device=device)
            test_data = labeled(test, target[test].tensors[0])
            metrics = evaluate(model, evaluation_loader(test_data, batch), device)
            del model
            current.append(metrics)
            folds.append(dict(seed=seed, fold=fold, subject=test.name, **metrics))
            save_csv(output / "folds.csv", folds)
            print(metrics)
        seed_rows.append(dict(seed=seed, **{
            key: statistics.mean(row[key] for row in current) for key in METRICS}))
        save_csv(output / "seeds.csv", seed_rows)
    summary = []
    for key in METRICS:
        values = [row[key] for row in seed_rows]
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else None
        summary.append(dict(metric=key, mean=mean, sample_std=sd, seeds=len(values)))
        print(f"{key}: {mean:.6f} +/- {sd:.6f}" if sd is not None else f"{key}: {mean:.6f}")
    save_csv(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description="CFSG two-stage target-subject LOSO")
    parser.add_argument("root", type=Path, help="Directory containing SEED-VLA and SEED-VRW")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--epochs1", type=int, default=500)
    parser.add_argument("--epochs2", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", help="Default: CUDA if available, otherwise CPU")
    args = parser.parse_args()
    if min(args.epochs1, args.epochs2) < 1 or args.batch_size < 2 or not 0 < args.lr < float("inf"):
        parser.error("Require positive epochs and learning rate, and batch size >= 2.")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Specify distinct seeds from 0 through 2**32-1.")
    run(args)


if __name__ == "__main__":
    main()
