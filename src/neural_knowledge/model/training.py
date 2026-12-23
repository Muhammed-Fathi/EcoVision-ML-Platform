"""Training engine for the three architectures (bounded, resumable, seeded).

Phases
  transfer models: ``head`` (frozen backbone, BatchNorm statistics fixed) then
                   ``finetune`` (all layers, lower backbone learning rate)
  custom CNN:      ``scratch``
Early stopping and best-state selection use validation macro-F1 (tie: balanced
accuracy). Only the official validation split is scored; test rows are refused.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import metrics as metric_tools
from .architectures import build_model, count_conv_linear_macs, count_parameters
from .artifacts import atomic_write_bytes, atomic_write_json
from .data import SplitRow, subsample_per_class
from .preprocessing import PreprocessSpec
from .spec import (
    ARCHITECTURES,
    EXPECTED_SPLIT_COUNTS,
    NUM_CLASSES,
    REPO_ROOT,
    RUN_KINDS,
    SEED,
    TRANSFER_ARCHITECTURES,
    sha256_file,
)
from .torch_data import PlantImageDataset, build_train_augmentation
from .weights import PRETRAINED_SOURCES, load_pretrained_state_dict, random_init_provenance

CLASS_WEIGHTINGS = ("none", "inverse", "sqrt_inverse", "effective_number")
EFFECTIVE_NUMBER_BETA = 0.999


@dataclass(frozen=True)
class TrainConfig:
    architecture: str
    run_kind: str = "full"
    seed: int = SEED
    batch_size: int = 32
    eval_batch_size: int = 64
    head_epochs: int = 3
    finetune_epochs: int = 12
    scratch_epochs: int = 30
    head_lr: float = 3e-3
    finetune_backbone_lr: float = 1e-4
    finetune_head_lr: float = 1e-3
    scratch_lr: float = 3e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    label_smoothing: float = 0.05
    class_weighting: str = "sqrt_inverse"
    warmup_fraction: float = 0.1
    patience: int = 4
    min_delta: float = 1e-4
    grad_clip: float = 5.0
    num_workers: int = 2
    train_images_per_class: int | None = None
    val_images_per_class: int | None = None
    pretrained: bool = True

    def __post_init__(self) -> None:
        # From-scratch architectures never load pretrained weights; record that.
        if self.architecture not in TRANSFER_ARCHITECTURES:
            object.__setattr__(self, "pretrained", False)

    def validate(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")
        if self.run_kind not in RUN_KINDS:
            raise ValueError(f"run_kind must be one of {RUN_KINDS}")
        if self.class_weighting not in CLASS_WEIGHTINGS:
            raise ValueError(f"class_weighting must be one of {CLASS_WEIGHTINGS}")
        if min(self.batch_size, self.eval_batch_size, self.patience) < 1 or self.num_workers < 0:
            raise ValueError("batch sizes and patience must be >= 1, num_workers >= 0")
        if self.run_kind == "full":
            if self.train_images_per_class is not None or self.val_images_per_class is not None:
                raise ValueError("full runs must use the complete train and validation splits")
            if self.architecture in TRANSFER_ARCHITECTURES and not self.pretrained:
                raise ValueError("full transfer-learning runs require verified pretrained weights")


@dataclass(frozen=True)
class Phase:
    name: str
    epochs: int
    frozen_backbone: bool
    backbone_lr: float
    head_lr: float
    early_stop: bool


def training_phases(config: TrainConfig) -> list[Phase]:
    if config.architecture == "custom_cnn":
        return [Phase("scratch", config.scratch_epochs, False, config.scratch_lr, config.scratch_lr, True)]
    return [
        Phase("head", config.head_epochs, True, 0.0, config.head_lr, False),
        Phase("finetune", config.finetune_epochs, False, config.finetune_backbone_lr, config.finetune_head_lr, True),
    ]


def class_weights(labels: Sequence[int], scheme: str, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Per-class loss weights from *training* labels, mean sample weight 1."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float64)
    if scheme == "inverse":
        weights[present] = 1.0 / counts[present]
    elif scheme == "sqrt_inverse":
        weights[present] = 1.0 / np.sqrt(counts[present])
    elif scheme == "effective_number":
        weights[present] = (1 - EFFECTIVE_NUMBER_BETA) / (1 - EFFECTIVE_NUMBER_BETA ** counts[present])
    elif scheme != "none":
        raise ValueError(f"Unknown class weighting {scheme!r}")
    weights *= counts.sum() / (weights[present] * counts[present]).sum()
    weights[~present] = 1.0
    return torch.tensor(weights, dtype=torch.float32)


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return resolved


def environment_info(device: torch.device) -> dict[str, Any]:
    import PIL
    import torchvision

    info = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "logical_cpus": os.cpu_count(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        info["cuda_runtime"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


BUNDLE_MANIFEST_NAME = "bundle_manifest.json"
SOURCE_REVISION_ENV = "ECOVISION_SOURCE_REVISION"


def source_revision(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Provenance of the exact code being run, including standalone bundles.

    Resolution order (CP05B-R1): the ``ECOVISION_SOURCE_REVISION`` environment
    variable (set by the Kaggle notebook from the verified bundle manifest),
    then ``bundle_manifest.json`` at the repository root (the portable
    source bundle carries no ``.git`` directory), then git. Only when none of
    these identify the code is the revision reported as ``"unknown"``.
    """
    repo_root = Path(repo_root)
    bundle_info: dict[str, Any] = {}
    manifest_path = repo_root / BUNDLE_MANIFEST_NAME
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and isinstance(manifest.get("source_revision"), str) and manifest["source_revision"]:
                bundle_info = {
                    "bundle_manifest_sha256": sha256_file(manifest_path),
                    "bundle_file_count": manifest.get("file_count"),
                }
                manifest_revision = manifest["source_revision"]
            else:
                manifest_revision = ""
        except (OSError, ValueError):
            manifest_revision = ""
    else:
        manifest_revision = ""

    env_revision = os.environ.get(SOURCE_REVISION_ENV, "").strip()
    if env_revision or manifest_revision:
        return {
            "git_head": env_revision or manifest_revision,
            "uncommitted_model_code": False,
            "provenance": "kaggle_source_bundle",
            **bundle_info,
        }

    def git(*args: str) -> str:
        completed = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
        return completed.stdout.strip() if completed.returncode == 0 else ""

    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", "src/neural_knowledge/model", "scripts/neural_training")
    return {"git_head": head or "unknown", "uncommitted_model_code": bool(dirty)}


def make_loader(
    dataset: PlantImageDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int, pin: bool
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(logits, embeddings, labels)`` in dataset order (eval mode, no dropout)."""
    model.eval()
    logits_list, embedding_list, label_list, index_list = [], [], [], []
    for images, labels, indices in loader:
        logits, embeddings = model.forward_with_embedding(images.to(device))
        logits_list.append(logits.float().cpu())
        embedding_list.append(embeddings.float().cpu())
        label_list.append(labels)
        index_list.append(indices)
    order = torch.argsort(torch.cat(index_list))
    return (
        torch.cat(logits_list)[order].numpy(),
        torch.cat(embedding_list)[order].numpy(),
        torch.cat(label_list)[order].numpy(),
    )


def _optimizer(model: torch.nn.Module, phase: Phase, weight_decay: float) -> torch.optim.Optimizer:
    groups = []
    for parameters, lr in ((model.backbone_parameters(), phase.backbone_lr), (model.head_parameters(), phase.head_lr)):
        trainable = [p for p in parameters if p.requires_grad]
        if not trainable:
            continue
        decay = [p for p in trainable if p.ndim > 1]
        no_decay = [p for p in trainable if p.ndim <= 1]
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW([group for group in groups if group["params"]])


def _warmup_cosine(optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float):
    warmup = max(1, int(round(warmup_fraction * total_steps)))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _scaler_step(scaler: Any, optimizer: Any, scheduler: Any) -> bool:
    """One scaler-guarded optimizer step; advance the scheduler only on a real update.

    With AMP enabled, ``GradScaler.step`` silently skips the optimizer when
    gradient scaling produced inf/nan values (see CP05B-R2 Kaggle evidence:
    MobileNetV3-Small smoke fine-tuning warned ``lr_scheduler.step() before
    optimizer.step()`` because the scheduler stepped unconditionally).
    ``GradScaler.update`` signals the skip by halving the scale (backoff), so
    comparing ``get_scale()`` before/after is the documented detection:
    decreased means skipped (do not step the scheduler — its step count must
    match the number of actual optimizer updates), unchanged/grown means the
    optimizer stepped. With the scaler disabled (CPU training) the scale is
    constant, so the scheduler always advances, preserving CPU behaviour.
    Returns True when the scheduler was stepped.
    """
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= scale_before:
        scheduler.step()
        return True
    return False


def _atomic_torch_save(value: Any, path: Path) -> None:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    atomic_write_bytes(path, buffer.getvalue())


HISTORY_FIELDS = (
    "epoch",
    "phase",
    "phase_epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "val_balanced_accuracy",
    "head_lr",
    "train_seconds",
    "eval_seconds",
    "train_images_per_second",
)


def _write_history(history: list[dict[str, Any]], path: Path) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in history:
        writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def train_model(
    config: TrainConfig,
    *,
    train_rows: Sequence[SplitRow],
    val_rows: Sequence[SplitRow],
    color_root: Path,
    run_dir: Path,
    class_names: Sequence[str],
    data_report: dict[str, Any],
    weights_dir: Path | None = None,
    device: str = "cpu",
    resume: bool = False,
    log: Callable[[str], None] = print,
    plots: bool = True,
) -> dict[str, Any]:
    config.validate()
    if any(row.split == "test" for row in [*train_rows, *val_rows]):
        raise PermissionError("Test rows are sealed and must never be used for training or validation.")
    if config.run_kind == "full" and (
        len(train_rows) != EXPECTED_SPLIT_COUNTS["train"] or len(val_rows) != EXPECTED_SPLIT_COUNTS["validation"]
    ):
        raise ValueError("A full run requires the complete approved train and validation splits.")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device_obj = resolve_device(device)
    seed_everything(config.seed)
    spec = PreprocessSpec()

    train_subset = subsample_per_class(train_rows, config.train_images_per_class, config.seed)
    val_subset = subsample_per_class(val_rows, config.val_images_per_class, config.seed)
    train_set = PlantImageDataset(train_subset, color_root, spec, augment=build_train_augmentation(spec))
    val_set = PlantImageDataset(val_subset, color_root, spec)
    pin = device_obj.type == "cuda"
    train_loader = make_loader(train_set, config.batch_size, True, config.num_workers, config.seed, pin)
    val_loader = make_loader(val_set, config.eval_batch_size, False, config.num_workers, config.seed, pin)

    pretrained_state = None
    if config.architecture in TRANSFER_ARCHITECTURES and config.pretrained:
        if weights_dir is None:
            raise ValueError("weights_dir is required for pretrained transfer learning.")
        pretrained_state, provenance = load_pretrained_state_dict(
            weights_dir, PRETRAINED_SOURCES[config.architecture]
        )
    else:
        reason = "from-scratch architecture" if config.architecture == "custom_cnn" else "explicitly disabled"
        provenance = random_init_provenance(config.architecture, reason)
    model = build_model(config.architecture, dropout=config.dropout, pretrained_state_dict=pretrained_state)
    macs = count_conv_linear_macs(model)
    model = model.to(device_obj, memory_format=torch.channels_last)

    weights = class_weights([row.class_id for row in train_subset], config.class_weighting).to(device_obj)
    use_amp = device_obj.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state: dict[str, Any] = {
        "history": [],
        "best_macro_f1": -1.0,
        "best_balanced_accuracy": -1.0,
        "best_epoch": 0,
        "phase_index": 0,
        "phase_epoch": 0,
        "bad_epochs": 0,
        "optimizer": None,
        "scheduler": None,
    }
    config_json = json.dumps(asdict(config), sort_keys=True)
    last_path = run_dir / "last_checkpoint.pt"
    best_path = run_dir / "best_state.pt"
    if resume and last_path.is_file():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["config_json"] != config_json:
            raise ValueError("Cannot resume: configuration differs from the interrupted run.")
        model.load_state_dict(saved["model"])
        state.update(saved["state"])
        # CP05B-R2: restore AMP scaler state (scale/growth tracker) so a resumed
        # CUDA run continues with the adapted scale instead of silently
        # resetting to the initial 2**16. Older checkpoints have no scaler
        # entry and simply keep the fresh scaler.
        if isinstance(state.get("scaler"), dict):
            scaler.load_state_dict(state["scaler"])
        log(f"Resumed after epoch {len(state['history'])}.")
    atomic_write_json(run_dir / "config.json", asdict(config))

    phases = training_phases(config)
    started = time.perf_counter()
    stopped_early = False
    while state["phase_index"] < len(phases):
        phase = phases[state["phase_index"]]
        model.set_backbone_frozen(phase.frozen_backbone)
        optimizer = _optimizer(model, phase, config.weight_decay)
        steps_per_epoch = max(1, len(train_loader))
        scheduler = _warmup_cosine(optimizer, phase.epochs * steps_per_epoch, config.warmup_fraction)
        if state["optimizer"] is not None:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])

        while state["phase_epoch"] < phase.epochs:
            if phase.early_stop and state["bad_epochs"] >= config.patience:
                stopped_early = True
                break
            epoch = len(state["history"]) + 1
            torch.manual_seed(config.seed * 10_007 + epoch)
            train_loader.generator.manual_seed(config.seed * 10_007 + epoch)
            model.train()
            epoch_started = time.perf_counter()
            loss_sum, correct, seen = 0.0, 0, 0
            for images, labels, _ in train_loader:
                images = images.to(device_obj, non_blocking=pin, memory_format=torch.channels_last)
                labels = labels.to(device_obj, non_blocking=pin)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device_obj.type, enabled=use_amp):
                    logits = model(images)
                    loss = F.cross_entropy(logits, labels, weight=weights, label_smoothing=config.label_smoothing)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                _scaler_step(scaler, optimizer, scheduler)
                loss_sum += float(loss.detach()) * len(labels)
                correct += int((logits.detach().argmax(dim=1) == labels).sum())
                seen += len(labels)
            train_seconds = time.perf_counter() - epoch_started

            eval_started = time.perf_counter()
            val_logits, _, val_labels = predict(model, val_loader, device_obj)
            summary = metric_tools.compute_metrics(val_labels, val_logits.argmax(axis=1), class_names)
            eval_seconds = time.perf_counter() - eval_started

            row = {
                "epoch": epoch,
                "phase": phase.name,
                "phase_epoch": state["phase_epoch"] + 1,
                "train_loss": loss_sum / max(seen, 1),
                "train_accuracy": correct / max(seen, 1),
                "val_loss": metric_tools.negative_log_likelihood(val_logits.astype(np.float64), val_labels),
                "val_accuracy": summary["accuracy"],
                "val_macro_f1": summary["macro_f1"],
                "val_balanced_accuracy": summary["balanced_accuracy"],
                "head_lr": optimizer.param_groups[-1]["lr"],
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                "train_images_per_second": seen / max(train_seconds, 1e-9),
            }
            state["history"].append(row)
            improved_patience = summary["macro_f1"] > state["best_macro_f1"] + config.min_delta
            is_best = summary["macro_f1"] > state["best_macro_f1"] or (
                summary["macro_f1"] == state["best_macro_f1"]
                and summary["balanced_accuracy"] > state["best_balanced_accuracy"]
            )
            if is_best:
                state["best_macro_f1"] = summary["macro_f1"]
                state["best_balanced_accuracy"] = summary["balanced_accuracy"]
                state["best_epoch"] = epoch
                _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_path)
            state["bad_epochs"] = 0 if improved_patience else state["bad_epochs"] + 1
            state["phase_epoch"] += 1
            _write_history(state["history"], run_dir / "history.csv")
            _atomic_torch_save(
                {
                    "config_json": config_json,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "state": {
                        **state,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                    },
                },
                last_path,
            )
            log(
                f"[{config.run_kind}:{config.architecture}] epoch {epoch} ({phase.name}) "
                f"loss {row['train_loss']:.4f} val_macro_f1 {row['val_macro_f1']:.4f} "
                f"val_bal_acc {row['val_balanced_accuracy']:.4f} ({train_seconds:.0f}s)"
            )
        state.update({"phase_index": state["phase_index"] + 1, "phase_epoch": 0, "bad_epochs": 0})
        state["optimizer"] = state["scheduler"] = None

    if not best_path.is_file():
        raise RuntimeError("No epoch was run; check the epoch configuration.")
    total_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.set_backbone_frozen(False)
    val_logits, val_embeddings, val_labels = predict(model, val_loader, device_obj)
    final = metric_tools.compute_metrics(val_labels, val_logits.argmax(axis=1), class_names)

    buffer = io.BytesIO()
    np.savez(buffer, logits=val_logits.astype(np.float32), embeddings=val_embeddings.astype(np.float32), labels=val_labels)
    atomic_write_bytes(run_dir / "validation_outputs.npz", buffer.getvalue())
    atomic_write_bytes(
        run_dir / "validation_paths.txt",
        "".join(f"{row.relative_path}\n" for row in val_subset).encode("utf-8"),
    )
    metric_tools.write_per_class_csv(final, run_dir / "per_class_metrics.csv")
    metric_tools.write_confusion_csv(final, class_names, run_dir / "confusion_matrix.csv")
    if plots:
        from .plots import plot_confusion_matrix, plot_learning_curves

        label = f"{config.architecture} [{config.run_kind.upper()} run]"
        plot_learning_curves(state["history"], run_dir / "learning_curves.png", label)
        plot_confusion_matrix(final["confusion_matrix"], class_names, run_dir / "confusion_matrix.png", label)

    images_per_second = [row["train_images_per_second"] for row in state["history"]]
    summary = {
        "schema_version": "1.0",
        "architecture": config.architecture,
        "run_kind": config.run_kind,
        "status": "completed",
        "best_epoch": state["best_epoch"],
        "epochs_run": len(state["history"]),
        "stopped_early": stopped_early,
        "config": asdict(config),
        "data": {
            "train_images": len(train_subset),
            "validation_images": len(val_subset),
            "split_manifest_sha256": data_report.get("split_manifest_sha256"),
            "inventory_digest_sha256": data_report.get("inventory_digest_sha256"),
            "source_revision": data_report.get("source_revision"),
        },
        "weights_provenance": provenance,
        "validation": metric_tools.summary_of(final),
        "parameters": count_parameters(model),
        "conv_linear_macs": macs,
        "timing": {
            "total_seconds": total_seconds,
            "train_seconds": sum(row["train_seconds"] for row in state["history"]),
            "eval_seconds": sum(row["eval_seconds"] for row in state["history"]),
            "median_train_images_per_second": float(np.median(images_per_second)),
        },
        "environment": environment_info(device_obj),
        "source_revision": source_revision(),
        "best_state_sha256": sha256_file(best_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(run_dir / "run_summary.json", summary)
    return summary


def with_overrides(config: TrainConfig, overrides: dict[str, Any]) -> TrainConfig:
    unknown = set(overrides) - set(asdict(config))
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return replace(config, **overrides)
