import argparse
from pathlib import Path

import torch
from torch import nn

from liveness_common import (
    build_loaders,
    build_model,
    calibrate_threshold,
    collect_live_scores,
    prepare_split,
    save_json,
)


def run_epoch(model, loader, criterion, optimizer, device):
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if is_training:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Train fingerprint liveness PAD model.")
    parser.add_argument("--raw-data-dir", default="data")
    parser.add_argument("--processed-data-dir", default="processed_data")
    parser.add_argument("--model-out", default="liveness_model.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_counts = prepare_split(args.raw_data_dir, args.processed_data_dir, seed=args.seed)
    loaders, datasets = build_loaders(args.processed_data_dir, args.batch_size, args.num_workers)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = -1.0
    best_state = None
    history = {
        "device": str(device),
        "split_counts": split_counts,
        "epochs": [],
    }

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, device)
        with torch.no_grad():
            val_metrics = run_epoch(model, loaders["val"], criterion, None, device)

        history["epochs"].append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.3f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f}"
        )

        if val_metrics["accuracy"] >= best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_scores, val_labels, _ = collect_live_scores(model, loaders["val"], device)
    threshold_row, eer_row, calibration_rows = calibrate_threshold(val_scores, val_labels)

    checkpoint = {
        "model_state_dict": best_state,
        "threshold": threshold_row["threshold"],
        "calibration": {
            "target_bpcer": 0.03,
            "selected": threshold_row,
            "eer": eer_row,
            "rows": calibration_rows,
        },
        "class_to_idx": datasets["train"].class_to_idx,
        "backbone": "MobileNetV3-Small",
        "image_size": 224,
        "split_counts": split_counts,
    }
    torch.save(checkpoint, args.model_out)
    save_json("training_history.json", history)

    print("\nSaved model:", Path(args.model_out).resolve())
    print(
        "Validation threshold selected at BPCER closest to 3%: "
        f"threshold={threshold_row['threshold']:.2f}, "
        f"APCER={threshold_row['apcer'] * 100:.2f}%, "
        f"BPCER={threshold_row['bpcer'] * 100:.2f}%"
    )
    print(
        "Validation EER estimate: "
        f"{((eer_row['apcer'] + eer_row['bpcer']) / 2) * 100:.2f}% "
        f"at threshold={eer_row['threshold']:.2f}"
    )


if __name__ == "__main__":
    main()
