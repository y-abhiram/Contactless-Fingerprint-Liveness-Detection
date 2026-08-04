import argparse

import matplotlib.pyplot as plt
import torch

from liveness_common import (
    CLASS_TO_IDX,
    LIVE_CLASS,
    SPOOF_CLASS,
    build_loaders,
    calibrate_threshold,
    collect_live_scores,
    compute_rates,
    load_checkpoint,
    measure_inference_time_ms,
    save_json,
)


def plot_score_distribution(scores, labels, threshold, output_path):
    live_scores = [s for s, y in zip(scores, labels) if y == CLASS_TO_IDX[LIVE_CLASS]]
    spoof_scores = [s for s, y in zip(scores, labels) if y == CLASS_TO_IDX[SPOOF_CLASS]]

    plt.figure(figsize=(8, 5))
    plt.hist(live_scores, bins=12, alpha=0.65, color="green", label="LIVE scores")
    plt.hist(spoof_scores, bins=12, alpha=0.65, color="red", label="SPOOF scores")
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.2f}")
    plt.xlabel("LIVE probability score")
    plt.ylabel("Count")
    plt.title("Score Distribution - LIVE vs SPOOF")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_apcer_bpcer_curve(rows, output_path):
    bpcer = [row["bpcer"] * 100 for row in rows]
    apcer = [row["apcer"] * 100 for row in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(bpcer, apcer, marker="o", markersize=3, linewidth=1.5)
    plt.xlabel("BPCER (%)")
    plt.ylabel("APCER (%)")
    plt.title("APCER-BPCER Tradeoff Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate fingerprint liveness PAD model.")
    parser.add_argument("--processed-data-dir", default="processed_data")
    parser.add_argument("--model", default="liveness_model.pth")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.model, map_location=device)
    model.to(device)

    loaders, datasets = build_loaders(args.processed_data_dir, args.batch_size, args.num_workers)

    val_scores, val_labels, _ = collect_live_scores(model, loaders["val"], device)
    selected_row, eer_row, calibration_rows = calibrate_threshold(val_scores, val_labels)
    threshold = checkpoint.get("threshold", selected_row["threshold"])

    test_scores, test_labels, test_paths = collect_live_scores(model, loaders["test"], device)
    test_apcer, test_bpcer = compute_rates(test_scores, test_labels, threshold)
    _, test_eer_row, test_rows = calibrate_threshold(test_scores, test_labels)
    inference_ms = measure_inference_time_ms(model, datasets["test"], device)

    predictions = [CLASS_TO_IDX[LIVE_CLASS] if score >= threshold else CLASS_TO_IDX[SPOOF_CLASS] for score in test_scores]
    correct = sum(int(pred == label) for pred, label in zip(predictions, test_labels))
    accuracy = correct / max(len(test_labels), 1)

    plot_score_distribution(test_scores, test_labels, threshold, "score_distribution.png")
    plot_apcer_bpcer_curve(test_rows, "apcer_bpcer_curve.png")

    results = {
        "threshold": threshold,
        "validation_selected": selected_row,
        "validation_eer": eer_row,
        "test": {
            "n_images": len(test_labels),
            "n_live": sum(1 for label in test_labels if label == CLASS_TO_IDX[LIVE_CLASS]),
            "n_spoof": sum(1 for label in test_labels if label == CLASS_TO_IDX[SPOOF_CLASS]),
            "accuracy": accuracy,
            "apcer": test_apcer,
            "bpcer": test_bpcer,
            "eer": (test_eer_row["apcer"] + test_eer_row["bpcer"]) / 2,
            "eer_threshold": test_eer_row["threshold"],
            "inference_time_ms_cpu_or_device": inference_ms,
        },
        "test_scores": [
            {
                "path": path,
                "label": "live" if label == CLASS_TO_IDX[LIVE_CLASS] else "spoof",
                "live_score": score,
                "prediction": "live" if pred == CLASS_TO_IDX[LIVE_CLASS] else "spoof",
            }
            for path, label, score, pred in zip(test_paths, test_labels, test_scores, predictions)
        ],
        "test_curve": test_rows,
    }
    save_json("evaluation_results.json", results)

    print("=== Liveness Evaluation Results ===")
    print(f"Test images: {len(test_labels)}")
    print(f"Live test images: {results['test']['n_live']}")
    print(f"Spoof test images: {results['test']['n_spoof']}")
    print(f"Selected threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"APCER @ selected threshold: {test_apcer * 100:.2f}%")
    print(f"BPCER @ selected threshold: {test_bpcer * 100:.2f}%")
    print(f"Test EER: {results['test']['eer'] * 100:.2f}% at threshold={test_eer_row['threshold']:.2f}")
    print(f"Inference time: {inference_ms:.2f} ms/image on {device}")
    print("Saved score_distribution.png and apcer_bpcer_curve.png")


if __name__ == "__main__":
    main()
