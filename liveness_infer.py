import argparse
import time

import torch
from PIL import Image

from liveness_common import CLASS_TO_IDX, LIVE_CLASS, SPOOF_CLASS, get_transforms, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Run liveness inference on one image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="liveness_model.pth")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.model, map_location=device)
    model.to(device)
    threshold = checkpoint.get("threshold", 0.5) if args.threshold is None else args.threshold

    transform = get_transforms(train=False)
    image = Image.open(args.image)
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        logits = model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        probs = torch.softmax(logits, dim=1)[0]

    live_score = probs[CLASS_TO_IDX[LIVE_CLASS]].item()
    spoof_score = probs[CLASS_TO_IDX[SPOOF_CLASS]].item()
    prediction = "LIVE" if live_score >= threshold else "SPOOF"
    confidence = live_score if prediction == "LIVE" else spoof_score

    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Live score: {live_score:.4f}")
    print(f"Spoof score: {spoof_score:.4f}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Inference time: {elapsed_ms:.2f} ms on {device}")


if __name__ == "__main__":
    main()
