# Fingerprint Liveness Detection PAD Module

## Assignment 3 - YellowSense Technologies

This project implements a **Fingerprint Liveness Detection** / **Presentation Attack Detection (PAD)** module for contactless fingerprint authentication.

The goal is to classify a captured fingerprint image as:

- **LIVE**: real finger captured directly using a mobile camera
- **SPOOF**: fake presentation attack image, such as a fingerprint image recaptured from a laptop/mobile screen

This module acts as a security gate before fingerprint matching. If the input is classified as spoof, the authentication pipeline should reject it before feature extraction or matching.

---

## Project Objective

In a contactless fingerprint authentication system, an attacker may try to present a printed fingerprint photo or replay a fingerprint image on a screen. This project trains a lightweight CNN model to detect such spoof attempts from still images.

The assignment requirements implemented here are:

- Binary classifier: `LIVE` vs `SPOOF`
- Transfer learning using a pretrained CNN
- Input image size: `224x224`
- 70/15/15 train-validation-test split
- Minimum 20 epochs of training
- Adam optimizer with learning rate `0.001`
- Threshold calibration using validation scores
- APCER, BPCER, EER calculation
- CPU inference time measurement
- Required plots:
  - Score distribution histogram
  - APCER-BPCER tradeoff curve

---

## Dataset

I used a **self-collected contactless fingerprint dataset**.

The original dataset is organized as:

```text
data/
├── finger/          # LIVE images
└── finger spoof/    # SPOOF images
```

Dataset size:

| Class | Description | Count |
|---|---|---:|
| LIVE | Real finger captured directly using mobile camera | 66 |
| SPOOF | Fingerprint recaptured from screen replay | 66 |
| Total |  | 132 |

The training script automatically creates a reproducible 70/15/15 split:

| Split | LIVE | SPOOF | Total |
|---|---:|---:|---:|
| Train | 46 | 46 | 92 |
| Validation | 10 | 10 | 20 |
| Test | 10 | 10 | 20 |

### Example LIVE Image

![Example LIVE image](data/finger/IMG20260804173036_01.jpg)

### Example SPOOF Image

![Example SPOOF image](data/finger%20spoof/IMG20260804182004_01.jpg)

---

## Methodology

### Model

I used **MobileNetV3-Small** with transfer learning.

Reason for choosing MobileNetV3-Small:

- It is lightweight and suitable for mobile/edge deployment.
- It has fast CPU inference.
- It is recommended in the assignment.
- It is strong enough for a small binary image classification task.

The final classification layer is replaced with a 2-class output:

```text
Class 0: LIVE
Class 1: SPOOF
```

For threshold calibration, the model uses the LIVE probability:

```text
live_score = softmax(output)[LIVE]
```

Prediction rule:

```text
if live_score >= threshold:
    prediction = LIVE
else:
    prediction = SPOOF
```

### Preprocessing and Augmentation

All images are resized/cropped to `224x224`.

Training augmentations:

- Random resized crop
- Random rotation
- Brightness/contrast/saturation jitter
- Horizontal flip
- ImageNet normalization

Validation and test preprocessing:

- Resize
- Center crop
- ImageNet normalization

---

## Threshold Calibration

The assignment specifically says not to use the default threshold of `0.5`.

After training, validation-set scores are swept from `0.00` to `1.00` in steps of `0.01`.

At every threshold:

```text
BPCER = live images wrongly rejected / total live images
APCER = spoof images wrongly accepted / total spoof images
```

The selected operating threshold is the threshold closest to the required **BPCER = 3%** operating point.

Selected threshold:

```text
threshold = 0.99
```

Because the validation set has only 10 live images, exact 3% BPCER is not numerically possible. One wrongly rejected live image would already mean 10% BPCER. Therefore, the closest achievable threshold was selected.

---

## Results

Evaluation was performed on the held-out test set.

```text
Test images: 20
Live test images: 10
Spoof test images: 10
Selected threshold: 0.99
Accuracy: 100.00%
APCER @ selected threshold: 0.00%
BPCER @ selected threshold: 0.00%
Test EER: 0.00% at threshold = 0.58
Inference time: 8.60 ms/image on CPU
```

### Metric Summary

| Metric | Result |
|---|---:|
| Accuracy | 100.00% |
| APCER | 0.00% |
| BPCER | 0.00% |
| EER | 0.00% |
| Selected threshold | 0.99 |
| CPU inference time | 8.60 ms/image |

The inference time is well below the assignment target of **500 ms per image**.

---

## Result Plots

### Score Distribution

The plot below shows the separation between LIVE and SPOOF scores. Higher scores mean the model is more confident that the input is LIVE.

![Score Distribution](score_distribution.png)

### APCER-BPCER Tradeoff Curve

The plot below shows the tradeoff between attack acceptance and bona-fide rejection as the decision threshold changes.

![APCER-BPCER Curve](apcer_bpcer_curve.png)

---

## How to Run

### 1. Install Dependencies

```bash
python -m pip install --timeout 1000 -r requirements.txt
```

### 2. Train the Model

```bash
python liveness_train.py --epochs 20
```

Training outputs:

```text
liveness_model.pth
processed_data/
training_history.json
```

### 3. Evaluate the Model

```bash
python liveness_eval.py --model liveness_model.pth
```

Evaluation outputs:

```text
evaluation_results.json
score_distribution.png
apcer_bpcer_curve.png
```

### 4. Run Inference on One Image

LIVE example:

```bash
python liveness_infer.py --image "data/finger/IMG20260804173036_01.jpg" --model liveness_model.pth
```

Output:

```text
Prediction: LIVE
Confidence: 1.0000
Live score: 1.0000
Spoof score: 0.0000
Threshold: 0.99
Inference time: 16.19 ms on CPU
```

SPOOF example:

```bash
python liveness_infer.py --image "data/finger spoof/IMG20260804182004_01.jpg" --model liveness_model.pth
```

Output:

```text
Prediction: SPOOF
Confidence: 0.9981
Live score: 0.0019
Spoof score: 0.9981
Threshold: 0.99
Inference time: 8.94 ms on CPU
```


## Files

| File | Description |
|---|---|
| `liveness_common.py` | Shared dataset, model, metric, threshold and utility functions |
| `liveness_train.py` | Trains MobileNetV3-Small and saves `liveness_model.pth` |
| `liveness_eval.py` | Evaluates APCER, BPCER, EER, inference time and generates plots |
| `liveness_infer.py` | Runs inference on a single image |
| `requirements.txt` | Python dependencies |
| `liveness_model.pth` | Trained model weights |
| `score_distribution.png` | Required score histogram plot |
| `apcer_bpcer_curve.png` | Required APCER-BPCER curve |
| `evaluation_results.json` | Saved evaluation metrics and test scores |
| `training_history.json` | Saved training metrics |


---

## Report Questions

### 1. What dataset did you use? How many LIVE and SPOOF samples total?

I used a self-collected contactless fingerprint dataset. LIVE samples were captured directly from a real finger using a mobile camera. SPOOF samples were captured by displaying or replaying fingerprint images on a laptop/mobile screen and photographing them again using a mobile camera.

The dataset contains:

```text
LIVE images: 66
SPOOF images: 66
Total images: 132
```

### 2. Which CNN backbone did you choose and why?

I chose MobileNetV3-Small because it is lightweight, fast, and suitable for mobile deployment. Since liveness detection is expected to run before fingerprint matching in a mobile SDK, the model must be efficient. The measured CPU inference time was around 8.60 ms per image, which is much faster than the required 500 ms budget.

### 3. What threshold did you set? What is APCER at BPCER = 3%?

The selected threshold was:

```text
threshold = 0.99
```

At this threshold, the test results were:

```text
APCER = 0.00%
BPCER = 0.00%
```

Exact 3% BPCER is not possible with only 10 live validation images, because one rejected live sample would already produce 10% BPCER. Therefore, I selected the closest achievable threshold to the 3% BPCER target.

### 4. What is your EER?

The estimated test EER was:

```text
EER = 0.00% at threshold = 0.58
```

In plain language, EER is the point where the rate of wrongly accepting spoof attacks and wrongly rejecting real users is approximately equal. A lower EER means better separation between live and spoof samples.

### 5. What attack types would fool your model?

The current model is trained mainly on screen replay attacks, so it is expected to perform best against similar screen-based spoofs.

Printed photo attacks may also be detected if the print introduces visible texture, blur, lighting mismatch, or flat-surface artifacts. Screen replay attacks may reveal display pixels, moire patterns, glare, or screen borders. A high-quality 3D mold would be the hardest attack because it can preserve real physical finger shape and lighting behavior.

### 6. Why do we fix BPCER and not APCER when choosing the operating threshold?

BPCER measures how often genuine users are wrongly rejected. In a real biometric product, we first decide the maximum user inconvenience allowed, such as rejecting no more than 3% of real users. After fixing that usability constraint, APCER tells us the remaining security risk.

This makes threshold selection practical: first control the real-user failure rate, then measure how many attacks still pass.

### 7. If you had 3 months and a proper dataset, what would you do differently?

With more time and a better dataset, I would:

- Collect data from many users instead of one/few fingers.
- Use multiple phones, lighting conditions, backgrounds, distances, and finger angles.
- Include more spoof types: printed paper, glossy paper, screen replay, high-resolution display replay, and 3D molds.
- Add finger ROI detection/cropping before classification.
- Compare MobileNetV3-Small, EfficientNet-B0, ResNet-18, and possibly a small vision transformer.
- Add video-based liveness cues such as motion, reflection changes, focus changes, and temporal consistency.
- Calibrate the final operating threshold on a much larger validation set.
- Test on a completely unseen external test set to estimate real-world generalization.

---

## Limitations

The current result is strong on the collected dataset, but the dataset is small and may contain collection bias. Since the live and spoof images may differ in background, lighting, screen texture, or capture setup, the model may learn some dataset-specific cues.

Therefore, this project should be interpreted as a correct PAD prototype and evaluation pipeline, not as a production-ready anti-spoofing model. For production use, a larger and more diverse dataset is required.

---

## Conclusion

This project successfully implements the required fingerprint liveness detection pipeline:

- Trained MobileNetV3-Small binary classifier
- Saved model as `liveness_model.pth`
- Calibrated decision threshold instead of using default `0.5`
- Reported APCER, BPCER, EER and inference time
- Generated required plots
- Achieved fast CPU inference suitable for mobile-oriented PAD usage

