# Human Activity Recognition — Hybrid ML on UCI HAR 🏃

A machine learning project that recognises six human activities — **walking, walking upstairs, walking downstairs, sitting, standing, and laying** — from smartphone accelerometer and gyroscope signals.

This is a **companion project** to my published paper *"Hybrid Machine Learning Techniques to Detect Real-Time Human Activity Using UCI Dataset"* (EAI Endorsed Transactions on Internet of Things). It is an independent, runnable implementation of the same idea — combining several classifiers into a hybrid model — on the same public dataset. It does not reproduce the paper's exact experimental setup or numbers.

## Problem

Smartphones continuously record motion signals. Classifying those signals into activities enables applications in fitness tracking, rehabilitation monitoring, fall detection, and context-aware services. The challenge is that activities such as *sitting* vs *standing* produce very similar sensor patterns.

## Approach

1. **Dataset** — the public [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset: 30 volunteers, waist-mounted smartphone, 561 engineered time/frequency-domain features per 2.56-second window. `train.py` downloads it automatically on first run (7,352 train / 2,947 test samples, subject-disjoint split as provided by UCI).
2. **Models compared**
   - Support Vector Machine (RBF kernel, C=10) on standardised features
   - Random Forest (300 trees)
   - Multi-Layer Perceptron (128 → 64 hidden units, ReLU)
   - **Hybrid ensemble** — soft-voting combination of the three models above
3. **Evaluation** — accuracy and macro-F1 on the held-out UCI test set, per-class precision/recall, and a confusion matrix for the best model.

## Results

Results from running `train.py` (saved to `results/metrics.json`):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **SVM (RBF)** | **0.9549** | 0.9540 |
| **Hybrid Ensemble (soft voting)** | **0.9549** | **0.9541** |
| MLP (128, 64) | 0.9444 | 0.9442 |
| Random Forest | 0.9287 | 0.9271 |

The hybrid ensemble matches the best single model (SVM) while being less sensitive to any one model's weaknesses. Per-class results for the best model show *laying* is recognised almost perfectly (F1 = 1.00), while *sitting* vs *standing* remains the hardest pair (F1 ≈ 0.93–0.94) — consistent with the literature, since both are static postures with similar gravity orientation.

![Confusion matrix](results/confusion_matrix.png)

## How to Run

```bash
# 1. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate (dataset downloads automatically on first run)
python train.py
```

Outputs are written to `results/metrics.json` and `results/confusion_matrix.png`.

## Project Structure

```
human-activity-recognition/
├── train.py                  # Dataset download, training, evaluation
├── requirements.txt
├── data/                     # UCI HAR dataset (auto-downloaded, git-ignored)
├── results/
│   ├── metrics.json          # Accuracy & macro-F1 for all models
│   └── confusion_matrix.png  # Best-model confusion matrix
├── LICENSE
└── README.md
```

## Limitations & Future Work

- Uses UCI's pre-engineered 561 features; a raw-signal pipeline (e.g., a 1-D CNN over the inertial signals) is a natural next step.
- The UCI split is subject-disjoint, so results reflect generalisation to unseen people, but all data comes from one device placement (waist) and a lab setting.
- Future work: feature selection to shrink the 561-feature vector for on-device inference, and a streaming/real-time demo with a sliding window over live phone sensors.

## References

- Anguita, D. et al. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN.
- Raza, H. et al. *Hybrid Machine Learning Techniques to Detect Real-Time Human Activity Using UCI Dataset.* EAI Endorsed Transactions on Internet of Things.

## License

MIT — see [LICENSE](LICENSE). Dataset: UCI Machine Learning Repository (public domain).
