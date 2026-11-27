# ♻️ EcoSortAI

**An AI-driven, gamified assistant that identifies electronic waste from a photo and shows how to dispose of it safely.**

> Live demo: _add the Streamlit link here after deployment_

Most people don't know where or how to dispose of broken electronics, so e-waste ends up in ordinary trash. EcoSortAI lets a user photograph an item, identifies it with a deep-learning model, explains how to recycle it, and rewards correct disposal with points and badges.

## Features

- **Image classification** of 10 e-waste categories with a confidence score
- **Recycling guidance** and a hazard level (High / Medium / Low) for each item
- **Human-in-the-loop verification:** the user confirms or corrects the prediction before earning points; a "Not an e-waste item" option handles out-of-scope photos
- **Gamification:** Eco-Points, badge tiers, and a Top-5 leaderboard, stored persistently in SQLite
- **Climate benefit estimate** (kg CO₂e) for items with a verified EPA match
- **Account settings:** users can reset their points or delete their own data

## Supported categories

Battery · Keyboard · Microwave · Mobile · Mouse · PCB · Player · Printer · Television · Washing Machine

## Model

| | |
|---|---|
| Architecture | MobileNetV3Small (ImageNet weights), transfer learning |
| Head | GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.3) → Dense(10, softmax) |
| Input | 224 × 224 RGB |
| Training | 15 epochs, Adam (lr 1e-3), batch size 32, base frozen |
| Augmentation | rotation ±20°, shifts 0.2, zoom 0.2, horizontal flip |
| Data split | 2400 train / 300 validation / 300 test (30 test images per class) |

### Results

- **Best validation accuracy:** 95.33%
- **Test accuracy:** 93.33% (95% CI ≈ 90.5% – 96.2%, n = 300)
- **Macro-average:** precision 0.94, recall 0.93, F1 0.93

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Battery | 0.88 | 0.93 | 0.90 |
| Keyboard | 1.00 | 0.97 | 0.98 |
| Microwave | 0.81 | 1.00 | 0.90 |
| Mobile | 0.93 | 0.93 | 0.93 |
| Mouse | 0.94 | 1.00 | 0.97 |
| PCB | 0.93 | 0.93 | 0.93 |
| Player | 0.96 | 0.83 | 0.89 |
| Printer | 0.96 | 0.90 | 0.93 |
| Television | 0.96 | 0.83 | 0.89 |
| Washing Machine | 1.00 | 1.00 | 1.00 |

![Confusion matrix](docs/confusion_matrix.png)
![Training curves](docs/training_curves.png)

## Climate benefit estimate

The estimate is `(landfill − recycling emission factor) × average item weight`, shown only for Keyboard, Mouse, Mobile, Printer and Television, the item types with a direct EPA category. Other items display "Not estimated" instead of a guess.

- Emission factors: U.S. EPA, *Waste Reduction Model (WARM) Version 16, Electronics* (Dec 2023), Exhibit 1-5.
- Average weights: Forti, Baldé & Kuehr (2018), *E-waste Statistics Guidelines on Classification, Reporting and Indicators*, 2nd ed., United Nations University (UNU-KEY averages, EU-28); printer weight via the Western Australia DWER e-waste fact sheet (2024).

## Project structure

```
EcoSort-AI/
├── app/
│   ├── app.py                # Streamlit interface
│   ├── database.py           # SQLite: users, points, history, leaderboard
│   ├── recycling_guide.py    # guidance and hazard level per class
│   └── carbon_estimator.py   # CO2e estimate
├── model/ewaste_classifier.keras
├── notebooks/model_training.ipynb
├── docs/                     # figures and screenshots
├── requirements.txt
└── README.md
```

## Run locally

TensorFlow does not yet support Python 3.14, so use Python 3.10–3.13 (3.11 recommended).

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cd app
python -m streamlit run app.py
```

## Dataset

Kaggle: [`akshat103/e-waste-image-dataset`](https://www.kaggle.com/datasets/akshat103/e-waste-image-dataset). The dataset is not included in this repository; please check its license on Kaggle before reuse.

## Limitations

- The test set is small (300 images), so the accuracy estimate has a wide confidence interval.
- Training, validation and test images all come from the same Kaggle dataset, so accuracy on real user photos may be lower.
- A softmax classifier always picks one of its 10 classes. In testing, a non-e-waste screenshot was labelled "PCB" with 78.8% confidence, which is why the app asks the user to verify results.
- Emission factors are U.S.-based, cover greenhouse gases only, and are screening-level; weights are EU-28 averages, not Bangladesh-specific.
- Login uses an email without a password or verification, so it is not suitable for real production use.
- On free cloud hosting, the SQLite database may reset when the app restarts.

## Future work

Add a Bangladesh-specific e-waste image set, compare MobileNetV3 with ResNet and EfficientNet, add an "is this e-waste?" pre-filter, and add proper authentication.

## Author

**MD Sumon Rayhan**, Department of Information and Communication Engineering (ICE)
sumonrayhan01926@gmail.com