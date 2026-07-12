# 🌊 DeepSense v2 — Underwater Acoustic Target Recognition System

> An AI-powered offline desktop application that analyzes underwater audio signals to identify marine species, detect vessel activity, classify environmental sounds, and flag potential hazards — all without an internet connection.

---

## 📸 Demo

![DeepSense Dashboard](https://via.placeholder.com/900x500/1A2B4A/00C8FF?text=DeepSense+v2+Dashboard)

> *Replace the above with a real screenshot of your app once it's running.*

---

## 🎯 What It Does

| Output | Model | Accuracy |
|---|---|---|
| Species Identification (37 classes) | CNN on Mel Spectrogram | 38.5% |
| Category Classification (4 classes) | Random Forest | 94.4% |
| Biotic / Abiotic Detection | SVM (RBF kernel) | 95.7% |
| Hazard Detection | Gradient Boosting | 97.3% |
| Distance Estimation | Gradient Boosting Regressor | R²: 0.74 |

---

## 🧠 How It Works

```
Audio File (.wav / .mp3 / .flac)
        ↓
Feature Extraction (Librosa)
   ├── Mel Spectrogram (128 × 215)
   └── MFCC (42 coefficients)
        ↓
Multi-Model Prediction Pipeline
   ├── CNN          → Species (37 classes)
   ├── Random Forest → Category (4 classes)
   ├── SVM          → Biotic / Abiotic
   ├── Grad. Boost  → Hazard Detection
   └── Grad. Boost  → Distance Estimation
        ↓
PyQt5 Dashboard (Offline Desktop App)
```

---

## 📂 Dataset

This project uses the **Watkins Marine Mammal Sound Database** combined with underwater vessel recordings.

| Category | Classes | Files |
|---|---|---|
| Marine Animals | 33 species | 1,247 |
| Vessels | 4 types (tug, cargo, tanker, passengership) | 2,445 |
| Natural Sounds | 5 types | 92 |
| Other Anthropogenic | 7 types | 19 |
| **Total** | **49 classes** | **3,803** |

**Download the dataset:**
- [Watkins Marine Mammal Sound Database](https://whoicall.whoi.edu/)
- [NOAA SanctSound](https://sanctsound.ioos.us/)
- Vessel sounds from [DeepShip](https://github.com/irfankhan552/DeepShip)

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/deepsense-v2.git
cd deepsense-v2
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare your dataset
Organize your audio files like this:
```
larger dataset/
  Marine Animals/
    Humpback Whale/
      file1.wav ...
    Bottlenose Dolphin/
      file1.wav ...
  Vessels/
    cargo/
      file1.wav ...
    tug/
      file1.wav ...
  Natural Sounds/
    Soundscape/
      file1.wav ...
  Other anthropogenic/
    Sonar/
      file1.wav ...
```

### 4. Update paths in scripts
Open each stage script and set `DATASET_ROOT`, `FEATURES_DIR`, and `MODELS_DIR`
to your actual folder paths.

### 5. Run the pipeline step by step

```bash
# Step 1 — Audit your dataset
python stage1_audit.py

# Step 2 — Extract features (takes ~2-5 minutes)
python stage2_preprocess.py

# Step 3 — Train all 5 models (CNN takes 20-40 min on CPU)
python stage3_train.py

# Step 4 — Evaluate and generate plots
python stage4_evaluate.py

# Step 5 — Launch the desktop app
python app.py
```

---

## 🖥️ Desktop App Features

| Page | Description |
|---|---|
| 🏠 Dashboard | Live stats — total analyzed, hazardous count, biotic/abiotic split |
| 🎙 Analyze | Drag-and-drop audio file → instant prediction with probability chart |
| 📋 History | Full table of all past predictions, saved between sessions |
| 📈 Charts | Species pie, hazard donut, biotic bar, category distribution |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| TensorFlow / Keras | CNN for species classification |
| Scikit-learn | Random Forest, SVM, Gradient Boosting |
| Librosa | Audio loading and feature extraction |
| PyQt5 | Desktop GUI framework |
| Matplotlib | Charts and evaluation plots |
| NumPy | Numerical operations |
| Joblib | Model serialization |

---

## 📊 Evaluation Results

All evaluation plots are generated automatically by `stage4_evaluate.py` and saved to `evaluation_results/`:

- `00_summary_dashboard.png` — Model performance overview
- `01_species_confusion_matrix.png` — CNN confusion matrix (37 classes)
- `02_species_per_class_accuracy.png` — Top/bottom class accuracy bars
- `03_species_roc_curve.png` — ROC curves for all 37 species
- `04_category_confusion_matrix.png` — Category confusion matrix
- `05_category_roc_curve.png` — Category ROC curves (AUC 0.98–1.00)
- `06_biotic_confusion_matrix.png` — Biotic/Abiotic confusion matrix
- `07_biotic_roc_curve.png` — Biotic ROC curve (AUC 0.990)
- `08_hazard_confusion_matrix.png` — Hazard confusion matrix
- `09_hazard_roc_curve.png` — Hazard ROC curve (AUC 0.994)

---

## 📁 Project Structure

```
deepsense-v2/
├── app.py                  # PyQt5 desktop application
├── predict.py              # Prediction module (DeepSensePredictor class)
├── stage1_audit.py         # Dataset audit script
├── stage2_preprocess.py    # Feature extraction pipeline
├── stage3_train.py         # Model training script
├── stage4_evaluate.py      # Evaluation — confusion matrix + ROC curves
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── .gitignore              # Excludes large model/data files
```

> **Note:** `saved_models/`, `features/`, and `larger dataset/` are excluded from
> this repository due to file size. Train the models locally using the steps above.

---

## 🔮 Future Work

- Real-time hydrophone / microphone input
- GPS tagging of detected events
- Larger dataset (adding DeepShip for vessels)
- Web-based dashboard for remote monitoring
- Replace rule-based hazard detector with a trained binary classifier

---

## 👨‍💻 Author

**Vishal G**
B.E — Computer Science, Sri Sai Ram Institute of Technology, Chennai
📧 shivabala4444@gmail.com

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
