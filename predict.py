# ═══════════════════════════════════════════════════════════════
# STAGE 5 — Prediction Module  (DeepSense v2)
# predict.py — single audio file → full result dict
# Used by the desktop app and can be used standalone
# ═══════════════════════════════════════════════════════════════

import os, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings("ignore")
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

import numpy as np
import librosa
import joblib
import tensorflow as tf

# ── SETTINGS ─────────────────────────────────────────────────
SR            = 22050
N_MELS        = 128
TARGET_FRAMES = 215
N_MFCC        = 42
CLIP_DURATION = 3.0
CNN_THRESHOLD = 0.40   # if CNN confidence < this, flag as low confidence

# ── FEATURE EXTRACTION ───────────────────────────────────────
def load_audio(path):
    y, _ = librosa.load(path, sr=SR, duration=CLIP_DURATION, mono=True)
    return y

def extract_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                          n_fft=2048, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < TARGET_FRAMES:
        mel_db = np.pad(mel_db, ((0,0),(0, TARGET_FRAMES - mel_db.shape[1])),
                        mode='constant', constant_values=-80)
    else:
        mel_db = mel_db[:, :TARGET_FRAMES]
    return mel_db

def extract_mfcc(y):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)


# ── MODEL LOADER ─────────────────────────────────────────────
class DeepSensePredictor:
    """
    Load all models once, then call predict(audio_path) repeatedly.
    This avoids reloading models on every prediction.
    """

    def __init__(self, models_dir):
        self.models_dir = models_dir
        self._loaded    = False

    def load(self, status_callback=None):
        def _status(msg):
            if status_callback:
                status_callback(msg)
            else:
                print(f"  {msg}")

        _status("Loading CNN species model...")
        self.cnn     = tf.keras.models.load_model(
                            os.path.join(self.models_dir, "species_cnn_model.h5"))

        _status("Loading sklearn models...")
        self.rf_cat  = joblib.load(os.path.join(self.models_dir, "category_model.pkl"))
        self.svm_bio = joblib.load(os.path.join(self.models_dir, "biotic_model.pkl"))
        self.gb_haz  = joblib.load(os.path.join(self.models_dir, "hazard_model.pkl"))
        self.gb_dist = joblib.load(os.path.join(self.models_dir, "distance_model.pkl"))

        _status("Loading encoders & scaler...")
        self.le_sp   = joblib.load(os.path.join(self.models_dir, "le_species.pkl"))
        self.le_cat  = joblib.load(os.path.join(self.models_dir, "le_category.pkl"))
        self.scaler  = joblib.load(os.path.join(self.models_dir, "mfcc_scaler.pkl"))

        self._loaded = True
        _status("✅ All models loaded")

    def predict(self, audio_path):
        if not self._loaded:
            raise RuntimeError("Call load() before predict()")

        # ── audio loading
        y = load_audio(audio_path)

        # ── features
        mel       = extract_mel(y)[np.newaxis, ..., np.newaxis]   # (1,128,215,1)
        mfcc_raw  = extract_mfcc(y).reshape(1, -1)
        mfcc_sc   = self.scaler.transform(mfcc_raw)

        # ── CNN species
        cnn_probs   = self.cnn.predict(mel, verbose=0)[0]
        cnn_idx     = int(np.argmax(cnn_probs))
        cnn_conf    = float(cnn_probs[cnn_idx])
        species     = str(self.le_sp.classes_[cnn_idx])

        # top-3 species
        top3_idx    = np.argsort(cnn_probs)[-3:][::-1]
        top3        = [(str(self.le_sp.classes_[i]), float(cnn_probs[i]))
                       for i in top3_idx]

        # ── category
        cat_idx     = int(self.rf_cat.predict(mfcc_sc)[0])
        cat_probs   = self.rf_cat.predict_proba(mfcc_sc)[0]
        category    = str(self.le_cat.classes_[cat_idx])
        cat_conf    = float(cat_probs[cat_idx])

        # ── biotic
        bio_pred    = int(self.svm_bio.predict(mfcc_sc)[0])
        bio_probs   = self.svm_bio.predict_proba(mfcc_sc)[0]
        biotic      = "Biotic" if bio_pred == 1 else "Abiotic"
        bio_conf    = float(bio_probs[bio_pred])

        # ── hazard
        haz_pred    = int(self.gb_haz.predict(mfcc_sc)[0])
        haz_probs   = self.gb_haz.predict_proba(mfcc_sc)[0]
        hazardous   = "Hazardous" if haz_pred == 1 else "Safe"
        haz_conf    = float(haz_probs[haz_pred])

        # ── distance
        dist_log    = float(self.gb_dist.predict(mfcc_sc)[0])
        distance_m  = float(np.expm1(dist_log))
        distance_m  = round(max(1.0, distance_m), 1)

        return {
            # core predictions
            "file":            os.path.basename(audio_path),
            "species":         species,
            "species_conf":    round(cnn_conf * 100, 1),
            "species_top3":    [(s, round(c*100,1)) for s,c in top3],
            "species_probs":   cnn_probs.tolist(),
            "species_labels":  list(self.le_sp.classes_),
            "low_confidence":  cnn_conf < CNN_THRESHOLD,

            # category
            "category":        category,
            "category_conf":   round(cat_conf * 100, 1),

            # biotic
            "biotic":          biotic,
            "biotic_conf":     round(bio_conf * 100, 1),

            # hazard
            "hazardous":       hazardous,
            "hazard_conf":     round(haz_conf * 100, 1),

            # distance
            "distance_m":      distance_m,
        }


# ── STANDALONE TEST ──────────────────────────────────────────
if __name__ == "__main__":
    import sys

    MODELS_DIR = r"C:\vishal files\live in lab\python programs\prototype\new project\saved_models"

    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_audio.wav>")
        print("\nRunning self-test with a dummy sine wave...")

        # Generate a test tone
        import soundfile as sf
        import tempfile
        y_test = np.sin(2 * np.pi * 440 * np.linspace(0, 3, SR*3)).astype(np.float32)
        tmp    = tempfile.mktemp(suffix=".wav")
        sf.write(tmp, y_test, SR)
        audio_path = tmp
    else:
        audio_path = sys.argv[1]

    print(f"\nLoading models from: {MODELS_DIR}")
    predictor = DeepSensePredictor(MODELS_DIR)
    predictor.load()

    print(f"\nAnalyzing: {audio_path}")
    result = predictor.predict(audio_path)

    print("\n" + "=" * 50)
    print("  PREDICTION RESULT")
    print("=" * 50)
    print(f"  File       : {result['file']}")
    print(f"  Species    : {result['species']}  ({result['species_conf']}%)")
    if result['low_confidence']:
        print(f"  ⚠  Low confidence — treat with caution")
    print(f"\n  Top-3 species:")
    for sp, conf in result['species_top3']:
        print(f"    {sp:<40} {conf:>5.1f}%")
    print(f"\n  Category   : {result['category']}  ({result['category_conf']}%)")
    print(f"  Biotic     : {result['biotic']}  ({result['biotic_conf']}%)")
    print(f"  Hazardous  : {result['hazardous']}  ({result['hazard_conf']}%)")
    print(f"  Distance   : ~{result['distance_m']} m")
    print("=" * 50)
