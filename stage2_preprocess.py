# ═══════════════════════════════════════════════════════════════
# STAGE 2 — Preprocessing & Feature Extraction
# DeepSense v2
# ═══════════════════════════════════════════════════════════════
# Reads all .wav files → resamples to 22050 Hz → extracts:
#   • Mel spectrogram (128 × 215) for CNN
#   • MFCC (42 coefficients) for sklearn models
# Applies augmentation to minority classes
# Saves everything to:
#   features/mel_specs.npy, mfcc_features.npy,
#   labels_species.npy, labels_category.npy,
#   labels_biotic.npy, labels_hazard.npy
# ═══════════════════════════════════════════════════════════════

import os, sys, warnings, time
import numpy as np
import librosa
import joblib
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── PATHS ────────────────────────────────────────────────────
DATASET_ROOT = r"C:\vishal files\live in lab\python programs\prototype\new project\larger dataset"
OUTPUT_DIR   = r"C:\vishal files\live in lab\python programs\prototype\new project\features"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── AUDIO SETTINGS ───────────────────────────────────────────
SR            = 22050     # resample everything to this
N_MELS        = 128       # mel spectrogram bands
TARGET_FRAMES = 215       # ~2.5 seconds at 22050 Hz
N_MFCC        = 42        # MFCC coefficients
CLIP_DURATION = 3.0       # seconds — clips longer than this are trimmed

# ── LABEL MAPS ───────────────────────────────────────────────
# Top-level folder → category label
FOLDER_TO_CATEGORY = {
    "Marine Animals":      "Marine Animals",
    "Natural Sounds":      "Natural Sounds",
    "Other anthropogenic": "Anthropogenic",
    "Vessels":             "Vessels",
}

# Species → biotic (1) or abiotic (0)
BIOTIC_CATEGORIES = {"Marine Animals"}

# Category → hazardous (1) or not (0)
HAZARD_RULES = {
    "Marine Animals":  0,
    "Natural Sounds":  0,
    "Anthropogenic":   1,
    "Vessels":         1,
}

# ── MINORITY CLASS MERGING ───────────────────────────────────
# Classes with very few files are merged into a parent group
# to avoid training on 1-2 samples
MERGE_MAP = {
    "Acoustic Release":      "Other Anthropogenic",
    "Explosions":            "Other Anthropogenic",
    "Fishing Pinger":        "Other Anthropogenic",
    "Multibeam Echosounder": "Other Anthropogenic",
    "Scuba Divers":          "Other Anthropogenic",
    "Unknown Anthropogenic": "Other Anthropogenic",
    "Sonar":                 "Other Anthropogenic",
    "Hurricane":             "Natural Sounds",
    "Waves":                 "Natural Sounds",
    "Wind":                  "Natural Sounds",
    "Weddell Seal":          "Seal",
    "Leopard Seal":          "Seal",
    "Harp Seal":             "Seal",
    "Ross Seal":             "Seal",
    "Bearded Seal":          "Seal",
}

# Min files per class before augmentation kicks in
MIN_FILES_FOR_AUGMENT = 30

# ── FEATURE EXTRACTION ───────────────────────────────────────
def load_audio(path, sr=SR, duration=CLIP_DURATION):
    """Load audio file with librosa — handles all sample rates & formats."""
    try:
        y, _ = librosa.load(path, sr=sr, duration=duration, mono=True)
        if len(y) < sr * 0.5:   # skip clips shorter than 0.5s
            return None
        return y
    except Exception:
        return None

def extract_mel(y, sr=SR, n_mels=N_MELS, target_frames=TARGET_FRAMES):
    """128 × 215 mel spectrogram (dB scale)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                          n_fft=2048, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < target_frames:
        mel_db = np.pad(mel_db, ((0,0),(0, target_frames - mel_db.shape[1])),
                        mode='constant', constant_values=-80)
    else:
        mel_db = mel_db[:, :target_frames]
    return mel_db

def extract_mfcc(y, sr=SR, n_mfcc=N_MFCC):
    """42-dim MFCC (mean across time)."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

# ── AUGMENTATION ─────────────────────────────────────────────
def augment(y, sr=SR):
    """Returns list of augmented versions of the clip."""
    augmented = []
    # Time stretch
    for rate in [0.85, 1.15]:
        try:
            augmented.append(librosa.effects.time_stretch(y, rate=rate))
        except Exception:
            pass
    # Pitch shift
    for steps in [-2, 2]:
        try:
            augmented.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=steps))
        except Exception:
            pass
    # Add Gaussian noise
    noise = y + 0.005 * np.random.randn(len(y))
    augmented.append(noise.astype(np.float32))
    return augmented

# ── SCAN ALL FILES ───────────────────────────────────────────
print("=" * 60)
print("STAGE 2 — Preprocessing & Feature Extraction")
print("=" * 60)
print(f"\nScanning {DATASET_ROOT} ...")

file_records = []   # (path, species_label, category, biotic, hazard)

for root, dirs, files in os.walk(DATASET_ROOT):
    wav_files = [f for f in files if f.lower().endswith('.wav')]
    if not wav_files:
        continue

    rel   = os.path.relpath(root, DATASET_ROOT)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) < 2:
        continue

    top_folder = parts[0]      # e.g. "Marine Animals"
    species    = parts[-1]     # e.g. "Atlantic Spotted Dolphin"

    if top_folder not in FOLDER_TO_CATEGORY:
        continue

    # Apply merge map
    species_label = MERGE_MAP.get(species, species)
    category      = FOLDER_TO_CATEGORY[top_folder]
    biotic        = 1 if top_folder in BIOTIC_CATEGORIES else 0
    hazard        = HAZARD_RULES.get(category, 0)

    for fname in wav_files:
        fpath = os.path.join(root, fname)
        file_records.append((fpath, species_label, category, biotic, hazard))

print(f"Found {len(file_records)} audio files across all classes\n")

# Count per species for augmentation decisions
from collections import Counter
species_counts = Counter(r[1] for r in file_records)

print("─── Class counts after merging ───────────────────────")
for sp, cnt in sorted(species_counts.items(), key=lambda x: -x[1]):
    flag = " ⚠ (will augment)" if cnt < MIN_FILES_FOR_AUGMENT else ""
    print(f"  {sp:<45} {cnt:>4}{flag}")

# ── EXTRACT FEATURES ─────────────────────────────────────────
mel_specs   = []
mfcc_feats  = []
lbl_species = []
lbl_category= []
lbl_biotic  = []
lbl_hazard  = []

total   = len(file_records)
done    = 0
skipped = 0
augmented_count = 0

print(f"\nExtracting features from {total} files...")
print("(This will take several minutes — please wait)\n")
t0 = time.time()

for fpath, species, category, biotic, hazard in file_records:
    done += 1
    if done % 100 == 0 or done == total:
        elapsed  = time.time() - t0
        per_file = elapsed / done
        remaining= (total - done) * per_file
        print(f"  [{done}/{total}]  {species:<35}  "
              f"elapsed {elapsed:.0f}s  ~{remaining:.0f}s remaining", end='\r')

    y = load_audio(fpath)
    if y is None:
        skipped += 1
        continue

    mel  = extract_mel(y)
    mfcc = extract_mfcc(y)

    mel_specs.append(mel)
    mfcc_feats.append(mfcc)
    lbl_species.append(species)
    lbl_category.append(category)
    lbl_biotic.append(biotic)
    lbl_hazard.append(hazard)

    # Augment minority classes
    if species_counts[species] < MIN_FILES_FOR_AUGMENT:
        for y_aug in augment(y):
            mel_aug  = extract_mel(y_aug)
            mfcc_aug = extract_mfcc(y_aug)
            mel_specs.append(mel_aug)
            mfcc_feats.append(mfcc_aug)
            lbl_species.append(species)
            lbl_category.append(category)
            lbl_biotic.append(biotic)
            lbl_hazard.append(hazard)
            augmented_count += 1

print(f"\n\n✅ Feature extraction complete")
print(f"   Original files processed : {len(mel_specs) - augmented_count}")
print(f"   Augmented samples added  : {augmented_count}")
print(f"   Skipped (corrupt/short)  : {skipped}")
print(f"   Total samples            : {len(mel_specs)}")

# ── CONVERT TO NUMPY ARRAYS ───────────────────────────────────
print("\nConverting to numpy arrays...")
mel_arr   = np.array(mel_specs,  dtype=np.float32)
mfcc_arr  = np.array(mfcc_feats, dtype=np.float32)
bio_arr   = np.array(lbl_biotic, dtype=np.int8)
haz_arr   = np.array(lbl_hazard, dtype=np.int8)

# Encode string labels
le_species  = LabelEncoder()
le_category = LabelEncoder()
sp_arr  = le_species.fit_transform(lbl_species)
cat_arr = le_category.fit_transform(lbl_category)

print(f"\n   mel_specs  shape : {mel_arr.shape}")
print(f"   mfcc_feats shape : {mfcc_arr.shape}")
print(f"   Species classes  : {len(le_species.classes_)}")
print(f"   Category classes : {len(le_category.classes_)}")

# ── SAVE ──────────────────────────────────────────────────────
print(f"\nSaving features to {OUTPUT_DIR} ...")

np.save(os.path.join(OUTPUT_DIR, "mel_specs.npy"),       mel_arr)
np.save(os.path.join(OUTPUT_DIR, "mfcc_features.npy"),   mfcc_arr)
np.save(os.path.join(OUTPUT_DIR, "labels_species.npy"),  sp_arr)
np.save(os.path.join(OUTPUT_DIR, "labels_category.npy"), cat_arr)
np.save(os.path.join(OUTPUT_DIR, "labels_biotic.npy"),   bio_arr)
np.save(os.path.join(OUTPUT_DIR, "labels_hazard.npy"),   haz_arr)

joblib.dump(le_species,  os.path.join(OUTPUT_DIR, "le_species.pkl"))
joblib.dump(le_category, os.path.join(OUTPUT_DIR, "le_category.pkl"))

# Save species → category mapping for inference
sp_to_cat = {}
for sp, cat in zip(lbl_species, lbl_category):
    sp_to_cat[sp] = cat
joblib.dump(sp_to_cat, os.path.join(OUTPUT_DIR, "species_to_category.pkl"))

print("\n─── Files saved ──────────────────────────────────────")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / (1024*1024)
    print(f"  {f:<35} {size:.1f} MB")

elapsed = time.time() - t0
print(f"\n⏱  Total time: {elapsed/60:.1f} minutes")
print("\n─── Species class distribution (final) ──────────────")
final_counts = Counter(lbl_species)
for sp, cnt in sorted(final_counts.items(), key=lambda x: -x[1]):
    print(f"  {sp:<45} {cnt:>4}")

print("\n" + "=" * 60)
print("✅ Stage 2 complete! Run stage3_train.py next.")
print("=" * 60)
