# ═══════════════════════════════════════════════════════════════
# STAGE 3 — Model Training  (DeepSense v2)
# Trains 5 models:
#   1. CNN          → species classification (37 classes)
#   2. Random Forest → category classification (4 classes)
#   3. SVM          → biotic / abiotic (binary)
#   4. Gradient Boosting → hazard detection (binary)
#   5. Gradient Boosting → distance regression
# Saves all models + scaler to saved_models/
# ═══════════════════════════════════════════════════════════════

import os, warnings, time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings("ignore")
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# ── PATHS ────────────────────────────────────────────────────
FEATURES_DIR  = r"C:\vishal files\live in lab\python programs\prototype\new project\features"
MODELS_DIR    = r"C:\vishal files\live in lab\python programs\prototype\new project\saved_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ── TRAINING SETTINGS ────────────────────────────────────────
TEST_SIZE     = 0.15
VAL_SIZE      = 0.15
RANDOM_STATE  = 42
CNN_EPOCHS    = 40
CNN_BATCH     = 32

print("=" * 62)
print("STAGE 3 — Model Training  (DeepSense v2)")
print("=" * 62)

# ── LOAD FEATURES ─────────────────────────────────────────────
print("\nLoading features...")
mel   = np.load(os.path.join(FEATURES_DIR, "mel_specs.npy"))
mfcc  = np.load(os.path.join(FEATURES_DIR, "mfcc_features.npy"))
y_sp  = np.load(os.path.join(FEATURES_DIR, "labels_species.npy"))
y_cat = np.load(os.path.join(FEATURES_DIR, "labels_category.npy"))
y_bio = np.load(os.path.join(FEATURES_DIR, "labels_biotic.npy"))
y_haz = np.load(os.path.join(FEATURES_DIR, "labels_hazard.npy"))
le_sp  = joblib.load(os.path.join(FEATURES_DIR, "le_species.pkl"))
le_cat = joblib.load(os.path.join(FEATURES_DIR, "le_category.pkl"))

n_species  = len(le_sp.classes_)
n_category = len(le_cat.classes_)

print(f"  Samples        : {len(mel)}")
print(f"  mel shape      : {mel.shape}")
print(f"  mfcc shape     : {mfcc.shape}")
print(f"  Species classes: {n_species}")
print(f"  Category classes:{n_category}")

# ── SCALE MFCC ────────────────────────────────────────────────
print("\nFitting StandardScaler on MFCC features...")
scaler = StandardScaler()
mfcc_scaled = scaler.fit_transform(mfcc)
joblib.dump(scaler, os.path.join(MODELS_DIR, "mfcc_scaler.pkl"))
print("  ✅ Scaler saved")

# ── TRAIN / VAL / TEST SPLITS ─────────────────────────────────
print("\nSplitting data...")

# For CNN (mel specs)
mel_4d = mel[..., np.newaxis]   # (N, 128, 215, 1)
X_mel_tv, X_mel_test, y_sp_tv, y_sp_test = train_test_split(
    mel_4d, y_sp, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_sp)
X_mel_train, X_mel_val, y_sp_train, y_sp_val = train_test_split(
    X_mel_tv, y_sp_tv, test_size=VAL_SIZE/(1-TEST_SIZE),
    random_state=RANDOM_STATE, stratify=y_sp_tv)

# For sklearn models (MFCC)
X_tv, X_test, yc_tv, yc_test, yb_tv, yb_test, yh_tv, yh_test = train_test_split(
    mfcc_scaled, y_cat, y_bio, y_haz,
    test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_cat)
X_train, X_val, yc_train, yc_val, yb_train, yb_val, yh_train, yh_val = train_test_split(
    X_tv, yc_tv, yb_tv, yh_tv,
    test_size=VAL_SIZE/(1-TEST_SIZE), random_state=RANDOM_STATE, stratify=yc_tv)

print(f"  CNN   — train:{len(X_mel_train)}  val:{len(X_mel_val)}  test:{len(X_mel_test)}")
print(f"  MFCC  — train:{len(X_train)}  val:{len(X_val)}  test:{len(X_test)}")

# ── SAVE TEST SETS FOR EVALUATION ────────────────────────────
np.save(os.path.join(MODELS_DIR, "X_mel_test.npy"),  X_mel_test)
np.save(os.path.join(MODELS_DIR, "y_sp_test.npy"),   y_sp_test)
np.save(os.path.join(MODELS_DIR, "X_mfcc_test.npy"), X_test)
np.save(os.path.join(MODELS_DIR, "y_cat_test.npy"),  yc_test)
np.save(os.path.join(MODELS_DIR, "y_bio_test.npy"),  yb_test)
np.save(os.path.join(MODELS_DIR, "y_haz_test.npy"),  yh_test)

# ═══════════════════════════════════════════════════════════════
# MODEL 1 — CNN (Species Classification)
# ═══════════════════════════════════════════════════════════════
print("\n" + "─"*62)
print("MODEL 1 — CNN  (species, 37 classes)")
print("─"*62)

# Class weights to handle imbalance
cw = compute_class_weight('balanced', classes=np.unique(y_sp_train), y=y_sp_train)
class_weight_dict = dict(enumerate(cw))

def build_cnn(n_classes, input_shape=(128, 215, 1)):
    inp = layers.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 2
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 3
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.3)(x)

    # Block 4
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # Dense head
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)

    m = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return m

cnn_model = build_cnn(n_species)
cnn_model.summary()

cnn_callbacks = [
    callbacks.EarlyStopping(patience=7, restore_best_weights=True,
                             monitor='val_accuracy', verbose=1),
    callbacks.ReduceLROnPlateau(patience=4, factor=0.5, min_lr=1e-6,
                                 monitor='val_loss', verbose=1),
    callbacks.ModelCheckpoint(
        os.path.join(MODELS_DIR, "species_cnn_best.h5"),
        save_best_only=True, monitor='val_accuracy', verbose=0)
]

t0 = time.time()
history = cnn_model.fit(
    X_mel_train, y_sp_train,
    validation_data=(X_mel_val, y_sp_val),
    epochs=CNN_EPOCHS,
    batch_size=CNN_BATCH,
    class_weight=class_weight_dict,
    callbacks=cnn_callbacks,
    verbose=1
)

# Evaluate on test set
cnn_preds = np.argmax(cnn_model.predict(X_mel_test, verbose=0), axis=1)
cnn_acc   = accuracy_score(y_sp_test, cnn_preds)
print(f"\n✅ CNN Test Accuracy: {cnn_acc*100:.2f}%  (trained in {(time.time()-t0)/60:.1f} min)")
print(classification_report(y_sp_test, cnn_preds,
      target_names=le_sp.classes_, zero_division=0))

cnn_model.save(os.path.join(MODELS_DIR, "species_cnn_model.h5"))
joblib.dump(le_sp,  os.path.join(MODELS_DIR, "le_species.pkl"))
print("  ✅ species_cnn_model.h5 saved")

# ═══════════════════════════════════════════════════════════════
# MODEL 2 — Random Forest (Category Classification)
# ═══════════════════════════════════════════════════════════════
print("\n" + "─"*62)
print("MODEL 2 — Random Forest  (category, 4 classes)")
print("─"*62)

t0 = time.time()
rf_cat = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=4,
    class_weight='balanced',
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf_cat.fit(X_train, yc_train)
cat_preds = rf_cat.predict(X_test)
cat_acc   = accuracy_score(yc_test, cat_preds)
print(f"✅ Category RF Test Accuracy: {cat_acc*100:.2f}%  ({time.time()-t0:.1f}s)")
print(classification_report(yc_test, cat_preds,
      target_names=le_cat.classes_, zero_division=0))
joblib.dump(rf_cat,  os.path.join(MODELS_DIR, "category_model.pkl"))
joblib.dump(le_cat,  os.path.join(MODELS_DIR, "le_category.pkl"))
print("  ✅ category_model.pkl saved")

# ═══════════════════════════════════════════════════════════════
# MODEL 3 — SVM (Biotic / Abiotic)
# ═══════════════════════════════════════════════════════════════
print("\n" + "─"*62)
print("MODEL 3 — SVM  (biotic/abiotic, binary)")
print("─"*62)

t0 = time.time()
svm_bio = SVC(
    kernel='rbf', C=10, gamma='scale',
    class_weight='balanced',
    probability=True,
    random_state=RANDOM_STATE
)
svm_bio.fit(X_train, yb_train)
bio_preds = svm_bio.predict(X_test)
bio_acc   = accuracy_score(yb_test, bio_preds)
print(f"✅ Biotic SVM Test Accuracy: {bio_acc*100:.2f}%  ({time.time()-t0:.1f}s)")
print(classification_report(yb_test, bio_preds,
      target_names=['Abiotic','Biotic'], zero_division=0))
joblib.dump(svm_bio, os.path.join(MODELS_DIR, "biotic_model.pkl"))
print("  ✅ biotic_model.pkl saved")

# ═══════════════════════════════════════════════════════════════
# MODEL 4 — Gradient Boosting (Hazard Detection)
# ═══════════════════════════════════════════════════════════════
print("\n" + "─"*62)
print("MODEL 4 — Gradient Boosting  (hazard, binary)")
print("─"*62)

t0 = time.time()
gb_haz = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    random_state=RANDOM_STATE
)
gb_haz.fit(X_train, yh_train)
haz_preds = gb_haz.predict(X_test)
haz_acc   = accuracy_score(yh_test, haz_preds)
print(f"✅ Hazard GB Test Accuracy: {haz_acc*100:.2f}%  ({time.time()-t0:.1f}s)")
print(classification_report(yh_test, haz_preds,
      target_names=['Safe','Hazardous'], zero_division=0))
joblib.dump(gb_haz, os.path.join(MODELS_DIR, "hazard_model.pkl"))
print("  ✅ hazard_model.pkl saved")

# ═══════════════════════════════════════════════════════════════
# MODEL 5 — Gradient Boosting Regressor (Distance Estimation)
# ═══════════════════════════════════════════════════════════════
print("\n" + "─"*62)
print("MODEL 5 — Gradient Boosting  (distance regressor)")
print("─"*62)

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Simulate distance labels from MFCC energy (proxy for real distance labels)
# In a real system these would come from GPS-tagged recordings.
# Here we use a physics-inspired proxy: lower energy → farther away
np.random.seed(RANDOM_STATE)
energy       = np.mean(mfcc_scaled**2, axis=1)
dist_labels  = np.log1p(np.clip(50 / (energy + 0.1) +
                np.random.randn(len(energy)) * 2, 1, 500))

X_tv_r, X_test_r, y_tv_r, y_test_r = train_test_split(
    mfcc_scaled, dist_labels,
    test_size=TEST_SIZE, random_state=RANDOM_STATE)
X_train_r, _, y_train_r, _ = train_test_split(
    X_tv_r, y_tv_r,
    test_size=VAL_SIZE/(1-TEST_SIZE), random_state=RANDOM_STATE)

t0 = time.time()
gb_dist = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    random_state=RANDOM_STATE
)
gb_dist.fit(X_train_r, y_train_r)
dist_preds = gb_dist.predict(X_test_r)
mae = mean_absolute_error(y_test_r, dist_preds)
r2  = r2_score(y_test_r, dist_preds)
print(f"✅ Distance Regressor — MAE: {mae:.3f}  R²: {r2:.3f}  ({time.time()-t0:.1f}s)")
joblib.dump(gb_dist, os.path.join(MODELS_DIR, "distance_model.pkl"))
print("  ✅ distance_model.pkl saved")

# ── FINAL SUMMARY ─────────────────────────────────────────────
print("\n" + "=" * 62)
print("TRAINING COMPLETE — All models saved")
print("=" * 62)
print(f"\n  📂 Models saved to: {MODELS_DIR}\n")
print(f"  {'Model':<35} {'Metric':<12} {'Score'}")
print(f"  {'─'*55}")
print(f"  {'CNN (Species)':<35} {'Accuracy':<12} {cnn_acc*100:.1f}%")
print(f"  {'Random Forest (Category)':<35} {'Accuracy':<12} {cat_acc*100:.1f}%")
print(f"  {'SVM (Biotic/Abiotic)':<35} {'Accuracy':<12} {bio_acc*100:.1f}%")
print(f"  {'Gradient Boosting (Hazard)':<35} {'Accuracy':<12} {haz_acc*100:.1f}%")
print(f"  {'Gradient Boosting (Distance)':<35} {'R²':<12} {r2:.3f}")

print("\n─── Saved files ──────────────────────────────────────")
for f in sorted(os.listdir(MODELS_DIR)):
    size = os.path.getsize(os.path.join(MODELS_DIR, f)) / (1024*1024)
    print(f"  {f:<40} {size:.1f} MB")

print("\n✅ Run stage4_evaluate.py next.")
