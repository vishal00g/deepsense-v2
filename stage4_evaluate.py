# ═══════════════════════════════════════════════════════════════
# STAGE 4 — Evaluation  (DeepSense v2)
# Generates confusion matrices + ROC curves for all 5 models
# Saves all plots to: evaluation_results/
# ═══════════════════════════════════════════════════════════════

import os, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings("ignore")
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report, accuracy_score,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf

# ── PATHS ────────────────────────────────────────────────────
MODELS_DIR = r"C:\vishal files\live in lab\python programs\prototype\new project\saved_models"
OUTPUT_DIR = r"C:\vishal files\live in lab\python programs\prototype\new project\evaluation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── STYLE ─────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'axes.grid':        True,
    'grid.alpha':       0.3,
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
})
C_ACCENT  = '#0077CC'
C_ACCENT2 = '#00AADD'
C_DANGER  = '#E53935'
C_SUCCESS = '#00A878'
C_WARN    = '#F4A623'
PALETTE   = ['#0077CC','#00AADD','#00A878','#F4A623','#E53935',
             '#6C63FF','#FF6584','#43AA8B','#F9C74F','#90BE6D',
             '#277DA1','#577590','#4D908E','#43AA8B','#90BE6D']

print("=" * 60)
print("STAGE 4 — Model Evaluation  (DeepSense v2)")
print("=" * 60)

# ── LOAD TEST DATA ────────────────────────────────────────────
print("\nLoading test data & models...")
X_mel  = np.load(os.path.join(MODELS_DIR, "X_mel_test.npy"))
X_mfcc = np.load(os.path.join(MODELS_DIR, "X_mfcc_test.npy"))
y_sp   = np.load(os.path.join(MODELS_DIR, "y_sp_test.npy"))
y_cat  = np.load(os.path.join(MODELS_DIR, "y_cat_test.npy"))
y_bio  = np.load(os.path.join(MODELS_DIR, "y_bio_test.npy"))
y_haz  = np.load(os.path.join(MODELS_DIR, "y_haz_test.npy"))

le_sp  = joblib.load(os.path.join(MODELS_DIR, "le_species.pkl"))
le_cat = joblib.load(os.path.join(MODELS_DIR, "le_category.pkl"))

cnn     = tf.keras.models.load_model(os.path.join(MODELS_DIR, "species_cnn_model.h5"))
rf_cat  = joblib.load(os.path.join(MODELS_DIR, "category_model.pkl"))
svm_bio = joblib.load(os.path.join(MODELS_DIR, "biotic_model.pkl"))
gb_haz  = joblib.load(os.path.join(MODELS_DIR, "hazard_model.pkl"))
print("✅ All loaded\n")

# ── GET PREDICTIONS ───────────────────────────────────────────
print("Running predictions...")
cnn_probs  = cnn.predict(X_mel, verbose=0)
cnn_preds  = np.argmax(cnn_probs, axis=1)
cat_preds  = rf_cat.predict(X_mfcc)
cat_probs  = rf_cat.predict_proba(X_mfcc)
bio_preds  = svm_bio.predict(X_mfcc)
bio_probs  = svm_bio.predict_proba(X_mfcc)
haz_preds  = gb_haz.predict(X_mfcc)
haz_probs  = gb_haz.predict_proba(X_mfcc)

# ── HELPER FUNCTIONS ──────────────────────────────────────────
def save_confusion_matrix(y_true, y_pred, labels, title, filename, figsize=None):
    n = len(labels)
    if figsize is None:
        figsize = (max(10, n * 0.55), max(8, n * 0.5))
    fig, ax = plt.subplots(figsize=figsize)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=True, cmap='Blues')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=16)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {filename}")

def save_roc_multiclass(y_true, y_score, classes, title, filename):
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, cls in enumerate(classes):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        color = PALETTE[i % len(PALETTE)]
        ax.plot(fpr, tpr, color=color, lw=1.8,
                label=f"{cls} (AUC={roc_auc:.2f})")
    ax.plot([0,1],[0,1],'k--', lw=1, label='Random (AUC=0.50)')
    ax.set_xlim([0,1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ncol = 2 if len(classes) > 12 else 1
    ax.legend(loc='lower right', fontsize=7, ncol=ncol,
              framealpha=0.9, edgecolor='#DDE3EC')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {filename}")

def save_roc_binary(y_true, y_score_pos, pos_label_name, neg_label_name, title, filename):
    fpr, tpr, _ = roc_curve(y_true, y_score_pos)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=C_ACCENT, lw=2.5,
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.fill_between(fpr, tpr, alpha=0.08, color=C_ACCENT)
    ax.plot([0,1],[0,1],'k--', lw=1, label='Random (AUC=0.50)')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {filename}")

def save_top_class_accuracy(y_true, y_pred, classes, title, filename, topn=15):
    """Bar chart of per-class accuracy — useful when classes are too many for CM."""
    per_class_acc = []
    for i, cls in enumerate(classes):
        mask = y_true == i
        if mask.sum() == 0:
            per_class_acc.append(0)
            continue
        per_class_acc.append(accuracy_score(y_true[mask], y_pred[mask]))

    # sort by accuracy
    sorted_idx = np.argsort(per_class_acc)
    top_idx    = sorted_idx[-topn:]
    bot_idx    = sorted_idx[:min(topn, len(sorted_idx))]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, idx_set, ttl in zip(axes,
                                 [top_idx, bot_idx],
                                 [f'Top {topn} classes by accuracy',
                                  f'Bottom {topn} classes by accuracy']):
        accs   = [per_class_acc[i] * 100 for i in idx_set]
        labels = [classes[i] for i in idx_set]
        colors = [C_SUCCESS if a >= 70 else C_WARN if a >= 40 else C_DANGER
                  for a in accs]
        bars = ax.barh(labels, accs, color=colors, height=0.6, edgecolor='white')
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{acc:.1f}%', va='center', fontsize=8)
        ax.set_xlim(0, 115)
        ax.set_xlabel('Accuracy (%)', fontsize=10)
        ax.set_title(ttl, fontsize=11, fontweight='bold')
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {filename}")

def save_summary_dashboard(results, filename):
    """Single overview page with all 4 model accuracies."""
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle('DeepSense v2 — Model Performance Summary',
                 fontsize=15, fontweight='bold', y=1.02)
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.4)

    for i, (name, acc, color) in enumerate(results):
        ax = fig.add_subplot(gs[i])
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), color='#DDE3EC', lw=6)
        end_angle = np.pi/2 - 2*np.pi * acc
        theta_fill = np.linspace(np.pi/2, end_angle, 100)
        ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=color, lw=6,
                solid_capstyle='round')
        ax.text(0, 0,    f'{acc*100:.1f}%', ha='center', va='center',
                fontsize=16, fontweight='bold', color=color)
        ax.text(0, -1.4, name, ha='center', va='center',
                fontsize=9, color='#3a3a3a', wrap=True)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.7, 1.6)
        ax.axis('off')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {filename}")

# ═══════════════════════════════════════════════════════════════
# 1. SPECIES — CNN
# ═══════════════════════════════════════════════════════════════
print("📊 [1/4] Species CNN ...")
sp_acc = accuracy_score(y_sp, cnn_preds)
print(f"     Accuracy: {sp_acc*100:.2f}%")
print(classification_report(y_sp, cnn_preds,
      target_names=le_sp.classes_, zero_division=0))

# Confusion matrix (full — all 37 classes)
save_confusion_matrix(y_sp, cnn_preds, le_sp.classes_,
    "Species CNN — Confusion Matrix (37 classes)",
    "01_species_confusion_matrix.png",
    figsize=(22, 20))

# Per-class accuracy bars (easier to read than 37×37 CM)
save_top_class_accuracy(y_sp, cnn_preds, list(le_sp.classes_),
    "Species CNN — Per-Class Accuracy",
    "02_species_per_class_accuracy.png", topn=15)

# ROC curve
save_roc_multiclass(y_sp, cnn_probs, list(le_sp.classes_),
    "Species CNN — ROC Curves (One-vs-Rest, 37 classes)",
    "03_species_roc_curve.png")

# ═══════════════════════════════════════════════════════════════
# 2. CATEGORY — Random Forest
# ═══════════════════════════════════════════════════════════════
print("\n📊 [2/4] Category Random Forest ...")
cat_acc = accuracy_score(y_cat, cat_preds)
print(f"     Accuracy: {cat_acc*100:.2f}%")
print(classification_report(y_cat, cat_preds,
      target_names=le_cat.classes_, zero_division=0))

save_confusion_matrix(y_cat, cat_preds, le_cat.classes_,
    "Category RF — Confusion Matrix",
    "04_category_confusion_matrix.png", figsize=(9, 7))

save_roc_multiclass(y_cat, cat_probs, list(le_cat.classes_),
    "Category RF — ROC Curves",
    "05_category_roc_curve.png")

# ═══════════════════════════════════════════════════════════════
# 3. BIOTIC — SVM
# ═══════════════════════════════════════════════════════════════
print("\n📊 [3/4] Biotic SVM ...")
bio_acc = accuracy_score(y_bio, bio_preds)
print(f"     Accuracy: {bio_acc*100:.2f}%")
print(classification_report(y_bio, bio_preds,
      target_names=['Abiotic','Biotic'], zero_division=0))

save_confusion_matrix(y_bio, bio_preds, ['Abiotic','Biotic'],
    "Biotic/Abiotic SVM — Confusion Matrix",
    "06_biotic_confusion_matrix.png", figsize=(6, 5))

save_roc_binary(y_bio, bio_probs[:, 1], 'Biotic', 'Abiotic',
    "Biotic/Abiotic SVM — ROC Curve",
    "07_biotic_roc_curve.png")

# ═══════════════════════════════════════════════════════════════
# 4. HAZARD — Gradient Boosting
# ═══════════════════════════════════════════════════════════════
print("\n📊 [4/4] Hazard Gradient Boosting ...")
haz_acc = accuracy_score(y_haz, haz_preds)
print(f"     Accuracy: {haz_acc*100:.2f}%")
print(classification_report(y_haz, haz_preds,
      target_names=['Safe','Hazardous'], zero_division=0))

save_confusion_matrix(y_haz, haz_preds, ['Safe','Hazardous'],
    "Hazard Detection GB — Confusion Matrix",
    "08_hazard_confusion_matrix.png", figsize=(6, 5))

save_roc_binary(y_haz, haz_probs[:, 1], 'Hazardous', 'Safe',
    "Hazard Detection GB — ROC Curve",
    "09_hazard_roc_curve.png")

# ═══════════════════════════════════════════════════════════════
# 5. SUMMARY DASHBOARD
# ═══════════════════════════════════════════════════════════════
print("\n📊 Summary dashboard ...")
save_summary_dashboard([
    ("Species\n(CNN)",          sp_acc,  C_ACCENT),
    ("Category\n(Random Forest)", cat_acc, C_SUCCESS),
    ("Biotic/Abiotic\n(SVM)",   bio_acc, C_WARN),
    ("Hazard\n(Grad. Boost)",   haz_acc, C_DANGER),
], "00_summary_dashboard.png")

# ── FINAL REPORT ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)
print(f"\n  {'Model':<30} {'Accuracy':>10}")
print(f"  {'─'*42}")
print(f"  {'CNN  — Species (37 cls)':<30} {sp_acc*100:>9.2f}%")
print(f"  {'RF   — Category (4 cls)':<30} {cat_acc*100:>9.2f}%")
print(f"  {'SVM  — Biotic/Abiotic':<30} {bio_acc*100:>9.2f}%")
print(f"  {'GB   — Hazard Detection':<30} {haz_acc*100:>9.2f}%")
print(f"\n  📂 All plots saved to:\n     {OUTPUT_DIR}\n")
print("  Files generated:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"    📄 {f}")
print("\n✅ Stage 4 complete! Run stage5_predict.py next.")
