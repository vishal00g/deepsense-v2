# ─────────────────────────────────────────────────────────────
# STAGE 1 — Dataset Audit
# Run this first. Paste the full output back to Claude.
# ─────────────────────────────────────────────────────────────

import os
import wave
import contextlib

# ── CHANGE THIS to your dataset root folder ──────────────────
DATASET_ROOT = r"C:\vishal files\live in lab\python programs\prototype\new project\larger dataset"
# ─────────────────────────────────────────────────────────────

AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg'}

print("=" * 60)
print("DEEPSENSE v2 — DATASET AUDIT")
print("=" * 60)

total_files   = 0
total_classes = 0
short_files   = []   # under 1 second
corrupt_files = []   # unreadable
class_counts  = {}   # label → count
category_map  = {}   # top-level folder → list of leaf classes
sample_rates  = {}   # sr → count

for root, dirs, files in os.walk(DATASET_ROOT):
    audio = [f for f in files if os.path.splitext(f)[1].lower() in AUDIO_EXTS]
    if not audio:
        continue

    # build label = immediate parent folder name
    rel   = os.path.relpath(root, DATASET_ROOT)
    parts = rel.replace("\\", "/").split("/")

    leaf_class = parts[-1]          # e.g. "Atlantic Spotted Dolphin"
    category   = parts[0]           # e.g. "Marine Animals"

    if category not in category_map:
        category_map[category] = []
    if leaf_class not in category_map[category]:
        category_map[category].append(leaf_class)
        total_classes += 1

    for fname in audio:
        fpath = os.path.join(root, fname)
        total_files += 1
        class_counts[leaf_class] = class_counts.get(leaf_class, 0) + 1

        # check duration & sample rate for WAV files only
        if fname.lower().endswith('.wav'):
            try:
                with contextlib.closing(wave.open(fpath, 'r')) as wf:
                    frames = wf.getnframes()
                    sr     = wf.getframerate()
                    dur    = frames / float(sr)
                    sample_rates[sr] = sample_rates.get(sr, 0) + 1
                    if dur < 1.0:
                        short_files.append((fpath, round(dur, 2)))
            except Exception as e:
                corrupt_files.append((fpath, str(e)))

# ── PRINT RESULTS ────────────────────────────────────────────

print(f"\n📁 DATASET ROOT : {DATASET_ROOT}")
print(f"🎵 Total audio files  : {total_files}")
print(f"🏷  Total leaf classes : {total_classes}")
print(f"📂 Top-level categories: {len(category_map)}")

print("\n─── Category breakdown ───────────────────────────────")
for cat, classes in sorted(category_map.items()):
    n_files = sum(class_counts.get(c, 0) for c in classes)
    print(f"\n  [{cat}]  ({len(classes)} classes, {n_files} files)")
    for cls in sorted(classes):
        print(f"    {cls:<45} {class_counts.get(cls, 0):>4} files")

print("\n─── Sample rates found ───────────────────────────────")
for sr, count in sorted(sample_rates.items()):
    print(f"  {sr:>7} Hz : {count} files")

print(f"\n─── Short clips (< 1 sec) : {len(short_files)} ──────────────")
for path, dur in short_files[:10]:
    print(f"  {dur}s  {os.path.relpath(path, DATASET_ROOT)}")
if len(short_files) > 10:
    print(f"  ... and {len(short_files)-10} more")

print(f"\n─── Corrupt / unreadable  : {len(corrupt_files)} ──────────────")
for path, err in corrupt_files[:10]:
    print(f"  {os.path.relpath(path, DATASET_ROOT)} → {err}")
if len(corrupt_files) > 10:
    print(f"  ... and {len(corrupt_files)-10} more")

print("\n─── Class file counts (sorted) ───────────────────────")
for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
    bar = "█" * min(cnt, 40)
    print(f"  {cls:<45} {cnt:>4}  {bar}")

print("\n" + "=" * 60)
print("✅ Audit complete. Paste this output back to Claude.")
print("=" * 60)
