"""
============================================================
STEP 8: voice_emotion.py
Voice emotion recognition — Multi-dataset + Rich Features
============================================================

Supports 4 datasets combined for maximum accuracy:
  1. RAVDESS → audio_speech_actors_01-24/
  2. CREMA-D → crema/  or  crema/AudioWAV/
  3. TESS    → tess/   (folders like OAF_angry, YAF_happy)
  4. SAVEE   → savee/  (optional)

Run training:   python step8_voice_emotion.py --train
Run prediction: python step8_voice_emotion.py
"""

import numpy as np
import librosa
import sounddevice as sd
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter


# ─── CONFIG ──────────────────────────────────────────────
SAMPLE_RATE = 22050
DURATION    = 3
N_MFCC      = 40
VOICE_MODEL = "models/voice_emotion_model.pkl"

# ── Auto-detect CREMA subfolder (AudioWAV or direct) ─────
def find_crema_dir():
    for path in ["crema/AudioWAV", "crema"]:
        if os.path.exists(path):
            files = [f for f in os.listdir(path) if f.endswith(".wav")]
            if files:
                return path
    return "crema"

# ── Auto-detect TESS subfolder ───────────────────────────
def find_tess_dir():
    for path in ["tess/TESS Toronto emotional speech set data", "tess"]:
        if os.path.exists(path):
            return path
    return "tess"

RAVDESS_DIR = "audio_speech_actors_01-24"
CREMA_DIR   = find_crema_dir()
TESS_DIR    = find_tess_dir()
SAVEE_DIR   = "savee"

UNIFIED_EMOTIONS = ['Angry', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

RAVDESS_MAP = {
    "01": "Neutral", "02": "Neutral", "03": "Happy",
    "04": "Sad",     "05": "Angry",   "06": "Fear",
    "07": "Angry",   "08": "Surprise"
}
CREMA_MAP = {
    "ANG": "Angry", "DIS": "Angry", "FEA": "Fear",
    "HAP": "Happy", "NEU": "Neutral","SAD": "Sad"
}
TESS_MAP = {
    "angry"  : "Angry",   "disgust": "Angry",
    "fear"   : "Fear",    "happy"  : "Happy",
    "neutral": "Neutral", "ps"     : "Surprise",
    "sad"    : "Sad"
}
SAVEE_MAP = {
    "a" : "Angry",  "d" : "Angry",   "f" : "Fear",
    "h" : "Happy",  "n" : "Neutral", "sa": "Sad",
    "su": "Surprise"
}


# ──────────────────────────────────────────────────────────
# PART A: RICH FEATURE EXTRACTION (194 features)
# ──────────────────────────────────────────────────────────

def extract_features(file_path=None, audio=None, sr=SAMPLE_RATE):
    """
    Extract 194 rich audio features:
    1. MFCC mean+std          → 80  (tonal quality)
    2. MFCC Delta mean+std    → 80  (how tone changes)
    3. Pitch F0 mean+std      → 2   (high/low voice — fixes loud=happy bug)
    4. RMS Energy mean+std    → 2   (loudness)
    5. Spectral Centroid       → 2   (brightness)
    6. Spectral Rolloff        → 2   (energy distribution)
    7. Zero Crossing Rate      → 2   (voiced vs unvoiced)
    8. Chroma mean+std         → 24  (harmonic content)
    """
    if file_path:
        audio, sr = librosa.load(file_path, sr=sr, duration=3.0)
    if audio is None:
        raise ValueError("Provide file_path or audio array")

    # Fix to exactly 3 seconds
    target_len = sr * 3
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    feats = []

    # 1. MFCC mean+std → 80
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    feats.extend(mfcc.mean(axis=1))
    feats.extend(mfcc.std(axis=1))

    # 2. MFCC Delta mean+std → 80
    delta = librosa.feature.delta(mfcc)
    feats.extend(delta.mean(axis=1))
    feats.extend(delta.std(axis=1))

    # 3. Pitch F0 → 2 (KEY FIX: separates loud-angry vs loud-happy)
    pitches, mags = librosa.piptrack(y=audio, sr=sr)
    pvals = pitches[mags > np.median(mags)]
    feats.append(float(np.mean(pvals)) if len(pvals) > 0 else 0.0)
    feats.append(float(np.std(pvals))  if len(pvals) > 0 else 0.0)

    # 4. RMS Energy → 2
    rms = librosa.feature.rms(y=audio)
    feats.extend([float(rms.mean()), float(rms.std())])

    # 5. Spectral Centroid → 2
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr)
    feats.extend([float(cent.mean()), float(cent.std())])

    # 6. Spectral Rolloff → 2
    roll = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    feats.extend([float(roll.mean()), float(roll.std())])

    # 7. Zero Crossing Rate → 2
    zcr = librosa.feature.zero_crossing_rate(audio)
    feats.extend([float(zcr.mean()), float(zcr.std())])

    # 8. Chroma → 24
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    feats.extend(chroma.mean(axis=1))
    feats.extend(chroma.std(axis=1))

    return np.array(feats, dtype=np.float32)


# ──────────────────────────────────────────────────────────
# PART B: MULTI-DATASET LOADERS
# ──────────────────────────────────────────────────────────

def load_ravdess():
    X, y = [], []
    if not os.path.exists(RAVDESS_DIR):
        print(f"  [SKIP] RAVDESS not found: {RAVDESS_DIR}")
        return X, y
    print(f"  Loading RAVDESS from: {RAVDESS_DIR}")
    for actor in sorted(os.listdir(RAVDESS_DIR)):
        apath = os.path.join(RAVDESS_DIR, actor)
        if not os.path.isdir(apath):
            continue
        for fname in os.listdir(apath):
            if not fname.endswith(".wav"):
                continue
            try:
                parts = fname.split("-")
                label = RAVDESS_MAP.get(parts[2])
                if label and label in UNIFIED_EMOTIONS:
                    X.append(extract_features(os.path.join(apath, fname)))
                    y.append(label)
            except Exception:
                continue
    print(f"  → RAVDESS: {len(X)} samples")
    return X, y


def load_crema():
    X, y = [], []
    # Auto-detect correct subfolder
    crema_path = find_crema_dir()
    if not os.path.exists(crema_path):
        print(f"  [SKIP] CREMA-D not found: {crema_path}")
        return X, y
    print(f"  Loading CREMA-D from: {crema_path}")
    for fname in os.listdir(crema_path):
        if not fname.endswith(".wav"):
            continue
        try:
            # Format: 1001_DFA_ANG_XX.wav
            parts = fname.split("_")
            label = CREMA_MAP.get(parts[2])
            if label and label in UNIFIED_EMOTIONS:
                X.append(extract_features(os.path.join(crema_path, fname)))
                y.append(label)
        except Exception:
            continue
    print(f"  → CREMA-D: {len(X)} samples")
    return X, y


def load_tess():
    X, y = [], []
    # Auto-detect correct subfolder
    tess_path = find_tess_dir()
    if not os.path.exists(tess_path):
        print(f"  [SKIP] TESS not found: {tess_path}")
        return X, y
    print(f"  Loading TESS from: {tess_path}")
    for folder in os.listdir(tess_path):
        fpath = os.path.join(tess_path, folder)
        if not os.path.isdir(fpath):
            continue
        # Folder name like OAF_angry or YAF_Happy
        emotion_key = folder.split("_")[-1].lower()
        label = TESS_MAP.get(emotion_key)
        if not label or label not in UNIFIED_EMOTIONS:
            continue
        for fname in os.listdir(fpath):
            if not fname.endswith(".wav"):
                continue
            try:
                X.append(extract_features(os.path.join(fpath, fname)))
                y.append(label)
            except Exception:
                continue
    print(f"  → TESS: {len(X)} samples")
    return X, y


def load_savee():
    X, y = [], []
    if not os.path.exists(SAVEE_DIR):
        print(f"  [SKIP] SAVEE not found: {SAVEE_DIR}  (optional, no problem)")
        return X, y
    print(f"  Loading SAVEE from: {SAVEE_DIR}")
    for fname in os.listdir(SAVEE_DIR):
        if not fname.endswith(".wav"):
            continue
        try:
            code  = fname.split("_")[1][:2].lower()
            label = SAVEE_MAP.get(code) or SAVEE_MAP.get(code[0])
            if label and label in UNIFIED_EMOTIONS:
                X.append(extract_features(os.path.join(SAVEE_DIR, fname)))
                y.append(label)
        except Exception:
            continue
    print(f"  → SAVEE: {len(X)} samples")
    return X, y


def load_all_datasets():
    print("\n" + "="*50)
    print("Loading all datasets...")
    print("="*50)

    # Show detected paths
    print(f"\n  RAVDESS : {RAVDESS_DIR}")
    print(f"  CREMA-D : {find_crema_dir()}")
    print(f"  TESS    : {find_tess_dir()}")
    print(f"  SAVEE   : {SAVEE_DIR}")
    print()

    all_X, all_y = [], []
    for loader in [load_ravdess, load_crema, load_tess, load_savee]:
        X, y = loader()
        all_X.extend(X)
        all_y.extend(y)

    if len(all_X) == 0:
        print("\nERROR: No samples loaded! Check your folder paths.")
        exit()

    print(f"\nTotal combined: {len(all_X)} samples")
    dist = Counter(all_y)
    print("\nEmotion distribution:")
    for em, cnt in sorted(dist.items()):
        bar = "█" * (cnt // 50)
        print(f"  {em:<12}: {cnt:>5}  {bar}")

    return np.array(all_X), np.array(all_y)


# ──────────────────────────────────────────────────────────
# PART C: TRAIN ENSEMBLE MODEL
# ──────────────────────────────────────────────────────────

def balance_dataset(X, y):
    """
    Fix class imbalance by equalizing samples per emotion.
    Simply caps all classes to the size of the smallest class * 2.
    This prevents Fear/Angry from dominating predictions.
    """
    from collections import Counter
    counts  = Counter(y)
    print("\nBefore balancing:")
    for em, cnt in sorted(counts.items()):
        print(f"  {em:<12}: {cnt}")

    # Cap each class to median count (not too few, not too many)
    target = int(np.median(list(counts.values())))
    target = max(target, 300)   # minimum 300 per class
    print(f"\nBalancing each class to max {target} samples...")

    X_bal, y_bal = [], []
    for emotion in set(y):
        idx = np.where(y == emotion)[0]
        # If class has more than target → randomly downsample
        if len(idx) > target:
            idx = np.random.choice(idx, target, replace=False)
        X_bal.extend(X[idx])
        y_bal.extend([emotion] * len(idx))

    X_bal = np.array(X_bal)
    y_bal = np.array(y_bal)

    counts2 = Counter(y_bal)
    print("\nAfter balancing:")
    for em, cnt in sorted(counts2.items()):
        bar = "█" * (cnt // 20)
        print(f"  {em:<12}: {cnt}  {bar}")

    return X_bal, y_bal


def train_voice_model():
    X, y = load_all_datasets()

    # ── FIX: Balance classes before training ─────────────
    # This stops Fear/Angry from dominating predictions
    X, y = balance_dataset(X, y)

    le       = LabelEncoder()
    y_enc    = le.fit_transform(y)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2,
        random_state=42, stratify=y_enc
    )

    print("\n" + "="*50)
    print("Training MLP + SVM + RandomForest Ensemble...")
    print("(Takes 5-15 mins depending on dataset size)")
    print("="*50)

    # class_weight='balanced' tells each model to treat all
    # emotions equally regardless of how many samples they have
    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        learning_rate="adaptive",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False
    )

    svm = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        class_weight="balanced",   # ← FIX: treats all emotions equally
        random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        class_weight="balanced",   # ← FIX: treats all emotions equally
        random_state=42,
        n_jobs=-1
    )

    # Soft voting ensemble — combines all 3 predictions
    ensemble = VotingClassifier(
        estimators=[("mlp", mlp), ("svm", svm), ("rf", rf)],
        voting="soft",
        weights=[3, 2, 2]
    )

    ensemble.fit(X_train, y_train)

    # Evaluate
    y_pred = ensemble.predict(X_test)
    print("\n" + "="*50)
    print("VOICE MODEL — TEST SET RESULTS")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    os.makedirs("outputs", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Voice Emotion — Confusion Matrix (Test Set)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("outputs/voice_confusion_matrix.png", dpi=150)
    plt.show()
    print("Saved → outputs/voice_confusion_matrix.png")

    # Save model
    os.makedirs("models", exist_ok=True)
    with open(VOICE_MODEL, "wb") as f:
        pickle.dump({"model": ensemble, "scaler": scaler, "le": le}, f)
    print(f"\nVoice model saved → {VOICE_MODEL}")
    print("Now run:  python step8_voice_emotion.py  (without --train)")


# ──────────────────────────────────────────────────────────
# PART D: REAL-TIME PREDICTION
# ──────────────────────────────────────────────────────────

def load_voice_model():
    with open(VOICE_MODEL, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["scaler"], data["le"]


def record_audio(duration=DURATION, sr=SAMPLE_RATE):
    print(f"\n🎙  Speak now! Recording {duration} seconds...")
    audio = sd.rec(int(duration * sr), samplerate=sr,
                   channels=1, dtype="float32")
    sd.wait()
    print("Done recording!")
    return audio.flatten()


def predict_voice_emotion(audio=None):
    """Predict emotion from mic or provided audio array."""
    clf, scaler, le = load_voice_model()

    if audio is None:
        audio = record_audio()

    feats      = extract_features(audio=audio)
    feats      = scaler.transform([feats])
    probs      = clf.predict_proba(feats)[0]
    pred_idx   = np.argmax(probs)
    emotion    = le.classes_[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"\nVoice Emotion: {emotion} ({confidence:.1f}%)")
    return emotion, confidence, dict(zip(le.classes_, probs))


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--train" in sys.argv:
        train_voice_model()
    elif "--debug" in sys.argv:
        # Show detected paths and sample counts without training
        print("DEBUG: Checking folder structure...")
        print(f"  CREMA path detected : {find_crema_dir()}")
        print(f"  TESS  path detected : {find_tess_dir()}")
        for d in [RAVDESS_DIR, find_crema_dir(), find_tess_dir(), SAVEE_DIR]:
            if os.path.exists(d):
                items = os.listdir(d)
                wavs  = [f for f in items if f.endswith(".wav")]
                dirs  = [f for f in items if os.path.isdir(os.path.join(d, f))]
                print(f"\n  {d}/")
                print(f"    .wav files : {len(wavs)}")
                print(f"    subfolders : {len(dirs)}")
                if dirs:
                    print(f"    first 3    : {dirs[:3]}")
                if wavs:
                    print(f"    first 3    : {wavs[:3]}")
            else:
                print(f"\n  {d}/ → NOT FOUND")
    else:
        emotion, conf, probs = predict_voice_emotion()
        print("\nAll probabilities:")
        for em, p in sorted(probs.items(), key=lambda x: -x[1]):
            bar = "█" * int(p * 40)
            print(f"  {em:<12}: {p*100:5.1f}%  {bar}")
