#!/usr/bin/env python3
"""
train_model.py

Usage:
    python train_model.py --data_dir /path/to/data --out_dir artifacts --model rf --duration 5 --test_size 0

Notes:
 - Infers labels from parent folder names 'normal' or 'abnormal' (robust exact-match first).
 - Extracts audio features, trains RF (default) or logistic regression.
 - Safe reporting when test set contains only one class.
 - Saves model.pkl and scaler.pkl to out_dir.
 - Supports --test_size 0 to train on all available samples (skip internal test split).
 - Supports --duration <seconds> to limit how much audio is loaded per file.
"""
import os
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import joblib
from tqdm import tqdm

import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -------------------------
# Feature extraction util
# -------------------------
def extract_features_file(file_path, sr=22050, duration=None):
    # duration: float | None (seconds). None => load full file
    y, sr = librosa.load(file_path, sr=sr, mono=True, duration=duration)
    # Trim silence
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    if y_trim.size > 0:
        y = y_trim
    if y.size == 0:
        return None

    feats = []

    # 1) MFCC mean & std (13)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats.extend(np.mean(mfcc, axis=1).tolist())
    feats.extend(np.std(mfcc, axis=1).tolist())

    # 2) Spectral centroid, bandwidth, rolloff (mean & std)
    sp_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    sp_bw   = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    sp_roll = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats.append(np.mean(sp_cent)); feats.append(np.std(sp_cent))
    feats.append(np.mean(sp_bw));   feats.append(np.std(sp_bw))
    feats.append(np.mean(sp_roll)); feats.append(np.std(sp_roll))

    # 3) RMS energy (mean & std)
    rms = librosa.feature.rms(y=y)
    feats.append(np.mean(rms)); feats.append(np.std(rms))

    # 4) Zero crossing rate (mean & std)
    zcr = librosa.feature.zero_crossing_rate(y)
    feats.append(np.mean(zcr)); feats.append(np.std(zcr))

    # 5) Band-energy ratios: low 20-150Hz vs 150-600Hz
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_mask  = (freqs >= 20) & (freqs < 150)
    mid_mask  = (freqs >= 150) & (freqs < 300)
    high_mask = (freqs >= 300) & (freqs < 600)
    E_low  = S[low_mask, :].mean() if np.any(low_mask) else 0.0
    E_mid  = S[mid_mask, :].mean() if np.any(mid_mask) else 0.0
    E_high = S[high_mask, :].mean() if np.any(high_mask) else 0.0
    feats.append(float(E_low)); feats.append(float(E_mid)); feats.append(float(E_high))
    feats.append(float((E_mid + E_high) / (E_low + 1e-12)))     # hf_ratio
    feats.append(float((E_mid + E_high) / (S.mean() + 1e-12)))  # hf_total_frac

    # 6) Spectral entropy (normalized 0..1)
    P = S / (S.sum(axis=0, keepdims=True) + 1e-12)
    spec_entropy = (-(P * np.log(P + 1e-12)).sum(axis=0) / np.log(max(2, P.shape[0]))).mean()
    feats.append(float(spec_entropy))

    return np.array(feats, dtype=np.float32)

# -------------------------
# Dataset gathering (robust label inference)
# -------------------------
def gather_dataset(data_dir, duration=None):
    data_dir = str(data_dir)
    exts = ('wav','WAV','flac','FLAC','ogg','OGG','mp3','MP3')
    wav_files = []
    for ext in exts:
        wav_files.extend(glob(os.path.join(data_dir, '**', f'*.{ext}'), recursive=True))
    wav_files = sorted(set(wav_files))

    X_list, y_list, paths = [], [], []
    for p in tqdm(wav_files, desc="Gathering files"):
        parent = Path(p).parent.name.strip().lower()
        label = None

        # Robust: check exact matches first. This avoids "normal" substring matching "abnormal".
        if parent == 'abnormal':
            label = 1
        elif parent == 'normal':
            label = 0
        else:
            # fallback: keyword check (prefer abnormal)
            if 'abnormal' in parent:
                label = 1
            elif 'normal' in parent:
                label = 0
            else:
                # fallback: read .txt next to audio
                txt = Path(p).with_suffix('.txt')
                if txt.exists():
                    txtcont = txt.read_text().strip().lower()
                    if 'abnormal' in txtcont:
                        label = 1
                    elif 'normal' in txtcont:
                        label = 0

        if label is None:
            continue

        try:
            feats = extract_features_file(p, duration=duration)
            if feats is not None:
                X_list.append(feats)
                y_list.append(label)
                paths.append(p)
        except Exception as e:
            print(f"Warning: failed feature extraction for {p}: {e}")

    if len(X_list) == 0:
        return np.empty((0,0)), np.array([], dtype=int), []

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)
    return X, y, paths

# -------------------------
# Main
# -------------------------
def main(args):
    data_dir = args.data_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print("Scanning dataset...")
    X, y, paths = gather_dataset(data_dir, duration=args.duration)
    if X.size == 0:
        raise SystemExit("No labeled audio found. Ensure your data_dir contains 'normal' and 'abnormal' subfolders or .txt labels.")

    print("Dataset loaded:", X.shape, "labels distribution:", np.bincount(y))

    # train-test split (allow args.test_size == 0 to skip splitting)
    if args.test_size == 0:
        X_train, y_train = X, y
        X_test, y_test = None, None
    else:
        stratify = y if len(np.unique(y)) > 1 and len(y) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=stratify
        )

    # scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test) if X_test is not None else None

    # model selection
    if args.model == 'rf':
        clf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed, n_jobs=-1)
    else:
        clf = LogisticRegression(max_iter=2000, random_state=args.seed,
                                 class_weight='balanced' if args.model == 'lr_balanced' else None)

    print("Training model:", args.model)
    clf.fit(X_train_s, y_train)

    # --- SAFE evaluation & reporting ---
    if X_test_s is None:
        print("No internal test set provided (--test_size=0). Skipping evaluation.\n"
              "Model trained on all available labeled samples. Use an external dataset for testing.")
    else:
        preds = clf.predict(X_test_s)
        acc = accuracy_score(y_test, preds)
        unique_labels = np.unique(y_test)
        if len(unique_labels) < 2:
            print("Warning: only one class present in test set:", unique_labels)
            print("Skipping classification_report (need >=2 classes).")
            print(f"Test accuracy: {acc:.4f} (single-class test set)")
        else:
            print(f"Test accuracy: {acc:.4f}")
            print("Classification report:\n", classification_report(y_test, preds, target_names=['normal','abnormal']))
            print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    # --- end safe reporting ---

    # save artifacts
    model_path = os.path.join(out_dir, 'model.pkl')
    scaler_path = os.path.join(out_dir, 'scaler.pkl')
    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)
    print("Saved model ->", model_path)
    print("Saved scaler ->", scaler_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train heart sound classifier (folder-based labels).")
    parser.add_argument('--data_dir', required=True, help='Path to dataset root containing normal/abnormal folders (recursive)')
    parser.add_argument('--out_dir', default='artifacts', help='Directory to save model and scaler')
    parser.add_argument('--model', choices=['rf','lr','lr_balanced'], default='rf',
                        help='rf=random forest, lr=logistic regression, lr_balanced=logreg with class_weight=balanced')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='If 0, train on all samples and skip internal test split')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Seconds of audio to load per file (use 5 for your case)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_estimators', type=int, default=200, help='n_estimators for RandomForest')
    args = parser.parse_args()
    main(args)
