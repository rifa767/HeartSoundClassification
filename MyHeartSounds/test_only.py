#!/usr/bin/env python3
"""
test_only.py

Loads an existing trained model and scaler, extracts features from an external
folder-structured dataset (normal/abnormal), runs bulk prediction, prints and
saves metrics, classification report, and confusion matrix image.

Usage:
    python test_only.py --model_path artifacts/model.pkl --scaler_path artifacts/scaler.pkl \
        --test_data_dir "F:/Project/NewHeartSounds" --out_dir test_results

Notes:
- Must use the same feature extraction logic as used during training.
- The test_data_dir should contain subfolders 'normal' and 'abnormal' or files
  with accompanying .txt labels.
"""
import os
import argparse
from glob import glob
from pathlib import Path
import json

import numpy as np
import joblib
import matplotlib.pyplot as plt
import librosa
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def extract_features_file(file_path, sr=22050):
    y, sr = librosa.load(file_path, sr=sr, mono=True)
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    if y_trim.size > 0:
        y = y_trim

    feats = []
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats.extend(np.mean(mfcc, axis=1).tolist())
    feats.extend(np.std(mfcc, axis=1).tolist())

    sp_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    sp_bw   = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    sp_roll = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats.append(np.mean(sp_cent)); feats.append(np.std(sp_cent))
    feats.append(np.mean(sp_bw));   feats.append(np.std(sp_bw))
    feats.append(np.mean(sp_roll)); feats.append(np.std(sp_roll))

    rms = librosa.feature.rms(y=y)
    feats.append(np.mean(rms)); feats.append(np.std(rms))

    zcr = librosa.feature.zero_crossing_rate(y)
    feats.append(np.mean(zcr)); feats.append(np.std(zcr))

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_mask  = (freqs >= 20) & (freqs < 150)
    mid_mask  = (freqs >= 150) & (freqs < 300)
    high_mask = (freqs >= 300) & (freqs < 600)
    E_low  = S[low_mask, :].mean() if np.any(low_mask) else 0.0
    E_mid  = S[mid_mask, :].mean() if np.any(mid_mask) else 0.0
    E_high = S[high_mask, :].mean() if np.any(high_mask) else 0.0
    feats.append(float(E_low)); feats.append(float(E_mid)); feats.append(float(E_high))
    feats.append(float((E_mid + E_high) / (E_low + 1e-12)))
    feats.append(float((E_mid + E_high) / (S.mean() + 1e-12)))

    P = S / (S.sum(axis=0, keepdims=True) + 1e-12)
    spec_entropy = (-(P * np.log(P + 1e-12)).sum(axis=0) / np.log(max(2, P.shape[0]))).mean()
    feats.append(float(spec_entropy))

    return np.array(feats, dtype=np.float32)


def gather_dataset(data_dir):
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
        if parent == 'abnormal':
            label = 1
        elif parent == 'normal':
            label = 0
        else:
            if 'abnormal' in parent:
                label = 1
            elif 'normal' in parent:
                label = 0
            else:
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
            feats = extract_features_file(p)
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


def plot_and_save_cm(cm, labels, out_path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>thresh else 'black')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main(args):
    model_path = args.model_path
    scaler_path = args.scaler_path
    test_data_dir = args.test_data_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print("Loading model and scaler...")
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("Gathering external test dataset...")
    X_ext, y_ext, paths = gather_dataset(test_data_dir)
    if X_ext.size == 0:
        raise SystemExit("No labeled audio found in external test folder.")

    print("Extracted features for external dataset:", X_ext.shape)
    X_ext_s = scaler.transform(X_ext)
    preds_ext = clf.predict(X_ext_s)

    acc_ext = accuracy_score(y_ext, preds_ext)
    report_ext = classification_report(y_ext, preds_ext, target_names=['normal','abnormal'])
    cm_ext = confusion_matrix(y_ext, preds_ext)

    print(f"External Test Accuracy: {acc_ext:.4f}")
    print(report_ext)
    print("Confusion matrix:\n", cm_ext)

    # save results
    with open(os.path.join(out_dir, 'classification_report_external.txt'), 'w') as f:
        f.write(report_ext)
    with open(os.path.join(out_dir, 'metrics_external.json'), 'w') as f:
        json.dump({'accuracy': float(acc_ext)}, f, indent=2)
    plot_and_save_cm(cm_ext, ['normal','abnormal'], os.path.join(out_dir, 'confusion_matrix_external.png'))

    # save per-file predictions
    preds_info = []
    for p, y_true, y_pred in zip(paths, y_ext.tolist(), preds_ext.tolist()):
        preds_info.append({'path': p, 'true': int(y_true), 'pred': int(y_pred)})
    with open(os.path.join(out_dir, 'predictions_external.json'), 'w') as f:
        json.dump(preds_info, f, indent=2)

    print("Saved external test reports to", out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test-only script: evaluate saved model on external dataset')
    parser.add_argument('--model_path', required=True, help='Path to saved model.pkl')
    parser.add_argument('--scaler_path', required=True, help='Path to saved scaler.pkl')
    parser.add_argument('--test_data_dir', required=True, help='Path to external test dataset')
    parser.add_argument('--out_dir', default='test_results', help='Directory to save external test reports')
    args = parser.parse_args()
    main(args)
