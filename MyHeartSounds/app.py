from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
import librosa
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for servers
import matplotlib.pyplot as plt
import uuid
import time

app = Flask(__name__)

# -------------------------------
# Basic config
# -------------------------------
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20 MB

ALLOWED_EXTS = {'.wav', '.flac', '.ogg', '.mp3'}

def allowed_file(filename):
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTS

# -------------------------------
# Feature extraction (full file)
# -------------------------------
def extract_features(file_path):
    # Load full audio, mono, fixed SR
    y, sr = librosa.load(file_path, sr=22050, mono=True)

    # Trim leading/trailing silence
    y, _ = librosa.effects.trim(y, top_db=25)
    if y.size == 0:
        # Fallback: reload without trim if overly aggressive
        y, sr = librosa.load(file_path, sr=22050, mono=True)

    # Power spectrum
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    # Bands (Hz)
    low_mask  = (freqs >= 20) & (freqs < 150)    # S1/S2 band
    mid_mask  = (freqs >= 150) & (freqs < 300)   # murmur start
    high_mask = (freqs >= 300) & (freqs < 600)   # stronger murmurs

    # Energies
    E_low  = S[low_mask, :].mean() if np.any(low_mask) else 1e-12
    E_mid  = S[mid_mask, :].mean() if np.any(mid_mask) else 0.0
    E_high = S[high_mask, :].mean() if np.any(high_mask) else 0.0
    E_hf   = (E_mid + E_high) / 2.0 + 1e-12
    E_total = S.mean() + 1e-12

    # Ratios
    hf_ratio      = E_hf / (E_low + 1e-12)    # murmur vs fundamental
    hf_total_frac = E_hf / E_total            # HF share of total

    # Zero-crossing rate (murmur raises ZCR)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=512).mean()

    # Spectral entropy (normalized 0..1; noisier → higher)
    P = S / (S.sum(axis=0, keepdims=True) + 1e-12)
    spec_entropy = (-(P * np.log(P + 1e-12)).sum(axis=0) / np.log(P.shape[0])).mean()

    # Envelope irregularity (RMS variance across frames)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    env_std = float(np.std(rms / (rms.max() + 1e-12))) if rms.size else 0.0

    return {
        "hf_ratio": float(hf_ratio),
        "hf_total_frac": float(hf_total_frac),
        "zcr": float(zcr),
        "spec_entropy": float(spec_entropy),
        "env_std": env_std,
    }

# -------------------------------
# Heuristic classifier tuned for PhysioNet
# -------------------------------
def simulate_prediction(feat):
    hf_ratio      = feat["hf_ratio"]
    hf_total_frac = feat["hf_total_frac"]
    zcr           = feat["zcr"]
    spec_entropy  = feat["spec_entropy"]
    env_std       = feat["env_std"]

    # Primary murmur cues: elevated HF energy
    murmur_strong = (hf_ratio > 0.45) or (hf_total_frac > 0.38)
    murmur_weak   = (0.28 < hf_ratio <= 0.45) or (0.28 < hf_total_frac <= 0.38)

    # Supportive cues: noisy and cycle-flatter envelopes
    noisy = (zcr > 0.035) or (spec_entropy > 0.72)
    irregular = env_std < 0.18

    if murmur_strong or (murmur_weak and (noisy or irregular)):
        return "Abnormal"
    else:
        return "Normal"

# -------------------------------
# Routes
# -------------------------------
@app.route('/')
def index():
    return render_template('index.html', result=None, waveform=None, wf_ts=None, audio_src=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', result="No file uploaded.", waveform=None, wf_ts=None, audio_src=None)

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', result="No file selected.", waveform=None, wf_ts=None, audio_src=None)

    if not allowed_file(file.filename):
        return render_template('index.html', result="Unsupported file type. Use WAV/FLAC/OGG/MP3.", waveform=None, wf_ts=None, audio_src=None)

    # Safe, unique name
    safe_name = secure_filename(file.filename)
    stored_name = f"{uuid.uuid4().hex}_{safe_name}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], stored_name)
    file.save(filepath)

    try:
        # Features + prediction
        features = extract_features(filepath)
        result = simulate_prediction(features)

        # Waveform plotting (raw + RMS)
        y, sr = librosa.load(filepath, sr=22050)
        hop_length, frame_length = 512, 1024
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
        times = librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=hop_length)

        unique_png = f"waveform_{uuid.uuid4().hex}.png"
        waveform_file = os.path.join(app.config['UPLOAD_FOLDER'], unique_png)

        plt.figure(figsize=(10, 3), dpi=120)
        decim = max(1, len(y) // 30000)
        x_wave = np.arange(0, len(y), decim) / sr
        plt.plot(x_wave, y[::decim], alpha=0.3, linewidth=0.6)  # raw
        if rms.max() > 0:
            plt.plot(times, rms / rms.max(), linewidth=1.2)      # envelope
        else:
            plt.plot(times, rms, linewidth=1.2)
        plt.title('Waveform (raw + RMS envelope)')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        plt.savefig(waveform_file, bbox_inches='tight')
        plt.close()

        waveform_relpath = unique_png
        timestamp = int(time.time())
        audio_src = stored_name

        # Optional: print features to console for quick threshold tuning
        print("Features:", features)

    except Exception as e:
        result = f"Error processing file: {e}"
        waveform_relpath, timestamp, audio_src = None, None, None

    return render_template('index.html', result=result, waveform=waveform_relpath, wf_ts=timestamp, audio_src=audio_src)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    # For production, use a proper WSGI server and set debug=False.
    app.run(debug=True)
