import os
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

DATASET_PATH = "dataset"
RESULT_PATH = "results"
MODEL_PATH = "models"

# Create folders
os.makedirs(f"{RESULT_PATH}/waveforms", exist_ok=True)
os.makedirs(f"{RESULT_PATH}/spectrograms", exist_ok=True)
os.makedirs(f"{RESULT_PATH}/mfcc_plots", exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# -----------------------------
# Pitch Extraction (Autocorrelation)
# -----------------------------
def extract_pitch(y, sr):
    autocorr = np.correlate(y, y, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    peak = np.argmax(autocorr[1:]) + 1
    pitch = sr / peak if peak != 0 else 0
    return pitch

# -----------------------------
# Feature Extraction
# -----------------------------
def extract_features(file_path, label, save_plots=False):
    y, sr = librosa.load(file_path, sr=None)
    filename = os.path.basename(file_path).replace(".wav", "")

    # -----------------------------
    # SAVE VISUALS (Only if required)
    # -----------------------------
    if save_plots:
        # Waveform
        plt.figure()
        librosa.display.waveshow(y, sr=sr)
        plt.title(f"Waveform - {label}")
        plt.savefig(f"{RESULT_PATH}/waveforms/{label}_{filename}.png")
        plt.close()

        # Spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        plt.figure()
        librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
        plt.colorbar()
        plt.title(f"Spectrogram - {label}")
        plt.savefig(f"{RESULT_PATH}/spectrograms/{label}_{filename}.png")
        plt.close()

        # MFCC
        mfcc_plot = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        plt.figure()
        librosa.display.specshow(mfcc_plot, x_axis='time')
        plt.colorbar()
        plt.title(f"MFCC - {label}")
        plt.savefig(f"{RESULT_PATH}/mfcc_plots/{label}_{filename}.png")
        plt.close()

    # -----------------------------
    # FEATURE EXTRACTION
    # -----------------------------
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    zcr = librosa.feature.zero_crossing_rate(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    pitch = extract_pitch(y, sr)

    features = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(zcr),
        np.mean(centroid),
        np.mean(rms),
        pitch
    ])

    return features

# -----------------------------
# Load Dataset
# -----------------------------
def load_dataset():
    X = []
    y_labels = []

    for label, value in [("normal", 0), ("stressed", 1)]:
        folder = os.path.join(DATASET_PATH, label)

        for i, file in enumerate(os.listdir(folder)):
            file_path = os.path.join(folder, file)

            # Save plots only for first 5 files per class
            features = extract_features(
                file_path,
                label,
                save_plots=(i < 5)
            )

            X.append(features)
            y_labels.append(value)

    return np.array(X), np.array(y_labels)

# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    print("Loading dataset...")
    X, y = load_dataset()

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = SVC(kernel="rbf")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(report)
    print("Confusion Matrix:\n", cm)

    # Save classification report
    with open(f"{RESULT_PATH}/classification_report.txt", "w") as f:
        f.write(report)

    # Save confusion matrix image
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.savefig(f"{RESULT_PATH}/confusion_matrix.png")
    plt.close()

    # Save feature comparison
    df = pd.DataFrame(X)
    df["label"] = y
    df.groupby("label").mean().to_csv(f"{RESULT_PATH}/feature_comparison.csv")

    # Save model
    joblib.dump(model, f"{MODEL_PATH}/stress_model.pkl")

    print("Pipeline Complete. Everything saved properly.")

if __name__ == "__main__":
    main()