import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
RESULT_PATH = os.path.join(BASE_DIR, "results", "mfcc_plots")

os.makedirs(RESULT_PATH, exist_ok=True)

def analyze_file(file_path, label):
    y, sr = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_variance = np.var(mfcc, axis=1)

    plt.figure(figsize=(10, 6))
    librosa.display.specshow(mfcc, x_axis='time')
    plt.colorbar()
    plt.title(f"MFCC Time Series - {label}")
    
    filename = os.path.basename(file_path).replace(".wav", "")
    plt.savefig(f"{RESULT_PATH}/{label}_{filename}.png")
    plt.close()

    return mfcc_variance


def run_analysis():
    summary = {}

    for label in ["normal", "stressed"]:
        folder = os.path.join(DATASET_PATH, label)
        variances = []

        for file in os.listdir(folder)[:10]:  # analyze first 10 for speed
            file_path = os.path.join(folder, file)
            var = analyze_file(file_path, label)
            variances.append(np.mean(var))

        summary[label] = np.mean(variances)

    print("Average MFCC Variance:")
    print(summary)


if __name__ == "__main__":
    run_analysis()