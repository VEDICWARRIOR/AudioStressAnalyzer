import os
import shutil

ROOT_PATH = os.path.join("dataset", "Audio_Speech_Actors_01-24")

normal_path = os.path.join("dataset", "normal")
stressed_path = os.path.join("dataset", "stressed")

os.makedirs(normal_path, exist_ok=True)
os.makedirs(stressed_path, exist_ok=True)

for folder in os.listdir(ROOT_PATH):

    if folder.startswith("Actor_"):

        actor_path = os.path.join(ROOT_PATH, folder)

        for file in os.listdir(actor_path):

            if file.endswith(".wav"):

                emotion_code = file.split("-")[2]
                source_file = os.path.join(actor_path, file)

                if emotion_code in ["01", "02"]:
                    shutil.copy(source_file, normal_path)

                elif emotion_code in ["05", "06"]:
                    shutil.copy(source_file, stressed_path)

print("Dataset organized successfully.")
print("Normal count:", len(os.listdir(normal_path)))
print("Stressed count:", len(os.listdir(stressed_path)))
