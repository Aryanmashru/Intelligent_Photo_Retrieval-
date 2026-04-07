import os
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
import faiss

# 1. PATHS

import os

# Path relative to the location of preprocess.py
EVENT_PHOTOS_DIR = os.path.join(os.path.dirname(__file__), "../dataset")
  # folder containing event images
INDEX_FILE = "face_index.faiss"
EMBEDDINGS_FILE = "embeddings.npy"
PATHS_FILE = "paths.npy"

# 2. MODELS

device = "cuda" if torch.cuda.is_available() else "cpu"

# Detect MULTIPLE faces per image
mtcnn = MTCNN(keep_all=True, device=device)

# Face embedding model
resnet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

# 3. STORAGE

embeddings = []
image_paths = []

# 4. PROCESS IMAGES

print(" Scanning event photos")

for img_name in os.listdir(EVENT_PHOTOS_DIR):
    img_path = os.path.join(EVENT_PHOTOS_DIR, img_name)

    try:
        image = Image.open(img_path).convert("RGB")
    except:
        continue

    # Detect faces
    faces = mtcnn(image)

    if faces is None:
        continue

    # If only one face, make it a list
    if len(faces.shape) == 3:
        faces = faces.unsqueeze(0)

    # Generate embeddings for each face
    with torch.no_grad():
        faces = faces.to(device)
        face_embeddings = resnet(faces).cpu().numpy()

    for emb in face_embeddings:
        embeddings.append(emb)
        image_paths.append(img_path)

print(f" Total faces detected: {len(embeddings)}")

# 5. SAVE DATA

embeddings = np.array(embeddings).astype("float32")
image_paths = np.array(image_paths)

np.save(EMBEDDINGS_FILE, embeddings)
np.save(PATHS_FILE, image_paths)

# 6. BUILD FAISS INDEX

dimension = embeddings.shape[1]  # 512
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

faiss.write_index(index, INDEX_FILE)

print("🎉 Preprocessing complete!")
print("📁 Files created:")
print(" - face_index.faiss")
print(" - embeddings.npy")
print(" - paths.npy")
