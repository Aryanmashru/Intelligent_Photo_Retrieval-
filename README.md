# Intelligent Event Photo Retrieval System

## Overview
This project allows a user to upload a single reference selfie and automatically retrieve all event photos in which that individual appears. The system leverages face detection, deep face embeddings, and fast similarity search to enable low-latency photo retrieval from large event image collections.

## Tech Stack
- Python 3.10+
- MTCNN – Multi-face detection
- InceptionResnetV1 (VGGFace2 pretrained) – Face embeddings
- FAISS – Fast similarity search
- Streamlit – Web-based user interface

## Folder Structure
EventPhotoRetrieval/
│
├── app/
│ ├── app.py
│ ├── preprocess.py
│ ├── face_index.faiss
│ ├── embeddings.npy
│ ├── paths.npy
│
├── dataset/
│ ├── Al_Pacino_0001.jpg
│ ├── Al_Pacino_0002.jpg
│ └── ...
├── output
├── requirements.txt
└── README.md


## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt

### 2. Run the Application
cd app
streamlit run app.py

# Note:Preprocessed files (face_index.faiss, embeddings.npy, paths.npy) are already included.If the dataset is modified, rerun preprocessing using:
cd app
python preprocess.py



