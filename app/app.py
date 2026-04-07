import streamlit as st
from PIL import Image
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
import faiss

# Load FAISS index and embeddings
INDEX_FILE = "face_index.faiss"
EMBEDDINGS_FILE = "embeddings.npy"
PATHS_FILE = "paths.npy"

embeddings = np.load(EMBEDDINGS_FILE)
paths = np.load(PATHS_FILE)
index = faiss.read_index(INDEX_FILE)

device = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Streamlit UI
st.set_page_config(page_title="Event Photo Retrieval", layout="wide")
st.title("Intelligent Event Photo Retrieval")
st.markdown("Upload your selfie to find all your event photos!")

# Sidebar
st.sidebar.header("Instructions")
st.sidebar.write("""
1. Upload a clear selfie.
2. Wait a few seconds for matches.
3. All matching photos will appear below.
""")

threshold = st.sidebar.slider("Similarity Threshold (lower = more matches)", 0.1, 1.0, 0.9, 0.01)

uploaded_file = st.file_uploader("Choose a selfie...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    query_img = Image.open(uploaded_file).convert("RGB")
    st.image(query_img, caption="Your uploaded selfie", use_column_width=True)

    # Detect face
    faces = mtcnn(query_img)
    if faces is None:
        st.warning("No face detected!")
    else:
        if len(faces.shape) == 3:
            faces = faces.unsqueeze(0)

        with torch.no_grad():
            faces = faces.to(device)
            query_embedding = resnet(faces).cpu().numpy()

        # Search FAISS for all photos
        k = len(paths)
        distances, indices = index.search(query_embedding, k)

        # Filter by threshold
        matches = []
        for d, i in zip(distances[0], indices[0]):
            if d < threshold:
                matches.append((paths[i], d))

        st.subheader(f"Found {len(matches)} matching photos:")

        # Display as gallery
        cols = st.columns(4)  # 4 images per row
        for idx, (img_path, dist) in enumerate(matches):
            img = Image.open(img_path)
            col = cols[idx % 4]
            col.image(img, use_column_width=True)
            col.caption(f"Score: {dist:.2f}")
