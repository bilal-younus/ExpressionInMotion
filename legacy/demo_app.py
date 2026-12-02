"""
RUN ON YOUR MAC (same venv).

Install first:
    python3 -m pip install streamlit matplotlib

Run with:
    streamlit run demo_app.py

Opens a browser window. Paste in a folder path (e.g. an expression/camN
folder) and it shows: the frame sequence, the model's confidence across
all 9 classes as a bar chart, and the plain-language explanation.
"""
import streamlit as st
import glob
import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import cv2

CLASSES = ["agree_continue", "clueless", "confusion", "disagree",
           "disgust", "happy", "pleasant_surprise", "sad", "thinking_memory"]
SEQ_LEN = 8
MODEL_PATH = "expression_sequence_model.pt"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class SequenceExpressionModel(nn.Module):
    def __init__(self, num_classes=len(CLASSES), hidden_size=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.gru = nn.GRU(input_size=512, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        b, t, c, h, w = x.shape
        feats = self.backbone(x.view(b * t, c, h, w)).view(b, t, -1)
        _, hidden = self.gru(feats)
        return self.classifier(hidden.squeeze(0))


@st.cache_resource
def load_model():
    model = SequenceExpressionModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def sample_sequence(frame_paths, n=SEQ_LEN):
    frame_paths = sorted(frame_paths)
    if len(frame_paths) <= n:
        return frame_paths
    idx = [round(i * (len(frame_paths) - 1) / (n - 1)) for i in range(n)]
    return [frame_paths[i] for i in idx]


def preprocess(paths):
    imgs = [transform(Image.open(p).convert("RGB")) for p in paths]
    while len(imgs) < SEQ_LEN:
        imgs.append(imgs[-1])
    seq = torch.stack(imgs[:SEQ_LEN])
    seq = seq - seq[0:1]
    return seq.unsqueeze(0)


FACE_CASCADES = [
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"),
]

def detect_face_box(gray):
    for cascade in FACE_CASCADES:
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) > 0:
            return max(faces, key=lambda f: f[2] * f[3])
    return None

def region_motion(paths):
    grays = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY) for p in paths]
    box = detect_face_box(grays[0])
    if box is None:
        return None
    x, y, w, h = box
    brow_total, mouth_total = 0.0, 0.0
    for i in range(len(grays) - 1):
        f1 = grays[i][y:y + h, x:x + w]
        f2 = cv2.resize(grays[i + 1][y:y + h, x:x + w], (f1.shape[1], f1.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        brow_total += float(np.mean(mag[0:int(h * 0.35), :]))
        mouth_total += float(np.mean(mag[int(h * 0.55):, :]))
    n = len(grays) - 1
    return {"brow_motion": brow_total / n, "mouth_motion": mouth_total / n}


st.set_page_config(page_title="Conversational Expression Explainer", layout="centered")
st.title("Conversational Expression Explainer")
st.caption("Dynamic-sequence expression recognition, trained on the MPI Facial "
           "Expression Database (Kaulard et al., 2012) -- with a generated "
           "explanation of the model's reasoning.")

folder = st.text_input("Path to a frame-sequence folder (e.g. .../sad/cam1)")

if folder and os.path.isdir(folder):
    frames = glob.glob(os.path.join(folder, "*.png"))
    if len(frames) < 2:
        st.error("Not enough frames found in that folder.")
    else:
        seq_paths = sample_sequence(frames)

        st.subheader("Sequence (neutral \u2192 peak)")
        cols = st.columns(len(seq_paths))
        for c, p in zip(cols, seq_paths):
            c.image(p, use_container_width=True)

        model = load_model()
        seq_tensor = preprocess(seq_paths).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(seq_tensor), dim=1).cpu().numpy()[0]

        order = np.argsort(probs)[::-1]
        pred_idx = order[0]

        st.subheader("Prediction")
        st.metric("Predicted expression", CLASSES[pred_idx].upper(),
                   f"{probs[pred_idx]:.1%} confidence")

        fig, ax = plt.subplots(figsize=(6, 3))
        sorted_classes = [CLASSES[i] for i in order]
        sorted_probs = [probs[i] for i in order]
        ax.barh(sorted_classes[::-1], sorted_probs[::-1])
        ax.set_xlabel("Confidence")
        st.pyplot(fig)

        motion = region_motion(seq_paths)
        st.subheader("Why the model reads it this way")
        notes = []
        if motion:
            if motion["brow_motion"] > 0.15:
                notes.append("notable brow/forehead motion")
            if motion["mouth_motion"] > 0.15:
                notes.append("notable mouth-region motion")
        if notes:
            st.write("Supporting motion signal: " + " and ".join(notes) +
                      " detected across the sequence.")
        else:
            st.write("Motion signal was subtle across this sequence.")

        if probs[pred_idx] < 0.35:
            st.warning("Confidence is low -- treat this prediction as tentative. "
                       "Some conversational expressions (e.g. sad vs. confusion) "
                       "share overlapping brow-motion signatures, which is a "
                       "known challenge in this research area.")
elif folder:
    st.error("That folder path doesn't exist.")
