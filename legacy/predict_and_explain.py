"""
RUN ON YOUR MAC (same venv as training).

Loads the trained model, predicts the expression for a NEW sequence of
frames, and generates a plain-language explanation of the prediction --
combining (a) the model's own confidence across classes and (b) a
region-motion breakdown (brow vs. mouth movement) so the explanation
says WHY, not just WHAT.

Usage:
    python3 predict_and_explain.py "/path/to/some/expression/cam1"
(point it at a folder of frames -- same format as training data)
"""
import sys
import os
import glob
import cv2
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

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
        backbone = models.resnet18(weights=None)  # weights loaded from checkpoint
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.gru = nn.GRU(input_size=512, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        b, t, c, h, w = x.shape
        feats = self.backbone(x.view(b * t, c, h, w)).view(b, t, -1)
        _, hidden = self.gru(feats)
        return self.classifier(hidden.squeeze(0))


def sample_sequence(frame_paths, n=SEQ_LEN):
    frame_paths = sorted(frame_paths)
    if len(frame_paths) <= n:
        return frame_paths
    idx = [round(i * (len(frame_paths) - 1) / (n - 1)) for i in range(n)]
    return [frame_paths[i] for i in idx]


def load_and_preprocess(paths):
    imgs = [transform(Image.open(p).convert("RGB")) for p in paths]
    while len(imgs) < SEQ_LEN:
        imgs.append(imgs[-1])
    seq = torch.stack(imgs[:SEQ_LEN])
    seq = seq - seq[0:1]  # same frame-differencing used in training
    return seq.unsqueeze(0)  # add batch dim


# ---- region-motion breakdown (same idea as the earlier offline prototype) ----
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
    gray_frames = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if len(gray_frames) < 2:
        return None

    box = detect_face_box(gray_frames[0])
    if box is None:
        return None
    x, y, w, h = box

    brow_total, mouth_total = 0.0, 0.0
    for i in range(len(gray_frames) - 1):
        f1 = gray_frames[i][y:y + h, x:x + w]
        f2 = cv2.resize(gray_frames[i + 1][y:y + h, x:x + w], (f1.shape[1], f1.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        brow_total += float(np.mean(mag[0:int(h * 0.35), :]))
        mouth_total += float(np.mean(mag[int(h * 0.55):, :]))
    n = len(gray_frames) - 1
    return {"brow_motion": brow_total / n, "mouth_motion": mouth_total / n}


def generate_explanation(pred_class, confidence, top3, motion):
    lines = [f"Predicted expression: {pred_class.upper()} (confidence: {confidence:.1%})"]
    lines.append("Top 3 candidates: " + ", ".join(f"{c} ({p:.1%})" for c, p in top3))

    if motion:
        region_notes = []
        if motion["brow_motion"] > 0.15:
            region_notes.append("notable brow/forehead motion")
        if motion["mouth_motion"] > 0.15:
            region_notes.append("notable mouth-region motion")
        if region_notes:
            lines.append("Supporting motion signal: " + " and ".join(region_notes) +
                          " detected across the sequence.")
        else:
            lines.append("Motion signal was subtle across this sequence.")

    if confidence < 0.35:
        lines.append("Note: confidence is low -- this prediction should be treated as "
                      "tentative, not a confident call.")

    return "\n".join(lines)


def predict(folder_path):
    frames = glob.glob(os.path.join(folder_path, "*.png"))
    if len(frames) < 2:
        print(f"Not enough frames found in {folder_path}")
        return

    seq_paths = sample_sequence(frames)
    seq_tensor = load_and_preprocess(seq_paths).to(DEVICE)

    model = SequenceExpressionModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        logits = model(seq_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    order = np.argsort(probs)[::-1]
    pred_idx = order[0]
    top3 = [(CLASSES[i], float(probs[i])) for i in order[:3]]

    motion = region_motion(seq_paths)
    explanation = generate_explanation(CLASSES[pred_idx], float(probs[pred_idx]), top3, motion)

    print(f"\n=== Prediction for: {folder_path} ===")
    print(explanation)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 predict_and_explain.py /path/to/frames/folder")
        sys.exit(1)
    predict(sys.argv[1])
