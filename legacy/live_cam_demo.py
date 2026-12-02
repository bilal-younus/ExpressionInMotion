"""
RUN ON YOUR MAC (same venv, needs a working webcam).

Live-cam version of the demo. Since the trained model expects a
NEUTRAL -> PEAK sequence (same as the training data), this doesn't just
guess continuously -- you trigger a capture manually so the sequence
structure matches what the model was trained on.

Controls:
    SPACE  -- start a capture (hold a neutral face first, then perform
              the expression over ~2 seconds)
    Q      -- quit

Usage:
    python3 live_cam_demo.py
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time

CLASSES = ["agree_continue", "clueless", "confusion", "disagree",
           "disgust", "happy", "pleasant_surprise", "sad", "thinking_memory"]
SEQ_LEN = 8
CAPTURE_DURATION = 2.0  # seconds -- time to go neutral -> peak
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


FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_face_box(gray):
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def predict_sequence(frames_bgr, model):
    """frames_bgr: list of raw BGR webcam frames, already ~evenly spaced."""
    imgs = []
    for frame in frames_bgr:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        imgs.append(transform(pil_img))
    while len(imgs) < SEQ_LEN:
        imgs.append(imgs[-1])
    seq = torch.stack(imgs[:SEQ_LEN])
    seq = seq - seq[0:1]  # frame-differencing, same as training
    seq = seq.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(seq), dim=1).cpu().numpy()[0]
    order = np.argsort(probs)[::-1]
    return [(CLASSES[i], float(probs[i])) for i in order]


def region_motion(gray_frames, box):
    # gray_frames are already tight face crops (possibly slightly different
    # sizes frame to frame) -- resize all to a common size first.
    target_size = (200, 200)
    resized = [cv2.resize(g, target_size) for g in gray_frames]
    h, w = target_size[1], target_size[0]
    brow_total, mouth_total = 0.0, 0.0
    for i in range(len(resized) - 1):
        flow = cv2.calcOpticalFlowFarneback(resized[i], resized[i + 1], None,
                                             0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        brow_total += float(np.mean(mag[0:int(h * 0.35), :]))
        mouth_total += float(np.mean(mag[int(h * 0.55):, :]))
    n = max(len(resized) - 1, 1)
    return {"brow_motion": brow_total / n, "mouth_motion": mouth_total / n}


def draw_result(frame, top3, motion):
    y0 = 30
    cv2.putText(frame, f"{top3[0][0].upper()} ({top3[0][1]:.0%})",
                (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    for i, (cls, p) in enumerate(top3[1:3], start=1):
        cv2.putText(frame, f"{cls} ({p:.0%})", (20, y0 + 30 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if motion:
        note = []
        if motion["brow_motion"] > 0.15:
            note.append("brow motion")
        if motion["mouth_motion"] > 0.15:
            note.append("mouth motion")
        if note:
            cv2.putText(frame, "Detected: " + ", ".join(note), (20, y0 + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)


def main():
    print("Loading model...")
    model = SequenceExpressionModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    state = "idle"  # idle -> capturing -> showing_result
    captured_frames = []
    capture_start = None
    result_top3 = None
    result_motion = None
    result_shown_at = None

    print("Press SPACE to capture (hold neutral, then perform an expression). Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect_face_box(gray)
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 255, 255), 1)

        if state == "idle":
            cv2.putText(display, "Press SPACE to capture", (20, display.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        elif state == "capturing":
            elapsed = time.time() - capture_start
            n_target = SEQ_LEN
            target_idx = int((elapsed / CAPTURE_DURATION) * n_target)
            if target_idx > len(captured_frames) and box is not None:
                x, y, w, h = box
                # pad the box a bit so the crop isn't razor-tight on the face
                pad = int(0.2 * w)
                x0, y0b = max(0, x - pad), max(0, y - pad)
                x1, y1b = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
                face_crop = frame[y0b:y1b, x0:x1].copy()
                gray_crop = gray[y0b:y1b, x0:x1].copy()
                captured_frames.append((face_crop, gray_crop, (0, 0, gray_crop.shape[1], gray_crop.shape[0])))
            cv2.putText(display, f"Capturing... {elapsed:.1f}s", (20, display.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if elapsed >= CAPTURE_DURATION or len(captured_frames) >= SEQ_LEN:
                if len(captured_frames) >= 2:
                    bgr_seq = [f[0] for f in captured_frames]
                    gray_seq = [f[1] for f in captured_frames]
                    last_box = captured_frames[-1][2]
                    result_top3 = predict_sequence(bgr_seq, model)
                    result_motion = region_motion(gray_seq, last_box)
                else:
                    result_top3 = None
                    result_motion = None
                state = "showing_result"
                result_shown_at = time.time()
                captured_frames = []

        elif state == "showing_result":
            if result_top3:
                draw_result(display, result_top3, result_motion)
            else:
                cv2.putText(display, "No face detected during capture -- try again",
                            (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if time.time() - result_shown_at > 4.0:
                state = "idle"

        cv2.imshow("Conversational Expression Demo (SPACE=capture, Q=quit)", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and state == "idle":
            state = "capturing"
            capture_start = time.time()
            captured_frames = []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()