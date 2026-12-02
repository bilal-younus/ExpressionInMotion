"""
Prototype: dynamic (sequence-based) facial expression analysis, OFFLINE.

MediaPipe's FaceLandmarker needs a model file downloaded over the network
(unavailable in this sandbox), so this version uses two things bundled
with opencv-python instead:
  1. Haar cascade face detection (frontal + profile) to locate the face.
  2. Dense optical flow (Farneback) between consecutive frames to measure
     WHERE motion happens inside the face (upper=brow region vs
     lower=mouth region) across the sequence.

This still captures the core idea: expression is read from MOTION across
a sequence, not a single static frame -- same principle as the dynamic
conversational-expression research this demo is built to speak to.
"""
import cv2
import numpy as np
import glob
import os

FACE_CASCADES = [
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"),
]

def detect_face_box(gray):
    for cascade in FACE_CASCADES:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) > 0:
            # largest detection
            return max(faces, key=lambda f: f[2] * f[3])
    return None

def load_gray(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def analyze_camera_sequence(paths, cam_label):
    paths = sorted(paths)
    frames = []
    for p in paths:
        gray = load_gray(p)
        if gray is None:
            continue
        box = detect_face_box(gray)
        if box is None:
            continue
        frames.append((os.path.basename(p), gray, box))

    if len(frames) < 2:
        print(f"[{cam_label}] Face not detected in enough frames to compare.")
        return None

    brow_motion_total, mouth_motion_total = 0.0, 0.0
    for i in range(len(frames) - 1):
        name1, g1, (x, y, w, h) = frames[i]
        name2, g2, _ = frames[i + 1]

        # crop to a common face box (from the first of the pair) and align sizes
        f1 = g1[y:y + h, x:x + w]
        f2 = g2[y:y + h, x:x + w]
        f2 = cv2.resize(f2, (f1.shape[1], f1.shape[0]))

        flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

        # upper third ~ brow/forehead region, lower half ~ mouth/chin region
        brow_region = mag[0: int(h * 0.35), :]
        mouth_region = mag[int(h * 0.55):, :]

        brow_motion_total += float(np.mean(brow_region))
        mouth_motion_total += float(np.mean(mouth_region))

    n_pairs = len(frames) - 1
    brow_avg = brow_motion_total / n_pairs
    mouth_avg = mouth_motion_total / n_pairs

    print(f"\n=== {cam_label}: {frames[0][0]} -> {frames[-1][0]} ({len(frames)} frames used) ===")
    print(f"Avg brow-region motion:  {brow_avg:.3f}")
    print(f"Avg mouth-region motion: {mouth_avg:.3f}")
    return {"brow_motion": brow_avg, "mouth_motion": mouth_avg}

def generate_explanation(cam1_metrics, cam2_metrics):
    m = cam1_metrics or cam2_metrics
    if m is None:
        return "No face detected across frames -- try frontal-facing samples for this offline prototype."

    lines = []
    if m["brow_motion"] > 0.15:
        lines.append("sustained motion in the brow/forehead region (consistent with brow lowering/drawing together)")
    if m["mouth_motion"] > 0.15:
        lines.append("sustained motion around the mouth (consistent with corners pulling downward)")

    if not lines:
        return ("Motion was low across the sequence -- either the expression stayed near-neutral "
                "or these frames are close together in time; wider frame spacing may reveal more.")

    reasoning = " and ".join(lines)
    return (f"This sequence shows {reasoning} across the frames. In the dynamic-expression literature "
            f"this brow+mouth motion pattern lines up with SAD rather than e.g. disgust (which shows "
            f"more nose/upper-lip motion) or surprise (which shows more brow-RAISING and eye motion). "
            f"Note: this is a coarse motion-region signal, not a trained classifier -- a real model "
            f"would need the full labeled dataset to confirm this reliably.")

if __name__ == "__main__":
    upload_dir = "/mnt/user-data/uploads"
    cam1_paths = glob.glob(os.path.join(upload_dir, "*cam1*.png"))
    cam2_paths = glob.glob(os.path.join(upload_dir, "*cam2*.png"))

    m1 = analyze_camera_sequence(cam1_paths, "cam1") if cam1_paths else None
    m2 = analyze_camera_sequence(cam2_paths, "cam2") if cam2_paths else None

    print("\n--- Generated explanation ---")
    print(generate_explanation(m1, m2))
