# Verification — 13 October 2026

- Seven automated tests passed: label normalization, natural frame order and endpoint selection, neutral reference subtraction, short-sequence padding, invalid inputs, 225-sequence coverage, original checkpoint inference, and simulated webcam countdown/capture/cleanup (some checks grouped in one test).
- Streamlit's AppTest passed startup, dataset prediction, temporal sensitivity, and invalid-folder handling with no uncaught application exceptions.
- Browser inspection confirmed the sequence gallery, predicted Agreement at 72.6%, class-score chart, and independent motion measurements.
- Evaluated all 225 small-database sequences with the original checkpoint. Results are recorded in evaluation.json.
- Trained a separate fixed-face model for 30 epochs using seed 42 and cached frozen backbone features. It processed 221 sequences and logged four face-detection exclusions. Evaluated that checkpoint separately in face_evaluation.json.
- Offline fallback contains 24 embedded sample frames and measured outputs; no network or Python server is needed to view it.
- No physical webcam session was used for verification. Camera permission, room lighting, preview performance and predictions on the presenter remain to be rehearsed manually.
- No static baseline, actor-cross-validation study, calibrated probability test, landmark alignment, or Grad-CAM claim is included.

The original checkpoint remains unchanged and is the default. The new experiment performed worse on its development actor and is explicitly marked experimental.
