# Expression in Motion

An independent student prototype for dynamic conversational facial-expression recognition. It combines an eight-frame ResNet18–GRU classifier, independent optical-flow measurements, and a temporal sensitivity experiment.

> **Independence and data notice:** This is an independent student prototype and is not affiliated with or endorsed by BTU Cottbus-Senftenberg, the Max Planck Institute, or the MPI Facial Expression Database authors. Dataset images, recordings, and trained model weights are not distributed with this repository. Users must obtain any required data separately and comply with its original terms.

## Run on this Mac

Open Terminal and paste:

```bash
cd /path/to/ExpressionInMotion
./run_demo.sh app
```

Open http://127.0.0.1:8501 if the browser does not open automatically. If a server is already running, use that page. Stop a server with Ctrl+C in its Terminal window.

You can also double-click `Start Demo.command` or `Start Webcam.command` in Finder. If macOS blocks a launcher, use the Terminal commands above.

For the webcam, open a second Terminal window:

```bash
cd /path/to/ExpressionInMotion
./run_demo.sh webcam
```

Click the camera window to focus it. Press Space, hold a neutral face during the two-second countdown, then perform an expression and relax over three seconds. Q or Escape exits. Results stay visible until you capture again. Nothing is recorded to disk or uploaded.

If the camera fails: close Zoom/FaceTime, enable camera permission for the launching Terminal application under System Settings → Privacy & Security → Camera, then relaunch. For another camera try `./run_demo.sh webcam --camera 1`. Physical webcam capture and your room's lighting require a manual rehearsal; the automated tests do not establish webcam accuracy.

## Tonight's rehearsal

1. Run `./run_demo.sh check`.
2. Launch the app. The presentation interface uses the original model automatically.
3. Select Browse sample dataset → Emotions1 / agree_continue / cam1, and click Analyse this sequence. Measured prediction: Agreement, score about 72.6%.
4. Click Check frame influence. Explain that replacing a frame with the reference changes the score; this is a sensitivity check, not a causal explanation.
5. Show Emotions1 / happy / cam1: predicted Happy, score about 61.0%.
6. Show Emotions5 / agree_continue / cam1: predicted Confusion, about 79.2%, despite the agreement label. This demonstrates that a high score can still be wrong.
7. Try the webcam now, rather than first discovering permission problems at the meeting.
8. Test Upload your photos or Folder on this Mac with a local folder such as `~/Downloads/samples`.
9. If the live app fails tomorrow, open `DEMO_BACKUP.html` in a browser. It is a self-contained replay of recorded examples and measured outputs, not live inference.

## What's included

| File | Purpose |
|---|---|
| `expression_core.py` | One model definition and shared preprocessing/inference |
| `demo_app.py` | Streamlit dataset browser, photo upload, plain-language scores, movement bands and frame influence |
| `live_cam_demo.py` | Countdown, scheduled eight-frame webcam capture, persistent results |
| `dataset_tools.py` | Explicit label aliases, counts and exclusions |
| `evaluate_model.py` | Local checkpoint evaluation with confusion matrix and per-actor scores |
| `train_model.py` | New temporal-head training with frozen cached backbone features |
| `predict_and_explain.py` | Terminal predictions, independent motion and JSON output |
| `analyze_sequence.py` | Standalone flow measurements, without emotion claims |
| `reports/` | Aggregate training and evaluation records; no source images |
| `legacy/` | Original five scripts, retained for comparison |

`dist/ExpressionInMotion-code.zip` contains source, documentation and measured reports. `dist/ExpressionInMotion-local-runtime.zip` also includes both model checkpoints. Neither includes the multi-gigabyte dataset or virtual environment. Your current project folder remains the complete runnable installation. Keep the embedded-image `DEMO_BACKUP.html` local.

## Architecture and interpretation

```text
Eight ordered frames
   ↓ resize to 224×224; normalize
   ↓ subtract the first normalized frame
ResNet18 → eight 512-dimensional feature vectors
   ↓
GRU (128 hidden units) → linear classifier → nine softmax scores

Separate branch: first-frame face box → optical flow → brow/mouth motion
Sensitivity branch: replace one non-reference frame slot → compare target score
```

Full MPI recordings may go neutral → peak → neutral. No peak annotation or automatic peak detector is implemented. Earlier scripts incorrectly described every full sequence as neutral-to-peak. The first frame is a reference; it is not guaranteed neutral for arbitrary inputs.

The output categories are agreement, cluelessness, confusion, disagreement, disgust, happiness, pleasant surprise, sadness and thinking. These are recorded expression categories, not reliable measurements of someone's inner emotional or mental state. There is no neutral/unknown output class.

Scores are not calibrated confidence. The tentative flag uses a heuristic: top score <35%, or top-two margin <10 percentage points. A result without that flag can still be wrong.

## Measured results and experimental status

The original checkpoint matches 174/225 mapped local sequence labels (77.3%; macro F1 0.766). Per-folder accuracies: Emotions1 97.8%, Emotions2 80.0%, Emotions3 88.9%, Emotions4 88.9%, Emotions5 31.1%.

These are a **local audit**, not an independent test. The original checkpoint has no stored training history. The old script specifies Emotions1–4 for training and Emotions5 for validation, but we cannot prove that checkpoint was produced by that exact run. Different camera views are correlated. Do not quote 77.3% as real-world accuracy.

A separate model was trained with consistent fixed face cropping, corrected label coverage, a frozen backbone (including batch-normalization statistics), a freshly initialized GRU/classifier, seed 42, and 30 epochs. The backbone is reused from the original checkpoint, so its provenance caveat remains. Four sequences failed face detection and are logged. The final development result was 7/42 (16.7%) on Emotions5; this change did not improve the model. The original remains the default. Do not advertise the experimental crop model as an upgrade in accuracy.

The original checkpoint expects full frames. All default inference entry points now honor that preprocessing. The optional face-crop checkpoint declares `fixed_face` in its metadata and every entry point uses the same fixed first-frame crop for it. This is not landmark alignment; head motion and camera framing still matter.

## Useful commands

```bash
./run_demo.sh audit
./run_demo.sh check
./venv/bin/python predict_and_explain.py Emotions1/happy/cam1
./venv/bin/python evaluate_model.py
./venv/bin/python train_model.py --output models/new_experiment.pt
./run_demo.sh webcam --model models/face_sequence_model.pt
```

Training requires no downloads because it reuses the existing backbone. It refuses to overwrite an existing output checkpoint. Large-database Emotions6 is inventoried with explicit approximate mappings but excluded from training/evaluation; category merges are not semantic equivalences.

On another machine: use Python 3.11+ and create a virtual environment with `python3 -m venv venv`, then install `venv/bin/python -m pip install -r requirements.txt`. A matching torch/torchvision pair is required. `requirements-current.txt` records this Mac's installed versions. Copy the original checkpoint and obtain the dataset separately under its terms. The existing Mac environment is already installed; do not reinstall tonight.

## Limitations / not implemented

No calibrated uncertainty, landmark alignment, production deployment, continuous video recognition, Grad-CAM, proven temporal advantage over a static baseline, or full actor-cross-validation study. The project is suitable as a learning demonstration with measured limitations. The crop experiment shows why a plausible change still needs testing.

## Credits and dataset handling

Dataset and research sources:

- [Small MPI Facial Expression Database](https://www.b-tu.de/en/graphic-systems/databases/the-small-mpi-facial-expression-database)
- [Large MPI Facial Expression Database and usage terms](https://www.b-tu.de/en/graphic-systems/databases/the-large-mpi-facial-expression-database)
- [Dynamic facial-structure project](https://www.b-tu.de/en/graphic-systems/research/projects/past-projects/dynamic-facial-structure)
- Kaulard, K., Cunningham, D. W., Bülthoff, H. H., & Wallraven, C. (2012). The MPI facial expression database — A validated database of emotional and conversational facial expressions. PLoS ONE 7(3), e32321.

Facial expression stimuli taken from the MPI Small Facial Expression Database. Cite the small-database source and Cunningham et al. (2005) as appropriate. For use of the large database, its page requests: “Facial expression stimuli taken from the large MPI Facial Expression Database (Kaulard et al., 2012).” Follow the source terms; do not publicly redistribute the dataset. The offline backup embeds sample stimuli for your local demonstration, so do not publish that HTML. The code archive excludes dataset images and the offline backup.
