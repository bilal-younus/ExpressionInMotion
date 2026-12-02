"""Presentation interface for an eight-frame expression-sequence prototype."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dataset_tools import inventory
from expression_core import (
    CLASSES, DEFAULT_MODEL, LABELS, ROOT, face_box, folder_frames, load_model,
    motion_metrics, natural_key, predict_frames, read_frames, sample_sequence,
    temporal_sensitivity,
)

st.set_page_config(page_title="Expression in Motion", page_icon="◉", layout="wide")
st.markdown(
    """<style>
    .block-container{max-width:1200px;padding-top:2rem} h1{letter-spacing:-.04em}
    [data-testid="stMetric"]{background:#142336;padding:18px;border-radius:12px}
    .plain-card{background:#142336;padding:18px;border-radius:12px;min-height:145px}
    .plain-card h3{margin-top:0;color:#53d5b2}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_model(path, mtime):
    return load_model(path)


def decode_uploads(uploaded_files):
    ordered = sorted(uploaded_files, key=lambda item: natural_key(item.name))
    if len(ordered) < 2:
        raise ValueError("Upload at least two ordered photos. Eight is ideal.")
    if len(ordered) > 8:
        indexes = [round(i * (len(ordered) - 1) / 7) for i in range(8)]
        ordered = [ordered[i] for i in indexes]
    frames = []
    for item in ordered:
        data = np.frombuffer(item.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read {item.name}.")
        frames.append(frame)
    return frames, [item.name for item in ordered]


def region_preview(frame):
    """Show the coarse image bands used only by the separate flow measurement."""
    box = face_box(frame)
    if box is None:
        return None
    x, y, w, h = box
    preview = frame.copy()
    layer = preview.copy()
    cv2.rectangle(layer, (x, y), (x + w, y + int(h * .35)), (230, 160, 50), -1)
    cv2.rectangle(layer, (x, y + int(h * .55)), (x + w, y + h), (60, 160, 240), -1)
    cv2.addWeighted(layer, .28, preview, .72, 0, preview)
    cv2.rectangle(preview, (x, y), (x + w, y + h), (235, 235, 235), 2)
    cv2.putText(preview, "upper-face band", (x + 5, max(20, y + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, "lower-face band", (x + 5, min(preview.shape[0] - 8, y + h - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


def motion_summary(motion):
    if motion["mouth"] > motion["brow"] * 1.15:
        return "More pixel movement was measured in the lower-face band than the upper-face band."
    if motion["brow"] > motion["mouth"] * 1.15:
        return "More pixel movement was measured in the upper-face band than the lower-face band."
    return "The upper- and lower-face bands showed a similar amount of pixel movement."


st.caption("LOCAL AI PROTOTYPE · MPI FACIAL EXPRESSION DATABASE")
st.title("Expression in Motion")
st.write(
    "A short sequence can show how a facial expression develops. This prototype reads several "
    "ordered images and makes one conversational-expression guess."
)

st.subheader("Why this demo is interesting")
selling = st.columns(3)
selling[0].markdown(
    '<div class="plain-card"><h3>Sequence, not snapshot</h3>'
    "It compares changes across several moments instead of judging one frozen photograph.</div>",
    unsafe_allow_html=True,
)
selling[1].markdown(
    '<div class="plain-card"><h3>Conversational signals</h3>'
    "It includes agreement, disagreement, confusion and thinking—not only basic emotion labels.</div>",
    unsafe_allow_html=True,
)
selling[2].markdown(
    '<div class="plain-card"><h3>Failures are visible</h3>'
    "It shows all nine scores and selected failure cases, revealing the gap between controlled data and new people.</div>",
    unsafe_allow_html=True,
)

st.info(
    "The valuable observation: the model can look strong on familiar controlled recordings and still fail "
    "on another person or ordinary photos. A large score does not guarantee a correct answer."
)

with st.sidebar:
    st.header("Choose an input")
    source = st.radio(
        "How do you want to test it?",
        ["Browse sample dataset", "Upload your photos", "Folder on this Mac"],
    )
    st.caption("All processing stays on this Mac. Nothing is uploaded to an external service.")
    st.divider()
    st.subheader("Live webcam version")
    st.write(
        "The webcam is a separate window. After a countdown it captures eight moments over three seconds "
        "and gives one result."
    )
    st.code("./run_demo.sh webcam", language="bash")
    st.caption("In its window: Space starts a capture; Q closes it.")

rows = [r for r in inventory() if r["actor"] != "Emotions6" and r["class"]]
selected = None
frames = None
frame_names = None
input_key = None

try:
    if source == "Browse sample dataset" and rows:
        c1, c2, c3 = st.columns(3)
        actor = c1.selectbox("Person", sorted({r["actor"] for r in rows}))
        candidates = [r for r in rows if r["actor"] == actor]
        expression = c2.selectbox("Recorded expression", sorted({r["source_expression"] for r in candidates}))
        candidates = [r for r in candidates if r["source_expression"] == expression]
        camera = c3.selectbox("Camera view", sorted({r["camera"] for r in candidates}))
        selected = next(r for r in candidates if r["camera"] == camera)
        paths = sample_sequence(folder_frames(ROOT / selected["folder"]))
        frames = read_frames(paths)
        frame_names = [path.name for path in paths]
        input_key = ("dataset", selected["folder"])
    elif source == "Upload your photos":
        st.write("Choose 2–8 images in order from the starting face to the developed expression.")
        uploads = st.file_uploader(
            "Select PNG or JPG images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if uploads:
            frames, frame_names = decode_uploads(uploads)
            input_key = ("uploads", tuple((item.name, item.size) for item in uploads))
    else:
        folder = st.text_input(
            "Folder path",
            value=str(Path.home() / "Downloads" / "samples"),
            help="The images must be PNG/JPG files directly inside this folder.",
        )
        if folder:
            paths = sample_sequence(folder_frames(folder))
            frames = read_frames(paths)
            frame_names = [path.name for path in paths]
            input_key = ("folder", str(Path(folder).expanduser()))
except (ValueError, OSError, cv2.error) as exc:
    st.error(f"Could not load the sequence: {exc}")

if frames:
    st.subheader("1. The ordered sequence")
    cols = st.columns(len(frames))
    for index, (column, frame, name) in enumerate(zip(cols, frames, frame_names)):
        column.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption=f"{index + 1}. {name}",
            width="stretch",
        )
    if len(frames) < 8:
        st.caption(
            f"You supplied {len(frames)} images. The last image is repeated internally until the model has eight inputs."
        )
    else:
        st.caption("Eight images are used in their displayed order.")
    if selected:
        st.caption(
            f"Known recording label: {selected['source_expression']} · "
            f"{selected['frame_count']} original frames · mapping: {selected['mapping']}"
        )

    if st.button("Analyse this sequence", type="primary"):
        with st.spinner("Reading the changes across the sequence…"):
            model = cached_model(str(DEFAULT_MODEL), DEFAULT_MODEL.stat().st_mtime)
            result = predict_frames(frames, model)
            motion = motion_metrics(frames)
            st.session_state["analysis"] = (input_key, result, motion)

    stored = st.session_state.get("analysis")
    if stored and stored[0] == input_key:
        _, result, motion = stored
        st.subheader("2. What the AI guessed")
        left_metric, right_metric = st.columns(2)
        left_metric.metric("Expression guess", result["label"])
        right_metric.metric("Top model score", f"{result['score']:.1%}")
        st.caption(
            "The score only ranks this model’s nine available choices. It is not accuracy, certainty, "
            "or proof of what a person really feels. The model has no neutral or unknown choice."
        )
        if result["tentative"]:
            st.warning("The leading choices are weak or close together, so treat this result as tentative.")
        if selected:
            if result["prediction"] == selected["class"]:
                st.success("For this recorded example, the guess matches the mapped dataset label.")
            else:
                st.warning(
                    f"The guess does not match the mapped label ({selected['class']}). "
                    "This is a useful failure example."
                )

        chart = pd.DataFrame(
            {"Expression": LABELS, "Model score": [result["probabilities"][item] for item in CLASSES]}
        ).set_index("Expression")
        st.bar_chart(chart, horizontal=True)

        st.subheader("3. Where visible movement occurred")
        st.write(
            "This second measurement compares pixel movement in two broad face bands. It runs separately "
            "from the AI classifier and does not explain why the AI chose an expression."
        )
        preview = region_preview(frames[0])
        region_col, summary_col = st.columns([2, 3])
        if preview is not None:
            region_col.image(preview, caption="Approximate bands measured for movement", width="stretch")
        else:
            region_col.info("No face was detected in the first image, so the movement bands are unavailable.")
        if motion:
            summary_col.write(motion_summary(motion))
            summary_col.write(
                "The number is average optical-flow magnitude: larger means more pixels moved. "
                "It cannot tell whether a brow moved up or down, and head movement or lighting can increase it."
            )
            movement = pd.DataFrame(
                {"Region": ["Upper-face band", "Lower-face band"],
                 "Movement": [motion["brow"], motion["mouth"]]}
            ).set_index("Region")
            summary_col.bar_chart(movement, horizontal=True)

        st.subheader("4. Which moments influenced this guess?")
        st.write(
            "The app can replace one input moment at a time with the first image. If the current guess becomes "
            "weaker, that moment influenced the score."
        )
        if st.button("Check frame influence"):
            model = cached_model(str(DEFAULT_MODEL), DEFAULT_MODEL.stat().st_mtime)
            sensitivity = temporal_sensitivity(frames, model)
            influence = pd.DataFrame(sensitivity).set_index("frame")
            influence.index = [f"Frame {number}" for number in influence.index]
            influence.columns = ["Change in top score"]
            st.bar_chart(influence)
            st.caption(
                "A positive bar means the model’s original top score fell when that frame was replaced. "
                "This is a behavior check, not proof of causal reasoning."
            )

        with st.expander("Technical details for the result"):
            st.write(f"Processing device: {result['device']}")
            st.write(f"Image preparation plus model calculation: {result['seconds']:.3f} seconds")
            st.write(
                "Preprocessing means resizing and normalizing the images, then subtracting the first frame. "
                "Inference means running those prepared images through the saved model."
            )
            st.write(
                "A checkpoint is the saved learned model weights—the model’s trained numerical parameters. "
                "This demo always uses the original checkpoint."
            )
            st.download_button(
                "Download result as JSON",
                json.dumps(result, indent=2),
                "prediction.json",
                "application/json",
            )

st.divider()
st.subheader("What testing taught me")
lesson_cols = st.columns(3)
lesson_cols[0].metric("Local sequences matching labels", "174 / 225")
lesson_cols[0].caption("Includes examples likely seen during training, so this is not a fair unseen-data accuracy.")
lesson_cols[1].metric("Held-aside actor folder", "14 / 45")
lesson_cols[1].caption("Performance fell sharply on Emotions5, showing weak generalization to another person.")
lesson_cols[2].metric("Face-crop experiment", "7 / 42")
lesson_cols[2].caption("A seemingly sensible change performed worse. Testing an idea matters more than assuming it helps.")
st.write(
    "**Main observation:** controlled recordings make the task easier. Different people, ordinary photos, head movement, "
    "lighting and unclear sequence boundaries make deployment much harder."
)

with st.expander("How the prototype works"):
    st.code(
        "ordered images → resize and normalize → subtract first image\n"
        "→ ResNet18 visual features → GRU sequence model → nine scores"
    )
    st.write(
        "ResNet18 describes each image. The GRU combines the ordered image descriptions. The highest of nine "
        "scores becomes the displayed guess."
    )

with st.expander("Limitations and terminology"):
    st.markdown(
        "- **Model score:** a ranking among nine choices, not measured certainty.\n"
        "- **Preprocessing:** preparing images before the model reads them.\n"
        "- **Inference:** asking the trained model for an output.\n"
        "- **Checkpoint:** a file containing saved learned weights.\n"
        "- **Webcam demo:** a separate live capture window using the same model.\n"
        "- **Upper/lower face movement:** independent pixel-motion measurements, not a neural-network explanation."
    )
    st.write(
        "The prototype has no neutral/unknown category, no calibrated confidence, no proven advantage over a "
        "static-image baseline, and no established real-world accuracy."
    )

st.caption(
    "MPI facial-expression database: Cunningham and colleagues; Kaulard et al. (2012). "
    "Local educational demonstration; do not redistribute the dataset."
)
