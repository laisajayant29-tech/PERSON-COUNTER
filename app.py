import os
import tempfile
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Person Counter", layout="wide")
st.title("YOLO Real-Time Unique Person Tracker")

# --- Sidebar Controls ---
st.sidebar.header("Settings")
source_type = st.sidebar.radio("Video Source", ["Webcam", "Upload Video"])
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.45, 0.05)
people_only = st.sidebar.checkbox("Detect People Only (COCO ID 0)", value=True)

# --- Live Metrics & Video Placeholders ---
col1, col2 = st.columns(2)
in_frame_metric = col1.empty()
unique_metric = col2.empty()
frame_window = st.empty()

in_frame_metric.metric("Currently in Frame", 0)
unique_metric.metric("Total Unique Counted", 0)


def run_tracking(video_source, stop_check):
    # Create a fresh model instance per run so track IDs reset cleanly to 1
    model = YOLO("yolo11n.pt")
    classes = [0] if people_only else None
    unique_ids = set()

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        st.error("Could not open the video source.")
        return

    try:
        while cap.isOpened() and stop_check():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(
                source=frame,
                conf=conf_threshold,
                classes=classes,
                persist=True,
                verbose=False,
            )

            annotated_bgr = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            current_count = 0
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.int().tolist()
                current_count = len(track_ids)
                unique_ids.update(track_ids)

            # Update dashboard metrics and video frame
            in_frame_metric.metric("Currently in Frame", current_count)
            unique_metric.metric("Total Unique Counted", len(unique_ids))
            frame_window.image(annotated_rgb, channels="RGB")
    finally:
        cap.release()


# --- Run Selected Mode ---
if source_type == "Webcam":
    run_webcam = st.sidebar.toggle("Start Webcam")
    if run_webcam:
        run_tracking(0, stop_check=lambda: True)
    else:
        st.info("Turn on **Start Webcam** in the sidebar to begin tracking.")

else:
    uploaded_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_file is not None and st.sidebar.button("Start Video Tracking"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name

        try:
            run_tracking(temp_path, stop_check=lambda: True)
            st.success("Video processing complete.")
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass
    elif uploaded_file is None:
        st.info("Upload a video file from the sidebar to run tracking.")