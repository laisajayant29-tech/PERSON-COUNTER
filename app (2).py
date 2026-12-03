import os
import tempfile

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO


st.set_page_config(page_title="YOLO Person Counter", layout="wide")
st.title("YOLO Real-Time Unique Person Tracker")

MODEL_PATH = "yolo11n.pt"


@st.cache_resource
def load_model():
    """Load the YOLO model once per app server."""
    return YOLO(MODEL_PATH)


class PersonTracker(VideoProcessorBase):
    """Processes browser webcam frames for Streamlit Cloud."""

    def __init__(self, confidence, people_only):
        self.model = load_model()
        self.confidence = confidence
        self.classes = [0] if people_only else None
        self.unique_ids = set()
        self.current_count = 0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        results = self.model.track(
            source=image,
            conf=self.confidence,
            classes=self.classes,
            persist=True,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()

        self.current_count = 0
        if result.boxes is not None and result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().tolist()
            self.current_count = len(track_ids)
            self.unique_ids.update(track_ids)

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def run_uploaded_video(video_path, confidence, people_only):
    """Process an uploaded video file frame by frame."""
    model = load_model()
    classes = [0] if people_only else None
    unique_ids = set()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        st.error("Could not open the uploaded video. Try an MP4, AVI, or MOV file.")
        return

    video_placeholder = st.empty()
    col1, col2 = st.columns(2)
    current_metric = col1.empty()
    unique_metric = col2.empty()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                source=frame,
                conf=confidence,
                classes=classes,
                persist=True,
                verbose=False,
            )
            result = results[0]
            annotated = result.plot()

            current_count = 0
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.int().cpu().tolist()
                current_count = len(ids)
                unique_ids.update(ids)

            current_metric.metric("Currently in Frame", current_count)
            unique_metric.metric("Total Unique Counted", len(unique_ids))
            video_placeholder.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
    finally:
        cap.release()


# Sidebar settings
st.sidebar.header("Settings")
source_type = st.sidebar.radio("Video Source", ["Webcam", "Upload Video"])
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.45,
    step=0.05,
)
people_only = st.sidebar.checkbox("Detect People Only (COCO ID 0)", value=True)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file '{MODEL_PATH}' was not found. Add yolo11n.pt "
        "to the root of your GitHub repository."
    )
    st.stop()

if source_type == "Webcam":
    st.info(
        "Allow camera permission in your browser when prompted. "
        "Webcam access on Streamlit Cloud uses your browser camera."
    )

    ctx = webrtc_streamer(
        key="person-counter-webcam",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: PersonTracker(
            confidence=conf_threshold,
            people_only=people_only,
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    @st.fragment(run_every="1s")
    def show_live_metrics():
        processor = ctx.video_processor
        col1, col2 = st.columns(2)
        if processor is not None:
            col1.metric("Currently in Frame", processor.current_count)
            col2.metric("Total Unique Counted", len(processor.unique_ids))
        else:
            col1.metric("Currently in Frame", 0)
            col2.metric("Total Unique Counted", 0)

    show_live_metrics()

else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov"]
    )
    if uploaded_file is not None and st.button("Start Video Tracking"):
        suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

            run_uploaded_video(temp_path, conf_threshold, people_only)
            st.success("Video processing complete.")
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
    elif uploaded_file is None:
        st.info("Upload a video file from the sidebar to run tracking.")
