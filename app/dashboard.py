import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import json
import hashlib

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="SmartPark | Parking Management",
    page_icon="P",
    layout="wide"
)
st.markdown("""
<style>

    /* Main content */
    .stApp {
        background-color: #F4F5F7;
    }

    .block-container {
        max-width: 1400px;
        padding-top: 2.5rem;
        padding-bottom: 2rem;
    }

    /* Typography */
    h1 {
        font-size: 30px !important;
        font-weight: 600 !important;
        letter-spacing: -0.3px;
    }

    h2 {
        font-size: 23px !important;
        font-weight: 600 !important;
    }

    h3 {
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #192735;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #E2E8F0 !important;
    }

    /* Statistics cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE1E6;
        border-radius: 8px;
        padding: 20px;
        box-shadow: none;
    }

    [data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: 600;
    }

    /* Upload area */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF;
        border: 1px dashed #AAB7C4;
        border-radius: 8px;
        padding: 25px;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 6px;
        font-weight: 500;
        border: 1px solid #CBD5E1;
    }

    /* Images */
    [data-testid="stImage"] img {
        border-radius: 6px;
    }

    [data-testid="stSidebar"] hr { border-color: #415365; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #B9C5D1 !important; }
    [data-testid="stHeader"] { background: #F4F5F7; }

    /* Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    .stDeployButton {
        display: none;
    }

</style>
""", unsafe_allow_html=True)

from importlib import reload
from inspect import signature
from src import space_detection, automatic_inference

# Community Cloud can refresh the dashboard while retaining older imports.
# Refresh dependencies in order only when upgrading from the V3-only API.
if "specialist" not in signature(space_detection.detect_spaces).parameters:
    reload(space_detection)
if ("specialist" not in signature(automatic_inference.analyze_automatic).parameters
        or automatic_inference.detect_spaces is not space_detection.detect_spaces):
    reload(automatic_inference)
analyze_automatic = automatic_inference.analyze_automatic


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def initialize_models():

    from ultralytics import YOLO
    import tensorflow as tf

    detector_path = ROOT / "models" / "smartpark_yolo_v3.pt"
    specialist_path = ROOT / "models" / "acpds_specialist.pt"
    classifier_path = ROOT / "models" / "smartpark_cnn_v3.keras"
    for path in (detector_path, classifier_path, specialist_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    return YOLO(str(detector_path)), YOLO(str(specialist_path)), tf.keras.models.load_model(
        str(classifier_path), compile=False
    )


try:
    yolo_model, specialist, cnn_model = initialize_models()
except Exception as error:
    st.error(f"Unable to load V3 models: {error}")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("SmartPark")

st.sidebar.caption("Parking Management System")

st.sidebar.caption("System operational")

page = st.sidebar.radio(
    "Navigation",
    [
        "Parking Analysis",
        "Overview",
        "Model Evaluation",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Models**")
st.sidebar.write("YOLO11n-OBB V3 + ACPDS specialist")
st.sidebar.write("Custom CNN V3")

st.sidebar.divider()

st.sidebar.caption("SmartPark / v3.0")


# ==========================================
# STATISTICS
# ==========================================

def display_statistics(stats):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detected Spaces",
        stats["total"]
    )

    col2.metric(
        "Available",
        stats["available"]
    )

    col3.metric(
        "Occupied",
        stats["occupied"]
    )

    rate = stats["occupancy_rate"]

    col4.metric(
        "Detected Occupancy Rate",
        f"{rate:.2f}%" if rate is not None
        else "N/A"
    )


# ==========================================
# AUTOMATIC DETECTION PAGE
# ==========================================

if page == "Parking Analysis":

    st.caption("Workspace / Parking analysis")
    st.title("Parking Analysis")

    st.write(
        "Upload a photograph to analyze parking occupancy."
    )

    uploaded_image = st.file_uploader(
        "Parking photograph",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        file_bytes = uploaded_image.getvalue()

        image_array = np.frombuffer(
            file_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Invalid image file.")
            st.stop()

        image_id = "v3-specialist:" + hashlib.sha256(
            file_bytes
        ).hexdigest()

        previous_result = st.session_state.get(
            "automatic_result"
        )

        # Automatically analyze new photographs
        if (
            previous_result is None
            or previous_result["image_id"] != image_id
        ):

            try:

                with st.spinner(
                    "Processing photograph..."
                ):

                    output, stats, details = (
                        analyze_automatic(
                            image,
                            yolo_model,
                            cnn_model, specialist=specialist
                        )
                    )

                    st.session_state[
                        "automatic_result"
                    ] = {
                        "image_id": image_id,
                        "output": output,
                        "stats": stats,
                        "details": details
                    }

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

                st.stop()

        result = st.session_state[
            "automatic_result"
        ]

        output = result["output"]
        stats = result["stats"]
        details = result["details"]

        if stats["total"] > 0:

            st.success("Analysis complete.")

        else:

            st.warning(
                "No parking spaces detected. "
                "Try another photograph."
            )

        st.subheader("Parking Statistics")

        display_statistics(stats)

        st.caption(
            f'Processing time: '
            f'{stats["processing_time"]:.3f} seconds'
        )

        if stats["occupancy_rate"] is not None:

            st.progress(
                stats["occupancy_rate"] / 100
            )

        st.divider()

        # Original and detected images
        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original photograph")

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )

        with col2:

            st.subheader("Detection result")

            st.image(
                cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )

        st.caption(
            "Green: Available | Red: Occupied"
        )

        if stats["total"] > 0:

            st.divider()

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Occupancy Distribution")

                fig, ax = plt.subplots()

                ax.pie(
                    [
                        stats["available"],
                        stats["occupied"]
                    ],
                    labels=["Available", "Occupied"],
                    colors=["#39835b", "#b94e4e"],
                    autopct="%1.1f%%",
                    startangle=90,
                    wedgeprops={"width": 0.45}
                )

                st.pyplot(fig)

                plt.close(fig)

            with col2:

                st.subheader("Parking Space Details")

                df = pd.DataFrame(details)

                status_filter = st.selectbox(
                    "Filter spaces",
                    ["All", "Available", "Occupied"]
                )

                filtered_df = df

                if status_filter != "All":

                    filtered_df = df[
                        df["Status"] == status_filter
                    ]

                st.dataframe(
                    filtered_df,
                    hide_index=True
                )

            st.divider()

            st.subheader("Download Results")

            success, encoded_image = cv2.imencode(
                ".jpg",
                output
            )

            col1, col2 = st.columns(2)

            if success:

                col1.download_button(
                    "Download Annotated Image",
                    data=encoded_image.tobytes(),
                    file_name="smartpark_result.jpg",
                    mime="image/jpeg"
                )

            col2.download_button(
                "Download CSV Report",
                data=df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="parking_report.csv",
                mime="text/csv"
            )

        st.caption(
            "Statistics refer only to detected spaces. "
            "Spaces missed by the detector are not included; counts are estimates."
        )

    else:

        st.subheader("Analysis summary")
        for col, label in zip(st.columns(4), ["Detected Spaces", "Available", "Occupied", "Detected Occupancy Rate"]):
            col.metric(label, "—")
        st.caption("Results appear here after a photograph is uploaded.")


# ==========================================
# OVERVIEW PAGE
# ==========================================

elif page == "Overview":

    st.title("SmartPark")

    st.subheader(
        "Automatic Parking Management System"
    )

    st.write(
        "An intelligent parking detection system "
        "combining YOLO and a custom CNN."
    )

    st.caption("Version 3 | PKLot and ACPDS")
    col1, col2 = st.columns(2)
    col1.metric("PKLot CNN accuracy", "99.73%")
    col2.metric("PKLot YOLO mAP50", "98.98%")
    col1, col2 = st.columns(2)
    col1.metric("ACPDS CNN accuracy", "94.43%")
    col2.metric("ACPDS YOLO mAP50", "55.22%")
    st.caption("Original V3 benchmarks. The live detector also uses an ACPDS specialist for difficult views.")
    st.info("Upload a photograph on the Parking Analysis page to run the detection and classification models.")


# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Evaluation":
    st.title("Model Evaluation")
    dataset = st.selectbox("Test dataset", ["PKLot", "ACPDS"])
    st.caption("The tables below compare the original V2 and V3 models. They exclude the additional ACPDS specialist.")
    st.header("Custom CNN")
    cnn_path = ROOT / "results" / "cnn_v3_test_metrics.json"
    yolo_path = ROOT / "results" / "yolo_v3_test_metrics.json"

    def show_comparison(old, new, fields):
        rows = []
        for key, label in fields:
            before, after = old[key] * 100, new[key] * 100
            rows.append({"Metric": label, "V2": f"{before:.2f}%",
                         "V3": f"{after:.2f}%", "Change (pp)": f"{after-before:+.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if cnn_path.exists():
        try:
            cnn = json.loads(cnn_path.read_text(encoding="utf-8"))["results"][dataset]
            show_comparison(cnn["V2"], cnn["V3"], [
                ("accuracy", "Accuracy"), ("precision_occupied", "Occupied precision"),
                ("recall_occupied", "Occupied recall"), ("f1_score_occupied", "Occupied F1-score")])
            st.caption("Classification on known parking-space crops.")
            st.write("False available predictions:", cnn["V3"]["false_available"])
            st.write("False occupied predictions:", cnn["V3"]["false_occupied"])
        except (ValueError, KeyError, TypeError, OSError) as error:
            st.warning(f"CNN metrics could not be read: {error}")
    else:
        st.warning("CNN evaluation file is missing.")
    matrix = ROOT / "results" / "cnn_v3_confusion_comparison.png"
    if matrix.exists():
        st.image(str(matrix), width="stretch")
    st.divider()
    st.header("YOLO11n-OBB")
    if yolo_path.exists():
        try:
            yolo = json.loads(yolo_path.read_text(encoding="utf-8"))["results"][dataset]
            show_comparison(yolo["baseline_v2"], yolo["improved_v3"], [
                ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-score"),
                ("mAP50", "mAP50"), ("mAP75", "mAP75"), ("mAP50_95", "mAP50-95")])
        except (ValueError, KeyError, TypeError, OSError) as error:
            st.warning(f"YOLO metrics could not be read: {error}")
    else:
        st.warning("YOLO evaluation file is missing.")
    with st.expander("Training curves"):
        for path in [ROOT / "results" / "cnn_v3_training_curves.png",
                     ROOT / "results" / "yolo" / "parking_space_detector_v3" / "results.png"]:
            if path.exists():
                st.image(str(path), width="stretch")
    st.info("Individual model metrics are not overall application accuracy. ACPDS detector recall is 47.84% at the reported evaluation operating point. Dashboard thresholds may differ.")


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About SmartPark")

    st.write(
        "Automatic parking occupancy detection "
        "using deep learning and computer vision."
    )

    st.subheader("System Architecture")

    st.code("""
Parking Photograph
        |
YOLO11n-OBB V3
        |
Automatic Space Localization
        |
OpenCV Perspective Transformation
        |
Custom CNN V3 Classification
        |
Parking Statistics
        |
Streamlit Dashboard
    """, language="text")

    st.subheader("Technologies")

    st.write("""
    - Python
    - TensorFlow
    - Keras
    - PyTorch
    - YOLO
    - OpenCV
    - Streamlit
    - PKLot and ACPDS datasets
    """)

    st.subheader("Limitations")

    st.warning(
        "Detection accuracy depends on camera angle, "
        "image quality and parking layout. "
        "Unfamiliar parking lots may produce "
        "inaccurate predictions."
    )
