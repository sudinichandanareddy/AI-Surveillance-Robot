import streamlit as st
import cv2
import av
import os
import csv
import threading
import tempfile

from datetime import datetime

from ultralytics import YOLO

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Surveillance Robot",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# FOLDERS
# ============================================================

SNAPSHOT_FOLDER = "snapshots"

os.makedirs(
    SNAPSHOT_FOLDER,
    exist_ok=True
)


INCIDENT_CSV = os.path.join(
    SNAPSHOT_FOLDER,
    "incident_report.csv"
)


# ============================================================
# THREAD LOCK
# ============================================================

incident_lock = threading.Lock()


# ============================================================
# INITIALIZE CSV
# ============================================================

def initialize_csv():

    if not os.path.exists(INCIDENT_CSV):

        with open(
            INCIDENT_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Time",
                "Object",
                "Tracking ID",
                "Confidence",
                "Action",
                "Evidence"
            ])


initialize_csv()


# ============================================================
# PAGE CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #6b7280;
        margin-bottom: 25px;
    }

    .incident-box {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return YOLO(
        "yolov8n.pt"
    )


model = load_model()


# ============================================================
# SECURITY PROFILES
# ============================================================

SECURITY_PROFILES = {

    "Perimeter Security": {

        "objects": [
            "person"
        ],

        "description":
            "Monitors people entering the surveillance area."
    },

    "Vehicle Intrusion": {

        "objects": [
            "car",
            "motorcycle",
            "truck"
        ],

        "description":
            "Monitors vehicles entering the surveillance area."
    },

    "Unattended Objects": {

        "objects": [
            "backpack",
            "suitcase",
            "handbag"
        ],

        "description":
            "Monitors potentially unattended objects."
    },

    "All Objects (YOLO)": {

        "objects": None,

        "description":
            "Displays all objects supported by YOLOv8."
    }
}


# ============================================================
# SESSION STATE
# ============================================================

if "security_incident_detected" not in st.session_state:

    st.session_state.security_incident_detected = False


if "current_incidents" not in st.session_state:

    st.session_state.current_incidents = []


# ============================================================
# INCIDENT FUNCTIONS
# ============================================================

def create_incident(
    frame,
    object_name,
    tracking_id,
    confidence_value
):

    timestamp = datetime.now()

    time_string = timestamp.strftime(
        "%H:%M:%S"
    )

    file_timestamp = timestamp.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    tracking_text = (

        f"#{tracking_id}"

        if tracking_id is not None

        else "N/A"
    )


    # --------------------------------------------------------
    # SNAPSHOT NAME
    # --------------------------------------------------------

    snapshot_name = (

        f"snapshot_"
        f"{file_timestamp}_"
        f"{object_name}_"
        f"{tracking_text.replace('#', 'ID')}.jpg"
    )


    snapshot_path = os.path.join(

        SNAPSHOT_FOLDER,

        snapshot_name

    )


    # --------------------------------------------------------
    # SAVE SNAPSHOT
    # --------------------------------------------------------

    cv2.imwrite(

        snapshot_path,

        frame

    )


    # --------------------------------------------------------
    # INCIDENT RECORD
    # --------------------------------------------------------

    incident = {

        "Time":
            time_string,

        "Object":
            object_name.title(),

        "Tracking ID":
            tracking_text,

        "Confidence":
            f"{confidence_value:.0%}",

        "Action":
            "Restricted Zone Intrusion",

        "Evidence":
            snapshot_name

    }


    # --------------------------------------------------------
    # WRITE TO CSV
    # --------------------------------------------------------

    with incident_lock:

        with open(

            INCIDENT_CSV,

            "a",

            newline="",

            encoding="utf-8"

        ) as file:

            writer = csv.writer(
                file
            )

            writer.writerow([

                incident["Time"],

                incident["Object"],

                incident["Tracking ID"],

                incident["Confidence"],

                incident["Action"],

                incident["Evidence"]

            ])


    return incident


# ============================================================
# DRAW NORMAL YOLO DETECTIONS
# ============================================================

def draw_detections(

    frame,

    result,

    selected_objects

):

    output = frame.copy()

    detection_count = 0


    if result.boxes is None:

        return output, detection_count


    for box in result.boxes:


        class_id = int(
            box.cls[0]
        )


        class_name = model.names[
            class_id
        ]


        confidence_value = float(
            box.conf[0]
        )


        # ----------------------------------------------------
        # FILTER
        # ----------------------------------------------------

        if (

            selected_objects is not None

            and

            class_name
            not in selected_objects

        ):

            continue


        detection_count += 1


        # ----------------------------------------------------
        # BOX
        # ----------------------------------------------------

        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]

        )


        # ----------------------------------------------------
        # TRACKING ID
        # ----------------------------------------------------

        tracking_id = None


        if box.id is not None:

            tracking_id = int(
                box.id[0]
            )


        # ----------------------------------------------------
        # LABEL
        # ----------------------------------------------------

        if tracking_id is not None:

            label = (

                f"{class_name.title()} "
                f"#{tracking_id} "
                f"{confidence_value:.0%}"

            )

        else:

            label = (

                f"{class_name.title()} "
                f"{confidence_value:.0%}"

            )


        # ----------------------------------------------------
        # GREEN BOX
        # ----------------------------------------------------

        cv2.rectangle(

            output,

            (x1, y1),

            (x2, y2),

            (0, 255, 0),

            3

        )


        # ----------------------------------------------------
        # TEXT SIZE
        # ----------------------------------------------------

        text_size = cv2.getTextSize(

            label,

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            2

        )[0]


        text_width = text_size[0]

        text_height = text_size[1]


        label_y = max(

            y1,

            text_height + 12

        )


        # ----------------------------------------------------
        # LABEL BACKGROUND
        # ----------------------------------------------------

        cv2.rectangle(

            output,

            (

                x1,

                label_y - text_height - 12

            ),

            (

                x1 + text_width + 12,

                label_y

            ),

            (0, 255, 0),

            -1

        )


        # ----------------------------------------------------
        # LABEL
        # ----------------------------------------------------

        cv2.putText(

            output,

            label,

            (

                x1 + 6,

                label_y - 6

            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 0, 0),

            2,

            cv2.LINE_AA

        )


    return output, detection_count


# ============================================================
# RESTRICTED ZONE
# ============================================================

def process_restricted_zone(

    frame,

    result,

    selected_objects,

    zone_enabled,

    previous_inside,

    triggered_events

):

    output = frame.copy()

    zone_entries = []


    # --------------------------------------------------------
    # IF DISABLED
    # --------------------------------------------------------

    if not zone_enabled:

        return (

            output,

            zone_entries,

            previous_inside,

            triggered_events

        )


    # --------------------------------------------------------
    # FRAME SIZE
    # --------------------------------------------------------

    frame_height, frame_width = output.shape[:2]


    # --------------------------------------------------------
    # ZONE PIXELS
    # --------------------------------------------------------

    left = int(

        frame_width
        * st.session_state.zone_left
        / 100

    )


    top = int(

        frame_height
        * st.session_state.zone_top
        / 100

    )


    right = int(

        frame_width
        * (
            st.session_state.zone_left
            + st.session_state.zone_width
        )
        / 100

    )


    bottom = int(

        frame_height
        * (
            st.session_state.zone_top
            + st.session_state.zone_height
        )
        / 100

    )


    right = min(

        right,

        frame_width - 1

    )


    bottom = min(

        bottom,

        frame_height - 1

    )


    # --------------------------------------------------------
    # DRAW ZONE
    # --------------------------------------------------------

    cv2.rectangle(

        output,

        (left, top),

        (right, bottom),

        (0, 0, 255),

        3

    )


    cv2.putText(

        output,

        "RESTRICTED ZONE",

        (

            left,

            max(
                top - 10,
                25
            )

        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.75,

        (0, 0, 255),

        2,

        cv2.LINE_AA

    )


    # --------------------------------------------------------
    # NO BOXES
    # --------------------------------------------------------

    if result.boxes is None:

        draw_zone_status(

            output,

            False

        )

        return (

            output,

            zone_entries,

            previous_inside,

            triggered_events

        )


    # ========================================================
    # PROCESS OBJECTS
    # ========================================================

    for box in result.boxes:


        class_id = int(
            box.cls[0]
        )


        class_name = model.names[
            class_id
        ]


        confidence_value = float(
            box.conf[0]
        )


        # ----------------------------------------------------
        # PROFILE FILTER
        # ----------------------------------------------------

        if (

            selected_objects is not None

            and

            class_name
            not in selected_objects

        ):

            continue


        # ----------------------------------------------------
        # BOX
        # ----------------------------------------------------

        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]

        )


        # ----------------------------------------------------
        # CENTER
        # ----------------------------------------------------

        center_x = int(

            (x1 + x2) / 2

        )


        center_y = int(

            (y1 + y2) / 2

        )


        # ----------------------------------------------------
        # TRACK ID
        # ----------------------------------------------------

        tracking_id = None


        if box.id is not None:

            tracking_id = int(
                box.id[0]
            )


        # ----------------------------------------------------
        # UNIQUE OBJECT KEY
        # ----------------------------------------------------

        if tracking_id is not None:

            object_key = (

                f"{class_name}_"
                f"{tracking_id}"

            )

        else:

            object_key = class_name


        # ----------------------------------------------------
        # INSIDE ZONE?
        # ----------------------------------------------------

        inside_zone = (

            left
            <= center_x
            <= right

            and

            top
            <= center_y
            <= bottom

        )


        # ----------------------------------------------------
        # PREVIOUS STATE
        # ----------------------------------------------------

        was_inside = previous_inside.get(

            object_key,

            False

        )


        # ====================================================
        # OBJECT ENTERED ZONE
        # ====================================================

        if inside_zone and not was_inside:


            # ------------------------------------------------
            # MARK EVENT
            # ------------------------------------------------

            zone_entries.append({

                "object_name":
                    class_name,

                "tracking_id":
                    tracking_id,

                "confidence":
                    confidence_value,

                "box":
                    (x1, y1, x2, y2)

            })


            # ------------------------------------------------
            # UNIQUE EVENT MEMORY
            # ------------------------------------------------

            triggered_events.add(

                object_key

            )


        # ----------------------------------------------------
        # UPDATE STATE
        # ----------------------------------------------------

        previous_inside[
            object_key
        ] = inside_zone


        # ====================================================
        # DRAW OBJECT INSIDE ZONE
        # ====================================================

        if inside_zone:


            if tracking_id is not None:

                intrusion_label = (

                    f"{class_name.title()} "
                    f"#{tracking_id} "
                    f"{confidence_value:.0%}"

                )

            else:

                intrusion_label = (

                    f"{class_name.title()} "
                    f"{confidence_value:.0%}"

                )


            # ------------------------------------------------
            # RED BOX
            # ------------------------------------------------

            cv2.rectangle(

                output,

                (x1, y1),

                (x2, y2),

                (0, 0, 255),

                4

            )


            # ------------------------------------------------
            # INTRUSION LABEL
            # ------------------------------------------------

            cv2.putText(

                output,

                "INTRUSION: "
                + intrusion_label,

                (

                    x1,

                    max(
                        y1 - 10,
                        25
                    )

                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                (0, 0, 255),

                2,

                cv2.LINE_AA

            )


            # ------------------------------------------------
            # CENTER
            # ------------------------------------------------

            cv2.circle(

                output,

                (
                    center_x,
                    center_y
                ),

                7,

                (0, 0, 255),

                -1

            )


    # --------------------------------------------------------
    # CURRENT ZONE STATUS
    # --------------------------------------------------------

    current_intrusion = any(

        previous_inside.values()

    )


    draw_zone_status(

        output,

        current_intrusion

    )


    return (

        output,

        zone_entries,

        previous_inside,

        triggered_events

    )


# ============================================================
# ZONE STATUS
# ============================================================

def draw_zone_status(

    frame,

    intrusion

):

    if intrusion:


        cv2.rectangle(

            frame,

            (0, 45),

            (350, 90),

            (0, 0, 180),

            -1

        )


        cv2.putText(

            frame,

            "INTRUSION DETECTED",

            (12, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2,

            cv2.LINE_AA

        )


    else:


        cv2.rectangle(

            frame,

            (0, 45),

            (260, 90),

            (0, 110, 0),

            -1

        )


        cv2.putText(

            frame,

            "ZONE SECURE",

            (12, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2,

            cv2.LINE_AA

        )


# ============================================================
# LIVE CAMERA PROCESSOR
# ============================================================

class SurveillanceProcessor:


    def __init__(self):

        self.previous_inside = {}

        self.triggered_events = set()


    def recv(self, frame):


        # ----------------------------------------------------
        # CONVERT
        # ----------------------------------------------------

        img = frame.to_ndarray(

            format="bgr24"

        )


        # ----------------------------------------------------
        # YOLO TRACKING
        # ----------------------------------------------------

        results = model.track(

            img,

            persist=True,

            tracker="bytetrack.yaml",

            conf=st.session_state.confidence,

            verbose=False

        )


        result = results[0]


        # ----------------------------------------------------
        # NORMAL YOLO DETECTION
        # ----------------------------------------------------

        output, detection_count = draw_detections(

            img,

            result,

            st.session_state.profile_objects

        )


        # ----------------------------------------------------
        # RESTRICTED ZONE
        # ----------------------------------------------------

        (

            output,

            zone_entries,

            self.previous_inside,

            self.triggered_events

        ) = process_restricted_zone(

            output,

            result,

            st.session_state.profile_objects,

            st.session_state.zone_enabled,

            self.previous_inside,

            self.triggered_events

        )


        # ====================================================
        # CREATE INCIDENTS
        # ====================================================

        for entry in zone_entries:


            incident = create_incident(

                output,

                entry["object_name"],

                entry["tracking_id"],

                entry["confidence"]

            )


            # ------------------------------------------------
            # STORE LATEST INCIDENT
            # ------------------------------------------------

            st.session_state.current_incidents.append(

                incident

            )


            # ------------------------------------------------
            # SECURITY FLAG
            # ------------------------------------------------

            st.session_state.security_incident_detected = True


        # ----------------------------------------------------
        # TOP BAR
        # ----------------------------------------------------

        cv2.rectangle(

            output,

            (0, 0),

            (
                output.shape[1],
                42
            ),

            (25, 25, 25),

            -1

        )


        cv2.putText(

            output,

            (
                "AI SURVEILLANCE | "
                f"{st.session_state.security_profile} | "
                f"Objects: {detection_count}"
            ),

            (15, 29),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2,

            cv2.LINE_AA

        )


        # ----------------------------------------------------
        # RETURN
        # ----------------------------------------------------

        return av.VideoFrame.from_ndarray(

            output,

            format="bgr24"

        )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "🛡️ Security Controls"
)


# ============================================================
# SECURITY PROFILE
# ============================================================

security_profile = st.sidebar.selectbox(

    "Security Profile",

    list(
        SECURITY_PROFILES.keys()
    )

)


profile_objects = SECURITY_PROFILES[
    security_profile
]["objects"]


profile_description = SECURITY_PROFILES[
    security_profile
]["description"]


# Store values for camera processor

st.session_state.security_profile = (
    security_profile
)


st.session_state.profile_objects = (
    profile_objects
)


st.sidebar.caption(

    profile_description

)


# ============================================================
# CONFIDENCE
# ============================================================

confidence = st.sidebar.slider(

    "Detection Confidence",

    min_value=0.10,

    max_value=0.95,

    value=0.50,

    step=0.05

)


st.session_state.confidence = confidence


# ============================================================
# LOITERING
# ============================================================

loitering_time = st.sidebar.slider(

    "Loitering Threshold (seconds)",

    min_value=1,

    max_value=30,

    value=5

)


# ============================================================
# VOICE TOGGLE
# ============================================================

voice_alerts = st.sidebar.toggle(

    "🔊 Voice Alerts",

    value=True

)


st.session_state.voice_alerts = (
    voice_alerts
)


st.sidebar.divider()


# ============================================================
# RESTRICTED ZONE
# ============================================================

st.sidebar.subheader(

    "🔴 Restricted Zone"

)


zone_enabled = st.sidebar.toggle(

    "Enable Restricted Zone",

    value=True

)


zone_left = st.sidebar.slider(

    "Zone Left (%)",

    0,

    80,

    25

)


zone_top = st.sidebar.slider(

    "Zone Top (%)",

    0,

    80,

    25

)


zone_width = st.sidebar.slider(

    "Zone Width (%)",

    10,

    80,

    50

)


zone_height = st.sidebar.slider(

    "Zone Height (%)",

    10,

    70,

    50

)


# Store zone settings

st.session_state.zone_enabled = (
    zone_enabled
)

st.session_state.zone_left = (
    zone_left
)

st.session_state.zone_top = (
    zone_top
)

st.session_state.zone_width = (
    zone_width
)

st.session_state.zone_height = (
    zone_height
)


# ============================================================
# TITLE
# ============================================================

st.markdown(

    '<div class="main-title">'
    '🤖 AI Surveillance Robot'
    '</div>',

    unsafe_allow_html=True

)


st.markdown(

    '<div class="subtitle">'
    'Intelligent Real-Time Security Monitoring using YOLOv8'
    '</div>',

    unsafe_allow_html=True

)


st.divider()


# ============================================================
# SYSTEM STATUS
# ============================================================

st.subheader(

    "System Status"

)


status1, status2, status3, status4 = st.columns(4)


with status1:

    st.success(
        "🟢 YOLOv8 ACTIVE"
    )


with status2:

    st.success(
        "🟢 ByteTrack READY"
    )


with status3:

    if voice_alerts:

        st.success(
            "🟢 Voice Alerts ON"
        )

    else:

        st.warning(
            "🟡 Voice Alerts OFF"
        )


with status4:

    if st.session_state.security_incident_detected:

        st.error(
            "🔴 SECURITY EVENT"
        )

    else:

        st.info(
            "🔵 SYSTEM SECURE"
        )


st.divider()


# ============================================================
# SURVEILLANCE MODE
# ============================================================

st.subheader(

    "📡 Surveillance Mode"

)


mode = st.radio(

    "Choose surveillance source:",

    [

        "📹 Live Camera",

        "🎥 Video Upload"

    ],

    horizontal=True

)


# ============================================================
# LIVE CAMERA
# ============================================================

if mode == "📹 Live Camera":


    st.subheader(

        "📹 Live Surveillance"

    )


    st.caption(

        "Click START and allow browser camera access."

    )


    webrtc_streamer(

        key="ai-surveillance-camera",

        mode=WebRtcMode.SENDRECV,

        video_processor_factory=
            SurveillanceProcessor,

        media_stream_constraints={

            "video": True,

            "audio": False

        },

        async_processing=True

    )


# ============================================================
# VIDEO UPLOAD
# ============================================================

else:


    st.subheader(

        "🎥 Video Surveillance"

    )


    st.write(

        "Upload a recorded surveillance video "
        "for YOLOv8 detection and restricted-zone analysis."

    )


    uploaded_video = st.file_uploader(

        "Choose a surveillance video",

        type=[

            "mp4",
            "avi",
            "mov",
            "mkv"

        ]

    )


    # --------------------------------------------------------
    # FRAME SKIP
    # --------------------------------------------------------

    frame_skip = st.slider(

        "Frame Processing Interval",

        min_value=1,

        max_value=5,

        value=3

    )


    if uploaded_video is not None:


        # ----------------------------------------------------
        # TEMP FILE
        # ----------------------------------------------------

        suffix = os.path.splitext(

            uploaded_video.name

        )[1]


        temp_file = tempfile.NamedTemporaryFile(

            delete=False,

            suffix=suffix

        )


        temp_file.write(

            uploaded_video.read()

        )


        temp_file.close()


        st.success(

            f"Video loaded: "
            f"{uploaded_video.name}"

        )


        # ----------------------------------------------------
        # OPEN VIDEO
        # ----------------------------------------------------

        cap = cv2.VideoCapture(

            temp_file.name

        )


        total_frames = int(

            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

        )


        fps = cap.get(

            cv2.CAP_PROP_FPS

        )


        width = int(

            cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )

        )


        height = int(

            cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )

        )


        # ----------------------------------------------------
        # VIDEO INFO
        # ----------------------------------------------------

        c1, c2, c3, c4 = st.columns(4)


        with c1:

            st.metric(

                "Resolution",

                f"{width} × {height}"

            )


        with c2:

            st.metric(

                "FPS",

                f"{fps:.1f}"

            )


        with c3:

            st.metric(

                "Total Frames",

                total_frames

            )


        with c4:

            st.metric(

                "Processing",

                f"1/{frame_skip}"

            )


        st.divider()


        # ----------------------------------------------------
        # ANALYZE
        # ----------------------------------------------------

        analyze = st.button(

            "▶ Analyze Uploaded Video",

            type="primary",

            use_container_width=True

        )


        if analyze:


            # Reset previous video incident state

            st.session_state.security_incident_detected = False

            st.session_state.current_incidents = []


            previous_inside = {}

            triggered_events = set()


            video_placeholder = st.empty()

            progress_bar = st.progress(
                0
            )

            status_placeholder = st.empty()

            incident_placeholder = st.empty()


            frame_number = 0

            detection_counts = {}

            total_intrusion_events = 0


            # =================================================
            # PROCESS VIDEO
            # =================================================

            while True:


                ret, frame = cap.read()


                if not ret:

                    break


                frame_number += 1


                # ------------------------------------------------
                # FRAME SKIP
                # ------------------------------------------------

                if (

                    frame_number
                    % frame_skip
                    != 0

                ):

                    continue


                # ------------------------------------------------
                # YOLO
                # ------------------------------------------------

                results = model.track(

                    frame,

                    persist=True,

                    tracker="bytetrack.yaml",

                    conf=confidence,

                    verbose=False

                )


                result = results[0]


                # ------------------------------------------------
                # NORMAL DETECTION
                # ------------------------------------------------

                output, detection_count = draw_detections(

                    frame,

                    result,

                    profile_objects

                )


                # ------------------------------------------------
                # RESTRICTED ZONE
                # ------------------------------------------------

                (

                    output,

                    zone_entries,

                    previous_inside,

                    triggered_events

                ) = process_restricted_zone(

                    output,

                    result,

                    profile_objects,

                    zone_enabled,

                    previous_inside,

                    triggered_events

                )


                # =================================================
                # CREATE INCIDENTS
                # =================================================

                for entry in zone_entries:


                    incident = create_incident(

                        output,

                        entry["object_name"],

                        entry["tracking_id"],

                        entry["confidence"]

                    )


                    total_intrusion_events += 1


                    st.session_state.security_incident_detected = True


                    st.session_state.current_incidents.append(

                        incident

                    )


                # ------------------------------------------------
                # CURRENT STATUS
                # ------------------------------------------------

                if zone_entries:


                    incident_placeholder.error(

                        "🚨 SECURITY INCIDENT — "
                        f"{len(zone_entries)} "
                        "object entered restricted zone"

                    )

                elif any(
                    previous_inside.values()
                ):

                    incident_placeholder.warning(

                        "🟠 Object currently inside "
                        "restricted zone"

                    )

                else:

                    incident_placeholder.success(

                        "🟢 Current frame: "
                        "Restricted zone secure"

                    )


                # ------------------------------------------------
                # OBJECT COUNTS
                # ------------------------------------------------

                if result.boxes is not None:


                    for box in result.boxes:


                        class_id = int(

                            box.cls[0]

                        )


                        class_name = model.names[

                            class_id

                        ]


                        if (

                            profile_objects is not None

                            and

                            class_name
                            not in profile_objects

                        ):

                            continue


                        detection_counts[

                            class_name

                        ] = (

                            detection_counts.get(

                                class_name,

                                0

                            ) + 1

                        )


                # ------------------------------------------------
                # TOP BAR
                # ------------------------------------------------

                cv2.rectangle(

                    output,

                    (0, 0),

                    (
                        output.shape[1],
                        42
                    ),

                    (25, 25, 25),

                    -1

                )


                cv2.putText(

                    output,

                    (
                        "AI SURVEILLANCE | "
                        f"{security_profile} | "
                        f"Objects: "
                        f"{detection_count}"
                    ),

                    (15, 29),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.65,

                    (255, 255, 255),

                    2,

                    cv2.LINE_AA

                )


                # ------------------------------------------------
                # DISPLAY
                # ------------------------------------------------

                output_rgb = cv2.cvtColor(

                    output,

                    cv2.COLOR_BGR2RGB

                )


                video_placeholder.image(

                    output_rgb,

                    channels="RGB",

                    use_container_width=True

                )


                # ------------------------------------------------
                # PROGRESS
                # ------------------------------------------------

                progress = min(

                    frame_number
                    / max(
                        total_frames,
                        1
                    ),

                    1.0

                )


                progress_bar.progress(

                    progress

                )


                status_placeholder.write(

                    f"Processing frame "
                    f"{frame_number} / "
                    f"{total_frames}"

                )


            # =================================================
            # VIDEO COMPLETE
            # =================================================

            cap.release()


            progress_bar.progress(

                1.0

            )


            status_placeholder.success(

                "✅ Video analysis completed."

            )


            # =================================================
            # FINAL SECURITY STATUS
            # =================================================

            st.divider()


            st.subheader(

                "🛡️ Final Security Status"

            )


            if st.session_state.security_incident_detected:


                st.error(

                    "🔴 INSECURE — "
                    "RESTRICTED-ZONE INTRUSION DETECTED"

                )


                st.write(

                    "At least one monitored object "
                    "entered the restricted zone "
                    "during the video."

                )


            else:


                st.success(

                    "🟢 SECURE — "
                    "NO RESTRICTED-ZONE INTRUSION DETECTED"

                )


                st.write(

                    "No monitored object entered "
                    "the restricted zone."

                )


            # =================================================
            # DETECTION SUMMARY
            # =================================================

            st.divider()


            st.subheader(

                "📊 Detection Summary"

            )


            if detection_counts:


                cols = st.columns(

                    min(
                        len(detection_counts),
                        5
                    )

                )


                for index, (

                    object_name,

                    count

                ) in enumerate(

                    detection_counts.items()

                ):

                    with cols[
                        index % len(cols)
                    ]:

                        st.metric(

                            object_name.title(),

                            count

                        )


            else:

                st.info(

                    "No objects detected."

                )


            # =================================================
            # INCIDENT SUMMARY
            # =================================================

            st.subheader(

                "🚨 Restricted-Zone Summary"

            )


            if total_intrusion_events > 0:


                st.error(

                    f"Unique zone-entry events: "
                    f"{total_intrusion_events}"

                )


            else:


                st.success(

                    "No restricted-zone entry events."

                )


        else:

            cap.release()


# ============================================================
# INCIDENT LOG
# ============================================================

st.divider()


st.subheader(

    "🚨 Incident Log"

)


# ------------------------------------------------------------
# READ CSV
# ------------------------------------------------------------

incident_records = []


if os.path.exists(INCIDENT_CSV):


    with open(

        INCIDENT_CSV,

        "r",

        encoding="utf-8"

    ) as file:


        reader = csv.DictReader(
            file
        )


        for row in reader:

            incident_records.append(
                row
            )


# ------------------------------------------------------------
# DISPLAY INCIDENTS
# ------------------------------------------------------------

if incident_records:


    st.error(

        f"🚨 {len(incident_records)} "
        "security incident event(s) recorded."

    )


    st.dataframe(

        incident_records,

        use_container_width=True,

        hide_index=True

    )


    # --------------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------------

    with open(

        INCIDENT_CSV,

        "rb"

    ) as file:

        csv_data = file.read()


    st.download_button(

        label="📥 Download Incident Report CSV",

        data=csv_data,

        file_name="incident_report.csv",

        mime="text/csv",

        use_container_width=True

    )


else:


    st.info(

        "No security incidents recorded yet."

    )


# ============================================================
# RECENT EVIDENCE
# ============================================================

st.divider()


st.subheader(

    "📸 Recent Evidence"

)


snapshot_files = [

    file

    for file in os.listdir(
        SNAPSHOT_FOLDER
    )

    if file.lower().endswith(
        (".jpg", ".jpeg", ".png")
    )

]


# ------------------------------------------------------------
# SORT NEWEST FIRST
# ------------------------------------------------------------

snapshot_files.sort(

    key=lambda file:
        os.path.getmtime(
            os.path.join(
                SNAPSHOT_FOLDER,
                file
            )
        ),

    reverse=True

)


if snapshot_files:


    # Show latest 6

    recent_snapshots = (
        snapshot_files[:6]
    )


    evidence_columns = st.columns(

        min(
            len(recent_snapshots),
            3
        )

    )


    for index, filename in enumerate(

        recent_snapshots

    ):


        with evidence_columns[
            index % len(evidence_columns)
        ]:


            image_path = os.path.join(

                SNAPSHOT_FOLDER,

                filename

            )


            st.image(

                image_path,

                caption=filename,

                use_container_width=True

            )


else:


    st.info(

        "Evidence snapshots will appear "
        "here when security events are detected."

    )


# ============================================================
# DETECTION SETTINGS
# ============================================================

st.divider()


settings_col1, settings_col2 = st.columns(2)


with settings_col1:


    st.subheader(

        "🎯 Monitoring"

    )


    if profile_objects is None:

        st.info(

            "All YOLOv8-supported objects"

        )

    else:

        for object_name in profile_objects:

            st.info(

                object_name.title()

            )


with settings_col2:


    st.subheader(

        "📊 Detection Settings"

    )


    st.metric(

        "Confidence",

        f"{confidence:.0%}"

    )


    st.metric(

        "Loitering Threshold",

        f"{loitering_time}s"

    )


    st.metric(

        "Restricted Zone",

        "ON"
        if zone_enabled
        else "OFF"

    )