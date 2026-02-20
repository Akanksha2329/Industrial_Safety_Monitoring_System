import streamlit as st
import cv2
import tempfile
import time
import winsound

from detection.person_detector import SafetyDetector
from detection.safety_rules import evaluate_person_wise_ppe
from evidence.evidence_saver import save_evidence
from alerts import get_alert_level
from email_alert import send_email_alert

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Industrial PPE Safety Dashboard", layout="wide")
st.title("🦺 Industrial PPE Safety Monitoring Dashboard")

detector = SafetyDetector()

# ---------------- SESSION STATE ----------------
if "camera_on" not in st.session_state:
    st.session_state.camera_on = False

if "violations" not in st.session_state:
    st.session_state.violations = 0

# ---------------- SIDEBAR ----------------
st.sidebar.header("Controls")

mode = st.sidebar.radio("Select Mode", ["Live Camera", "Test Image"])
show_ppe_boxes = st.sidebar.checkbox("🟨 Show PPE Boxes", True)

st.sidebar.subheader("Alerts")
enable_email = st.sidebar.checkbox("📧 Email Alerts", True)
enable_sound = st.sidebar.checkbox("🔊 Sound Alarm", True)

st.metric("🚨 Total Violations", st.session_state.violations)

# ---------------- LIVE CAMERA ----------------
if mode == "Live Camera":

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ Start Camera"):
            st.session_state.camera_on = True
    with col2:
        if st.button("⏹ Stop Camera"):
            st.session_state.camera_on = False

    frame_placeholder = st.empty()
    alert_placeholder = st.empty()

    if st.session_state.camera_on:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            st.error("❌ Camera not accessible")
            st.session_state.camera_on = False
        else:
            st.success("✅ Camera running")

            while st.session_state.camera_on:
                ret, frame = cap.read()
                if not ret:
                    break

                person_results, ppe_results = detector.detect(frame)
                safety_info = evaluate_person_wise_ppe(person_results, ppe_results)

                output = frame.copy()

                # PERSON BOXES
                for person in person_results[0].boxes:
                    cls = person_results[0].names[int(person.cls[0])]
                    if cls.lower() != "person":
                        continue
                    x1, y1, x2, y2 = map(int, person.xyxy[0])
                    cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)

                # PPE BOXES
                if show_ppe_boxes:
                    for box in ppe_results[0].boxes:
                        label = ppe_results[0].names[int(box.cls[0])]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        cv2.putText(output, label, (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                # SAFETY + ALERTS
                for p in safety_info:
                    safety = p["safety"]
                    alert = get_alert_level(safety)

                    if alert in ["WARNING", "CRITICAL"]:
                        st.session_state.violations += 1
                        img_path = save_evidence(output, safety)

                        if enable_email and img_path:
                            send_email_alert(safety, alert, img_path)

                        if enable_sound and alert == "CRITICAL":
                            winsound.Beep(1200, 800)

                        alert_placeholder.error(f"🚨 {alert} PPE VIOLATION")
                    else:
                        alert_placeholder.success("✅ PPE COMPLIANT")

                    x1, y1, _, _ = p["box"]
                    color = (0, 255, 0) if safety == 100 else (0, 0, 255)
                    cv2.putText(output, f"Safety: {safety}%",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(output, channels="RGB")

                time.sleep(0.03)  # prevents CPU overload

            cap.release()
            st.warning("⏹ Camera stopped")

# ---------------- IMAGE TEST ----------------
else:
    st.subheader("🖼 Test PPE on Image")

    uploaded = st.file_uploader("Upload image", ["jpg", "png", "jpeg"])

    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded.read())
        image = cv2.imread(tfile.name)

        person_results, ppe_results = detector.detect(image)
        safety_info = evaluate_person_wise_ppe(person_results, ppe_results)

        output = image.copy()

        for p in safety_info:
            x1, y1, _, _ = p["box"]
            safety = p["safety"]
            color = (0, 255, 0) if safety == 100 else (0, 0, 255)
            cv2.putText(output, f"Safety: {safety}%",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        st.image(output, use_column_width=True)
