


import streamlit as st
import cv2
import numpy as np
import tensorflow as tf

from camera_input_live import camera_input_live

# Page configuration
st.set_page_config(page_title="Live Facial Classification")

st.title("Real-Time Facial Image Classification")
st.write("CNN-Based Live Face Detection and Classification")

# Project paths
PROJECT_PATH = r"C:\Users\kisho\OneDrive\Real_Time_Facial_Classification"

MODEL_PATH = (
    PROJECT_PATH +
    r"\Models\facial_classification_cnn.keras"
)

# Load trained CNN model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Initialize Haar Cascade
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Start webcam
image = camera_input_live()

if image is not None:

    # Convert image bytes into OpenCV frame
    bytes_data = image.getvalue()

    frame = cv2.imdecode(
        np.frombuffer(bytes_data, np.uint8),
        cv2.IMREAD_COLOR
    )

    # Convert frame to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    if len(faces) > 0:

        # Select largest face
        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        # Crop detected face
        face = frame[y:y+h, x:x+w]

        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2RGB
        )

        # Resize face
        face_resized = cv2.resize(
            face_rgb,
            (150, 150)
        )

        # Normalize image
        face_normalized = (
            face_resized.astype("float32") / 255.0
        )

        # Add batch dimension
        face_input = np.expand_dims(
            face_normalized,
            axis=0
        )

        # CNN prediction
        prediction = model.predict(
            face_input,
            verbose=0
        )

        predicted_class = np.argmax(prediction[0])

        class_names = ["Male", "Female"]

        predicted_label = class_names[predicted_class]

        confidence = np.max(prediction[0]) * 100

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display prediction
        label = f"{predicted_label}: {confidence:.2f}%"

        cv2.putText(
            frame,
            label,
            (x, max(y-10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            frame,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # Display processed webcam frame
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        frame_rgb,
        caption="Live Face Detection and Classification",
        use_container_width=True
    )

else:
    st.info("Waiting for webcam...")


