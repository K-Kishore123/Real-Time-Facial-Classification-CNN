
import streamlit as st
import os
import cv2
import numpy as np
import tensorflow as tf

from PIL import Image
from camera_input_live import camera_input_live


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Real-Time Facial Classification",
    page_icon="📷",
    layout="wide"
)

st.title("Real-Time Facial Classification Using CNN")


# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_PATH,
    "Models",
    "facial_classification_cnn.keras"
)


# --------------------------------------------------
# 3. LOAD CNN MODEL
# --------------------------------------------------

@st.cache_resource
def load_cnn_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


model = load_cnn_model()


# --------------------------------------------------
# 4. INITIALIZE FACE DETECTOR
# --------------------------------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():

    st.error("Unable to load Haar Cascade face detector")

    st.stop()


# --------------------------------------------------
# 5. FACE DETECTION AND PREDICTION FUNCTION
# --------------------------------------------------

def process_face(frame):

    gray_image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:

        cv2.putText(
            frame,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return frame, None

    # Select largest face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    # Crop face
    cropped_face = frame[y:y+h, x:x+w]

    # Convert BGR to RGB
    face_rgb = cv2.cvtColor(
        cropped_face,
        cv2.COLOR_BGR2RGB
    )

    # Resize
    face_resized = cv2.resize(
        face_rgb,
        (150, 150)
    )

    # Normalize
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
    )[0]

    class_names = ["Male", "Female"]

    predicted_class = np.argmax(prediction)

    predicted_label = class_names[predicted_class]

    confidence = float(
        prediction[predicted_class] * 100
    )

    # Draw rectangle
    cv2.rectangle(
        frame,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    # Draw prediction label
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

    result = {
        "label": predicted_label,
        "confidence": confidence
    }

    return frame, result


# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------


st.sidebar.markdown(
    """
    <h2 style="text-align:center; color:#2563EB;">
        CNN CLASSIFIER
    </h2>
    <p style="text-align:center; color:gray;">
        Facial Image Analysis
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.subheader("Navigation")

option = st.sidebar.radio(
    "Choose a page",
    ["Home", "Upload Image", "Webcam"],
    index=0
)

st.sidebar.divider()

st.sidebar.caption("Model: CNN")
st.sidebar.caption("Dataset: UTKFace")
st.sidebar.caption("Framework: TensorFlow")
st.sidebar.caption("Face Detection: OpenCV")



# --------------------------------------------------
# 7. HOME PAGE
# --------------------------------------------------


if option == "Home":

    st.markdown(
        """
        <div style="text-align:center; padding:25px 10px;">
            <h1 style="color:#2563EB;">
                Facial Image Classification
            </h1>
            <h3>
                Deep Learning Based CNN Application
            </h3>
            <p style="font-size:17px; color:gray;">
                Detect faces and classify facial images using
                a trained Convolutional Neural Network.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Project Overview")

    st.write(
        """
        This project uses a Convolutional Neural Network (CNN)
        trained on the UTKFace dataset to predict its binary
        Male/Female image labels.

        OpenCV Haar Cascade is used to detect faces before
        passing the detected face to the trained CNN model.
        """
    )

    st.subheader("Application Features")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 📁 Upload Image")

        st.write(
            "Upload an image and receive a CNN prediction."
        )

    with col2:

        st.markdown("### 📷 Live Webcam")

        st.write(
            "Use your webcam for repeated face detection "
            "and classification."
        )

    with col3:

        st.markdown("### 🧠 CNN Model")

        st.write(
            "Use the trained deep learning model "
            "to generate predictions."
        )

    st.divider()

    st.subheader("Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "88.9%")
    col2.metric("Input Image Size", "150 × 150")
    col3.metric("Training Epochs", "10")

    st.info(
        "Predictions represent UTKFace dataset labels, "
        "not a person's gender identity."
    )


    st.header("Welcome to Facial Image Classification")

    st.write(
        """
        This application demonstrates facial image
        classification using a Convolutional Neural Network (CNN).

        Users can upload an image or use a live webcam
        to receive experimental predictions based on
        the UTKFace dataset labels.
        """
    )

    st.subheader("Application Features")

    st.markdown("""
    - Upload facial images.
    - Live webcam facial classification.
    - Face detection using OpenCV Haar Cascade.
    - CNN-based image classification.
    - Display prediction scores.
    """)

    st.info(
        "Predictions represent UTKFace dataset categories, "
        "not a person's gender identity."
    )


# --------------------------------------------------
# 8. UPLOAD IMAGE PAGE
# --------------------------------------------------

elif option == "Upload Image":

    st.header("Upload Facial Image")

    uploaded_file = st.file_uploader(
        "Choose a face image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        image_array = np.array(image)

        image_bgr = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        processed_frame, result = process_face(
            image_bgr
        )

        processed_rgb = cv2.cvtColor(
            processed_frame,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            processed_rgb,
            caption="Face Detection and Classification",
            use_container_width=True
        )

        if result is not None:

            st.subheader("Prediction Result")

            st.write(
                "Predicted dataset category:",
                result["label"]
            )

            st.progress(
                result["confidence"] / 100
            )

            st.success(
                f'Prediction completed: {result["label"]}'
            )

        else:

            st.warning(
                "No face detected. Please upload another image."
            )

        st.caption(
            "Experimental prediction of UTKFace dataset labels; "
            "not a determination of gender identity."
        )


# --------------------------------------------------
# 9. LIVE WEBCAM PAGE
# --------------------------------------------------

elif option == "Webcam":

    
    st.markdown(
        """
        <h2 style="color:#2563EB;">
            Live Facial Classification
        </h2>
        <p style="font-size:16px; color:gray;">
            Real-time face detection and CNN-based
            dataset category prediction.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "Allow browser camera access to begin live classification."
    )

    st.markdown("### Camera Instructions")

    st.write(
        """
        1. Allow camera permission in your browser.
        2. Position your face in front of the camera.
        3. Keep your face clearly visible.
        4. View the detected face and model prediction.
        """
    )


    camera_image = camera_input_live()

    if camera_image is not None:

        # Decode webcam image
        image_bytes = camera_image.getvalue()

        frame = cv2.imdecode(
            np.frombuffer(
                image_bytes,
                np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if frame is None:

            st.error("Unable to read webcam frame")

        else:

            # Process frame
            processed_frame, result = process_face(frame)

            # Convert BGR to RGB
            processed_rgb = cv2.cvtColor(
                processed_frame,
                cv2.COLOR_BGR2RGB
            )

            # Display live processed frame
            st.image(
                processed_rgb,
                caption="Live Face Detection and CNN Prediction",
                use_container_width=True
            )

            if result is not None:

                st.subheader("Live Prediction")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted dataset category",
                        result["label"]
                    )

                with col2:

                    st.metric(
                        "Model score",
                        f'{result["confidence"]:.2f}%'
                    )

            else:

                st.warning("No face detected")

            st.caption(
                "Experimental prediction of UTKFace dataset labels; "
                "not a determination of gender identity."
            )

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray; padding:15px;">
        <p>
            Real-Time Facial Image Classification Using CNN
        </p>
        <p>
            Developed using Python, TensorFlow, OpenCV and Streamlit
        </p>
        <p>
            Deep Learning Project
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

