# Real-Time Facial Image Classification Using CNN

A deep learning project that uses a Convolutional Neural Network (CNN) to classify face images using the UTKFace dataset's binary Male/Female labels.

## Live Demo

[Open Live Application](https://real-time-facial-classification-cnn-4cnc5bchnipdt7sxdeaztf.streamlit.app/)

## Features

## Application Screenshots

### Home Page

![Home Page](home.png)

### Upload Image

![Upload Image](upload.png)

### Webcam

![Webcam Prediction](webcam.png)



- Upload an image and detect a face.
- Webcam-based face detection and prediction.
- Display predicted class and confidence score.
- Interactive Streamlit interface.

## Model Performance

| Parameter | Value |
|---|---|
| Model | CNN |
| Input Size | 150 × 150 RGB |
| Training Epochs | 10 |
| Test Accuracy | 88.9% |
| Framework | TensorFlow / Keras |

## Technologies Used

- Python
- TensorFlow and Keras
- OpenCV
- NumPy
- Streamlit

## Dataset

UTKFace aligned and cropped dataset.

The dataset's binary gender field was used as the classification target. These predictions represent dataset labels, not a person's gender identity.

## Project Structure

```text
Real-Time-Facial-Classification-CNN/
├── Models/
│   └── facial_classification_cnn.keras
├── app.py
├── camera_test.py
├── requirements.txt
└── README.md
```

## Run Locally

```bash
git clone https://github.com/K-Kishore123/Real-Time-Facial-Classification-CNN.git
cd Real-Time-Facial-Classification-CNN
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.13.

## Deployment

Hosted using Streamlit Community Cloud and connected to GitHub.

## Limitations

Predictions may be incorrect due to lighting, pose, image quality, occlusion, or dataset limitations. This project is intended for educational and demonstration purposes, not consequential decisions.