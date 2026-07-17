import os
import cv2
import joblib
import streamlit as st

from preprocess import preprocess_image
from feature_extraction import extract_features

model = joblib.load(
    "models/currency_model.pkl"
)

st.title("Fake Currency Detection")

uploaded_file = st.file_uploader(
    "Upload Currency Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    temp_path = "temp.jpg"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(
        temp_path,
        caption="Uploaded Image"
    )

    image = preprocess_image(temp_path)

    features = extract_features(image)

    prediction = model.predict(
        [features]
    )[0]

    if prediction == 1:
        st.success("Genuine Note")
    else:
        st.error("Fake Note")