
import streamlit as st
import numpy as np
import joblib

from PIL import Image
from preprocessing import preprocess_image

st.set_page_config(
    page_title="Handwritten Recognition System",
    page_icon="🔤",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(
        "models/character_model.pkl"
    )

data = load_model()
model = data["model"]
mapping = data["mapping"]

st.title("Handwritten Digit & Alphabet Recognition")

st.write(
    "Upload an image of a handwritten "
    "digit or English character."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=250
    )

    if st.button("Recognize Character"):

        try:
            processed = preprocess_image(
                np.array(image)
            )

            st.image(
                processed,
                caption="Processed Image",
                width=150
            )

            features = processed.reshape(1, 784)

            prediction = int(
                model.predict(features)[0]
            )

            probabilities = (
                model.predict_proba(features)[0]
            )

            confidence = (
                np.max(probabilities) * 100
            )

            st.success(
                f"Predicted Character: {mapping[prediction]}"
            )

            st.write(
                f"Model Confidence: {confidence:.2f}%"
            )

            # Top 3 predictions
            top_indices = np.argsort(
                probabilities
            )[-3:][::-1]

            st.subheader("Top Predictions")

            for index in top_indices:
                character = mapping[
                    int(model.classes_[index])
                ]

                score = probabilities[index] * 100

                st.write(
                    f"{character} : {score:.2f}%"
                )

        except ValueError as error:
            st.error(str(error))