
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import cv2
from skimage.feature import hog
from PIL import Image

# -------------------------------
# Page configuration
# -------------------------------
st.set_page_config(
    page_title="Mango Ripeness Classification",
    page_icon="🥭",
    layout="centered"
)

# -------------------------------
# Load saved model and files
# -------------------------------
@st.cache_resource
def load_files():
    model = tf.keras.models.load_model("mango_model.keras")
    scaler = joblib.load("mango_scaler.pkl")
    encoder = joblib.load("mango_encoder.pkl")
    return model, scaler, encoder

try:
    model, scaler, encoder = load_files()
except Exception as e:
    st.error("Could not load the model files. Please check that all three files are in the GitHub repository.")
    st.exception(e)
    st.stop()

# -------------------------------
# Application interface
# -------------------------------
st.title("🥭 Mango Ripeness Classification")

st.write(
    "Upload a mango image to find out whether it is "
    "Ripe, Rotten, or Unripe."
)

st.info("This application uses HOG feature extraction and an Artificial Neural Network (ANN).")

uploaded_file = st.file_uploader(
    "Choose a mango image",
    type=["jpg", "jpeg", "png","jfif"]
)

# -------------------------------
# Image prediction
# -------------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    st.image(
        image,
        caption="Uploaded Mango Image",
        use_container_width=True
    )

    if st.button("Classify Mango", type="primary"):

        with st.spinner("Analyzing mango image..."):

            # Resize image
            resized = cv2.resize(image_array, (128, 128))

            # Convert RGB to grayscale
            gray = cv2.cvtColor(
                resized,
                cv2.COLOR_RGB2GRAY
            )

            # Extract HOG features
            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features = np.array(features).reshape(1, -1)

            # Scale features
            features_scaled = scaler.transform(features)           
            st.write("HOG feature count:", features.shape[1])
            st.write("Scaler expected features:", scaler.n_features_in_)
            st.write("Model input shape:", model.input_shape)

            prediction = model.predict(features_scaled, verbose=0)[0]

            st.write("Raw prediction values:", prediction.tolist())
            st.write("Encoder classes:", encoder.classes_.tolist())

            # Predict class probabilities
            prediction = model.predict(
                features_scaled,
                verbose=0
            )[0]

            # Get class names
            class_names = encoder.inverse_transform(
                np.arange(len(prediction))
            )

            predicted_index = np.argmax(prediction)
            predicted_class = class_names[predicted_index]
            confidence = prediction[predicted_index] * 100

        # Display prediction
        st.success(f"Prediction: {predicted_class}")

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        # Display all class probabilities
        st.subheader("Class Probabilities")

        results = {
            str(class_names[i]): float(prediction[i])
            for i in range(len(prediction))
        }

        st.bar_chart(results)

        st.caption(
            "Prediction is based on the trained HOG + ANN model. "
            "Results may vary with image quality and lighting."
        )

# -------------------------------
# Footer
# -------------------------------
st.divider()
st.write("**Project:** Mango Ripeness Classification")
st.write("**Technologies:** Python | HOG | TensorFlow | ANN | Streamlit")
st.write("**Classes:** Ripe | Rotten | Unripe")
