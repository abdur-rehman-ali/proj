import os
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


import streamlit as st
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

# Load the pre-trained model
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# Streamlit app
st.title("Object Identification App")
st.write("Upload an image and the app will identify the objects in it.")

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess the image
    st.write("Identifying objects...")
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Convert to RGB if needed
    if img_array.shape[-1] == 4:  # If RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    elif len(img_array.shape) == 2:  # If grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    # Resize to 224x224 (MobileNetV2 input size)
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Expand dimensions and preprocess
    img_expanded = np.expand_dims(img_resized, axis=0)
    img_processed = preprocess_input(img_expanded)
    
    # Make prediction
    predictions = model.predict(img_processed)
    decoded_predictions = decode_predictions(predictions, top=3)[0]  # Get top 3 predictions
    
    # Display predictions
    st.subheader("Predictions:")
    for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
        st.write(f"{i+1}. {label.replace('_', ' ').title()} (confidence: {score:.2%})")
