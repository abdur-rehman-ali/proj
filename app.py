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
import nltk
from nltk.corpus import wordnet as wn

# Download WordNet data (only needed once)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

def get_broad_category(label):
    """
    Automatically find broader categories using WordNet hierarchy
    Returns up to 3 levels of broader categories
    """
    # Convert label to WordNet format (replace spaces with underscores)
    wn_label = label.replace(' ', '_')
    
    # Get all synsets (conceptual representations) for the label
    synsets = wn.synsets(wn_label)
    
    if not synsets:
        return "object"  # Default category if no synset found
    
    # Get hypernyms (broader categories) for the first synset
    hypernyms = synsets[0].hypernym_paths()
    
    if not hypernyms:
        return "object"
    
    # Get the most specific hypernyms (skip very general ones)
    meaningful_hypernyms = []
    for h in hypernyms[0]:
        name = h.lemmas()[0].name().replace('_', ' ')
        if name not in ['entity', 'physical entity', 'object']:
            meaningful_hypernyms.append(name)
    
    # Return up to 3 levels of categories
    return " > ".join(meaningful_hypernyms[:3]) if meaningful_hypernyms else "object"

# Load the pre-trained model
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# Streamlit app
st.title("Advanced Object Identification App")
st.write("Upload an image to identify objects and their broader categories")

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Preprocess the image
    with st.spinner("Analyzing image..."):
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
        decoded_predictions = decode_predictions(predictions, top=3)[0]
    
    # Display results in an expandable section
    with st.expander("See detailed analysis", expanded=True):
        st.subheader("Object Identification Results")
        
        # Create columns for better layout
        col1, col2, col3 = st.columns([2, 3, 3])
        
        with col1:
            st.markdown("**Rank**")
        with col2:
            st.markdown("**Specific Object**")
        with col3:
            st.markdown("**Broader Categories**")
        
        for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
            clean_label = label.replace('_', ' ').title()
            category_path = get_broad_category(clean_label)
            
            with col1:
                st.write(f"{i+1}.")
            with col2:
                st.write(f"{clean_label} ({score:.1%})")
            with col3:
                st.write(category_path)
    
    st.success("Analysis complete!")
