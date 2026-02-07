import streamlit as st
import tensorflow as tf
import numpy as np
import os
from unet_model import dice_loss, dice_coefficient 

# ===================================================================
# 1. App Configuration & Setup
# ===================================================================
st.set_page_config(page_title="Brain Tumor Segmentation", layout="wide")

st.title(" Brain Tumor Segmentation Demo")
st.markdown("""
*Instructions:*
1. Click *'Load New Batch'* to fetch MRI samples.
2. Browse the *Gallery*.
3. *Select an ID* to run the Model.
""")

# --- Paths ---
MODEL_PATH = 'Model_V1.keras' 
TFRECORD_PATH = 'val.tfrecord'

# ===================================================================
# 2. Helper Functions
# ===================================================================

@st.cache_resource
def load_tf_model(model_path):
    """Loads the model once and caches it."""
    try:
        custom_objects = {'dice_loss': dice_loss, 'dice_coefficient': dice_coefficient}
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def parse_tfrecord_fn(example):
    """
    Parses the TFRecord data.
    STRICTLY USING YOUR 'OLD CODE' LOGIC HERE.
    """
    feature_description = {
        'image': tf.io.FixedLenFeature([], tf.string),
        'mask': tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_single_example(example, feature_description)

    # 1. Decode Image (Matches your working old code)
    image = tf.io.decode_raw(example['image'], tf.float32)
    image = tf.reshape(image, [128, 128, 4]) 

    # 2. Decode Mask (Matches your working old code)
    # Reads as Float32 and reshapes to [128, 128, 1]
    mask = tf.io.decode_raw(example['mask'], tf.float32)
    mask = tf.reshape(mask, [128, 128, 1])

    return image, mask

def load_data_batch(filepath, batch_size=20):
    """Fetches a batch of samples."""
    if not os.path.exists(filepath):
        return None
    
    # Standard loading pipeline
    dataset = tf.data.TFRecordDataset(filepath)
    dataset = dataset.shuffle(buffer_size=2048)
    dataset = dataset.map(parse_tfrecord_fn)
    dataset = dataset.take(batch_size)
    
    batch_data = []
    for img, mask in dataset:
        batch_data.append((img.numpy(), mask.numpy()))
    
    return batch_data

# ===================================================================
# 3. Main App Logic
# ===================================================================

# --- Load Model ---
model = load_tf_model(MODEL_PATH)

# --- Initialize Session State ---
if 'data_batch' not in st.session_state:
    st.session_state['data_batch'] = None

# --- Sidebar Controls ---
st.sidebar.header("Controls")

if st.sidebar.button("Load New Batch of Samples"):
    with st.spinner("Fetching MRI scans..."):
        batch = load_data_batch(TFRECORD_PATH, batch_size=20)
        if batch:
            st.session_state['data_batch'] = batch
            st.success("Loaded 20 new samples!")
        else:
            st.error("TFRecord file not found. Check path.")

# --- Gallery Display ---
if st.session_state['data_batch'] is not None:
    st.subheader(" Sample Gallery (Original FLAIR/MRI Scans)")
    
    batch = st.session_state['data_batch']
    cols = st.columns(5)
    
    for i, (img, mask) in enumerate(batch):
        with cols[i % 5]:
            # Display FLAIR channel
            display_img = img[:, :, 0]
            # Simple normalization for display
            display_img = (display_img - np.min(display_img)) / (np.max(display_img) - np.min(display_img) + 1e-5)
            st.image(display_img, caption=f"ID: {i+1}", clamp=True, use_container_width=True)

    st.markdown("---")

    # --- Analysis Section ---
    st.subheader(" Analyze a Sample")
    
    # Dropdown
    selected_id = st.selectbox("Select the Image ID you want to segment:", options=range(len(batch)), format_func=lambda x: f"{x+1}")
    
    if st.button("Run Segmentation"):
        # Get data
        test_image, test_mask = batch[selected_id]
        
        # 1. Run Prediction
        input_image = np.expand_dims(test_image, axis=0) # Shape: [1, 128, 128, 4]
        predicted_mask = model.predict(input_image)
        predicted_mask_binary = (predicted_mask[0] > 0.5).astype(np.float32)

        # 2. Calculate Score (Matches your working old code)
        # Inputs are both [1, 128, 128, 1] -> Dice works perfectly
        score = dice_coefficient(
            tf.expand_dims(test_mask, axis=0), 
            tf.expand_dims(predicted_mask_binary, axis=0)
        )

        # 3. Display Results
        st.success(f"Segmentation Complete! Dice Score: *{score.numpy():.4f}*")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(test_image[:, :, 0], caption="Original Image (FLAIR)", clamp=True, use_container_width=True)
        with col2:
            # Display exactly as is (since it's 1 channel float32)
            st.image(test_mask, caption="Ground Truth Mask", clamp=True, use_container_width=True)
        with col3:
            st.image(predicted_mask_binary, caption="Model Prediction", clamp=True, use_container_width=True)

else:
    st.info("Welcome! Click 'Load New Batch of Samples' in the sidebar to start.")