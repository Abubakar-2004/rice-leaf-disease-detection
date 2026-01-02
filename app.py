import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import base64

# ================= PAGE CONFIG (FIRST STREAMLIT CALL) =================
st.set_page_config(
    page_title="Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="centered"
)

# ================= BACKGROUND IMAGE (BASE64 – GUARANTEED) =================
def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        .block-container {{
            background-color: rgba(255,255,255,0.80);
            padding: 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            animation: fadeIn 1.2s ease-in-out;
        }}
        @keyframes fadeIn {{
            from {{opacity: 0; transform: translateY(15px);}}
            to {{opacity: 1; transform: translateY(0);}}
        }}
        .stButton > button {{
            background: linear-gradient(135deg, #16a34a, #22c55e);
            color: white;
            border-radius: 12px;
            padding: 0.6em 1.4em;
            font-size: 16px;
            font-weight: 600;
            transition: 0.3s;
        }}
        .stButton > button:hover {{
            transform: scale(1.05);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("rice_bg.png")

# ================= HEADER =================
st.markdown("<h1 style='text-align:center;color:#065f46;'>🌾 Rice Leaf Disease Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#047857;'>AI-powered diagnosis with treatment guidance</p>", unsafe_allow_html=True)

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("rice_leaf_disease_model.h5")

model = load_model()

# ================= CLASSES =================
class_names = [
    "bacterial_leaf_blight",
    "brown_spot",
    "healthy",
    "leaf_blast",
    "leaf_scald",
    "narrow_brown_spot"
]

disease_info = {
    "bacterial_leaf_blight": {
        "description": "A bacterial disease causing yellowing and drying from leaf tips.",
        "solution": "Use resistant varieties and apply copper-based bactericides."
    },
    "brown_spot": {
        "description": "A fungal disease with brown circular spots reducing yield quality.",
        "solution": "Apply Mancozeb or Carbendazim and maintain soil nutrition."
    },
    "healthy": {
        "description": "No disease symptoms detected.",
        "solution": "No treatment required. Continue good practices."
    },
    "leaf_blast": {
        "description": "Fungal disease with diamond-shaped lesions.",
        "solution": "Use resistant seeds and apply Tricyclazole."
    },
    "leaf_scald": {
        "description": "Scalded leaf margins due to fungal infection.",
        "solution": "Reduce humidity and apply fungicides."
    },
    "narrow_brown_spot": {
        "description": "Narrow brown streaks along veins.",
        "solution": "Maintain balanced fertilization and apply fungicides."
    }
}

# ================= IMAGE PREPROCESS =================
def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    if img.shape[-1] == 4:
        img = img[:, :, :3]
    img = np.expand_dims(img, axis=0)
    return img

# ================= FILE UPLOAD =================
uploaded_file = st.file_uploader("📤 Upload Rice Leaf Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict Disease"):
        with st.spinner("Analyzing leaf..."):
            time.sleep(1.5)
            processed = preprocess_image(image)
            preds = model.predict(processed)
            confidence = float(np.max(preds))
            predicted_class = class_names[np.argmax(preds)]

        info = disease_info[predicted_class]

        st.success(f"🧠 Prediction: {predicted_class.replace('_',' ').title()}")
        st.info(f"📊 Confidence: {confidence*100:.2f}%")

        st.markdown("### 🦠 Disease Description")
        st.write(info["description"])

        st.markdown("### 🩺 Recommended Solution")
        st.success(info["solution"])
