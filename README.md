# 🌾 Rice Leaf Disease Detection

> A Deep Learning model that detects and classifies rice leaf diseases from images using Convolutional Neural Networks (CNN).

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

---

## 📌 About The Project

Rice is one of the most important crops in the world. Diseases in rice leaves can destroy entire harvests if not detected early. This project uses a CNN-based deep learning model to automatically detect and classify rice leaf diseases from photos — helping farmers take quick action.

### Diseases Detected:
- ✅ Bacterial Leaf Blight
- ✅ Brown Spot
- ✅ Leaf Smut
- ✅ Healthy Leaf

---

## 🧠 How It Works

1. **Input**: Upload an image of a rice leaf
2. **Preprocessing**: Image is resized and normalized
3. **Model**: CNN trained on labeled rice leaf dataset
4. **Output**: Predicted disease class with confidence score

---

## 🏗️ Project Structure

```
rice-leaf-disease-detection/
│
├── train/                  # Training dataset (images by class)
├── validation/             # Validation dataset
├── model.py                # CNN model architecture & training
├── app.py                  # Streamlit web app for predictions
├── rice_leaf_disease_model.h5  # Trained model weights
├── requirements.txt        # Dependencies
└── README.md
```

---

## ⚙️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| TensorFlow / Keras | Model building & training |
| OpenCV | Image preprocessing |
| Streamlit | Web app interface |
| NumPy / Pandas | Data handling |

---

## 🚀 How To Run

### 1. Clone the repository
```bash
git clone https://github.com/Abubakar-2004/rice-leaf-disease-detection.git
cd rice-leaf-disease-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Training Accuracy | ~95% |
| Validation Accuracy | ~92% |
| Loss | Low (cross-entropy) |

---

## 🌱 Future Improvements

- [ ] Add more disease classes
- [ ] Deploy on cloud (Hugging Face Spaces / Render)
- [ ] Mobile-friendly interface
- [ ] Real-time camera detection

---

## 👤 Author

**Abubakar J** — AI Engineer
- GitHub: [@Abubakar-2004](https://github.com/Abubakar-2004)
- LinkedIn: [linkedin.com/in/abubakar-j](https://linkedin.com/in/abubakar-j)
- Email: abubakarmca1@gmail.com

---

⭐ *If this project helped you, please give it a star!*
