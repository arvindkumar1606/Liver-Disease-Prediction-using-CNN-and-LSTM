import numpy as np
from tensorflow.keras.models import load_model
from preprocess_images import preprocess_image

model = load_model("model/hybrid_model.h5")

# Path to a malignant image from your dataset
img_path = "dataset/images/Malignant/image/1.jpg"
img_array = preprocess_image(img_path)

# Use dummy clinical input or load matching clinical data
input_values = np.zeros((1, 10))

preds = model.predict([img_array, input_values])
print("Prediction probabilities:", preds)
print("Predicted class index:", np.argmax(preds))
