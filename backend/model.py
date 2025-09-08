import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

MODEL_PATH = "pollution_model.h5"
CLASS_NAMES = ["Air Pollution", "Water Pollution", "Soil Pollution", "Plastic Pollution"]

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

def predict(img_path):
    img = image.load_img(img_path, target_size=(128,128))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    pred_index = np.argmax(predictions)
    confidence = float(predictions[pred_index]) * 100

    im = Image.open(img_path)
    width, height = im.size
    format = im.format
    file_size = os.path.getsize(img_path)/1024

    confidence_dict = {CLASS_NAMES[i]: round(float(predictions[i]*100),2) for i in range(len(CLASS_NAMES))}

    return {
        "filename": os.path.basename(img_path),
        "format": format,
        "width": width,
        "height": height,
        "size_kb": round(file_size,2),
        "prediction": CLASS_NAMES[pred_index],
        "confidence": round(confidence,2),
        "confidences": confidence_dict
    }





