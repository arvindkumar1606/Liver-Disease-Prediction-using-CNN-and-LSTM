import os
import joblib
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow.keras.models import load_model
from preprocess_images import preprocess_image
from gradcam import make_gradcam_heatmap, save_and_overlay_gradcam
from preprocess_csv import preprocess_manual_input

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["GRADCAM_FOLDER"] = "static/gradcam"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["GRADCAM_FOLDER"], exist_ok=True)

MODEL_PATH = "model/hybrid_model.h5"
SCALER_PATH = "model/scaler.joblib"
model = load_model(MODEL_PATH)
LABELS = ["Normal", "Benign", "Malignant"]
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

DISEASE_DESCRIPTIONS = {
    "Normal": "No liver disease detected. The liver tissue appears healthy and normal. <br><b>Medical Note:</b> While this result is reassuring, regular check-ups are still recommended for overall health.",
    "Benign": "Benign liver condition detected. May be associated with non-cancerous growth or inflammation but not immediately dangerous. <br><b>Medical Note:</b> Regular monitoring and further assessment are suggested to rule out complications.",
    "Malignant": "Malignant liver disease detected, indicating a high likelihood of cancerous tissue present. <br><b>Medical Note:</b> Immediate clinical attention and further diagnostic imaging is strongly advised."
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        prediction = None
        description = None
        confidence = None
        gradcam_path = None
        image_path = None

        # Case 1: Image file uploaded
        if 'file' in request.files and request.files['file'].filename != '':
            f = request.files['file']
            if allowed_file(f.filename):
                filename = secure_filename(f.filename)
                full_save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                f.save(full_save_path)
                img_array = preprocess_image(full_save_path)
                input_values = np.zeros((1, 10), dtype=np.float32)  # dummy manual input
                pred = model.predict([img_array, input_values])
                idx = np.argmax(pred)
                prediction = LABELS[idx]
                confidence = float(np.max(pred))
                description = DISEASE_DESCRIPTIONS.get(prediction, "No description available.")

                # GradCAM try-except for robustness
                try:
                    heatmap = make_gradcam_heatmap(img_array, input_values, model, last_conv_layer_name='final_conv')
                    gradcam_filename = f"gradcam_{filename}"
                    gradcam_save_path = os.path.join(app.config["GRADCAM_FOLDER"], gradcam_filename)
                    save_and_overlay_gradcam(full_save_path, heatmap, gradcam_save_path)
                    gradcam_path = f"gradcam/{gradcam_filename}"
                    image_path = f"uploads/{filename}"
                except Exception as e:
                    print("GradCAM error:", str(e))
                    gradcam_path = None
                    image_path = f"uploads/{filename}"
            else:
                return render_template('result.html', error="Invalid image format.")

        # Case 2: Manual clinical input
        else:
            fields = ['Age', 'Gender', 'TB', 'DB', 'Alkphos', 'Sgpt', 'Sgot', 'TP', 'ALB', 'AG_Ratio']
            user_values = [request.form.get(f) for f in fields]
            if all(user_values):
                # Preprocess manual values with scaler if exists
                if os.path.exists(SCALER_PATH):
                    input_values, error = preprocess_manual_input(user_values, scaler_path=SCALER_PATH)
                else:
                    input_values, error = preprocess_manual_input(user_values)

                if error:
                    return render_template('result.html', error=error)

                img_array = np.zeros((1, 224, 224, 3), dtype=np.float32)  # dummy image input
                pred = model.predict([img_array, input_values])
                idx = np.argmax(pred)
                prediction = LABELS[idx]
                confidence = float(np.max(pred))
                description = DISEASE_DESCRIPTIONS.get(prediction, "No description available.")
            else:
                return render_template('result.html', error="All 10 clinical fields must be filled.")

        return render_template(
            'result.html',
            prediction=prediction,
            description=description,
            confidence=confidence,
            gradcam_path=gradcam_path,
            image_path=image_path
        )
    except Exception as ex:
        # Catch unexpected errors gracefully
        error_msg = f"An error occurred: {str(ex)}"
        print(error_msg)
        return render_template('result.html', error=error_msg)

if __name__ == '__main__':
    app.run(debug=True)
