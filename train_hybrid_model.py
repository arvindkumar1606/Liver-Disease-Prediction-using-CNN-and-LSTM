import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from preprocess_images import load_images, IMG_SIZE
from preprocess_csv import preprocess_csv
import joblib

IMAGE_DATASET = "dataset/images"
CSV_FILE = "dataset/clinical_data.csv"
MODEL_PATH = "model/hybrid_model.h5"
SCALER_SAVE_PATH = "model/scaler.joblib"

os.makedirs("model", exist_ok=True)

print("Loading images...")
X_img, y_img, class_names = load_images(IMAGE_DATASET)
print("Classes from image folders found:", class_names)

print("Loading clinical CSV...")
X_csv, scaler, label_encoder, y_csv = preprocess_csv(csv_path=CSV_FILE, target_col_name="Diagnosis")

print("Unique clinical labels:", np.unique(y_csv))

# Save scaler for later use
joblib.dump(scaler, SCALER_SAVE_PATH)

label_encoder.fit(y_csv)
y_csv_encoded = label_encoder.transform(y_csv)

print("Image labels sample:", y_img[:20])
print("Clinical labels sample (encoded):", y_csv_encoded[:20])

min_samples = min(X_img.shape[0], X_csv.shape[0])
X_img = X_img[:min_samples]
X_csv = X_csv[:min_samples]
y_img = y_img[:min_samples]
y_csv_encoded = y_csv_encoded[:min_samples]

if not np.array_equal(y_img, y_csv_encoded):
    print("[WARNING] Image and clinical labels mismatch. Using image labels for training.")
    y = y_img
else:
    y = y_img

# Compute class weights to handle imbalance
class_weights_values = compute_class_weight('balanced', classes=np.unique(y), y=y)
class_weights = dict(enumerate(class_weights_values))
print("Computed class weights:", class_weights)

# Train-test split (stratified)
X_img_train, X_img_test, X_csv_train, X_csv_test, y_train, y_test = train_test_split(
    X_img, X_csv, y, test_size=0.2, random_state=42, stratify=y
)

# Model architecture
img_input = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = Conv2D(32, (3,3), activation="relu", padding="same")(img_input)
x = MaxPooling2D((2,2))(x)
x = Conv2D(64, (3,3), activation="relu", padding="same", name='final_conv')(x)
x = MaxPooling2D((2,2))(x)
x = Flatten()(x)

csv_input = Input(shape=(X_csv_train.shape[1],))
y_clin = Dense(32, activation="relu")(csv_input)
y_clin = Dense(16, activation="relu")(y_clin)

combined = concatenate([x, y_clin])
z = Dense(64, activation="relu")(combined)
z = Dropout(0.5)(z)
output = Dense(len(class_names), activation="softmax")(z)

model = Model(inputs=[img_input, csv_input], outputs=output)
model.compile(optimizer=Adam(learning_rate=0.0001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.summary()

callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
]

history = model.fit(
    [X_img_train, X_csv_train], y_train,
    validation_data=([X_img_test, X_csv_test], y_test),
    epochs=50,
    batch_size=16,
    callbacks=callbacks,
    class_weight=class_weights
)

print("Training complete. Model saved at", MODEL_PATH)
