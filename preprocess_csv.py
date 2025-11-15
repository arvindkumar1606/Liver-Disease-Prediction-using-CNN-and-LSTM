import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

def preprocess_csv(csv_path=None, save_artifacts_dir=None, target_col_name=None):
    """
    Preprocess clinical values from CSV for hybrid liver disease model.
    """
    if csv_path is None or not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Determine target column
    if target_col_name and target_col_name in df.columns:
        target_col = target_col_name
    else:
        target_col = "Diagnosis" if "Diagnosis" in df.columns else df.columns[-1]

    # Separate features and target
    X = df.drop(columns=[target_col])

    y = df[target_col]

    # Encode target labels to integers
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.astype(str))  # ensure string type

    # Encode any categorical feature columns (like Gender) consistently
    for col in X.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)

    # Save scaler and label encoder if requested
    if save_artifacts_dir:
        os.makedirs(save_artifacts_dir, exist_ok=True)
        joblib.dump(scaler, os.path.join(save_artifacts_dir, "scaler.joblib"))
        joblib.dump(label_encoder, os.path.join(save_artifacts_dir, "label_encoder.joblib"))

    return X_scaled, scaler, label_encoder, y_encoded


def preprocess_manual_input(input_values, scaler_path=None):
    """
    Preprocesses manual clinical values for inference.
    Args:
        input_values (list): List of 10 fields:
            Age, Gender(Male/Female), TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, AG_Ratio
        scaler_path (str): Optional, path to saved scaler.joblib for feature scaling
    Returns:
        arr or arr_scaled: np.array shape (1,10), ready for model
        error: None if OK, or string with error message
    """
    if len(input_values) != 10:
        return None, "All 10 clinical fields must be filled."

    try:
        age = float(input_values[0])
        gender_str = str(input_values[1]).strip().lower()
        if gender_str == 'male':
            gender = 1
        elif gender_str == 'female':
            gender = 0
        else:
            return None, "Gender must be 'Male' or 'Female'."

        vals = [float(v) for v in input_values[2:]]
        arr = np.array([age, gender]+vals).reshape(1, -1)

        if scaler_path and os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            arr = scaler.transform(arr)

        return arr, None

    except Exception as e:
        return None, f"Invalid input value: {e}"
