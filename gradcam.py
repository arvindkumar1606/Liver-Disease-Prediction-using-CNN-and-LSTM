import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import Model

def make_gradcam_heatmap(img_array, clinical_array, model, last_conv_layer_name, pred_index=None):
    """
    Generates a Grad-CAM heatmap for a given image and clinical input on the model.

    Args:
        img_array (np.array): Preprocessed image input, shape (1, H, W, 3).
        clinical_array (np.array): Clinical features input, shape (1, num_features).
        model (tf.keras.Model): Trained hybrid model.
        last_conv_layer_name (str): Name of the last convolutional layer in the model.
        pred_index (int, optional): Index of the class to compute Grad-CAM for.

    Returns:
        heatmap (np.array): Normalized heatmap array with values in [0,1].
    """
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = Model(
        inputs=[model.inputs[0], model.inputs[1]],
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model([img_array, clinical_array])
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize heatmap between 0 and 1
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    max_val = tf.where(tf.equal(max_val, 0), tf.constant(1e-10), max_val)
    heatmap /= max_val

    # Apply threshold to focus on important regions (optional)
    heatmap = tf.where(heatmap < 0.2, 0.0, heatmap)

    return heatmap.numpy()


def save_and_overlay_gradcam(img_path, heatmap, cam_path="static/gradcam/gradcam.jpg", alpha=0.4):
    """
    Saves the Grad-CAM heatmap overlay on the original image.

    Args:
        img_path (str): Path to the original image file.
        heatmap (np.array): Heatmap array with values between 0 and 1.
        cam_path (str): Path where to save the overlay image.
        alpha (float): Transparency factor for overlay.

    Returns:
        cam_path (str): Path of the saved overlay image.
    """
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Blend heatmap with the original image
    superimposed_img = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)

    os.makedirs(os.path.dirname(cam_path), exist_ok=True)
    cv2.imwrite(cam_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))

    return cam_path
