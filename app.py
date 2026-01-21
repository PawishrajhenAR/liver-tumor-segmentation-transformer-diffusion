from flask import Flask, request, jsonify, send_from_directory
from tensorflow.keras.models import load_model
import numpy as np
import tensorflow as tf
import os
import io
import nibabel as nib
from PIL import Image
import base64
import cv2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variable to store the loaded model
model = None
current_model_name = None


# ---------- Utility Functions ----------

def load_keras_model(model_path):
    """Load a Keras model safely."""
    global model, current_model_name
    model = load_model(model_path, compile=False)
    current_model_name = model_path
    print(f"✅ Loaded model: {model_path}")
    return True


def apply_window(image, window_width=150, window_level=30):
    """
    Apply HU windowing to CT image for better tissue contrast.
    
    Parameters:
        image: 2D CT slice in Hounsfield Units
        window_width: Width of the window
        window_level: Center of the window
    
    Returns:
        Normalized image in [0, 1]
    """
    lower = window_level - (window_width / 2)
    upper = window_level + (window_width / 2)
    
    windowed = np.clip(image, lower, upper)
    normalized = (windowed - lower) / (upper - lower)
    
    return normalized.astype(np.float32)

def histogram_equalize(image):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for better contrast.
    
    Parameters:
        image: 2D image with values in [0, 1]
    
    Returns:
        Equalized image in [0, 1]
    """
    # Convert to 8-bit
    img_uint8 = np.uint8(image * 255)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(img_uint8)
    
    # Normalize back to [0, 1]
    return equalized.astype(np.float32) / 255.0

def make_multiwindow_image(image):
    """
    Create multi-channel input using different windowing strategies.
    
    Parameters:
        image: 2D CT slice in Hounsfield Units
    
    Returns:
        3-channel image (H, W, 3) with different windowing approaches
    """
    # Channel 1: Liver window (optimal for liver tissue)
    channel_1 = apply_window(image, window_width=150, window_level=30)
    
    # Channel 2: Custom window (broader range)
    channel_2 = apply_window(image, window_width=200, window_level=60)
    
    # Channel 3: Histogram equalized liver window
    channel_3 = histogram_equalize(channel_1)
    
    # Stack channels
    stacked = np.stack([channel_1, channel_2, channel_3], axis=-1)
    
    return stacked.astype(np.float32)

def preprocess_image(image):
    """Preprocess image using multi-windowing approach from notebook."""
    # Convert to grayscale if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Convert RGB to grayscale
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Resize to 256x256
    image = cv2.resize(image, (256, 256))
    
    # Apply multi-windowing preprocessing
    processed = make_multiwindow_image(image.astype(np.float32))
    
    # Add batch dimension
    processed = np.expand_dims(processed, axis=0)
    
    return processed


def predict_mask(image):
    """Predict segmentation mask using the loaded model."""
    global model
    if model is None:
        raise ValueError("Model not loaded. Please load a model first.")
    
    # Get prediction from model
    prediction = model.predict(image, verbose=0)[0]
    
    # Debug: Print prediction statistics
    print(f"Prediction shape: {prediction.shape}")
    print(f"Prediction min/max: {prediction.min():.4f}/{prediction.max():.4f}")
    
    # Debug: Check class probabilities
    for i in range(prediction.shape[-1]):
        class_prob = prediction[:, :, i]
        print(f"Class {i} - Mean prob: {class_prob.mean():.4f}, Max prob: {class_prob.max():.4f}")
    
    # Convert softmax probabilities to class labels
    mask = np.argmax(prediction, axis=-1)
    
    # Debug: Print class distribution
    unique, counts = np.unique(mask, return_counts=True)
    print(f"Class distribution: {dict(zip(unique, counts))}")
    
    # Apply confidence threshold to reduce false positives
    max_probs = np.max(prediction, axis=-1)
    confidence_threshold = 0.5  # Only keep predictions with >50% confidence
    mask[max_probs < confidence_threshold] = 0  # Set low-confidence pixels to background
    
    # Convert to visualization format: 0=background, 85=liver, 170=tumor
    mask_vis = np.zeros_like(mask, dtype=np.uint8)
    mask_vis[mask == 1] = 85   # Liver - green
    mask_vis[mask == 2] = 170  # Tumor - red
    
    return mask_vis


def create_liver_mask(mask):
    """Create liver-only mask in green color."""
    liver_mask = np.full((256, 256, 3), 255, dtype=np.uint8)  # Background - white
    liver_mask[mask == 85] = [0, 255, 0]  # Liver - green (BGR format)
    return liver_mask

def create_combined_mask(mask):
    """Create combined liver+tumor mask with different colors."""
    combined_mask = np.full((256, 256, 3), 255, dtype=np.uint8)  # Background - white
    combined_mask[mask == 85] = [0, 255, 0]   # Liver - green (BGR format)
    combined_mask[mask == 170] = [0, 0, 255]  # Tumor - red (BGR format)
    return combined_mask

def overlay_mask(original, mask):
    """Overlay segmentation mask on original image."""
    # Resize original to match mask size (256x256)
    if len(original.shape) == 3:
        original_resized = cv2.resize(original, (256, 256))
    else:
        original_resized = cv2.resize(original, (256, 256))
        # Convert grayscale to RGB for proper overlay
        original_resized = cv2.cvtColor(original_resized, cv2.COLOR_GRAY2RGB)
    
    # Create colored mask
    mask_colored = np.zeros((256, 256, 3), dtype=np.uint8)
    mask_colored[mask == 85] = [0, 255, 0]     # Liver - green (BGR format)
    mask_colored[mask == 170] = [0, 0, 255]    # Tumor - red (BGR format)
    
    # Blend original image with colored mask
    blended = cv2.addWeighted(original_resized, 0.7, mask_colored, 0.3, 0)
    
    return blended


def image_to_base64(img):
    """Convert image to base64 string for HTML display."""
    # Convert BGR to RGB for web display
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
    
    _, buffer = cv2.imencode('.png', img_rgb)
    return base64.b64encode(buffer).decode('utf-8')


def read_image(file_path):
    """Handle PNG/JPG and NIfTI image loading."""
    if file_path.endswith(('.png', '.jpg', '.jpeg')):
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError(f"Could not load image: {file_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif file_path.endswith(('.nii', '.nii.gz')):
        try:
            nifti_img = nib.load(file_path)
            image = nifti_img.get_fdata()
            
            # Handle 3D volumes by taking middle slice
            if len(image.shape) == 3:
                mid_slice = image.shape[2] // 2
                image = image[:, :, mid_slice]
            
            # Normalize to 0-255 range
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            image = image.astype(np.uint8)
            
            # Convert grayscale to RGB for consistency
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        except Exception as e:
            raise ValueError(f"Error loading NIfTI file {file_path}: {str(e)}")
    else:
        raise ValueError("Unsupported file format. Supported: PNG, JPG, JPEG, NIfTI (.nii, .nii.gz)")
    
    return image


# ---------- Flask Routes ----------

@app.route('/')
def home():
    return send_from_directory('templates', 'index.html')


@app.route('/health')
def health_check():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "current_model": current_model_name
    })


@app.route('/debug_prediction', methods=['POST'])
def debug_prediction():
    """Debug endpoint to inspect raw prediction probabilities."""
    try:
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400

        filename = file.filename
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        if model is None:
            return jsonify({"success": False, "error": "Model not loaded"}), 500

        # Read and preprocess image
        image = read_image(file_path)
        processed = preprocess_image(image)
        
        # Get raw prediction
        prediction = model.predict(processed, verbose=0)[0]
        
        # Calculate statistics
        stats = {
            "shape": prediction.shape,
            "min": float(prediction.min()),
            "max": float(prediction.max()),
            "classes": []
        }
        
        for i in range(prediction.shape[-1]):
            class_prob = prediction[:, :, i]
            stats["classes"].append({
                "class_id": i,
                "mean_prob": float(class_prob.mean()),
                "max_prob": float(class_prob.max()),
                "min_prob": float(class_prob.min())
            })
        
        # Get argmax mask
        mask = np.argmax(prediction, axis=-1)
        unique, counts = np.unique(mask, return_counts=True)
        stats["class_distribution"] = dict(zip(unique.tolist(), counts.tolist()))
        
        # Clean up
        try:
            os.remove(file_path)
        except:
            pass
            
        return jsonify({"success": True, "prediction_stats": stats})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/switch_model', methods=['POST'])
def switch_model():
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        if not model_name:
            return jsonify({"success": False, "error": "No model name provided"}), 400

        model_path = os.path.join('.', model_name)
        if not os.path.exists(model_path):
            return jsonify({"success": False, "error": f"Model '{model_name}' not found"}), 404

        load_keras_model(model_path)
        return jsonify({"success": True, "model": model_name})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/upload', methods=['POST'])
def upload_image():
    try:
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400

        filename = file.filename
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Check if model is loaded
        if model is None:
            return jsonify({"success": False, "error": "Model not loaded. Please load a model first."}), 500

        # Read and preprocess image
        image = read_image(file_path)
        processed = preprocess_image(image)
        
        # Get prediction
        mask = predict_mask(processed)
        
        # Resize original image to 256x256 for consistency
        if len(image.shape) == 3:
            original_resized = cv2.resize(image, (256, 256))
        else:
            original_resized = cv2.resize(image, (256, 256))
            original_resized = cv2.cvtColor(original_resized, cv2.COLOR_GRAY2RGB)
        
        # Create three separate images
        # 1. Original CT image
        ct_image = original_resized
        
        # 2. Liver-only mask (red)
        liver_mask = create_liver_mask(mask)
        
        # 3. Combined liver+tumor mask
        combined_mask = create_combined_mask(mask)
        
        # Convert to base64
        ct_encoded = image_to_base64(ct_image)
        liver_encoded = image_to_base64(liver_mask)
        combined_encoded = image_to_base64(combined_mask)

        # Clean up uploaded file
        try:
            os.remove(file_path)
        except:
            pass  # Ignore cleanup errors

        return jsonify({
            "success": True, 
            "ct_image": ct_encoded,
            "liver_mask": liver_encoded,
            "combined_mask": combined_encoded,
            "model_used": current_model_name
        })

    except Exception as e:
        print(f"❌ Error: {e}")
        # Clean up uploaded file on error
        try:
            if 'file_path' in locals():
                os.remove(file_path)
        except:
            pass
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    # Load default model (best_dice.keras)
    default_model = "best_dice.keras"
    if os.path.exists(default_model):
        load_keras_model(default_model)
    else:
        print("⚠️ No model found. Please place best_dice.keras in the same folder.")

    app.run(host="0.0.0.0", port=5000, debug=True)
