import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# Import settings from our config file
from src.config import MODEL_SAVE_PATH, IMG_SIZE, TEST_DIR

def load_and_prep_image(img_path):
    """Loads and preprocesses an image to match the training data format."""
    # Load image, resize to config specifications (224x224)
    img = image.load_img(img_path, target_size=IMG_SIZE)
    
    # Convert to array and scale pixels between 0 and 1
    img_array = image.img_to_array(img) / 255.0
    
    # Expand dimensions to match batch format: (1, 224, 224, 3)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    
    return img, img_array_expanded

def predict_scan(img_path):
    print("\nLoading AI Model...")
    # Load the trained model
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    
    print(f"Analyzing scan: {os.path.basename(img_path)}")
    raw_img, processed_img = load_and_prep_image(img_path)

    # Make prediction
    prediction = model.predict(processed_img, verbose=0)[0][0]
    
    # Interpret the output
    # Our generator mapped NORMAL to 0 and PNEUMONIA to 1
    if prediction > 0.5:
        label = "PNEUMONIA DETECTED"
        confidence = prediction * 100
        color = 'red'
    else:
        label = "NORMAL (HEALTHY)"
        confidence = (1 - prediction) * 100
        color = 'green'

    print(f"Result: {label} ({confidence:.2f}% confidence)")

    # Simulate the Clinical Dashboard
    plt.figure(figsize=(6, 6))
    plt.imshow(raw_img, cmap='gray')
    plt.title(f"AI Diagnosis: {label}\nConfidence: {confidence:.2f}%", color=color, fontweight='bold')
    plt.axis('off')
    
    # Automatically save the plot to outputs folder for GitHub proof
    output_plot_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), '..', 'outputs', 'latest_prediction.png')
    os.makedirs(os.path.dirname(output_plot_path), exist_ok=True)
    plt.savefig(output_plot_path, bbox_inches='tight')
    print(f"✅ Prediction dashboard saved to: {output_plot_path}")
    
    # Display the pop-up
    plt.show()

if __name__ == "__main__":
    print("Searching for a test image...")
    
    # Safely navigate to the PNEUMONIA folder inside the test directory
    pneumonia_folder = os.path.join(TEST_DIR, "PNEUMONIA")
    
    # Grab a list of ALL .jpeg files in that folder
    available_images = glob.glob(os.path.join(pneumonia_folder, "*.jpeg"))

    if len(available_images) > 0:
        # Automatically select the first image it finds!
        test_image_path = available_images[0] 
        predict_scan(test_image_path)
    else:
        print(f"ERROR: Could not find any .jpeg images in {pneumonia_folder}")
        
        # Fallback: Try checking the NORMAL folder instead
        normal_folder = os.path.join(TEST_DIR, "NORMAL")
        available_normal_images = glob.glob(os.path.join(normal_folder, "*.jpeg"))
        
        if len(available_normal_images) > 0:
            print("Found images in the NORMAL folder instead. Testing...")
            test_image_path = available_normal_images[0]
            predict_scan(test_image_path)
        else:
             print("CRITICAL ERROR: Could not find any images to test. Please verify the dataset is unzipped in the data/ directory.")