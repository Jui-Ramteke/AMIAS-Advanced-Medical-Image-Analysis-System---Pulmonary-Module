import os
import matplotlib.pyplot as plt
from src.preprocess import get_data_generators
from src.model import build_model
from src.config import EPOCHS, MODEL_SAVE_PATH, OUTPUT_DIR

def train_and_evaluate():
    print("--- Starting AI Medical Image Analysis Pipeline ---")
    train_gen, test_gen = get_data_generators()

    model = build_model()

    print(f"Beginning training for {EPOCHS} epochs...")
    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=EPOCHS
    )

    # Save the trained model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"✅ Model successfully saved to: {MODEL_SAVE_PATH}")

    # Generate and save the accuracy graph for GitHub proof
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation (Test) Accuracy')
    plt.title('Model Accuracy - Pneumonia Detection')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    
    plot_path = os.path.join(OUTPUT_DIR, 'accuracy_plot.png')
    plt.savefig(plot_path)
    print(f"✅ Accuracy plot saved to: {plot_path}")
    print("--- Pipeline Complete ---")

if __name__ == "__main__":
    train_and_evaluate()