# ==================================================
# Imports
# ==================================================
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist

from preprocessing import preprocess_data
from train_model import train_models
from evaluate_model import evaluate_models
from utils import (
    display_model_information,
    save_trained_models,
    save_results
)
# ==================================================
# Main Function
# ==================================================
def main():  
    # ==================================================
    # Load and Preprocess Dataset
    # ==================================================
    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    # ==================================================
    # Train Models
    # ==================================================
    models = train_models(
        X_train_flat,
        X_train_cnn,
        y_train
    )

    # ==================================================
    # Display Model Information
    # ==================================================
    display_model_information(models)

    # ==================================================
    # Save Trained Models
    # ==================================================
    save_trained_models(models)
    
    # ==================================================
    # Evaluate Models
    # ==================================================
    results = evaluate_models(
        models,
        X_test_flat,
        X_test_cnn,
        y_test,
        class_names
    )

    # ==================================================
    # Display Final Results
    # ==================================================
    print("\nFinal Results")
    print(results)

    # ==================================================
    # Save Results
    # ==================================================
    save_results(results)
    
    return results

# ==================================================
# Run Application
# ==================================================
if __name__ == "__main__":

    main()
