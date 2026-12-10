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
    save_results,
    plot_training_curves,  
    plot_feature_maps,      
    plot_model_comparison,  
    plot_training_times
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

    # ==================================================
    # Generate Graphs for Report
    # ==================================================
    print("\nGenerating graphs for the report...")
    # Generate Training Curves (Accuracy/Loss)
    plot_training_curves(models["cnn_history"])
    # Generate Feature Maps (What the CNN sees)
    plot_feature_maps(models["models"]["cnn"], X_test_cnn)
    # Generate Accuracy Comparison Bar Chart
    plot_model_comparison(results)
    # Generate Training Time Comparison Bar Chart
    plot_training_times(models)
    print("\nAll graphs generated and saved to your folder.")
    
    return results

# ==================================================
# Run Application
# ==================================================
if __name__ == "__main__":

    main()
