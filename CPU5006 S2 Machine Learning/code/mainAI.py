# ==================================================
# Generative AI Declaration
# ==================================================
# Generative AI tools (DeepSeek and Gemini) were used to 
# assist with formatting, structuring the code and debugging.
# No AI was used to generate the code itself. 
# All AI-generated content was reviewed and edited by me and 
# all data analysis, interpretations and discussions are my own work.

# ==================================================
# External Source References
# ==================================================
# The following resources were used to structure the 
# overall machine learning pipeline and workflow:
#
# 1. TensorFlow/Keras Documentation (Saving models): 
#    https://www.tensorflow.org/guide/keras/save_and_load
# 2. Scikit-Learn Documentation (Model evaluation): 
#    https://scikit-learn.org/stable/modules/model_evaluation.html
# 3. Matplotlib Documentation (Saving figures): 
#    https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html

# ==================================================
# Imports
# ==================================================
# Import project modules responsible for
# preprocessing, model training and evaluation.
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist

from preprocessing import preprocess_data
from train_model import train_models
from evaluate_model import evaluate_models
# Import utility functions used to display model
# information, save trained models and generate
# visualisations for the final report.
from utils import (
    display_model_information,
    save_trained_models,
    plot_training_curves,  
    plot_feature_maps,      
    plot_model_comparison,  
    plot_training_times
)
# ==================================================
# Main Function
# ==================================================
# This function controls the complete machine
# learning workflow.
#
# The workflow follows the sequence:
#
# Dataset Loading
# →
# Data Preprocessing
# →
# Model Training
# →
# Model Evaluation
# →
# Result Generation
#
# A central controller function was chosen to
# improve organisation and ensure each project
# component executes in the correct order.
def main():  
    # ==================================================
    # Load and Preprocess Dataset
    # ==================================================
    # The Fashion-MNIST dataset is loaded and
    # preprocessed before model training begins.
    #
    # This stage performs dataset inspection,
    # visualisation, normalisation and reshaping.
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
    # Display model names and training times.
    #
    # This provides a summary of the trained
    # classifiers and their computational cost.
    display_model_information(models)

    # ==================================================
    # Save Trained Models
    # ==================================================
    # Save all trained models for future reuse.
    #
    # Storing trained models removes the need
    # to repeat computationally expensive
    # training processes.
    save_trained_models(models)
    
    # ==================================================
    # Evaluate Models
    # ==================================================
    # Evaluate all trained models using the
    # unseen Fashion-MNIST test dataset.
    #
    # Model performance is measured using
    # accuracy, precision, recall, F1-score
    # and confusion matrices.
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
    # Display the final comparison table.
    #
    # This allows the best-performing model
    # to be identified and analysed.
    print("\nFinal Results")
    print(results)

    # ==================================================
    # Generate Graphs for Report
    # ==================================================
    # Generate visualisations for inclusion
    # within the scientific paper.
    #
    # These figures provide graphical evidence
    # supporting the results and discussion
    # sections of the report.
    print("\nGenerating graphs for the report...")
    # Generate CNN learning curve graphs.
    plot_training_curves(models["cnn_history"])
    # Generate CNN feature map visualisations.
    plot_feature_maps(models["models"]["cnn"], X_test_cnn)
    # Generate model comparison graph.
    plot_model_comparison(results)
    # Generate training time comparison graph.
    plot_training_times(models["training_times"])
    
    print("\nAll graphs generated and saved to your folder.")

    # Return the final results table to the
    # calling program.
    return results

# ==================================================
# Run Application
# ==================================================
# Execute the complete machine learning workflow
# when the file is run directly.
if __name__ == "__main__":

    main()


