# ==================================================
# Imports
# ==================================================
# Pandas is used to organise prediction results
# into a structured table.
#
# This allows the results to be exported into
# a CSV file for further analysis.
import os
import numpy as np
import joblib
from tensorflow import keras

# ==================================================
# Configuration / Constants
# ==================================================
# This constant defines the directory used to
# store trained machine learning models.
#
# Keeping the directory name in one place makes
# it easier to change where models are saved.
MODEL_DIRECTORY = "saved_models"

# ==================================================
# Display Model Information
# ==================================================
# This function displays the names of the trained
# models and their corresponding training times.
#
# This allows the training times of different
# machine learning models to be compared.

def display_model_information(models):

    print("\nTrained Model Information")
    print("=" * 40)

    for model_name in models["models"]:

        print(f"\nModel: {model_name}")

        training_time = models["training_times"][model_name]

        print(f"Training Time: {training_time:.2f} seconds")

# ==================================================
# Create Model Directory
# ==================================================
def create_model_directory():

    os.makedirs(
        MODEL_DIRECTORY,
        exist_ok=True
    )

    print("Model directory is ready.")

# ==================================================
# Prediction Function
# ==================================================
def make_predictions(models, model_name, X_test_flat, X_test_cnn):

    if model_name not in models["models"]:
        raise ValueError(f"Model '{model_name}' was not found.")

    if model_name == "cnn":
        predictions = models["models"]["cnn"].predict(
            X_test_cnn,
            verbose=0
        )
        return np.argmax(predictions, axis=1)

    return models["models"][model_name].predict(X_test_flat)

# ==================================================
# Prediction Confidence Function
# ==================================================
def get_prediction_confidence(model, model_name, X_test_flat, X_test_cnn):

    if model_name == "cnn":
        return model.predict(X_test_cnn, verbose=0)

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test_flat)

    return None

# ==================================================
# Display Model Information
# ==================================================
def display_model_information(models):
    print("\nTrained Model Information")
    print("=" * 40)
    for model_name in models["models"]:
        print(f"\nModel: {model_name}")
        training_time = models["training_times"][model_name]
        print(f"Training Time: {training_time:.2f} seconds")

# ==================================================
# Save Trained Models
# ==================================================
def save_trained_models(models):
    create_model_directory()
    for model_name, model in models["models"].items():
        if model_name == "cnn":
            model.save(
                os.path.join(
                    MODEL_DIRECTORY,
                    "cnn.keras"
                )
            )
        else:
            joblib.dump(
                model,
                os.path.join(
                    MODEL_DIRECTORY,
                    f"{model_name}.joblib"
                )
            )
        print(f"{model_name} saved successfully.")

# ==================================================
# Load Trained Models
# ==================================================
def load_trained_models(models):
    for model_name in models["models"]:
        if model_name == "cnn":
            file_path = os.path.join(MODEL_DIRECTORY, "cnn.keras")
            models["models"][model_name] = keras.models.load_model(file_path)
        else:
            file_path = os.path.join(
                MODEL_DIRECTORY,
                f"{model_name}.joblib"
            )
            models["models"][model_name] = joblib.load(file_path)

        print(f"{model_name} loaded successfully.")

    return models

# ==================================================
# Test Utility Functions
# ==================================================
if __name__ == "__main__":
    # Train models, then save them
    from preprocessing import preprocess_data
    from train_model import train_models

    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    models = train_models(X_train_flat, X_train_cnn, y_train)

    save_trained_models(models)






