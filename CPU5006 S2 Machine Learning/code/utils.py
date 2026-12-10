# ==================================================
# Imports
# ==================================================
# Import the pandas library to organize prediction results
# into a structured table, making it easier to export to a CSV file
import os
# Import the numpy library for efficient numerical computations
import numpy as np
# Import the joblib library for efficient saving and loading of models
import joblib
# Import the TensorFlow library for building and training neural networks
from tensorflow import keras
# Import the matplotlib library for creating visualizations and plots
import matplotlib.pyplot as plt
# Import the seaborn library for creating visually appealing statistical graphics
from tensorflow.keras.models import Model 

# ==================================================
# Configuration / Constants
# ==================================================
# Define the directory used to store trained machine learning models
# This makes it easier to change the model storage location in one place
MODEL_DIRECTORY = "saved_models"

# Define the directory used to store other project data or assets
DATA_DIRECTORY = "data"

# Define the directory used to store project logs or output files
OUTPUT_DIRECTORY = "output"

# ==================================================
# Display Model Information
# ==================================================
# This function displays the names of trained models
# and their training times to allow performance comparisons.

def display_model_information(models):
    
    # Check that the input is a dictionary.
    if not isinstance(models, dict):
        print("Error: Input is not a dictionary.")
        return

    # Check that the required model information is available.
    if not all(key in models for key in ["models", "training_times"]):
        print("Error: Dictionary must contain 'models' and 'training_times' keys.")
        return

    # Display a heading for the model information.
    print("\nTrained Model Information")
    print("=" * 40)

    # Display the training information for each model.
    for model_name in models["models"]:
        
        # Check that a training time exists for the current model.
        if model_name not in models["training_times"]:
            print(f"\nError: No training time found for model: {model_name}")
            continue

        # Display the model name.
        print(f"\nModel: {model_name}")

        # Retrieve the model's training time.
        training_time = models["training_times"][model_name]
        
        # Ensure the training time is a numeric value.
        if not isinstance(training_time, (int, float)):
            print(f"\nError: Training time for model {model_name} is not a numeric value.")
            continue

        # Display the training time to two decimal places.
        print(f"Training Time: {training_time:.2f} seconds")

# ==================================================
# Create Model Directory
# ==================================================
# This function creates the directory used to store
# trained machine learning models, ensuring a location
# is available when saving models.
def create_model_directory():
    # Create the directory if it does not already exist.
    # exist_ok=True prevents an error if it already exists.
    os.makedirs(
        MODEL_DIRECTORY,
        exist_ok=True
    )
    # Confirm that the model directory is ready.
    print("Model directory is ready.")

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
# This function generates predictions using a selected
# trained model to classify the test dataset.
def make_predictions(models, model_name, X_test_flat, X_test_cnn):
    # Check that the selected model exists.
    if model_name not in models["models"]:
        raise ValueError(f"Model '{model_name}' was not found.")
        
    # Use the CNN-compatible test data when the CNN is selected.
    if model_name == "cnn":
        predictions = models["models"]["cnn"].predict(
            X_test_cnn,
            verbose=0
        )
        
        # Return the class with the highest prediction probability.
        return np.argmax(predictions, axis=1)
        
    # Generate predictions using flattened test data
    # for traditional machine learning models.
    return models["models"][model_name].predict(X_test_flat)

# ==================================================
# Prediction Confidence Function
# ==================================================
# This function retrieves prediction probabilities to
# indicate how confident a model is in its predictions.
def get_prediction_confidence(model, model_name, X_test_flat, X_test_cnn):
   
    # Retrieve prediction probabilities from the CNN.
    if model_name == "cnn":
        return model.predict(X_test_cnn, verbose=0)

    # Check whether the model supports probability predictions.
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test_flat)

    # Return None if probability predictions are not supported.
    return None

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
# This function loads previously saved models so they
# can be used without repeating the training process.
def load_trained_models(models):
    
    # Iterate through the model names to load each model.
    for model_name in models["models"]:
        
        # Load the CNN using Keras.
        if model_name == "cnn":
            file_path = os.path.join(MODEL_DIRECTORY, "cnn.keras")
            models["models"][model_name] = keras.models.load_model(file_path)
            
        else:
            # Load traditional machine learning models using joblib.
            file_path = os.path.join(
                MODEL_DIRECTORY,
                f"{model_name}.joblib"
            )
            models["models"][model_name] = joblib.load(file_path)
            
        # Confirm that the model has been loaded successfully.
        print(f"{model_name} loaded successfully.")

    # Return the dictionary containing the loaded models.
    return models

# ==================================================
# Test Utility Functions
# ==================================================
# This section tests the utility functions by preprocessing
# the dataset, training the models and saving them.
if __name__ == "__main__":
    
    # Import the functions required for data preprocessing
    # and model training.
    from preprocessing import preprocess_data
    from train_model import train_models

    # Preprocess the dataset into training and testing data
    # for traditional machine learning models and the CNN.
    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    # Train the models using the prepared training data.
    models = train_models(X_train_flat, X_train_cnn, y_train)


    # Save the trained models for future use.
    save_trained_models(models)


# ==================================================
# Graphing Functions
# ==================================================
def plot_training_curves(history):
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.title('Training Accuracy')
    plt.legend()
    plt.savefig('training_curves.png')
    plt.close()

def plot_model_comparison(results_df):
    plt.bar(results_df['Model'], results_df['Accuracy'])
    plt.title('Accuracy Comparison')
    plt.savefig('accuracy_comparison.png')
    plt.close()

def plot_training_times(times):
    plt.bar(times.keys(), times.values())
    plt.title('Training Times')
    plt.savefig('training_time_comparison.png')
    plt.close()

def plot_feature_maps(cnn_model, X_test_cnn):
    model = Model(inputs=cnn_model.inputs, outputs=cnn_model.layers[0].output)
    maps = model.predict(X_test_cnn[0:1], verbose=0)
    
    for i in range(4):
        plt.subplot(1, 4, i+1)
        plt.imshow(maps[0, :, :, i], cmap='gray')
        plt.axis('off')
    plt.savefig('feature_maps.png')
    plt.close()

def plot_confusion_matrix(cm, classes):
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.savefig('confusion_matrix.png')
    plt.close()

def plot_misclassifications(X_test, y_test, preds, classes):
    wrong = np.where(preds != y_test)[0][:4] # Just 4 images
    
    for i, idx in enumerate(wrong):
        plt.subplot(1, 4, i+1)
        plt.imshow(X_test[idx].reshape(28,28), cmap='gray')
        plt.title(f"T:{classes[y_test[idx]]}\nP:{classes[preds[idx]]}", fontsize=8)
        plt.axis('off')
    plt.savefig('misclassifications.png')
    plt.close()




