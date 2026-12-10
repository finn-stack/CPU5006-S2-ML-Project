# ==================================================
# Imports
# ==================================================
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Flatten,
    Input,
    Conv2D,
    MaxPooling2D
)
import time

# ==================================================
# Training Function
# ==================================================
def train_models(
    X_train_flat,
    X_train_cnn,
    y_train
):
    RANDOM_STATE = 42
    MAX_ITERATIONS = 1000
    RANDOM_FOREST_TREES = 100
    NEURAL_NETWORK_EPOCHS = 10
    BATCH_SIZE = 32
    
    # ==================================================
    # Train Logistic Regression
    # ==================================================
    logistic_model = LogisticRegression(   
        max_iter=MAX_ITERATIONS,
        random_state=RANDOM_STATE
    )
    print("Training Logistic Regression...")
    logistic_start = time.time()

    logistic_model.fit(X_train_flat, y_train)

    logistic_time = time.time() - logistic_start
    
    # ==================================================
    # Train Random Forest
    # ==================================================
    random_forest_model = RandomForestClassifier(
        n_estimators=RANDOM_FOREST_TREES,
        random_state=RANDOM_STATE
    )
    print("Training Random Forest...")
    rf_start = time.time()

    random_forest_model.fit(X_train_flat, y_train)

    random_forest_time = time.time() - rf_start

    # ==================================================
    # Train Support Vector Machine
    # ==================================================
    svm_model = LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=1000
    )

    print("Training SVM...")
    svm_start = time.time()

    svm_model.fit(
        X_train_flat,
        y_train
    )

    svm_time = time.time() - svm_start

    # ==================================================
    # Train Convolutional Neural Network (CNN)
    # ==================================================
    cnn_model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax")
    ])

    cnn_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("Training CNN...")

    cnn_start = time.time()

    history = cnn_model.fit(
        X_train_cnn,
        y_train,
        epochs=NEURAL_NETWORK_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=0
    )

    cnn_time = time.time() - cnn_start

    print("All models trained successfully.")

    # ==================================================
    # Return Models and Data
    # ==================================================
    return {
        "cnn_history": history,
        "models": {
            "logistic_regression": logistic_model,
            "random_forest": random_forest_model,
            "svm": svm_model,
            "cnn": cnn_model
        },
        "training_times": {
            "logistic_regression": logistic_time,
            "random_forest": random_forest_time,
            "svm": svm_time,
            "cnn": cnn_time        
        }
    }

# ==================================================
# Test Training Function
# ==================================================
if __name__ == "__main__":
    from preprocessing import preprocess_data

    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    models = train_models(
        X_train_flat,
        X_train_cnn,
        y_train
    )

    print("Training completed successfully.")
