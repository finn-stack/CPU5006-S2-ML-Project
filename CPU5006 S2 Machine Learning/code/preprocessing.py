# ==================================================
# Imports
# ==================================================
from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt

# ==================================================
# Preprocessing Function
# ==================================================
# this is a function that preprocesses the data for the Fashion MNIST dataset. 
# It loads the dataset, normalizes the pixel values, 
# reshapes the data for both fully connected and convolutional neural networks
# and visualizes some sample images.
def preprocess_data(): 
    #==================================================
    # Configuration / Constants
    # ==================================================
    # Fashion-MNIST stores clothing categories as numerical labels
    # ranging from 0-9 
    #
    # This list maps each numerical label to its corresponding clothing catagory, making the datase easier to inmterperate when displaying the images, 
    # analysising the predictions presenting the results.
    class_names = [
        "T-shirt/Top"
        "Trousers"
        "Pullover"
        "Dress"
        "Coat"
        "Sandel"
        "Shirt"
        "Sneaker"
        "Bag"
        "Ankle Boot"
    ]

    # ==================================================
    # Load Dataset
    # ==================================================
    # The Fashion-MNIST dataset is loaded directly through the
    # TensorFlow/Keras dataset API.
    #
    # This provides a reliable and reproducible source of data
    # without requiring manual downloads or additional file
    # handling within the project.
    (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
    
    # ===================================================
    # Display Dataset Information 
    # ===================================================
    # Dataset information is displayed to verify that the 
    # dataset has been loaded correctly and contains the
    # expected number of images, labels and sample.
    #
    # This helps identify any loading or processing  issues bedoife the model training begins #
    print(f"Training images shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Testing images shape: {X_test.shape}")
    print(f"Testing labels shape: {y_test.shape}")
    print(f"Number of training samples: {len(X_train)}")
    print(f"Number of testing samples: {len(X_test)}")
    print(f"Number of classes: {len(class_names)}")
