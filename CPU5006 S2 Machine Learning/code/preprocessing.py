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
# The following official documentation and resources were 
# used to understand data loading and preprocessing for 
# Fashion-MNIST:
#
# 1. TensorFlow/Keras Documentation (Fashion-MNIST Dataset): 
#    https://www.tensorflow.org/api_docs/python/tf/keras/datasets/fashion_mnist
# 2. Original Fashion-MNIST Dataset Repository: 
#    https://github.com/zalandoresearch/fashion-mnist
# 3. Matplotlib Documentation (imshow & subplots): 
#    https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html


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
        "T-shirt",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle Boot"
    ]
    # Note:
    # These class labels are defined by the official Fashion-MNIST
    # dataset and have been retained unchanged throughout the project.
    # Some footwear images labelled as "Sandal" may visually resemble
    # high-heeled shoes; however, Fashion-MNIST groups these items
    # within the Sandal category rather than providing a separate
    # high-heel classification.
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

    print("Class Names:")
    for class_name in class_names:
        print(f"- {class_name}")
    # ==================================================
    # Visualise Sample Images
    # ==================================================
    # Sample images are displayed before preprocessing and
    # model training to verify that the dataset has loaded
    # correctly and that labels correspond to the correct
    # clothing categories.
    #
    # A grid layout was chosen as it allows multiple classes
    # to be inspected at the same time, making it easier to
    # identify incorrect labels, corrupted images or loading
    # issues before training begins.
    #
    # Matplotlib is used because it provides a simple and
    # effective method for visualising image-based datasets
    # within machine learning workflows.
    plt.figure(figsize = (12, 6))

    for i in range (10):
        plt .subplot (2, 5, i + 1)
        plt.imshow(X_train[i], cmap="gray")
        plt.title(class_names [y_train[i]])
        plt.axis ("off")

    plt.tight_layout()
    plt.show()
    # ==================================================
    # Normalise Data
    # ==================================================
    # Pixel values originally range from 0 to 255.
    #
    # The images are normalised to a range of 0 to 1 by
    # dividing by 255.0. This was chosen because machine
    # learning algorithms generally train more efficiently
    # when feature values are on a similar scale.
    #
    # Normalisation reduces the influence of large numerical
    # values, improves training stability and can help models 
    # covering areas more quickly when learning
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    # ==================================================
    # Reshape Data
    # ==================================================
    # Two versions of the dataset are created to support
    # different machine learning approaches used within
    # this project.
    #
    # Flattened datasets are created for traditional
    # machine learning algorithms such as Logistic
    # Regression, Random Forest and Support Vector
    # Machines, as these models require one-dimensional
    # feature vectors.
    #
    # Separate CNN datasets retain the original image
    # structure and add a channel dimension. This approach
    # was chosen because Convolutional Neural Networks
    # utilise spatial relationships between pixels to
    # identify image features more effectively than
    # flattened inputs.
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    X_train_cnn = X_train[..., None]
    X_test_cnn = X_test[..., None]
    # ==================================================
    # Return Processed Data
    # ==================================================
    # this section of code returns the processed data, including the flattened and 
    # reshaped images for both fully connected and convolutional neural networks, as well as 
    # the training and testing labels and class names.
    return (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    )
# ==================================================
# Test Preprocessing Function
# ==================================================
# This section tests the preprocessing function and
# verifies that the returned datasets have the
# expected dimensions for both machine learning
# and convolutional neural network models. 
if __name__ == "__main__":

    (
        X_train_flat,
        X_test_flat,
        X_train_cnn,
        X_test_cnn,
        y_train,
        y_test,
        class_names
    ) = preprocess_data()

    print("Preprocessing completed successfully.")

    print("Flattened training shape:", X_train_flat.shape)
    print("Flattened testing shape:", X_test_flat.shape)

    print("CNN training shape:", X_train_cnn.shape)
    print("CNN testing shape:", X_test_cnn.shape)





