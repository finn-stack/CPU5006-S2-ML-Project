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
