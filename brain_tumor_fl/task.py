import os
import tensorflow as tf
from tensorflow import keras
from keras import layers
import numpy as np
from pathlib import Path

# Make TensorFlow log less verbose, but allow GPU info
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"  # Changed to 1 to see GPU info

# Configure GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Enabled memory growth for {len(gpus)} GPUs")
    except RuntimeError as e:
        print(e)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)



def load_model():
    """Load the pre-trained model and configure for GPU training."""
    model_path = Path("c:/Users/Vivek/Desktop/project/my_model.keras")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    # Load model with GPU support
    with tf.device('/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'):
        model = keras.models.load_model(model_path)
    
    # Re-compile the model with optimized settings for federated learning
    # Using a slightly higher learning rate for better convergence in FL
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),  # Increased from 1e-4
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    return model

def load_eval_model():
    """Load the pre-trained model and configure for GPU training."""
    model_path = Path("c:/Users/Vivek/Desktop/project/brain-tumor-fl/local_model.keras")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    # Load model with GPU support
    with tf.device('/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'):
        model = keras.models.load_model(model_path)
    
    # Re-compile the model with optimized settings for federated learning
    # Using a slightly higher learning rate for better convergence in FL
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),  # Increased from 1e-4
        loss="binary_crossentropy",
        metrics=["accuracy", "precision"]
    )
    
    return model

def get_data_augmentation():
    """Create data augmentation layer for training."""
    return keras.Sequential([
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomFlip("horizontal"),
    ], name="data_augmentation")


def load_data(partition_id, num_partitions):
    """Load and partition data for federated learning."""
    data_dir = Path("c:/Users/Vivek/Desktop/project/sim_data")
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found at {data_dir}")

    # Define image parameters matching the model input
    img_height = 150
    img_width = 150
    
    print(f"Loading data for partition {partition_id}/{num_partitions} from {data_dir}...")
    
    images = []
    labels = []
    
    # Iterate through 'yes' and 'no' folders
    class_names = ["no", "yes"]  # Binary classification: 0=no, 1=yes
    
    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            print(f"Warning: Class directory {class_dir} does not exist.")
            continue
             
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                try:
                    img = keras.utils.load_img(
                        img_path, 
                        color_mode="grayscale", 
                        target_size=(img_height, img_width)
                    )
                    img_array = keras.utils.img_to_array(img)
                    images.append(img_array)
                    labels.append(label)
                except Exception as e:
                    print(f"Failed to load {img_path}: {e}")

    x_data = np.array(images)
    y_data = np.array(labels)
    
    # Normalize pixel values to be between 0 and 1
    x_data = x_data / 255.0
    
    print(f"Total samples loaded: {len(x_data)}")

    # Partition the data with fixed seed for reproducibility
    # Use partition_id as seed modifier to ensure different but consistent partitions
    rng = np.random.RandomState(42 + partition_id)
    indices = rng.permutation(len(x_data))
    x_data = x_data[indices]
    y_data = y_data[indices]
    
    # Calculate partition size
    partition_size = len(x_data) // num_partitions
    start_index = partition_id * partition_size
    end_index = start_index + partition_size
    
    # Handle the last partition to include any remaining data
    if partition_id == num_partitions - 1:
        end_index = len(x_data)
        
    x_partition = x_data[start_index:end_index]
    y_partition = y_data[start_index:end_index]
    
    # Split into train and test (80/20)
    split_idx = int(len(x_partition) * 0.8)
    
    x_train = x_partition[:split_idx]
    y_train = y_partition[:split_idx]
    x_test = x_partition[split_idx:]
    y_test = y_partition[split_idx:]
    
    return x_train, y_train, x_test, y_test
