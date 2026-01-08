
import tensorflow as tf
import numpy as np

def preprocess_image(path, H=320, W=320):
    """
    Loads, resizes, and normalizes an image for the DenseNet121 model.
    Based on load_image function from reference util.py.

    Args:
        path (str): Path to the image file.
        H (int): Target height for resizing.
        W (int): Target width for resizing.

    Returns:
        tf.Tensor: Preprocessed image tensor with an added batch dimension.
    """
    print(f"Preprocessing image: {path}")

    # Load image
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3)  # Ensure 3 channels (RGB)

    # Convert to float and resize
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, (H, W))

    # Normalize pixel values using standard ImageNet mean and std
    # Fallback to standard ImageNet mean and std if not provided in a dataframe context
    mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    img = (img - mean) / std

    # Add batch dimension (model expects a batch of images)
    img = tf.expand_dims(img, axis=0)

    print("Image preprocessing complete.")
    return img

if __name__ == '__main__':
    print("This is image_utils.py. Ready for import.")
