import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Model

def load_chest_xray_model(weights_path):
    """
    Initializes a DenseNet121 model with 14 output nodes and loads weights.
    Using pooling='avg' in the constructor results in a 241-layer base.
    """
    print(f"Loading model architecture and weights from {weights_path}...")
    
    # 1. Instantiate the base model with built-in average pooling
    # This aligns the architecture with the 241-layer weight file
    base_model = DenseNet121(
        weights=None,
        include_top=False,
        input_shape=(320, 320, 3),
        pooling='avg'
    )
    
    # 2. Add the final dense layer for the 14 NIH pathologies
    predictions = Dense(14, activation='sigmoid', name='predictions')(base_model.output)
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # 3. Load the weights
    try:
        model.load_weights(weights_path)
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Direct weight load failed: {e}. Attempting by_name=True...")
        try:
            model.load_weights(weights_path, by_name=True)
            print("Weights loaded successfully using by_name=True.")
        except Exception as e_inner:
            print(f"Critical error loading weights: {e_inner}")
            return None
            
    # 4. Compile for consistency
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("Model loaded and compiled successfully.")
    return model
