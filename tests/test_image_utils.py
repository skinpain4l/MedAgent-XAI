
import pytest
import numpy as np
from PIL import Image
from medagent_xai.utils.image_utils import preprocess_image

def test_preprocess_output_shape(tmp_path):
    # Create a dummy image file
    img_path = tmp_path / "test_xray.png"
    Image.new('RGB', (500, 500), color='white').save(img_path)
    
    processed_img = preprocess_image(str(img_path))
    # Standard check for (1, 320, 320, 3)
    assert processed_img.shape == (1, 320, 320, 3), f"Wrong shape: {processed_img.shape}"
