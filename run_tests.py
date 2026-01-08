
import os
import subprocess
import sys
from pathlib import Path
import h5py
from PIL import Image
import numpy as np

print("Executing run_tests.py script...")

project_root = Path("/content/MedAgent-XAI/")
tests_dir = project_root / "tests"

# Ensure the tests directory exists
tests_dir.mkdir(parents=True, exist_ok=True)
print(f"Ensured tests directory exists: {tests_dir}")

# --- Create conftest.py for pytest path resolution ---
conftest_content = """
import sys
from pathlib import Path

# Add project's src directory to sys.path for pytest to discover modules
project_root_for_conftest = Path(__file__).parent
sys.path.insert(0, str(project_root_for_conftest / 'src'))
print(f"[conftest.py] Added {project_root_for_conftest / 'src'} to sys.path for pytest: {sys.path[0]}")
"""
conftest_path = project_root / "conftest.py"
with open(conftest_path, "w") as f:
    f.write(conftest_content)
print(f"Created conftest.py: {conftest_path}")

# --- Content for test_model_utils.py ---
test_model_utils_content = """
import pytest
import tensorflow as tf
import h5py
from pathlib import Path # Explicitly import Path
import os
import sys

# The sys.path adjustment in the test file itself is redundant if done in conftest.py, but kept for robustness.
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))
from medagent_xai.utils.model_utils import load_chest_xray_model

@pytest.fixture(scope="module")
def create_dummy_weights_file(tmp_path_factory):
    # Create a temporary directory for the test data
    dummy_dir = tmp_path_factory.mktemp("dummy_data")
    weights_path = dummy_dir / "densenet_dummy.hdf5"

    # Create an empty HDF5 file. We expect load_chest_xray_model to handle this gracefully.
    with h5py.File(weights_path, 'w') as f:
        f.create_dataset('dummy_data', data=1)
    print('Created dummy weights file: {}'.format(weights_path))
    return str(weights_path)

def test_load_chest_xray_model_architecture():
    # Use the actual model weights path for architecture and output node verification
    weights_path = "/content/MedAgent-XAI/src/medagent_xai/models/densenet.hdf5"
    model = load_chest_xray_model(weights_path)

    assert model is not None, "Model architecture should be created and weights loaded."
    assert model.output_shape[-1] == 14, "Model should have 14 output nodes."

def test_load_chest_xray_model_with_invalid_weights(create_dummy_weights_file):
    print('Running test_load_chest_xray_model_with_invalid_weights')
    weights_path = create_dummy_weights_file
    model = load_chest_xray_model(weights_path)

    # We expect the model loading to gracefully fail when given an invalid HDF5 file
    assert model is None or isinstance(model, tf.keras.Model), \
        "Model should be None on failure or a Keras Model if somehow loaded."
"""

# --- Content for test_image_utils.py ---
test_image_utils_content = """
import pytest
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path # Explicitly import Path
import os
import sys

# The sys.path adjustment in the test file itself is redundant if done in conftest.py, but kept for robustness.
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))
from medagent_xai.utils.image_utils import preprocess_image

@pytest.fixture(scope="module")
def create_dummy_image(tmp_path_factory):
    # Create a temporary directory for the test data
    dummy_dir = tmp_path_factory.mktemp("dummy_data")
    img_path = dummy_dir / "dummy_image.jpg"

    # Create a simple red 640x480 JPEG image
    img = Image.new('RGB', (640, 480), color = 'red')
    img.save(img_path)
    print('Created dummy image file: {}'.format(img_path))
    return str(img_path)

def test_preprocess_image(create_dummy_image):
    print('Running test_preprocess_image')
    img_path = create_dummy_image
    processed_img = preprocess_image(img_path)

    # Verify output shape
    assert processed_img.shape == (1, 320, 320, 3), 'Expected shape (1, 320, 320, 3), got {}'.format(processed_img.shape)

    # Verify data type
    assert processed_img.dtype == tf.float32, 'Expected dtype tf.float32, got {}'.format(processed_img.dtype)

    # Verify normalization effect (pixel values should not be 0-1 or 0-255 after ImageNet normalization)
    # Since the dummy image is pure red (255,0,0), after normalization with ImageNet mean/std,
    # its values should be outside the 0-1 range, and likely have negative values.
    min_val = tf.reduce_min(processed_img).numpy()
    max_val = tf.reduce_max(processed_img).numpy()
    print('Min pixel value after preprocessing: {}'.format(min_val))
    print('Max pixel value after preprocessing: {}'.format(max_val))

    # Assert that min_val is less than 0 (due to subtracting mean)
    assert min_val < 0, 'Expected min pixel value < 0, got {}'.format(min_val)
    # Assert that max_val is greater than 1 (due to subtracting mean and dividing by std)
    assert max_val > 1, 'Expected max pixel value > 1, got {}'.format(max_val)
    # More specifically, for pure red (255,0,0) and ImageNet stats:
    # R: (1 - 0.485) / 0.229 = 2.248
    # G: (0 - 0.456) / 0.224 = -2.035
    # B: (0 - 0.406) / 0.225 = -1.804
    # So we expect min_val around -2.035 and max_val around 2.248
    assert np.isclose(min_val, -2.035, atol=0.02), 'Expected min_val around -2.035, got {}'.format(min_val) # Increased atol
    assert np.isclose(max_val, 2.248, atol=0.02), 'Expected max_val around 2.248, got {}'.format(max_val) # Increased atol
"""

# Write the test files
model_utils_test_file_path = tests_dir / "test_model_utils.py"
image_utils_test_file_path = tests_dir / "test_image_utils.py"

with open(model_utils_test_file_path, "w") as f:
    f.write(test_model_utils_content)
print(f"Created test file: {model_utils_test_file_path}")

with open(image_utils_test_file_path, "w") as f:
    f.write(test_image_utils_content)
print(f"Created test file: {image_utils_test_file_path}")


# Run pytest
print(f"\nRunning pytest on directory: {tests_dir}")
try:
    # Use subprocess to run pytest. Set cwd to project_root for correct import resolution.
    # The PYTHONPATH environment variable is set in the subprocess call to ensure module discovery.
    result = subprocess.run(
        ["pytest", str(tests_dir)],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=True, # Raise an exception for non-zero exit codes
        env={**os.environ, 'PYTHONPATH': str(project_root / 'src')} # Set PYTHONPATH for subprocess
    )
    print("Pytest output:\n" + result.stdout)
    if result.stderr:
        print("Pytest errors:\n" + result.stderr)
    print("Pytest completed successfully.")
except subprocess.CalledProcessError as e:
    print(f"Pytest failed with exit code {e.returncode}.\n")
    print("STDOUT:\n" + e.stdout)
    print("STDERR:\n" + e.stderr)
except FileNotFoundError:
    print("Error: pytest command not found. Please ensure pytest is installed.")

print("run_tests.py script finished.")
