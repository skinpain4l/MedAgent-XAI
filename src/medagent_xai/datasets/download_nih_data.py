
import os
import shutil
from huggingface_hub import snapshot_download, HfFolder

print("Starting NIH Chest X-ray sample dataset download...")

# Define the target local directory
local_data_dir = "/content/MedAgent-XAI/src/medagent_xai/datasets/nih_sample/"

# Ensure the target directory exists
os.makedirs(local_data_dir, exist_ok=True)
print(f"Ensured local directory exists: {local_data_dir}")

# Attempt to get Hugging Face token from environment variable
HUGGING_FACE_TOKEN = os.environ.get('HF_TOKEN')

if HUGGING_FACE_TOKEN:
    HfFolder.save_token(HUGGING_FACE_TOKEN)
    print("Hugging Face token loaded from environment variable.")
else:
    print("Warning: Hugging Face token not found in environment variable (HF_TOKEN). Proceeding without explicit authentication. If the dataset is private, this download will fail.")

# Check if the directory is not empty (already downloaded)
if os.listdir(local_data_dir):
    print(f"Directory {local_data_dir} is not empty. Skipping download.")
    print("To force re-download, delete the contents of the directory first.")
else:
    # Download the dataset
    try:
        downloaded_path = snapshot_download(
            repo_id="Sohaibsoussi/NIH-Chest-X-ray-dataset-small", # Corrected repo_id
            repo_type="dataset",
            local_dir=local_data_dir,
            local_dir_use_symlinks=False
        )
        print(f"Successfully downloaded dataset to: {downloaded_path}")
    except Exception as e:
        print(f"Error during dataset download: {e}")

print("Verifying downloaded files...")
# List the contents of the downloaded directory to verify
if os.path.exists(local_data_dir):
    downloaded_files = os.listdir(local_data_dir)
    if downloaded_files:
        print(f"Files in {local_data_dir}:")
        for item in downloaded_files:
            print(f"- {item}")
    else:
        print(f"No files found in {local_data_dir} after download.")
else:
    print(f"Download directory {local_data_dir} does not exist.")

print("NIH Chest X-ray sample dataset download script finished.")
