
import os
import subprocess
from pathlib import Path
import importlib.metadata

# Suppress Pydantic deprecation warnings that often occur with CrewAI/Langchain
os.environ['PYDANTIC_V1_WARNING'] = 'False'

print("Executing setup_environment.py")

project_root = "/content/MedAgent-XAI/"

medagent_xai_structure = [
    f"{project_root}.gitignore",
    f"{project_root}README.md",
    f"{project_root}requirements.txt",
    f"{project_root}data/",
    f"{project_root}data/raw/",
    f"{project_root}data/processed/",
    f"{project_root}models/",
    f"{project_root}models/checkpoints/",
    f"{project_root}src/",
    f"{project_root}src/medagent_xai/",
    f"{project_root}src/medagent_xai/__init__.py",
    f"{project_root}src/medagent_xai/agents/",
    f"{project_root}src/medagent_xai/agents/__init__.py",
    f"{project_root}src/medagent_xai/datasets/",
    f"{project_root}src/medagent_xai/datasets/__init__.py",
    f"{project_root}src/medagent_xai/models/",
    f"{project_root}src/medagent_xai/models/__init__.py",
    f"{project_root}src/medagent_xai/utils/",
    f"{project_root}src/medagent_xai/utils/__init__.py",
    f"{project_root}src/medagent_xai/main.py",
    f"{project_root}src/medagent_xai/config.py",
    f"{project_root}notebooks/",
    f"{project_root}docs/",
    f"{project_root}tests/",
    f"{project_root}config/"
]

def create_project_structure(structure_list):
    print("\n--- Creating project structure ---")
    for item in structure_list:
        path_obj = Path(item)
        if item.endswith('/'):  # It's a directory
            path_obj.mkdir(parents=True, exist_ok=True)
            print(f"  Created directory: {path_obj}/")
        else:  # It's a file
            path_obj.parent.mkdir(parents=True, exist_ok=True) # Ensure parent directories exist
            if path_obj.name == '__init__.py':
                with open(path_obj, 'w') as f:
                    f.write('# Auto-generated init\n')
                print(f"  Created __init__.py file with content: {path_obj}")
            elif path_obj.suffix == '.py':
                with open(path_obj, 'w') as f:
                    f.write('class MyClass:\n    pass\n\ndef my_function():\n    pass\n')
                print(f"  Created .py file with placeholder content: {path_obj}")
            else:
                with open(path_obj, 'a') as f:
                    pass  # Just create an empty file
                print(f"  Created empty file: {path_obj}")
    print("--- Project structure creation complete ---")

def safe_install_dependencies(requirements_path):
    print("\n--- Installing dependencies ---")
    print(f"Setting PYDANTIC_V1_WARNING=False to suppress Pydantic v2 warnings.")
    try:
        pydantic_version = importlib.metadata.version('pydantic')
        print(f"Detected Pydantic version: {pydantic_version}")
    except importlib.metadata.PackageNotFoundError:
        print("Pydantic not found initially.")

    print(f"Installing packages from {requirements_path}...")
    result = subprocess.run(["pip", "install", "-r", requirements_path, "--quiet"], capture_output=True, text=True)
    if result.returncode == 0:
        print("Dependencies installed successfully.")
    else:
        print("Error installing dependencies:")
        print(result.stderr)
    print("--- Dependency installation complete ---")

def verify_gpu():
    print("\n--- Verifying GPU access ---")
    try:
        import tensorflow as tf
        gpu_available = tf.config.list_physical_devices('GPU')
        if gpu_available:
            print(f"GPU is available: {gpu_available}")
            print("TensorFlow is configured to use GPU.")
        else:
            print("No GPU devices found. TensorFlow will run on CPU.")
    except ImportError:
        print("TensorFlow not installed. Cannot verify GPU.")
    print("--- GPU verification complete ---")

def print_package_versions():
    print("\n--- Printing key package versions ---")
    packages = ['crewai', 'tensorflow', 'pydantic', 'langchain_openai']
    for pkg in packages:
        try:
            version = importlib.metadata.version(pkg)
            print(f"  {pkg}: {version}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  {pkg}: Not installed")
    print("--- Package version display complete ---")

if __name__ == "__main__":
    # Ensure the project_root directory exists
    Path(project_root).mkdir(parents=True, exist_ok=True)

    # Re-create requirements.txt to ensure it's available for the script
    requirements_file_path = Path(project_root) / 'requirements.txt'
    with open(requirements_file_path, 'w') as f:
        f.write("""crewai==0.28.8
crewai_tools==0.1.7
langchain_openai==0.0.5
python-dotenv==1.0.0
tensorflow>=2.15.0
streamlit
gradio
huggingface_hub
tavily-python==0.7.12
fastapi
uvicorn
pydantic[email]
""")
    print(f"Re-created {requirements_file_path}")

    create_project_structure(medagent_xai_structure)
    safe_install_dependencies(str(requirements_file_path))
    verify_gpu()
    print_package_versions()
    print("\nMedAgent-XAI environment setup script finished successfully.")
