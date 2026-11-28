"""
HS AI Solutions — Hugging Face Model Upload Utility
Uploads the 870 MB MiniStar-Q3_K_S.gguf model to Hugging Face Hub (Free Storage).
"""

import os
import sys
import getpass
from huggingface_hub import HfApi, create_repo

DEFAULT_MODEL_PATH = r"D:\MiniStar\MiniStar-Q3_K_S.gguf"
DEFAULT_REPO_ID = "25it038-beep/MINI-STAR"

def main():
    print("=" * 70)
    print("HS AI SOLUTIONS — HUGGING FACE MODEL UPLOADER")
    print("=" * 70)

    model_path = input(f"Enter local GGUF path [{DEFAULT_MODEL_PATH}]: ").strip() or DEFAULT_MODEL_PATH
    if not os.path.exists(model_path):
        print(f"Error: Model file does not exist at {model_path}")
        sys.exit(1)

    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Found model: {model_path} ({file_size_mb:.2f} MB)")

    repo_id = input(f"Enter Hugging Face repository ID [{DEFAULT_REPO_ID}]: ").strip() or DEFAULT_REPO_ID
    hf_token = os.environ.get("HF_TOKEN") or getpass.getpass("Enter your Hugging Face write token (from hf.co/settings/tokens): ").strip()

    if not hf_token:
        print("Error: Hugging Face token is required for upload.")
        sys.exit(1)

    api = HfApi(token=hf_token)

    print(f"\n1. Ensuring Hugging Face model repository '{repo_id}' exists...")
    try:
        create_repo(repo_id=repo_id, token=hf_token, repo_type="model", exist_ok=True)
        print("Repository is ready.")
    except Exception as e:
        print(f"Repository notice: {e}")

    filename = os.path.basename(model_path)
    print(f"\n2. Uploading {filename} ({file_size_mb:.2f} MB) to {repo_id}...")
    print("This may take 1-3 minutes depending on your internet connection...")

    try:
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="model"
        )
        print(f"\nSUCCESS: {filename} uploaded successfully to https://huggingface.co/{repo_id}")
        print("Your model is now ready for Streamlit Community Cloud free deployment!")
    except Exception as e:
        print(f"Upload failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
