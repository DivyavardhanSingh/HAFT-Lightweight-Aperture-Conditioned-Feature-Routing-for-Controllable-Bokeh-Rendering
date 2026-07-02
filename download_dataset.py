import os
from huggingface_hub import snapshot_download

def download_dataset():
    repo_id = "timseizinger/RealBokeh_3MP"
    local_dir = os.path.join("dataset", "RealBokeh_3MP")
    
    print(f"Starting download of {repo_id} to {local_dir}...")
    
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            local_dir_use_symlinks=False,  # Ensure actual files are present
            hf_token = "YOUR_HF_TOKEN_HERE"        )
        print("\nDownload completed successfully!")
        print(f"Dataset is located at: {os.path.abspath(local_dir)}")
        
    except Exception as e:
        print(f"\nAn error occurred during download: {e}")

if __name__ == "__main__":
    # Ensure dataset directory exists
    os.makedirs("dataset", exist_ok=True)
    download_dataset()
