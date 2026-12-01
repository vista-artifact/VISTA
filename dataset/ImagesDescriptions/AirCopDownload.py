"""Downloads the AirCopBench images (Hugging Face dataset EasonFan/AirCopBench) into AirCopBench_Data/ at the
release root, where the split CSVs expect them (image_path = AirCopBench_Data/...). Resumable; retries on
server errors.

    python dataset/ImagesDescriptions/AirCopDownload.py
"""
import os
import time

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
local_dir = os.path.join(ROOT, "AirCopBench_Data")
os.makedirs(local_dir, exist_ok=True)

max_retries = 5
for attempt in range(max_retries):
    try:
        print(f"Download attempt {attempt + 1} -> {local_dir}")
        snapshot_download(
            repo_id="EasonFan/AirCopBench",
            repo_type="dataset",
            local_dir=local_dir,
            max_workers=4,                  # limited concurrency avoids server errors (HTTP 502)
        )
        print("Download finished.")
        break
    except Exception as e:
        print(f"Error: {e}")
        if attempt < max_retries - 1:
            print("Retrying in 30 s ...")
            time.sleep(30)
        else:
            print("Max retries reached; run the script again later (it resumes).")
