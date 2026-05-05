"""
============================================================
STEP 2: download_dataset.py
Download FER-2013 dataset from Kaggle and prepare folders
============================================================

BEFORE RUNNING:
1. Create a Kaggle account at https://www.kaggle.com
2. Go to Account Settings → API → Create New Token
3. Download kaggle.json and place it at:
   - Windows: C:/Users/<YourName>/.kaggle/kaggle.json
   - Linux/Mac: ~/.kaggle/kaggle.json

Then run: python download_dataset.py
"""

import os
import zipfile

def download_fer2013():
    print("=" * 50)
    print("Downloading FER-2013 Dataset from Kaggle...")
    print("=" * 50)

    # Download using Kaggle CLI
    os.system("kaggle datasets download -d msambare/fer2013")

    # Unzip
    if os.path.exists("fer2013.zip"):
        print("Extracting dataset...")
        with zipfile.ZipFile("fer2013.zip", "r") as zip_ref:
            zip_ref.extractall("data/fer2013")
        print("Dataset extracted to: data/fer2013/")
        os.remove("fer2013.zip")
    else:
        print("ERROR: Download failed. Check your Kaggle API credentials.")
        return

    # Show folder structure
    for root, dirs, files in os.walk("data/fer2013"):
        level = root.replace("data/fer2013", "").count(os.sep)
        indent = " " * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        if level == 2:
            print(f"{indent}  ({len(files)} images)")

    print("\nDataset ready!")
    print("Expected structure:")
    print("  data/fer2013/train/  → 7 emotion folders")
    print("  data/fer2013/test/   → 7 emotion folders")

if __name__ == "__main__":
    download_fer2013()
