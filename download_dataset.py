import os
import shutil
import zipfile
import glob
import sys
import requests
import time
from tqdm import tqdm

# --- Configuration ---
# The official source now provides separate zip files for each fold.
PANUKE_BASE_URL = "https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/"
FOLD_ZIP_FILES = {
    "Fold 1": "fold_1.zip",
    "Fold 2": "fold_2.zip",
    "Fold 3": "fold_3.zip",
}
EXTRACT_DIR = "pannuke_temp"
TARGET_DIR = os.path.join("data", "pannuke")

# Set a limit to create a "light" version of the dataset for faster testing.
# Set to None to use the full dataset.
MAX_FILES_PER_SPLIT = 100  # e.g., 100 files for train, 100 for val, etc.

# Mapping from the downloaded fold structure to our desired train/val/test split
SPLIT_MAPPING = {
    "Fold 1": "train",
    "Fold 2": "validation",
    "Fold 3": "test",  # The main script doesn't use this, but good to have
}

def check_dependencies():
    """Checks if required libraries are installed."""
    try:
        import requests
        import tqdm
        return True
    except ImportError:
        print("Error: The 'requests' and 'tqdm' libraries are required for automatic download.")
        print("Please install them by running: pip install requests tqdm")
        return False

def verify_zip_file(filename):
    """Checks if a file is a valid zip archive by testing its integrity."""
    try:
        with zipfile.ZipFile(filename, 'r') as zf:
            # testzip() returns the name of the first bad file, or None if OK.
            if zf.testzip() is not None:
                print(f"Verification failed: '{filename}' contains corrupt files.")
                return False
        return True
    except zipfile.BadZipFile:
        return False # The file is not a zip file or is corrupted
    except Exception as e:
        print(f"An unexpected error occurred during zip verification of '{filename}': {e}")
        return False

def download_file_with_progress(url, filename, retries=5):
    """Downloads a file from a URL, showing a progress bar with retry/resume logic."""
    for attempt in range(retries):
        try:
            local_size = os.path.getsize(filename) if os.path.exists(filename) else 0
            headers = {'Range': f'bytes={local_size}-'}

            with requests.get(url, stream=True, headers=headers, timeout=30) as response:
                is_resuming = response.status_code == 206

                if response.status_code in [200, 206]:
                    total_size_header = response.headers.get('content-range')
                    if total_size_header:
                        total_size = int(total_size_header.split('/')[1])
                    else:
                        total_size = int(response.headers.get('content-length', 0))

                    if local_size >= total_size and total_size > 0:
                        print(f"'{os.path.basename(filename)}' already downloaded completely. Skipping.")
                        return

                    if is_resuming:
                        print(f"Resuming download for {os.path.basename(filename)} from byte {local_size}.")
                        mode = 'ab'
                    else:
                        print(f"Starting new download for {os.path.basename(filename)}.")
                        local_size = 0
                        mode = 'wb'

                    with open(filename, mode) as f, tqdm(
                        desc=f"Downloading {os.path.basename(filename)}",
                        total=total_size,
                        unit='iB',
                        unit_scale=True,
                        unit_divisor=1024,
                        initial=local_size,
                    ) as bar:
                        for data in response.iter_content(chunk_size=8192):
                            size = f.write(data)
                            bar.update(size)

                    if os.path.getsize(filename) >= total_size:
                        return  # Success
                    else:
                        raise ConnectionError("Download incomplete, file size mismatch.")
                else:
                    response.raise_for_status()

        except (requests.exceptions.RequestException, ConnectionError) as e:
            print(f"\nDownload error on attempt {attempt + 1}/{retries}: {e}")
            if attempt + 1 < retries:
                wait_time = 5 * (attempt + 1)
                print(f"Waiting {wait_time} seconds before retrying...")
                time.sleep(wait_time)
            else:
                print("Max retries reached. Download failed.")
                sys.exit(1)

def download_and_prepare_pannuke():
    """
    Downloads the PanNuke dataset, extracts it, and organizes it into the
    train/validation/test structure expected by the project's Dataset class.
    """
    # --- Handle command-line arguments for forcing re-download ---
    force_redownload_targets = []
    if '--force-redownload' in sys.argv:
        print("INFO: Force re-download flag detected.")
        try:
            start_index = sys.argv.index('--force-redownload') + 1
            for arg in sys.argv[start_index:]:
                if arg.startswith('--'): break
                
                if arg.lower() in ['fold1', '1']:
                    force_redownload_targets.append("Fold 1")
                elif arg.lower() in ['fold2', '2']:
                    force_redownload_targets.append("Fold 2")
                elif arg.lower() in ['fold3', '3']:
                    force_redownload_targets.append("Fold 3")
        except IndexError:
            pass # No arguments provided after the flag
    
    if force_redownload_targets:
        print(f"INFO: Will force re-download for: {', '.join(force_redownload_targets)}")

    if not check_dependencies():
        sys.exit(1)

    # --- 1. Download & Verify ---
    print("Downloading PanNuke dataset from the official Warwick source...")
    for fold_name, zip_filename in FOLD_ZIP_FILES.items():
        if fold_name in force_redownload_targets and os.path.exists(zip_filename):
            print(f"Force re-download requested for '{zip_filename}'. Deleting it now.")
            os.remove(zip_filename)

        # If the file exists, verify it. If it's corrupt, delete it to force re-download.
        if os.path.exists(zip_filename):
            if not verify_zip_file(zip_filename):
                print(f"Found corrupt file '{zip_filename}'. Deleting to re-download.")
                os.remove(zip_filename)
            else:
                print(f"'{zip_filename}' already exists and is valid. Skipping download.")
                continue # Move to the next file

        # At this point, either the file doesn't exist, or it was corrupt and got deleted.
        # So we download it.
        print(f"Downloading {fold_name}...")
        url = PANUKE_BASE_URL + zip_filename
        download_file_with_progress(url, zip_filename)

        # After download, perform a final verification.
        if not verify_zip_file(zip_filename):
            print(f"\nFATAL: Download of '{zip_filename}' resulted in a corrupt file. Please try running the script again.")
            sys.exit(1)
    print("All downloads complete and verified.")

    # --- 2. Extract and Organize ---
    print("\nExtracting and organizing files...")

    # Ensure the main target directory exists
    os.makedirs(TARGET_DIR, exist_ok=True)

    for source_fold, zip_filename in FOLD_ZIP_FILES.items():
        dest_split = SPLIT_MAPPING[source_fold]
        dest_path = os.path.join(TARGET_DIR, dest_split)
        
        # Clean and create the destination split directory to ensure a fresh start
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path)
        os.makedirs(dest_path, exist_ok=True)

        print(f"\nProcessing '{zip_filename}' for '{dest_split}' split...")

        # Use a temporary directory for each extraction to ensure it's clean
        if os.path.exists(EXTRACT_DIR):
            shutil.rmtree(EXTRACT_DIR)
        os.makedirs(EXTRACT_DIR)

        # Extract the current zip file
        print(f"  - Extracting to temporary directory...")
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)

        # The zip files might contain 'images'/'masks' directly, or nested in a 'Fold X' folder.
        # We need to find the correct path.
        image_folder = os.path.join(EXTRACT_DIR, "images")
        mask_folder = os.path.join(EXTRACT_DIR, "masks")

        if not os.path.isdir(image_folder):
            # If not found, check for a nested directory (e.g., 'Fold 1')
            potential_image_folder = os.path.join(EXTRACT_DIR, source_fold, "images")
            if os.path.isdir(potential_image_folder):
                print("  - Note: Found nested fold directory. Adjusting paths.")
                image_folder = potential_image_folder
                mask_folder = os.path.join(EXTRACT_DIR, source_fold, "masks")
            else:
                print(f"  - FATAL: Could not find 'images' directory in '{EXTRACT_DIR}' or '{os.path.join(EXTRACT_DIR, source_fold)}'.")
                # List contents for debugging
                print(f"  - Contents of '{EXTRACT_DIR}': {os.listdir(EXTRACT_DIR)}")
                sys.exit(1)

        # Now copy the files
        image_files = sorted(glob.glob(os.path.join(image_folder, "*.png")))
        
        if MAX_FILES_PER_SPLIT is not None:
            image_files = image_files[:MAX_FILES_PER_SPLIT]
        
        if not image_files:
            print(f"  - Warning: No images found in {image_folder}")
            continue
            
        print(f"  - Copying {len(image_files)} files to {dest_path}...")
        
        for img_path in image_files:
            base_name = os.path.basename(img_path)
            mask_name = base_name.replace(".png", ".npy")
            mask_path = os.path.join(mask_folder, mask_name)
            
            if os.path.exists(mask_path):
                shutil.copy(img_path, dest_path)
                shutil.copy(mask_path, dest_path)

    # --- 3. Cleanup ---
    print("\nCleaning up temporary files...")
    if os.path.exists(EXTRACT_DIR):
        shutil.rmtree(EXTRACT_DIR)
    
    print("\nDownloaded .zip files have been kept as requested.")
    print("Dataset setup complete! You can now run `python main.py`.")

if __name__ == "__main__":
    download_and_prepare_pannuke()