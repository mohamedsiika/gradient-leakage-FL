"""
Convert bundled PanNuke .npy files to individual PNG + .npy format.
Extracts images from images.npy and masks from types.npy for each fold.
"""

import numpy as np
import cv2
import os
from pathlib import Path

def convert_pannuke_data(data_root="./data/pannuke"):
    """
    Convert bundled PanNuke data to individual PNG + .npy pairs.
    
    Structure:
    data/pannuke/
        train/images/fold1/images.npy, types.npy
        validation/images/fold3/images.npy, types.npy
        test/images/fold2/images.npy, types.npy
    
    To:
    data/pannuke/
        train/images/image_0.png, image_1.png, ...
        train/masks/image_0.npy, image_1.npy, ...
        validation/images/image_0.png, ...
        validation/masks/image_0.npy, ...
        test/images/image_0.png, ...
        test/masks/image_0.npy, ...
    """
    
    data_path = Path(data_root)
    splits = ['train', 'validation', 'test']
    
    for split in splits:
        split_path = data_path / split
        if not split_path.exists():
            print(f"⚠️  {split} folder not found, skipping...")
            continue
        
        # Find all fold directories
        images_dir = split_path / 'images'
        if not images_dir.exists():
            print(f"⚠️  {split}/images folder not found, skipping...")
            continue
        
        fold_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        
        if not fold_dirs:
            print(f"⚠️  No fold directories found in {images_dir}, skipping...")
            continue
        
        print(f"\n📂 Processing {split.upper()}...")
        
        # Create output directories
        output_images_dir = split_path / 'images_extracted'
        output_masks_dir = split_path / 'masks_extracted'
        output_images_dir.mkdir(parents=True, exist_ok=True)
        output_masks_dir.mkdir(parents=True, exist_ok=True)
        
        image_counter = 0
        
        for fold_dir in sorted(fold_dirs):
            print(f"  📁 {fold_dir.name}...")
            
            images_file = fold_dir / 'images.npy'
            # Masks are in a parallel masks/ directory with same fold structure
            mask_base = split_path / 'masks' / fold_dir.name / 'masks.npy'
            
            if not images_file.exists() or not mask_base.exists():
                print(f"     ⚠️  Missing images.npy or masks.npy")
                print(f"        Expected: {images_file}")
                print(f"        Expected: {mask_base}")
                continue
            
            masks_file = mask_base
            
            try:
                # Load bundled arrays
                images = np.load(images_file)
                masks = np.load(masks_file)
                
                print(f"     Images shape: {images.shape}, dtype: {images.dtype}")
                print(f"     Masks shape: {masks.shape}, dtype: {masks.dtype}")
                
                # Expected shapes: (N, H, W, 3) or (N, H, W, C)
                num_images = images.shape[0]
                
                if masks.shape[0] != num_images:
                    print(f"     ⚠️  Mismatch: {num_images} images vs {masks.shape[0]} masks")
                    continue
                
                # Extract and save individual images and masks
                for i in range(num_images):
                    # Get image
                    img = images[i]
                    
                    # Ensure uint8 format for PNG
                    if img.dtype != np.uint8:
                        if img.max() <= 1.0:
                            img = (img * 255).astype(np.uint8)
                        else:
                            img = np.clip(img, 0, 255).astype(np.uint8)
                    
                    # Convert RGB if needed (OpenCV uses BGR)
                    if img.shape[-1] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    
                    # Save image
                    img_filename = f"image_{image_counter:05d}.png"
                    img_path = output_images_dir / img_filename
                    cv2.imwrite(str(img_path), img)
                    
                    # Get and save mask
                    mask = masks[i]
                    mask_filename = f"image_{image_counter:05d}.npy"
                    mask_path = output_masks_dir / mask_filename
                    np.save(mask_path, mask.astype(np.int32))
                    
                    image_counter += 1
                    
                    if (i + 1) % 50 == 0:
                        print(f"     ✓ Extracted {i + 1}/{num_images}")
                
                print(f"     ✓ Completed {fold_dir.name}: {num_images} images extracted")
                
            except Exception as e:
                print(f"     ❌ Error processing {fold_dir.name}: {e}")
        
        print(f"✓ {split.upper()} complete: {image_counter} total images extracted\n")
    
    print("=" * 60)
    print("🎉 Conversion complete!")
    print("=" * 60)
    print(f"\nNew structure created:")
    print(f"  {data_path}/train/images_extracted/  → PNG files")
    print(f"  {data_path}/train/masks_extracted/   → .npy mask files")
    print(f"  {data_path}/validation/images_extracted/ → PNG files")
    print(f"  {data_path}/validation/masks_extracted/  → .npy mask files")
    print(f"  {data_path}/test/images_extracted/ → PNG files")
    print(f"  {data_path}/test/masks_extracted/  → .npy mask files")
    print("\nNext: Update dataset.py to use 'images_extracted' and 'masks_extracted' folders.")

if __name__ == "__main__":
    convert_pannuke_data()
