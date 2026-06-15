import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import os
import glob


class PanNukeDataset(Dataset):
    """Simple PanNuke medical image segmentation dataset."""
    
    def __init__(self, data_dir, split='train'):
        """
        Args:
            data_dir: Root directory with train/validation/test folders
            split: 'train', 'validation', or 'test'
        """
        self.split = split.lower()
        
        # Index all image-mask pairs from extracted directories
        self.items = []
        split_dir = os.path.join(data_dir, self.split)

        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Split directory not found: '{split_dir}'. Please run 'python download_dataset.py' first.")

        # Determine the correct paths for images and masks.
        # This handles both the modern flat structure from `download_dataset.py`
        # and the legacy `*_extracted` structure from `convert_pannuke_data.py`.
        image_search_path = os.path.join(split_dir, "*.png")
        mask_location = split_dir

        if os.path.exists(os.path.join(split_dir, 'images_extracted')):
            print(f"  INFO: Found legacy 'images_extracted' folder in '{split_dir}'. Using this structure.")
            image_search_path = os.path.join(split_dir, 'images_extracted', "*.png")
            mask_location = os.path.join(split_dir, 'masks_extracted')

        # Find all PNG images and their corresponding .npy masks
        for img_path in glob.glob(image_search_path):
            # Get corresponding mask with same basename
            mask_name = os.path.basename(img_path).replace('.png', '.npy')
            mask_path = os.path.join(mask_location, mask_name)
            if os.path.exists(mask_path):
                self.items.append({'image': img_path, 'mask': mask_path})

        self.items = sorted(self.items, key=lambda x: x['image'])
        
        if len(self.items) == 0:
            raise ValueError(f"No PanNuke data found in {split_dir}")
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]
        
        # Load image as RGB
        image = cv2.imread(item['image'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0  # Normalize to [0, 1]
        
        # Load mask and convert to single label map
        mask = np.load(item['mask'])
        if mask.ndim == 3:
            # Convert (6, H, W) or (H, W, 6) to (H, W)
            mask = mask.argmax(axis=0 if mask.shape[0] == 6 else -1)
        
        # Resize to 256x256
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.float32), (256, 256), 
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        # Convert to torch tensors
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()  # (3, 256, 256)
        mask = torch.from_numpy(mask).long()  # (256, 256)
        
        return image, mask