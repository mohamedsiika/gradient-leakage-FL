"""
Quick test to verify the converted dataset loads correctly.
"""
import sys
sys.path.insert(0, '.')
from dataset import PanNukeDataset
from torch.utils.data import DataLoader

DATA_DIR = "./data/pannuke"

try:
    print("🔍 Loading training dataset...")
    train_dataset = PanNukeDataset(DATA_DIR, split='train')
    print(f"✓ Train samples: {len(train_dataset)}")
    
    print("\n🔍 Loading validation dataset...")
    val_dataset = PanNukeDataset(DATA_DIR, split='validation')
    print(f"✓ Validation samples: {len(val_dataset)}")
    
    print("\n🔍 Loading test dataset...")
    test_dataset = PanNukeDataset(DATA_DIR, split='test')
    print(f"✓ Test samples: {len(test_dataset)}")
    
    print("\n🔍 Creating dataloaders...")
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    print(f"✓ Train loader batches: {len(train_loader)}")
    
    # Try loading a batch
    print("\n🔍 Loading a batch...")
    images, masks = next(iter(train_loader))
    print(f"✓ Batch images shape: {images.shape}")
    print(f"✓ Batch masks shape: {masks.shape}")
    print(f"  Images dtype: {images.dtype}, range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Masks dtype: {masks.dtype}, classes: {sorted(set(masks.flatten().tolist()))}")
    
    print("\n✅ All datasets loaded successfully! Ready for training.")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
