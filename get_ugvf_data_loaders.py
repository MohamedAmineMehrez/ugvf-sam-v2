from src.utils.data_loader import get_tile_loaders, get_holdout_loader

# U-Net training (Stage 3)
train_loader, val_loader, test_loader = get_tile_loaders("data", batch_size=32)
for images, masks, meta in train_loader:
    # images: [32, 1, 128, 128]  masks: [32, 1, 128, 128]
    pass

# Final evaluation on unseen steel type
holdout_loader = get_holdout_loader("data")
for [image], [mask], [meta] in holdout_loader:
    # image: [1, 2048, 1404]
    pass

# Sanity check
from src.utils.data_loader import get_dataset_stats
stats = get_dataset_stats("data")
print(stats)  # mean, std, carbide_frac, split_sizes

# Smoke test from command line
#python src/utils/data_loader.py --data-root data