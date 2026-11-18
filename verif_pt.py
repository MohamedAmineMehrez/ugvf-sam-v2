import torch, glob
for f in glob.glob('data/**/*.pt', recursive=True)[:5]:
    t = torch.load(f)
    print(f"{f}: shape={t.shape}, dtype={t.dtype}, min={t.min():.4f}, max={t.max():.4f}")