import torch
import ultralytics

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    x = torch.rand(3, 3).cuda()
    print(f"Tensor on GPU: {x.device}")
else:
    print("!!! GPU NOT AVAILABLE — training will use CPU !!!")