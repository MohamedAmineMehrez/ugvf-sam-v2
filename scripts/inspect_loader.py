import inspect, sys
sys.path.insert(0, '.')
from src.utils.data_loader import _load_tif

source = inspect.getsource(_load_tif)
print("=" * 60)
print("FULL SOURCE OF _load_tif():")
print("=" * 60)
print(source)