import os
import sys
import platform
import psutil
import torch
import ultralytics

def get_system_hardware_and_software():
    info = {
        "os": platform.platform(),
        "python_version": sys.version,
        "cpu": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
    }
    return info

if __name__ == "__main__":
    hw = get_system_hardware_and_software()
    print("=== Hardware and Software Environment ===")
    for k, v in hw.items():
        print(f"{k}: {v}")
