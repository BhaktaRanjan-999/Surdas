import torch
import urllib.request

def check_internet():
    try:
        urllib.request.urlopen('https://8.8.8.8', timeout=3)
        return True
    except:
        return False

print("========================================")
print("MiDaS Offline Model Downloader Utility")
print("========================================")

if not check_internet():
    print("\nERROR: No internet connection detected!")
    print("Please connect to your normal home WiFi (not the ESP32) to download the models.")
    exit(1)

print("\nInternet connection detected. Downloading MiDaS Small model into PyTorch cache...")
try:
    # This caches the intel-isl/MiDaS repo and downloads the weights locally.
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", force_reload=True)
    print("\nSUCCESS: MiDaS model downloaded successfully!")
    print("You can now connect back to the ESP32-CAM WiFi and run the navigation_pipeline.py completely offline.")
except Exception as e:
    print(f"\nERROR: Failed to download MiDaS. {e}")
