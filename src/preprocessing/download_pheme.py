
import hashlib
import tarfile
import urllib.request
from pathlib import Path

# Dataset configuration
URL = "https://ndownloader.figshare.com/files/11767817"

EXPECTED_MD5 = "11530d4c0c7127fc78bbc1e46f2498f8"

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVE = RAW_DIR / "PHEME_veracity.tar.bz2"

# Step 1: Download
if not ARCHIVE.exists():
    print("Downloading PHEME dataset...")
    urllib.request.urlretrieve(URL, ARCHIVE)
    print("Download completed!")
else:
    print("Archive already exists. Skipping download.")

# Step 2: Verify MD5
print("\nVerifying dataset integrity...")

md5 = hashlib.md5()

with open(ARCHIVE, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        md5.update(chunk)

actual_md5 = md5.hexdigest()

print("Expected:", EXPECTED_MD5)
print("Actual:  ", actual_md5)

if actual_md5 != EXPECTED_MD5:
    raise ValueError("Dataset checksum mismatch!")

print("Dataset integrity verified!")

# Step 3: Extract safely
print("\nExtracting dataset...")

with tarfile.open(ARCHIVE, "r:*") as tar:
    tar.extractall(path=RAW_DIR, filter="data")

print("Extraction completed!")

# Step 4: Inspect extracted structure
print("\nExtracted folders:")

for path in sorted(RAW_DIR.iterdir()):
    if path.is_dir():
        print("[DIR]", path.name)
    else:
        print("[FILE]", path.name)

print("\nDataset preparation completed!")
