"""Copy a few TEST images and their label files into sample_images/.

Usage (use quotes, no backslash at the end):
    python copy_samples.py "C:\\yolo_unzipped"

It looks for a folder called test/images anywhere under the path you give,
then copies 16 images that have damage boxes and 4 images with no boxes.
"""
import random
import shutil
import sys
from pathlib import Path

N_DAMAGED, N_CLEAN = 16, 4

if len(sys.argv) < 2:
    sys.exit('Give the path of the unzipped yolo_data folder, in quotes.')

base = Path(sys.argv[1])
test_images = next((p for p in base.rglob("images") if p.parent.name == "test"), None)
if test_images is None:
    sys.exit(f"Could not find a test/images folder under: {base}")
test_labels = test_images.parent / "labels"

out = Path(__file__).parent / "sample_images"
out.mkdir(exist_ok=True)

damaged, clean = [], []
for img in sorted(test_images.glob("*.jpg")):
    lbl = test_labels / (img.stem + ".txt")
    if lbl.exists():
        (damaged if lbl.stat().st_size > 0 else clean).append(img)

print(f"Found {len(damaged)} test images with damage and {len(clean)} without.")
random.seed(42)
chosen = (random.sample(damaged, min(N_DAMAGED, len(damaged))) +
          random.sample(clean, min(N_CLEAN, len(clean))))

for img in chosen:
    shutil.copy2(img, out / img.name)
    shutil.copy2(test_labels / (img.stem + ".txt"), out / (img.stem + ".txt"))

print(f"Copied {len(chosen)} images (and their label files) to: {out}")
