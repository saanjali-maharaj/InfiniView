from pathlib import Path
import pydicom
import numpy as np
import matplotlib.pyplot as plt

root = Path("CPAISD_test")
print("Dataset path:", root.resolve())
print("Dataset exists:", root.exists())
print("DICOM files found:", len(list(root.rglob("raw.dcm"))))

studies = sorted(p for p in root.iterdir() if p.is_dir())[:5]

fig, axes = plt.subplots(5, 5, figsize=(16, 16))

for ax in axes.flat:
    ax.axis("off")

for row, study in enumerate(studies):
    files = sorted(study.rglob("raw.dcm"))

    if not files:
        continue

    indices = np.linspace(
        0, len(files)-1, min(5, len(files)), dtype=int
    )

    for col, i in enumerate(indices):
        ds = pydicom.dcmread(files[i])

        img = ds.pixel_array.astype(np.float32)
        img = img * float(ds.get("RescaleSlope", 1))
        img += float(ds.get("RescaleIntercept", 0))

        axes[row, col].imshow(
            img, cmap="gray", vmin=0, vmax=80
        )
        axes[row, col].set_title(
            f"Study {row} | Slice {files[i].parent.name}"
        )

plt.tight_layout()
plt.savefig("brain_montage.png", dpi=150, bbox_inches="tight")
plt.close()

print("Montage saved to:", Path("brain_montage.png").resolve())

for i, study in enumerate(studies):
    print(f"Study {i}: {study}")

from PIL import Image

study_idx = 1
slice_id = "00034"

path = studies[study_idx] / slice_id / "raw.dcm"

ds = pydicom.dcmread(path)

hu = ds.pixel_array.astype(np.float32)
hu = hu * float(ds.get("RescaleSlope", 1))
hu += float(ds.get("RescaleIntercept", 0))

# Brain window: WL=40, WW=80
img = np.clip(hu / 80.0, 0, 1)

Image.fromarray(
    np.round(img * 255).astype(np.uint8)
).save("brain_ct.png")

print("Native dimensions:", img.shape)
print("Pixel spacing (mm):", ds.get("PixelSpacing"))