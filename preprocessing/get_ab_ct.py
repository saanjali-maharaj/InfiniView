import pydicom
import numpy as np
from PIL import Image

path = "ct-abdomen-c4kc-kits-instance.dcm"

ds = pydicom.dcmread(path)

# Convert pixel values to Hounsfield units
hu = ds.pixel_array.astype(np.float32)
hu = hu * float(ds.get("RescaleSlope", 1))
hu += float(ds.get("RescaleIntercept", 0))

# Abdominal soft-tissue window
level = 40
width = 400

lo = level - width / 2
hi = level + width / 2

img = np.clip((hu - lo) / (hi - lo), 0, 1)

# Export as grayscale PNG
Image.fromarray(
    np.round(img * 255).astype(np.uint8)
).save("kidney_ct.png")

print("Native dimensions:", img.shape)
print("Pixel spacing (mm):", ds.get("PixelSpacing"))