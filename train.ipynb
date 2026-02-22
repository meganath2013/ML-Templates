# template_train.py
import os, sys
from fastai.vision.all import *

print("Python:", sys.version)
print("fastai:", fastai.__version__)
print("torch:", torch.__version__)

# Config - change these as needed
MODEL_SAVE_PATH = '/home/meganath/wsl-projects/dogOrCat/model.pkl'
BATCH_SIZE = 64
EPOCHS = 3

# Download and prepare dataset
path = untar_data(URLs.PETS)/'images'

# Create data loaders
dls = ImageDataLoaders.from_name_func(
    path, get_image_files(path),
    valid_pct=0.2, seed=42,
    label_func=lambda x: x[0].isupper(),  # True=Cat, False=Dog
    item_tfms=Resize(224),
    bs=BATCH_SIZE
)

# Create and train learner
learn = vision_learner(dls, resnet34, metrics=error_rate)
learn.fine_tune(EPOCHS)

# Export model
learn.export(MODEL_SAVE_PATH)

# Verify
if os.path.exists(MODEL_SAVE_PATH):
    size = os.path.getsize(MODEL_SAVE_PATH) / 1024 / 1024
    print(f"✅ Model saved at: {MODEL_SAVE_PATH} ({size:.1f} MB)")
else:
    print("❌ Export failed")
