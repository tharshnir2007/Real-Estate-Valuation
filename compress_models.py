
import gzip
import shutil
import os

model_folder = "model"

models = [
    "house_price_model.pkl",
    "real_estate_model.pkl"
]

for model in models:
    input_path = os.path.join(model_folder, model)
    output_path = input_path + ".gz"

    if os.path.exists(input_path):
        with open(input_path, "rb") as source:
            with gzip.open(output_path, "wb") as target:
                shutil.copyfileobj(source, target)

        original_size = os.path.getsize(input_path) / (1024 * 1024)
        compressed_size = os.path.getsize(output_path) / (1024 * 1024)

        print(f"\n{model}")
        print(f"Original: {original_size:.2f} MB")
        print(f"Compressed: {compressed_size:.2f} MB")
    else:
        print(f"Not found: {input_path}")
