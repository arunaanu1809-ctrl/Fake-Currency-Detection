import os
from preprocess import preprocess_image

image_path = "dataset/genuine/10"

files = os.listdir(image_path)

first_image = os.path.join(image_path, files[0])

img = preprocess_image(first_image)

print(img.shape)