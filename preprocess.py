import cv2

def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (300, 150))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return gray