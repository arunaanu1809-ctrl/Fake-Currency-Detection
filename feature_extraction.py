import cv2
import numpy as np

def extract_features(image):

    mean_intensity = np.mean(image)

    std_intensity = np.std(image)

    edges = cv2.Canny(image, 100, 200)

    edge_count = np.sum(edges > 0)

    return [
        mean_intensity,
        std_intensity,
        edge_count
    ]