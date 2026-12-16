
import cv2
import numpy as np

def preprocess_image(image):

    # Convert RGB to Grayscale
    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    # Remove noise
    blur = cv2.GaussianBlur(
        gray, (3, 3), 0
    )

    # Convert to binary
    _, binary = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV +
        cv2.THRESH_OTSU
    )

    # Find character boundaries
    coords = cv2.findNonZero(binary)

    if coords is None:
        raise ValueError("No character found")

    x, y, w, h = cv2.boundingRect(coords)

    character = binary[y:y+h, x:x+w]

    # Make square image
    size = max(w, h) + 8

    square = np.zeros(
        (size, size), dtype=np.uint8
    )

    x_offset = (size - w) // 2
    y_offset = (size - h) // 2

    square[
        y_offset:y_offset+h,
        x_offset:x_offset+w
    ] = character

    # Resize
    resized = cv2.resize(
        square, (28, 28),
        interpolation=cv2.INTER_AREA
    )

    return resized