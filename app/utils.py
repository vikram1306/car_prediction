import cv2
import numpy as np

def analyze_image(uploaded_file):
    try:
        uploaded_file.seek(0)
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return 0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)

        score = 0
        score += 5 if sharpness > 100 else -3
        score += 3 if brightness > 100 else -2

        return score
    except:
        return 0