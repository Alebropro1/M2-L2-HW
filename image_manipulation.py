import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("Sukuna Wallpaper.png")

# Display the grayscale image
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.show()

# Display the cropped image
croppedimage = image[100:300, 200:400]
croppedrgb = cv2.cvtColor(croppedimage, cv2.COLOR_BGR2RGB)
plt.imshow(croppedrgb)
plt.title("Cropped Image")
plt.show()

# Display the rotated image
(h, w) = image.shape[:2]
center = (w // 2, h // 2)
m = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(image, m, (w, h))
rotatedrgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
plt.imshow(rotatedrgb)
plt.title("Rotated Image")
plt.show()

# Display the brighter image
brightnessmatrix = np.ones(image.shape, dtype="uint8") * 50
brighter = cv2.add(image, brightnessmatrix)
brighterrgb = cv2.cvtColor(brighter, cv2.COLOR_BGR2RGB)
plt.imshow(brighterrgb)
plt.title("Brighter Image")
plt.show()