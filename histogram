from google.colab import files
uploaded = files.upload()

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

#이미지 불러오기
img = cv2.imread("KakaoTalk_20260323_180155685_01.jpg", cv2.IMREAD_GRAYSCALE)

he = cv2.equalizeHist(img)

#AHE: CLAHE로 비슷하게 구현
ahe = cv2.createCLAHE(clipLimit=40.0, tileGridSize=(8, 8)).apply(img)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)

#저장
cv2.imwrite("original.png", img)
cv2.imwrite("HE.png", he)
cv2.imwrite("AHE.png", ahe)
cv2.imwrite("CLAHE.png", clahe)

#히스토그램
def draw_hist(image, title):
    plt.figure()
    plt.hist(image.ravel(), bins=256, range=[0, 256])
    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()

#MSE
def mse(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)

#PSNR 
def psnr(a, b):
    mse_val = mse(a, b)
    if mse_val == 0:
        return float('inf')
    return 10 * np.log10((255 ** 2) / mse_val)

#결과
for name, result in [("HE", he), ("AHE", ahe), ("CLAHE", clahe)]:
    mse_val = mse(img, result)
    psnr_val = psnr(img, result)
    ssim_val = ssim(img, result, data_range=255)

    print(name)
    print("MSE :", mse_val)
    print("PSNR:", psnr_val)
    print("SSIM:", ssim_val)
    print()

#이미지 확인(사진)
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(he, cmap="gray")
plt.title("HE")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(ahe, cmap="gray")
plt.title("AHE")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(clahe, cmap="gray")
plt.title("CLAHE")
plt.axis("off")

plt.tight_layout()
plt.show()

#히스토그램 확인(그래프)
draw_hist(img, "Original Histogram")
draw_hist(he, "HE Histogram")
draw_hist(ahe, "AHE Histogram")
draw_hist(clahe, "CLAHE Histogram")
