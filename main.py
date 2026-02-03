import cv2
import numpy as np
import time

inicio = time.time()

imagem = cv2.imread("teste0.jpg")

if imagem is None:
    print("Erro: bota a imagem cabeça de bagre.")
    exit()

gray = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


gray = cv2.GaussianBlur(gray, (5, 5), 0)

thresh = cv2.adaptiveThreshold(
    gray,                      
    255,                       
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,     
    11,                        
    2                          
)


edges = cv2.Canny(thresh, 50, 150)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
dilated = cv2.dilate(edges, kernel, iterations=1)

contours, _ = cv2.findContours(
    dilated,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

bolas_pretas = 0
bolas_prateadas = 0

for contour in contours:

    area = cv2.contourArea(contour)
    perimetro = cv2.arcLength(contour, True)

    if area < 18 or perimetro == 0:
        continue

    circularidade = 4 * np.pi * area / (perimetro ** 2)

    if circularidade < 0.75 or circularidade > 1.2:
        continue

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    media_intensidade = cv2.mean(gray, mask=mask)[0]

    if media_intensidade < 90:
        cor = "Preta"
        bolas_pretas += 1
        cor_desenho = (0, 0, 255)     
    else:
        cor = "Prateada"
        bolas_prateadas += 1
        cor_desenho = (0, 255, 0)     

    M = cv2.moments(contour)
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    cv2.circle(imagem, (cx, cy), 5, cor_desenho, -1)
    cv2.putText(
        imagem,
        cor,
        (cx - 30, cy - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        cor_desenho,
        2
    )

fim = time.time()
tempo_ms = (fim - inicio) * 1000


print("Tempo de processamento: {:.2f} ms".format(tempo_ms))
print("Bolas pretas:", bolas_pretas)
print("Bolas prateadas:", bolas_prateadas)


cv2.imshow("Resultado - Visao OBR", imagem)
cv2.waitKey(0)
cv2.destroyAllWindows()
