import cv2
from ultralytics import YOLO
import math
import numpy as np

# --- CONFIGURAÇÃO INICIAL ---
cap = cv2.VideoCapture(0) # Troque para 1 se necessário
cap.set(3, 1280)
cap.set(4, 720)

# Carrega modelo YOLO
model = YOLO("yolov8n.pt")

# --- CONFIGURAÇÃO DAS BARRAS DE COR (Para calibrar em tempo real) ---
def empty(a): pass

cv2.namedWindow("Ajuste de Cor")
cv2.resizeWindow("Ajuste de Cor", 640, 240)
# Valores iniciais (Exemplo genérico)
cv2.createTrackbar("H Min", "Ajuste de Cor", 71, 71, empty)
cv2.createTrackbar("H Max", "Ajuste de Cor", 97, 97, empty)
cv2.createTrackbar("S Min", "Ajuste de Cor", 0, 0, empty)
cv2.createTrackbar("S Max", "Ajuste de Cor", 255, 255, empty)
cv2.createTrackbar("V Min", "Ajuste de Cor", 100, 100, empty)
cv2.createTrackbar("V Max", "Ajuste de Cor", 255, 255, empty)

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

while True:
    success, img = cap.read()
    if not success: break

    # 1. Ler valores das barras de calibração
    h_min = cv2.getTrackbarPos("H Min", "Ajuste de Cor")
    h_max = cv2.getTrackbarPos("H Max", "Ajuste de Cor")
    s_min = cv2.getTrackbarPos("S Min", "Ajuste de Cor")
    s_max = cv2.getTrackbarPos("S Max", "Ajuste de Cor")
    v_min = cv2.getTrackbarPos("V Min", "Ajuste de Cor")
    v_max = cv2.getTrackbarPos("V Max", "Ajuste de Cor")

    lower_color = np.array([h_min, s_min, v_min])
    upper_color = np.array([h_max, s_max, v_max])

    # 2. Detecção YOLO
    results = model(img, stream=True, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = math.ceil((box.conf[0] * 100)) / 100

            if classNames[cls] == "person" and conf > 0.5:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Evitar erros se a caixa sair da tela
                if x1 < 0: x1 = 0
                if y1 < 0: y1 = 0

                # --- LÓGICA DO UNIFORME ---
                # Recorta apenas a pessoa da imagem
                h_person = y2 - y1
                corte_topo = y1 + int(h_person * 0.15)
                corte_base = y1 + int(h_person * 0.50)
                person_crop = img[corte_topo:corte_base, x1:x2]
                
                try:
                    # Converte o recorte para HSV
                    hsv_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2HSV)
                    
                    # Cria a máscara baseada nos sliders
                    mask = cv2.inRange(hsv_crop, lower_color, upper_color)
                    
                    # Conta quantos pixels batem com a cor
                    pixel_count = cv2.countNonZero(mask)
                    
                    # Calcula a área total do recorte da pessoa
                    total_area = (x2 - x1) * (y2 - y1)
                    ratio = pixel_count / total_area

                    # SE 5% ou mais do corpo tiver a cor -> TEM UNIFORME
                    # (Ajuste o 0.05 conforme a necessidade)
                    if ratio > 0.05: 
                        color = (0, 255, 0) # Verde
                        label = "COM UNIFORME"
                    else:
                        color = (0, 0, 255) # Vermelho
                        label = "SEM UNIFORME"

                    # Desenha na tela
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(img, f'{label} ({int(ratio*100)}%)', (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                except Exception as e:
                    pass 

    cv2.imshow("Sistema de Controle de Uniforme", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()