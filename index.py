from ultralytics import YOLO
import cv2
import time
import numpy as np

# Carrega o modelo YOLO
model = YOLO("yolov8n.pt")
model.fuse()
model.verbose = False

# Inicia a captura da câmera
cap = cv2.VideoCapture(0)

# Controle de tempo de celular
timer_celular_on = False
start_celular = 0
total_celular = 0

# Controle de tempo parado
timer_parado_on = False
start_parado = 0
total_parado = 0

ret, frame1 = cap.read()
ret, frame2 = cap.read()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- DETECÇÃO DE CELULAR COM YOLO ---
    results = model(frame)
    cell_phone_detected = False

    for box in results[0].boxes:
        cls = int(box.cls)
        conf = float(box.conf)
        label = model.names[cls]

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        if label == "cell phone" and conf > 0.5:
            cell_phone_detected = True

    if cell_phone_detected:
        if not timer_celular_on:
            start_celular = time.time()
            timer_celular_on = True
        cv2.putText(frame, "Celular detectado", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        if timer_celular_on:
            total_celular += time.time() - start_celular
            timer_celular_on = False

    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    movimento = np.sum(thresh)

    frame1 = frame2
    ret, frame2 = cap.read()

    if movimento < 100000:  # Limiar para considerar "parado"
        if not timer_parado_on:
            start_parado = time.time()
            timer_parado_on = True
    else:
        if timer_parado_on:
            total_parado += time.time() - start_parado
            timer_parado_on = False

    altura = frame.shape[0]

    texto1 = f"Celular: {int(total_celular)}s"
    texto2 = f"Parado:  {int(total_parado)}s"

    cv2.putText(frame, texto1, (10, altura - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.putText(frame, texto2, (10, altura - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

    # Exibir o vídeo
    cv2.imshow("Monitoramento", frame)

    # Sair com tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Finalizar
cap.release()
cv2.destroyAllWindows()

# Relatório final
print(f"Tempo total usando o celular: {round(total_celular, 2)} segundos")
print(f"Tempo total parado: {round(total_parado, 2)} segundos")