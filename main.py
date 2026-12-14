from ultralytics import YOLO
import cv2

modelo = YOLO("yolo26n.pt")                # modelo já treinado
video = cv2.VideoCapture("jogo.mp4")

if not video.isOpened():
    raise SystemExit("Não consegui abrir o jogo.mp4. Confira o nome e a pasta.")

fps = video.get(cv2.CAP_PROP_FPS) or 30    
saida = None                               

while True:
    ok, frame = video.read()              
    if not ok:                             
        break

    escala = 720 / frame.shape[0]
    frame = cv2.resize(frame, None, fx=escala, fy=escala)

    resultado = modelo.track(frame, persist=True, classes=[0, 32],
                             conf=0.25, imgsz=1280, verbose=False)[0]

    for caixa in resultado.boxes:
        x1, y1, x2, y2 = map(int, caixa.xyxy[0])
        numero = int(caixa.id[0]) if caixa.id is not None else -1
        nome = f"{modelo.names[int(caixa.cls[0])]} #{numero}"
        conf = float(caixa.conf[0])                

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{nome} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if saida is None:
        h, w = frame.shape[:2]
        formato = cv2.VideoWriter_fourcc(*"mp4v")
        saida = cv2.VideoWriter("resultado.mp4", formato, fps, (w, h))
    saida.write(frame)             

    cv2.imshow("Futebol", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # q para sair
        break

video.release()
if saida is not None:
    saida.release()
cv2.destroyAllWindows()