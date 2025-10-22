from ultralytics import YOLO

model=YOLO("yolo11n.pt")

results=model.train(data='Luggage.v1i.yolov11/data.yaml')