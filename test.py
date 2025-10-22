from ultralytics import YOLO

model=YOLO("detect/train/weights/best.pt")

results=model.predict("Bags/Bag_003_back.png",save=True)