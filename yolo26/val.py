from ultralytics import YOLO

if __name__ == "__main__":
    # Load a model
    model = YOLO("runs/detect/train76/weights/best.pt")  # load a custom model

    # Validate the model
    metrics = model.val(data = "brain-tumor.yaml", imgsz=512, batch=16, device=0, save_json=True)
    print(metrics.box.map)  # mAP50-95
    print(metrics.box.map50)  # mAP50
    print(metrics.box.map75)  # mAP75
    print(metrics.box.maps)  # list of mAP50-95 for each category
