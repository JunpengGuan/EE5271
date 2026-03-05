from ultralytics import YOLO

if __name__ == "__main__":


    # Load a model
    model = YOLO("yolo26n.yaml")  # build a new model from YAML
    model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)
    model = YOLO("yolo26n.yaml").load("yolo26n.pt")  # build from YAML and transfer weights

    # Train the model
    results = model.train(data="brain-tumor.yaml", epochs=50, imgsz=512, batch=16, device=0)
