from ultralytics import YOLO

def train():
    # load model
    model = YOLO("yolov8n.yaml") #build new model from scratch

    # Train model
    results = model.train(data="config.yaml", epochs=2, device=0, workers = 0)

if __name__ == "__main__":
    train()