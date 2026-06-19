DATASETS_DIRECTORY = "datasets"
REPORTS_DIRECTORY = "reports"
MODELS_DIRECTORY = "models"

DATASET = "construction-ppe.yaml"
DATABASE_FILE = "sqlite.db"

EPOCHS = 200 # т.к. у нас patience то можно ставить много, обучение прекратится само
IMAGE_SIZE = 640
BATCH_SIZE = 16 # YOLO12 И 26 вылетают при 32

MODELS_TO_TRAIN = [
    {"name": "YOLOv8", "weights": "yolov8s.pt"},
    {"name": "YOLO10", "weights": "yolov10s.pt"},
    {"name": "YOLO11", "weights": "yolo11s.pt"},
    {"name": "YOLO12", "weights": "yolo12s.pt"},
    {"name": "YOLO26", "weights": "yolo26s.pt"},
]
