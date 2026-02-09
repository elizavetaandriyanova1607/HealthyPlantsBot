from pydantic.v1 import BaseSettings


class Settings(BaseSettings):
    BOT_TOKEN: str
    DETECTION_MODEL_PATH: str = "models/yolov8s-oiv7_optimized_cpu.onnx"
    MIN_HEIGHT: int = 480
    MIN_WIDTH: int = 640
    MIN_BRIGHTNESS: float = 50
    MAX_BRIGHTNESS: float = 220
    MIN_CONTRAST: float = 40
    MIN_BLUR_VALUE: float = 20
    MIN_CONFIDENCE: float = 0.3
    MIN_COVERAGE: float = 0.2
    CLASSIFICATION_MODEL_PATH: str = "models/yolov8s-cls_optimized_cpu.onnx"
    CLASS_MAPPING_PATH: str = "class_mapping.json"
                 
    MAX_WORKERS: int = 2

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
