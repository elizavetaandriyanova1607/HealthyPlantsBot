import os

from ultralytics import YOLO


def export_yolo_optimized_for_cpu(
        model_path='yolov11n.pt',
        output_dir='models',
        imgsz=224, # или 640 для детекции
        batch_size=1,  # Статический batch size для оптимизации
        dynamic_batch=False,  # Лучше отключить для CPU оптимизации
        half_precision=False,  # На CPU лучше использовать FP32
        simplify=True,
        opset=17,
        device='cpu'
):
    """
    Экспорт YOLO в ONNX с оптимизацией для CPU выполнения

    Args:
        model_path: путь к исходной модели .pt
        output_dir: директория для сохранения
        imgsz: размер изображения
        batch_size: статический размер батча (рекомендуется 1 для CPU)
        dynamic_batch: динамический batch (не рекомендуется для CPU)
        half_precision: FP16 (не рекомендуется для CPU)
        simplify: упрощение графа
        opset: версия ONNX
        device: устройство экспорта
    """

    # Создаем директорию для результатов
    os.makedirs(output_dir, exist_ok=True)

    # Загрузка модели
    print("Загрузка модели YOLO...")
    model = YOLO(model_path)

    # Базовое имя модели
    model_name = os.path.basename(model_path).replace('.pt', '')
    output_path = os.path.join(output_dir, f'{model_name}_optimized_cpu.onnx')

    # Параметры экспорта оптимизированные для CPU
    export_kwargs = {
        'format': 'onnx',
        'imgsz': imgsz,
        'batch': batch_size,  # Статический batch
        'dynamic': dynamic_batch,  # Отключаем динамические размеры для CPU
        'half': half_precision,  # FP32 вместо FP16
        'simplify': simplify,
        'opset': opset,
        'device': device,
        'workspace': 4,  # Увеличиваем workspace для лучшей оптимизации
    }

    print("Экспорт модели с оптимизацией для CPU...")
    try:
        # Экспорт модели
        results = model.export(**export_kwargs)

        # Перемещаем файл в целевую директорию
        if os.path.exists(f'{model_name}.onnx'):
            os.rename(f'{model_name}.onnx', output_path)
        elif os.path.exists(results):
            os.rename(results, output_path)

        print(f"Модель экспортирована: {output_path}")
        return output_path

    except Exception as e:
        print(f"Ошибка экспорта: {e}")
        return None


# Основная функция
def create_optimized_cpu_yolo(
        model_path='yolov11n.pt',
):
    print("Запуск оптимизированного экспорта для CPU...")
    onnx_path = export_yolo_optimized_for_cpu(model_path)
    return onnx_path


if __name__ == "__main__":
    model_path = create_optimized_cpu_yolo('models/yolov8s-cls.pt')
