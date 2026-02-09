# train.py
from ultralytics import YOLO
import os
from pathlib import Path
import shutil
import random

def prepare_yolo_dataset(data_path, output_dir='dataset/plant_diseases'):
    """
    Подготовка данных в формат YOLO для классификации из структуры:
    data_path/
        plant_species1/
            disease1/
                img1.jpg
                img2.jpg
            disease2/
            healthy/
        plant_species2/
            ...
    
    Для классификации YOLOv8 требуется структура:
    dataset/
        train/
            class1/
                img1.jpg
            class2/
                img1.jpg
        val/
            class1/
                img2.jpg
            class2/
                img2.jpg
    """
    
    # Создаем корневую директорию для YOLO
    dataset_dir = Path(output_dir)
    train_dir = dataset_dir / 'train'
    val_dir = dataset_dir / 'val'
    
    # Удаляем старые данные если есть
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    
    # Создаем директории
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Собираем все уникальные классы
    all_classes = []
    
    # Проходим по всем видам растений
    for plant_species in os.listdir(data_path):
        plant_path = Path(data_path) / plant_species
        
        if not plant_path.is_dir():
            continue
            
        # Проходим по заболеваниям
        for disease in os.listdir(plant_path):
            disease_path = plant_path / disease
            
            if not disease_path.is_dir():
                continue
                
            # Формируем имя класса: Растение_Заболевание
            class_name = f"{plant_species}_{disease}"
            all_classes.append(class_name)
    
    # Получаем уникальные отсортированные классы
    unique_classes = sorted(list(set(all_classes)))
    class_mapping = {class_name: i for i, class_name in enumerate(unique_classes)}
    
    # Собираем все изображения
    all_images = []
    
    for plant_species in os.listdir(data_path):
        plant_path = Path(data_path) / plant_species
        
        if not plant_path.is_dir():
            continue
            
        for disease in os.listdir(plant_path):
            disease_path = plant_path / disease
            
            if not disease_path.is_dir():
                continue
                
            class_name = f"{plant_species}_{disease}"
            
            # Собираем все изображения
            for img_file in disease_path.iterdir():
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    all_images.append({
                        'path': img_file,
                        'class': class_name,
                        'plant': plant_species,
                        'disease': disease
                    })
    
    print(f"Всего найдено {len(all_images)} изображений")
    print(f"Количество классов: {len(unique_classes)}")
    
    # Разделяем на train/val
    # Сначала группируем по классам для стратификации
    class_groups = {}
    for img in all_images:
        class_name = img['class']
        if class_name not in class_groups:
            class_groups[class_name] = []
        class_groups[class_name].append(img)
    
    train_images = []
    val_images = []
    
    # Разделяем каждый класс отдельно
    for class_name, images in class_groups.items():
        # Если в классе мало изображений, используем все для тренировки
        if len(images) <= 5:
            train_images.extend(images)
            continue
            
        # Случайно перемешиваем
        random.shuffle(images)
        
        # 80% train, 20% val
        split_idx = int(0.8 * len(images))
        train_images.extend(images[:split_idx])
        val_images.extend(images[split_idx:])
    
    print(f"Train: {len(train_images)} изображений")
    print(f"Val: {len(val_images)} изображений")
    
    # Функция для копирования изображений в структуру YOLO
    def copy_to_yolo_structure(images, target_dir):
        for img_info in images:
            class_name = img_info['class']
            src_path = img_info['path']
            
            # Создаем директорию для класса
            class_dir = target_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            
            # Копируем изображение
            dst_path = class_dir / src_path.name
            shutil.copy2(src_path, dst_path)
    
    # Копируем данные
    print("Копирование train данных...")
    copy_to_yolo_structure(train_images, train_dir)
    
    print("Копирование val данных...")
    copy_to_yolo_structure(val_images, val_dir)
    
    # Создаем README файл с информацией о классах
    with open(dataset_dir / 'classes.txt', 'w') as f:
        for class_name in unique_classes:
            f.write(f"{class_name}\n")
    
    # Создаем mapping файл
    with open(dataset_dir / 'class_mapping.json', 'w') as f:
        import json
        mapping = {
            'idx_to_class': {str(i): cls for i, cls in enumerate(unique_classes)},
            'class_to_idx': class_mapping,
            'class_details': {}
        }
        
        # Добавляем информацию о каждом классе
        for img in all_images:
            class_name = img['class']
            if class_name not in mapping['class_details']:
                mapping['class_details'][class_name] = {
                    'plant': img['plant'],
                    'disease': img['disease'],
                    'count': 0
                }
            mapping['class_details'][class_name]['count'] += 1
        
        json.dump(mapping, f, indent=4)
    
    print(f"\nСтруктура датасета создана в: {dataset_dir}")
    print(f"Классы: {unique_classes}")
    
    return str(dataset_dir), class_mapping

def train_yolo_model(data_dir, model_name='models/yolov8s-cls.pt', epochs=50):
    """
    Тренировка классификационной модели YOLOv8
    """
    import torch
    
    # Для классификации используем yolov8n-cls.yaml
    model = YOLO(model_name)
    
    # Тренировка с упрощенными параметрами для классификации
    results = model.train(
        data=data_dir,  # Важно: путь к директории, не к YAML файлу!
        epochs=epochs,
        imgsz=224,
        batch=32 if torch.cuda.is_available() else 8,
        patience=10,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        workers=4,
        seed=42,
        lr0=0.001,  # Уменьшил learning rate
        lrf=0.01,
        optimizer='AdamW',  # AdamW часто лучше для классификации
        weight_decay=0.0001,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=0.0,  # Для классификации не нужны box loss
        cls=0.5,
        dfl=0.0,  # Для классификации не нужен dfl loss
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0,  # Мозаика может не подходить для классификации
        mixup=0.1,  # Mixup может помочь
        copy_paste=0.0,
        dropout=0.1,
        verbose=True,
        exist_ok=True,
        pretrained=True,
        project='runs/train',
        name='plant_classification',
        save=True,
        save_period=10,
        val=True,
        plots=True,
        cos_lr=True  # Cosine learning rate scheduler
    )
    
    return results

if __name__ == "__main__":
    
    # Путь к вашим данным (измените на свой)
    data_path = "dataset/Final Dataset/"  # Директория с вашими данными
    
    # Проверяем существование пути
    if not os.path.exists(data_path):
        print(f"Ошибка: Директория {data_path} не найдена!")
        print("Создайте структуру: plant_data/растение/заболевание/изображения.jpg")
        exit(1)
    
    # 1. Подготовка данных
    print("=" * 60)
    print("ПОДГОТОВКА ДАННЫХ ДЛЯ YOLOv8 КЛАССИФИКАЦИИ")
    print("=" * 60)
    
    try:
        dataset_dir, class_mapping = prepare_yolo_dataset(data_path)
        print(f"Датасет подготовлен: {dataset_dir}")
        
        # Сохраняем mapping классов отдельно
        import json
        with open('class_mapping.json', 'w') as f:
            json.dump(class_mapping, f, indent=4)
        
        # 2. Тренировка модели
        print("\n" + "=" * 60)
        print("НАЧАЛО ТРЕНИРОВКИ МОДЕЛИ")
        print("=" * 60)
        
        results = train_yolo_model(dataset_dir, epochs=50)
        
        print("\n" + "=" * 60)
        print("ТРЕНИРОВКА ЗАВЕРШЕНА!")
        print("=" * 60)
        
        # Выводим информацию о лучшей модели
        best_model_path = "runs/train/plant_classification/weights/best.pt"
        if os.path.exists(best_model_path):
            print(f"\nЛучшая модель сохранена: {best_model_path}")
            
            # Загружаем и тестируем модель
            print("\nТестирование модели на валидационном наборе...")
            model = YOLO(best_model_path)
            metrics = model.val()
            print(f"Точность (top1): {metrics.top1:.2f}%")
            print(f"Точность (top5): {metrics.top5:.2f}%")
        
    except Exception as e:
        print(f"\nОШИБКА: {e}")
        import traceback
        traceback.print_exc()