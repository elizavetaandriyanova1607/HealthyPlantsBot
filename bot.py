import asyncio
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from threading import Lock
from typing import Optional, Dict, Any, List

import cv2
import numpy as np
from PIL import Image
from aiogram import Bot, Dispatcher, Router, F
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton, ReplyKeyboardRemove
from ultralytics import YOLO

import onnxruntime as ort
import torch
from torchvision import transforms
import json
import os

from config import Settings

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ImageQualityResult:
    """Результат проверки качества изображения"""
    is_ok: bool
    message: str
    brightness: float = 0.0
    contrast: float = 0.0
    blur: float = 0.0


@dataclass
class DetectionResult:
    """Результат детекции растения"""
    is_detected: bool
    message: str
    bbox_info: Optional[Dict[str, Any]] = None


@dataclass
class ClassificationResult:
    """Результат классификации заболевания"""
    plant_name: str
    disease_name: str
    confidence: float
    is_healthy: bool
    recommendations: List[str]


class PlantDiseaseClassifier:
    """Классификатор заболеваний растений с потокобезопасным инференсом"""
    
    def __init__(self, onnx_path: str, class_mapping_path: str, img_size: int = 224):
        """
        Инициализация классификатора
        
        Args:
            onnx_path: путь к ONNX модели
            class_mapping_path: путь к файлу с mapping классов
            img_size: размер изображения для модели
        """
        self.img_size = img_size
        self._lock = Lock()  # Блокировка для потокобезопасного инференса
        
        # Загружаем ONNX модель
        try:
            logger.info(f"Загрузка ONNX модели из {onnx_path}")
            self.session = ort.InferenceSession(onnx_path)
            logger.info("ONNX модель успешно загружена")
        except Exception as e:
            logger.error(f"Ошибка загрузки ONNX модели: {e}")
            raise
        
        # Загружаем mapping классов
        if os.path.exists(class_mapping_path):
            try:
                with open(class_mapping_path, 'r') as f:
                    self.class_mapping = json.load(f)
                
                # Создаем обратное mapping
                self.idx_to_class = {v: k for k, v in self.class_mapping.items()}
                
                # Создаем словарь с детальной информацией о классах
                self.class_details = {}
                for class_name, idx in self.class_mapping.items():
                    if '_' in class_name:
                        parts = class_name.split('_', 1)
                        plant = parts[0]
                        disease = parts[1]
                        self.class_details[class_name] = {
                            'plant': plant,
                            'disease': disease,
                            'is_healthy': 'healthy' in disease.lower()
                        }
                
                logger.info(f"Загружено {len(self.class_mapping)} классов")
                
            except Exception as e:
                logger.error(f"Ошибка загрузки mapping классов: {e}")
                self.idx_to_class = {}
                self.class_details = {}
                self.class_mapping = {}
        else:
            logger.warning(f"Файл mapping классов не найден: {class_mapping_path}")
            self.idx_to_class = {}
            self.class_details = {}
            self.class_mapping = {}
            
        # Трансформации для изображений
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Классификатор инициализирован. Размер изображения: {img_size}")
        logger.info(f"Устройство: {'CUDA доступно' if torch.cuda.is_available() else 'CPU'}")
    
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Предобработка изображения
        
        Args:
            image: PIL Image
            
        Returns:
            Преобразованное изображение в виде numpy array
        """
        try:
            # Конвертируем в RGB если необходимо
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Применяем трансформации
            img_tensor = self.transform(image)
            
            # Добавляем batch dimension
            img_tensor = img_tensor.unsqueeze(0)
            
            return img_tensor.numpy()
            
        except Exception as e:
            logger.error(f"Ошибка предобработки изображения: {e}")
            raise
    
    def predict(self, image: Image.Image, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Предсказание класса изображения с потокобезопасностью
        
        Args:
            image: входное изображение (PIL Image)
            top_k: количество топовых предсказаний
            
        Returns:
            Список словарей с предсказаниями
        """
        try:
            # Предобработка
            input_tensor = self.preprocess_image(image)
            
            # Получаем имя входного тензора
            input_name = self.session.get_inputs()[0].name
            
            # Инференс с блокировкой для потокобезопасности
            with self._lock:
                logger.debug("Начало инференса ONNX модели")
                outputs = self.session.run(None, {input_name: input_tensor})
                logger.debug("Инференс ONNX модели завершен")
            
            # Получаем логиты
            logits = outputs[0]
            
            # Применяем softmax для получения вероятностей
            probabilities = torch.softmax(torch.tensor(logits), dim=1)
            
            # Получаем топ-K предсказаний
            k = min(top_k, probabilities.shape[1])
            top_probs, top_indices = torch.topk(probabilities, k)
            
            # Формируем результат
            predictions = []
            for i in range(k):
                idx = top_indices[0, i].item()
                prob = top_probs[0, i].item()
                
                class_name = self.idx_to_class.get(idx, f"class_{idx}")
                
                # Получаем детальную информацию о классе
                class_info = self.class_details.get(class_name, {
                    'plant': 'Неизвестно',
                    'disease': class_name,
                    'is_healthy': False
                })
                
                predictions.append({
                    'class_index': idx,
                    'class_name': class_name,
                    'plant': class_info['plant'],
                    'disease': class_info['disease'],
                    'probability': prob,
                    'confidence': f"{prob:.1%}",
                    'is_healthy': class_info['is_healthy']
                })
            
            logger.info(f"Получено {len(predictions)} предсказаний")
            return predictions
            
        except Exception as e:
            logger.error(f"Ошибка предсказания: {e}")
            raise
    
    def crop_plant_from_image(self, image: Image.Image, bbox: List[float], 
                             padding: float = 0.1) -> Image.Image:
        """
        Вырезает растение из изображения по BBOX
        
        Args:
            image: исходное изображение
            bbox: [x1, y1, x2, y2] координаты BBOX
            padding: относительный отступ от BBOX
            
        Returns:
            Вырезанное изображение растения
        """
        try:
            img_width, img_height = image.size
            x1, y1, x2, y2 = bbox
            
            # Рассчитываем padding в пикселях
            pad_x = int((x2 - x1) * padding)
            pad_y = int((y2 - y1) * padding)
            
            # Добавляем padding с учетом границ изображения
            x1 = max(0, int(x1) - pad_x)
            y1 = max(0, int(y1) - pad_y)
            x2 = min(img_width, int(x2) + pad_x)
            y2 = min(img_height, int(y2) + pad_y)
            
            # Вырезаем область
            cropped = image.crop((x1, y1, x2, y2))
            
            logger.debug(f"Вырезано растение: {cropped.size} пикселей")
            return cropped
            
        except Exception as e:
            logger.error(f"Ошибка при вырезании растения: {e}")
            raise
    
    def get_recommendations(self, plant: str, disease: str, is_healthy: bool) -> List[str]:
        """
        Генерирует рекомендации на основе диагноза
        Специфические рекомендации для каждого заболевания из вашего файла
        """
        recommendations = []
        
        # Базовые рекомендации для всех растений
        base_recommendations = [
            "💧 Поддерживайте оптимальный режим полива",
            "🌞 Обеспечьте подходящее освещение",
            "🌡️ Поддерживайте оптимальную температуру",
            "🌱 Используйте качественную почву"
        ]
        
        if is_healthy:
            recommendations.append(f"✅ {plant} выглядит здоровым!")
            recommendations.extend(base_recommendations)
            recommendations.append("🔄 Продолжайте регулярный уход")
            return recommendations
        
        # Специфические рекомендации для каждого заболевания
        disease_key = f"{plant}_{disease}"
        
        # Определяем тип проблемы для общих рекомендаций
        problem_type = None
        if 'Anthracnose' in disease:
            problem_type = 'грибковое'
        elif 'Bacterial' in disease:
            problem_type = 'бактериальное'
        elif 'Virus' in disease or 'Mosaic' in disease:
            problem_type = 'вирусное'
        elif 'Mildew' in disease or 'Powdery' in disease:
            problem_type = 'грибковое (мучнистая роса)'
        elif 'Rust' in disease:
            problem_type = 'грибковое (ржавчина)'
        elif 'Spot' in disease or 'Blotch' in disease:
            problem_type = 'пятнистость'
        elif 'Necrosis' in disease or 'Withering' in disease:
            problem_type = 'некроз'
        elif 'Chlorosis' in disease:
            problem_type = 'хлороз'
        elif 'Toxicity' in disease:
            problem_type = 'токсичность'
        elif 'Infestation' in disease or 'Insect' in disease:
            problem_type = 'вредители'
        
        # Добавляем общую информацию о проблеме
        if problem_type:
            recommendations.append(f"⚠️ Обнаружено: {disease} ({problem_type})")
        else:
            recommendations.append(f"⚠️ Обнаружено: {disease}")
        
        # Специфические рекомендации по растениям и заболеваниям
        if plant == "Aloe Vera":
            if disease == "Anthracnose":
                recommendations.extend([
                    "🍃 Удалите пораженные листья",
                    "💦 Сократите полив и избегайте попадания воды на листья",
                    "🔄 Улучшите вентиляцию вокруг растения",
                    "🧪 Обработайте фунгицидом на основе меди"
                ])
            elif disease == "Leaf_Spot":
                recommendations.extend([
                    "🍃 Удалите поврежденные листья",
                    "💦 Поливайте только почву, избегая листьев",
                    "🌞 Обеспечьте яркое, но рассеянное освещение",
                    "🧪 Используйте фунгицид"
                ])
            elif disease == "Rust":
                recommendations.extend([
                    "🍃 Удалите сильно пораженные листья",
                    "💨 Улучшите циркуляцию воздуха",
                    "💧 Сократите полив в зимний период",
                    "🧪 Обработайте системным фунгицидом"
                ])
            elif disease == "Sunburn":
                recommendations.extend([
                    "🌞 Переместите в полутень",
                    "💦 Увеличьте полив в жаркие дни",
                    "🛡️ Защищайте от прямых солнечных лучей с 11 до 16 часов",
                    "🌿 Дайте время на восстановление"
                ])
                
        elif plant == "Cactus":
            if disease == "Dactylopius_Opuntia":
                recommendations.extend([
                    "🐛 Удалите вредителей вручную ватной палочкой со спиртом",
                    "🚿 Промойте растение водой с мылом",
                    "🧪 Обработайте инсектицидом (Актара, Актеллик)",
                    "🔍 Регулярно осматривайте на наличие вредителей"
                ])
                
        elif plant == "Chrysanthemum":
            if disease == "Bacterial_Leaf_Spot":
                recommendations.extend([
                    "🍃 Удалите все пораженные листья",
                    "💦 Избегайте верхнего полива",
                    "🔄 Улучшите циркуляцию воздуха",
                    "🧪 Обработайте бактерицидным препаратом"
                ])
            elif disease == "Septoria_Leaf_Spot":
                recommendations.extend([
                    "🍃 Удалите и уничтожьте пораженные листья",
                    "💦 Поливайте утром, чтобы листья высыхали",
                    "🌿 Проредите растение для лучшей вентиляции",
                    "🧪 Обработайте фунгицидом"
                ])
                
        elif plant == "Hibiscus":
            if disease == "Blight":
                recommendations.extend([
                    "🍃 Удалите все пораженные части",
                    "💦 Избегайте переувлажнения почвы",
                    "🌞 Обеспечьте хорошее освещение",
                    "🧪 Обработайте системным фунгицидом"
                ])
            elif disease == "Necrosis":
                recommendations.extend([
                    "🍃 Удалите некротические участки",
                    "💧 Отрегулируйте полив",
                    "🌿 Проверьте корневую систему",
                    "🧪 Внесите комплексное удобрение"
                ])
            elif disease == "Scorch":
                recommendations.extend([
                    "🌞 Защитите от прямого солнца в полдень",
                    "💦 Увеличьте полив в жаркую погоду",
                    "🌡️ Не допускайте перегрева корней",
                    "🌿 Опрыскивайте листья водой"
                ])
                
        elif plant == "Money Plant":
            if disease == "Bacterial_Wilt":
                recommendations.extend([
                    "✂️ Удалите пораженные стебли",
                    "🔄 Пересадите в свежую стерильную почву",
                    "💧 Сократите полив",
                    "🧪 Обработайте бактерицидом"
                ])
            elif disease == "Chlorosis":
                recommendations.extend([
                    "🌿 Внесите железосодержащие удобрения",
                    "💧 Поливайте отстоянной водой",
                    "📊 Проверьте pH почвы (должен быть 6.0-6.5)",
                    "🌞 Увеличьте освещение"
                ])
            elif disease == "Manganese_Toxicity":
                recommendations.extend([
                    "💧 Промойте почву большим количеством воды",
                    "🔄 Пересадите в свежую почву",
                    "📊 Проверьте pH почвы",
                    "🌿 Временно прекратите подкормки"
                ])
                
        elif plant == "Rose":
            if disease == "Black_Spot":
                recommendations.extend([
                    "🍃 Удалите и сожгите пораженные листья",
                    "💦 Поливайте под корень",
                    "🌿 Проредите куст для вентиляции",
                    "🧪 Обработайте фунгицидом каждые 7-10 дней"
                ])
            elif disease == "Downy_Mildew":
                recommendations.extend([
                    "🍃 Удалите все пораженные части",
                    "💨 Улучшите циркуляцию воздуха",
                    "🌞 Обеспечьте больше солнца",
                    "🧪 Обработайте препаратами с манкоцебом"
                ])
            elif disease == "Insect_Damage":
                recommendations.extend([
                    "🐛 Определите вредителя",
                    "🧪 Используйте соответствующий инсектицид",
                    "🚿 Промойте растение водой",
                    "🔍 Регулярно осматривайте"
                ])
            elif disease == "Mosaic_Virus" or disease == "Yellow_Mosaic_Virus":
                recommendations.extend([
                    "🍃 Уничтожьте сильно пораженные растения",
                    "🐜 Боритесь с тлей-переносчиком",
                    "🧤 Дезинфицируйте инструменты",
                    "🔄 Не используйте черенки от больных растений"
                ])
            elif disease == "Powdery_Mildew":
                recommendations.extend([
                    "🍃 Удалите пораженные листья",
                    "💨 Улучшите вентиляцию",
                    "🌞 Увеличьте освещение",
                    "🧪 Обработайте серосодержащим фунгицидом"
                ])
            elif disease == "Rust":
                recommendations.extend([
                    "🍃 Удалите пораженные листья",
                    "💦 Избегайте полива по листьям",
                    "🌿 Не допускайте загущения",
                    "🧪 Обработайте фунгицидом"
                ])
                
        elif plant == "Snake Plant":
            if disease == "Anthracnose":
                recommendations.extend([
                    "🍃 Удалите пораженные листья",
                    "💧 Сократите полив",
                    "🌞 Увеличьте освещение",
                    "🧪 Обработайте фунгицидом"
                ])
            elif disease == "Leaf_Withering":
                recommendations.extend([
                    "💧 Проверьте режим полива",
                    "🌡️ Обеспечьте температуру 18-27°C",
                    "🌞 Избегайте прямых солнечных лучей",
                    "🌿 Пересадите при необходимости"
                ])
                
        elif plant == "Spider Plant":
            if disease == "Fungal_leaf_spot":
                recommendations.extend([
                    "🍃 Удалите пятнистые листья",
                    "💦 Уменьшите влажность воздуха",
                    "🌞 Увеличьте освещение",
                    "🧪 Обработайте фунгицидом"
                ])
            elif disease == "Leaf_Tip_Necrosis":
                recommendations.extend([
                    "💧 Используйте отстоянную воду",
                    "🌡️ Избегайте холодных сквозняков",
                    "🌿 Внесите удобрение с микроэлементами",
                    "📊 Проверьте уровень фтора в воде"
                ])
                
        elif plant == "Turmeric":
            if disease == "Aphid_Infestation":
                recommendations.extend([
                    "🐛 Смойте тлю струей воды",
                    "🧪 Используйте инсектицидное мыло",
                    "🌿 Посадите растения-репелленты рядом",
                    "🐞 Привлеките божьих коровок"
                ])
            elif disease == "Blotch":
                recommendations.extend([
                    "🍃 Удалите пораженные листья",
                    "💦 Сократите полив",
                    "🌞 Обеспечьте хорошее освещение",
                    "🧪 Обработайте фунгицидом"
                ])
            elif disease == "Leaf_Necrosis":
                recommendations.extend([
                    "💧 Отрегулируйте полив",
                    "🌡️ Обеспечьте температуру 20-30°C",
                    "🌿 Внесите калийные удобрения",
                    "📊 Проверьте дренаж почвы"
                ])
            elif disease == "Leaf_Spot":
                recommendations.extend([
                    "🍃 Удалите больные листья",
                    "💦 Избегайте переувлажнения",
                    "🌞 Увеличьте доступ света",
                    "🧪 Обработайте медьсодержащим фунгицидом"
                ])
        
        # Если не нашли специфических рекомендаций, добавляем общие
        if len(recommendations) <= 1:  # только первая строка добавлена
            recommendations.extend([
                f"🍃 Удалите пораженные части {plant}",
                f"💧 Отрегулируйте режим полива",
                f"🌞 Обеспечьте оптимальное освещение",
                f"🧪 При необходимости обработайте соответствующим препаратом"
            ])
        
        # Добавляем базовые рекомендации
        recommendations.extend(base_recommendations)
        
        # Добавляем совет обратиться к специалисту
        recommendations.append("🩺 Для точного диагноза обратитесь к специалисту")
        
        return recommendations


class HealthyPlantsBot:
    def __init__(self, token: str,
                 detection_model_path: str,
                 classification_model_path: str,
                 class_mapping_path: str,
                 settings: Settings,
                 max_workers: int = 4):
        self.token = token
        self.bot = Bot(token=token)
        self.dp = Dispatcher()
        self.router = Router()
        self.settings = settings

        # Модели и блокировки
        self.detection_model = None
        self.classification_model = None
        self._detection_lock = Lock()
        self._classification_lock = Lock()

        # Пул потоков для тяжелых операций
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        self.setup_handlers()
        self.load_models(detection_model_path, classification_model_path, class_mapping_path)

    def setup_handlers(self):
        """Настройка обработчиков сообщений"""
        self.dp.include_router(self.router)

        # Команды
        self.router.message.register(self.start_handler, CommandStart())
        self.router.message.register(self.help_handler, Command("help"))
        self.router.message.register(self.info_handler, Command("info"))
        self.router.message.register(self.status_handler, Command("status"))
        self.router.message.register(self.plants_handler, Command("plants"))

        # Обработка фото
        self.router.message.register(self.photo_handler, F.photo)

        # Обработка текстовых кнопок
        self.router.message.register(self.send_photo_handler, F.text == "📸 Отправить фото")
        self.router.message.register(self.unknown_message_handler)

    def load_models(self, detection_path: str, classification_path: str, 
                   class_mapping_path: str):
        """Загрузка моделей детекции и классификации"""
        try:
            # Загрузка модели детекции
            logger.info("Загрузка модели детекции растений...")
            with self._detection_lock:
                self.detection_model = YOLO(detection_path, task='detect')
            logger.info("Модель детекции загружена успешно")
            
            # Загрузка модели классификации
            if classification_path and os.path.exists(classification_path):
                logger.info("Загрузка модели классификации заболеваний...")
                with self._classification_lock:
                    self.classification_model = PlantDiseaseClassifier(
                        classification_path,
                        class_mapping_path,
                        img_size=224
                    )
                logger.info("Модель классификации загружена успешно")
            else:
                logger.warning("Модель классификации не найдена, будет использована только детекция")
                
        except Exception as e:
            logger.error(f"Ошибка загрузки моделей: {e}")
            raise

    async def run_in_thread_pool(self, func, *args, **kwargs):
        """Запуск блокирующей функции в пуле потоков"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            partial(func, *args, **kwargs)
        )

    def check_image_quality(self, image: Image.Image) -> ImageQualityResult:
        """Проверка качества изображения (блокирующая операция)"""
        try:
            logger.debug("Начало проверки качества изображения")
            
            # Конвертируем в OpenCV формат
            open_cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            # Проверка разрешения
            height, width = open_cv_image.shape[:2]
            if width < self.settings.MIN_WIDTH or height < self.settings.MIN_HEIGHT:
                logger.warning(f"Низкое разрешение: {width}x{height}")
                return ImageQualityResult(
                    False,
                    "❌ Слишком низкое разрешение. Минимум: 640x480 пикселей"
                )

            # Проверка яркости
            hsv = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2HSV)
            brightness = np.mean(hsv[:, :, 2])
            if brightness < self.settings.MIN_BRIGHTNESS:
                logger.warning(f"Низкая яркость: {brightness:.1f}")
                return ImageQualityResult(
                    False,
                    "❌ Слишком темное фото. Улучшите освещение"
                )
            if brightness > self.settings.MAX_BRIGHTNESS:
                logger.warning(f"Высокая яркость: {brightness:.1f}")
                return ImageQualityResult(
                    False,
                    "❌ Слишком яркое фото. Избегайте пересветов"
                )

            # Проверка контраста
            gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
            contrast = np.std(gray)
            if contrast < self.settings.MIN_CONTRAST:
                logger.warning(f"Низкий контраст: {contrast:.1f}")
                return ImageQualityResult(
                    False,
                    "❌ Слишком низкий контраст. Сделайте фото при лучшем освещении",
                    contrast=contrast
                )

            # Проверка размытия (Laplacian variance)
            blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()
            if blur_value < self.settings.MIN_BLUR_VALUE:
                logger.warning(f"Низкая резкость: {blur_value:.1f}")
                return ImageQualityResult(
                    False,
                    "❌ Фото слишком размытое. Сфокусируйтесь на растении",
                    blur=blur_value
                )

            logger.debug(f"Качество изображения OK: яркость={brightness:.1f}, "
                        f"контраст={contrast:.1f}, резкость={blur_value:.1f}")
            return ImageQualityResult(
                True,
                "✅ Качество фото хорошее",
                brightness=brightness,
                contrast=contrast,
                blur=blur_value
            )

        except Exception as e:
            logger.error(f"Ошибка проверки качества: {e}")
            return ImageQualityResult(False, "❌ Ошибка анализа фото")

    def detect_plant_with_yolo(self, image: Image.Image) -> DetectionResult:
        """Детекция растения с помощью YOLO (блокирующая операция)"""
        try:
            if self.detection_model is None:
                logger.error("Модель детекции не загружена")
                return DetectionResult(False, "❌ Модель детекции не загружена")

            logger.debug("Начало детекции растения")
            
            # Конвертируем PIL в numpy array для YOLO
            image_np = np.array(image)

            # Защищаем инференс модели блокировкой
            with self._detection_lock:
                results = self.detection_model.predict(
                    image_np,
                    conf=self.settings.MIN_CONFIDENCE,
                    agnostic_nms=True,
                    verbose=False
                )

            if len(results) == 0 or len(results[0].boxes) == 0:
                logger.info("Растения не обнаружены на фото")
                return DetectionResult(False, "❌ Растение не обнаружено на фото")

            # Ищем bounding box с наибольшей уверенностью
            best_conf = 0
            best_box = None
            
            for box in results[0].boxes:
                conf = box.conf.item()
                if conf > best_conf:
                    best_conf = conf
                    best_box = box.xyxy[0].cpu().numpy()

            if best_conf < self.settings.MIN_CONFIDENCE:
                logger.info(f"Низкая уверенность детекции: {best_conf:.2f}")
                return DetectionResult(
                    False,
                    f"❌ Не удалось уверенно определить растение (уверенность: {best_conf:.2f})"
                )

            # Рассчитываем площадь bounding box
            img_width, img_height = image.size
            x1, y1, x2, y2 = best_box
            bbox_area = (x2 - x1) * (y2 - y1)
            total_area = img_width * img_height
            coverage = bbox_area / total_area

            if coverage < self.settings.MIN_COVERAGE:
                logger.info(f"Растение слишком маленькое: {coverage:.1%}")
                return DetectionResult(
                    False,
                    f"❌ Растение слишком маленькое ({coverage:.1%}). Приблизьте камеру"
                )

            bbox_info = {
                'bbox': best_box.tolist(),
                'confidence': best_conf,
                'coverage': coverage,
                'image_size': (img_width, img_height)
            }

            logger.info(f"Растение обнаружено: уверенность={best_conf:.2f}, покрытие={coverage:.1%}")
            return DetectionResult(
                True,
                f"✅ Растение обнаружено (уверенность: {best_conf:.2f})",
                bbox_info
            )

        except Exception as e:
            logger.error(f"Ошибка YOLO детекции: {e}")
            return DetectionResult(False, f"❌ Ошибка анализа растения: {str(e)}")

    def classify_plant_disease(self, image: Image.Image, bbox_info: Dict) -> ClassificationResult:
        """Классификация заболевания растения (блокирующая операция)"""
        try:
            if self.classification_model is None:
                logger.error("Модель классификации не загружена")
                return ClassificationResult(
                    plant_name="Неизвестно",
                    disease_name="Модель классификации не загружена",
                    confidence=0.0,
                    is_healthy=False,
                    recommendations=["⚠️ Модель классификации не доступна"]
                )

            logger.debug("Начало классификации заболевания")
            
            # Вырезаем растение по BBOX
            cropped_image = self.classification_model.crop_plant_from_image(
                image, bbox_info['bbox']
            )
            
            # Классифицируем заболевание
            predictions = self.classification_model.predict(cropped_image, top_k=3)
            
            if not predictions:
                logger.warning("Не удалось классифицировать растение")
                return ClassificationResult(
                    plant_name="Неизвестно",
                    disease_name="Не удалось определить",
                    confidence=0.0,
                    is_healthy=False,
                    recommendations=["⚠️ Не удалось классифицировать растение"]
                )
            
            # Берем лучшее предсказание
            best_pred = predictions[0]
            
            # Генерируем рекомендации
            recommendations = self.classification_model.get_recommendations(
                best_pred['plant'],
                best_pred['disease'],
                best_pred['is_healthy']
            )
            
            logger.info(f"Классификация завершена: {best_pred['plant']} - {best_pred['disease']} "
                       f"(уверенность: {best_pred['probability']:.2f})")
            
            return ClassificationResult(
                plant_name=best_pred['plant'],
                disease_name=best_pred['disease'],
                confidence=best_pred['probability'],
                is_healthy=best_pred['is_healthy'],
                recommendations=recommendations
            )
            
        except Exception as e:
            logger.error(f"Ошибка классификации заболевания: {e}")
            return ClassificationResult(
                plant_name="Неизвестно",
                disease_name=f"Ошибка анализа: {str(e)}",
                confidence=0.0,
                is_healthy=False,
                recommendations=["❌ Произошла ошибка при анализе заболевания"]
            )

    async def photo_handler(self, message: Message):
        """Обработчик фотографий"""
        user_id = message.from_user.id
        logger.info(f"Получено фото от пользователя {user_id}")

        try:
            await message.answer("🔍 Анализирую качество фото...")

            # Скачиваем фото
            photo = message.photo[-1]
            file = await self.bot.get_file(photo.file_id)
            file_bytes = await self.bot.download_file(file.file_path)

            # Конвертируем в PIL Image
            image = Image.open(io.BytesIO(file_bytes.read()))

            # Проверка качества фото
            quality_result = await self.run_in_thread_pool(self.check_image_quality, image)
            if not quality_result.is_ok:
                await message.answer(quality_result.message)
                return

            await message.answer("🌿 Ищу растение на фото...")

            # Детекция растения
            detection_result = await self.run_in_thread_pool(self.detect_plant_with_yolo, image)

            if not detection_result.is_detected:
                await message.answer(detection_result.message)
                return

            await message.answer(
                f"{detection_result.message}\n"
                f"📐 Растение занимает {detection_result.bbox_info['coverage']:.1%} фото\n"
                "🔬 Анализирую возможные болезни..."
            )

            # Классификация заболевания
            classification_result = await self.run_in_thread_pool(
                self.classify_plant_disease, image, detection_result.bbox_info
            )

            # Формируем ответ
            response = self.format_classification_response(classification_result)
            await message.answer(response, parse_mode=ParseMode.HTML)

        except Exception as e:
            logger.error(f"Ошибка обработки фото от пользователя {user_id}: {e}")
            await message.answer("❌ Произошла ошибка при обработке фото. Попробуйте еще раз.")

    def format_classification_response(self, result: ClassificationResult) -> str:
        """Форматирует результат классификации для ответа"""
        if result.is_healthy:
            status_icon = "✅"
            status_text = "ЗДОРОВО"
            title = f"{status_icon} РАСТЕНИЕ ЗДОРОВО!"
        else:
            status_icon = "⚠️"
            status_text = "ТРЕБУЕТ ВНИМАНИЯ"
            title = f"{status_icon} ОБНАРУЖЕНА ПРОБЛЕМА"

        response_lines = [
            f"<b>{title}</b>",
            "",
            f"<b>🌿 Растение:</b> {result.plant_name}",
            f"<b>🔍 Диагноз:</b> {result.disease_name}",
            f"<b>📊 Уверенность:</b> {result.confidence:.1%}",
            f"<b>📈 Статус:</b> {status_text}",
            "",
            "<b>🎯 РЕКОМЕНДАЦИИ:</b>"
        ]
        
        for i, rec in enumerate(result.recommendations, 1):
            response_lines.append(f"{i}. {rec}")
        
        response_lines.extend([
            "",
            "<i>💡 Это автоматическая диагностика. Для точного диагноза обратитесь к специалисту.</i>",
            "<i>🌱 Правильный уход - залог здоровья ваших растений!</i>"
        ])
        
        return "\n".join(response_lines)

    async def start_handler(self, message: Message):
        """Обработчик команды /start"""
        welcome_text = (
            "🌿 <b>Добро пожаловать в HealthyPlants!</b> 🌿\n\n"
            "Я помогу определить болезни ваших растений по фотографии.\n\n"
            "<b>Поддерживаемые растения:</b>\n"
            "• Алоэ Вера (Aloe Vera)\n"
            "• Кактусы (Cactus)\n"
            "• Хризантемы (Chrysanthemum)\n"
            "• Гибискус (Hibiscus)\n"
            "• Денежное дерево (Money Plant)\n"
            "• Розы (Rose)\n"
            "• Сансевиерия (Snake Plant)\n"
            "• Хлорофитум (Spider Plant)\n"
            "• Куркума (Turmeric)\n\n"
            "<b>Как использовать:</b>\n"
            "1. Сделайте четкое фото растения при хорошем освещении\n"
            "2. Убедитесь, что растение занимает большую часть кадра\n"
            "3. Отправьте фото боту\n\n"
            "<b>Доступные команды:</b>\n"
            "/start - начать работу\n"
            "/help - справка\n"
            "/info - информация о боте\n"
            "/plants - список растений\n"
            "/status - статус моделей"
        )

        keyboard = ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton(text="📸 Отправить фото")],
                [KeyboardButton(text="/help"), KeyboardButton(text="/info")],
                [KeyboardButton(text="/plants"), KeyboardButton(text="/status")]
            ],
            resize_keyboard=True
        )

        await message.answer(
            welcome_text,
            reply_markup=keyboard,
            parse_mode=ParseMode.HTML
        )

    async def help_handler(self, message: Message):
        """Обработчик команды /help"""
        help_text = (
            "🆘 <b>Помощь по использованию бота</b>\n\n"
            "<b>Требования к фото:</b>\n"
            f"• Минимальное разрешение: {self.settings.MIN_WIDTH}x{self.settings.MIN_HEIGHT} пикселей\n"
            "• Хорошая освещенность и контраст\n"
            f"• Растение должно занимать ≥{self.settings.MIN_COVERAGE:.0%} площади фото\n"
            "• Фото должно быть четким, без размытия\n\n"
            "<b>Процесс анализа:</b>\n"
            "1. Проверка качества фото\n"
            "2. Обнаружение растения\n"
            "3. Классификация заболевания\n"
            "4. Выдача рекомендаций\n\n"
            "⚠️ <i>Бот предназначен для предварительной диагностики.</i>"
        )

        await message.answer(help_text, parse_mode=ParseMode.HTML)

    async def info_handler(self, message: Message):
        """Обработчик команды /info"""
        info_text = (
            "ℹ️ <b>Информация о боте</b>\n\n"
            "<b>Возможности:</b>\n"
            "• Автоматическое обнаружение растений на фото\n"
            "• Классификация заболеваний (9 видов растений)\n"
            "• Специфические рекомендации по уходу\n\n"
            "<b>Технологии:</b>\n"
            "• Детекция: YOLOv8\n"
            "• Классификация: ONNX модель\n"
            "• Анализ качества: OpenCV\n\n"
            f"<b>Статус моделей:</b>\n"
            f"• Детекция: {'✅ Загружена' if self.detection_model else '❌ Не загружена'}\n"
            f"• Классификация: {'✅ Загружена' if self.classification_model else '❌ Не загружена'}"
        )

        await message.answer(info_text, parse_mode=ParseMode.HTML)

    async def plants_handler(self, message: Message):
        """Обработчик команды /plants - показывает поддерживаемые растения и их заболевания"""
        if self.classification_model and hasattr(self.classification_model, 'class_mapping'):
            plants_dict = {}
            
            for class_name in self.classification_model.class_mapping.keys():
                if '_' in class_name:
                    plant, disease = class_name.split('_', 1)
                    if plant not in plants_dict:
                        plants_dict[plant] = []
                    if 'Healthy' in disease:
                        plants_dict[plant].append("✅ Здоровое")
                    else:
                        plants_dict[plant].append(disease.replace('_', ' '))
            
            response_lines = ["<b>🌿 ПОДДЕРЖИВАЕМЫЕ РАСТЕНИЯ И ЗАБОЛЕВАНИЯ</b>\n"]
            
            for plant, diseases in sorted(plants_dict.items()):
                response_lines.append(f"\n<b>{plant}:</b>")
                for disease in diseases:
                    response_lines.append(f"• {disease}")
            
            response_lines.append("\n<i>📸 Отправьте фото любого из этих растений для анализа</i>")
            
            await message.answer("\n".join(response_lines), parse_mode=ParseMode.HTML)
        else:
            await message.answer(
                "Модель классификации не загружена. Используйте /status для проверки.",
                parse_mode=ParseMode.HTML
            )

    async def status_handler(self, message: Message):
        """Обработчик команды /status"""
        status_lines = ["<b>📊 СТАТУС СИСТЕМЫ</b>\n"]
        
        # Статус моделей
        status_lines.append("<b>Модели:</b>")
        status_lines.append(f"• Детекция растений: {'✅ Активна' if self.detection_model else '❌ Не загружена'}")
        
        if self.classification_model:
            status_lines.append(f"• Классификация: ✅ Активна")
            status_lines.append(f"  - Классов: {len(self.classification_model.class_mapping)}")
            status_lines.append(f"  - Растений: {len(set([c.split('_')[0] for c in self.classification_model.class_mapping.keys() if '_' in c]))}")
        else:
            status_lines.append("• Классификация: ❌ Не загружена")
        
        # Статус пула потоков
        status_lines.append(f"\n<b>Пул потоков:</b> {self.max_workers} воркеров")
        
        await message.answer("\n".join(status_lines), parse_mode=ParseMode.HTML)

    async def send_photo_handler(self, message: Message):
        """Обработчик кнопки отправки фото"""
        await message.answer(
            "📷 Сделайте четкое фото растения и отправьте его мне.\n\n"
            "<b>Советы для лучшего результата:</b>\n"
            "• Хорошее естественное освещение\n"
            "• Растение должно занимать большую часть кадра\n"
            "• Фокус на листьях и стеблях\n"
            "• Снимите с нескольких ракурсов при необходимости\n\n"
            "<i>Поддерживаются: Алоэ, Кактусы, Хризантемы, Гибискус, Денежное дерево, Розы, Сансевиерия, Хлорофитум, Куркума</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=ReplyKeyboardRemove()
        )

    async def unknown_message_handler(self, message: Message):
        """Обработчик неизвестных сообщений"""
        await message.answer(
            "🤔 Я не понимаю эту команду.\n\n"
            "Используйте /help для получения справки или отправьте фото растения для анализа.\n\n"
            "Или воспользуйтесь кнопками:",
            reply_markup=ReplyKeyboardMarkup(
                keyboard=[
                    [KeyboardButton(text="📸 Отправить фото")],
                    [KeyboardButton(text="/help"), KeyboardButton(text="/plants")]
                ],
                resize_keyboard=True
            )
        )

    async def close(self):
        """Корректное закрытие ресурсов"""
        logger.info("Завершение работы бота...")
        self.executor.shutdown(wait=True)
        await self.bot.session.close()
        logger.info("Ресурсы освобождены")

    async def run(self):
        """Запуск бота"""
        try:
            logger.info("Запуск бота HealthyPlants...")
            await self.dp.start_polling(self.bot)
        except Exception as e:
            logger.error(f"Ошибка при запуске бота: {e}")
        finally:
            await self.close()