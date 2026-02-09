import asyncio

from bot import HealthyPlantsBot
from config import settings


async def main():
    """Основная функция"""
    bot = HealthyPlantsBot(settings.BOT_TOKEN,
                           detection_model_path=settings.DETECTION_MODEL_PATH,
                           classification_model_path=settings.CLASSIFICATION_MODEL_PATH,
                           class_mapping_path=settings.CLASS_MAPPING_PATH,
                           settings=settings,
                           max_workers=settings.MAX_WORKERS)
    await bot.run()


if __name__ == "__main__":
    asyncio.run(main())