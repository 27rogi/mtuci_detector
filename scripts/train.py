import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from ultralytics import YOLO, settings
from utils.logger import setupLogger
from config import DATASETS_DIRECTORY, EPOCHS, IMAGE_SIZE, BATCH_SIZE, DATASET, MODELS_DIRECTORY, MODELS_TO_TRAIN
import gc
import torch

logger = setupLogger()
CURRENT_PROJECT_DIR = str(Path.cwd())

def setDir():
    settings.update(
        {
            "datasets_dir": os.path.join(CURRENT_PROJECT_DIR, DATASETS_DIRECTORY),
            "runs_dir": os.path.join(
                CURRENT_PROJECT_DIR, MODELS_DIRECTORY
            ),
        }
    )
    logger.info(f"Используем папку {CURRENT_PROJECT_DIR}")

def cleanup(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def train(modelConfig):
    modelName = modelConfig["name"]
    modelDir = os.path.join(
        CURRENT_PROJECT_DIR, MODELS_DIRECTORY, modelName
    )
    weights = os.path.join(
        CURRENT_PROJECT_DIR, MODELS_DIRECTORY, modelName, modelConfig["weights"]
    )
    batch = BATCH_SIZE

    logger.info(f"Запуск обучения модели {modelName}")
    model = YOLO(weights)

    startTime = time.time()

    model.train(
        data=DATASET,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=batch,
        project=modelDir,
        exist_ok=True,
        device=0,
        workers=4,
        cache='disk',
        verbose=False,
        amp=True,
        val=True,
        patience=35, # прекращам обучение если модель уже получила лучший map50 и не может его превзойти
    )

    trainingTime = time.time() - startTime

    # 3. Путь теперь предсказуемый: runs/ИмяМодели/experiment/training_time.txt
    timeFilePath = os.path.join(modelDir, "time.txt")
    os.makedirs(os.path.dirname(timeFilePath), exist_ok=True)

    with open(timeFilePath, "w") as timeFile:
        timeFile.write(str(trainingTime))

    logger.info(
        f"Обучение {modelName} завершено. Время: {trainingTime:.2f} сек"
    )

    cleanup(model)

def spawnTrainSubprocess(modelConfig):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        modelConfig["name"],
        modelConfig["weights"],
    ]
    logger.info(f"Запуск отдельного процесса для {modelConfig['name']}")

    env = os.environ.copy()
    existingPythonPath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = CURRENT_PROJECT_DIR + (os.pathsep + existingPythonPath if existingPythonPath else "")

    result = subprocess.run(cmd, cwd=CURRENT_PROJECT_DIR, env=env)
    if result.returncode != 0:
        logger.error(
            f"Процесс {modelConfig['name']} ошибка: {result.returncode}"
        )
    else:
        logger.info(
            f"Процесс {modelConfig['name']} завершен"
        )


def trainAll():
    logger.info(f"Загрузка датасета {DATASET} и начало обучения моделей")

    for config in MODELS_TO_TRAIN:
        spawnTrainSubprocess(config)

    logger.info("Конвейер обучения полностью завершен")

def trainCmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("modelName", nargs="?", type=str)
    parser.add_argument("modelWeights", nargs="?", type=str)
    args = parser.parse_args()

    if args.modelName and args.modelWeights:
        try:
            train({ "name": args.modelName, "weights": args.modelWeights })
        except Exception as error:
            logger.error(f"Ошибка при обучении {args.modelName}: {error}")
            exit(1)
    else:
        trainAll()

if __name__ == "__main__":
    setDir()
    trainCmd()
