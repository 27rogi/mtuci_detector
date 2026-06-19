import os
import re
import time
import pandas as pd
from config import DATASETS_DIRECTORY, IMAGE_SIZE, MODELS_DIRECTORY
from utils.db import initDB, saveMetrics
from utils.logger import setupLogger
from ultralytics import YOLO
import glob
import random

logger = setupLogger()

def getSize(modelPath):
    if os.path.exists(modelPath):
        return os.path.getsize(modelPath) / (1024 * 1024)
    return 0.0

def getInference(weightsPath, runs=40):
    if not os.path.exists(weightsPath):
        return 0.0

    imageFiles = glob.glob(f"{DATASETS_DIRECTORY}/**/images/val/**/*.jpg", recursive=True)
    if not imageFiles:
        logger.error("Не найдены изображения в /images/val/ для бенчмарка, инференс будет 0.0")
        return 0.0

    # берем рандоные фотки без повторения
    sample = random.sample(imageFiles, min(runs, len(imageFiles)))
    model = YOLO(weightsPath)
    # прогрев модели чтобы избежать неточности
    model.predict(source=sample[0], imgsz=IMAGE_SIZE, verbose=False)

    times = []
    for imgPath in sample:
        start = time.time()
        model.predict(source=imgPath, imgsz=IMAGE_SIZE, verbose=False)
        times.append((time.time() - start) * 1000) # секунды в миллисекунды

    avg = round(sum(times) / len(times), 2)
    return avg

def getBestMetrics(csvPath):
    if not os.path.exists(csvPath):
        return None

    dataFrame = pd.read_csv(csvPath)
    dataFrame.columns = [col.strip() for col in dataFrame.columns]

    bestRowIndex = dataFrame["metrics/mAP50(B)"].idxmax()
    bestRow = dataFrame.loc[bestRowIndex]

    return {
        "map50": float(bestRow["metrics/mAP50(B)"].item()),
        "map50_95": float(bestRow["metrics/mAP50-95(B)"].item()),
        "precision": float(bestRow["metrics/precision(B)"].item()),
        "recall": float(bestRow["metrics/recall(B)"].item()),
        "false_positive": round(1.0 - float(bestRow["metrics/precision(B)"].item()), 2),
        "false_negative": round(1.0 - float(bestRow["metrics/recall(B)"].item()), 2),
        "best_epoch": int(bestRow["epoch"].item()),
    }


def writeMetrics():
    initDB()
    logger.info("Сбор метрик...")

    if not os.path.exists(MODELS_DIRECTORY):
        logger.error(f"Папка {MODELS_DIRECTORY} не найдена, обучите модели!")
        return

    # сортировка папок модели по номеру в имени, чтобы сохранять метрики в правильном порядке
    sortDirs = sorted(
        os.listdir(MODELS_DIRECTORY), key=lambda x: int(re.sub(r"\D", "", x) or 0)
    )
    for modelName in sortDirs:
        modelDir = os.path.join(MODELS_DIRECTORY, modelName)
        csvPath = os.path.join(modelDir, "train", "results.csv")
        weightsPath = os.path.join(modelDir, "train", "weights", "best.pt")

        if not os.path.exists(csvPath):
            continue

        metrics = getBestMetrics(csvPath)
        modelSize = getSize(weightsPath)

        trainingTime = 0.0
        timeFilePath = os.path.join(modelDir, "time.txt")
        if os.path.exists(timeFilePath):
            with open(timeFilePath, "r") as timeFile:
                trainingTime = float(timeFile.read().strip())


        if metrics:
            saveMetrics(
                modelName=modelName,
                map50=metrics["map50"],
                map50_95=metrics["map50_95"],
                precisionScore=metrics["precision"],
                recallScore=metrics["recall"],
                falsePositive=metrics["false_positive"],
                falseNegative=metrics["false_negative"],
                trainingTime=trainingTime,
                modelSizeMb=modelSize,
                bestEpoch=metrics["best_epoch"],
                inferenceMs=getInference(weightsPath),
            )
            logger.info(
                f"mAP50: {metrics['map50']:.4f}, "
                f"mAP50-95: {metrics['map50_95']:.4f}, "
                f"Precision: {metrics['precision']:.4f}, "
                f"Recall: {metrics['recall']:.4f}, "
                f"FP: {metrics['false_positive']:.2f}, "
                f"FN: {metrics['false_negative']:.2f}, "
                f"Время обучения: {trainingTime:.2f} сек, "
                f"Размер: {modelSize:.2f} MB, "
                f"Лучшая эпоха: {metrics['best_epoch']}, "
                f"Инференс: {getInference(weightsPath):.2f} мс"
            )


if __name__ == "__main__":
    writeMetrics()
