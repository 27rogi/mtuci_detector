import sqlite3
from config import DATABASE_FILE
from utils.logger import setupLogger

logger = setupLogger()

def initDB():
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS models_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT UNIQUE,
            map50 REAL,
            map50_95 REAL,
            precision_score REAL,
            recall_score REAL,
            false_positive REAL,
            false_negative REAL,
            training_time_sec REAL,
            model_size_mb REAL,
            best_epoch INTEGER,
            inference_ms REAL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inference_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            image_name TEXT,
            people_count INTEGER,
            helmets_count INTEGER,
            people_with_helmet_count INTEGER,
            violations_count INTEGER,
            processing_time_ms REAL,
            model_used TEXT
        )
    """)

    connection.commit()
    connection.close()
    logger.info("[bold green]Инициализирована база данных SQLite[/bold green]")


def saveMetrics(
    modelName,
    map50,
    map50_95,
    precisionScore,
    recallScore,
    falsePositive,
    falseNegative,
    trainingTime,
    modelSizeMb,
    bestEpoch,
    inferenceMs,
):
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT OR REPLACE INTO models_metrics 
        (model_name, map50, map50_95, precision_score, recall_score, false_positive, false_negative, training_time_sec, model_size_mb, best_epoch, inference_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            modelName,
            map50,
            map50_95,
            precisionScore,
            recallScore,
            falsePositive,
            falseNegative,
            trainingTime,
            modelSizeMb,
            bestEpoch,
            inferenceMs,
        ),
    )
    connection.commit()
    connection.close()
    logger.info(f"[green]Метрики для [bold yellow]{modelName}[/bold yellow] сохранены в БД[/green]")


def saveInference(
    imageName, helmetsCount, peopleCount, peopleWithHelmetCount, violationsCount, processingTimeMs, modelUsed
):
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO inference_history 
        (image_name, helmets_count, people_count, people_with_helmet_count, violations_count, processing_time_ms, model_used)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        (imageName, helmetsCount, peopleCount, peopleWithHelmetCount, violationsCount, processingTimeMs, modelUsed),
    )
    connection.commit()
    connection.close()

def getInferenceHistory(limit=40):
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()
    cursor.execute(
        """
        SELECT timestamp, image_name, helmets_count, people_count, people_with_helmet_count, violations_count, processing_time_ms, model_used
        FROM inference_history
        ORDER BY id DESC
        LIMIT ?
    """,
        (limit,),
    )
    rows = cursor.fetchall()
    connection.close()
    return rows

def getAllMetrics():
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM models_metrics")
    rows = cursor.fetchall()
    connection.close()
    return rows
