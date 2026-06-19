import os
import time
import sqlite3
import gradio as gr
import pandas as pd
from ultralytics import YOLO
from config import DATABASE_FILE, MODELS_DIRECTORY
from utils.db import getInferenceHistory, saveInference
from utils.logger import setupLogger

logger = setupLogger()

def getBestModel():
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()
    cursor.execute(
        "SELECT model_name, map50 FROM models_metrics ORDER BY map50 DESC LIMIT 1"
    )
    result = cursor.fetchone()
    connection.close()

    if result:
        return str(result[0]), float(result[1])

    logger.error("Не найдено ни одной модели в БД для загрузки")
    exit(1)


def loadBestModel():
    modelName, modelMap50 = getBestModel()

    weightsPath = f"{MODELS_DIRECTORY}/{modelName}/train/weights/best.pt"
    if not os.path.exists(weightsPath):
        logger.error(f"Файл весов не найден: {weightsPath}")
        exit(1)

    logger.info(
        f"Загрузка лучшей модели [bold green]{modelName}[/bold green] (макс. mAP50: {modelMap50:.2f})"
    )
    return YOLO(weightsPath), modelName, modelMap50

# проверяем пересечение bounding box шлема внутри bounding box человека
# порог в 0.3
def checkBoxCollision(personBox, helmetBox, threshold=0.3):
    px1, py1, px2, py2 = personBox
    hx1, hy1, hx2, hy2 = helmetBox
    interX1 = max(px1, hx1)
    interY1 = max(py1, hy1)
    interX2 = min(px2, hx2)
    interY2 = min(py2, hy2)

    if interX2 <= interX1 or interY2 <= interY1:
        return False

    intersectionArea = (interX2 - interX1) * (interY2 - interY1)
    helmetArea = (hx2 - hx1) * (hy2 - hy1)

    if helmetArea == 0:
        return False

    overlapRatio = intersectionArea / helmetArea

    return overlapRatio >= threshold

def getHistoryTable():
    rows = getInferenceHistory()
    df = pd.DataFrame(
        rows,
        columns=[
            "Время",
            "Изображение",
            "Каски",
            "Люди",
            "С касками",
            "Без каски",
            "Время (мс)",
            "Модель",
        ],
    )
    styled = df.style.apply(
        lambda x: [
            "background-color: rgba(217, 2, 2, 0.15)" if x["Без каски"] > 0 else "" # красим строки с нарушениями в красный цвет
            for _ in x
        ],
        axis=1,
    ).format(
        formatter="{:.2f}",
        subset=["Время (мс)"],  # убираем лишние цифры после запятой
    )
    styled = styled.set_properties(font_size="12px")

    return styled

def processImage(inputImage):
    if inputImage is None:
        return None, "Изображение не загружено"

    inferenceStartTime = time.time()

    # мб тупо проверим количество helmets и person, если helmets меньше чем людей то начинаем считать сколько не хватает
    # 0 = helmet, 6 = Person
    results = model.predict(
        source=inputImage, conf=0.25, verbose=False, classes=[0, 6])

    if not results or len(results) == 0:
        return inputImage, "Ошибка обработки изображения моделью", None

    resultObject = results[0]
    processedImage = resultObject.plot()
    classNameMapping = resultObject.names

    detectedHelmets = 0
    totalConfidence = 0.0
    totalDetections = 0

    # списки (координаты, уверенность)...
    persons = [] 
    helmets = [] 

    # собираем все person и helmet
    if resultObject.boxes is not None:
        for box in resultObject.boxes:
            classId = int(box.cls[0])
            confidence = float(box.conf[0])
            className = str(classNameMapping[classId]).lower() # а то в датасете Persons и helmet разные
            
            # bbox [x1, y1, x2, y2]
            boxCoords = box.xyxy[0].cpu().numpy().tolist()

            totalConfidence += confidence
            totalDetections += 1

            if className == "helmet":
                detectedHelmets += 1
                helmets.append((boxCoords, confidence))
            elif className == "person":
                persons.append((boxCoords, confidence))

    personsWithHelmet = set()
    for person_idx, (personBox, _) in enumerate(persons):
        hasHelmet = False
        for helmetBox, _ in helmets:
            if checkBoxCollision(personBox, helmetBox, threshold=0.3):
                hasHelmet = True
                break
        
        if hasHelmet:
            personsWithHelmet.add(person_idx)
            
    totalPersons = len(persons)
    violationCount = totalPersons - len(personsWithHelmet)

    logger.info(f"Найдено людей: {totalPersons}, из них с касками: {len(personsWithHelmet)}, без касок: {violationCount}")

    processingTimeMs = (time.time() - inferenceStartTime) * 1000
    averageConfidence = (
        (totalConfidence / totalDetections * 100) if totalDetections > 0 else 0.0
    )

    saveInference(
        imageName=f"image_{int(time.time())}.jpg",
        helmetsCount=detectedHelmets,
        peopleCount=totalPersons,
        peopleWithHelmetCount=len(personsWithHelmet),
        violationsCount=violationCount,
        processingTimeMs=processingTimeMs,
        modelUsed=modelName,
    )

    if violationCount > 0:
        violationStatus = "Обнаружены люди без каски! 🚨"
    else:
        violationStatus = "Нарушений не обнаружено"

    statisticsText = f"""
    **Статус:** {violationStatus}

    **Статистика:**
    * Обнаружено касок: **{detectedHelmets}**
    * Обнаружено касок на людях: **{len(personsWithHelmet)}**
    * Обнаружено людей без касок: **{violationCount}**

    Уверенность (avg.): **{averageConfidence:.1f}%**  
    Время обработки: **{processingTimeMs:.1f} мс**
    """

    return processedImage, statisticsText, getHistoryTable()

model, modelName, modelMap50 = loadBestModel()

logger.info("Запуск Gradio по адресу [bold green]http://127.0.0.1:7860[/bold green]")

with gr.Blocks(
    title="Контроль касок / Рыженков И. Ю. УБВТ2304"
) as gradio:
    gr.Markdown("# Система контроля наличия каски на строительной площадке")
    gr.Markdown(f"Модель **{modelName}** (**mAP50**: {modelMap50:.2f})")

    with gr.Row():
        with gr.Column():
            inputImageComponent = gr.Image(type="numpy", label="Изображение")
            submitButton = gr.Button("Проверить фото", variant="primary")
        with gr.Column():
            outputImageComponent = gr.Image(type="numpy", label="Результат")
            statisticsOutput = gr.Markdown()
    with gr.Row():
        with gr.Column():
            gr.Markdown("## История анализа изображений")
            historyTable = gr.Dataframe(
                value=getHistoryTable(),
                interactive=False,
                wrap=True,
                column_widths=[
                    "130px",
                    "150px",
                    "110px",
                    "90px",
                    "120px",
                    "110px",
                    "110px",
                    "120px",
                ],
            )

    submitButton.click(
        fn=processImage,
        inputs=inputImageComponent,
        outputs=[outputImageComponent, statisticsOutput, historyTable],
    )

app, _, _ = gradio.launch(
    pwa=True, theme=gr.Theme.from_hub("CultriX/gradio-theme"), server_port=7860
)

