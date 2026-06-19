import logging
import os
from fpdf import FPDF, XPos, YPos
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')
from config import REPORTS_DIRECTORY
from utils.db import getAllMetrics
from utils.logger import setupLogger

logger = setupLogger()
logging.getLogger("fontTools").setLevel(logging.WARNING)

class Report(FPDF):
    def header(self):
        self.set_font_size(12)
        self.set_text_color(160, 160, 160)
        self.cell(0, 8, "Рыженков И. Ю. УБВТ2304", align="R")
        self.cell(0, 16, "Контроль наличия каски на строительной площадке", align="R")
        self.ln(3)
        self.set_draw_color(220, 220, 220)
        self.ln(4)

    def footer(self):
        self.set_y(-13)
        self.set_font_size(8)
        self.set_text_color(160, 160, 160)

    def sectionTitle(self, text):
        sectionY = self.get_y()
        self.set_fill_color(0, 140, 127)
        self.rect(8, sectionY, 1, 6, "F")
        self.set_x(10)
        self.set_font_size(13)
        self.set_text_color(0, 140, 127)
        self.cell(0, 7, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(4)

def checkDir():
    if not os.path.exists(REPORTS_DIRECTORY):
        os.makedirs(REPORTS_DIRECTORY)

def makeExcel():
    checkDir()
    excelPath = os.path.join(REPORTS_DIRECTORY, "metrics.xlsx")

    rows = getAllMetrics()
    if not rows:
        logger.warning("Нет данных в БД для генерации отчета")
        return

    columns = [
        "ID",
        "Модель",
        "mAP50",
        "mAP50-95",
        "Precision",
        "Recall",
        "Ложные срабатывания",
        "Пропуски",
        "Время (сек)",
        "Размер (МБ)",
        "Лучшая эпоха",
        "Инференс (мс)",
    ]
    dataFrame = pd.DataFrame(rows, columns=columns)
    dataFrame.to_excel(excelPath, index=False, sheet_name="Сравнение моделей")
    logger.info(f"Excel отчет успешно сохранен: {excelPath}")


def makeCharts():
    rows = getAllMetrics()
    models = [row[1] for row in rows]
    map50Values = [row[2] for row in rows]
    timeValues = [row[6] for row in rows]
    inferenceMs = [row[7] for row in rows]
    precisionValues = [row[4] for row in rows]
    recallValues = [row[5] for row in rows]

    chart1 = os.path.join(REPORTS_DIRECTORY, "map50.png")
    plt.figure(figsize=(4, 3))
    plt.bar(models, map50Values, color="#4A90D9")
    plt.title("mAP50 по архитектурам")
    plt.ylabel("mAP50")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(chart1, dpi=150)
    plt.close()
    logger.info(f"График [bold green]mAP50[/bold green] сохранен: {chart1}")

    chart2 = os.path.join(REPORTS_DIRECTORY, "time.png")
    plt.figure(figsize=(4, 3))
    plt.bar(models, timeValues, color="#5BAD6F")
    plt.title("Время обучения по архитектурам")
    plt.ylabel("Секунды")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(chart2, dpi=150)
    plt.close()
    logger.info(f"График [bold green]времени обучения[/bold green] сохранен: {chart2}")

    chart3 = os.path.join(REPORTS_DIRECTORY, "inference.png")
    plt.figure(figsize=(4, 3))
    plt.bar(models, inferenceMs, color="#E8A838")
    plt.title("Скорость инференса по архитектурам")
    plt.ylabel("мс / изображение")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(chart3, dpi=150)
    plt.close()
    logger.info(
        f"График [bold green]скорости инференса[/bold green] сохранен: {chart3}"
    )

    chart4 = os.path.join(REPORTS_DIRECTORY, "recall.png")
    plt.figure(figsize=(4, 3))
    plt.bar(models, recallValues, color="#E85B38")
    plt.title("Recall по архитектурам")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(chart4, dpi=150)
    plt.close()
    logger.info(
        f"График [bold green]recall[/bold green] сохранен: {chart4}"
    )

    chart5 = os.path.join(REPORTS_DIRECTORY, "precision.png")
    plt.figure(figsize=(4, 3))
    plt.bar(models, precisionValues, color="#11B951")
    plt.title("Precision по архитектурам")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(chart5, dpi=150)
    plt.close()
    logger.info(
        f"График [bold green]precision[/bold green] сохранен: {chart5}"
    )

    return chart1, chart2, chart3, chart4, chart5

def makePdf():
    checkDir()
    pdfPath = os.path.join(REPORTS_DIRECTORY, "report.pdf")

    rows = getAllMetrics()
    if not rows:
        logger.warning("Нет данных в БД для генерации отчета")
        return

    chartPaths = makeCharts()

    pdf = Report()
    pdf.add_font("Arial", style="", fname="C:\\Windows\\Fonts\\arial.ttf")
    pdf.set_font("Arial")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Заголовок
    pdf.set_font_size(18)
    pdf.set_text_color(26, 26, 46)
    pdf.cell(0, 10, "Отчёт по практике", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font_size(11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(
        0,
        7,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(8)

    pdf.sectionTitle("Сравнение метрик моделей")
    colWidths = [20, 18, 21, 21, 18, 12, 12, 20, 16, 18, 20] # размры колонок таблицы 
    headers = [
        "Модель",
        "mAP50",
        "mAP50-95",
        "Precision",
        "Recall",
        "FP",
        "FN",
        "Время (с)",
        "Размер",
        "Эпоха",
        "Инференс",
    ]

    pdf.set_font_size(9)
    pdf.set_fill_color(26, 26, 46)
    pdf.set_text_color(255, 255, 255)
    for i, header in enumerate(headers):
        pdf.cell(colWidths[i], 8, header, align="C", fill=True)
    pdf.ln()

    pdf.set_font_size(8)
    for rowIdx, row in enumerate(rows):
        pdf.set_fill_color(244, 247, 251) if rowIdx % 2 == 0 else pdf.set_fill_color(
            255, 255, 255
        )
        pdf.set_text_color(44, 44, 44)

        cells = [
            row[1],
            f"{row[2]:.3f}",
            f"{row[3]:.3f}",
            f"{row[4]:.3f}",
            f"{row[5]:.3f}",
            f"{row[6]:.2f}",
            f"{row[7]:.2f}",
            f"{row[8]:.1f}",
            f"{row[9]:.1f}",
            f"{row[10]:.1f}",
            str(row[11]),
        ]
        aligns = ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C", "C"]

        for i, cell in enumerate(cells):
            pdf.cell(colWidths[i], 7, cell, align=aligns[i], fill=True)
        pdf.ln()

    pdf.set_draw_color(200, 200, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(10)

    pdf.sectionTitle("Графики сравнения")

    oldY = pdf.get_y()
    pdf.image(chartPaths[0], x=20, y=pdf.get_y(), h=60)
    pdf.ln(28)
    pdf.image(chartPaths[1], x=100, y=oldY, h=60)
    pdf.ln(28)
    oldY = pdf.get_y()
    pdf.image(chartPaths[2], x=20, y=pdf.get_y(), h=60)
    pdf.ln(28)
    pdf.image(chartPaths[3], x=100, y=oldY, h=60)
    pdf.ln(28)
    pdf.image(chartPaths[4], x=60, y=pdf.get_y(), h=60)

    pdf.output(pdfPath)
    logger.info(f"PDF отчет сохранен: {pdfPath}")

if __name__ == "__main__":
    makeExcel()
    makePdf()
