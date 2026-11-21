"""REPORT.pdf из проверенных результатов; запуск: uv run --with reportlab python scripts/build_report.py."""

import json
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from assistant.infra.submission import MODES, verify_run

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPOSITORY = "https://github.com/Mihail-mm/llm-project"


def read(name):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def build() -> None:
    errors = verify_run(ROOT, ARTIFACTS)
    if errors:
        raise SystemExit("Отчёт не построен: " + "; ".join(errors))
    manifest = read("run_manifest.json")
    validation = read("validation.json")
    if validation.get("source_fingerprint") != manifest["source_fingerprint"]:
        raise SystemExit("Протокол тестов относится к другим исходникам")
    reports = {mode: read(f"eval_{mode}.json") for mode in MODES}
    extraction, index = read("eval_extraction.json"), read("index_stats.json")
    candidates = [
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    ]
    regular, bold = next((pair for pair in candidates if all(path.exists() for path in pair)), (None, None))
    if regular is None:
        raise SystemExit("Нужен Arial или DejaVu Sans с кириллицей")
    pdfmetrics.registerFont(TTFont("Body", str(regular)))
    pdfmetrics.registerFont(TTFont("BodyBold", str(bold)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="Body", boldItalic="BodyBold")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TextRu", fontName="Body", fontSize=10, leading=14, spaceAfter=7))
    styles.add(ParagraphStyle("SmallRu", parent=styles["TextRu"], fontSize=8, leading=11, spaceAfter=4))
    styles.add(ParagraphStyle("TitleRu", fontName="BodyBold", fontSize=23, leading=28,
                              textColor=colors.HexColor("#153855"), spaceAfter=15))
    styles.add(ParagraphStyle("HeadingRu", fontName="BodyBold", fontSize=14, leading=18,
                              textColor=colors.HexColor("#153855"), spaceBefore=8, spaceAfter=9))
    story = []

    def paragraph(text, style="TextRu"):
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), styles[style])

    def text(value, style="TextRu"):
        story.append(paragraph(value, style))

    def heading(number, title):
        text(f"{number}. {title}", "HeadingRu")

    def table(rows, widths):
        data = [[paragraph(cell, "SmallRu") for cell in row] for row in rows]
        grid = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eff5")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#9db3c5")),
        ]))
        story.extend([grid, Spacer(1, 10)])

    text("Ассистент сервисной службы\nGraph RAG и инструменты ERP", "TitleRu")
    story.append(Paragraph(f'<link href="{REPOSITORY}" color="#195781">{REPOSITORY}</link>', styles["TextRu"]))
    text("Команда: Манжелевский Михаил, Ягодин Захар, Субботин Виктор.")
    text(f"Фактический прогон: {manifest['run_id']}. Завершён: {manifest['finished_at']}.", "SmallRu")
    text(f"Исходная revision эксперимента: {manifest['source_revision']}. "
         "Комплект сдачи отмечается тегом v1.0.", "SmallRu")
    heading(1, "Задача")
    text("Диспетчеру сервисной службы нужно перейти от ошибки оборудования к узлу, актуальной детали, "
         "её цене и наличию. Документы описывают комплектацию и замены, а ERP хранит изменяемые данные. "
         "Поиск одного похожего фрагмента может назвать исходную деталь и пропустить последующие замены. "
         "Пример: вопрос об E-17 на AR-210 требует связать ошибку с узлом, пройти цепочку замен и лишь "
         "затем запросить ERP. Реальные ответы режимов сравниваются в разделе 4.")
    heading(2, "Решение и принятые решения")
    text("Извлечение возвращает сущности и направленные связи по JSON-схеме; коды и названия сверяются "
         "с исходным документом и словарём. Это ограничивает выдуманные факты, но может снижать полноту. "
         "Граф объединяет повторяющиеся сущности и хранит источники, конфликты и частоты отказов. "
         "Сообщества выделяются по графу, их сводки строятся на подтверждённых фактах.")
    text("Примеры в промпте охватывают комплектацию, узлы, ошибки, регламенты, фактические отказы "
         "и замены. Модель должна возвращать код модели отдельно от названия линейки. "
         "Линейки и поставщики дополнительно проверяются на явное упоминание в документе, "
         "с учётом падежных форм. Одного присутствия имени в словаре недостаточно.")
    text("Local-поиск выбирает пути между опорными сущностями и продолжает направленные REPLACED_BY "
         "до актуальной детали. Global использует map/reduce по сводкам. Агент отдельно вызывает "
         "поиск и ERP, проверяет аргументы, ограничивает шаги и повторяет недоступные ERP-запросы. "
         "Параметры заказа должны происходить из видимого запроса пользователя; скрытые URL не являются разрешением.")
    text("Для количественных ответов введена детерминированная проверка: русские числительные "
         "нормализуются целиком, Markdown разбирается библиотекой, цены и остатки связываются с деталями "
         "и складами. Это дешевле дополнительного LLM-судьи и делает отказы воспроизводимыми; покрытие "
         "естественных формулировок остаётся ограничением.")
    story.append(PageBreak())
    heading(3, "Результаты")
    text("Все значения ниже взяты из опубликованных eval_*.json одного прогона. "
         "FakeLLM используется только в тестах; эти оценки получены через реальную Ollama.")
    text("Модель генерации: qwen3:4b-instruct-2507-q4_K_M; эмбеддинги: bge-m3. "
         f"Ollama {manifest['runtime']['ollama_version']}; temperature=0, seed=7. "
         "Точные digest моделей, версии зависимостей и хеши входных данных приведены в run_manifest.json.")
    metric_rows = [["Режим", "Верно", "Recall\nисточников", "Выдуманные\nфакты",
                    "Вызовы /\nвопрос", "Токены /\nвопрос"]]
    for mode, report in reports.items():
        s = report["summary"]
        metric_rows.append([mode, s["accuracy"], s["source_recall"], s["fabricated_rate"],
                            s["llm_calls_per_question"], s["tokens_per_question"]])
    table(metric_rows, [65, 55, 87, 87, 83, 94])
    kinds = list(reports["baseline"]["summary"]["by_type"])
    by_type = [["Режим", *kinds]]
    for mode, report in reports.items():
        by_type.append([mode, *(report["summary"]["by_type"][kind]["accuracy"] for kind in kinds)])
    table(by_type, [65, *([446 / len(kinds)] * len(kinds))])
    text("Доля верных ответов считается по правилам docs/evaluation.md: ключевые факты, "
         "источники, ожидаемые вызовы и подтверждение заказа. Остальные режимы не имеют ERP-инструментов, "
         "поэтому их ошибки на tool-вопросах ожидаемы. Метрика fabricated_rate не является независимой "
         "экспертной оценкой всех семантических ошибок.")
    table([["Извлечение", "Precision", "Recall", "Найдено", "Обязательных"]] + [
        [label, extraction[key]["precision"], extraction[key]["recall"],
         extraction[key]["found"], extraction[key]["gold"]]
        for key, label in (("entities", "Сущности"), ("relations", "Связи"))
    ], [120, 95, 95, 95, 106])
    text(f"Оценка извлечения: {extraction['documents']} документов; отброшено проверками: {extraction['dropped']}.")
    story.append(PageBreak())
    text("Индекс, стоимость и воспроизводимость", "HeadingRu")
    table([["Показатель", "Значение"], *[
        [label, index[key]] for key, label in (
            ("chunks", "Чанки"), ("nodes", "Узлы"), ("edges", "Связи"), ("communities", "Сообщества"),
            ("chunks_without_entities", "Чанки без сущностей"), ("chunks_without_relations", "Чанки без связей"),
            ("dropped", "Отброшено извлечением"), ("conflicts", "Конфликты объединения"),
        )], ["Вызовы LLM индексации", index["llm"]["calls"]],
        ["Токены индексации", index["llm"]["prompt_tokens"] + index["llm"]["completion_tokens"]]], [310, 201])
    seed = manifest.get("cache_seed")
    if seed:
        text(f"В начале запуска перенесено {len(seed['artifacts'])} ответов генерации из "
             f"прогона {seed['source_run_id']}. Версия Ollama и digest моделей проверены. "
             "Кеш применяется только к идентичным запросам; граф и все оценки пересчитаны "
             "на указанных исходниках, эмбеддинги получены заново. Происхождение и хеши "
             "перенесённых ответов сохранены в manifest.")
    else:
        text("Кеш в начале запуска пуст.")
    text("Стоимость выражена числом вызовов и токенов. Повторные запросы могут обслуживаться из кеша и учитываются "
         "как обычные вызовы для сравнения режимов. Эти счётчики относятся к генерации; "
         "стоимость эмбеддингов отдельно не измерялась. Денежная стоимость локальной модели не рассчитывалась.")
    text("Показатели пустых извлечений и детализация extraction_by_chunk позволяют отличить "
         "редкий граф от ошибок поиска. Одна только низкая полнота не доказывает ошибку промпта: "
         "нужно разделять пропуски модели, отбрасывание проверками, объединение и выбор контекста. "
         "Пустой эталон для планового регламента SP-115 предусмотрен заданием.")
    text(f"Локальная валидация: {validation['tests']['passed']} тестов; Ruff: {validation['ruff']['status']}; "
         f"проверка lock-файла: {validation['lock']['status']}. "
         "Это функциональные проверки, а не замена приведённой выше оценки модели.")
    text("Проверка актуальности: python -m assistant.infra.submission --check. "
         "Изменение кода, зависимостей, корпуса, графа, оценок или кеша обнаруживается по SHA-256. "
         "После изменения исполняемого кода необходим новый полный прогон.")
    story.append(PageBreak())
    heading(4, "Где граф помогает и где уступает")
    baseline = {row["id"]: row for row in reports["baseline"]["rows"]}
    selected = []
    for advantage in (True, False):
        options = [(mode, row, baseline[row["id"]]) for mode in ("local", "global") for row in reports[mode]["rows"]
                   if row["type"] != "tool" and row["correct"] == advantage
                   and baseline[row["id"]]["correct"] != advantage]
        reason = ("В этом примере граф даёт верный ответ, а baseline ошибается." if advantage
                  else "В этом примере baseline даёт верный ответ, а режим графа ошибается.")
        if not options and not advantage:
            options = [(mode, row, baseline[row["id"]]) for mode in ("global", "local")
                       for row in reports[mode]["rows"] if row["type"] != "tool"
                       and row["correct"] and baseline[row["id"]]["correct"]
                       and row["llm_calls"] > baseline[row["id"]]["llm_calls"]]
            reason = "Оба ответа верны, но режим графа требует больше вызовов модели: здесь он уступает по стоимости."
        if not options:
            options = [("local", row, baseline[row["id"]]) for row in reports["local"]["rows"]
                       if row["type"] != "tool" and row["id"] not in {item[1]["id"] for item in selected}]
            reason = ("Пример с требуемым направлением различия не найден; "
                      "ниже приведён фактический результат другого вопроса.")
        selected.append((*options[0], reason))
    for mode, row, flat, reason in selected:
        text(f"{row['id']} ({row['type']}): {row['question']}", "HeadingRu")
        text(reason, "SmallRu")
        text(f"baseline: верно={flat['correct']}, Recall источников={flat['source_recall']}. "
             f"Вызовы={flat['llm_calls']}, токены={flat['tokens']}. "
             f"Ответ: {flat['answer'][:850]}", "SmallRu")
        text(f"{mode}: верно={row['correct']}, Recall источников={row['source_recall']}. "
             f"Вызовы={row['llm_calls']}, токены={row['tokens']}. "
             f"Ответ: {row['answer'][:850]}", "SmallRu")
        text(f"Источники {mode}: {', '.join(row['sources']) or 'нет'}. "
             "Сравнение относится к этому вопросу и данной модели; полные ответы сохранены в rows.", "SmallRu")
    story.append(PageBreak())
    heading(5, "Наблюдавшиеся ошибки")
    gold = json.loads((ROOT / "data/gold_dev.json").read_text(encoding="utf-8"))
    empty_gold = [doc_id for doc_id, expected in gold.items() if expected["relations"]
                  and not sum(row["relations"] for row in index["extraction_by_chunk"]
                              if row["doc_id"] == doc_id)]
    extraction_errors = int(bool(empty_gold))
    if empty_gold:
        doc_id = empty_gold[0]
        expected = gold[doc_id]["relations"]
        dropped = sum(row["dropped"] for row in index["extraction_by_chunk"] if row["doc_id"] == doc_id)
        text(f"Ошибка 1: извлечение и проверка связей, {doc_id}", "HeadingRu")
        text(f"Эталон требует {len(expected)} связей, но после извлечения и проверок не сохранено ни одной. "
             f"Число отброшенных элементов: {dropped}. Пример пропущенной связи: "
             + " / ".join(expected[0]) + ".", "SmallRu")
        text("Такой документ не добавляет нужный путь в граф. Это наблюдаемый сбой этапа извлечения; "
             "одни счётчики не позволяют разделить пропуск модели и отбрасывание конкретной связи. "
             "Проверка воспроизводится по data/gold_dev.json и extraction_by_chunk в index_stats.json.", "SmallRu")
    failures = [(mode, row) for mode in ("agent", "local", "global", "baseline") for row in reports[mode]["rows"]
                if not row["correct"] and (mode == "agent" or row["type"] != "tool")]
    chosen, ids = [], set()
    for item in failures:
        if item[1]["id"] not in ids:
            chosen.append(item)
            ids.add(item[1]["id"])
        if len(chosen) == 3 - extraction_errors:
            break
    for number, (mode, row) in enumerate(chosen, 1 + extraction_errors):
        text(f"Ошибка {number}: {mode}, {row['id']}", "HeadingRu")
        text(row["question"])
        rejected = [step for step in row["steps"] if step.get("error")]
        stage = "вызов/проверка инструмента" if rejected else "формирование итогового ответа"
        text(f"Этап фиксации: {stage}. Верно=False; refused={row['refused']}; "
             f"Recall источников={row['source_recall']}; fabricated={row['fabricated'] or 'нет'}. "
             "Это наблюдение результата; точную первопричину без отдельного трассирования не утверждаем.", "SmallRu")
        text("Ответ: " + row["answer"][:650], "SmallRu")
        if rejected:
            text("Ошибка инструмента: " + str(rejected[0]["error"]), "SmallRu")
    if len(chosen) + extraction_errors < 3:
        text(f"В этом прогоне разобрано только {len(chosen) + extraction_errors} различных ошибок; "
             "дополнительные не выдумывались.")
    story.append(PageBreak())
    heading(6, "Границы системы")
    text("Создание заказа допускается только после явного подтверждения: при confirm=False "
         "агент возвращает needs_confirmation и pending_action. Количество, модель и склад "
         "сверяются с запросом, неизвестная деталь требует поиска. Повторный вызов кешируется "
         "в рамках диалога. Ошибки ERP, отсутствие данных и нулевой остаток различаются. "
         "Учебная ERP хранит данные в памяти; боевое оформление и интеграция "
         "с реальной учётной системой не реализованы.")
    heading(7, "Следующий шаг")
    text("Проверяемая гипотеза: при отсутствии достаточного пути в local-поиске дополнить контекст "
         "фрагментами плоского поиска, сохранив проверку фактов. Сравнить local и гибрид на тех же "
         "вопросах и новой отложенной выборке: accuracy по типам, source_recall, fabricated_rate, "
         "вызовы и токены. Улучшение принимается при росте accuracy без роста fabricated_rate; "
         "увеличение стоимости показывается отдельно.")
    heading(8, "Вклад участников и ответственность")
    text("Состав команды подтверждён пользователем. Следующее распределение ответственности "
         "за финальную сдачу согласовано 21.11.2026; оно не подтверждает личное авторство "
         "исторических коммитов или завершение всех действий каждым участником.", "SmallRu")
    table([["Участник", "Ответственность"],
           ["Манжелевский Михаил", "Агент, ERP, интеграция; задача и границы системы в отчёте."],
           ["Ягодин Захар", "Извлечение, граф, сообщества, поиск; решение и сравнение режимов."],
           ["Субботин Виктор", "Тесты, оценка, согласованность артефактов; результаты, ошибки и следующий шаг."]],
          [170, 341])
    heading(9, "Использование ИИ-инструментов")
    text("Codex использовался по заданиям пользователя для реализации, исправлений, тестов, "
         "автоматизации экспериментов и подготовки этого отчёта. Независимые субагенты применялись "
         "для read-only ревью; их замечания проверялись воспроизведениями. Результаты таблиц "
         "получены исполняемыми прогонами на указанной Qwen, а не сгенерированы авторами отчёта. "
         "Участникам остаётся самостоятельно проверить материалы и подготовиться к защите.")

    def footer(canvas, doc):
        canvas.setFont("Body", 7)
        canvas.setFillColor(colors.HexColor("#587085"))
        canvas.drawString(42, 24, "ПолярТех | воспроизводимый эксперимент | " + manifest["run_id"])
        canvas.drawRightString(A4[0] - 42, 24, str(doc.page))

    doc = SimpleDocTemplate(str(ROOT / "REPORT.pdf"), pagesize=A4, rightMargin=42, leftMargin=42,
                            topMargin=36, bottomMargin=40, title="Graph RAG и ERP: отчёт о проекте",
                            author="Манжелевский Михаил; Ягодин Захар; Субботин Виктор")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build()
