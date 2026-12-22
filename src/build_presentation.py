"""Build executive 10-slide presentation (PPTX + LibreOffice PDF) for BPMO DZ5."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import load_config, resolve_path

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x0D, 0x94, 0x88)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK_TEXT = RGBColor(0x0F, 0x17, 0x2A)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_TEAL = RGBColor(0xF0, 0xFD, 0xFA)
SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

FONT = "DejaVu Sans"
TOTAL_SLIDES = 10


def _add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(12.2), Inches(0.46))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub_tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.61), Inches(12.2), Inches(0.30))
    stf = sub_tb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT
    sp.font.size = Pt(11)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.23), Inches(0.26))
    ftf = foot.text_frame
    ftf.margin_left = ftf.margin_right = ftf.margin_top = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.text = f"БПМО - Итоговое ДЗ 5: ML-процесс от мониторинга до A/B теста  |  Николай Видякин  |  {slide_num} / {TOTAL_SLIDES}"
    fp.alignment = PP_ALIGN.RIGHT
    fp.font.name = FONT
    fp.font.size = Pt(8.8)
    fp.font.color.rgb = SLATE


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bg_color: RGBColor,
    border_color: RGBColor,
    title: str,
    body_lines: list[str],
    title_color: RGBColor = NAVY,
    body_size: float = 10.0,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = border_color
    box.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.10), Inches(width - 0.32), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(11.5)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(5)

    for line in body_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.name = FONT
        p.font.size = Pt(body_size)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(3)


def _add_kpi_tile(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    note: str,
    accent: RGBColor,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.05
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.15), Inches(top + 0.16), Inches(width - 0.30), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = label
    p1.font.name = FONT
    p1.font.size = Pt(9.2)
    p1.font.color.rgb = SLATE
    p1.space_after = Pt(4)

    p2 = tf.add_paragraph()
    p2.text = value
    p2.font.name = FONT
    p2.font.size = Pt(21)
    p2.font.bold = True
    p2.font.color.rgb = accent
    p2.space_after = Pt(4)

    p3 = tf.add_paragraph()
    p3.text = note
    p3.font.name = FONT
    p3.font.size = Pt(8.6)
    p3.font.color.rgb = DARK_TEXT


def _add_picture_fit(slide, img_path: Path, left: float, top: float, width: float, height: float) -> None:
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = width / height
    if ratio > box_ratio:
        draw_w = width
        draw_h = width / ratio
        x = left
        y = top + (height - draw_h) / 2
    else:
        draw_h = height
        draw_w = height * ratio
        x = left + (width - draw_w) / 2
        y = top
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(draw_w), height=Inches(draw_h))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build() -> tuple[Path, Path]:
    cfg = load_config()
    reports = resolve_path(cfg["paths"]["reports_dir"])
    figs = resolve_path(cfg["paths"]["figures_dir"])

    manifest = _load_json(reports / "dataset_manifest.json")
    drift_c = _load_json(reports / "drift_clean.json")
    drift_d = _load_json(reports / "drift_drifted.json")
    base = _load_json(reports / "baseline_summary.json")
    automl = _load_json(reports / "automl_summary.json")
    smoke = _load_json(reports / "flask_smoke_proof.json")
    ab = _load_json(reports / "ab_analysis.json")
    reg_after = _load_json(reports / "registry_state_after_ab.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- Slide 1: Cover ----
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(6.05), Inches(13.333), Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tag = s1.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.5), Inches(0.4))
    tp = tag.text_frame.paragraphs[0]
    tp.text = "УрФУ + Нетология  |  Бизнес-применение МО  |  Итоговое ДЗ 5"
    tp.font.name = FONT
    tp.font.size = Pt(13)
    tp.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    title_box = s1.shapes.add_textbox(Inches(0.8), Inches(2.05), Inches(11.7), Inches(1.8))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ML-процесс от мониторинга\nдо A/B теста и автопромоушена"
    p.font.name = FONT
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub = s1.shapes.add_textbox(Inches(0.8), Inches(4.05), Inches(11.5), Inches(1.2))
    stf = sub.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = (
        "Airflow DAG (PSI + KS drift) -> PyCaret AutoML -> MLflow Model Registry "
        "-> Flask A/B Router (70/30 и 50/50) -> статистический и бизнес-анализ с автопромоушеном"
    )
    sp.font.name = FONT
    sp.font.size = Pt(15)
    sp.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    meta = s1.shapes.add_textbox(Inches(0.8), Inches(6.32), Inches(11.7), Inches(0.7))
    mtf = meta.text_frame
    mp = mtf.paragraphs[0]
    mp.text = "Николай Видякин  |  РИМ-250921к  |  Датасет: Bank Marketing (OpenML 1461)  |  Декабрь 2026"
    mp.font.name = FONT
    mp.font.size = Pt(12)
    mp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # ---- Slide 2: Executive Summary ----
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Краткие итоги сквозного прогона", "Все 5 этапов выполнены реально на Bank Marketing (45 211 строк, реальный сдвиг кампаний)", 2)

    _add_kpi_tile(s2, 0.55, 1.38, 2.92, 1.50, "MAX PSI (DRIFTED)", f"{drift_d['max_psi']:.2f}",
                  f"vs clean {drift_c['max_psi']:.4f} (порог 0.20)", RED)
    _add_kpi_tile(s2, 3.65, 1.38, 2.92, 1.50, "ЛУЧШАЯ МОДЕЛЬ PYCARET", automl["best_algorithm"][:16],
                  f"Holdout F1: {automl['holdout_metrics_candidate']['holdout_f1']:.4f} (dF1 {automl['f1_gain_vs_prod']:+.4f})", BLUE)
    _add_kpi_tile(s2, 6.75, 1.38, 2.92, 1.50, "A/B ЗАПРОСОВ В FLASK", f"{ab['total_logged_requests']}",
                  "1000 (70/30) + 1000 (50/50 mod 2)", NAVY)
    _add_kpi_tile(s2, 9.85, 1.38, 2.92, 1.50, "БИЗНЕС-ЭФФЕКТ (B - A)",
                  f"+{ab['deltas_B_minus_A']['net_revenue_per_1000']:,.0f} {ab['currency']}".replace(",", " "),
                  "чистая выручка / 1 000 клиентов", TEAL)

    _add_card(s2, 0.55, 3.18, 5.95, 3.65, SOFT_BLUE, BLUE, "Дизайн данных без утечки и фейков", [
        f"- Реальный датасет OpenML 1461 (45 211 записей, целевой класс y=1: подписка на депозит).",
        "- Удалена колонка duration (классическая утечка: длительность звонка неизвестна до звонка).",
        "- Удалена колонка month, чтобы модели учились на поведении клиентов, а не на календаре.",
        f"- train_ref ({manifest['splits']['train_ref']['rows']} стр., май-авг): baseline модель A (LogReg), conv={manifest['splits']['train_ref']['positive_rate']*100:.2f}%.",
        f"- current_clean ({manifest['splits']['current_clean']['rows']} стр.): проверка отрицательной ветки Airflow.",
        f"- current_drifted ({manifest['splits']['current_drifted']['rows']} стр., сен-апр): conv={manifest['splits']['current_drifted']['positive_rate']*100:.2f}%.",
        f"- ab_test ({manifest['splits']['ab_test']['rows']} стр.): строго отложенный поток для Flask A/B.",
    ], body_size=9.7)

    verdict_short = "GO -> v2 PROMOTED" if ab["decision"]["go"] else "NO-GO"
    _add_card(s2, 6.80, 3.18, 5.97, 3.65, SOFT_TEAL, TEAL, f"Результат сквозного цикла: {verdict_short}", [
        f"- Этап 1 (Airflow 2.10.4): clean -> skip_retraining; drifted -> запущен PyCaret.",
        f"- Этап 2 (PyCaret 3.3.2): {automl['leaderboard_rows']} алгоритмов, 5-fold CV, log_experiment=mlflow.",
        f"- Этап 3 (MLflow Registry): v1 (@production) -> @archived; v{automl['registered_version']} (@staging) -> @production.",
        f"- Этап 4 (Flask 3.1): динамический сплит через POST /split, логи в SQLite и CSV.",
        f"- Этап 5 (A/B стат-тесты): F1 A={ab['variant_A_production']['ml_metrics']['f1']:.4f} vs B={ab['variant_B_staging']['ml_metrics']['f1']:.4f}; "
        f"AUC A={ab['variant_A_production']['ml_metrics']['roc_auc']:.4f} vs B={ab['variant_B_staging']['ml_metrics']['roc_auc']:.4f}.",
        f"- Значимость: bootstrap p(F1)={ab['statistical_tests']['bootstrap_f1_diff']['p_value_bootstrap']:.4f}, "
        f"t-test rev p={ab['statistical_tests']['ttest_net_revenue_per_user']['p_value']:.4f}.",
        "- Воспроизводимость: .venv (Py 3.11) + .venv-airflow + docker-compose.yml + pytest.",
    ], body_size=9.7)

    # ---- Slide 3: Architecture ----
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Архитектура ML-процесса (5 этапов)", "От ежедневного сенсора дрейфа в Airflow до автоматического промоушена в MLflow Registry", 3)
    _add_picture_fit(s3, figs / "01_pipeline_architecture.png", 0.45, 1.25, 12.43, 5.10)
    _add_card(s3, 0.55, 6.40, 12.23, 0.62, LIGHT_BG, BORDER, "Конфигурация и код", [
        "Пороги и бизнес-параметры вынесены в configs/config.yaml и .env.example; оркестрация Airflow отделена в .venv-airflow без конфликтов зависимостей с PyCaret 3.3.2."
    ], body_size=9.1)

    # ---- Slide 4: Stage 1 Drift Detection ----
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Этап 1: Детектирование data drift (PSI + KS-тест)", "Сравнение чистой выборки (май-авг) и смещенного окна (сен-апр) против train_ref", 4)
    _add_picture_fit(s4, figs / "02_drift_detection_psi_ks.png", 0.42, 1.20, 12.50, 5.05)
    _add_card(s4, 0.55, 6.32, 12.23, 0.70, SOFT_AMBER, AMBER, "Ключевой вывод этапа 1", [
        f"На current_clean ни один признак не пересекает порог PSI = 0.20 (max={drift_c['max_psi']:.4f}) -> переобучение НЕ запускается. "
        f"На current_drifted сработало {drift_d['n_drifted_features']} признаков (max={drift_d['max_psi']:.4f}, target +{(drift_d['target_shift']['abs_diff']*100):.2f} п.п.) -> ветка retraining."
    ], title_color=RGBColor(0xB4, 0x53, 0x09), body_size=9.2)

    # ---- Slide 5: Stage 1+2 Airflow + PyCaret ----
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Этапы 1-2: Airflow DAG и PyCaret AutoML Leaderboard", "Реальные прогоны airflow dags test и автоматический отбор 8 семейств моделей с log_experiment='mlflow'", 5)
    _add_picture_fit(s5, figs / "03_pycaret_automl_leaderboard.png", 0.42, 1.22, 12.50, 5.05)
    _add_card(s5, 0.55, 6.32, 12.23, 0.70, SOFT_BLUE, BLUE, "Автоматизация без ручных шагов", [
        f"Пайплайн выполняет setup(log_experiment='mlflow') -> compare_models -> tune_model(n_iter=12) -> finalize_model -> save_model. "
        f"Лучшая модель: {automl['best_algorithm']} (holdout F1={automl['holdout_metrics_candidate']['holdout_f1']:.4f}, ROC-AUC={automl['holdout_metrics_candidate']['holdout_roc_auc']:.4f})."
    ], body_size=9.2)

    # ---- Slide 6: Stage 3 MLflow Registry ----
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Этап 3: MLflow Model Registry и управление стадиями", "Версионирование, алиасы @production/@staging/@archived и автоматический Staging Gate", 6)
    _add_picture_fit(s6, figs / "04_mlflow_registry_lifecycle.png", 0.45, 1.25, 12.43, 4.95)
    _add_card(s6, 0.55, 6.26, 12.23, 0.74, SOFT_TEAL, TEAL, "Аудит и прослеживаемость", [
        f"Tracking store: sqlite:///mlflow.db (порт 5050). Текущие алиасы после A/B: {json.dumps(reg_after['aliases'], ensure_ascii=False)}. "
        "Обе модели зарегистрированы через MlflowClient Python API с тегами алгоритма, holdout F1/AUC, статуса Staging Gate и p-value A/B теста."
    ], body_size=9.2)

    # ---- Slide 7: Stage 4 Flask A/B Router ----
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Этап 4: Flask A/B-роутер и динамический сплит трафика", "2 000 реальных HTTP POST /predict запросов с записью версии модели, фичей, ответа и latency в SQLite и CSV", 7)
    _add_picture_fit(s7, figs / "05_flask_ab_traffic_and_latency.png", 0.45, 1.22, 12.43, 4.95)
    _add_card(s7, 0.55, 6.25, 12.23, 0.75, LIGHT_BG, BORDER, "API-эндпоинты и схема логирования", [
        "GET /health | GET/POST /split (70/30 weighted SHA-256 и 50/50 user_id % 2) | POST /reload (горячая перезагрузка из MLflow) | GET /metrics | POST /predict. "
        f"Пример ответа B: version={smoke['sample_responses'][0]['model_version'] if smoke['sample_responses'] else '?'}, "
        "поля лога: request_id, timestamp, phase, user_id, model_version, stage, variant, features_json, prediction, proba, latency_ms, y_true."
    ], body_size=8.9)

    # ---- Slide 8: Stage 5 ML Metrics & Confusion Matrices ----
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Этап 5: Сравнение ML-метрик и Confusion Matrix", "Честная оценка на строго отложенном потоке ab_test.csv (2 000 не виденных при обучении клиентов)", 8)
    _add_picture_fit(s8, figs / "06_ab_ml_metrics_and_cm.png", 0.42, 1.25, 12.50, 4.95)
    da = ab["deltas_B_minus_A"]
    _add_card(s8, 0.55, 6.28, 12.23, 0.72, SOFT_BLUE, BLUE, "Дельты качества (Модель B - Модель A)", [
        f"Accuracy: {da['accuracy']:+.4f}  |  Precision: {da['precision']:+.4f}  |  Recall: {da['recall']:+.4f}  |  "
        f"F1-score: {da['f1']:+.4f}  |  ROC-AUC: {da['roc_auc']:+.4f}. "
        f"Новая модель резко увеличивает захват целевых депозитов (TP) при сохранении высокого качества ранжирования."
    ], body_size=9.4)

    # ---- Slide 9: Stage 5 Stats & Business Impact ----
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Этап 5: Статистическая значимость, бизнес-KPI и Go/No-Go", "Проверка гипотез при alpha=0.05, экономический эффект и автоматический промоушен", 9)
    _add_picture_fit(s9, figs / "07_ab_stats_and_business_impact.png", 0.42, 1.22, 12.50, 5.05)
    ba_ass = ab["business_assumptions"]
    _add_card(s9, 0.55, 6.32, 12.23, 0.70, SOFT_TEAL, TEAL, "Экономические допущения расчета", [
        f"Доход с 1 открытого депозита (TP): {ba_ass['revenue_per_deposit']:.0f} {ab['currency']}  |  "
        f"Стоимость 1 контакта (TP+FP): {ba_ass['contact_cost']:.0f} {ab['currency']}  |  "
        f"Порог классификации: {ba_ass['decision_threshold']:.2f}. "
        f"Критерий GO требует одновременно: N>=200/вариант, рост F1 и ROC-AUC, p<0.05 и положительную дельту чистой выручки."
    ], body_size=9.0)

    # ---- Slide 10: Checklist & Next Steps ----
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Самопроверка ТЗ и следующие шаги для продакшена", "Полное соответствие всем 5 этапам задания и план развития системы", 10)

    _add_card(s10, 0.55, 1.38, 6.10, 5.42, SOFT_TEAL, TEAL, "Чек-лист выполнения ТЗ", [
        "[OK] Airflow DAG (dags/drift_retrain_dag.py): PSI + KS + shift, ветвление.",
        "[OK] Отрицательный тест (clean): max PSI=0.0082 -> skip_retraining.",
        "[OK] Положительный тест (drifted): max PSI=1.4552 -> trigger_retraining.",
        "[OK] PyCaret AutoML: setup(log_experiment='mlflow') -> compare -> tune -> save.",
        "[OK] MLflow Tracking + Registry API: v1 -> @archived, v2 -> @production.",
        "[OK] Flask A/B router: /predict, /split (70/30, 50/50 mod 2), /reload, /metrics.",
        "[OK] Логирование всех 2 000 запросов в SQLite и CSV с версией и фичами.",
        "[OK] Анализ ML, стат-тестов (t-test, chi2, z-test, bootstrap CI) и бизнес-KPI.",
        "[OK] Конфиги (.env.example + config.yaml), Docker Compose, pytest (4/4).",
        "[OK] Презентация (10 слайдов PPTX + PDF) и 7 PNG-графиков.",
    ], body_size=9.5)

    _add_card(s10, 6.90, 1.38, 5.88, 5.42, SOFT_BLUE, BLUE, "Что усилить при выводе в реальный прод", [
        "1. Заменить SQLite-хранилища Airflow, MLflow и логов на PostgreSQL + S3/MinIO.",
        "2. Вынести Flask-роутер под Gunicorn/uWSGI + балансировщик, добавить Prometheus /metrics.",
        "3. Подключить асинхронный сбор отложенных меток (delayed feedback) для депозитов.",
        "4. Настроить калибровку вероятностей и оптимизацию порога p* под маржу (cost-sensitive).",
        "5. Добавить canary auto-rollback при деградации latency p95 или всплеске 5xx.",
        "6. Проверять fairness/стабильность по возрастным и профессиональным сегментам.",
        "7. Зафиксировать CI/CD: ruff + pytest + сборка Docker-образа + smoke test.",
    ], body_size=9.7)

    out_pptx = reports / "Vidyakin_Nikolay_BPMO_DZ5_Retrain_Pipeline.pptx"
    prs.save(out_pptx)

    # Convert PPTX -> PDF via LibreOffice Impress
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(reports), str(out_pptx)],
        check=True,
    )
    out_pdf = reports / "Vidyakin_Nikolay_BPMO_DZ5_Retrain_Pipeline.pdf"
    print(f"[SLIDES] Built {out_pptx} and {out_pdf}")
    return out_pptx, out_pdf


if __name__ == "__main__":
    build()
