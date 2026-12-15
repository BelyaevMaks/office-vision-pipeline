# Конфигурация Office Vision

Все параметры конфигурации разделены на три уровня:

1. **`.env`** — секреты и окружение (TG-токены, таймзона)
2. **`src/config.py`** — основные параметры пайплайна
3. **`data/door_config.json`** — геометрия двери (калибровка)

## .env

Файл `.env` в корне проекта. Загружается через `python-dotenv`.

| Переменная | Описание | Пример |
|-----------|----------|--------|
| `TG_BOT_TOKEN` | Токен Telegram-бота | `123456:ABC-DEF` |
| `TG_CHAT_ID` | ID чата/канала для алертов | `-1001234567890` |
| `TZ_OFFSET_HOURS` | Смещение от UTC (часы) | `3` (Москва) |

Пример:

```env
TG_BOT_TOKEN=123456:YOUR_BOT_TOKEN
TG_CHAT_ID=-1001234567890
TZ_OFFSET_HOURS=3
```

Если `.env` отсутствует — `python-dotenv` не падает, но Telegram-алерты будут отключены.

## config.py — основные параметры

### Пути

| Параметр | Значение | Описание |
|----------|----------|----------|
| `BASE_DIR` | Авто | Корень проекта (`src/..`) |
| `DATA_DIR` | `BASE_DIR/data` | Данные (БД, снимки) |
| `SNAP_DIR` | `DATA_DIR/snapshots` | Снимки и видеоклипы событий |
| `MODELS_DIR` | `BASE_DIR/models` | Веса моделей |

### Камера / Видео

| Параметр | Значение | Описание |
|----------|----------|----------|
| `FRAME_W` | `1920` | Ширина кадра (пиксели) |
| `FRAME_H` | `1080` | Высота кадра |
| `TZ_OFFSET_HOURS` | из `.env`, по умолчанию `3` | Часовой пояс для временных меток |

### YOLO

| Параметр | Значение | Описание |
|----------|----------|----------|
| `YOLO_MODEL` | `"yolo11n-pose.pt"` | Модель по умолчанию (перекрывается `--model`) |
| `PERSON_CONF` | `0.4` | Порог уверенности детекции person |
| `TRACK_CLASSES` | `[0]` | Классы для трекинга (0 = person в COCO) |
| `kp_conf_thresh` | `0.35` | Мин. conf keypoint для доверия ориентации тела (в line_crossing) |

Доступные модели: `yolo11n-pose.pt` (6.3 МБ, **по умолчанию**, pose keypoints для направления), `yolo11n.pt` (5 МБ, быстро, bbox-only), `yolo11m.pt` (39 МБ, баланс), `yolo11l.pt` (49 МБ, точнее).

Pose-режим определяется автоматически по `model.task == 'pose'` — keypoints (17 точек COCO) передаются в детектор пересечения для определения направления через ориентацию тела.

### Дверная рамка

| Параметр | Значение | Описание |
|----------|----------|----------|
| `DOOR_NORMAL_HINT` | `"below"` | Направление нормали: камера ниже порога |
| `CROSSING_INVERT` | `False` | Инверсия направления (обычно не нужна) |
| `MIN_CROSS_AGE` | `1` | Минимальный возраст трека для детекции (не используется в текущем коде) |

Конфигурация 4 точек двери загружается из `data/door_config.json`:

```json
{
  "video": "data/calibrate_frame.jpg",
  "p1_4": {
    "p1": [458, 53],
    "p2": [650, 1],
    "p3": [542, 552],
    "p4": [732, 532]
  },
  "normal_hint": "below",
  "threshold": {
    "p1": [542, 552],
    "p2": [732, 532]
  }
}
```

- `p1_4` — полная дверная рамка (4 точки)
- `threshold` — пороговый отрезок (P3→P4 = нижняя линия двери)
- `normal_hint` — куда указывает нормаль порога: `"below"` = камера/комната ниже порога в кадре

Если `door_config.json` отсутствует — используются fallback-координаты `DOOR_P1=(80,380)`, `DOOR_P2=(340,410)`, `DOOR_FRAME=None`.

### ROI (область интереса)

| Параметр | Значение | Описание |
|----------|----------|----------|
| `ROI_X1_PCT` | `0.15` | Левая граница ROI (15% ширины) |
| `ROI_Y1_PCT` | `0.0` | Верхняя граница ROI (0% = верх кадра) |
| `ROI_X2_PCT` | `0.85` | Правая граница ROI (85%) |
| `ROI_Y2_PCT` | `0.95` | Нижняя граница ROI (95%) |

Производные пиксельные значения (для 1920×1080):
- `ROI_X1 = 288`, `ROI_Y1 = 0`, `ROI_X2 = 1632`, `ROI_Y2 = 1026`

### Детекция ЧБ-режима

| Параметр | Значение | Описание |
|----------|----------|----------|
| `GRAY_CHANNEL_STD_THRESHOLD` | `10` | Порог std для каналов; если `std(R-G)+std(G-B)+std(R-B) < 30` → ЧБ |

### CLAHE (усиление контраста для ЧБ)

| Параметр | Значение | Описание |
|----------|----------|----------|
| `CLAHE_CLIP_LIMIT` | `2.0` | Ограничение контраста |
| `CLAHE_TILE_GRID` | `(8, 8)` | Размер сетки CLAHE |

### Распознавание лиц

| Параметр | Значение | Описание |
|----------|----------|----------|
| `ARCFACE_MODEL` | `"buffalo_l"` | Модель insightface |
| `FACE_CONF_DAY` | `0.5` | Порог детекции лица (день) |
| `FACE_CONF_NIGHT` | `0.35` | Порог детекции лица (ночь) |
| `FACE_MATCH_THRESHOLD` | `1.1` | L2-порог распознавания (день) |
| `FACE_MATCH_THRESHOLD_NIGHT` | `1.2` | L2-порог распознавания (ночь) |
| `FACE_DB_DIR` | `DATA_DIR/face_db` | Директория БД лиц |
| `FACE_EMBED_DIM` | `512` | Размерность ArcFace-эмбеддинга |

**Пороги L2 для нормализованных векторов:**
- `1.1` ≈ косинусное сходство 0.4 (день)
- `1.2` ≈ косинусное сходство 0.28 (ночь, мягче из-за ИК-шума)

Минимальный размер лица: **20×20 px** (захардкожено в `recognizer.py`). Лица меньше — отбрасываются.

### Telegram

| Параметр | Значение | Описание |
|----------|----------|----------|
| `TG_BOT_TOKEN` | из `.env` | Токен бота |
| `TG_CHAT_ID` | из `.env` | ID чата |
| `ALERT_COOLDOWN_SEC` | `30` | Минимальный интервал между алертами для одного `(track_id, direction)` |

### Видеоклипы (в main.py)

| Константа | Значение | Описание |
|-----------|----------|----------|
| `CLIP_BEFORE_SEC` | `2.0` | Секунд до события |
| `CLIP_AFTER_SEC` | `3.0` | Секунд после события (в проде — `--clip-after 4.0`, клипы 6 с) |

Клип сохраняется в `data/clips/{name}_f{frame:04d}_{direction}_clip.mp4`. **Кодек H.264** (`avc1`, `yuv420p`) — клипы сначала пишутся во временный `.tmp.mp4` (mp4v, OpenCV), затем транскодируются через `ffmpeg` в H.264 для совместимости с iOS. Требуется системный `ffmpeg`. Папки `data/clips/` и `data/review/` в `.gitignore`.

## CLI-параметры (main.py)

```
python -m src.main [OPTIONS] SOURCES...
```

| Параметр | Тип | По умолчанию | Описание |
|----------|-----|-------------|----------|
| `sources` | позиционный | — | Пути к видео или RTSP/HTTP-URL (1 или более) |
| `--model` | строка | `yolo11n-pose.pt` (из config) | YOLO-модель (`yolo11n-pose.pt` — pose, `yolo11n.pt`, `yolo11m.pt`, `yolo11l.pt`) |
| `--tg` | флаг | выкл | Включить Telegram-алерты |
| `--show` | флаг | выкл | Показать окно визуализации (X11) |
| `--video` | флаг | выкл | Сохранять аннотированное видео в `data/snapshots/` |
| `--raw` | флаг | выкл | Сохранять исходное видео в `data/recordings/` |
| `--debug` | флаг | выкл | Покомадровая диагностика (bbox, area, at_door, trend) |
| `--no-rec` | флаг | выкл | Отключить распознавание лиц |
| `--fps` | число | `5.0` | Целевой FPS для RTSP-стрима |
| `--max-frames` | число | `0` | Остановить после N кадров (0 = бесконечно) |
| `--clip-before` | число | `2.0` | Секунд до события для TG-клипа |
| `--clip-after` | число | `3.0` | Секунд после события для TG-клипа (продукция: `4.0`) |
| `--review-dir` | строка | нет | Папка для 2-мин ревью-клипов (напр. `data/review`) |
| `--review-before` | число | `60.0` | Секунд до события для ревью-клипа |
| `--review-after` | число | `60.0` | Секунд после события для ревью-клипа |

Примеры:

```bash
# Обработка одного видео с визуализацией
python -m src.main data/test_door_entry_1080p.mp4 --show --debug

# RTSP-стрим с Telegram и pose-моделью (продакшн)
python -m src.main "rtsp://192.0.2.10:554/..." --tg --model yolo11n-pose.pt --fps 5 --review-dir data/review --clip-after 4.0

# Несколько видео без распознавания
python -m src.main video1.mp4 video2.mp4 --no-rec --video

# Тест 100 кадров из стрима
python -m src.main "rtsp://..." --max-frames 100 --debug
```

## door_config.json — калибровка двери

Генерируется интерактивно через `python -m tools.calibrate_door <video.mp4>`.

Управление в окне калибровки:

| Клавиша | Действие |
|---------|----------|
| `1`–`4` | Выбрать точку P1–P4 для установки |
| ЛКМ | Установить выбранную точку |
| `R` | Сбросить все точки |
| `S` | Сохранить конфигурацию |
| `D` | Показать зоны пересечения (демо) |
| `Q` / `ESC` | Выйти |

Порядок точек:

```
  P1 ──────────── P2     (верх рамки)
  │              │
  │   DOOR       │
  │              │
  P3 ──────────── P4     (порог / низ)
```

P3→P4 = пороговый отрезок, используется детектором пересечения.

## Регистрация лиц

```bash
# Зарегистрировать
python -m src.recognition.register --name "Person A" --photo ./photo.jpg

# Список зарегистрированных
python -m src.recognition.register --list
```

Хранилище:

| Файл | Описание |
|------|----------|
| `data/face_db/faces.sqlite` | SQLite: id, name, photo_path, registered_at |
| `data/face_db/face_index.faiss` | FAISS IndexFlatL2 (512-dim, L2-normalized) |

Взаимосвязь: позиция в FAISS = `person_id - 1`.

## Логирование событий

Все события входа/выхода автоматически записываются в SQLite `data/events.sqlite`:

```bash
# Запросить последние 20 событий
sqlite3 data/events.sqlite "SELECT * FROM events ORDER BY id DESC LIMIT 20"

# Только входы
sqlite3 data/events.sqlite "SELECT * FROM events WHERE direction='ENTRY' ORDER BY id DESC LIMIT 20"

# Только выходы
sqlite3 data/events.sqlite "SELECT * FROM events WHERE direction='EXIT' ORDER BY id DESC LIMIT 20"
```

Поля таблицы `events`: id, timestamp, direction (ENTRY/EXIT), track_id, identity, method, is_night, frame_no, cx, cy, bbox_area, video_source. `method`: `multiline` (multi-line A→B/B→A завершён, primary с 2026-07-23), `at_door` (fallback: at_door+cx-trend для door-appearing entries), `at_door_confirmed` (pending EXIT подтверждён при потере трека). `at_door_converted` **убран** (конвертация EXIT→ENTRY по росту area удалена — bbox растёт при нормальном подходе).

## Сбор неизвестных лиц

Эмбеддинги неизвестных лиц автоматически сохраняются для будущего кластеринга:

- **Фото**: `data/face_db/unknown/<timestamp>_trk<track_id>.jpg`
- **БД**: `data/face_db/unknown_faces.sqlite` (embedding BLOB + metadata)

Это основа для ночного кластеринга — группировки повторяющихся неизвестных в «Человек #N» с последующей ручной идентификацией.

## Взаимосвязь параметров

```
.env
 ├── TG_BOT_TOKEN ──→ telegram_bot.py (curl API)
 ├── TG_CHAT_ID ───→ telegram_bot.py (curl API)
 └── TZ_OFFSET_HOURS → config.py → main.py (временные метки)

config.py
 ├── YOLO_MODEL ──→ detector.py (перекрывается --model)
 ├── PERSON_CONF ─→ detector.py (порог детекции)
 ├── DOOR_FRAME ───→ line_crossing.py (4 точки двери)
 ├── DOOR_P1/P2 ──→ line_crossing.py (пороговый отрезок)
 ├── ROI_* ────────→ preprocess.py (кадрирование для YOLO)
 ├── FACE_* ───────→ recognition/ (пороги, модель, размерность)
 ├── CLAHE_* ──────→ preprocess.py (ночное усиление)
 ├── GRAY_* ───────→ preprocess.py (детекция ЧБ)
 └── ALERT_* ──────→ line_crossing.py (дедупликация)

door_config.json
 ├── p1_4 ─────────→ config.py → line_crossing.py (рамка двери)
 └── threshold ────→ config.py → line_crossing.py (порог)
```