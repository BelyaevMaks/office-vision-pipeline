# Развертывание Office Vision

## Требования к серверу

| Параметр | Минимум | Рекомендация |
|----------|---------|--------------|
| ОС | Ubuntu 22.04+ | Ubuntu 22.04 LTS |
| CPU | 2 ядра | 4 ядра |
| RAM | 4 ГБ | 8 ГБ |
| Диск | 10 ГБ | 20 ГБ (для записей) |
| Python | 3.11+ | 3.12 |
| Камера | RTSP 720p | RTSP 1080p @ 5 FPS |
| Сеть | Доступ к камере + Telegram API | |

## Вариант 1: Ansible (рекомендуемый)

### Структура

- `deploy.yml` — основной playbook
- `inventory.yml` — хосты и переменные

### Подготовка

1. **Рабочая станция**: Ansible 2.14+ (`pip install ansible`)
2. **Сервер**: SSH-доступ по ключу, пользователь с sudo

3. **Калибровка двери** (локально):

```bash
# Скачать кадр с камеры
python -m src.main "rtsp://..." --max-frames 1 --raw

# Запустить калибровку
python -m tools.calibrate_door data/recordings/stream_*.mp4
```

4. **Подготовить фото для регистрации** (локально):

```bash
mkdir -p data/face_db/photos
cp /path/to/photos/*.jpg data/face_db/photos/
```

### Конфигурация inventory.yml

```yaml
all:
  children:
    office_vision:
      hosts:
        video-recorder:
          ansible_host: 192.0.2.20       # IP сервера
          ansible_user: ubuntu
          ansible_ssh_private_key_file: ~/.ssh/id_rsa
          camera_url: "rtsp://192.0.2.10:554/user=admin_password=XXX_channel=1_stream=0.sdp?real_stream"
          yolo_model: yolo11n-pose.pt        # pose (default) / n / m / l
          target_fps: 5.0
          tg_bot_token: "YOUR_BOT_TOKEN"
          tg_chat_id: "YOUR_CHAT_ID"
          tz_offset_hours: "3"              # UTC+3 (Москва)
          enable_recognition: true
```

### Команды развертывания

```bash
# Полная установка (с нуля)
ansible-playbook -i inventory.yml deploy.yml

# Обновление кода (git pull + pip + restart)
ansible-playbook -i inventory.yml deploy.yml --tags update

# Обновление .env
ansible-playbook -i inventory.yml deploy.yml --tags config

# Загрузить door_config.json
ansible-playbook -i inventory.yml deploy.yml --tags calibrate

# Регистрация лиц (фото из data/face_db/photos/)
ansible-playbook -i inventory.yml deploy.yml --tags register

# Проверка статуса
ansible-playbook -i inventory.yml deploy.yml --tags verify
```

### Что делает playbook

1. Устанавливает системные пакеты (Python, OpenCV-зависимости, FFmpeg, curl)
2. Клонирует/обновляет git-репозиторий
3. Создаёт venv + ставит requirements.txt
4. Скачивает YOLO-модель (при первом запуске)
5. Скачивает ArcFace-модель (при первом запуске, если `enable_recognition: true`)
6. Создаёт `.env` с токенами
7. Создаёт директории `data/`, `data/snapshots/`, `data/recordings/`, `data/face_db/`
8. Загружает `door_config.json` (если есть локально)
9. Регистрирует лица из `data/face_db/photos/`
10. Создаёт systemd-сервис `office-vision`
11. Настраивает ротацию journald-логов (7 дней, 500 МБ)
12. Проверяет статус сервиса

## Вариант 2: Ручная установка

### 1. Установка зависимостей

```bash
sudo apt update && sudo apt install -y \
  python3 python3-venv python3-pip git curl \
  libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender1 \
  libx264-dev ffmpeg
```

### 2. Клонирование и окружение

```bash
git clone <repo_url> /home/ubuntu/office-vision
cd /home/ubuntu/office-vision
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Модели

```bash
# YOLOv11
python -c "from ultralytics import YOLO; YOLO('models/yolo11n-pose.pt')"

# ArcFace (при включённом распознавании)
python -c "from insightface.app import FaceAnalysis; \
  app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); \
  app.prepare(ctx_id=-1, det_size=(640,640))"
```

### 4. Конфигурация

```bash
# .env
cat > .env <<EOF
TG_BOT_TOKEN=YOUR_BOT_TOKEN
TG_CHAT_ID=YOUR_CHAT_ID
TZ_OFFSET_HOURS=3
EOF

# Создать директории
mkdir -p data/snapshots data/recordings data/face_db
```

### 5. Калибровка двери

```bash
python -m tools.calibrate_door <video.mp4>
```

### 6. Регистрация лиц

```bash
python -m src.recognition.register --name "Person A" --photo photo.jpg
```

### 7. Тестовый запуск

```bash
python -m src.main "rtsp://..." --tg --model yolo11n-pose.pt --fps 5 --review-dir data/review --clip-after 4.0 --debug
```

### Тестирование

#### Replay записанных клипов (без человека)

Review-клипы в `data/review/` — реальные события с текущей позиции камеры (door_config совпадает). Событие в середине 5-мин клипа (150с до + 150с после), поэтому вырезайте 40с вокруг середины:

```bash
ffmpeg -y -ss 140 -i data/review/<clip>.mp4 -t 40 -c copy /tmp/slice.mp4 -loglevel error
venv/bin/python -m src.main /tmp/slice.mp4 --model yolo11n-pose.pt --no-rec --fps 5
```

Проверяет: детекция + направление + snapshot + клип. Все review-клипы содержат ENTRY (EXIT на записи не проверить — нужен живой выход).

#### Живой проход (end-to-end)

1. Зайти в дверь → ждать алерт «ВХОД» в Telegram
2. Выйти через дверь → ждать алерт «ВЫХОД»
3. Лог: `sudo journalctl -u office-vision -f | grep -E 'ENTRY|EXIT|Pending|Confirm'`

Проверяет: EXIT-confirmation, Telegram-алерт, H.264 клип на iOS, распознавание лица.

#### Мониторинг памяти

```bash
watch -n 30 'ps aux | grep src.main | grep -v grep | awk "{print \$6/1024\"MB\"}"'
```

В простое память стабильна (~1 ГБ). Рост коррелирует с событиями (клипы + распознавание).

### 8. Настройка systemd

Создать `/etc/systemd/system/office-vision.service`:

```ini
[Unit]
Description=Office Vision — door crossing detection + Telegram alerts
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=60
StartLimitBurst=3

[Service]
Type=simple
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/office-vision
ExecStart=/home/ubuntu/office-vision/venv/bin/python -u -m src.main \
  "rtsp://192.0.2.10:554/user=admin_password=XXX_channel=1_stream=0.sdp?real_stream" \
  --model yolo11n-pose.pt --tg --fps 5.0 --review-dir data/review --clip-after 4.0
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1
Environment=OPENCV_FFMPEG_LOGLEVEL=0
StandardOutput=journal
StandardError=journal
SyslogIdentifier=office-vision
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

Активация:

```bash
sudo systemctl daemon-reload
sudo systemctl enable office-vision
sudo systemctl start office-vision
```

## Управление сервисом

```bash
# Статус
systemctl status office-vision

# Логи (живые)
journalctl -u office-vision -f

# Логи за последние 100 строк
journalctl -u office-vision -n 100

# Перезапуск
sudo systemctl restart office-vision

# Остановка
sudo systemctl stop office-vision

# Логи с фильтром по событиям
journalctl -u office-vision | grep "🚪"
```

## Ротация логов

Ansible playbook настраивает `/etc/systemd/journald.conf.d/office-vision.conf`:

```ini
[Journal]
SystemMaxUse=500M
MaxRetentionSec=7day
```

При ручной установке создайте файл вручную и выполните:

```bash
sudo systemctl restart systemd-journald
```

## Обновление

```bash
cd /home/ubuntu/office-vision
git pull
source venv/bin/activate
pip install -r requirements.txt
sudo systemctl restart office-vision
```

Или через Ansible:

```bash
ansible-playbook -i inventory.yml deploy.yml --tags update
```

## Диагностика

### Нет подключения к камере

```bash
# Проверить RTSP-доступ
ffprobe "rtsp://192.0.2.10:554/..."
```

### YOLO-модель не найдена

```bash
ls -la models/
# Должны быть: yolo11n-pose.pt (по умолчанию, pose) и/или yolo11n.pt / yolo11m.pt / yolo11l.pt
```

### ArcFace не загружается

```bash
ls ~/.insightface/models/buffalo_l/
# Проверить наличие модели
```

### Telegram-алерты не приходят

```bash
# Ручная проверка
curl -s "https://api.telegram.org/bot$TOKEN/sendMessage" \
  -d "chat_id=$CHAT_ID&text=test"
```

### Высокое потребление памяти

- Переключиться на `yolo11n-pose.pt` (pose, 6.3 МБ) или `yolo11n.pt` (nano, 5 МБ)
- Отключить распознавание: добавить `--no-rec`
- Проверить: `top` или `htop`, процесс `python`

### Дверь не детектируется

```bash
# Проверить door_config.json
cat data/door_config.json

# Перекалибровать
python -m tools.calibrate_door <video.mp4>
```

## Архивация данных

```bash
# Снимки за последнюю неделю
find data/snapshots -name "*.jpg" -mtime -7 | wc -l

# Размер данных
du -sh data/snapshots data/recordings data/face_db
```