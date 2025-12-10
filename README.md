## О проекте

Прогнозирование велотрафика на мосту Fremont (Сиэтл). Код строит фичи из сырых данных, обучает три модели (дневная без погоды, дневная с погодой, почасовая), предоставляет инференс-слой и минимальный Telegram-бот.

## Основные шаги работы

1. **Установка зависимостей**
   - Python 3.10+.
   - Рекомендуется virtualenv:
     ```bash
     python -m venv .venv
     source .venv/bin/activate  # Windows: .venv\Scripts\activate
     pip install -r requirements.txt
     ```
2. **Подготовка данных**
   - В `data/raw/` должны лежать исходные `FremontHourly.csv` и `SeaTacWeather.csv`.
   - Запустить подготовку базовых датасетов:
     ```bash
     python src/data/prepare_bike_data.py
     ```
3. **Построение фичей**
   - Собрать фичи и временные сплиты:
     ```bash
     python src/features/build_datasets.py
     ```
4. **Обучение моделей**
   - Обучить все три модели и сохранить артефакты в `models/`:
     ```bash
     python src/models/train_models.py
     ```
5. **Инференс (без бота)**
   - Пример запуска демонстрации:
     ```bash
     python src/inference/predict.py
     ```
6. **Телеграм-бот**
   - Получить токен у [BotFather](https://t.me/BotFather) и экспортировать его:
     ```bash
     export TELEGRAM_BOT_TOKEN="ваш_токен"   # Windows: set TELEGRAM_BOT_TOKEN=...
     ```
   - Запустить бота:
     ```bash
     python bot/bot.py
     ```
   - Бот использует готовые фичи и обученные модели; никаких CSV не модифицирует.

## Логика бота

- Кнопки: «Сегодня» (почасовой прогноз), «Завтра» (дневной с попыткой учёта погоды, fallback без неё), «Выбрать день» (дневной без погоды).
- Погодные данные берутся из Open-Meteo через `src/weather/api.py`.
- Прогнозы рассчитываются через инференс-слой `src/inference/predict.py`.

## Развёртывание бота через systemd (Linux)

1. Создать файл окружения (например, `/etc/bike-traffic.env`):
   ```
   TELEGRAM_BOT_TOKEN=ваш_токен
   ```
2. Создать сервис `/etc/systemd/system/bike-traffic-bot.service`:
   ```
   [Unit]
   Description=Bike traffic bot
   After=network.target

   [Service]
   WorkingDirectory=/path/to/bike-traffic
   ExecStart=/path/to/bike-traffic/.venv/bin/python bot/bot.py
   EnvironmentFile=/etc/bike-traffic.env
   Restart=always
   User=your_user

   [Install]
   WantedBy=multi-user.target
   ```
3. Применить и запустить:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now bike-traffic-bot.service
   sudo systemctl status bike-traffic-bot.service
   ```

## Структура репозитория (ключевое)

- `data/raw/` — исходные CSV.
- `data/processed/` — подготовленные базовые датасеты.
- `data/processed/features/` — фичи и временные сплиты.
- `models/` — обученные модели и метаданные.
- `src/` — код подготовки, фичей, обучения, инференса, погодного API.
- `bot/` — Telegram-бот.

## Полезные команды

- Обновить фичи: `python src/features/build_datasets.py`
- Переобучить модели: `python src/models/train_models.py`
- Проверить инференс: `python src/inference/predict.py`
