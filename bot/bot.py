from __future__ import annotations

import asyncio
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
from typing import Optional

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup
from zoneinfo import ZoneInfo

# Добавляем корень проекта в sys.path, чтобы корректно импортировался пакет src
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# Импортируем инференс-функции (прогнозы по готовым фичам и моделям)
from src.inference.predict import (
    predict_daily_base_for_date,
    predict_daily_with_optional_weather,
    predict_hourly_for_datetime,
)
# Импортируем получение прогноза погоды на завтра
from src.weather.api import get_weather_tomorrow_seattle


# Часовой пояс Сиэтла
SEATTLE_TZ = ZoneInfo("America/Los_Angeles")

# Пути к фичам и моделям
FEATURES_DIR = ROOT_DIR / "data" / "processed" / "features"
MODELS_DIR = ROOT_DIR / "models"


class UserState(StatesGroup):
    """Состояния ввода пользователя."""

    waiting_time = State()
    waiting_date = State()


def main_keyboard() -> ReplyKeyboardMarkup:
    """Базовая клавиатура с основными сценариями."""
    buttons = [
        [KeyboardButton(text="Сегодня")],
        [KeyboardButton(text="Завтра")],
        [KeyboardButton(text="Выбрать день")],
    ]
    return ReplyKeyboardMarkup(keyboard=buttons, resize_keyboard=True)


async def cmd_start(message: Message, state: FSMContext) -> None:
    """Приветствие и вывод клавиатуры."""
    await state.clear()
    text = (
        "Привет! Я бот для прогноза велотрафика в Сиэтле.\n"
        "Выберите один из вариантов ниже или введите /help для подсказки."
    )
    await message.answer(text, reply_markup=main_keyboard())


async def cmd_help(message: Message, state: FSMContext) -> None:
    """Помощь с описанием возможностей."""
    await state.clear()
    text = (
        "Доступные сценарии:\n"
        "• Сегодня — почасовой прогноз, нужно указать время в формате ЧЧ:ММ.\n"
        "• Завтра — дневной прогноз, при наличии погоды учитывает её, иначе использует базовую модель.\n"
        "• Выбрать день — дневной прогноз без учёта погоды, укажите дату ДД.ММ."
    )
    await message.answer(text, reply_markup=main_keyboard())


async def handle_today(message: Message, state: FSMContext) -> None:
    """Запрашиваем время для прогноза на сегодня."""
    await state.set_state(UserState.waiting_time)
    await message.answer(
        "Введите время предполагаемой поездки в формате ЧЧ:ММ (например, 18:30)",
        reply_markup=main_keyboard(),
    )


async def handle_tomorrow(message: Message, state: FSMContext) -> None:
    """Делаем дневной прогноз на завтра с попыткой учёта погоды."""
    await state.clear()
    # Определяем дату завтра в часовой зоне Сиэтла
    today = datetime.now(SEATTLE_TZ).date()
    target_date = today + timedelta(days=1)

    external_weather: Optional[dict] = None
    try:
        # Пытаемся получить прогноз погоды на завтра
        external_weather = get_weather_tomorrow_seattle()
    except Exception as err:  # pragma: no cover - логирование неожиданных сбоев
        logging.exception("Ошибка при обращении к погодному API: %s", err)

    try:
        # Вызываем инференс с фолбэком: при наличии погоды используем модель с погодой
        pred = predict_daily_with_optional_weather(
            target_date, FEATURES_DIR, MODELS_DIR, external_weather=external_weather
        )
        pred_int = int(round(pred))
        note = (
            "\nПрогноз рассчитан без учёта погоды, так как данные погоды недоступны."
            if external_weather is None
            else ""
        )
        await message.answer(
            f"Прогноз загруженности на завтра (дата {target_date:%d.%m.%Y} по времени Сиэтла): "
            f"примерно {pred_int} велосипедов за день.{note}",
            reply_markup=main_keyboard(),
        )
    except Exception as err:
        logging.exception("Не удалось получить прогноз на завтра: %s", err)
        await message.answer(
            "К сожалению, не удалось получить прогноз на завтра. Попробуйте позже.",
            reply_markup=main_keyboard(),
        )


async def handle_choose_day(message: Message, state: FSMContext) -> None:
    """Запрашиваем дату для прогноза без погоды."""
    await state.set_state(UserState.waiting_date)
    await message.answer(
        "Введите дату в формате ДД.ММ (в рамках текущего года, по времени Сиэтла)",
        reply_markup=main_keyboard(),
    )


def _parse_time_str(value: str) -> Optional[tuple[int, int]]:
    """Проверяет формат ЧЧ:ММ и возвращает часы и минуты, либо None."""
    if ":" not in value:
        return None
    parts = value.split(":")
    if len(parts) != 2:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        return None
    return hours, minutes


def _parse_day_month(value: str) -> Optional[tuple[int, int]]:
    """Проверяет формат ДД.ММ и возвращает день и месяц, либо None."""
    if "." not in value:
        return None
    parts = value.split(".")
    if len(parts) != 2:
        return None
    try:
        day = int(parts[0])
        month = int(parts[1])
    except ValueError:
        return None
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    return day, month


async def process_time_input(message: Message, state: FSMContext) -> None:
    """Обрабатывает ввод времени для прогноза 'Сегодня'."""
    parsed = _parse_time_str(message.text.strip())
    if parsed is None:
        await message.answer(
            "Некорректный формат времени. Пожалуйста, введите время в формате ЧЧ:ММ, например 08:30",
            reply_markup=main_keyboard(),
        )
        return

    hours, minutes = parsed
    # Формируем datetime для сегодняшней даты в Сиэтле
    today = datetime.now(SEATTLE_TZ)
    target_dt = today.replace(hour=hours, minute=minutes, second=0, microsecond=0)

    try:
        pred = predict_hourly_for_datetime(target_dt, FEATURES_DIR, MODELS_DIR)
        pred_int = int(round(pred))
        await message.answer(
            f"Прогноз загруженности на сегодня в {hours:02d}:{minutes:02d} "
            f"(по времени Сиэтла): примерно {pred_int} велосипедов в час.",
            reply_markup=main_keyboard(),
        )
    except Exception as err:
        logging.exception("Не удалось получить почасовой прогноз: %s", err)
        await message.answer(
            "К сожалению, не удалось получить прогноз для указанного времени. "
            "Попробуйте другое время или повторите позже.",
            reply_markup=main_keyboard(),
        )
    finally:
        await state.clear()


async def process_date_input(message: Message, state: FSMContext) -> None:
    """Обрабатывает ввод даты для сценария 'Выбрать день'."""
    parsed = _parse_day_month(message.text.strip())
    if parsed is None:
        await message.answer(
            "Некорректный формат. Введите дату в формате ДД.ММ, например 15.07",
            reply_markup=main_keyboard(),
        )
        return

    day, month = parsed
    # Берём текущий год в зоне Сиэтла
    year = datetime.now(SEATTLE_TZ).year
    try:
        target_date = date(year=year, month=month, day=day)
    except ValueError:
        await message.answer(
            "Такой даты не существует. Пожалуйста, введите дату в формате ДД.ММ, например 15.07",
            reply_markup=main_keyboard(),
        )
        return

    try:
        pred = predict_daily_base_for_date(target_date, FEATURES_DIR, MODELS_DIR)
        pred_int = int(round(pred))
        await message.answer(
            f"Прогноз загруженности на дату {target_date:%d.%m.%Y} (по времени Сиэтла): "
            f"примерно {pred_int} велосипедов за день.",
            reply_markup=main_keyboard(),
        )
    except Exception as err:
        logging.exception("Не удалось получить дневной прогноз без погоды: %s", err)
        await message.answer(
            "Для этой даты нет данных для прогнозирования. "
            "Попробуйте выбрать ближайшую дату в пределах доступного диапазона.",
            reply_markup=main_keyboard(),
        )
    finally:
        await state.clear()


def register_handlers(dp: Dispatcher) -> None:
    """Регистрируем все хэндлеры бота."""
    dp.message.register(cmd_start, Command("start", "help"))
    dp.message.register(handle_today, F.text == "Сегодня")
    dp.message.register(handle_tomorrow, F.text == "Завтра")
    dp.message.register(handle_choose_day, F.text == "Выбрать день")
    dp.message.register(process_time_input, UserState.waiting_time)
    dp.message.register(process_date_input, UserState.waiting_date)


async def main() -> None:
    """Точка входа: инициализация бота и запуск polling."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Не задан TELEGRAM_BOT_TOKEN в переменных окружения, бот не может быть запущен.")
        return

    bot = Bot(token=token)
    dp = Dispatcher()
    register_handlers(dp)

    logging.info("Бот запущен, начинаем polling.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logging.info("Бот остановлен пользователем.")
