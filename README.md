# Прогноз срока созревания посевов

Студенческий проект: регрессия срока созревания (дни) по временным рядам NDVI.

## Задача

- **Модель:** LSTM
- **Данные:** NDVI (Google Earth Engine) + FAO Crop Calendar. Для демо — синтетические NDVI
- **Метрика:** MAE (дни)
- **Визуализация:** динамика NDVI

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

```bash
python main.py
```

Скрипт:
1. Загружает синтетические NDVI ряды (52 недели)
2. Обучает LSTM
3. Выводит MAE в днях
4. Сохраняет графики: `ndvi_dynamics.png`, `maturity_prediction.png`

## Структура

```
maturity-forecast/
├── main.py
├── data_loader.py   # NDVI (GEE/synthetic)
├── model.py         # LSTM
├── evaluate.py      # MAE (дни)
├── visualize.py
└── requirements.txt
```

## Источники данных

- **Google Earth Engine:** https://earthengine.google.com/ — NDVI временные ряды
- **FAO Crop Calendar:** https://www.fao.org/land-water/databases-and-software/crop-calendar/
