# Постановка требований: Кластеризация складских ячеек

## Проект: Кластеризация складских ячеек

**Версия документа:** 1.0
**Дата:** Июнь 2026
**Заказчик:** WMS-отдел
**Исполнитель:** Data Science команда

---

## 1. Введение

### 1.1. Краткое описание
Проект направлен на кластеризацию складских ячеек хранения по их характеристикам для оптимизации размещения товара и повышения эффективности процесса комплектации.

### 1.2. Бизнес-контекст
В текущий момент ячейки хранения на складах с `ALK_EcOn = Yes` имеют различные характеристики:
- Типы ячеек (Pick, Buffer, InputPort, OutputPort)
- Области хранения (StoreAreaId)
- Уровни заполненности
- Признаки расширенных аналитик

Отсутствие автоматической классификации ячеек приводит к:
- Неоптимальному размещению товара
- Увеличению времени комплектации
- Смешиванию товаров с разными характеристиками

### 1.3. Ожидаемые результаты
- Автоматическая классификация ячеек на группы
- Рекомендации по размещению товара
- Визуализация распределения ячеек по кластерам

---

## 2. Цели и задачи

### 2.1. Цель проекта
Группировать складские ячейки по типу заполненности, зонам и характеристикам для оптимизации размещения товара.

### 2.2. Задачи

| № | Задача | Приоритет |
|---|--------|-----------|
| 1 | Сбор и подготовка данных о ячейках | Высокий |
| 2 | Разведочный анализ данных (EDA) | Высокий |
| 3 | Выбор и обоснование алгоритма кластеризации | Высокий |
| 4 | Обучение модели | Средний |
| 5 | Оценка качества кластеризации | Средний |
| 6 | Визуализация результатов | Средний |
| 7 | Формирование рекомендаций | Низкий |
| 8 | Документирование | Низкий |

---

## 3. Требования к данным

### 3.1. Источники данных

| Источник | Таблица | Описание |
|----------|---------|----------|
| AX WMS | `WMSLocation` | Справочник ячеек хранения |
| AX WMS | `WMSStoreArea` | Справочник областей хранения |
| AX WMS | `InventSum` | Остатки товаров |
| AX WMS | `InventDim` | Измерения инвентаря |
| AX WMS | `InventLocation` | Справочник складов |
| AX WMS | `InventBatch` | Партии товаров |

### 3.2. Необходимые поля

#### Основные характеристики ячейки

| Поле | Источник | Тип | Описание |
|------|----------|-----|----------|
| `WMSLocationId` | WMSLocation | String | ID ячейки |
| `InventLocationId` | WMSLocation | String | ID склада |
| `LocationType` | WMSLocation | Enum | Тип ячейки (Pick, Buffer, InputPort, OutputPort) |
| `StoreAreaId` | WMSLocation | String | Область хранения |
| `WMSStoreZoneId` | WMSLocation | String | Зона хранения |
| `Volume` | WMSLocation | Real | Объем ячейки |
| `Height` | WMSLocation | Real | Высота ячейки |
| `InputBlockingCauseId` | WMSLocation | String | Блокировка ввода |
| `OutputBlockingCauseId` | WMSLocation | String | Блокировка вывода |

#### Характеристики заполненности

| Поле | Источник | Тип | Описание |
|------|----------|-----|----------|
| `PhysicalInvent` | InventSum | Real | Физический остаток |
| `AvailPhysical` | InventSum | Real | Доступный остаток |
| `ReservPhysical` | InventSum | Real | Зарезервировано физически |
| `ReservOrdered` | InventSum | Real | Зарезервировано по заказам |

#### Расширенные аналитики

| Поле | Источник | Тип | Описание |
|------|----------|-----|----------|
| `ALK_EcOn` | InventLocation | Enum | Включены расширенные аналитики |
| `ALK_EcMixing` | WMSStoreArea | Enum | Разрешено смешение РА |
| `ALK_EcMarkCodeApplied` | InventBatch | Enum | Признак нанесения кода маркировки |

### 3.3. Формат данных
- Формат: CSV или Parquet
- Разделитель: `;` (точка с запятой)
- Кодировка: UTF-8
- Размер: ~200 000 строк (ячейки)

### 3.4. Периодичность обновления
- Ежедневно (для оперативного анализа)
- Еженедельно (для обучения модели)

---

## 4. Требования к модели

### 4.1. Алгоритмы

#### Основной: K-Means
- Число кластеров: определяется методом локтя (Elbow Method) или Silhouette Score
- Инициализация: k-means++
- Количество итераций: до сходимости

#### Альтернативный: DBSCAN
- eps: определяется методом k-distance
- min_samples: 5-10

### 4.2. Признаки для кластеризации

| Признак | Тип | Вес | Описание |
|---------|-----|-----|----------|
| `LocationType` | Категориальный | 1.0 | Тип ячейки |
| `StoreAreaId` | Категориальный | 0.8 | Область хранения |
| `Volume` | Числовой | 0.7 | Объем |
| `AvailPhysical` | Числовой | 1.0 | Доступный остаток |
| `PhysicalInvent` | Числовой | 0.9 | Физический остаток |
| `ReservPhysical` | Числовой | 0.6 | Зарезервировано |
| `ALK_EcOn` | Бинарный | 0.5 | Расширенные аналитики |
| `IsBlocked` | Бинарный | 0.8 | Заблокирована ли ячейка |

### 4.3. Предобработка данных

1. **Нормализация** числовых признаков (Min-Max или StandardScaler)
2. **Кодирование** категориальных признаков (One-Hot Encoding)
3. **Удаление** пропущенных значений или заполнение медианой
4. **Удаление** дубликатов

### 4.4. Метрики оценки

| Метрика | Целевое значение | Описание |
|---------|------------------|----------|
| Silhouette Score | > 0.5 | Компактность кластеров |
| Davies-Bouldin Index | < 1.0 | Разделимость кластеров |
| Calinski-Harabasz Index | > 100 | Соотношение дисперсий |

---

## 5. Требования к результату

### 5.1. Артефакты

| Артефакт | Формат | Описание |
|----------|--------|----------|
| Обученная модель | pickle / joblib | Serializated модель |
| Скрипт предсказания | Python | Код для новых данных |
| Дашборд | HTML / Streamlit | Визуализация результатов |
| Отчёт | PDF / Markdown | Документация проекта |

### 5.2. Визуализация

1. **2D/3D scatter plot** — распределение ячеек по кластерам
2. **Heatmap** — корреляция признаков
3. **Bar chart** — распределение ячеек по кластерам
4. **Box plot** — распределение остатков по кластерам
5. **Карта склада** — визуализация ячеек на плане

### 5.3. Рекомендации

Для каждого кластера сформировать рекомендации:
- Какие товары размещать
- Приоритет комплектации
- Правила смешивания

---

## 6. Требования к процессу

### 6.1. Этапы проекта

| Этап | Срок | Результат |
|------|------|-----------|
| 1. Сбор данных | 3 дня | Dataset в CSV |
| 2. EDA | 2 дня | Отчёт EDA |
| 3. Предобработка | 2 дня | Очищенный Dataset |
| 4. Обучение модели | 3 дня | Обученная модель |
| 5. Оценка | 2 дня | Метрики качества |
| 6. Визуализация | 2 дня | Дашборд |
| 7. Документация | 2 дня | Итоговый отчёт |
| **Итого** | **16 дней** | |

### 6.2. Требования к коду

- Python 3.8+
- Кодирование: PEP 8
- Документация: docstrings
- Тесты: pytest
- Версионирование: Git

### 6.3. Зависимости

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
plotly>=5.3.0
streamlit>=1.0.0
```

---

## 7. Требования к безопасности

### 7.1. Данные
- Данные не должны содержать персональную информацию
- Доступ к данным по роли

### 7.2. Модель
- Модель не должна раскрывать коммерческую тайну
- Результаты кластеризации — внутреннее использование

---

## 8. Приёмочные критерии

| № | Критерий | Способ проверки |
|---|----------|-----------------|
| 1 | Модель обучена и сохранена | Загрузка модели |
| 2 | Silhouette Score > 0.5 | Расчёт метрики |
| 3 | Дашборд работает | Запуск Streamlit |
| 4 | Документация полная | Проверка MD |
| 5 | Код протестирован | Запуск pytest |

---

## 9. Риски

| Риск | Вероятность | Влияние | Меры |
|------|-------------|---------|------|
| Недостаточно данных | Средняя | Высокое | Дополнительный сбор |
| Плохое качество данных | Средняя | Среднее | Очистка и валидация |
| Низкое качество кластеров | Низкая | Среднее | Подбор гиперпараметров |
| Сложность визуализации | Низкая | Низкое | Использование Plotly |

---

## 10. Приложение

### 10.1. SQL-запрос для сбора данных

```sql
SELECT
    wl.WMSLocationId,
    wl.InventLocationId,
    wl.LocationType,
    wl.StoreAreaId,
    wl.WMSStoreZoneId,
    wl.Volume,
    wl.Height,
    wl.InputBlockingCauseId,
    wl.OutputBlockingCauseId,
    il.ALK_EcOn,
    sa.ALK_EcMixing,
    COALESCE(SUM(inv.AvailPhysical), 0) AS AvailPhysical,
    COALESCE(SUM(inv.PhysicalInvent), 0) AS PhysicalInvent,
    COALESCE(SUM(inv.ReservPhysical), 0) AS ReservPhysical,
    COALESCE(SUM(inv.ReservOrdered), 0) AS ReservOrdered,
    CASE
        WHEN wl.InputBlockingCauseId != '' OR wl.OutputBlockingCauseId != ''
        THEN 1 ELSE 0
    END AS IsBlocked
FROM WMSLocation wl
JOIN InventLocation il ON wl.InventLocationId = il.InventLocationId
LEFT JOIN WMSStoreArea sa ON wl.StoreAreaId = sa.StoreAreaId
LEFT JOIN InventDim id ON wl.WMSLocationId = id.WMSLocationId
    AND wl.InventLocationId = id.InventLocationId
LEFT JOIN InventSum inv ON id.InventDimId = inv.InventDimId
    AND inv.Closed = 0
WHERE il.ALK_EcOn = 1
GROUP BY
    wl.WMSLocationId, wl.InventLocationId, wl.LocationType,
    wl.StoreAreaId, wl.WMSStoreZoneId, wl.Volume, wl.Height,
    wl.InputBlockingCauseId, wl.OutputBlockingCauseId,
    il.ALK_EcOn, sa.ALK_EcMixing
ORDER BY wl.WMSLocationId;
```

### 10.2. Пример Python-кода

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Загрузка данных
df = pd.read_csv('cells_data.csv', sep=';')

# Предобработка
features = ['Volume', 'AvailPhysical', 'PhysicalInvent', 'ReservPhysical']
scaler = StandardScaler()
X = scaler.fit_transform(df[features])

# Обучение модели
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Результат
print(df.groupby('Cluster').mean())
```
