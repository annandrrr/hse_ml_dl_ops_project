# hse_ml_dl_ops_project

Учебный проект по MLOps в НИУ ВШЭ. Цель проекта — обучить модель на данных Inside Airbnb и предоставлять предсказания через FastAPI с помощью Docker Compose.

## Текущий этап

Ноутбук `01_read_data.ipynb` читает данные из Yandex Object Storage и проверяет переход на локальную копию CSV при ошибке доступа к S3.

Источник данных: `s3://mlops26-course-bucket/prepared/listings.csv`.

## Установка и запуск

Среда разработки — VS Code на macOS, Python 3.12. Команды выполняются в терминале из корня репозитория.

1. Создайте виртуальное окружение и установите зависимости:

   ```bash
   python3 -m venv mlops_venv
   source mlops_venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Для доступа к S3 положите выданный преподавателем `secretkeys.py` рядом с ноутбуком. В файле `KEY_ID` содержит идентификатор ключа, а `ACCESS_KEY` — секретный ключ. Если переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` уже заданы, ноутбук использует их.

3. Откройте `01_read_data.ipynb` в VS Code, выберите ядро `mlops_venv` и нажмите **Run All**.

## Проверка чтения данных

При первом запуске нужен доступ к S3. Ноутбук читает исходный CSV и сохраняет локальную копию в `data/train.csv`.

Для проверки запасного варианта ноутбук запрашивает заведомо отсутствующий объект. Функция `read_data` выводит сообщение о переходе на `data/train.csv` и загружает таблицу из этого файла.

Файл `secretkeys.py`, каталог `data/` и окружение `mlops_venv/` исключены из Git через `.gitignore`.