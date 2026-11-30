# Практическая работа Docker

Это консольный Python-бот. Веб-сервера в нём нет, поэтому проброс портов не нужен.

`Dockerfile` описывает сборку образа, а `.dockerignore` оставляет в контексте
сборки только необходимые исходники, документы и готовую векторную базу.
Ключи, история переписки, архив, Git и тестовые отчёты в образ не попадают.
Бот запускается от пользователя 10001, без прав root.

## Сборка, отдельное создание и запуск

Выполнить в Ubuntu из папки проекта:

```bash
docker build -t career-advisor:practice .
docker create -it --name career-practice career-advisor:practice
docker inspect --format '{{.State.Status}}' career-practice
docker start career-practice
docker ps --filter name=career-practice
docker attach career-practice
```

После `create` состояние должно быть `created`, после `start` — `running`.
В диалоге можно ввести `привет`, затем `12 * 5`, `история` и `выход`.
Ожидается приветствие, результат 60 и история ответов.
После команды `выход` контейнер завершится — для консольной программы это нормально.
Для повторного диалога: `docker start -ai career-practice`.

```bash
docker logs career-practice
docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' career-practice
```

История сохраняется внутри контейнера и остаётся при его повторном запуске,
но удаляется вместе с контейнером.

## Полный режим

По умолчанию собирается лёгкий вариант `local-cli`: он подходит для проверки
запуска, приветствия, калькулятора и истории, но не для семантического поиска
или запросов к GigaChat.

Полный вариант устанавливает зависимости из `requirements.txt`:

```bash
docker build --target full -t career-advisor:full .
docker create -it --env-file .env --name career-full career-advisor:full
docker start -ai career-full
```

Файл `.env` с `GIGACHAT_CREDENTIALS` нужно подготовить отдельно; его нельзя
добавлять в Git или образ. Для семантического поиска при первом обращении
нужны интернет и загрузка модели SentenceTransformer. Полная сборка заметно
больше и дольше учебной. Проверка лёгкого варианта не подтверждает работу API
GigaChat или семантического поиска.
