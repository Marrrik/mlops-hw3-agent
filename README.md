# ДЗ 3. Агент поддержки NimbusDesk: RAG, память, инструменты

Условие лежит в [ASSIGNMENT.md](ASSIGNMENT.md), отчёт в [reports/REPORT.md](reports/REPORT.md), сценарий живой демонстрации в [reports/DEMO.md](reports/DEMO.md).

## Что внутри

```
клиент (CLI / curl) ──SSE──> app (FastAPI, агент) ──> LLM (OpenAI-совместимый API: vLLM или внешний провайдер)
                                  │  ├──> domain (FastAPI, сервис NimbusDesk: тариф, статусы, обращения)
                                  │  ├──> Qdrant (векторы фрагментов базы знаний и памяти)
                                  │  ├──> Postgres: база agent (диалоги, запросы, память, предложения, корпус)
                                  │  │              база domain (учётные записи, статусы, обращения)
                                  │  └──> Phoenix (просмотр трасс, OTLP) + JSONL-копия спанов
```

| Сервис | Образ | Назначение |
|---|---|---|
| `app` | собирается из `Dockerfile` (python:3.12.16-slim-bookworm, зависимости из `requirements.lock`) | агент, API, SSE |
| `domain` | тот же образ | учебный HTTP-сервис предметной области поверх `data/service_state.json` |
| `postgres` | postgres:16.16-alpine | две базы: `agent` и `domain` |
| `qdrant` | qdrant/qdrant:v1.20.1 | коллекции `nimbus_kb_<модель>` и `nimbus_memory_<модель>` |
| `phoenix` | arizephoenix/phoenix:version-22.1.0 | просмотр трасс, http://127.0.0.1:6006 |
| `vllm` (профиль `llm`) | vllm/vllm-openai:v0.19.1 | собственный сервер модели Qwen3-8B |

Хранилища разделены по назначению. Postgres `agent` является источником истины для диалогов, запросов, памяти, предложений обращений и корпуса документов. Qdrant хранит только производные индексы: их можно пересобрать из Postgres. База `domain` принадлежит сервису NimbusDesk, агент читает и пишет её только через HTTP API.

## Запуск из чистого клона

Нужны Docker с compose v2, make, около 6 ГБ диска под образы и модель эмбеддингов, и доступ к модели (см. ниже).

```bash
git clone <repo> && cd mlops-hw3
make env          # создаёт .env со случайными секретами (существующий .env не трогает)
# в .env указать LLM_BASE_URL и LLM_API_KEY своей модели
make up           # сборка и запуск, первый старт скачивает multilingual-e5-large (~2,2 ГБ) в том models
make seed         # индексирует корпус и загружает начальное состояние NimbusDesk
make health       # приложение и зависимости, отдельной строкой доступность LLM
make test         # автотесты на имитаторе LLM, без платных вызовов и без GPU
make eval CONFIG=baseline                 # оценка с настоящей моделью, результаты в results/eval/
make load CONFIG=baseline CONCURRENCY=4   # нагрузка, результаты в results/load/
make down         # остановить, данные остаются в томах
make clean        # удалить данные этого проекта (см. ниже)
```

| Команда | Что делает |
|---|---|
| `make up` | собирает образ, поднимает postgres, qdrant, phoenix, domain, app и ждёт healthcheck. Данные в именованных томах сохраняются |
| `make health` | `/health/deps` приложения: postgres, qdrant, domain, версия индекса. Отдельной строкой LLM (`/models` провайдера) и Phoenix |
| `make seed` | индексация `data/knowledge.jsonl` и загрузка `service_state.json` в пространство `default`. Повтор не создаёт дубликатов: id фрагмента `document:vN:cK`, upsert. Созданные позже обращения не трогаются |
| `make test` | pytest внутри контейнера: приложение, домен и имитатор LLM поднимаются в процессе теста, Postgres и Qdrant берутся из compose, но в отдельных схемах и коллекциях с уникальным префиксом, которые удаляются в конце |
| `make eval CONFIG=x` | `data/cases_eval.jsonl` и `data/custom/cases_custom.jsonl`, по 2 попытки, каждый сценарий в новом изолированном пространстве |
| `make load CONFIG=x CONCURRENCY=n` | прогрев, затем 30 запросов фиксированной смеси при параллелизме n |
| `make down` | `docker compose down` без `-v`: контейнеры удаляются, тома остаются |
| `make clean` | `docker compose down -v` для проекта `nimbus-hw3` и удаление собранного образа |

Что удаляет `make clean`: все диалоги, память, предложения и запросы (база `agent`), обращения NimbusDesk (база `domain`), векторные индексы Qdrant, трассы Phoenix и JSONL-спаны, кэш модели эмбеддингов. Затрагиваются только тома проекта `nimbus-hw3`. Папка `results/` с сохранёнными результатами и веса LLM остаются.

## Модель

Агенту нужен OpenAI-совместимый `/v1/chat/completions` с потоковой выдачей (`stream: true`, `stream_options.include_usage`), штатным вызовом инструментов (`tools`, `tool_calls` в потоке) и контекстом не меньше 8 тыс. токенов. Модель задаётся в `configs/*.yaml` (`llm.model`), адрес и ключ в `.env` (`LLM_BASE_URL`, `LLM_API_KEY`). Ключ проверяющего передаётся только через окружение, в репозитории ключей нет.

Мы использовали Qwen3-8B в режиме без рассуждений (`chat_template_kwargs.enable_thinking=false`) на vLLM 0.19.1.

Профиль собственного сервера (`docker compose --profile llm up -d vllm`, или `make llm-up`):
- GPU NVIDIA с 24 ГБ свободной памяти и выше (веса bf16 около 16,4 ГБ плюс KV-кэш). Мы запускали на слайсе A100 MIG 3g.40gb с `--gpu-memory-utilization 0.6`.
- Веса Qwen/Qwen3-8B в каталоге `LLM_WEIGHTS_DIR` (по умолчанию `./weights/Qwen3-8B`, скачиваются `huggingface-cli download Qwen/Qwen3-8B --local-dir weights/Qwen3-8B`).
- в `.env`: `LLM_BASE_URL=http://vllm:8000/v1`, `LLM_API_KEY` любой, он же передаётся vLLM как `--api-key`.

Итоговые прогоны на нашем стенде шли на vLLM той же версии из виртуального окружения на хосте (`scripts/run_vllm_host.sh`, приложение обращается к нему через `host.docker.internal:8100`). Профиль `llm` тоже проверен: на GPU с MIG в `.env` задаётся `VLLM_DEVICE=<UUID слайса>`, лог запуска в `results/release/vllm_compose_profile.log`, через него сделаны проверки перед выпуском и запись демонстрации.

Внешний провайдер подойдёт любой с OpenAI-совместимым API и tool calling: указать `LLM_BASE_URL`, `LLM_API_KEY`, а в `LLM_MODEL` его имя модели. Для не-Qwen моделей убрать `extra_body.chat_template_kwargs` из конфигурации.

## API

Аутентификация: `Authorization: Bearer <непрозрачный токен>`. Токены тестовых пользователей лежат в `.env` (`TOKEN_ALICE` и т. д.), сервер сопоставляет их с пользователем, организацией и ролью. Модель никогда не передаёт идентичность.

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/v1/conversations` | новый диалог |
| GET | `/v1/conversations`, `/v1/conversations/{id}/messages` | свои диалоги и история (только завершённые реплики) |
| POST | `/v1/conversations/{id}/messages` | сообщение, ответ потоком SSE, тело `{"text": ..., "idempotency_key": ...}` |
| GET / POST | `/v1/requests/{id}`, `/v1/requests/{id}/cancel` | состояние запроса, отмена |
| GET | `/v1/conversations/{id}/proposals` | предложения обращений в диалоге |
| POST | `/v1/proposals/{id}/confirm` | подтверждение `{"content_sha256": ..., "idempotency_key": ...}` |
| GET / POST / PUT / DELETE | `/v1/memory`, `/v1/memory/{key}` | долговременная память |
| GET | `/health`, `/health/deps` | живость и зависимости |

События SSE: `meta` (request_id, версия конфигурации, trace_id), `status` (этапы: memory, retrieval, llm, llm_retry), `tool_call`, `tool_result`, `proposal`, `delta` (фрагмент текста ответа), в конце ровно одно из `done` или `error` с состоянием, причиной, задержками, токенами и стоимостью. Строки `: keep-alive` раз в секунду нужны, чтобы сервер замечал обрыв соединения. Время до первого текста считается только по первому непустому `delta`.

Состояния запроса: `running`, `completed`, `cancelled`, `failed`, `limited` (лимит шагов, вызовов, токенов или времени).

Клиент: `python -m nimbus.client.cli --user alice chat` (нужен `TOKEN_ALICE` в окружении), команды `/confirm`, `/remember`, `/forget`, `/memory`.

## Конфигурация и версии

- `configs/baseline.yaml`, `configs/candidate.yaml`: модель и параметры генерации, подсказка, поиск, индекс, память, бюджет контекста, лимиты и таймауты. `configs/test_mock.yaml` для тестов.
- `prompts/system_v1.md` и др.: подсказки. `prompts/judge_v1.md`: подсказка судьи.
- В каждый запрос записываются `config_version` (имя и хэш конфигурации, подсказки и схем инструментов), `prompt_version`, `tool_schema_version`, `index_version` (модель эмбеддингов, параметры разбиения и хэш корпуса), `app_version` (git-коммит при сборке) и модель.
- Активная конфигурация задаётся `AGENT_CONFIG` в `.env`. `make release CONFIG=candidate` переключает её с контролируемым перезапуском того же образа, `make rollback` возвращает предыдущую. Диалоги лежат в Postgres и переживают переключение. История переключений: `results/release/history.log`.
- Приложение читает конфигурацию и текст подсказки один раз и держит их в памяти, поэтому правка файла в `configs/` или `prompts/` вступает в силу после перезапуска `app`. Для оценки обе версии доступны одновременно через заголовок `X-Agent-Config` (только вместе с `X-Admin-Token`).

## Проверка перед выпуском

`make release-check CONFIG=x` запускает тесты на имитаторе (секреты не нужны). `make release-check-llm CONFIG=x` дополнительно гоняет компактный набор сценариев на доступ, подтверждение, память и повтор действия с настоящей моделью и применяет правила из `configs/release_gate.yaml`: инварианты, допустимую регрессию относительно baseline на полном eval (сводка `score.py`), задержки и стоимость. `make release CONFIG=x` отказывается переключать версию, если последний результат проверки для неё не разрешает выпуск. `FORCE=1` обходит проверку (например, для демонстрации), `make rollback` не блокируется никогда.

## Демонстрация и трассы

- `make demo` выполняет минимальную демонстрацию из задания и пишет вывод в `results/release/demo_run.log`. Сценарий с ожидаемыми эффектами описан в `reports/DEMO.md`.
- `make traces-import` загружает сохранённые спаны итоговых прогонов (`results/traces/final_eval_spans.jsonl.gz`) в локальный Phoenix, после этого их можно смотреть на http://127.0.0.1:6006 в проекте `nimbus-agent`.

## Результаты

- `results/eval/<config>/<run>/cases.jsonl`: каждая попытка каждого сценария, шаги, инструменты, найденные документы, проверки. Рядом `judgments.jsonl` с оценками судьи.
- `results/summary/*.md|json`: сводные метрики с числителями и знаменателями.
- `results/load/<config>/c<N>_*.jsonl`: все измерения нагрузки, `*_summary.json`: p50/p95, доля успеха, пропускная способность.
- `results/traces/*.json`: экспорт выбранных трасс.
