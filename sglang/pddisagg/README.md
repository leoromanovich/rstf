# GLM-5.3 NVFP4: запуск на двух HGX B300

Обновлено: 17 ноября 2026. Комплект включает prefill, decode, SMG и общий Mooncake Store с RAM/NVMe offloading. На каждой ноде: 8 B300 и 3 TB RAM; между нодами — InfiniBand. NVMe-диски каждой ноды объединяются на хосте в один большой RAID-том с filesystem; пример mountpoint — `/mnt/nvme`. Фактические пути, размеры и адреса отмечены комментариями `ADAPT` в YAML.

Получить комплект:

```bash
git clone https://github.com/leoromanovich/rstf.git
cd rstf/sglang/pddisagg
```

Два Compose самодостаточны; их можно скопировать на серверы вместе с `wait-ready.py` и `request.json`.

**Конфиги собраны и проверены статически. Контейнеры, скачанный код и модель здесь не запускались.** Для точного сочетания NVIDIA mixed checkpoint + B300 + 400K + MTP + общий SSD Store требуется короткая аппаратная приёмка из конца документа.

## 1. Что запускается

| Где | Процесс | GPU | TP / attention DP / EP | HTTP / bootstrap |
|---|---|---|---|---|
| Нода A | P0 | 0–3 | 4 / 4 / 4 | 30000 / 8998 |
| Нода A | P1 | 4–7 | 4 / 4 / 4 | 30002 / 8999 |
| Нода B | D | 0–7 | 8 / 8 / 1 | 30000 |
| Нода A | SMG | CPU | видит 8 P + 8 D ranks | 30001; metrics 9234 |
| Нода A | Mooncake master | CPU | общий координатор Store | 50051 |

PP=1, DCP=1, prefill CP выключен. P→D перенос идёт напрямую через Mooncake RDMA. SMG маршрутизирует HTTP. Дополнительный Mooncake Store объединяет RAM/NVMe всех 16 GPU-процессов. Третья нода не требуется.

| Память | На rank | На ноду | В кластере |
|---|---:|---:|---:|
| Локальный HiCache L2, основной KV | 128 GB | 1024 GB | 2048 GB |
| Вклад в общий RAM Store | 64 GiB | 512 GiB | 1 TiB |
| Лимит SSD Store на едином RAID-томе | 1 TB | 8 TB | 16 TB |

GB/TB — десятичные единицы; GiB/TiB — двоичные. Основные RAM-пулы занимают около 1.574 TB на ноду. Дополнительно нужны DSA indexer/MTP pools, загрузка весов, буферы и ОС. На A P0 и P1 получают по 4 TB SSD-кэша на одном локальном RAID-томе. На B все восемь D-ranks используют один локальный RAID-том с бюджетом до 8 TB. Полезная ёмкость filesystem должна покрывать эти лимиты, kernel cache, прочие данные и запас свободного места. Полезная ёмкость ниже суммы физических бюджетов из-за метаданных и копий страниц.

400000 — суммарный предел входа, размышления и ответа. Активный KV находится в GPU. Общий Store хранит выгруженные префиксы и завершённые сессии. Число одновременно активных 400K-запросов ограничивает HBM.

## 2. Файлы и закреплённые версии

- [compose.prefill.yaml](compose.prefill.yaml) — для ноды A: Store master, P0, P1 и SMG.
- [compose.decode.yaml](compose.decode.yaml) — для ноды B: D8 с одним общим каталогом на локальном RAID-томе.
- [wait-ready.py](wait-ready.py) — ожидание HTTP готовности; использует стандартную библиотеку Python.
- [request.json](request.json) — короткий тестовый запрос без ID диалога.

Все IP, пути, образы, environment, команды SGLang и JSON Mooncake указаны прямо внутри сервисов. Комментарии `ADAPT` и `ADAPT RAID` обозначают места для настройки на боевых машинах. `.env`, anchors, merge keys и генераторы отсутствуют. Каждый Compose запускается самостоятельно; флаги `--profile` не нужны. Прежний монолитный `compose.yaml` заменён двумя файлами. Значение `name: glm53-pd` сохранено для существующего project на каждом хосте.

Команды оформлены как `command: >-`: каждый флаг и его значения находятся на одной строке. JSON передаётся одним аргументом в одинарных кавычках. Комментарии расположены перед блоком команды.

Публикуемый restart policy — `unless-stopped`. Для локального эксперимента можно временно поставить `restart: "no"`. Автоматическое восстановление не заменяет readiness и проверку связности Store.

Этот каталог переносит согласованный двухузловой профиль с RAM + SSD offloading. Адреса и пути явно повторяются в двух самостоятельных файлах, чтобы их можно было адаптировать на каждом хосте. Host networking нужен RDMA и динамическим служебным endpoints; второй P-worker на A использует HTTP30002. Размышление по умолчанию — `high`: GLM-5.3 преобразует `medium` в `max`. Метрики доступны на указанных endpoints; Collector/OTLP в этот комплект не включён. Полноценного GPU-прогона этого профиля здесь не было.

Модель: `nvidia/GLM-5.3-NVFP4`, revision `e3b8f9f2fad29727dfa95e766c5cac18ea1414bf`. Оба хоста монтируют одинаковый snapshot как `/model`. Квантование определяется из checkpoint; ожидается `modelopt_mixed`. Принудительные `modelopt_fp4` и draft quantization отсутствуют.

Движок: `lmsysorg/sglang:v0.5.23@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`. SMG: `lightseekorg/smg:1.15.0`. В SGLang .23 CI закреплён Mooncake `0.3.13.post1` CUDA13. Master берётся из того же SGLang image. При вводе проверить фактическую версию wheel в image; master/client должны совпадать.

Для SMG закреплён release tag. После первого pull команда ниже сохраняет digest в `image-digests.txt`; при необходимости заменить `image` сервиса `smg` на полученный `name@sha256:...`.

## 3. Подготовка хостов и сети

Нужны Linux, Docker Engine с Compose v2, NVIDIA Container Toolkit и готовые драйверы HGX/NVSwitch/InfiniBand. Драйвер должен поддерживать B300 и CUDA13 image. Для CUDA13.x минимальная ветка CUDA compatibility — R580; дополнительно соблюдать требования OEM к конкретному HGX. Установка драйверов зависит от образа ОС сервера.

На **обоих хостах**, из обычного shell:

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv
nvidia-smi topo -m
ibv_devices
ibv_devinfo
ibstat
rdma link show
ls -l /dev/infiniband
free -h
df -hT
docker version
docker compose version
nvidia-ctk --version
```

Требуется восемь доступных B300 на хост, работающая NVSwitch fabric, `ACTIVE` на выбранных IB-портах, InfiniBand Subnet Manager и доступный GPUDirect RDMA через DMA-BUF либо peermem. Наличие модуля `nvidia_peermem` само по себе не обязательно для DMA-BUF.

Если NVIDIA Container Toolkit уже установлен, но ещё не подключён к Docker, выполнить в согласованное окно обслуживания:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Настройка изменяет конфигурацию Docker; перезапуск может затронуть другие контейнеры. Если runtime уже работает, этот шаг пропустить.

Адреса `192.168.10.11` (A) и `192.168.10.12` (B) относятся к служебной TCP/IP-сети. Подходит Ethernet либо готовый IPoIB. RDMA использует отдельные HCA-настройки. Между доверенными адресами двух серверов обеспечить TCP-связность, включая динамические RPC/ZMQ/Transfer Engine endpoints. Фиксированные порты: A 30000/30002, 8998/8999, 50051; B 30000. Клиенты обращаются к A:30001; мониторинг — к API `/metrics` и A:9234.

Конфиг рассчитан на закрытый backend-сегмент. Фильтрацию межузлового трафика и доступ клиента настроить в существующей сети; команды отключения firewall в комплект не входят.

## 4. Настроить прямые значения и перенести комплект

На своей машине клонировать репозиторий либо взять эту папку. Настроить YAML для каждого хоста:

```bash
vi compose.prefill.yaml
vi compose.decode.yaml
docker compose -f compose.prefill.yaml config --quiet
docker compose -f compose.decode.yaml config --quiet
```

| Маркер / пример | Что адаптировать |
|---|---|
| `192.168.10.11` | Private IP A: P0/P1, SMG, master address, HTTP/health endpoints |
| `192.168.10.12` | Private IP B: D и decode URL в SMG на A |
| `/srv/models/GLM-5.3-NVFP4/<revision>` | Полный самостоятельный snapshot на каждом хосте |
| `ADAPT RAID`, `/mnt/nvme` | Реальная точка монтирования единого локального RAID-тома |
| `source` kernel-cache mount | Постоянный каталог скомпилированных kernels на NVMe |
| `mlx5_0..7` | Активные HCA из `ibv_devices`, с учётом GPU/HCA topology |
| `device_ids` | Индексы или UUID фактически выделяемых GPU |
| Три SSD-лимита `1000000000000` | Байты на client; суммировать все восемь clients на общем RAID-томе |
| `--hicache-size 128`, `global_segment_size: 64gb` | RAM на rank; учитывать все восемь ranks на хосте |

Адрес A также задан в inline JSON `master_server_address` на B. Адрес B также задан в `smg.command` в `compose.prefill.yaml` на A. При смене IP заменить все его вхождения, включая healthchecks.

Host-пути менять в `volumes.source`. Логические пути `target` и `ssd_offload_path` можно сохранить. Каждому engine достаточно одного bind mount каталога Store; отдельные role/rank-каталоги создаёт SGLang. Для P1 физические GPU4–7 видны внутри контейнера как CUDA0–3. Пример HCA не устанавливает наличие восьми сетевых адаптеров у вашего HGX.

Передать комплект на оба хоста; заменить SSH user и адреса:

```bash
cd ..
scp -r pddisagg user@192.168.10.11:~/
scp -r pddisagg user@192.168.10.12:~/
```

Далее выполнять команды из `~/pddisagg` на указанном сервере. На A используется только `compose.prefill.yaml`, на B — только `compose.decode.yaml`.

```bash
cd ~/pddisagg
```

## 5. Скачать один snapshot на каждый хост

На A и B создать каталог модели. Подставить фактический путь из соответствующего Compose:

```bash
sudo mkdir -p /srv/models/GLM-5.3-NVFP4/e3b8f9f2fad29727dfa95e766c5cac18ea1414bf
sudo chown "$(id -u):$(id -g)" /srv/models/GLM-5.3-NVFP4/e3b8f9f2fad29727dfa95e766c5cac18ea1414bf
python3 -m venv .hf-tools
.hf-tools/bin/python -m pip install --upgrade huggingface_hub
.hf-tools/bin/hf download nvidia/GLM-5.3-NVFP4 \
  --revision e3b8f9f2fad29727dfa95e766c5cac18ea1414bf \
  --local-dir /srv/models/GLM-5.3-NVFP4/e3b8f9f2fad29727dfa95e766c5cac18ea1414bf
```

Snapshot включает tokenizer, target weights и native MTP weights. Контейнеры используют offline-режим. Если полный snapshot уже проверен, повторная загрузка не требуется. HF cache `snapshots/<revision>` со ссылками на внешние `../../blobs` нельзя монтировать отдельно. `--local-dir` создаёт самостоятельное локальное размещение.

### Один большой NVMe/RAID-том: подготовка

На каждой HGX подготовить на хосте RAID-том, filesystem и постоянную точку монтирования. В примере это `/mnt/nvme`. Состав RAID и его уровень выбираются при подготовке Linux-хоста. Compose получает обычный каталог готового filesystem.

Полезную ёмкость считать после RAID и форматирования. Стартовые лимиты Store — 1 TB на каждый из восьми clients, до 8 TB на ноду. Для меньшего тома уменьшить все три SSD-лимита каждого engine. Дополнительно оставить место под filesystem, kernel cache, прочие данные и свободный запас. Формула бюджета: `8 × лимит_client + прочие_данные + запас ≤ полезная_ёмкость_тома`.

На обоих хостах проверить готовый том. Заменить mountpoint, если он отличается. `set -e` прекращает блок, если том не смонтирован:

```bash
set -e
# ADAPT RAID: постоянный mountpoint готового NVMe RAID/filesystem.
mountpoint -q /mnt/nvme
findmnt -T /mnt/nvme
df -hT /mnt/nvme
# Свободное место в байтах для расчёта лимитов Store.
df -B1 --output=size,used,avail /mnt/nvme
```

После этого на A создать базовые каталоги двух P-workers и kernel cache:

```bash
sudo mkdir -p /mnt/nvme/mooncake/p0 /mnt/nvme/mooncake/p1 /mnt/nvme/mooncake/.kernel-cache
```

На B:

```bash
sudo mkdir -p /mnt/nvme/mooncake/d /mnt/nvme/mooncake/.kernel-cache
```

Получается такая структура на каждом локальном томе:

```text
/mnt/nvme/                         # один готовый RAID/filesystem на хосте
└── mooncake/
    ├── p0/rank_*/                 # только нода A; создаёт SGLang
    ├── p1/rank_*/                 # только нода A; создаёт SGLang
    ├── d/rank_*/                  # только нода B; создаёт SGLang
    └── .kernel-cache/             # постоянный JIT/kernel cache
```

### Как том используется Mooncake Store

В обоих Compose данные монтируются одинаково: host `/mnt/nvme/mooncake` → container `/nvme/mooncake`. Kernel cache монтируется с того же тома в `/root/.cache`. P0, P1 и D используют свои логические базы `/nvme/mooncake/p0`, `/nvme/mooncake/p1` и `/nvme/mooncake/d`.

Каждый SGLang rank запускает embedded Mooncake client. Он подключается к общему master и публикует свои storage-ресурсы; дисковые KV-реплики появляются при offload. SGLang автоматически добавляет приватный суффикс `rank_<attention-DP>_<attention-TP>_<PP>_<CP>`. Все clients используют общий namespace и отдельные каталоги.

На A восемь clients двух P-пулов суммарно получают до 8 TB. На B восемь D-clients также получают до 8 TB. Три env-лимита `1000000000000` заданы **на client**. Дополнительные bind mounts для физических дисков и ranks не нужны.

Изменение набора физических дисков выполняется средствами хостового RAID/filesystem. Пока сохраняется mountpoint, описание Docker mounts остаётся тем же. После изменения полезной ёмкости пересмотреть SSD-квоты; новые env-значения применяются при перезапуске затронутых workers. Сам RAID здесь не создавался, данные не переносились.

После тестового запроса проверить фактический размер кэша:

```bash
# На A:
sudo du -sh /mnt/nvme/mooncake/p0 /mnt/nvme/mooncake/p1
# На B:
sudo du -sh /mnt/nvme/mooncake/d
```

Запись асинхронна; приёмка требует подтверждённых SSD replicas и восстановления с диска. Модель монтируется read-only. Engine containers работают от root. Kernel cache сохраняется на том же RAID-томе между пересозданиями контейнеров и расходует место сверх квот Store.

## 6. Проверить Compose и подготовить образы

На обоих хостах:

```bash
docker compose -f compose.prefill.yaml config --quiet
docker compose -f compose.decode.yaml config --quiet
```

На A:

```bash
docker compose -f compose.prefill.yaml pull
docker image inspect lightseekorg/smg:1.15.0 --format '{{json .RepoDigests}}' > image-digests.txt
```

На B:

```bash
docker compose -f compose.decode.yaml pull
```

Проверить доступ к выделенным GPU без запуска SGLang. Эти команды предназначены для выполнения пользователем на серверах.

На A:

```bash
docker compose -f compose.prefill.yaml run --rm --no-deps --entrypoint nvidia-smi p0 -L
docker compose -f compose.prefill.yaml run --rm --no-deps --entrypoint nvidia-smi p1 -L
```

На B:

```bash
docker compose -f compose.decode.yaml run --rm --no-deps --entrypoint nvidia-smi d -L
docker compose -f compose.decode.yaml run --rm --no-deps --entrypoint sh d \
  -ec 'command -v mooncake_master; python3 -m pip show mooncake-transfer-engine-cuda13'
```

P0/P1 должны видеть по четыре GPU, D — восемь. В image ожидаются `mooncake_master` и Mooncake `0.3.13.post1` CUDA13. Если нужная компонента отсутствует, уточнить состав image до запуска workers. Client/master используют один pinned image. В этом исследовании эти контейнерные команды не выполнялись.

## 7. Порядок запуска

Если предыдущий комплект уже работает, для одной смены routing policy достаточно обновить SMG. После прекращения новых запросов и завершения активных ответов на A выполнить:

```bash
docker compose -f compose.prefill.yaml up -d --no-deps smg
python3 wait-ready.py http://192.168.10.11:30001/readiness
```

Эта команда не пересоздаёт P/D workers. Переход работающих engine containers на новую дисковую раскладку и SSD-квоты выполнить в отдельное окно перезапуска после завершения активных запросов. Имя Docker project сохранено; прежние GPU-группы, модель и compute-параметры сохранены. Ниже приведён полный запуск с нуля.

### A: общий Store и P0/P1

Запускать P-пулы последовательно: это уменьшает пик RAM при загрузке двух копий модели.

```bash
docker compose -f compose.prefill.yaml up -d --wait --wait-timeout 120 store-master
docker compose -f compose.prefill.yaml logs --tail 50 store-master

docker compose -f compose.prefill.yaml up -d p0
python3 wait-ready.py "http://192.168.10.11:30000/ready"

docker compose -f compose.prefill.yaml up -d p1
python3 wait-ready.py "http://192.168.10.11:30002/ready"
```

Master запускается с `--enable_offload=true`. Собственной большой RAM/SSD ему не выделяется: память и диски вносят Store clients внутри GPU-процессов. TCP healthcheck master подтверждает открытый RPC socket; полную работу Store проверяют логи клиентов и восстановление страниц.

### B: decode

После готовности Store на A проверить доступность его RPC с B:

```bash
python3 -c 'import socket; socket.create_connection(("192.168.10.11",50051),10).close()'
```

Затем:

```bash
docker compose -f compose.decode.yaml up -d d
python3 wait-ready.py "http://192.168.10.12:30000/ready"
```

### A: SMG после готовности всех движков

```bash
python3 wait-ready.py "http://192.168.10.12:30000/ready"
docker compose -f compose.prefill.yaml up -d smg
python3 wait-ready.py "http://192.168.10.11:30001/readiness"
curl -fsS "http://192.168.10.11:30001/workers"
```

SMG использует `--dp-aware`, P-policy `cache_aware`, D-policy `cache_aware`. ID диалога и routing-key заголовок не требуются. Клиент передаёт используемую историю на каждом запросе; в текущем HTTP-профиле SMG оценивает совпадение префикса по истории маршрутизации. Фактическую карту всех уровней GPU/RAM/SSD этот режим не подтверждает. В `/workers` должны быть 8 P и 8 D ranks, развернутых из трёх engine URLs. Readiness требует все 8+8. При потере любого rank сервис теряет readiness; для первичного ввода это выбранное строгое поведение.

SMG запускается явно через `python3 -m smg.launch_router`; entrypoint и flags видны в сервисе `smg`. GPU/RDMA устройства шлюзу не нужны. Проверки выполняются через Python: `curl` внутри SMG image отсутствует.

## 8. Запрос, метрики и журналы

На A либо машине клиента с доступом к backend IP:

```bash
curl --fail-with-body --max-time 7200 -N \
  "http://192.168.10.11:30001/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json

curl -fsS "http://192.168.10.11:30000/get_server_info" > p0-server-info.json
curl -fsS "http://192.168.10.11:30002/get_server_info" > p1-server-info.json
curl -fsS "http://192.168.10.12:30000/get_server_info" > d-server-info.json
curl -fsS "http://192.168.10.11:30000/metrics" > p0-metrics.txt
curl -fsS "http://192.168.10.11:30002/metrics" > p1-metrics.txt
curl -fsS "http://192.168.10.12:30000/metrics" > d-metrics.txt
curl -fsS "http://192.168.10.11:9234/metrics" > smg-metrics.txt
```

На A:

```bash
docker compose -f compose.prefill.yaml ps
docker compose -f compose.prefill.yaml logs --tail 200 store-master p0 p1 smg
```

На B:

```bash
docker compose -f compose.decode.yaml ps
docker compose -f compose.decode.yaml logs --tail 200 d
```

Для просмотра в реальном времени добавить `--follow` к `logs`. Клиентский OpenAI-compatible endpoint примера: `http://192.168.10.11:30001/v1`, имя модели `glm53`. Внешний proxy и клиент должны разрешать длительность запроса до выбранного deadline 7200 секунд. Это эксплуатационный запас; он не задаёт прогноз TTFT/скорости.

## 9. Существенные параметры и границы

- **P:** TP4/DPA4/EP4, `flashinfer_trtllm_routed`, A2A `none`, shared-expert fusion выключен. P0/P1 используют разные GPU и HTTP/bootstrap ports. Chunk 16384 при DPA4 нормализуется до 4096/rank. Decode/prefill CUDA graphs на P выключены; overlap schedule на P выключен по donor-профилю.
- **D:** TP8/DPA8/EP1, `flashinfer_cutlass`, native MTP с EAGLE, steps3/topk1/draft4. `EAGLE` — точное имя алгоритма. Отдельные draft model path/quantization override отсутствуют. MTP layout согласован с P.
- **Offloading на D:** decode radix + обычный HiCache, retraction backup `cpu_tensor`. `host_receive_threshold` остаётся стандартным 1, allocation — ранним. Legacy incremental `--disaggregation-decode-enable-offload-kvcache`, `prefill_complete` и unified memory в профиль не входят.
- **Общий Store:** у P4/DPA4 и D8/DPA8 одинаковый storage attention-TP=1, PP1. DP-rank не изолирует MLA keys. Model identity, dtype, page/layout, native MTP/DSA state, namespace и hash/salt должны совпадать. Поэтому master и `extra_backend_tag` одинаковы; SSD base paths различаются.
- **L2/L3:** `write_through`, `direct` + `page_first_direct`, FP8 E4M3/page64. DSA indexer и native draft pools сохраняются вместе с KV. Запись асинхронна. Сразу после ответа backup ещё может выполняться.
- **RDMA:** `MC_FORCE_HCA=1`, `MOONCAKE_PROTOCOL=rdma`. `MC_FORCE_TCP` должен полностью отсутствовать. В Mooncake .3.13.post1 проверяется наличие переменной; даже значение `0` форсирует TCP. Entrypoint `env -u MC_FORCE_TCP` удаляет её перед запуском SGLang, включая возможное значение из image.
- **SSD:** `environment` каждого P/D-сервиса задаёт 1 TB на client, `bucket_storage_backend` и FIFO eviction. Все восемь clients используют один локальный RAID/filesystem с общим бюджетом до 8 TB на ноду. `ssd_offload_path` без этих лимитов не задаёт бюджет. Подкаталоги ranks создаёт адаптер SGLang.
- **Admission:** P `max-running-requests=32` на worker, D=128 на engine. Это верхние ограничения числа запросов. Они не обещают одновременное размещение 32/128 полных 400K-контекстов. После загрузки сверить доступный KV pool каждого владельца последовательности с 400000 и ограничить длинную активную нагрузку по фактической HBM.
- **Состояние кэша:** общий Store предоставляет доступ к страницам. SMG `cache_aware` не получает автоматически точную карту RAM/SSD-копий. Store с единственным master и client-contributed RAM/SSD не имеет в этом комплекте HA. После потери клиента/координатора часть кэша может стать недоступной и потребовать пересчёта.

## 10. Короткая приёмка перед вводом

1. В startup logs подтвердить `modelopt_mixed`, FP8/page64, верные P/D layouts, каждый из 16 Store clients и 64 GiB segment/rank. Проверить реальные HCA и отсутствие принудительного TCP.
2. Проверить размеры target KV, DSA INDEXER и native MTP pools, включая host-side. GPU KV pool каждого rank должен допускать выбранный контекст. Готовность HTTP недостаточна для этой проверки.
3. Завершить короткий запрос и один типичный длинный запрос. Проверить reasoning/tool parsing, RDMA P→D и освобождение памяти после отмены запроса.
4. Сохранить длинный префикс через P0, дождаться L3 backup. Повторить на P1 и другом D-rank; по логам/метрикам подтвердить полный L3 hit и корректное восстановление indexer/MTP. Для этой проверки временно ограничить выбор P в SMG либо использовать его control API; обычный повтор через cache-aware routing часто остаётся на исходном worker и проверяет только локальный кэш.
5. Проверить запись завершённой генерации D и её использование в следующем токенно совпадающем P-префиксе. Сравнить cold/restored ответы при детерминированной генерации и реальную MTP acceptance.
6. Отдельно вытеснить проверяемые страницы из GPU/L2/RAM Store и подтвердить SSD replica read. **Нет SSD fallback warning** и успешное чтение с диска — обязательные признаки. Некоторые версии клиента принимают запуск после повторного setup без SSD; сам факт старта offloading не доказывает.
7. Принять один запрос почти на 400K общего бюджета с запасом под короткий ответ, затем небольшую очередь реальных запросов. Проверить корректное отклонение выхода за лимит. После этого открыть сервис пользователям.

При отказе базового профиля не менять сразу несколько параметров. Для отдельного отказа routed EP4 предусмотрен P fallback EP1 + обычный `flashinfer_trtllm` при прежних двух TP4/DPA4 пулах. Смена cache format требует нового namespace. Неполный D-side restore означает, что требование общего P/D offloading ещё не выполнено.

## 11. Остановка

Сначала закрыть поступление новых запросов и дождаться завершения активных. Затем на A остановить gateway и P-workers, сохранив master до отключения D:

```bash
docker compose -f compose.prefill.yaml stop -t 120 smg
docker compose -f compose.prefill.yaml stop -t 120 p0 p1
```

На B:

```bash
docker compose -f compose.decode.yaml stop -t 120 d
```

Последним на A:

```bash
docker compose -f compose.prefill.yaml stop -t 120 store-master
```

`stop -t 120` — время завершения процесса после прекращения нагрузки; оно не заменяет ожидание длинных активных запросов. Директории модели и SSD-кэша сохраняются. Возможность повторно использовать SSD после полного restart зависит от восстановления метаданных; этот комплект не обещает durable KV persistence между полными остановками.

## 12. Добавление decode-ноды без перезапуска

Проверено 17 ноября 2026 по [Admin API SMG1.15](https://lightseek.org/smg/v1.15.0/reference/api/admin#worker-management). `POST /workers` регистрирует worker во время работы gateway. Существующие SMG, P и D перезапускать не требуется. Активные запросы продолжаются на ранее выбранных workers; новая нода получает новые запросы после регистрации и перехода в `ready`.

Сначала подготовить C по тем же шагам, что B. В копии `compose.decode.yaml` на C заменить адрес B `192.168.10.12` на адрес C `192.168.10.13`. Прежний адрес A `192.168.10.11` сохранить: там общий master. В сервисе `d` скорректировать `--disaggregation-ib-device` и `device_name` по HCA C. Затем запустить `docker compose -f compose.decode.yaml up -d d` и дождаться `/ready`. Файлы на существующих A/B менять для запуска C не требуется.

После готовности нового D выполнить с A:

```bash
python3 wait-ready.py http://192.168.10.13:30000/ready

curl --fail-with-body -X POST http://192.168.10.11:30001/workers \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "url": "http://192.168.10.13:30000",
  "worker_type": "decode",
  "runtime_type": "sglang"
}
JSON

curl -fsS http://192.168.10.11:30001/workers
```

В подготовленном комплекте control-plane auth не настроена. Если в вашей установке она включена, добавить заголовок `Authorization: Bearer <admin-token>`. Для HTTP SGLang `kv_connector` и bootstrap-port D вручную задавать не нужно.

`202 Accepted` подтверждает постановку регистрации в очередь. Из ответа взять `worker_id`, проверить `GET /workers/{worker_id}` и дождаться `ready`; следить за ошибками `job_status`. Существующий `--dp-aware` учитывает восемь attention-DP ranks нового D. Общий Mooncake master принимает его Store clients без перезапуска. Реальные RDMA/Store transfers проверить на тестовом запросе до расширения пользовательской нагрузки.

Стартовый `--decode-min-ready-workers 8` можно оставить: это минимальное число готовых ranks. Добавление второй ноды не требует менять порог. Требование готовности всех 16 ranks — отдельная эксплуатационная политика; в этом комплекте параметр задаётся при запуске SMG.

Регистрация через API не изменяет `compose.prefill.yaml`. Чтобы C вернулась после будущего перезапуска SMG, дополнительно сохранить ещё одну пару `--decode` / `http://<C_IP>:30000` в `smg.command` в `compose.prefill.yaml` на A. Само редактирование файла не требует немедленного перезапуска. Для автоматического сопровождения состава кластера можно отдельно настроить service discovery.

Команды горячей регистрации здесь не отправлялись: серверы пользователя недоступны из рабочей среды. Проверены схема API и порядок действий.

## Источники и проверка комплекта

- [NVIDIA Dynamo donor P4/DPA4 → D8/DPA8](https://github.com/ai-dynamo/dynamo/blob/main/recipes/glm-5.3/sglang/disagg-b200-agentic/deploy.yaml): раскладка, batching, native MTP. Здесь другой checkpoint/image и добавлен общий P/D Store.
- [SGLang v0.5.23 HiCache validation](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/hicache_hook.py), [DSA/MTP host pools](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L2257), [decode HiCache](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/disaggregation/decode_hicache_mixin.py).
- [SGLang Mooncake client configuration](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py), [CI Mooncake version](https://github.com/sgl-project/sglang/blob/v0.5.23/scripts/ci/cuda/ci_install_dependency.sh#L743).
- [SGLang .23: attention-DP rank в storage config](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/cache_controller.py#L744), [приватный SSD rank-каталог](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py#L547).
- [Mooncake .3.13.post1 SSD limits](https://github.com/kvcache-ai/Mooncake/blob/v0.3.13.post1/mooncake-store/src/storage_backend.cpp#L110), [master flags](https://github.com/kvcache-ai/Mooncake/blob/v0.3.13.post1/mooncake-store/src/master.cpp#L176).
- [Mooncake выбор транспорта и MC_FORCE_TCP](https://github.com/kvcache-ai/Mooncake/blob/v0.3.13.post1/mooncake-transfer-engine/src/transfer_engine_impl.cpp#L193).
- [SMG1.15 PD](https://lightseek.org/smg/v1.15.0/getting-started/pd-disaggregation), [configuration](https://lightseek.org/smg/v1.15.0/reference/configuration).
- [CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

На машине подготовки проверены два самостоятельных Compose, разрешение их схемы через `docker compose config`, сохранение полных engine argv и SMG cache_aware policy, а также соответствие восьми clients одному локальному filesystem и суммарным SSD-квотам. Весь пример остаётся без запуска контейнеров и модели. Проверены 53 уникальных имени настроек; release-specific имена и ограничения отдельно сверены с v0.5.23, а DPA discovery — с SMG1.15. Исправлены `MC_FORCE_TCP`, устаревшее имя CUDA graph batch limit и порядок старта master. GPU/контейнерные проверки из раздела 6 не выполнялись. Статическая проверка не заменяет аппаратную приёмку.

## не считать релевантным

- Старый одно-P8 Compose: выбранный запуск использует два P4.
- Принудительный `modelopt_fp4` для другого NVIDIA/RadixArk snapshot.
- Synthetic MTP acceptance и опубликованные tokens/s как гарантию этого запуска.
- Доступность `/ready` как доказательство SSD offloading и cross-DP cache hit.
- Размер общего SSD как ёмкость одновременно активного GPU attention.
