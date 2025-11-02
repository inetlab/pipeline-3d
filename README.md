# 2D → 3D Stereo Video Conversion Pipeline

Конвертация 2D видео в стереоскопическое 3D (Side-by-Side) с использованием depth estimation.

## Возможности

- ⚡ **Оптимизированная производительность**: GPU batching, FP16, параллельная обработка
- 💾 **Streaming режим**: ~5x меньше диска для длинных видео
- 🎯 **Точная depth estimation**: Depth-Anything-V2 или ZoeDepth
- 📊 **Производительность**: ~4.5 мин для 34 сек 4K видео

## Установка

```bash
# Clone repo
git clone <repo-url>
cd 3d-pipeline

# Install dependencies
uv sync

# Download depth model (автоматически при первом запуске)
```

## Использование

### Classic Mode (короткие видео)

```bash
python -m app.main \
  --input data/video.mp4 \
  --output out/video_sbs.mp4 \
  --batch-size 8 \
  --infer-res 1024 \
  --baseline-px 32
```

**Характеристики:**
- Сохраняет все промежуточные файлы
- ~18GB диска для 843 кадров (4K)
- Подходит для видео <5 минут

### Streaming Mode (длинные видео)

```bash
python -m app.main \
  --input data/long_video.mp4 \
  --output out/long_video_sbs.mp4 \
  --streaming \
  --chunk-size 50 \
  --batch-size 8 \
  --infer-res 1024
```

**Характеристики:**
- Пайп в ffmpeg, минимум дисковых операций
- ~3.4GB диска для 843 кадров (только depth maps)
- **~5x меньше места** vs classic mode
- **Фиксированное использование RAM** (не зависит от длины видео)
- Меньше `chunk-size` = меньше RAM, но медленнее

## Параметры

| Параметр | Описание | Дефолт |
|----------|----------|--------|
| `--input` | Входное видео | - |
| `--output` | Выходное SBS видео | - |
| `--streaming` | Streaming mode (меньше диска + фикс RAM) | false |
| `--chunk-size` | Кадров в чанке (streaming), ↓ = меньше RAM | 50 |
| `--batch-size` | Батч для GPU inference | 8 |
| `--infer-res` | Разрешение для inference | 1024 |
| `--baseline-px` | Стерео baseline в пикселях | 32 |
| `--backend` | depth-anything или zoe | depth-anything |
| `--tmp` | Папка для временных файлов | tmp |
| `--no-inpaint` | Пропустить инпейнтинг | false |

## Производительность

### Для 4K видео (843 frames, 3840x2160, 33.7s):

**Время обработки:**
- Frame extraction: ~16s
- Depth estimation: ~53s (GPU batch=8, FP16)
- Right-eye synthesis: ~61s
- SBS packing: ~85s
- Video encoding: ~48s
- **Общее: ~4.5 минуты**

**Использование диска:**

| Режим | 34s видео | 10 мин видео |
|-------|-----------|--------------|
| Classic | 18GB | ~320GB |
| Streaming | 3.4GB | ~100GB |

## Архитектура

### Classic Mode:
```
Video → Extract → [Left frames]
                       ↓
                   Depth maps
                       ↓
                Right-eye synthesis
                       ↓
                  SBS packing
                       ↓
                  Final encode
```

### Streaming Mode:
```
Video → ffmpeg pipe → Chunks → [Depth → Stereo → SBS] → ffmpeg stdin
                         ↓
                  Save depth only
```

## Оптимизации

1. **Depth estimation**:
   - GPU batching с FP16 (2x speedup)
   - Downscaled inference (1024px)
   - Параллельная загрузка/сохранение

2. **Stereo synthesis**:
   - Параллельная обработка cv2.remap (16 threads)
   - Preload данных в RAM

3. **SBS packing**:
   - **Numpy concatenation вместо PIL paste (10x faster!)**
   - Параллельная загрузка/сохранение

## Документация

- [PERFORMANCE_SUMMARY.md](PERFORMANCE_SUMMARY.md) - детальные бенчмарки
- [STREAMING_MODE.md](STREAMING_MODE.md) - руководство по streaming режиму

## Примеры

```bash
# Короткое видео с высоким качеством
python -m app.main -i data/short.mp4 -o out/short_sbs.mp4 \
  --batch-size 8 --infer-res 1024 --baseline-px 48

# Длинное видео с экономией диска и RAM
python -m app.main -i data/long.mp4 -o out/long_sbs.mp4 \
  --streaming --chunk-size 50 --batch-size 8

# Быстрая обработка (меньше качество)
python -m app.main -i data/video.mp4 -o out/video_sbs.mp4 \
  --batch-size 16 --infer-res 512 --baseline-px 24
```

## Требования

- Python 3.10+
- CUDA-совместимый GPU (рекомендуется)
- ffmpeg
- **RAM**:
  - Classic mode: 16GB+ для 4K видео
  - Streaming mode: 8GB+ (фиксированное, не зависит от длины)
- Диск: см. таблицу выше
