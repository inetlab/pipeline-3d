# Video2SBS‑HiEnd (2D → synthetic stereo, SBS) — Quickstart

**Prereqs**: Linux + NVIDIA driver + Docker + nvidia-container-toolkit

```bash
# 1) Clone this folder somewhere (or copy files)
mkdir -p video2sbs-hiend && cd video2sbs-hiend
# (Files from this canvas: docker-compose.yml, Dockerfile, app/main.py)

# 2) Prepare IO folders
mkdir -p data out app

# 3) Put your input video
cp /path/to/your/input.mp4 data/input.mp4

# 4) Build
docker compose build

# 5) Run help
docker compose run --rm stereo python -m app.main --help

# 6) Convert (recommended baseline 24..40 for 1080p)
#    GPU: RTX 3090 (works out-of-the-box); also A100/L4 fine.
docker compose run --rm stereo \
  python -m app.main \
    --input /data/input.mp4 \
    --output /out/output_sbs.mp4 \
    --backend depth-anything \
    --baseline-px 32

# Optional: try ZoeDepth backend
# docker compose run --rm stereo python -m app.main -i /data/input.mp4 -o /out/output_sbs.mp4 --backend zoe --baseline-px 28

# Optional: skip inpainting (faster)
# docker compose run --rm stereo python -m app.main -i /data/input.mp4 -o /out/output_sbs.mp4 --no-inpaint --baseline-px 28
```

## Tips
- Если видны «рваные» границы — уменьшайте `--baseline-px` (например, 20–28).
- Для 4K лучше baseline 40–56 и включённый inpaint.
- Скорость: Depth‑Anything v2 на 3090 даёт приличную скорость; ZoeDepth медленнее.
- Если память заканчивается — добавьте `--no-inpaint` и прогоните в два прохода.

## Выход
- `out/output_sbs.mp4` — стандартный **Side‑by‑Side** (левая половина: левый глаз, правая: синтезированный правый).

## Что внутри
- **Depth‑Anything v2** для карты глубины (или ZoeDepth)
- Сдвиг по глубине → правая камера (backward warping)
- **LaMa** inpainting для закрытия дыр (дезокклюзии)

> Это не «полный NeRF/DynIBaR», но близко к high‑end качеству для 2D→SBS с разумной скоростью и управляемостью. Если нужен **DynIBaR/4D‑методы**, можно расширить этот docker-образ — напиши, добавлю сервис `dynibar`.
