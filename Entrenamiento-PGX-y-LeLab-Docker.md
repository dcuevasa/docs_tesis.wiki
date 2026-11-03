# Entrenamiento en Lenovo PGX (GB10) y Entorno Dockerizado con LeLab

Este documento registra la arquitectura del entorno de entrenamiento 100% dockerizado sobre la estación de trabajo **Lenovo ThinkStation PGX (NVIDIA GB10 Grace Blackwell)**, la integración de la interfaz web **[`dcuevasa/leLab`](https://github.com/dcuevasa/leLab)**, las soluciones de ingeniería aplicadas y los hiperparámetros validados experimentalmente para **SmolVLA** y **Diffusion Policy**.

---

## 1. Arquitectura de Hardware Asimétrica (Entrenamiento vs. Despliegue)

| Especificación | Estación de Entrenamiento (Lenovo ThinkStation PGX) | Estación de Despliegue Físico (PC Control SO-101) |
| :--- | :--- | :--- |
| **Acelerador GPU** | **NVIDIA GB10 (Grace Blackwell, `sm_121`, CUDA 13.0)** | **NVIDIA RTX 5070 Mobile (8 GB GDDR7 VRAM)** |
| **Memoria** | **128 GB Unified LPDDR5X** (~273 GB/s) | 32 GB DDR5 RAM + **Techo estricto de 8 GB VRAM** |
| **CPU** | 20 núcleos ARMv9 (`aarch64`) | Intel Core Ultra 7 255HX (20 núcleos) + NPU Arrow Lake |
| **Rol Operativo** | Entrenamiento masivo (`batch_size=32`), aumentación offline (SAM 2 / YOLO) y barrido de hiperparámetros. | Inferencia en bucle cerrado en tiempo real a **25–30 Hz** junto con cámaras y detector visual. |

---

## 2. Entorno 100% Dockerizado y Despliegue de `leLab`

Para garantizar aislamiento estricto y reproducibilidad sin modificar el sistema operativo host de la PGX:

1. **Imagen Base (`pgx-lerobot:0.6.1`):**
   * Basada en `nvcr.io/nvidia/pytorch:25.09-py3` (PyTorch `2.9.0a0` compilado nativamente para `sm_121`).
   * Se bloquearon las versiones de PyTorch/Triton/Flash-Attention en `/etc/pip/constraint.txt` para impedir que `pip` o `uv` reemplacen los binarios de NVIDIA por ruedas genéricas de PyPI incompatibles con Blackwell.
   * Se desinstaló `torchcodec` por incompatibilidad ABI en `aarch64`, configurando **PyAV (`video_backend=pyav`)** como decodificador por defecto para flujos AV1/MP4.
2. **Adaptaciones en el Fork [`dcuevasa/leLab`](https://github.com/dcuevasa/leLab):**
   * **Compilación Frontend sin Node en Host:** [`run_docker.sh`](file:///home/sis.virtual.uniandes.edu.co/d.cuevas/Tesis/leLab/run_docker.sh) construye automáticamente el bundle estático React/Vite (`frontend/dist`) empleando un contenedor efímero `node:22-alpine`.
   * **Binding de Red en Contenedor:** Se extendió [`lelab/scripts/lelab.py`](file:///home/sis.virtual.uniandes.edu.co/d.cuevas/Tesis/leLab/lelab/scripts/lelab.py) con soporte para `--host 0.0.0.0` y `--port 8000` (además de variables `LELAB_HOST`/`LELAB_PORT`).
   * **Instalador Automático de Extras (PEP 668):** Se actualizó [`_build_install_cmd`](file:///home/sis.virtual.uniandes.edu.co/d.cuevas/Tesis/leLab/lelab/utils/system.py) para incluir `--break-system-packages` (en `uv`) y `--user` (en `pip`), permitiendo instalar dependencias adicionales como `diffusers` en `/cache/home/.local` desde la interfaz web.
   * **Credenciales Persistentes:** [`pgx-training/docker/run.sh`](file:///home/sis.virtual.uniandes.edu.co/d.cuevas/Tesis/pgx-training/docker/run.sh) inyecta automáticamente `HF_TOKEN`, `HF_USER` (`bendca61`) y `WANDB_API_KEY` (`dcuevasa`) desde `~/.bashrc`.

### Comandos Rápidos de Operación

```bash
# Iniciar LeLab en segundo plano en el puerto 8000
DETACH=1 ~/Tesis/leLab/run_docker.sh

# Reconstruir frontend y reiniciar
DETACH=1 ~/Tesis/leLab/run_docker.sh --rebuild

# Detener el contenedor de LeLab
~/Tesis/leLab/run_docker.sh --stop
```

---

## 3. Hiperparámetros que Funcionaron y Hallazgos Críticos

### A. Hallazgo Crítico: Compatibilidad de Precisión Mixta (`AMP` vs `BFloat16`)

* **En SmolVLA (`smolvla`):** El backbone VLM (`SmolVLM2-500M-Video-Instruct`) se instancia internamente con pesos en **`bfloat16`** (`torch_dtype="bfloat16"`). Si se activa `policy_use_amp = true`, LeRobot habilita el `GradScaler` de `float16` en PyTorch, provocando el error:
  `NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`.
  * **Solución:** Para **SmolVLA**, mantener **`Use Automatic Mixed Precision (AMP) = OFF (false)`**. El modelo ya opera nativamente en `bfloat16` sobre los Tensor Cores de la GB10.
* **En Diffusion Policy (`diffusion`) y ACT (`act`):** Sus pesos base son `float32`.
  * **Solución:** Activar **`Use Automatic Mixed Precision (AMP) = ON (true)`** para acelerar el entrenamiento ~2.5x mediante FP16 Tensor Cores.

---

### B. Tabla Comparativa de Corridas Exitosas en PGX

Ambas políticas fueron entrenadas sobre el dataset podado **`bendca61/so101-surface-transfer-v1-pruned`** (15 episodios, 7,787 frames, acción y estado articular de 6-DoF, sin canales de profundidad ni pose cartesiana redundante):

| Parámetro / Métrica | Corrida 1: **SmolVLA (450M)** | Corrida 2: **Diffusion Policy (~260M)** |
| :--- | :--- | :--- |
| **ID del Job** | `smolvla_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_02-53-40` | `diffusion_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_20-38-40` |
| **`policy_type`** | `smolvla` (`SmolVLM2-500M` + Action Expert 100M) | `diffusion` (CNN / U-Net Denoising Diffusion) |
| **`batch_size`** | **`32`** | **`32`** |
| **`num_workers`** | **`8`** (óptimo para los 20 núcleos ARMv9) | **`8`** |
| **`policy_device`** | `cuda` | `cuda` |
| **`policy_use_amp`** | **`false`** *(ejecuta en `bfloat16` nativo)* | **`true`** *(FP16 Mixed Precision activo)* |
| **`optimizer_type`** | `adamw` (`lr=1e-4` $\rightarrow$ `2.5e-6`, warmup `1000`, decay `30000`) | `adam` (`lr=1e-4`) |
| **`save_freq` / `log_freq`** | Cada `1,000` pasos / Cada `250` pasos | Cada `1,000` pasos / Cada `250` pasos |
| **Pasos Completados** | **38,500 pasos** (38 checkpoints guardados: `001000`–`038000`) | **16,228 pasos** (16 checkpoints guardados: `001000`–`016000`) |
| **Velocidad en GB10** | **~1.24 s/step** | **~0.92 s/step** |
| **Loss Alcanzado** | **`0.011`** (`grad_norm: 0.303`) | **`0.008`** (`grad_norm: 0.182`) |
| **VRAM en Inferencia (RTX 5070)** | ~2.5 GB (cabe holgadamente en 8 GB a 25–30 Hz con *chunking* de 50 pasos) | ~2.0 GB (~20 Hz con DDIM) |
| **Tracking W&B** | [Run `n577b5ld`](https://wandb.ai/dcuevasa-ai/smovla-bendca61-so101-surface-transfer-v1-pruned-test/runs/n577b5ld) | [Run `kj5j09sl`](https://wandb.ai/dcuevasa-ai/diffusion-bendca61-so101-surface-transfer-v1-pruned-test/runs/kj5j09sl) |

---

## 4. Ubicación de Modelos, Checkpoints y Subida a Hugging Face Hub

### A. Almacenamiento Local en el Host
Todos los modelos entrenados desde `leLab` se guardan de forma persistente en el host bajo:
```
~/.cache/pgx-docker/home/.cache/huggingface/lerobot/outputs/train/
```
* **Último checkpoint de SmolVLA (Paso 38,000):**
  `~/.cache/pgx-docker/home/.cache/huggingface/lerobot/outputs/train/smolvla_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_02-53-40/run/checkpoints/last/pretrained_model/`
* **Último checkpoint de Diffusion Policy (Paso 16,000):**
  `~/.cache/pgx-docker/home/.cache/huggingface/lerobot/outputs/train/diffusion_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_20-38-40/run/checkpoints/last/pretrained_model/`

Cada directorio `pretrained_model/` contiene el archivo `model.safetensors`, `config.json`, `train_config.json` y los procesadores de normalización listos para despliegue directo.

### B. Script para Subir Checkpoints a Hugging Face Hub
Se implementó la herramienta [`pgx-training/tools/upload_checkpoint.py`](file:///home/sis.virtual.uniandes.edu.co/d.cuevas/Tesis/pgx-training/tools/upload_checkpoint.py) para publicar cualquier checkpoint específico o el historial completo en Hugging Face Hub:

```bash
# Subir el último checkpoint de una corrida específica
~/Tesis/pgx-training/docker/run.sh python3 /workspace/pgx-training/tools/upload_checkpoint.py \
    --run_dir /cache/home/.cache/huggingface/lerobot/outputs/train/smolvla_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_02-53-40/run \
    --repo_id bendca61/smolvla-so101-surface-transfer \
    --step 38000

# Subir todos los checkpoints intermedios (001000..last)
~/Tesis/pgx-training/docker/run.sh python3 /workspace/pgx-training/tools/upload_checkpoint.py \
    --run_dir /cache/home/.cache/huggingface/lerobot/outputs/train/diffusion_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_20-38-40/run \
    --repo_id bendca61/diffusion-so101-surface-transfer \
    --all-checkpoints
```
