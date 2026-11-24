# Despliegue Físico en RTX 5070 (`SinfonIA`), Diagnóstico y Bitácora Técnica (`2026-10-20` – `2026-11-24`)

Este documento consolida todo el trabajo experimental, depuración de tiempo real, auditoría de datasets, recuperación de telemetría, suavizado de inferencia, **benchmark cuantitativo multi-modelo (`7` políticas Bloque Rojo y `5` políticas `Init-5`)**, y hallazgos empíricos acumulados entre el **20 de octubre y el 24 de noviembre de 2026** sobre la laptop de despliegue físico (**NVIDIA RTX 5070 Mobile, 8 GB VRAM**) en conjunto con la estación de entrenamiento (**NVIDIA RTX 5080, 16 GB VRAM**).

---

## 1. Entorno de Despliegue Físico (`SinfonIA` RTX 5070)

* **Directorio de trabajo:** `/home/sinfonia/Documents/experiments/python_experiments/mujoco_lerobot`
* **GPU / CPU:** NVIDIA RTX 5070 Laptop GPU (`8 GB` GDDR7 VRAM, Blackwell `sm_120`); CPU Intel híbrido de 20 hilos.
* **Brazos SO-101:**
  * **Follower:** `id=follower_arm_test4`, puerto `/dev/ttyACM0` (`so101_follower` para evaluación 6-DoF RGB; `so101_physical_wrapped` con `--robot.enable_ee_pose=true --robot.enable_depth=true` para captura 13D con pose cartesiana y profundidad).
  * **Leader (teleoperación):** `id=leader_arm_test3`, puerto `/dev/ttyACM1`.
* **Cámaras físicas (`640×480 @ 30 FPS`):**
  * **Cenital (`cam_high` / `camera1`):** Intel RealSense D435i, serial firmware **`944622074682`** (en `/dev/v4l/by-id/` figura USB iSerial `934123053647`; `pyrealsense2` usa `944622074682`).
  * **Muñeca (`cam_wrist` / `camera2`):** **Arducam `1080P Low Light UC684`** (`/dev/v4l/by-id/usb-Arducam_Technology_Co.__Ltd._Arducam_1080P_Low_Light_UC684-video-index0`). Los scripts remotos iniciales fijaban `Arducam OV9281 UC599`, por lo que los scripts 5070 implementan fallback automático `UC599 -> UC684`.
* **Stack de Software:** Python `3.12.12` (pyenv `lerobot`), checkout editable de LeRobot (`HEAD = 4e54be13`, formato `v3.0`, codec `libsvtav1`), `torch 2.10.0+cu128`, `numpy 2.2.6`, `Rerun 0.26.2`, `PyAV 15.1.0`.
* **Grounded-SAM `vit_b` nativo en RTX 5070 (`sm_120`):** Compilado desde [`dcuevasa/Grounded-Segment-Anything`](https://github.com/dcuevasa/Grounded-Segment-Anything) (`HEAD = d3ba615`, `native_resolution` 4× más rápido) usando CUDA 12.8 a nivel de usuario (`~/.local/cuda-12.8-redist`) preservando `torch 2.10.0+cu128` y `numpy 2.2.6`. Benchmark en vivo sobre RealSense (`bowl . robot .`): **`~300 ms/frame`** en caliente (`~1.2 s` primer frame), **`3.7 GB`** pico de VRAM.

---

## 2. Protocolo de Captura, Correcciones de Grabación y Curación de Datasets (`2026-10-20` – `2026-10-27`)

### A. Correcciones en Scripts de Captura y Detector
1. **Remapeo de clases COCO en `record_transfer_task.sh`:** `yolov8n.pt` etiqueta tazas como `"cup"`; se añadió `normalize_object_for_detector()` (`mug -> "cup,mug"`, `cellphone -> "cell phone,cellphone"`), se bajó `DETECTOR_CONF` de `0.25` a `0.15` para vista cenital y se corrigió un `AttributeError` en `filter_by_targets` cuando `target_objects` llegaba como `list`.
2. **Bug de canal de profundidad en ceros (`cam_high_depth`):** `DetectedCameraWrapper` no reenviaba `latest_depth_frame` ni `read_depth` hacia `RealSenseCamera`, provocando matrices de profundidad en cero bajo `so101_physical_wrapped`. Se reenviaron ambos atributos y se habilitó `--robot.enable_ee_pose=true --robot.enable_depth=true`.
3. **Grabador limpio sin wrappers (`record_transfer_task.sh`):** Se creó la versión limpia en `scripts/coffee/record_transfer_task.sh` y en `FLAG-Embodied-data/scripts/record_transfer_task.sh` invocando directamente `lerobot_record_physical.py`, con resolución dinámica de token (`$HF_TOKEN` / `hf_token.sh`), corrección de `set_variables.sh` (`sudo -n chmod 666 ... || true` no bloqueante) y herramienta de captura dual `capture_dual_camera.py` (`1280×480` lado a lado).
4. **Corrección de `make_detector()` (`lerobot_vision_detector/detectors/__init__.py`):** Los CLIs siempre pasaban `sam_version=` y `text_threshold=`, rompiendo constructores YOLO (`TypeError`). Se añadió filtrado `kwargs.pop(...)` antes de instanciar detectores no-GSAM (commit `d4811b7`).

### B. Estrategia de Dataset Multi-Objeto y Corrección de Metadatos
* **Diseño experimental (`50 / 100 / 200` episodios):** `6` objetos vistos (`bottle_1`, `mug`, `cellphone`, `bowl`, `book`, `remote`), `2` *holdouts* zero-shot (`wine glass`, `bottle_2`), `6` pares dirigidos entre `{pink, yellow, blue}`, rotación de layouts (`A/B/C`) para evitar memorización cartesiana, variaciones de pose (`±3 cm`) y orientación (`0°, 45°, 90°, -45°, 180°, 270°`), y pausas de `0.3 s` entre agarre/traslado/colocación para soportar partición futura con `split_dataset.py`.
* **Reetiquetado del Episodio 7 en Hub (`2026-10-24`):** En [`bendca61/so101-surface-transfer-v1`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1), el episodio `7` (`829` frames) figuraba erróneamente como `yellow -> blue` (`task_index: 5`) en lugar de `yellow -> pink` (`task_index: 1`). Se corrigieron `data/chunk-000/file-007.parquet`, `meta/episodes/chunk-000/file-007.parquet` y `meta/stats.json` directamente en Hugging Face Hub.
* **Hallazgo crítico sobre tag `v3.0` en `prune_surface_transfer.sh`:** `HfApi().create_tag(..., tag="v3.0", exist_ok=True)` **no mueve** un tag `v3.0` preexistente al sobrescribir un dataset podado; siempre debe ejecutarse `api.delete_tag(...)` antes de `api.create_tag(...)`.

---

## 3. Ingeniería Crítica de Control en Tiempo Real (`30 Hz`) y Recuperación `.rrd` (`2026-11-17` – `2026-11-19`)

### A. Bug #1 — Brazo Congelado por `policy.reset()` Cuadro a Cuadro (`d4811b7`)
* **Síntoma:** Al ejecutar ACT (`bendca61/act-so101-red-block-blue-to-pink`) —y previamente SmolVLA y X-VLA— el robot permanecía inmóvil.
* **Causa raíz:** Cada episodio de entrenamiento comienza con **`21–26` cuadros estacionarios** (mediana `24` frames $\approx 0.8\text{ s}$, movimiento `<2°`), por lo que el movimiento real ocurre en `chunk[30..99]` (`56.86°` en paso 30, `153.01°` en paso 99). Sin embargo, `cli/record.py` llamaba a `record_loop(..., control_time_s=1.0 / fps)` dentro de un `while True`, y `lerobot_record.py` invoca **`policy.reset()`** al entrar a cada `record_loop()`, borrando `chunk[1..99]` en cada fotograma.
* **Solución:** Llamada única `record_loop(..., control_time_s=cfg.dataset.episode_time_s)` por episodio en `cli/record.py`, más importación de `lerobot_record` en `cli/eval_policy.py` para registrar `intelrealsense` en `draccus`. Verificado con `MockRobot` (`223` acciones, excursión `153.85°`; `28` tests OK).

### B. Bug #2 — Caída de `30 Hz` a `6.86 Hz` (`~4.4×` Cámara Lenta) por Contención OpenMP (`f5c89d3`)
* **Síntoma:** `act-so101-red-block-blue-to-pink-overfit-ep0` corría a **`6.86 Hz`** (`146.6 ms/step`) y `eval_act_mug_yellow_to_pink` a `15.87 Hz`, pese a que las cámaras operan a `30.4 Hz` y el bus serial toma `1.06 ms` mediana.
* **Causa raíz:** `predict_action()` ejecutaba `prepare_observation_for_inference()` (`float32 / 255` en CPU sobre ambas imágenes `480×640×3`) en **cada paso** —incluso en los `99/100` pasos encolados en bucle abierto— con `torch.get_num_threads() == 20`. La sincronización OpenMP costaba `35.94 ms` en reposo y colapsaba a `6.86–10.7 Hz` al competir con `org.gnome.Shell.Screencast`, `Rerun` y los 8 hilos PNG de `AsyncImageWriter`.
* **Solución (`lerobot_vision_detector/cli/_runtime.py`):**
  1. `configure_runtime_threads(max_threads=4)`: fija `OMP/MKL/OPENBLAS_NUM_THREADS=4` y `torch.set_num_threads(4)` (`35.94 ms -> 3.39 ms`).
  2. `can_pop_cached_action` + `fast_predict_action_patch`: omite completamente la preparación de imágenes y preprocesador en pasos encolados (`0.04–0.07 ms`).
  3. `prepare_observation_fast`: transfiere `uint8` a CUDA (`non_blocking=True`) y ejecuta permute / `/ 255.0` en GPU (`0.18 ms` mediana, diff `< 6e-8`).
* **Verificación:** `34 passed` en `pytest -v tests/`; benchmark real de 6 s bajo contención sintética de 6 hilos + RealSense + `UC684` + Rerun + `AsyncImageWriter`: subió de `10.69 Hz` a **`~30.0 Hz` sostenidos** (`169` frames en 6 s, `0` avisos de lentitud tras el calentamiento del frame 0).

### C. Bug #3 — Orden de Guardado y Recuperación de `1,785` Frames desde Rerun `.rrd` (`f83c894`)
* En la primera corrida física exitosa a **`~29.9 Hz`** (`1,785` frames en 60 s con `--policy.n_action_steps=25`), `cli/record.py` imprimía `"Episode 1 saved successfully!"` *antes* de llamar a `dataset.save_episode()`, haciendo que `Ctrl+C` interrumpiera el guardado.
* Se corrigió el orden de impresión (`f83c894`) y se **recuperó el episodio completo** extrayendo los `1,785` frames de 12 canales escalares (`observation.state` + `action`, desfase mediano `1.84 ms`) desde `/home/sinfonia/Videos/data.rrd` vía `rr.dataframe.load_recording()` (solo columnas escalares para evitar OOM), emparejados con los PNGs locales, codificados a AV1 (`libsvtav1`) y publicados en [`bendca61/eval-act-so101-red-block-blue-to-pink-v1`](https://huggingface.co/datasets/bendca61/eval-act-so101-red-block-blue-to-pink-v1) (`v3.0`, `17.9 MB`).

---

## 4. Auditorías de Fallos Físicos, Compatibilidad `0.6.1`, Suavizado SmolVLA y Ablación de Cámaras (`2026-11-20` – `2026-11-23`)

### A. Compatibilidad `LeRobot 0.6.1` (Entrenamiento) vs. `4e54be13` (Laptop 5070)
* Los `config.json` guardados por `LeRobot 0.6.1` incluyen `"pretrained_revision": null` (y `compile_model`/`compile_mode` en SmolVLA), que disparan `draccus.utils.DecodingError` en `--policy.path=...` sobre el LeRobot local de la laptop.
* **Workaround estándar en scripts 5070:** invocar siempre `--policy.type=... --policy.pretrained_path=...`. Para ACT `v2` (`chunk_size=50`), `run_red_block_blue_to_pink_act_5070.sh` ahora inspecciona automáticamente `config.json` local/Hub para sincronizar `--policy.chunk_size` y `--policy.n_action_steps` (evitando `RuntimeError: size mismatch` `[1,52,512]` vs `[1,102,512]`).
* **Benchmark de bucle cerrado ACT en RTX 5070:** `ACTConfig(n_action_steps=1, temporal_ensemble_coeff=0.01, use_amp=True)` con `fast_predict_action` corrió a **`6.84 ms` media / `7.02 ms` p95 / `7.68 ms` máx** (presupuesto 30 Hz = `33.3 ms`).

### B. Auditoría Estadística del Dataset `so101-red-block-blue-to-pink-v1-pruned` (`74` Episodios, `24,668` Frames)
Al auditar la falla de agarre de ACT `v1` (`025000`, `n_action_steps=100`, `1` éxito y `15` cierres al aire en 60 s), se cuantificaron las fuentes de varianza del dataset:
* **Duración y punto de agarre:** longitudes `199–856` frames (mediana `294.5`), frame de agarre entre `75` y `321` (mediana `128`), arco de `shoulder_pan` de **`139°`** (`-85.4°..+53.4°`, `std=43.1°`; `wrist_flex std=37.3°`).
* **Pausas muertas y reintentos:** **`12.4%` (`3,059 / 24,668`)** son cuadros quietos (`<0.3°/step`, `1–62` al inicio, `7–56` al final); `9` episodios superan `450` frames (`ep 5, 10, 15, 16, 18, 28, 30, 35, 58`, hasta `856` frames); `18/74` episodios contienen `2` o `3` ciclos de apertura/cierre.
* **Cambio de distribución espacial entre lotes:** `ep 0..50` (`file-000`, rosado abajo / azul arriba) tuvo `shoulder_pan` medio de agarre `-23.5°`, mientras que `ep 51..73` (`file-006`, rosado arriba-izquierda junto al azul) desplazó la media a `+2.7°`.
* **Desajuste de escena en prueba física:** presencia de un tazón blanco distractor no visto y bloque rojo invertido (*hollow side up*) frente a los demos con mesa limpia y *studs up*.

### C. Diagnóstico de Jitter en SmolVLA y Suavizado en Tiempo Real (Opción 1)
* **Rendimiento en RTX 5070:** Benchmark de 50 pasos con `SmolVLA`: `168.62 ms` generación de chunk, `2.00 ms` media en pasos encolados (`187.6 Hz` cómputo efectivo). El aviso `5.5 Hz` (`~180 ms`) aparece únicamente una vez cada `50` pasos durante la inferencia del VLM.
* **Causa raíz del jitter violento en el modelo de `3.38` épocas (`7b7a1221...`):** En el rollout de `1,633` frames, la segunda diferencia articular `d2` alcanzó **`6.46°` media / `14.29°` p95 / `63.45°` máx** (`~65×` mayor que ACT `0.10°`), con saltos en frontera de chunk cada 50 pasos de `12.98°` media / `48.51°` máx (`f=49->50` retrocedió `shoulder_lift -32.5°` por desfase de `38.1°` durante la pausa de `180 ms`). Aumentar `--policy.num_steps=20` no eliminó el ruido (`d2=4.99°`), confirmando subentrenamiento del campo de velocidades *flow matching*.
* **Suavizado Opción 1 implementado en `cli/_runtime.py` (`8/8` tests en `tests/test_cli_runtime.py`):**
  * Activo por defecto en SmolVLA (`LEROBOT_CHUNK_SMOOTH_WINDOW=5`, `LEROBOT_CHUNK_BLEND_STEPS=10`; desactivable poniendo ambos en `0`).
  * Aplica filtro triangular con padding de borde `[1, 2, 3, 2, 1] / 9` sobre cada chunk + mezcla lineal decreciente de `k=10` pasos desde la última acción normalizada `_last_norm_action` (limpiada en `policy.reset()`).
  * **Efecto medido en RTX 5070 sobre `ep 0, f=50` (Ground Truth `d1=1.90°, d2=0.43°`):**
    * `3.38` épocas crudo: `L1 = 6.18°`, `d1 = 3.77°`, `d2 = 4.70°`
    * `11.84` épocas (`035000`, `721cfca2...`) crudo: `L1 = 2.35°`, `d1 = 2.57°`, `d2 = 2.76°`
    * **`11.84` épocas + Opción 1 `(5, 10)`:** **`L1 = 2.32°`, `d1 = 1.95°`, `d2 = 0.49°`** (prácticamente idéntico a la suavidad humana).

### D. Ablación Cuantitativa de Cámaras (`cam_high` vs. `cam_wrist`) en Aproximación de Agarre (`2026-11-23`)
Para diagnosticar por qué la pinza se posiciona correctamente según `cam_high` pero falla por `1–2 cm` en `cam_wrist`, se evaluó la sensibilidad del chunk predicho al intercambiar (`swap`) o anular (`zero`) cada cámara `15` frames (`0.5 s`) antes del cierre del gripper en `10` episodios:

| Modelo | `swap_high` (media / máx) | `swap_wrist` (media / máx) | Razón (`high / wrist`) | `zero_high` | `zero_wrist` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT v2 (`030000`)** | **`11.39°`** / `13.78°` | **`3.08°`** / `5.46°` | **`3.7×` más en `cam_high`** | `11.57°` | `4.72°` |
| **SmolVLA (`035000`)** | **`9.28°`** / `11.37°` | **`3.38°`** / `6.06°` | **`2.7×` más en `cam_high`** | `8.93°` | `5.99°` |
| **Diffusion (`030000`)** | **`10.35°`** / `19.78°` | **`4.37°`** / `13.62°` | **`2.4×` (mayor uso de `cam_wrist`)** | `9.17°` | `3.31°` |

* *(Confirmado que `cam_wrist` entrega RGB sano: `min/max/mean = 0.00/0.97/0.53`, `R-G+G-B = 1.17`.)*
* **Conclusión:** Ambos modelos aprenden un atajo visual hacia `cam_high + observation.state` (~80% del episodio `cam_wrist` solo ve fondo). Para forzar servovisual fino con `cam_wrist`: (1) reducir `--policy.n_action_steps` a `15–20` en inferencia, (2) evaluar **Diffusion Policy** con encoders ResNet18 + SpatialSoftmax separados por cámara (`09_train_diffusion_red_block.sh`), (3) aplicar *dropout* aleatorio de `cam_high` (~25–35%) y/o `RandomAffine` solo en `cam_high` + `--policy.train_expert_only=false` en futuros reentrenamientos, y (4) añadir `10–15` demos cortos de recuperación empezando `2–4 cm` descentrado.

---

## 5. Inventario Maestro de Datasets, Modelos y Sincronización Pendiente

### A. Datasets Publicados (`v3.0`, Hugging Face Hub)
| Dataset Repo ID | Modalidades | Tamaño / Notas |
| :--- | :--- | :--- |
| [`bendca61/so101-surface-transfer-v1`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1) | RGB-D + 13D state | `54` eps, `22,616` frames, `35` tareas (Ep 7 reetiquetado `yellow->pink`) |
| [`bendca61/so101-surface-transfer-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-pruned) | 6-DoF RGB (`cam_high`, `cam_wrist`) | `54` eps, `22,616` frames, `35` tareas |
| [`bendca61/so101-surface-transfer-v1-gsam-obscure`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure) | GSAM `obscure` full-ep en `cam_high` | `54` eps, `22,616` frames |
| [`bendca61/so101-surface-transfer-v1-gsam-obscure-init5`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure-init5) | GSAM `obscure` frames `0..4`, crudo `5+` | `54` eps, `22,616` frames, `9` rutas de color normalizadas |
| [`bendca61/so101-red-block-blue-to-pink-v1`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1) | RGB-D + 13D state | `74` eps, `24,668` frames (`1` tarea) |
| [`bendca61/so101-red-block-blue-to-pink-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1-pruned) | 6-DoF RGB (`cam_high`, `cam_wrist`) | `74` eps, `24,668` frames (`1` tarea) |
| [`bendca61/so101-surface-transfer-and-red-block-mix-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-and-red-block-mix-pruned) | Mezcla podada 6-DoF sin máscaras | **`128` eps, `47,284` frames, `36` tareas** |
| [`bendca61/eval-act-so101-red-block-blue-to-pink-v1`](https://huggingface.co/datasets/bendca61/eval-act-so101-red-block-blue-to-pink-v1) | Rollout físico recuperado (`30 Hz`) | `1` ep, `1,785` frames (`17.9 MB`, recuperado de `.rrd`) |

### B. Pendientes de Sincronización en la Laptop RTX 5070 (`SinfonIA`)
* **Push bloqueado en `lerobot-vision-detector`:** La laptop tiene `3` commits locales (`d4811b7`, `f5c89d3`, `f83c894`) más cambios sin commitear en `_runtime.py`, `tests/test_cli_runtime.py`, `run_red_block_blue_to_pink_act_5070.sh` y `run_red_block_blue_to_pink_smolvla_5070.sh` (y el script sin rastrear `run_smolvla_5070_surface_transfer_raw.sh`). El push falló con HTTP `403` por credenciales HTTPS cacheadas de `CamMV` en lugar de `dcuevasa`; debe hacerse commit, correr `pytest -v tests/` y empujar usando SSH/token de `dcuevasa`.
* **Pruebas físicas abiertas en SO-101 (mesa limpia, bloque rojo *studs up* + transferencia multi-objeto):**
  1. **X-VLA Especialista Bloque Rojo (`bendca61/xvla-so101-red-block-blue-to-pink`, `2696fe93...`, `020000`, `chunk=30`)** — **Prioridad #1 en bloque rojo** (`1.95°` pre-grasp, `38.9%–39.7%` uso de `cam_wrist`): `./scripts/run_red_block_blue_to_pink_xvla_5070.sh` (y prueba A/B con `--policy.n_action_steps=15`).
  2. **SmolVLA Mixto 11.84 ep (`bendca61/smolvla-so101-surface-transfer-and-red-block-mix`, `721cfca2...`) vs. Especialista VLM Descongelado 16.22 ep (`bendca61/smolvla-so101-red-block-blue-to-pink-vlm`, `85b7b356...`):** `./scripts/run_red_block_blue_to_pink_smolvla_5070.sh` y `./scripts/run_red_block_blue_to_pink_smolvla_vlm_5070.sh`.
  3. **Diffusion Policy (`bendca61/diffusion-so101-red-block-blue-to-pink`, `079d2db2...`, `DDIM 16 steps`)** con horizonte corto para suprimir deriva de largo plazo: `./scripts/run_red_block_blue_to_pink_diffusion_5070.sh --policy.n_action_steps=16`.
  4. **ACT `v2` (`6a9aca73...`, `chunk=50`)**: `./scripts/run_red_block_blue_to_pink_act_5070.sh --policy.n_action_steps=15`.
  5. **Modelos `Init-5` Convergidos (transferencia multi-objeto con máscara GSAM primeros 5 cuadros):** `./scripts/run_masked_color_transfer_xvla_5070.sh` (`a734b632...`, `015000`, `2.21°`) y `./scripts/run_masked_color_transfer_smolvla_5070.sh` (`e7281c1e...`, `020000`, `2.35°`).

*(Todos los scripts RTX 5070 ya integran el fallback automático de cámara de muñeca `UC599 -> UC684` en `lerobot-vision-detector/scripts/` y `scripts_lerobot/sinfonia/`.)*

---

## 6. Benchmark Cuantitativo Multi-Modelo, Telemetría Física y Protocolo de Laboratorio (`2026-11-24`)

Mediante [`rtx-training/tools/evaluate_policy_benchmark.py`](file:///home/dcuevas/Documentos/Tesis/rtx-training/tools/evaluate_policy_benchmark.py) se evaluaron uniformemente en RTX 5080 las **7 políticas de Bloque Rojo** (`24` episodios estratificados entre Lote 1 `0..50` y Lote 2 `51..73` + ablación multi-fase sobre `12` episodios) y las **5 políticas `Init-5` de Transferencia Multi-Objeto** (`18` episodios + ablación sobre `10` episodios).

### A. Comparativa Global, Fases Críticas y 6-DoF — Bloque Rojo (`24` Episodios)

| Política (`H`) | Chunk L1 (media / med / p90) | `step0` L1 | Pre-Grasp (`t-15`) | Distal Muñeca | Error Timing Cierre | Tasa Freeze | Latencia (5080) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XVLA_Spec_13.0ep`** (`xvla`, `30`) | **`2.85°`** / `2.09°` / `4.68°` | `1.88°` | **`1.95°`** | `1.54°` | `3.0 f` | `4.2%` | `42.6 ms` |
| **`ACT_v2_chunk50`** (`act`, `50`) | `2.90°` / `2.81°` / **`3.78°`** | `2.37°` | `2.97°` | `2.99°` | **`2.5 f`** | **`0.0%`** | **`6.6 ms`** |
| **`SmolVLA_Mix_11.8ep`** (`smolvla`, `50`) | `3.22°` / `2.23°` / `7.15°` | **`1.60°`** | `2.02°` | `1.84°` | `2.8 f` | **`0.0%`** | `101.2 ms` |
| **`ACT_v1_chunk100`** (`act`, `50`) | `3.24°` / `2.75°` / `5.01°` | `2.45°` | `2.69°` | `2.60°` | `3.0 f` | `0.0%` | `6.4 ms` |
| **`SmolVLA_Spec_VLM_16.2ep`** (`smolvla`, `50`) | `3.37°` / `2.79°` / `5.43°` | `2.22°` | `2.36°` | `2.09°` | `3.3 f` | **`0.0%`** | `100.9 ms` |
| **`Diffusion_DDIM16`** (`diffusion`, `32`) | `3.44°` / **`2.01°`** / `8.16°` | `1.85°` | `2.23°` | **`1.32°`** | `4.6 f` | `4.2%` | `89.8 ms` |
| **`SmolVLA_Mix_3.4ep`** *(subentrenado)* | `5.31°` / `4.87°` / `7.81°` | `2.98°` | `4.19°` | `3.50°` | `5.0 f` | `0.0%` | `101.0 ms` |

| Política | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` | `gripper` | Batch 1 / Batch 2 | Brillo `+25%` / `-25%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XVLA_Spec_13.0ep`** | **`1.99°`** | `4.60°` | **`3.57°`** | **`3.32°`** | **`1.47°`** | `2.15°` | `2.97°` / **`2.57°`** | `1.86°` / `2.00°` |
| **`ACT_v2_chunk50`** | `2.93°` | **`3.65°`** | `3.56°` | `3.62°` | `2.18°` | **`1.46°`** | `2.95°` / `2.78°` | `3.08°` / `3.16°` |
| **`SmolVLA_Mix_11.8ep`** | `2.58°` | `5.10°` | `4.00°` | `3.41°` | `1.92°` | `2.32°` | `3.24°` / `3.17°` | `2.11°` / `1.96°` |
| **`SmolVLA_Spec_VLM_16.2ep`** | `2.63°` | `5.06°` | `4.33°` | `3.78°` | `2.09°` | `2.34°` | `3.24°` / `3.69°` | `2.31°` / `2.44°` |
| **`Diffusion_DDIM16`** | `2.39°` | `5.35°` | `3.89°` | `4.09°` | `1.85°` | `3.06°` | `3.46°` / `3.38°` | `2.31°` / `2.43°` |

### B. Suavidad, Salto en Frontera (`k=20`), Deriva en Horizonte Abierto y Uso Real de `cam_wrist`

| Política | GT `d2` | Crudo `d1 / d2 / d3` | Opt-1 `d1 / d2` | Salto Frontera Crudo / Opt-1 | Horizonte `k=1 -> 15 -> 30` | Transit Wrist % | Pre-Grasp Wrist % (`h/w`) | Grasp Wrist % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XVLA_Spec_13.0ep`** | `0.24` | `0.85 / 0.40 / 0.68` | `0.81 / 0.16` | `2.07°` / **`0.19°`** | `1.88° -> 2.32° -> 2.85°` | **`34.8%`** | **`38.9%`** (`1.57×`) | **`39.7%`** |
| **`Diffusion_DDIM16`** | `0.24` | `0.89 / 0.25 / 0.32` | `0.84 / 0.14` | `1.97°` / `0.18°` | `1.85° -> 3.06° -> 3.42°` | `17.8%` | `32.5%` (`2.08×`) | `27.4%` |
| **`SmolVLA_Spec_VLM_16.2ep`** | `0.21` | `1.40 / 1.73 / 3.09` | `0.91 / 0.29` | `2.70°` / `0.24°` | `2.22° -> 3.00° -> 3.40°` | `29.9%` | `27.9%` (`2.59×`) | `24.9%` |
| **`SmolVLA_Mix_11.8ep`** | `0.21` | `1.12 / 1.01 / 1.75` | `0.89 / 0.22` | `2.23°` / `0.20°` | `1.60° -> 2.74° -> 3.27°` | `23.1%` | `27.0%` (`2.71×`) | `25.7%` |
| **`ACT_v2_chunk50`** | `0.21` | `0.92 / 0.59 / 1.04` | `0.87 / 0.15` | `2.02°` / `0.18°` | `2.37° -> 2.54° -> 2.74°` | `18.9%` | `24.0%` (`3.16×`) | `15.6%` |
| **`ACT_v1_chunk100`** | `0.21` | `0.95 / 0.67 / 1.19` | `0.89 / 0.14` | `2.44°` / `0.23°` | `2.45° -> 3.01° -> 3.27°` | `13.5%` | `13.1%` (`6.65×`) | `10.5%` |

### C. Transferencia Multi-Objeto Enmascarada `Init-5` (`18` Episodios) y Telemetría de Rollout Físico

| Modelo `Init-5` | Chunk L1 (media / med / p90) | `step0` | Pre-Grasp | Distal Muñeca | `d2` Crudo / Opt-1 | Pre-Grasp Wrist % | Grasp Wrist % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ACT_Init5_3.5ep`** | `6.65°` / `6.32°` / `10.17°` | `6.18°` | `6.66°` | `5.47°` | `1.05` / `0.12` | `17.7%` | `22.0%` |
| **`SmolVLA_Init5_1.8ep`** *(antiguo)* | `6.91°` / `6.14°` / `13.68°` | `3.56°` | `5.22°` | `4.27°` | `3.31` / `0.45` | `36.6%` | `42.2%` |
| **`SmolVLA_Init5_14.2ep`** *(nuevo)* | **`2.35°` / `1.75°` / `4.15°`** | **`1.33°`** | `1.71°` | `1.41°` | `1.07` / `0.18` | `21.4%` | `33.8%` |
| **`XVLA_Init5_1.8ep`** *(antiguo)* | `4.98°` / `4.89°` / `9.07°` | `4.08°` | `4.14°` | `2.96°` | `0.35` / `0.08` | `40.9%` | `48.7%` |
| **`XVLA_Init5_10.6ep`** *(nuevo)* | **`2.21°` / `1.64°` / `3.16°`** | `1.46°` | **`1.37°`** | **`1.19°`** | **`0.28`** / `0.10` | **`33.3%`** | **`41.6%`** |

* **Telemetría del Rollout Físico (`bendca61/eval-act-so101-red-block-blue-to-pink-v1`, `1,785` frames en `59.5 s`):** Frecuencia real sostenida en **`30.00 Hz`** (`dt p95 = 33.3 ms`). Sin embargo, el **rezago servo medio (`|action - observation.state|`) fue de `5.56°`** — dominado por **`gripper = 16.91°`** y **`shoulder_lift = 7.03°`**, causando que de **`7` cierres comandados por la red solo se materializaran `2` cierres físicos** — unido a que `ACT_v1_chunk100` solo asignaba **`10.5%`** de importancia a `cam_wrist` durante el agarre (`6.65×` dependencia cenital).

### D. Conclusiones Experimentales Clave
1. **X-VLA (0.9B) logra la fusión visuo-motora más equilibrada:** Al procesar ambas vistas (`image` + `image2`) dentro de Florence-2 y adaptar con 32 *soft prompts* + DiT de 24 capas, alcanza **el menor error global (`2.85°` en Bloque Rojo; `2.21°` en `Init-5`), menor error pre-grasp (`1.95°` / `1.37°`) y la mayor dependencia real de `cam_wrist` (`38.9%–39.7%` y `41.6%`)**, prácticamente eliminando el atajo cenital.
2. **SmolVLA Mixto (11.84 ep) supera al Especialista VLM Descongelado en precisión puntual:** Descongelar SmolLM2 (`306.47M`) elevó ligeramente la atención de muñeca en tránsito (`29.9%` vs `23.1%`) y redujo la cola `p90` (`5.43°` vs `7.15°`), pero el modelo mixto con VLM congelado (`128` eps, `47K` frames) mostró **transferencia positiva multi-tarea** en el experto de *flow matching* (`step0: 1.60° vs 2.22°`, `pregrasp: 2.02° vs 2.36°`, `d2: 1.01 vs 1.73`).
3. **Diffusion Policy (`DDIM-16`) requiere horizonte corto en despliegue (`n_action_steps=12..16`):** Presenta la trayectoria más suave sin filtrado (`d2 = 0.25` vs GT `0.24`), el mejor control distal (`1.32°`) y `32.5%` de peso en `cam_wrist`, pero acumula deriva si ejecuta los 32 pasos en abierto (`1.85°` en `k=1` $\to$ `3.44°` en `k=32`).
4. **Suavizado Opción 1 (`w=5, k=10`) en `cli/_runtime.py`:** Reduce los saltos de frontera entre chunks en **~10×** en todas las familias (`2.23° -> 0.20°` en SmolVLA Mix; `2.07° -> 0.19°` en X-VLA) manteniendo fidelidad en el paso inicial.

### E. Protocolo Rápido de Pruebas en Laboratorio (08:00 AM en RTX 5070)
En la laptop `SinfonIA`, actualizar primero los repositorios (`git pull`) para traer los scripts con detección automática `UC599 -> UC684` (mesa limpia, bloque rojo *studs up* en zona azul):

```bash
# 1. Principal Bloque Rojo — X-VLA Especialista (mejor pre-grasp 1.95° y 39.7% cam_wrist):
./scripts/run_red_block_blue_to_pink_xvla_5070.sh
#    Variante cerrada (re-planificación cada 0.5 s / 15 frames):
./scripts/run_red_block_blue_to_pink_xvla_5070.sh bendca61/xvla-so101-red-block-blue-to-pink --policy.n_action_steps=15

# 2. A/B Bloque Rojo — SmolVLA Mixto (11.8 ep) vs. Unfrozen-VLM (16.2 ep):
./scripts/run_red_block_blue_to_pink_smolvla_5070.sh blue pink "red block" bendca61/smolvla-so101-surface-transfer-and-red-block-mix --policy.n_action_steps=20
./scripts/run_red_block_blue_to_pink_smolvla_vlm_5070.sh bendca61/smolvla-so101-red-block-blue-to-pink-vlm --policy.n_action_steps=20

# 3. A/B Bloque Rojo — Diffusion Policy (DDIM-16) con horizonte corto:
./scripts/run_red_block_blue_to_pink_diffusion_5070.sh bendca61/diffusion-so101-red-block-blue-to-pink --policy.n_action_steps=16

# 4. Baseline ACT v2 (chunk=50):
./scripts/run_red_block_blue_to_pink_act_5070.sh bendca61/act-so101-red-block-blue-to-pink --policy.n_action_steps=15

# 5. Transferencia Multi-Objeto Enmascarada (GSAM Init-5 convergidos):
./scripts/run_masked_color_transfer_xvla_5070.sh cup pink yellow
./scripts/run_masked_color_transfer_smolvla_5070.sh cup pink yellow
```
