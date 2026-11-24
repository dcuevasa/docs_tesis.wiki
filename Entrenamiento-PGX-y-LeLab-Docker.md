# Entrenamiento Dockerizado: Workstation RTX 5080 (`rtx-training`) vs. Lenovo PGX (`pgx-training`) y LeLab

Este documento registra la arquitectura de entrenamiento **100% dockerizada** (cero instalaciones en el host y sin `sudo`) en las dos estaciones de entrenamiento del proyecto —la **Workstation Desktop NVIDIA GeForce RTX 5080 (`rtx-training`)** y la **Lenovo ThinkStation PGX con NVIDIA GB10 (`pgx-training`)**—, el análisis comparativo de rendimiento entre ambas, la integración de **[`dcuevasa/leLab`](https://github.com/dcuevasa/leLab)**, y los resultados empíricos obtenidos entrenando **ACT (~52M)**, **SmolVLA (450M)**, **X-VLA (879M)** y **Diffusion Policy (~260M)**.

---

## 1. Arquitectura de Hardware y Hallazgo Clave: RTX 5080 vs. Lenovo PGX

| Especificación | **Workstation Principal: RTX 5080 (`rtx-training`)** | **Estación Alternativa: Lenovo PGX (`pgx-training`)** | **PC de Despliegue Físico (Control SO-101)** |
| :--- | :--- | :--- | :--- |
| **Sistema / CPU** | Ubuntu 26.04.1 LTS (`x86_64`) — **Intel Core Ultra 7 265** (20 hilos) | Linux (`aarch64`) — 20 núcleos ARMv9 | Linux (`x86_64`) — Intel Core Ultra 7 255HX (20 núcleos) + NPU |
| **Acelerador GPU** | **NVIDIA GeForce RTX 5080** (`sm_120`, GB203, CUDA 13.2) | **NVIDIA GB10** (Grace Blackwell, `sm_121`, CUDA 13.0) | **NVIDIA RTX 5070 Mobile** (Blackwell) |
| **Memoria GPU** | **16 GB GDDR7 dedicada** (`16,303 MiB`) | **128 GB LPDDR5X unificada** (~273 GB/s) | **8 GB GDDR7 dedicada** (techo estricto) |
| **RAM del Sistema** | **60 GiB DDR5** | Compartida con GPU (128 GB total) | 32 GB DDR5 |
| **Decodificación PyAV** | **`53.9 samples/s`** (1 hilo) / **`86–89 samples/s`** (`8` workers) | `52+ samples/s` (`8` workers) | N/A (cámaras en vivo a 30 FPS) |
| **Velocidad SmolVLA (450M)** | **`~0.09 s/step` (`~11.0 steps/s`, `2.39 GB` VRAM)** | `~1.24 s/step` (`~0.81 steps/s`, `batch_size=32`) | Inferencia en bucle cerrado a **25–30 Hz** (`~2.5 GB` VRAM) |
| **Velocidad X-VLA (879M)** | **`~0.14 s/step` (`~7.05 steps/s`, `6.21 GB` VRAM)** | Soportado en memoria unificada | Inferencia en `bfloat16` (`~3.5–4.5 GB` VRAM) |

### Hallazgo Experimental: ¿Por qué la RTX 5080 es drásticamente más rápida y para qué sirve la PGX?

Al migrar el flujo de trabajo de la **Lenovo ThinkStation PGX (GB10)** a la **Workstation con RTX 5080**, las pruebas empíricas revelaron un contraste fundamental:

1. **La RTX 5080 es ~13.8x más rápida por paso de entrenamiento (`0.09 s/step` vs. `1.24 s/step` en SmolVLA):**
   * Incluso ajustando por el tamaño de lote (`batch_size=8` en RTX 5080 vs. `batch_size=32` en PGX), la RTX 5080 procesa **`~86–89 muestras/segundo`** frente a **`~25.8 muestras/segundo`** en la GB10 (**~3.4x más throughput real de muestras**), completando 20,000 pasos de SmolVLA en **~28 minutos** y 20,000 pasos de X-VLA en **~47 minutos**.
   * **Causa técnica:** La RTX 5080 (`GB203`, `sm_120`) dispone de memoria **GDDR7 dedicada de altísimo ancho de banda** y frecuencias de reloj de escritorio muy superiores, mientras que el superchip GB10 de la PGX comparte un bus **LPDDR5X unificado de ~273 GB/s** entre los 20 núcleos ARM y la GPU (~48.1 TFLOPS BF16).
2. **La Lenovo PGX únicamente es ventajosa cuando se requiere >16 GB de VRAM:**
   * La única ventaja real de la PGX es su **capacidad de memoria unificada de 128 GB**, útil exclusivamente si se pretende hacer *fine-tuning* completo de modelos VLA gigantes (>3B–7B parámetros como $\pi_0$ u OpenVLA sin congelar) o usar `batch_size=64+` que desborden 16 GB.
   * Dado que el objetivo de la tesis son políticas desplegables dentro del **presupuesto estricto de 8 GB de VRAM de la RTX 5070 Mobile** del robot físico, todos los modelos candidatos (**ACT ~52M**, **Diffusion ~260M**, **SmolVLA 450M** con `2.39 GB` de VRAM en entrenamiento, y **X-VLA 879M** con `6.21 GB` de VRAM en entrenamiento) caben con amplísimo margen en los **16 GB de la RTX 5080**, haciendo de la RTX 5080 la plataforma ideal de entrenamiento.

---

## 2. Entorno 100% Dockerizado (`rtx-training` y `pgx-training`) y `leLab`

Para garantizar aislamiento estricto y reproducibilidad en ambas máquinas (**cero paquetes instalados en el host y sin `sudo`**):

1. **Repositorio [`rtx-training`](file:///home/dcuevas/Documentos/Tesis/rtx-training) (Imagen `rtx-lerobot:0.6.1` para `x86_64` / `sm_120`):**
   * Clon adaptado de [`pgx-training`](file:///home/dcuevas/Documentos/Tesis/pgx-training) específicamente para la estación RTX 5080 (`x86_64`, `sm_120`, CUDA 13.2).
   * Basado en `nvcr.io/nvidia/pytorch:25.09-py3` (PyTorch `2.9.0a0+50eac81` con `flash-attn` y `transformer-engine`).
   * Congela el stack NGC en `/etc/pip/constraint.txt`, instala `lerobot[training,smolvla,pi,xvla,peft]==0.6.1`, `ultralytics>=8.3.0`, `sam2` (`TORCH_CUDA_ARCH_LIST="12.0"`), `gradio`, `websockets` y dependencias de Grounded-SAM, y desinstala `torchcodec` para usar **PyAV (`video_backend=pyav`)** de forma consistente.
   * [`rtx-training/docker/run.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/docker/run.sh) detecta automáticamente la raíz del proyecto (`/home/dcuevas/Documentos/Tesis` $\to$ `/workspace`), monta `~/.cache/rtx-docker` en `/cache`, expone la GPU vía CDI (`--device nvidia.com/gpu=all`), ejecuta con el UID:GID del usuario (`--user $(id -u):$(id -g)`) e inyecta `HF_TOKEN`, `HF_USER` y `WANDB_API_KEY` desde `~/.bashrc`.
2. **Compilación de Grounded-SAM dentro de `rtx-lerobot:0.6.1`:**
   * Se descargaron [`groundingdino_swint_ogc.pth`](file:///home/dcuevas/Documentos/Tesis/Grounded-Segment-Anything/groundingdino_swint_ogc.pth) (`662 MB`) y [`sam_vit_b_01ec64.pth`](file:///home/dcuevas/Documentos/Tesis/Grounded-Segment-Anything/sam_vit_b_01ec64.pth) (`358 MB`) en `/home/dcuevas/Documentos/Tesis/Grounded-Segment-Anything/`.
   * Se compiló la extensión C++/CUDA de atención deformable multiescala con `TORCH_CUDA_ARCH_LIST="12.0"`, generando [`_C.cpython-312-x86_64-linux-gnu.so`](file:///home/dcuevas/Documentos/Tesis/Grounded-Segment-Anything/GroundingDINO/groundingdino/_C.cpython-312-x86_64-linux-gnu.so) (`11 MB`).
3. **Alias de Shell ([`~/.bash_aliases`](file:///home/dcuevas/.bash_aliases)) e Integración con `leLab`:**
   * Se adaptaron todos los alias al entorno RTX (`cdtesis`, `cdrtx`, `cdlelab`, `cddocs`, `cdplan`, `cdscripts`, `cdvis`, `cdgsam`, `rtx-sh`, `rtx-run`, `rtx-smoke`, `rtx-prune`, `rtx-augment`, `rtx-sam2-cli`, `rtx-sam2-ui`, `rtx-gsam`, `rtx-overfit`, `rtx-train-act`, `rtx-train-smolvla`, `rtx-train-xvla`, `rtx-upload`, `rtx-help`).
   * El helper `_lelab_run` (`lelab`, `lelab-bg`, `lelab-stop`, `lelab-rebuild`, `lelab-logs`, `lelab-status`) compila automáticamente `leLab/frontend/dist` mediante `node:22-alpine` cuando falta y levanta LeLab en `http://localhost:8000` sobre `rtx-lerobot:0.6.1`.

### Comandos Rápidos de Operación en la Workstation RTX 5080

```bash
# Cargar alias (si no están activos en la sesión actual)
source ~/.bash_aliases

# Verificar entorno, GPU y velocidad de decodificación PyAV (53.9 samples/s)
rtx-smoke

# Iniciar LeLab en segundo plano en http://localhost:8000 y verificar estado
lelab-bg
lelab-status

# Detener el contenedor de LeLab
lelab-stop
```

---

## 3. Hiperparámetros, Hallazgos Técnicos y Corridas de Entrenamiento

### A. Hallazgos Críticos de Configuración en LeRobot `0.6.1`

1. **Etiquetado Obligatorio `v3.0` en Datasets de Hugging Face Hub:**
   * Todo dataset subido a Hugging Face Hub (como `bendca61/so101-surface-transfer-v1-gsam-obscure`) debe tener el tag de versión `v3.0` (`HfApi().create_tag(repo_id, tag="v3.0", repo_type="dataset")`); de lo contrario, `LeRobotDatasetMetadata` aborta con `RuntimeError: Your dataset must be tagged with a codebase version`.
2. **Compatibilidad de Precisión Mixta (`AMP` vs `BFloat16`):**
   * **En SmolVLA (`smolvla`):** `SmolVLM2-500M-Video-Instruct` carga sus pesos nativamente en `bfloat16` (y `SmolVLAConfig` en LeRobot `0.6.1` no acepta la bandera `--policy.dtype=bfloat16` por CLI). Si se activa `--policy.use_amp=true`, PyTorch invoca el `GradScaler` de `float16` sobre tensores `bfloat16`, fallando en el paso 1 con `NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`. **Solución:** usar siempre `--policy.use_amp=false`.
   * **En X-VLA (`xvla`):** `XVLAConfig` sí expone `--policy.dtype=bfloat16`. Al entrenar con `--policy.dtype=bfloat16`, también debe fijarse `--policy.use_amp=false` junto con `--policy.freeze_vision_encoder=true`.
   * **En ACT (`act`) y Diffusion (`diffusion`):** Sus pesos son `float32`, por lo que se debe activar `--policy.use_amp=true`.
3. **Adaptación Automática del Espacio de Acción en X-VLA (`action_mode=auto`):**
   * El checkpoint preentrenado `lerobot/xvla-base` fue preentrenado con un cabezal de acción de dimensión `20` (`action_mode="ee6d"`). Para adaptarlo limpiamente a los **6 grados de libertad articulares** del brazo SO-101 sin perder los pesos preentrenados del cabezal, se utiliza `--policy.action_mode=auto --policy.max_action_dim=20` junto con `--policy.output_features='{"action": {"type": "ACTION", "shape": [6]}}'`.
4. **Limitación Estructural de ACT en el Dataset Multi-Destino de 35 Tareas:**
   * El dataset `bendca61/so101-surface-transfer-v1-gsam-obscure` contiene **54 episodios (22,616 frames)** distribuidos en **35 tareas** que varían tanto el objeto (`mug, bowl, remote, bottle, cellphone`) como la superficie de color destino (`pink, yellow, blue`).
   * Mientras que **SmolVLA** y **X-VLA** leen el color de destino desde el prompt de texto y localizan el objeto mediante el aislamiento visual (`mode=obscure` en `cam_high`), **ACT no posee codificador de texto**, por lo que no puede saber a cuál de las 3 superficies de color dirigirse si se entrena de extremo a extremo sobre las 35 tareas sin partición previa en subtareas (`split_dataset.py`).

---

### B. Corridas Empíricas en la Workstation RTX 5080 (`so101-surface-transfer-v1-gsam-obscure`)

Entrenamientos ejecutados directamente mediante CLI en contenedores desacoplados (`rtx-lerobot:0.6.1`) sobre el dataset **`bendca61/so101-surface-transfer-v1-gsam-obscure`** (54 episodios, 22,616 frames, 35 tareas):

| Parámetro / Métrica | **Fase 5a: SmolVLA (450M)** ([`05_train_smolvla.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/05_train_smolvla.sh)) | **Fase 5b: X-VLA (879M)** ([`06_train_xvla.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/06_train_xvla.sh)) |
| :--- | :--- | :--- |
| **Checkpoint Base** | `lerobot/smolvla_base` (`SmolVLM2-500M` + Action Expert) | `lerobot/xvla-base` (`Florence-2` + `SoftPromptedTransformer`) |
| **Parámetros Totales / Entrenables** | `450M` totales / **`100M` entrenables** | `879M` totales / **`519M` entrenables** (`freeze_vision_encoder=true`) |
| **Cámaras Mapeadas** | `cam_high -> image` | `cam_high -> image`, `cam_wrist -> image2` |
| **`batch_size` / `num_workers`** | `8` / `8` | `8` / `8` |
| **Precisión** | `bfloat16` nativo (`--policy.use_amp=false`) | `--policy.dtype=bfloat16 --policy.use_amp=false` |
| **Pasos / Checkpoints** | **20,000 pasos** (`005000`, `010000`, `015000`, `020000`, `last`) | **20,000 pasos** (`005000`, `010000`, `015000`, `020000`, `last`) |
| **Velocidad en RTX 5080** | **`~10.5–11.5 steps/s` (`~0.09 s/step`, ~28 min total)** | **`~7.05 steps/s` (`~0.139 s/step`, ~47 min total)** |
| **Throughput de Datos** | `86–89 samples/s` | `56–57 samples/s` (2 cámaras por muestra) |
| **VRAM Utilizada en RTX 5080** | **`2.39 GB` CUDA** (`2,859 MiB` total en `nvidia-smi`) | **`6.21 GB` CUDA** (`7,293 MiB` total en `nvidia-smi`, 95% util.) |
| **Convergencia de Loss** | `0.624` (paso 50) $\rightarrow$ `~0.119` (paso 8,000+) | `0.834` (paso 200) $\rightarrow$ `0.150` (paso 1,450) $\rightarrow$ **`0.043` (paso 6,550)** |
| **Repositorio Publicado en HF** | [`bendca61/smolvla-so101-surface-transfer-gsam-obscure`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-gsam-obscure) | `15,000` pasos completados; ver variante dual-camera `-init5` en §3.D |

#### Selección Cuantitativa de Checkpoints de SmolVLA (Error L1 de Acción):
Antes de publicar en Hugging Face Hub, se evaluaron los 4 checkpoints de SmolVLA sobre 16 cuadros muestreados de los episodios `[0, 10, 25, 40]` midiendo el error `mean_L1` entre la acción articular predicha (desnormalizada, 6-DoF) y la acción real demostrada:
* **Paso `005000`:** `mean_L1 = 5.5347`
* **Paso `010000`:** `mean_L1 = 3.9988`
* **Paso `015000`:** `mean_L1 = 2.4815` *(publicado en `checkpoints/015000/` como mejor checkpoint intermedio)*
* **Paso `020000` (`last`):** `mean_L1 = 2.3613` *(publicado en la raíz del repositorio [`bendca61/smolvla-so101-surface-transfer-gsam-obscure`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-gsam-obscure))*

---

### C. Corridas Históricas de Referencia en Lenovo PGX (`so101-surface-transfer-v1-pruned`, 15 episodios)

Para comparación histórica con la estación **Lenovo ThinkStation PGX (NVIDIA GB10, 128 GB unificados)** sobre el dataset inicial de 15 episodios sin aislar (`bendca61/so101-surface-transfer-v1-pruned`):

| Parámetro / Métrica | Corrida PGX 1: **SmolVLA (450M)** | Corrida PGX 2: **Diffusion Policy (~260M)** |
| :--- | :--- | :--- |
| **ID del Job** | `smolvla_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_02-53-40` | `diffusion_bendca61_so101-surface-transfer-v1-pruned_2026-10-29_20-38-40` |
| **`batch_size` / `num_workers`** | `32` / `8` (20 núcleos ARMv9) | `32` / `8` |
| **`policy_use_amp`** | `false` (`bfloat16` nativo) | `true` (FP16 Mixed Precision) |
| **Pasos Completados** | `38,500` pasos | `16,228` pasos |
| **Velocidad en GB10 (PGX)** | **`~1.24 s/step`** *(~13.8x más lento por paso que RTX 5080)* | **`~0.92 s/step`** |
| **Loss Alcanzado** | `0.011` (`grad_norm: 0.303`) | `0.008` (`grad_norm: 0.182`) |
| **Tracking W&B** | [Run `n577b5ld`](https://wandb.ai/dcuevasa-ai/smovla-bendca61-so101-surface-transfer-v1-pruned-test/runs/n577b5ld) | [Run `kj5j09sl`](https://wandb.ai/dcuevasa-ai/diffusion-bendca61-so101-surface-transfer-v1-pruned-test/runs/kj5j09sl) |

---

### D. Corridas Dual-Camera en Arquitectura Initial-5-Frames (`so101-surface-transfer-v1-gsam-obscure-init5`)

Políticas entrenadas en la RTX 5080 usando **ambas cámaras (`cam_high` + `cam_wrist`)** sobre el dataset híbrido [`bendca61/so101-surface-transfer-v1-gsam-obscure-init5`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure-init5) (máscara blanca en `cam_high` durante los cuadros `0..4`, cuadros crudos `5..end`, `cam_wrist` cruda, y prompts agnósticos al objeto `"Move the masked object from the <c1> surface to the <c2> surface"`):

| Parámetro / Métrica | **SmolVLA (450M) Init-5** | **X-VLA (879M) Init-5** | **ACT (~52M) Init-5** |
| :--- | :--- | :--- | :--- |
| **Script Base** | [`05_train_smolvla.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/05_train_smolvla.sh) | [`06_train_xvla.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/06_train_xvla.sh) | [`04_train_act_full.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/04_train_act_full.sh) |
| **Cámaras Mapeadas** | `cam_high -> camera1`, `cam_wrist -> camera2` | `cam_high -> image`, `cam_wrist -> image2` | `cam_high`, `cam_wrist` |
| **`batch_size` / Pasos** | `8` / `5,000` (`epch: 1.77`) | `8` / `5,000` (`epch: 1.77`) | `16` / `5,000` (`epch: 3.54`) |
| **Velocidad / Tiempo** | `~8.79 steps/s` (**`09m 28s`**) | `~6.91 steps/s` (**`12m 03s`**) | `~6.38 steps/s` (**`13m 04s`**) |
| **VRAM Utilizada (`mem_gb`)** | **`2.96 GB`** | **`6.21 GB`** | **`6.40 GB`** |
| **Loss Final (paso `5K`)** | **`0.137`** (`grad_norm: 2.045`) | **`0.048`** (`joints_loss: 0.048`, min `0.044`) | **`0.308`** (`l1_loss: 0.208`, `kld: 0.010`) |
| **Repositorio HF Hub** | [`smolvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-gsam-obscure-init5) | [`xvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/xvla-so101-surface-transfer-gsam-obscure-init5) | [`act-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/act-so101-surface-transfer-gsam-obscure-init5) |
| **Script Despliegue 5070** | `run_masked_color_transfer_smolvla_5070.sh` | `run_masked_color_transfer_xvla_5070.sh` | `run_masked_color_transfer_act_5070.sh` |

*(Actualización `2026-11-24` — Convergencia completa `20K @ batch_size=16` para modelos `init5` y corrección del subentrenamiento previo de `5K`:)*

| Modelo `Init-5` Convergido (`20K @ bs=16`) | Épocas / Tiempo / VRAM | Loss (`5K -> 10K -> 15K -> 20K`) | Evaluación (`18` eps, `chunk_L1` / `med` / `PreGrasp`) | Grasp Wrist Share | Repo HF Hub (Root / SHA) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SmolVLA Init-5 (`20K`)** | `14.15` / `59m 40s` / `4.61 GB` | `0.107 -> 0.059 -> 0.038 -> 0.036` | **`2.35°`** / `1.75°` / **`1.71°`** *(vs `6.91°` a `1.8` ep)* | `33.8%` | [`smolvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-gsam-obscure-init5) (`020000`, `e7281c1e`) |
| **X-VLA Init-5 (`20K`)** | `14.15` / `1h 23m 20s` / `8.76 GB` | `0.030 -> 0.015 -> 0.010 -> 0.009` | **`2.21°`** / **`1.64°`** / **`1.37°`** *(vs `4.98°` a `1.8` ep)* | **`41.6%`** | [`xvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/xvla-so101-surface-transfer-gsam-obscure-init5) (**`015000`**, `a734b632`) |

*(Nota: en **X-VLA Init-5**, el barrido por checkpoints determinó que `015000` (`10.61` épocas) obtiene mejor generalización espacial en Batch 2 que `020000` (`1.94°` vs `4.07°`), por lo que `015000` fue promovido a la raíz del repositorio en HF Hub manteniendo `005000`–`020000` en `checkpoints/`.)*

### E. Corrida Baseline Sin Máscaras Dual-Camera (`so101-surface-transfer-v1-pruned`)

Para contrastar el comportamiento en tiempo real frente a las versiones con prompting visual, se entrenó una línea base **SmolVLA (450M) sin máscaras** directamente sobre [`bendca61/so101-surface-transfer-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-pruned) usando ambas cámaras (`cam_high -> camera1`, `cam_wrist -> camera2`) y los prompts originales sin modificar (`"Move the <object> from the <c1> surface to the <c2> surface"`):
* **Pasos / Batch:** `5,000` pasos (`batch_size=8`, `epch: 1.77`)
* **Tiempo / Velocidad / VRAM:** **`09m 22s`** (`~8.89 steps/s`, `2.96 GB` CUDA)
* **Loss Final (paso `5K`):** **`0.135`** (`grad_norm: 1.955`)
* **Repositorio HF Hub:** [`bendca61/smolvla-so101-surface-transfer-pruned`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-pruned) *(también en [`bendca61/smolvla-so101-surface-transfer`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer))*
* **Script Despliegue 5070:** [`run_unmasked_color_transfer_smolvla_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_unmasked_color_transfer_smolvla_5070.sh) (`--detector.enabled=false`)

---

### F. Especialistas ACT Dual-Camera por Combinación de Colores (`act-so101-init5-<c1>-to-<c2>`)

Dado que **ACT** no recibe el prompt de texto, se entrenaron **9 modelos ACT independientes** (uno por cada par $(c_a, c_b) \in \{\text{pink}, \text{yellow}, \text{blue}\}^2$) usando [`07_train_act_color_pairs.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/07_train_act_color_pairs.sh) sobre [`bendca61/so101-surface-transfer-v1-gsam-obscure-init5`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure-init5) (`cam_high` enmascarado los primeros 5 cuadros + `cam_wrist` crudo, `batch_size=8`, `~3.53–3.55 GB` VRAM cada uno):

| Combinación (`color a -> color b`) | Episodios (`frames`) | Pasos / Tiempo | Loss / `l1_loss` Final | Repositorio HF Hub |
| :--- | :--- | :--- | :--- | :--- |
| **`pink -> yellow`** | `[0,19,23,33,45,53]` (`2,595`) | `3,000` / `07m 55s` | `0.709` / `0.177` | [`bendca61/act-so101-init5-pink-to-yellow`](https://huggingface.co/bendca61/act-so101-init5-pink-to-yellow) |
| **`pink -> blue`** | `[2,6,15,37,47]` (`2,592`) | `3,000` / `07m 54s` | `0.680` / `0.164` | [`bendca61/act-so101-init5-pink-to-blue`](https://huggingface.co/bendca61/act-so101-init5-pink-to-blue) |
| **`yellow -> pink`** | `[1,3,7,8,17,18,20,24,32]` (`5,243`) | `3,000` / `07m 43s` | `0.748` / `0.221` | [`bendca61/act-so101-init5-yellow-to-pink`](https://huggingface.co/bendca61/act-so101-init5-yellow-to-pink) |
| **`yellow -> blue`** | `[9,11,22,29,31,35,43,46]` (`3,101`) | `3,000` / `07m 56s` | `0.723` / `0.191` | [`bendca61/act-so101-init5-yellow-to-blue`](https://huggingface.co/bendca61/act-so101-init5-yellow-to-blue) |
| **`blue -> pink`** | `[5,21,30,34,36,52]` (`4,341`) | `3,000` / `07m 54s` | `0.750` / `0.234` | [`bendca61/act-so101-init5-blue-to-pink`](https://huggingface.co/bendca61/act-so101-init5-blue-to-pink) |
| **`blue -> yellow`** | `[4,10,16,26,42,44,48]` (`3,590`) | `3,000` / `07m 45s` | `0.722` / `0.197` | [`bendca61/act-so101-init5-blue-to-yellow`](https://huggingface.co/bendca61/act-so101-init5-blue-to-yellow) |
| **`pink -> pink`** | `[14,25,40,51]` (`434`) | `1,500` / `04m 07s` | `1.061` / `0.038` | [`bendca61/act-so101-init5-pink-to-pink`](https://huggingface.co/bendca61/act-so101-init5-pink-to-pink) |
| **`yellow -> yellow`** | `[13,27,41,50]` (`365`) | `1,500` / `04m 08s` | `1.069` / `0.039` | [`bendca61/act-so101-init5-yellow-to-yellow`](https://huggingface.co/bendca61/act-so101-init5-yellow-to-yellow) |
| **`blue -> blue`** | `[12,28,38,39,49]` (`355`) | `1,500` / `03m 44s` | `1.099` / `0.041` | [`bendca61/act-so101-init5-blue-to-blue`](https://huggingface.co/bendca61/act-so101-init5-blue-to-blue) |

Los scripts [`run_masked_color_transfer_act_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_masked_color_transfer_act_5070.sh) y [`eval_masked_color_transfer_act.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/eval_masked_color_transfer_act.sh) resuelven automáticamente `bendca61/act-so101-init5-${SOURCE_COLOR}-to-${DEST_COLOR}` al recibir `<objeto> <color_a> <color_b>`.

### G. Especialista ACT Sin Máscaras: Taza Amarillo $\to$ Rosado (`act-so101-mug-yellow-to-pink`)

Para comparar desempeño directo sin máscaras en un objeto y trayectoria fijos (`"Move the mug from the yellow surface to the pink surface"`), se entrenó ACT dual-camera (`cam_high` + `cam_wrist`) sobre los episodios `[1, 3, 7, 8]` (`4` episodios, `2,528` cuadros) de [`bendca61/so101-surface-transfer-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-pruned):
* **Pasos / Batch / Tiempo:** `5,000` pasos (`batch_size=8`, `15.82` épocas) en **`06m 08s`** (`~13.59 steps/s`, `3.55 GB` VRAM)
* **Loss Final (paso `5K`):** `0.282` (`l1_loss: 0.120`, `kld_loss: 0.016`)
* **Repositorio HF Hub:** [`bendca61/act-so101-mug-yellow-to-pink`](https://huggingface.co/bendca61/act-so101-mug-yellow-to-pink)
* **Script Despliegue 5070:** [`run_unmasked_mug_yellow_to_pink_act_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_unmasked_mug_yellow_to_pink_act_5070.sh) (`--detector.enabled=false`)

### H. Especialista ACT Bloque Rojo Azul $\to$ Rosado (`act-so101-red-block-blue-to-pink`)

Partiendo del dataset [`bendca61/so101-red-block-blue-to-pink-v1`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1) (inicialmente `51` episodios y luego ampliado a `74` episodios / `24,668` cuadros), se eliminaron los canales de profundidad y se recortó `observation.state` de 13D a 6-DoF ([`01_prune_dataset.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/01_prune_dataset.sh) $\to$ [`bendca61/so101-red-block-blue-to-pink-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1-pruned), tag `v3.0`). Tras validar convergencia con un *overfit sanity check* sobre el episodio `0` (`3,000` pasos, [`bendca61/act-so101-red-block-blue-to-pink-overfit-ep0`](https://huggingface.co/bendca61/act-so101-red-block-blue-to-pink-overfit-ep0)), y comparar una primera corrida `74ep` (`chunk_size=100`, `image_transforms=false`, `lr=2e-5` constante; mejor checkpoint `025000` con `2.87°` media / `2.76°` mediana vs. `3.39°` en `030000`), se entrenó la versión definitiva dual-camera (`cam_high` + `cam_wrist`) con fotometría activa sin deformación espacial (`--dataset.image_transforms.enable=true` sobre `brightness`, `contrast`, `saturation`, `hue` y `sharpness` con `affine.weight=0.0`), horizonte corto (`--policy.chunk_size=50`, `--policy.n_action_steps=50`), `--policy.kl_weight=1.0` y `--scheduler.type=cosine_decay_with_warmup` (`peak_lr=2e-5` $\to$ `decay_lr=2e-6`, `num_warmup_steps=500`, `--use_policy_training_preset=false`):
* **Pasos / Batch / Tiempo:** `30,000` pasos (`batch_size=16`, `19.46` épocas) en **`1h 11m 39s`** (`6.98`–`7.97 steps/s`, `6.21 GB` VRAM)
* **Progresión de Loss:** `5K`: `0.162` (`l1: 0.154`, `kld: 0.008`, `lr: 1.9e-5`) $\rightarrow$ `10K`: `0.111` (`l1: 0.109`, `kld: 0.002`) $\rightarrow$ `15K`: `0.088` (`l1: 0.087`, `kld: 0.001`) $\rightarrow$ `20K`: `0.074` (`l1: 0.074`, `kld: 0.001`) $\rightarrow$ `25K`: `0.065` (`l1: 0.064`, `kld: 0.000`) $\rightarrow$ **`30K`: `0.061`** (`l1: 0.061`, `kld: 0.000`, `grdn: 2.959`, `lr: 2.0e-6`)
* **Evaluación Offline (`74` episodios, `chunk50`):** El checkpoint **`030000`** mejoró monótonamente en todos los hitos hasta **`2.78°` media / `2.72°` mediana / `3.44°` p90** (`step0 L1: 2.14°`, `gripper: 1.25°`, `shoulder_pan: 2.57°`, peor episodio `4.06°`; variación $<0.25^\circ$ bajo brillo $\pm 25\%$)
* **Repositorio HF Hub:** [`bendca61/act-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/act-so101-red-block-blue-to-pink) (`root` = `030000`, más `checkpoints/005000`..`030000`)
* **Script Despliegue 5070:** [`run_red_block_blue_to_pink_act_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_red_block_blue_to_pink_act_5070.sh) (`--detector.enabled=false`)

### I. Modelo Generalista SmolVLA Sin Máscaras con Mezcla de Datasets (`smolvla-so101-surface-transfer-and-red-block-mix`)

Para evaluar si **SmolVLA (450M)** aprovecha la transferencia positiva entre múltiples objetos y el bloque rojo sin usar *bounding boxes* ni máscaras, se combinaron ambos datasets podados 6-DoF mediante `aggregate_datasets` en [`bendca61/so101-surface-transfer-and-red-block-mix-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-and-red-block-mix-pruned) (tag `v3.0`, **`128` episodios**, **`47,284` cuadros**, **`36` tareas**, `30 fps`):
* `54` episodios (`22,616` cuadros, `35` tareas) de [`bendca61/so101-surface-transfer-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-pruned) (`mug, bowl, remote, bottle, cellphone` entre superficies `pink, yellow, blue`).
* `74` episodios (`24,668` cuadros, `1` tarea) de [`bendca61/so101-red-block-blue-to-pink-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1-pruned) (`"Move the red block from the blue surface to the pink surface"`).

Se ajustó desde `lerobot/smolvla_base` con [`08_train_smolvla_mixed_red_block.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/08_train_smolvla_mixed_red_block.sh) en `bfloat16` nativo (`--policy.use_amp=false`), mapeando `cam_high -> camera1` y `cam_wrist -> camera2`, con fotometría activa y `RandomAffine` desactivado (`affine.weight=0.0`). Tras validar primero una corrida inicial de `20,000` pasos @ `batch_size=8` (`3.38` épocas, `37m 46s`, `loss 0.090`, `chunk50 L1` `6.16°` en bloque rojo — aún subentrenada para estimar el campo de velocidades de *flow matching* en $t \in [0,1]$), se reentrenó en el punto óptimo de **`11.84` épocas**:
* **Pasos / Batch / Tiempo / VRAM:** `35,000` pasos (`batch_size=16`, `560,000` muestras, `11.84` épocas) en **`1h 43m 15s`** (`5.65 steps/s`, **`91 samples/s`**, **`4.62 GB`** VRAM, `--policy.scheduler_decay_steps=35000` de `1e-4` $\to$ `2.5e-6` con `1,000` pasos de *warmup*)
* **Progresión de Loss:** `1K`: `0.336` $\rightarrow$ `5K`: `0.157` $\rightarrow$ `10K`: `0.101` $\rightarrow$ `15K`: `0.071` $\rightarrow$ `20K`: `0.054` $\rightarrow$ `25K`: `0.043` $\rightarrow$ `30K`: `0.039` $\rightarrow$ **`35K`: `0.038`** (`grdn: 0.782`, `lr: 2.5e-6`, `losses_after_forward: 0.036`)
* **Evaluación Offline (`32` episodios, `chunk50` + suavidad `chunk_d2` vs. GT `0.17` / `0.11 deg/step²`):**
  * **Bloque rojo (`20` eps, `54..127`):** `005K` (`1.69` ep): `9.49°` (`step0: 4.30°`, `d2: 4.01`) $\rightarrow$ `010K` (`3.38` ep): `6.31°` (`2.92°`, `d2: 2.21`) $\rightarrow$ `015K` (`5.08` ep): `5.47°` (`2.15°`, `d2: 1.73`) $\rightarrow$ `020K` (`6.77` ep): `3.79°` (`1.69°`, `d2: 1.28`) $\rightarrow$ `025K` (`8.46` ep): `4.24°` (`1.48°`, `d2: 1.12`) $\rightarrow$ `030K` (`10.15` ep): `3.82°` (`1.37°`, `d2: 1.02`) $\rightarrow$ **`035K` (`11.84` ep): `3.86°` media / `3.75°` mediana / `5.17°` p90** (**`step0 L1: 1.34°`**, **`chunk_d2: 0.99`**, `gripper: 1.86°`, `shoulder_pan: 2.95°`; `start_max_delta` mín/media `57.9°` / `108.4°` sin episodios bloqueados)
  * **Transferencia multi-objeto (`12` eps, `0..53`):** `005K`: `7.98°` (`d2: 4.04`) $\rightarrow$ `010K`: `6.57°` $\rightarrow$ `015K`: `5.82°` $\rightarrow$ `020K`: `4.56°` $\rightarrow$ `025K`: `4.84°` $\rightarrow$ `030K`: `4.48°` $\rightarrow$ **`035K`: `4.45°` media / `4.34°` mediana** (**`step0 L1: 1.18°`**, **`chunk_d2: 0.90`**, `gripper: 1.57°`)
* **Repositorio HF Hub:** [`bendca61/smolvla-so101-surface-transfer-and-red-block-mix`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-and-red-block-mix) (`root` = `035000`, `sha: 721cfca29674c814f056f7df27ea28b7fc16ef1c`, más `checkpoints/005000`..`035000`)
* **Script Despliegue 5070:** [`run_red_block_blue_to_pink_smolvla_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_red_block_blue_to_pink_smolvla_5070.sh) (`--detector.enabled=false`)
* **Descomposición exacta de parámetros de SmolVLA (`450.05M` totales / `99.88M` entrenables):** VLM congelado (`350.17M`: SigLIP `86.43M` + conector Pixel-Shuffle `11.80M` a `64` tokens/cámara + SmolLM2 `16` capas `204.63M` + `lm_head` `47.31M`) + Experto de Acción entrenable (`99.88M`: `lm_expert` `16` capas `d=720` `98.25M` con atención alternada *cross/self* cada `2` capas + `state_proj` `31.7K` + proyecciones acción/tiempo `1.60M`).
* **Hallazgo de despliegue y ablación de cámaras:** Ver [Despliegue RTX 5070, Diagnóstico y Bitácora](Despliegue-RTX-5070-Diagnostico-y-Bitacora) para el suavizado Opción 1 en RTX 5070 (`ep 0 f=50`: `L1 2.32°`, `d2 0.49°`) y la ablación `cam_high` vs. `cam_wrist` (`2.7×`–`3.7×` mayor dependencia de `cam_high` en aproximación de agarre).

### J. Especialista Diffusion Policy Bloque Rojo Azul $\to$ Rosado (`diffusion-so101-red-block-blue-to-pink`)

Para evaluar una política generativa multimodal con **encoders visuales ResNet18 + SpatialSoftmax independientes por cámara** (`use_separate_rgb_encoder_per_camera=true`) sobre los `74` episodios (`24,668` cuadros) de [`bendca61/so101-red-block-blue-to-pink-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1-pruned), se añadió `diffusers>=0.27.2` al [`Dockerfile`](file:///home/dcuevas/Documentos/Tesis/rtx-training/docker/Dockerfile) de `rtx-lerobot:0.6.1` y se entrenó **Diffusion Policy (~260M)** con [`09_train_diffusion_red_block.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/09_train_diffusion_red_block.sh) (`n_obs_steps=2`, `horizon=64`, `n_action_steps=32`, `DDIM` con `16` pasos de inferencia, `use_amp=true`, scheduler coseno `1e-4` $\to$ `0` con `500` pasos de *warmup*, fotometría activa con `affine.weight=0.0`):
* **Pasos / Batch / Tiempo / VRAM:** `30,000` pasos (`batch_size=16`, `480,000` muestras, `19.46` épocas) en **`2h 27m 18s`** (`3.39`–`5.04 steps/s`, **`8.95 GB`** VRAM)
* **Progresión de Loss:** `1K`: `0.043` $\rightarrow$ `5K`: `0.023` $\rightarrow$ `10K`: `0.018` $\rightarrow$ `15K`: `0.013` $\rightarrow$ `20K`: `0.010` $\rightarrow$ `25K`: `0.006` $\rightarrow$ **`30K`: `0.005`** (`grdn: 0.126`, `lr: 3.8e-09`)
* **Evaluación Offline (`20` episodios, `chunk32` + suavidad `chunk_d2` vs. GT `0.17 deg/step²`):** `005K`: `20.39°` (`d2: 0.98`) $\rightarrow$ `010K`: `12.14°` (`d2: 0.76`) $\rightarrow$ `015K`: `9.25°` (`d2: 0.56`) $\rightarrow$ `020K`: `8.21°` (`d2: 0.30`) $\rightarrow$ `025K`: `5.74°` (`step0: 1.97°`, `d2: 0.23`) $\rightarrow$ **`030K`: `5.75°` media / `5.69°` mediana / `8.03°` p90** (**`step0 L1: 1.78°`**, **`chunk_d2: 0.21`** — casi idéntica a la suavidad humana sin post-filtrado, `gripper: 1.87°`, `start_max_delta` mín/media `56.9°` / `95.5°`, `end_delta: 5.6°`)
* **Ablación `cam_wrist` vs. `cam_high` (aproximación de agarre):** `swap_wrist = 4.37°` (máx **`13.62°`**) vs. `swap_high = 10.35°` (**`2.4×`**) — la mayor sensibilidad a `cam_wrist` entre ACT (`3.7×`), SmolVLA (`2.7×`) y Diffusion (`2.4×`)
* **Repositorio HF Hub:** [`bendca61/diffusion-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/diffusion-so101-red-block-blue-to-pink) (`root` = `030000`, `sha: 079d2db29c04d9ca930ac13377fbf7de057d5673`, más `checkpoints/005000`..`030000`)
* **Script Despliegue 5070:** [`run_red_block_blue_to_pink_diffusion_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_red_block_blue_to_pink_diffusion_5070.sh) (`--detector.enabled=false`, con fallback `UC599 -> UC684`)

### K. Especialista SmolVLA con VLM Descongelado (`smolvla-so101-red-block-blue-to-pink-vlm`)

Para probar experimentalmente si descongelar el conector multimodal Pixel-Shuffle (`11.80M`) y las capas del LLM (`0..14` de SmolLM2, manteniendo `SigLIP` congelado y `--policy.train_expert_only=false`, `--policy.freeze_vision_encoder=true`) incrementa la atención visual sobre `cam_wrist` (`camera2`), se entrenó **SmolVLA (306.47M entrenables / 450.05M totales)** exclusivamente sobre [`bendca61/so101-red-block-blue-to-pink-v1-pruned`](https://huggingface.co/datasets/bendca61/so101-red-block-blue-to-pink-v1-pruned) con [`10_train_smolvla_red_block_vlm.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/10_train_smolvla_red_block_vlm.sh) (`lr=5e-5`, decaimiento coseno a `2.5e-6`, fotometría activa con `affine.weight=0.0`):
* **Pasos / Batch / Tiempo / VRAM:** `25,000` pasos (`batch_size=16`, `400,000` muestras, `16.22` épocas) en **`1h 21m 49s`** (`5.09`–`5.16 steps/s`, `6.03 GB` VRAM)
* **Progresión de Loss:** `200`: `0.583` $\rightarrow$ `1K`: `0.278` $\rightarrow$ `5K`: `0.117` $\rightarrow$ `10K`: `0.077` $\rightarrow$ `15K`: `0.059` $\rightarrow$ `20K`: `0.054` $\rightarrow$ **`25K`: `0.050`** (`grdn: 1.397`, `lr: 2.5e-6`)
* **Barrido de Checkpoints (`12` eps, `chunk50 L1`):** `005K`: `6.33°` $\rightarrow$ `010K`: `5.22°` $\rightarrow$ `015K`: `3.66°` $\rightarrow$ `020K`: `3.15°` $\rightarrow$ **`025K`: `3.07°` media / `2.65°` mediana** *(evaluación completa en 24 eps: `3.37°` media / `2.36°` pre-grasp / `27.9%` wrist share)*
* **Repositorio HF Hub:** [`bendca61/smolvla-so101-red-block-blue-to-pink-vlm`](https://huggingface.co/bendca61/smolvla-so101-red-block-blue-to-pink-vlm) (`root` = `025000`, `sha: 85b7b356f1629d976fe47888f5cacac4055ba7cb`, más `checkpoints/005000`..`025000`)
* **Script Despliegue 5070:** [`run_red_block_blue_to_pink_smolvla_vlm_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_red_block_blue_to_pink_smolvla_vlm_5070.sh)

### L. Especialista X-VLA (0.9B) Bloque Rojo (`xvla-so101-red-block-blue-to-pink`)

Para completar la comparativa de las 4 familias arquitectónicas (`ACT`, `Diffusion`, `SmolVLA`, `X-VLA`) sobre el dataset limpio de `74` episodios sin máscaras, se ajustó **X-VLA (`lerobot/xvla-base`: Florence-2 dual-view + 32 *soft prompts* + Transformer DiT de 24 capas, `518.85M` entrenables / `879.48M` totales)** usando [`11_train_xvla_red_block.sh`](file:///home/dcuevas/Documentos/Tesis/rtx-training/experiments/11_train_xvla_red_block.sh) (`bfloat16`, `action_mode=auto`, `max_action_dim=20`, `chunk_size=30`, `image`=`cam_high`, `image2`=`cam_wrist`, fotometría activa con `affine.weight=0.0`):
* **Pasos / Batch / Tiempo / VRAM:** `25,000` pasos (`batch_size=16`, `400,000` muestras, `16.22` épocas) en **`1h 44m 01s`** (`4.01`–`4.04 steps/s`, **`8.76 GB`** VRAM)
* **Progresión de Loss:** `200`: `1.002` $\rightarrow$ `1K`: `0.215` $\rightarrow$ `5K`: `0.037` $\rightarrow$ `10K`: `0.023` $\rightarrow$ `15K`: `0.015` $\rightarrow$ `20K`: `0.011` $\rightarrow$ **`25K`: `0.012`** (`grdn: 2.004`, `lr: 2.5e-7`)
* **Barrido de Checkpoints (`12` eps, `chunk30 L1`):** `005K`: `5.34°` $\rightarrow$ `010K`: `4.64°` $\rightarrow$ `015K`: `3.80°` $\rightarrow$ **`020K`: `3.14°` / `2.07°` med (`pregrasp 1.75°`, `distal 1.61°`)** vs. `025K`: `3.14°` / `2.13°` med $\rightarrow$ **`020000` promovido a raíz** *(benchmark completo 24 eps: **`2.85°` media / `2.09°` med / `1.95°` pre-grasp / `38.9%–39.7%` uso de `cam_wrist`** — líder global)*
* **Repositorio HF Hub:** [`bendca61/xvla-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/xvla-so101-red-block-blue-to-pink) (`root` = `020000`, `sha: 2696fe938d98e3b26fd2997589f60c367d95949b`, más `checkpoints/005000`..`025000`)
* **Script Despliegue 5070:** [`run_red_block_blue_to_pink_xvla_5070.sh`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/run_red_block_blue_to_pink_xvla_5070.sh)

---

## 4. Monitoreo en Tiempo Real y Subida de Checkpoints a Hugging Face Hub

### A. Monitoreo de Entrenamientos en Curso (CLI / Docker)
```bash
# Ver barra de progreso y métricas en vivo (Ctrl+C para salir sin detener el contenedor)
docker logs -f --tail 50 xvla_train

# Filtrar únicamente las líneas de métricas cada 50 pasos
docker logs -f xvla_train 2>&1 | grep --line-buffered "ot_train.py:641"

# Monitorear VRAM y uso de la RTX 5080 en tiempo real
gpus
```

### B. Ubicación de Checkpoints y Subida a Hugging Face Hub
* **Entrenamientos por script CLI (`03`–`06`):** se guardan directamente en `/home/dcuevas/Documentos/Tesis/outputs/train/<nombre_job>/checkpoints/`.
* **Entrenamientos lanzados desde `leLab`:** se guardan en `~/.cache/rtx-docker/home/.cache/huggingface/lerobot/outputs/train/`.

Para publicar el último checkpoint (`last`) o un paso específico mediante [`rtx-training/tools/upload_checkpoint.py`](file:///home/dcuevas/Documentos/Tesis/rtx-training/tools/upload_checkpoint.py) (alias `rtx-upload`):

```bash
# Subir el checkpoint final (last) a la raíz del repositorio en Hugging Face Hub
rtx-upload \
    --run_dir /workspace/outputs/train/smolvla_surface_transfer \
    --repo_id bendca61/smolvla-so101-surface-transfer-gsam-obscure \
    --step last
```
