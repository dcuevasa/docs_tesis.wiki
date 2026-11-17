# Aislamiento Visual con Grounded-SAM, SAM 2 y Estrategia de Prompting para VLAs

Este documento detalla la evolución del sistema de aislamiento visual en el proyecto de grado: desde las limitaciones de los detectores YOLO convencionales con perspectiva cenital, hasta la integración de **Grounded-SAM (Grounding DINO + SAM)** y **SAM 2**, junto con el principio fundamental de **desacoplamiento semántico en el prompting** de políticas VLA (SmolVLA) y micro-expertos (ACT/Diffusion).

---

## 1. El Desafío de la Perspectiva Cenital (*Top-Down*) en Manipulación

Durante los experimentos de captura y aumentación sobre el brazo SO-101 con la cámara cenital fija (`cam_high`, Intel RealSense D435i), se identificó un fallo sistemático con detectores estándar preentrenados en COCO (incluso modelos de gran capacidad como **YOLOv8x** o **YOLO11x**):

```
                     [ Cámara Cenital: RealSense D435i ]
                                     |
                                     v
                      Perspectiva Ortogonal Estricta
                                     |
                                     v
                           ( Taza vista desde arriba )
                            O (Borde circular plano)
                                     |
                                     v
  COCO YOLOv8x / YOLO11: Falla de detección o confusión ("mouse", "remote")
  Grounded-SAM: Detección precisa de "cup" (conf: > 0.60) + Máscara pixel-exacta
```

### Causas del Fallo en Modelos Convencionales:
1. **Sesgo de Ángulo en Datasets Generales (COCO):** COCO contiene imágenes tomadas mayoritariamente a nivel de ojo o en ángulos frontales/diagonales. Una taza vista estrictamente desde arriba pierde las características distintivas de su asa y perfil vertical, presentándose como un círculo o elipse hueca.
2. **Ambigüedad con Objetos Pequeños Planos:** El modelo asigna predicciones erróneas con baja confianza hacia clases como `mouse` o `remote`.
3. **Falta de Adaptación Abierta:** Los modelos de vocabulario cerrado no permiten enriquecer la consulta visual con descripciones contextuales o semánticas.

---

## 2. Integración de Grounded-SAM en `lerobot-vision-detector`

Para solucionar de forma definitiva este cuello de botella sin incurrir en el costo temporal de anotar manualmente y reentrenar un detector YOLO desde cero, se integró **Grounded-Segment-Anything (Grounded-SAM)** utilizando el fork empaquetado:
* **Fork:** [`dcuevasa/Grounded-Segment-Anything`](https://github.com/dcuevasa/Grounded-Segment-Anything)
* **Backbone Detector:** **Grounding DINO** (`groundingdino_swint_ogc.pth`), un detector de vocabulario abierto guiado por lenguaje natural mediante atención cruzada visión-texto.
* **Segmentador de Máscaras:** **SAM (Segment Anything Model)** en dos variantes disponibles:
  - `vit_b` (`sam_vit_b_01ec64.pth`, 358 MB): Inferencia ultra-rápida (~25 ms en GPU), idónea para pipelines ágiles.
  - `vit_h` (`sam_vit_h_4b8939.pth`, 2.4 GB): Máxima precisión en límites de objetos y bordes finos.

### Arquitectura de la Clase `GroundedSAMDetector`

En [`lerobot_vision_detector/detectors/grounded_sam_detector.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/lerobot_vision_detector/detectors/grounded_sam_detector.py):

* **Implementación de `BaseDetector`:** Expone la interfaz estándar de LeRobot (`predict`, `predict_batch`, `annotate`, `set_classes`).
* **Formateo Dinámico de Text Prompts:** Convierte listas de clases o etiquetas separadas por comas (ej. `"cup, plate, robot"`) a la convención requerida por Grounding DINO: `"cup . plate . robot ."`.
* **Preservación del Espacio de Color:** Las cámaras de LeRobot suministran arreglos NumPy en formato RGB `uint8`. El detector convierte internamente los cuadros a instancias `PIL.Image` para evitar conversiones redundantes BGR $\leftrightarrow$ RGB en OpenCV que alteran los tonos de los objetos.
* **Salida Híbrida (`mode="both"`):** Retorna `DetectionResult` conteniendo tanto `Box` (coordenadas normalizadas `[x1, y1, x2, y2]`) como `Mask` (matriz booleana 2D de segmentación), permitiendo visualizaciones superpuestas limpias.

```python
from lerobot_vision_detector import make_detector

# Instanciación vía fábrica unificada
detector = make_detector(
    detector_type="grounded_sam",  # o "gsam"
    sam_version="vit_b",           # "vit_b" (rápido) o "vit_h" (ultra detalle)
    target_objects="cup, plate, robot",
    conf_threshold=0.25,
    text_threshold=0.25,
    mode="both",                   # "bbox", "seg", o "both"
)

# Inferencia directa sobre observaciones de LeRobot
results = detector.predict(rgb_frame)

# Superposición de máscaras y bounding boxes
annotated_frame = detector.annotate(rgb_frame, results)
```

---

## 3. Manejo de Oclusiones en Video con SAM 2 (*Segment Anything 2*)

Durante la ejecución física de tareas de manipulación (por ejemplo, el agarre de una taza por el gripper del SO-101), la garra del robot ocluye temporalmente el objeto objetivo, lo que puede provocar parpadeo (*flickering*) en detectores fotograma a fotograma.

Para mitigar esto en el proceso de aumentación offline, se implementó el módulo de seguimiento espacio-temporal basado en **SAM 2 Video Predictor**:

* **Módulo:** [`lerobot_vision_detector/augmentation/sam2_video_annotator.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/lerobot_vision_detector/augmentation/sam2_video_annotator.py)
* **Propagación Temporal Bidireccional:** El usuario o detector define la región de interés en el primer cuadro (mediante *point prompts* o *bounding boxes*), y la memoria temporal de SAM 2 mantiene la máscara consistente a lo largo de todo el video a pesar de oclusiones severas o cambios de iluminación.
* **Interfaz Gráfica WebUI:** [`scripts/sam2_webui.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/sam2_webui.py) basada en Gradio para inspección interactiva y corrección de puntos prompt.

---

## 4. Principio de Prompting para Modelos VLA (SmolVLA) y ACT

Uno de los principios de diseño más importantes definidos en la tesis es el **desacoplamiento entre la semántica del objeto y el prompt de control del VLA**:

```mermaid
flowchart LR
    subgraph Orquestador["Orquestador / Percepción de Alto Nivel"]
        ObjText["Usuario: 'Toma la taza azul'"] --> GDINO["Grounded-SAM / DINO"]
        GDINO --> VisualCue["Inyección Visual: Bounding Box / Máscara"]
    end

    subgraph VLA["Micro-Experto / SmolVLA (Bajo Nivel)"]
        VisualCue --> PolicyInput["Observación con Bbox / Máscara"]
        PromptNeutro["Prompt de Acción: 'Pick the marked object'"] --> SmolVLA["SmolVLA / ACT Policy"]
        PolicyInput --> SmolVLA
        SmolVLA --> MotorCmd["Control de Articulaciones (6-DoF)"]
    end
```

### Justificación Técnica:

1. **Evitar el Aprendizaje de Atajos Espurios (*Shortcut Learning*):**  
   Si entrenamos un modelo VLA con la instrucción *"pick the blue mug"*, el modelo corre el riesgo de sobreajustar su capa de lenguaje a la presencia de la palabra "mug" o "blue", ignorando las indicaciones espaciales visuales o fallando cuando se le pide interactuar con un objeto no visto en entrenamiento.
2. **Máxima Autonomía y Generalización:**  
   Al entrenar a la política de manipulación para responder a prompts neutros orientados a la guía visual (ej. *"grasp the object highlighted by the bounding box"* o *"pick the marked item"*):
   - **La misma política entrenada sirve para infinitos objetos:** Puede agarrar una taza, un celular, un control remoto o una botella sin requerir reentrenamiento del modelo de control motor.
   - **División de Responsabilidades:** El modelo de visión de alto nivel (Grounded-SAM / VLM) se encarga de *saber qué y dónde está el objeto*, mientras que la política motora de bajo nivel (SmolVLA / ACT / Diffusion) se especializa únicamente en *cómo mover los motores hacia esa región visual destacada*.

---

### 4.1. Tareas Multi-Objeto y Multi-Destino: ¿Por qué SmolVLA y X-VLA funcionan directamente y ACT requiere descomposición?

En el dataset de transferencia entre superficies (`54` episodios, `22,616` frames y **`35` tareas distintas** combinando `mug, bowl, remote, bottle, cellphone` con destinos `pink, yellow, blue`), el modo de aumentación visual resalta qué objeto manipular en `cam_high`, pero las tres superficies de color permanecen visibles en la mesa:

* **SmolVLA (`450M`) y X-VLA (`879M`):** Al poseer un codificador visión-lenguaje explícito (`SmolVLM2` y `Florence-2` respectivamente), fusionan la señal visual del objeto resaltado con el token de color de destino presente en el prompt de texto (*"...to the yellow surface"*), pudiendo entrenarse directamente de extremo a extremo sobre las 35 variaciones.
* **ACT (`~52M`):** En LeRobot `0.6.1`, ACT carece de codificador de lenguaje (solo recibe `observation.state` y `observation.images.*`). Aunque la máscara/oscurecimiento le indica qué objeto recoger, **no tiene forma de saber hacia cuál de las tres superficies de color debe trasladarlo**, por lo que entrenarlo directamente sobre las 35 tareas promedia trayectorias incompatibles. Para usar ACT en este escenario se requiere:
  1. **Descomposición en Micro-Expertos (`split_dataset.py`):** Separar `pick_in_bbox`, `move_holding` y `place_on_<color>` invocados por el Orquestador VLM, o
  2. **Filtrado por Ruta Fija:** Entrenar un experto ACT sobre los episodios de un único destino, o
  3. **Prompting Visual de Destino:** Superponer una marca visual también sobre la superficie destino.

---

## 5. Pipeline de Ejecución y Datasets Generados

### A. Dataset Oficial en Modo `obscure` con Exclusión de Robot (RTX 5080):
* **Repositorio en Hugging Face Hub:** [`bendca61/so101-surface-transfer-v1-gsam-obscure`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure) (etiquetado `v3.0`).
* **Volumen:** **54 episodios**, **22,616 fotogramas**, **35 tareas** multi-objeto (`mug, bowl, remote, bottle, cellphone`) y multi-superficie (`pink, yellow, blue`).
* **Modalidad (`--mode obscure`):** Atenúa/oscurece el fondo y distractores (`--distractor_objects "robot"`), resaltando el objeto objetivo extraído dinámicamente del prompt de cada episodio (`--target_from_prompt`) con propagación cada 2 cuadros (`--stride 2`) sobre la cámara cenital `cam_high` (preservando `cam_wrist` intacta).
* **Comando ejecutado dentro del contenedor `rtx-lerobot:0.6.1`:**
  ```bash
  ./rtx-training/docker/run.sh python -m lerobot_vision_detector.cli.augment \
    --input_repo bendca61/so101-surface-transfer-v1-pruned \
    --output_repo bendca61/so101-surface-transfer-v1-gsam-obscure \
    --cameras cam_high \
    --detector_type grounded_sam \
    --sam_version vit_b \
    --mode obscure \
    --target_objects "mug, bowl, remote, bottle, cellphone" \
    --distractor_objects "robot" \
    --target_from_prompt \
    --stride 2 \
    --device cuda \
    --push_to_hub --overwrite

  # Etiquetado obligatorio v3.0 en Hugging Face Hub para LeRobot 0.6.1:
  ./rtx-training/docker/run.sh python3 -c "from huggingface_hub import HfApi; HfApi().create_tag('bendca61/so101-surface-transfer-v1-gsam-obscure', tag='v3.0', repo_type='dataset', exist_ok=True)"
  ```

### B. Dataset con Máscaras Grounded-SAM (`seg`):
* **Repositorio en Hugging Face Hub:** [`bendca61/so101-surface-transfer-v1-gsam-masks`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-masks)
* **Modalidad:** `seg` (máscaras de segmentación semi-transparentes sobre los píxeles del objeto objetivo en `cam_high`).

### C. Arquitectura Initial-Frames (1–5 Cuadros Iniciales) para Ejecución en Tiempo Real a 30 Hz:
Para eliminar el cuello de botella de latencia de ejecutar **Grounded-SAM** cuadro a cuadro durante el despliegue físico en la laptop RTX 5070:
* **Ejecución en Tiempo Real (`DetectedCameraWrapper` / `eval_policy.py` / `record.py`):** Con `--detector.initial_frames=5 --detector.reuse_initial_detection=true`, `DetectedCameraWrapper` ejecuta Grounded-SAM **únicamente en el frame `0`**, reutiliza esa máscara cacheada en los cuadros `0..4` (`<1 ms`), y a partir del cuadro `5` **omite por completo la detección y anotación** devolviendo los cuadros crudos a **30 Hz (0 ms de sobrecarga)**, reiniciando el contador por episodio mediante `reset_robot_cameras(robot)`.
* **Prompt Agnóstico al Objeto (`9` Tareas Normalizadas):** En el dataset híbrido se normalizaron los 35 prompts originales hacia `"Move the masked object from the <c1> surface to the <c2> surface"`, obligando a la política a inferir el objeto objetivo desde la máscara inicial de `cam_high` sin sesgos léxicos.
* **Dataset Híbrido Reutilizando Cuadros Existentes ([`scripts/mix_initial_frames_dataset.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/scripts/mix_initial_frames_dataset.py)):**
  * **Repositorio en Hugging Face Hub:** [`bendca61/so101-surface-transfer-v1-gsam-obscure-init5`](https://huggingface.co/datasets/bendca61/so101-surface-transfer-v1-gsam-obscure-init5) (`v3.0`, `54` episodios, `22,616` cuadros, `9` tareas, `cam_high` con máscara en frames `0..4` y video crudo desde frame `5` en adelante; `cam_wrist` cruda en todo el episodio).
  ```bash
  ./rtx-training/docker/run.sh python3 /workspace/lerobot-vision-detector/scripts/mix_initial_frames_dataset.py \
    --initial_frames 5 --overwrite --push_to_hub
  ```
* También se añadió `--initial_frames` directamente en [`cli/augment.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/lerobot_vision_detector/cli/augment.py) y [`augmentation/annotator.py`](file:///home/dcuevas/Documentos/Tesis/lerobot-vision-detector/lerobot_vision_detector/augmentation/annotator.py) para futuras aumentaciones desde cero.

### Script de Aumentación (`02_augment_visual_prompt_gsam.sh`):

```bash
cd /home/dcuevas/Documentos/Tesis
./rtx-training/docker/run.sh bash /workspace/rtx-training/experiments/02_augment_visual_prompt_gsam.sh \
    "bendca61/so101-surface-transfer-v1-pruned" \
    "bendca61/so101-surface-transfer-v1-gsam-masks" \
    "mug, bowl, remote, bottle, cellphone" \
    "vit_b" \
    "seg"
```

### Verificación de Pruebas Unitarias:

La suite completa de pruebas unitarias valida la compatibilidad de Grounded-SAM, registros de modelos y envoltorios de cámara:

```bash
./rtx-training/docker/run.sh python -m unittest discover -s /workspace/lerobot-vision-detector/tests -p "test_*.py" -v
# Ran 21 tests in 38.580s - OK
```

---

## 6. Guía de Instalación y Prevención de Conflictos de Dependencias (*Multi-Venv*)

Grounded-SAM involucra la compilación de extensiones nativas en C++/CUDA (atención deformable multiescala) e interactúa con bibliotecas que evolucionan rápidamente (`transformers`, `torch`, `supervision`, `numpy`). Instalar todos los paquetes en un único entorno global o en el entorno base de LeRobot provoca **conflictos de dependencias (*version clashing*)**.

### Matriz de Incompatibilidades Conocidas

| Componente | Riesgo de Conflicto | Medida de Prevención Obligatoria |
| :--- | :--- | :--- |
| **NumPy** | NumPy 2.x rompe la ABI de C en `pycocotools` y Grounding DINO (`ValueError: numpy.dtype size changed`). | Fijar estrictamente `"numpy<2.0.0"`. |
| **PyTorch & CUDA Toolkit** | Los módulos C++ (`_C`) de Grounding DINO dependen rígidamente de la ABI de Torch y la versión de `nvcc`. Actualizar Torch descompila la extensión. | Compilar Grounding DINO contra el PyTorch exacto del entorno con `BUILD_WITH_CUDA=1`. |
| **Transformers** | Grounding DINO histórico depende de firmas 4.x (`get_extended_attention_mask`), mientras que VLAs modernos usan 4.45+ o 5.x. | Utilizar el fork parcheado [`dcuevasa/Grounded-Segment-Anything`](https://github.com/dcuevasa/Grounded-Segment-Anything) o aislar en venv dedicado. |
| **Supervision** | Versiones recientes (`>=0.20`) rompieron compatibilidad con las funciones de anotación de Grounded-SAM. | Fijar `supervision==0.10.0`. |
| **Segment Anything (SAM)** | Puede forzar actualizaciones no deseadas de `torchvision`. | Instalar siempre con bandera `--no-deps`. |

---

### Esquema Recomendado: Arquitectura Multi-Venv

```mermaid
graph TD
    subgraph Host["Sistema Host / Estación de Trabajo"]
        VenvMain["venv-lerobot (Control y Políticas)<br/>LeRobot 0.6.1 + PyTorch + PyAV<br/>Entrenamiento ACT / Diffusion"]
        VenvYOLO["venv-yolo (Detección Rápida)<br/>Ultralytics YOLOv8 / YOLO11<br/>Inferencia a 30+ FPS"]
        VenvGSAM["venv-grounded-sam (Grounding y Segmentación)<br/>Grounding DINO (CUDA _C) + SAM ViT-B/H<br/>Transformers + NumPy < 2.0"]
        DockerEnv["Contenedor Docker (pgx-training:0.6.1)<br/>Todo preinstalado y aislado en NVIDIA Blackwell GB10<br/>Cero conflicto con el host"]
    end

    VenvMain -.->|Descubrimiento automático| VenvGSAM
    VenvMain -.->|Descubrimiento automático| VenvYOLO
```

---

### Procedimiento de Instalación Paso a Paso (Entorno Host Dedicado)

Si no se utiliza el contenedor Docker de la PGX y se requiere instalar en una máquina local o estación de despliegue físico (con GPU NVIDIA):

#### 1. Crear el Entorno Virtual Aislado
```bash
python3 -m venv ~/venvs/grounded-sam
source ~/venvs/grounded-sam/bin/activate
pip install --upgrade pip setuptools wheel
```

#### 2. Instalar PyTorch Compatible con el CUDA del Host
Verificar la versión instalada de CUDA (`nvcc --version` o `nvidia-smi`):
```bash
# Ejemplo para CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### 3. Clonar el Fork Parcheado
```bash
cd ~/Tesis
git clone https://github.com/dcuevasa/Grounded-Segment-Anything
cd Grounded-Segment-Anything
```

#### 4. Instalar Dependencias con Banderas de Protección
```bash
# Instalar dependencias fijando NumPy y Supervision
pip install "numpy<2.0.0" pycocotools addict yapf timm supervision==0.10.0
pip install transformers

# Compilar kernels CUDA de Grounding DINO:
export CUDA_HOME=/usr/local/cuda
export BUILD_WITH_CUDA=1
cd GroundingDINO
pip install -e . --no-build-isolation
cd ..

# Instalar Segment Anything sin sobreescribir dependencias de PyTorch:
pip install -e segment_anything --no-deps
```

#### 5. Descargar Checkpoints Preentrenados
```bash
# Grounding DINO Swin-T
wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

# SAM ViT-Base (Rápido, ~25ms)
wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# SAM ViT-Huge (Máximo detalle, 2.4 GB)
wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

#### 6. Instalar `lerobot-vision-detector` en Modo Editable
```bash
cd ~/Tesis/lerobot-vision-detector
pip install -e . --no-deps
```

#### 7. Comprobación de Integridad
```bash
python -c "from grounded_sam import GroundedSAM; print('Grounded-SAM cargado sin conflictos!')"
```

