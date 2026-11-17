# Ecosistema y Repositorios

## 1. FLAG-Embodied-data
* **Repositorio en GitHub:** [FLAGlab/FLAG-Embodied-data](https://github.com/FLAGlab/FLAG-Embodied-data)
* **Objetivo:** Captura, ingestión, preprocesamiento y partición de datasets robóticos tanto en hardware real (SO-101) como en simulación (MuJoCo).

### Módulos y Scripts Clave:
* `lerobot_record_physical.py`: Script principal de grabación en hardware físico. Soporta teleoperación Leader-Follower, captura sincronizada de múltiples cámaras (Intel RealSense y cámaras USB), inyección de end-effector pose, canales de profundidad, descarte interactivo de episodios y carga automática al Hugging Face Hub.
* `lerobot_record_sim.py`: Pipeline equivalente para captura interactiva en entornos virtuales MuJoCo con reset configurable de escena.
* `split_dataset.py`: **Pilar del esquema de micro-expertos.** Analiza las anotaciones temporales creadas en el visualizador (`meta/lerobot_annotations.json` o columnas parquet de lenguaje) y divide un dataset compuesto en múltiples subdatasets específicos por subtarea (ej. `so101-mug-pick`, `so101-mug-place`), creando y subiendo los nuevos repositorios a Hugging Face.
* `prune_dataset.py`: Limpieza y optimización de datasets existentes. Permite eliminar canales no deseados (ej. remover matrices de profundidad o poses cartesianas) para adaptar el formato a lo requerido por políticas como ACT o Diffusion Policy.
* [`scripts/`](https://github.com/FLAGlab/FLAG-Embodied-data/tree/main/scripts): Suite centralizada de lanzadores Bash para configuración de hardware, calibración de motores, teleoperación asistida por visión (cajas, segmentación y vocabulario abierto), captura de datasets y particionado en subtareas.

---

## 2. lerobot-vision-detector
* **Repositorio en GitHub:** [dcuevasa/lerobot-vision-detector](https://github.com/dcuevasa/lerobot-vision-detector)
* **Objetivo:** Puente entre modelos de visión por computador profunda (YOLO Bounding Boxes, YOLO Segmentation, YOLO-World Open-Vocabulary, Grounded-SAM y SAM 2) y el ecosistema LeRobot.

### Capacidades Principales:
1. **Envoltorio en Tiempo Real (`MultiCameraVisionWrapper`):**  
   Interpreta múltiples flujos de cámara y aplica inferencia visual en tiempo real. Permite envolver únicamente cámaras específicas (por ejemplo, detectar la taza en la cámara cenital `cam_high` mientras se preserva intacta la cámara de muñeca `cam_wrist`).
2. **Backends de Visión Conmutables:**
   - **YOLOv8 / YOLO11:** Inferencia ultra-rápida de cajas y máscaras COCO.
   - **Grounded-SAM (`grounded_sam`):** Grounding DINO + SAM (ViT-B / ViT-H) para superación del ángulo cenital y detección de vocabulario abierto guiada por texto.
   - **SAM 2 Video Engine:** Propagación espacio-temporal de máscaras con seguimiento de memoria y WebUI interactiva para anotación de episodios de manipulación.
3. **Aumentación Offline de Datasets (`lerobot-vision-augment`):**  
   Procesa datasets pregrabados de LeRobot para sobreescribir o generar nuevas secuencias de video con detecciones o segmentaciones aplicadas.
4. **Puntos de Entrada CLI:**
   * `lerobot-vision-teleoperate`: Teleoperación con overlay de detección/segmentación en tiempo real.
   * `lerobot-vision-record`: Grabación directa de episodios con observaciones ya detectadas o segmentadas.
   * `lerobot-vision-eval`: Evaluación en vivo de políticas motrices donde la política recibe observaciones visuales procesadas.
   * `lerobot-vision-list-classes`: Inspección de clases detectables en modelos preentrenados (COCO / YOLO-World).

---

## 3. Grounded-Segment-Anything (Fork)
* **Repositorio en GitHub:** [dcuevasa/Grounded-Segment-Anything](https://github.com/dcuevasa/Grounded-Segment-Anything)
* **Objetivo:** Empaquetado de Grounded-SAM como biblioteca nativa de Python (`from grounded_sam import GroundedSAM`) para integración transparente en LeRobot sin dependencias sueltas.
* **Modelos integrados:** Grounding DINO Swin-T (`groundingdino_swint_ogc.pth`), Segment Anything ViT-B (`sam_vit_b_01ec64.pth`) y ViT-H (`sam_vit_h_4b8939.pth`).
* **Aislamiento de Entorno (Anti-Clash):** Debido a que Grounding DINO compila extensiones C++/CUDA nativas (`_C`), se ejecuta de manera 100% aislada dentro del contenedor Docker (`./rtx-training/docker/run.sh` en la RTX 5080 con `TORCH_CUDA_ARCH_LIST="12.0"` o `./pgx-training/docker/run.sh` en la PGX) o en un entorno virtual segregado (`~/venvs/grounded-sam`) para no colisionar con el stack de PyTorch o LeRobot. Ver guía detallada en [Aislamiento Visual: Grounded-SAM y SAM 2](Aislamiento-Visual-Grounded-SAM-y-Prompting).

---

## 4. lerobot-dataset-visualizer
* **Repositorio en GitHub:** [dcuevasa/lerobot-dataset-visualizer](https://github.com/dcuevasa/lerobot-dataset-visualizer)
* **Objetivo:** Suite web integral para la inspección visual, análisis estadístico de teleoperación y anotación temporal/espacial de datasets de LeRobot (formatos v2.0, v2.1 y v3.0).

### Arquitectura Técnica:
* **Frontend:** Desarrollado en Next.js 15, React 19, TypeScript y Tailwind CSS, gestionado con el empaquetador **Bun**. Incluye:
  * Reproductor de video multi-cámara sincronizado con gráficos de telemetría articular (posiciones, velocidades, esfuerzos).
  * Visor 3D URDF con renderizado de la trayectoria del efector final (*trail rendering*) compatible con el brazo SO-101.
  * Panel de control de calidad (*Action Insights* y *Filtering Panel*) para detectar episodios con movimientos bruscos o paradas muertas.
  * Panel de Anotaciones: Creación de subtareas atómicas (`subtask`), planes de alto nivel (`plan`), memorias, y preguntas/respuestas visuales (VQA) con dibujo interactivo de *bounding boxes* y *keypoints* sobre el video.
* **Backend:** Servicio FastAPI en Python (`backend/app.py`, ejecutado en el puerto `7861`) responsable de reescribir archivos Parquet locales y sincronizar los metadatos directamente contra Hugging Face Hub (`/api/push_to_hub`).

---

## 5. lerobot_teleoperator_so101_ik
* **Repositorio en GitHub:** [SinfonIAUniandes/lerobot_teleoperator_so101_ik](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik)
* **Objetivo:** Plugin de teleoperación mediante Cinemática Inversa (IK) en entorno web 3D y envoltorio avanzado de hardware para el SO-101.

### Componentes Clave:
* `so101_ik_teleop.py`: Servidor web local basado en [Viser](https://viser.studio/) que expone una interfaz 3D con un manipulador (*gizmo*) interactivo. El usuario arrastra el efector final en el espacio cartesiano y el solucionador cinemático [Pyroki](https://github.com/chungmin99/pyroki) calcula los ángulos articulares requeridos en tiempo real.
* `so101physicalwrapper.py`: Registra la subclase de robot `so101_physical_wrapped` en LeRobot. Envuelve el driver base del SO-101 e inyecta dinámicamente en el espacio de observaciones:
  * Cinemática directa del efector final: coordenadas cartesianas (`ee_pos_x`, `ee_pos_y`, `ee_pos_z`) y cuaternión de orientación (`ee_quat_x`, `ee_quat_y`, `ee_quat_z`, `ee_quat_w`).
  * Telemetría de profundidad calibrada de la cámara RealSense D435i (`cam_high_depth` y mapa de color `cam_high_depth_vis`).

---

## 6. Repositorios Complementarios del Ecosistema

* **`lerobot_robot_so101_mujoco`:**  
  [SinfonIAUniandes/lerobot_robot_so101_mujoco](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco) — Entorno de simulación física en MuJoCo para el brazo SO-101, modelado con mallas de alta precisión y límites articulares realistas.
* **`lerobot_teleoperator_so101_haptic`:**  
  [SinfonIAUniandes/lerobot_teleoperator_so101_haptic](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_haptic) — Interfaz de teleoperación con retroalimentación háptica y de fuerza.
* **`lerobot_teleoperator_so101_vuer`:**  
  [SinfonIAUniandes/lerobot_teleoperator_so101_vuer](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_vuer) — Interfaz de teleoperación inmersiva web basada en WebXR / Vuer.
* **`rtx-training` & `pgx-training`:**  
  Suites de contenedores Docker (`rtx-lerobot:0.6.1` para `x86_64` RTX 5080 `sm_120` y `pgx-lerobot:0.6.1` para `aarch64` Lenovo PGX GB10 `sm_121`) basadas en `nvcr.io/nvidia/pytorch:25.09-py3`. Incluyen lanzadores sin `sudo` (`docker/run.sh`), scripts de aumentación visual offline (`02_augment_visual_prompt*.sh`), entrenamiento reproducible de ACT, SmolVLA y X-VLA (`03`–`06`), pruebas de humo (`smoke_test_env.py`) y publicación de checkpoints (`upload_checkpoint.py`). Ver [Entrenamiento RTX 5080 vs. PGX y LeLab (Docker)](Entrenamiento-PGX-y-LeLab-Docker).

---

## Mapa de Dependencias entre Módulos

```mermaid
flowchart TD
    subgraph Hardware_Real_o_Sim ["1. Hardware & Entorno"]
        SO101["Brazo SO-101 (Leader & Follower)"]
        MuJoCo["Simulador MuJoCo (lerobot_robot_so101_mujoco)"]
        Cameras["RealSense D435i + Arducam OV9281"]
    end

    subgraph Teleoperacion_y_Control ["2. Control & Wrappers"]
        IK["lerobot_teleoperator_so101_ik\n(Pyroki + Viser + so101_physical_wrapped)"]
        VisionDetector["lerobot-vision-detector\n(MultiCameraVisionWrapper)"]
    end

    subgraph Grabacion_y_Datasets ["3. Grabación & Curación"]
        FlagData["FLAG-Embodied-data\n(lerobot_record_physical.py)"]
        Prune["FLAG-Embodied-data\n(prune_dataset.py)"]
    end

    subgraph Anotacion_y_Division ["4. Anotación & Descomposición"]
        Visualizer["lerobot-dataset-visualizer\n(Next.js + FastAPI)"]
        Split["FLAG-Embodied-data\n(split_dataset.py)"]
    end

    subgraph Hub_y_Modelos ["5. Entrenamiento & Despliegue"]
        HFHub[("Hugging Face Hub\nDatasets")]
        ACT["Micro-Expertos (ACT / Diffusion Policy)"]
        Orchestrator["Orquestador VLM"]
    end

    SO101 --> IK
    MuJoCo --> IK
    Cameras --> VisionDetector
    IK --> FlagData
    VisionDetector --> FlagData
    FlagData --> HFHub
    HFHub --> Visualizer
    Visualizer -->|Anotaciones de Subtareas| Split
    Split -->|Datasets por Subtarea| HFHub
    HFHub --> Prune
    Prune --> ACT
    ACT --> Orchestrator
```
