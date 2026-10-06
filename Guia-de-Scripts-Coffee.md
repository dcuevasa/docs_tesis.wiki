# Guía de Ejecución: Scripts de FLAG-Embodied-data

Repositorio en GitHub: [FLAGlab/FLAG-Embodied-data/scripts](https://github.com/FLAGlab/FLAG-Embodied-data/tree/main/scripts)

La suite de scripts operativos del proyecto se encuentra centralizada y versionada dentro de la carpeta [`scripts/` del repositorio FLAG-Embodied-data](https://github.com/FLAGlab/FLAG-Embodied-data/tree/main/scripts). Esta suite agrupa los lanzadores Bash organizados por etapas de trabajo: configuración de puertos y hardware, calibración de brazos, teleoperación asistida por visión por computador, grabación de datasets, anotación temporal y particionado en subtareas.

Para ejecutar cualquiera de estos scripts, sitúate en el directorio de scripts del repositorio:

```bash
cd FLAG-Embodied-data/scripts
```

---

## 1. Configuración de Hardware y Entorno

Antes de cualquier operación, se debe verificar la conectividad de los actuadores y sensores.

### [`set_variables.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/set_variables.sh)
Es el archivo central de configuración de variables de entorno consumido por los demás lanzadores. Define:
* **Puertos Seriales:** `FOLLOWER_PORT="/dev/ttyACM0"` y `LEADER_PORT="/dev/ttyACM1"`.
* **Identificadores de Robot:** `FOLLOWER_ID="follower_arm_test4"` y `LEADER_ID="leader_arm_test3"`.
* **Flags del Wrapper Físico:**
  * `ENABLE_EE_POSE="true"`: Inyecta cinemática directa (posición cartesiana y cuaternión del efector final).
  * `ENABLE_DEPTH="true"`: Activa captura de mapas de profundidad métrica de la RealSense.
* **Cámaras Activas:** Toggles para `USE_CAM_HIGH` (Intel RealSense D435i por número de serie) y `USE_CAM_WRIST` (Arducam OV9281 / UC684 por ruta persistente en `/dev/v4l/by-id/`).
* **Metadatos de Dataset:** `REPO_ID`, `NUM_EPISODES` y `TASK_DESC`.

```bash
# Otorgar permisos y cargar variables
bash set_variables.sh
```

### Scripts de Apoyo de Hardware:
* [`setup_follower_motors.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/setup_follower_motors.sh): Configura baudrate y parámetros de comunicación de los servomotores Feetech STS3215.
* [`list_cameras.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/list_cameras.sh): Ejecuta `v4l2-ctl --list-devices` para identificar índices y rutas `/dev/video*`.
* [`list_classes.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/list_classes.sh): Consulta las clases disponibles en el modelo de visión actual con `lerobot-vision-list-classes`.
* [`reset_rerun.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/reset_rerun.sh): Limpia la memoria caché del visualizador Rerun con `rerun reset`.

---

## 2. Calibración de Brazos

Cada vez que se reconectan los brazos o cambian las condiciones iniciales, es obligatorio verificar la calibración cero.

* **Calibrar el brazo Follower (Esclavo):**
  ```bash
  bash calibrate_follower_coffee.sh
  ```
  Enlace: [`calibrate_follower_coffee.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/calibrate_follower_coffee.sh). Ejecuta `lerobot-calibrate --robot.type=so101_follower` para fijar límites mecánicos y offsets articulares.

* **Calibrar el brazo Leader (Maestro):**
  ```bash
  bash calibrate_leader_coffee.sh
  ```
  Enlace: [`calibrate_leader_coffee.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/calibrate_leader_coffee.sh). Ejecuta `lerobot-calibrate --teleop.type=so101_leader` para sincronizar los potenciómetros/encoders del teleoperador.

---

## 3. Modos de Teleoperación

### A. Teleoperación Clásica Leader-Follower
* [`simple_teleop_coffee.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/simple_teleop_coffee.sh): Teleoperación básica articular directa entre líder y esclavo (sin cámaras).
* [`cameras_teleop.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/cameras_teleop.sh): Teleoperación con visualización en tiempo real de ambas cámaras (`cam_high` y `cam_wrist`).
* [`camera_wrist_teleop.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/camera_wrist_teleop.sh): Teleoperación enfocada únicamente con la cámara de muñeca.

### B. Teleoperación con Cinemática Inversa (IK Web 3D)
Integrada con [lerobot_teleoperator_so101_ik](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik):
* [`ik_teleop.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/ik_teleop.sh): Control cartesiano mediante interfaz web 3D Viser (`--teleop.type=so101_ik`).
* [`ik_cameras_teleop.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/ik_cameras_teleop.sh): Control IK asistido por video multi-cámara.
* [`ik_realsense_teleop.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/ik_realsense_teleop.sh): Control IK con visualización de cámara cenital RealSense.

### C. Teleoperación Asistida con Visión por Computador ([lerobot-vision-detector](https://github.com/dcuevasa/lerobot-vision-detector))
Permite teleoperar mientras el pipeline de visión detecta o enmascara objetos diana en tiempo real:
* **Bounding Box sobre el objeto diana:**
  ```bash
  # Uso: bash cameras_teleop_detected.sh [objeto] [modo]
  bash cameras_teleop_detected.sh mug bbox
  ```
  Enlace: [`cameras_teleop_detected.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/cameras_teleop_detected.sh).
* **Detección por Vocabulario Abierto con YOLO-World:**
  ```bash
  # Permite detectar conceptos en lenguaje natural como "green tape" o "coffee cup"
  bash cameras_teleop_open_vocab.sh "coffee cup" bbox yolov8s-worldv2.pt
  ```
  Enlace: [`cameras_teleop_open_vocab.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/cameras_teleop_open_vocab.sh).
* **Máscara de Segmentación de Instancia sobre la taza:**
  ```bash
  # Aplica máscara pixel a pixel sobre la taza usando yolov8n-seg.pt
  bash teleop_mask_mug.sh "cup,mug" all yolov8n-seg.pt
  ```
  Enlace: [`teleop_mask_mug.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/teleop_mask_mug.sh).

### D. Prueba de Hardware Extendido
* [`physical_robot_test.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/physical_robot_test.sh): Ejecuta teleoperación utilizando el robot `so101_physical_wrapped` con cálculo en tiempo real de la pose cartesiana del efector final y mapa de profundidad.

---

## 4. Grabación de Datasets

### A. Prueba de Grabación Local
[`test_custom_record.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/test_custom_record.sh): Ejecuta una grabación de prueba local (sin subir a la nube) con el wrapper de hardware extendido `so101_physical_wrapped`:
```bash
bash test_custom_record.sh
```
Registra episodios almacenando poses cartesianas del efector final, profundidad y video sincronizado.

### B. Grabación Completa con Sincronización al Hub
[`test_cloud_record.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/test_cloud_record.sh): Graba sesiones completas de demostraciones teleoperadas y las sube automáticamente a Hugging Face Hub bajo la cuenta configurada:
```bash
bash test_cloud_record.sh
```
Parámetros configurables en `set_variables.sh`:
* `REPO_ID`: Repositorio destino en HF Hub (ej. `bendca61/so101-coffee-dataset-v1`).
* `NUM_EPISODES`: Número de episodios a capturar en la sesión.
* `TASK_DESC`: Descripción en lenguaje natural de la meta demostrada.

---

## 5. Flujo de Anotación y Generación de Subtareas

Una vez capturado el dataset, se procede a su segmentación en subtareas:

### 1. Iniciar el Servidor de Anotación
[`run_annotations_backend.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/run_annotations_backend.sh): Inicia simultáneamente el backend FastAPI (puerto `7861`) y el frontend Next.js (puerto `3000`) de [lerobot-dataset-visualizer](https://github.com/dcuevasa/lerobot-dataset-visualizer):
```bash
bash run_annotations_backend.sh
```
* **Frontend:** Abrir en el navegador [http://localhost:3000](http://localhost:3000).
* **Acción:** Navegar al dataset grabado, seleccionar los episodios y marcar los intervalos de tiempo de cada subtarea (`pick_mug`, `place_mug`, `press_button`).

### 2. Sincronizar Anotaciones con Hugging Face Hub
[`send_annotations_hub.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/send_annotations_hub.sh): Lanza una petición HTTP contra el backend local para consolidar y subir las anotaciones a la rama del dataset en Hugging Face:
```bash
bash send_annotations_hub.sh bendca61/so101-coffee-dataset-v1
```

### 3. Dividir el Dataset en Micro-Datasets de Subtareas
[`split_subtasks.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/split_subtasks.sh): Ejecuta `split_dataset.py` de FLAG-Embodied-data para generar repositorios independientes por subtarea:
```bash
bash split_subtasks.sh bendca61/so101-coffee-dataset-v1
```
* **Resultado:** Crea subdatasets etiquetados (ej. `bendca61/so101-coffee-dataset-v1-subtask-0`, `subtask-1`, etc.) con videos recortados y re-indexados listos para entrenar.

### 4. Poda de Características para Entrenamiento ACT
[`prune_dataset_act.sh`](https://github.com/FLAGlab/FLAG-Embodied-data/blob/main/scripts/prune_dataset_act.sh): Elimina canales no requeridos por la arquitectura de la política motora:
```bash
bash prune_dataset_act.sh bendca61/so101-coffee-dataset-v1 bendca61/act-so101-coffee-dataset-v1
```
Ejecuta `prune_dataset.py` con `--drop_depth` y `--drop_ee` para garantizar compatibilidad con el entrenamiento estándar de ACT / Diffusion Policy de LeRobot.
