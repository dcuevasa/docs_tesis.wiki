# Guía de Ejecución: Suite `scripts/coffee`

> **Manual de Uso y Operación de Scripts**  
> Directorio local: [`scripts/coffee/`](file:///home/sinfonia/Documents/experiments/python_experiments/mujoco_lerobot/scripts/coffee)  
> Proyecto de Grado: *Hierarchical Mixture of Experts for Generalized Robotic Manipulation*

La suite `scripts/coffee` representa el entorno experimental donde se articulan todos los repositorios del proyecto. Contiene los lanzadores Bash organizados por etapas del flujo de trabajo: configuración, calibración, teleoperación asistida por visión, grabación de datasets, anotación y particionado en subtareas.

---

## 🛠️ 1. Configuración de Hardware y Entorno

Antes de cualquier operación, se debe verificar la conectividad de los actuadores y sensores.

### `set_variables.sh`
Es el archivo central de configuración de variables de entorno consumido por los demás scripts. Define:
* **Puertos Seriales:** `FOLLOWER_PORT="/dev/ttyACM0"` y `LEADER_PORT="/dev/ttyACM1"`.
* **Identificadores de Robot:** `FOLLOWER_ID="follower_arm_test4"` y `LEADER_ID="leader_arm_test3"`.
* **Flags del Wrapper Físico:**
  * `ENABLE_EE_POSE="true"`: Inyecta cinemática directa (posición y cuaternión del efector final).
  * `ENABLE_DEPTH="true"`: Activa captura de mapas de profundidad métrica de la RealSense.
* **Cámaras Activas:** Toggles para `USE_CAM_HIGH` (Intel RealSense D435i por número de serie) y `USE_CAM_WRIST` (Arducam OV9281 por ruta persistente en `/dev/v4l/by-id/`).
* **Metadatos de Dataset:** `REPO_ID`, `NUM_EPISODES` y `TASK_DESC`.

```bash
# Otorgar permisos y cargar variables
bash scripts/coffee/set_variables.sh
```

### Scripts de Apoyo de Hardware:
* `setup_follower_motors.sh`: Configura baudrate y parámetros de comunicación de los servomotores Feetech STS3215.
* `list_cameras.sh`: Ejecuta `v4l2-ctl --list-devices` para identificar índices y rutas `/dev/video*`.
* `list_classes.sh`: Consulta las clases disponibles en el modelo de visión actual con `lerobot-vision-list-classes`.
* `reset_rerun.sh`: Limpia la memoria caché del visualizador Rerun con `rerun reset`.

---

## ⚖️ 2. Calibración de Brazos

Cada vez que se reconectan los brazos o cambian las condiciones iniciales, es obligatorio verificar la calibración cero.

* **Calibrar el brazo Follower (Esclavo):**
  ```bash
  bash scripts/coffee/calibrate_follower_coffee.sh
  ```
  Ejecuta `lerobot-calibrate --robot.type=so101_follower` para fijar límites mecánicos y offsets articulares.

* **Calibrar el brazo Leader (Maestro):**
  ```bash
  bash scripts/coffee/calibrate_leader_coffee.sh
  ```
  Ejecuta `lerobot-calibrate --teleop.type=so101_leader` para sincronizar los potenciómetros/encoders del teleoperador.

---

## 🎮 3. Modos de Teleoperación

### A. Teleoperación Clásica Leader-Follower
* `simple_teleop_coffee.sh`: Teleoperación básica articular directa entre líder y esclavo (sin cámaras).
* `cameras_teleop.sh`: Teleoperación con visualización en tiempo real de ambas cámaras (`cam_high` y `cam_wrist`).
* `camera_wrist_teleop.sh`: Teleoperación enfocada únicamente con la cámara de muñeca.

### B. Teleoperación con Cinemática Inversa (IK Web 3D)
Integrada con [`lerobot_teleoperator_so101_ik`](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik):
* `ik_teleop.sh`: Control cartesiano mediante interfaz web 3D Viser (`--teleop.type=so101_ik`).
* `ik_cameras_teleop.sh`: Control IK asistido por video multi-cámara.

### C. Teleoperación Asistida con Visión por Computador (`lerobot-vision-detector`)
Permite teleoperar mientras el pipeline de visión detecta o enmascara objetos diana en tiempo real:
* **Bounding Box sobre la taza (`cameras_teleop_detected.sh`):**
  ```bash
  # Uso: bash scripts/coffee/cameras_teleop_detected.sh [objeto] [modo]
  bash scripts/coffee/cameras_teleop_detected.sh mug bbox
  ```
* **Detección por Vocabulario Abierto con YOLO-World (`cameras_teleop_open_vocab.sh`):**
  ```bash
  # Permite detectar conceptos en lenguaje natural como "green tape" o "coffee cup"
  bash scripts/coffee/cameras_teleop_open_vocab.sh "coffee cup" bbox yolov8s-worldv2.pt
  ```
* **Máscara de Segmentación de Instancia sobre la taza (`teleop_mask_mug.sh`):**
  ```bash
  # Aplica máscara pixel a pixel sobre la taza usando yolov8n-seg.pt
  bash scripts/coffee/teleop_mask_mug.sh "cup,mug" all yolov8n-seg.pt
  ```

---

## 🔴 4. Grabación de Datasets

### A. Prueba de Grabación Local
`test_custom_record.sh`: Ejecuta una grabación de prueba local (sin subir a la nube) con el wrapper de hardware extendido `so101_physical_wrapped`:
```bash
bash scripts/coffee/test_custom_record.sh
```
Registra episodios almacenando poses cartesianas del efector final, profundidad y video sincronizado.

### B. Grabación Completa con Sincronización al Hub
`test_cloud_record.sh`: Graba sesiones completas de demostraciones teleoperadas y las sube automáticamente a Hugging Face Hub bajo la cuenta configurada:
```bash
bash scripts/coffee/test_cloud_record.sh
```
Parámetros configurables en `set_variables.sh`:
* `REPO_ID`: Repositorio destino en HF Hub (ej. `bendca61/so101-coffee-dataset-v1`).
* `NUM_EPISODES`: Número de episodios a capturar en la sesión.
* `TASK_DESC`: Descripción en lenguaje natural de la meta demostrada.

---

## 🏷️ 5. Flujo de Anotación y Generación de Subtareas

Una vez capturado el dataset con la tarea de café, se procede a su segmentación en subtareas:

### 1. Iniciar el Servidor de Anotación
`run_annotations_backend.sh`: Inicia simultáneamente el backend FastAPI (puerto `7861`) y el frontend Next.js (puerto `3000`) de [`lerobot-dataset-visualizer`](https://github.com/dcuevasa/lerobot-dataset-visualizer):
```bash
bash scripts/coffee/run_annotations_backend.sh
```
* **Frontend:** Abrir en el navegador [http://localhost:3000](http://localhost:3000).
* **Acción:** Navegar al dataset grabado, seleccionar los episodios y marcar los intervalos de tiempo de cada subtarea (`pick_mug`, `place_mug`, `press_button`).

### 2. Sincronizar Anotaciones con Hugging Face Hub
`send_annotations_hub.sh`: Lanza una petición HTTP contra el backend local para consolidar y subir las anotaciones a la rama del dataset en Hugging Face:
```bash
bash scripts/coffee/send_annotations_hub.sh
```

### 3. Dividir el Dataset en Micro-Datasets de Subtareas
`split_subtasks.sh`: Ejecuta `split_dataset.py` de [`FLAG-Embodied-data`](https://github.com/FLAGlab/FLAG-Embodied-data) para generar repositorios independientes por subtarea:
```bash
bash scripts/coffee/split_subtasks.sh bendca61/so101-coffee-dataset-v1
```
* **Resultado:** Crea subdatasets etiquetados (ej. `bendca61/so101-coffee-dataset-v1-subtask-0`, `subtask-1`, etc.) con videos recortados y re-indexados listos para entrenar.

### 4. Poda de Características para Entrenamiento ACT
`prune_dataset_act.sh`: Elimina canales no requeridos por la arquitectura de la política motora:
```bash
bash scripts/coffee/prune_dataset_act.sh
```
Ejecuta `prune_dataset.py` con `--drop_depth` y `--drop_ee` para garantizar compatibilidad con el entrenamiento estándar de ACT / Diffusion Policy de LeRobot.
