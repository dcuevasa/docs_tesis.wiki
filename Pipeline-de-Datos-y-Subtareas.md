# Pipeline de Datos y Subtareas

> **Ciclo de Vida Completo del Dato: De la Teleoperación a los Micro-Expertos**  
> Proyecto de Grado: *Hierarchical Mixture of Experts for Generalized Robotic Manipulation*

El éxito de una arquitectura jerárquica de mezcla de expertos radica en la calidad, consistencia y granularidad de los datos que alimentan a cada micro-modelo. A diferencia de los enfoques monolíticos donde se graba una tarea completa de principio a fin y se entrena una sola red, nuestro flujo de trabajo descompone rigurosamente las trayectorias en **habilidades atómicas (*subtasks*)**.

---

## 🔄 El Ciclo de Vida del Dato en 6 Fases

```mermaid
flowchart TD
    Fase1["<b>Fase 1: Demostración & Grabación</b><br/>Teleoperación Leader-Follower o IK<br/>Captura RGB-D + Muñeca + EE Pose"]
    Fase2["<b>Fase 2: Aislamiento Visual</b><br/>Detección / Segmentación YOLO<br/>Overlays de Bounding Boxes o Máscaras"]
    Fase3["<b>Fase 3: Anotación Temporal</b><br/>lerobot-dataset-visualizer<br/>Marcado de límites inicio/fin de subtareas"]
    Fase4["<b>Fase 4: Descomposición Automática</b><br/>split_dataset.py (FLAG-Embodied-data)<br/>Extracción de subdatasets independientes"]
    Fase5["<b>Fase 5: Poda & Normalización</b><br/>prune_dataset.py<br/>Filtrado de canales para ACT / Diffusion"]
    Fase6["<b>Fase 6: Entrenamiento & Despliegue</b><br/>Entrenamiento de micro-políticas aisladas<br/>Registro en el catálogo de herramientas del VLM"]

    Fase1 --> Fase2
    Fase2 --> Fase3
    Fase3 --> Fase4
    Fase4 --> Fase5
    Fase5 --> Fase6
```

---

## 📹 Fase 1: Demostración Humana y Teleoperación

La captura de demostraciones expertas se ejecuta sobre el brazo SO-101 mediante dos modalidades operativas:

1. **Teleoperación Leader-Follower Directa:**  
   El operador humano manipula un brazo maestro (*Leader*) idéntico en geometría. Las posiciones articulares se transmiten mediante serial (`/dev/ttyACM1` → `/dev/ttyACM0`) a 30 Hz.
2. **Teleoperación por Cinemática Inversa (IK):**  
   A través de [`lerobot_teleoperator_so101_ik`](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik), el operador controla la pose 3D del efector final desde un navegador web mediante un gizmo interactivo.

### Observaciones Registradas
Cada cuadro del dataset almacena:
* **Video Cenital (`cam_high`):** Flujo RGB a 640x480 (30 fps) desde la cámara Intel RealSense D435i.
* **Profundidad Calibrada (`cam_high_depth`):** Matriz de profundidad métrica y visualización de mapa de calor (`cam_high_depth_vis`).
* **Video de Muñeca (`cam_wrist`):** Flujo de primer plano a 640x480 (30 fps) desde la cámara Arducam OV9281 montada en el gripper.
* **Cinemática Articular:** Ángulos, velocidades y esfuerzos de los 6 servomotores STS3215.
* **Cinemática Cartesiana del Efector Final:** Posición `(x, y, z)` y cuaternión `(qx, qy, qz, qw)` inyectados por `So101PhysicalWrapper`.

---

## 🎯 Fase 2: Aislamiento Visual con `lerobot-vision-detector`

Para que los micro-expertos no sufran de ambigüedad visual en mesas con desorden, las observaciones visuales son condicionadas:

* **Inferencia en Vivo durante la Grabación:** Con `lerobot-vision-record`, las cámaras registran las observaciones directamente con el recuadro o máscara sobre el objeto.
* **Aumentación Offline:** Con `lerobot-vision-augment`, un dataset previamente grabado en bruto es procesado por lotes para sobreescribir los videos agregando detecciones de YOLOv8, YOLO-World (Open-Vocabulary) o segmentación por instancias.

---

## 🏷️ Fase 3: Anotación Temporal en `lerobot-dataset-visualizer`

Una vez el dataset es subido a Hugging Face Hub (o almacenado localmente), el equipo de investigación utiliza la interfaz web de [`lerobot-dataset-visualizer`](https://github.com/dcuevasa/lerobot-dataset-visualizer):

1. **Inspección de Calidad:** Se revisan las trayectorias de los joints y el efector final en el visor 3D para descartar episodios con movimientos espasmódicos o fallas mecánicas.
2. **Definición de Subtareas:** En el panel de anotaciones, el usuario marca los intervalos de tiempo exactos correspondientes a cada fase atómica. Por ejemplo:
   * `[Frame 0 – Frame 85]`: `pick_mug` (Acercamiento y agarre de la taza).
   * `[Frame 86 – Frame 190]`: `place_mug_under_machine` (Traslado y posicionamiento en la base de la cafetera).
   * `[Frame 191 – Frame 240]`: `press_coffee_button` (Presión del interruptor de encendido).
3. **Publicación de Metadatos:** El backend FastAPI (`/api/push_to_hub`) guarda las anotaciones directamente en el repositorio de Hugging Face (`meta/lerobot_annotations.json` y metadatos parquet).

---

## ✂️ Fase 4: Partición Automatizada con `split_dataset.py`

El script `split_dataset.py` de [`FLAG-Embodied-data`](https://github.com/FLAGlab/FLAG-Embodied-data) toma el dataset maestro y las anotaciones generadas:

```bash
python FLAG-Embodied-data/split_dataset.py \
  --input_repo "bendca61/so101-coffee-full-v1" \
  --annotation_type subtask \
  --output_dir "./split_subdatasets" \
  --push_to_hub \
  --hub_repo_prefix "bendca61/so101-subtask" \
  --hf_token "${HF_TOKEN}" \
  --overwrite
```

### Operaciones Internas Realizadas por `split_dataset.py`:
1. **Recorte de Video Sin Pérdida:** Utiliza decodificación precisa de cuadros (`decode_video_frames`) para extraer únicamente los segmentos temporales de cada subtarea, re-indexando los timestamps a partir de `t = 0.0`.
2. **Re-alineación de Acciones:** Ajusta los índices de estado (`episode_index`, `frame_index`) preservando la coherencia entre frames de video y valores articulares.
3. **Generación de Subdatasets Autónomos:** Cada subtarea se convierte en un dataset LeRobot completamente funcional y autocontenido (ej. `so101-subtask-pick-mug`, `so101-subtask-place-mug`).

---

## 🧹 Fase 5: Poda de Datos con `prune_dataset.py`

Antes de entrenar un micro-modelo (como ACT), es indispensable que el espacio de estados coincida exactamente con las entradas esperadas por la red neuronal.

El script `prune_dataset.py` permite:
* Eliminar canales pesados innecesarios (ej. `--drop_depth` para descartar los canales de profundidad si solo se entrenará con RGB).
* Eliminar telemetría redundante (ej. `--drop_ee` si la política solo predice ángulos articulares en lugar de coordenadas cartesianas).
* Limpiar columnas obsoletas de parquet y regenerar `info.json`.

---

## 🚀 Fase 6: Entrenamiento de Micro-Expertos y Despliegue

Con cada subdataset limpio y aislado:
1. Se entrena una política motora (usando el entrenador nativo de LeRobot para ACT o Diffusion Policy) por cada subtarea.
2. Cada modelo resultante es liviano (unos pocos cientos de megabytes) y converge en una fracción del tiempo requerido por un VLA gigante.
3. Los modelos resultantes se integran en el catálogo del **Orquestador**, listos para ser invocados dinámicamente mediante **Model Swapping**.
