# Proyecto de Grado: Hierarchical Mixture of Experts for Generalized Robotic Manipulation

## 1. Visión General del Proyecto

Los modelos robóticos de Inteligencia Artificial actuales basados en **VLA (*Vision-Language-Action*) monolíticos** intentan resolver la percepción, el razonamiento de alto nivel y el control motor continuo de bajo nivel dentro de una **única red neuronal gigante**. Aunque atractivos a nivel conceptual, presentan tres limitaciones críticas para su despliegue en entornos reales y hardware accesible:

1. **Inviabilidad Computacional (*Too Heavy*):** Requieren GPUs de alta gama y presentan una latencia elevada, haciendo inviable el control de bucle cerrado a alta frecuencia (30–60 Hz) en hardware de bajo costo.
2. **Olvido Catastrófico (*Catastrophic Forgetting*):** Al entrenar o adaptar el modelo a una nueva habilidad física, se degradan o destruyen las habilidades previamente aprendidas.
3. **Ambigüedad Visual (*Visual Ambiguity*):** Los comandos en lenguaje natural (ej. *"recoge la taza"*) fallan frecuentemente cuando el entorno contiene múltiples objetos distractores o visualmente similares.

### La Solución: Arquitectura de "Cerebro Dividido" (*Divided Brain*)

Este proyecto de grado propone desacoplar el razonamiento lógico de alto nivel del movimiento físico de bajo nivel a través de un esquema jerárquico:

* **El Orquestador (Nivel Alto - VLM / LLM):** Interpreta los comandos en lenguaje natural del usuario, descompone la meta global en una secuencia de subtareas atómicas y utiliza un modelo de visión por computador (YOLO / YOLO-World / Segmentación) para detectar, localizar y acotar el objeto de interés mediante *bounding boxes* o máscaras semánticas.
* **Los Micro-Expertos (Nivel Bajo - Políticas VLA / ACT / Diffusion):** Modelos motores pequeños, ligeros y altamente especializados que operan enfocándose únicamente en la región delimitada por la máscara o bounding box, eliminando la ambigüedad visual del entorno y ejecutando el control cinemático hacia los actuadores del robot en tiempo real.

---

## 2. Arquitectura del Sistema

La arquitectura global del sistema se estructura de la siguiente manera:

```mermaid
graph TD
    A[Cámaras] --> B[Modelo Bounding Boxes o Máscaras]
    B -->|Consume| C[VLM / Orquestador]
    C -->|Tiene Tools| D[Modelos VLA / ACT de Subtareas]
    D -->|Envía comandos| E[Joints del robot]
```

### Flujo de Datos y Decisión
1. **Percepción sensorial:** Cámaras cenitales (RGB-D) y de muñeca transmiten video continuo de la escena.
2. **Aislamiento visual:** El modelo de visión genera detecciones o segmentaciones dinámicas del objeto objetivo.
3. **Orquestación semántica:** El VLM contextualiza la escena, resuelve la intención de la tarea y selecciona la subtarea requerida invocándola como una herramienta (*Tool Call*).
4. **Despacho motor:** Se activa el micro-experto correspondiente (mediante **Model Swapping** dinámico) que recibe la observación acotada y comanda directamente los *joints* del brazo SO-101.

---

## 3. Repositorios y Ecosistema de Código

El proyecto integra de manera modular los siguientes repositorios de GitHub:

| Repositorio | Enlace GitHub | Rol en el Proyecto |
| :--- | :--- | :--- |
| **`FLAG-Embodied-data`** | [FLAGlab/FLAG-Embodied-data](https://github.com/FLAGlab/FLAG-Embodied-data) ([scripts](https://github.com/FLAGlab/FLAG-Embodied-data/tree/main/scripts)) | Grabación con SO-101, preprocesamiento, suite de teleoperación, poda (`prune_dataset.py`) y partición de datasets en subtareas (`split_dataset.py`). |
| **`lerobot-vision-detector`** | [dcuevasa/lerobot-vision-detector](https://github.com/dcuevasa/lerobot-vision-detector) | Wrapper de visión multi-cámara en tiempo real con YOLO (Bbox, Seg, Open-Vocab), Grounded-SAM, SAM 2 y aumentación offline de datasets. |
| **`Grounded-Segment-Anything`** | [dcuevasa/Grounded-Segment-Anything](https://github.com/dcuevasa/Grounded-Segment-Anything) | Fork de Grounded-SAM empaquetado como módulo de Python (Grounding DINO + SAM ViT-B / ViT-H) para superación del ángulo cenital. |
| **`lerobot-dataset-visualizer`** | [dcuevasa/lerobot-dataset-visualizer](https://github.com/dcuevasa/lerobot-dataset-visualizer) | Aplicación web interactiva (Next.js + FastAPI) para visualización 3D, inspección de trayectorias y anotación de subtareas en Hugging Face Hub. |
| **`lerobot_teleoperator_so101_ik`** | [SinfonIAUniandes/lerobot_teleoperator_so101_ik](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik) | Teleoperación por Cinemática Inversa (IK) en 3D (Viser + Pyroki) y wrapper de hardware `so101_physical_wrapped` (EE pose y profundidad). |
| **`lerobot_robot_so101_mujoco`** | [SinfonIAUniandes/lerobot_robot_so101_mujoco](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco) | Entorno de simulación en MuJoCo para experimentación y validación sintética. |
| **`leLab`** | [dcuevasa/leLab](https://github.com/dcuevasa/leLab) | Interfaz web (FastAPI + React) adaptada para correr 100% dockerizada en **Workstation RTX 5080 (`rtx-training`)** y **Lenovo PGX (`pgx-training`)** para entrenar políticas SmolVLA, X-VLA, Diffusion y ACT. |
| **`rtx-training` / `pgx-training`** | Local / [dcuevasa/docs_tesis](https://github.com/dcuevasa/docs_tesis) | Entornos 100% dockerizados (`rtx-lerobot:0.6.1` en `x86_64` `sm_120` y `pgx-lerobot:0.6.1` en `aarch64` `sm_121`) con scripts de poda, aumentación Grounded-SAM/SAM 2 y entrenamiento CLI de ACT, SmolVLA y X-VLA. |

---

## 4. Navegación de la Documentación

Explore los capítulos detallados de esta wiki:

1. [**Arquitectura del Sistema**](https://github.com/dcuevasa/docs_tesis/wiki/Arquitectura-del-Sistema) — Análisis detallado del orquestador, micro-expertos, model swapping vs. LoRA switching y flujo de inferencia.
2. [**Ecosistema y Repositorios**](https://github.com/dcuevasa/docs_tesis/wiki/Ecosistema-y-Repositorios) — Ficha técnica de cada repositorio de GitHub, arquitectura interna, CLIs e instalación.
3. [**Pipeline de Datos y Subtareas**](https://github.com/dcuevasa/docs_tesis/wiki/Pipeline-de-Datos-y-Subtareas) — Ciclo de vida del dato: teleoperación, detección de visión, anotación temporal, corte en subtareas y poda.
4. [**Aislamiento Visual: Grounded-SAM y SAM 2**](https://github.com/dcuevasa/docs_tesis/wiki/Aislamiento-Visual-Grounded-SAM-y-Prompting) — Solución a la perspectiva cenital (*top-down*), seguimiento temporal con SAM 2 y desacoplamiento semántico en el prompting de VLAs (SmolVLA) y ACT.
5. [**Reporte de avances: COCO y YCB**](https://github.com/dcuevasa/docs_tesis/wiki/Reporte-de-Avances-y-Subtareas-COCO-YCB) — Propuesta de objetos, tareas de cocina, catálogo de subtareas y ruta futura hacia YCB.
6. [**Guía de Scripts (FLAG-Embodied-data)**](https://github.com/dcuevasa/docs_tesis/wiki/Guia-de-Scripts-Coffee) — Manual paso a paso de ejecución de la suite de scripts centralizada en [FLAG-Embodied-data/scripts](https://github.com/FLAGlab/FLAG-Embodied-data/tree/main/scripts).
7. [**Hardware y Configuración Experimental**](https://github.com/dcuevasa/docs_tesis/wiki/Hardware-y-Configuracion) — Especificaciones del brazo SO-101, cámaras RealSense D435i / Arducam, puertos seriales y simulación MuJoCo.
8. [**Entrenamiento PGX vs. RTX 5080 y LeLab (Docker)**](https://github.com/dcuevasa/docs_tesis/wiki/Entrenamiento-PGX-y-LeLab-Docker) — Entorno 100% dockerizado (`rtx-training` y `pgx-training`), comparativa empírica **RTX 5080 (16 GB) vs. Lenovo PGX (GB10 128 GB)**, hiperparámetros y métricas de **ACT**, **SmolVLA**, **X-VLA** y **Diffusion Policy**, y subida de checkpoints a Hugging Face Hub.
9. [**Despliegue RTX 5070, Diagnóstico y Bitácora (`2026-10-20` – `2026-11-24`)**](https://github.com/dcuevasa/docs_tesis/wiki/Despliegue-RTX-5070-Diagnostico-y-Bitacora) — Correcciones críticas de control en tiempo real (`30 Hz`, `policy.reset()`, contención OpenMP, suavizado SmolVLA Opción 1), recuperación de `1,785` frames desde `.rrd`, auditoría de los `74` episodios, **benchmark comparativo completo de 7 políticas (ACT / Diffusion / SmolVLA / X-VLA)**, ablación multi-fase `cam_high` vs. `cam_wrist` y protocolo de pruebas físicas en laboratorio.
10. [**Handoff RTX 5080 $\to$ Laptop RTX 5070 (`2026-11-24`)**](https://github.com/dcuevasa/docs_tesis/wiki/Handoff-RTX-5080-a-Laptop-RTX-5070-2026-11-24) — Guía de sincronización Git sin conflictos en `SinfonIA`, registro generalista automático de telemetría física (`rollout_logging.py` / `EVAL_RESULTS_LOG.md`) e inventario ordenado de los `7` modelos listos para evaluación en robot real.
