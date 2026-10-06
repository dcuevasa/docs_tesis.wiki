# Proyecto de Grado: Hierarchical Mixture of Experts for Generalized Robotic Manipulation

> **Arquitectura Jerárquica de Mezcla de Expertos para Manipulación Robótica Generalizada**  
> Trabajo de Grado — Ingeniería de Sistemas y Computación / Robótica  
> Proyecto desarrollado con soporte del ecosistema LeRobot, brazo robótico SO-101 e interfaces multimodales.

---

## 📌 1. Visión General del Proyecto

Los modelos robóticos de Inteligencia Artificial actuales basados en **VLA (*Vision-Language-Action*) monolíticos** intentan resolver la percepción, el razonamiento de alto nivel y el control motor continuo de bajo nivel dentro de una **única red neuronal gigante**. Aunque atractivos a nivel conceptual, presentan tres limitaciones críticas para su despliegue en entornos reales y hardware accesible:

1. **Inviabilidad Computacional (*Too Heavy*):** Requieren GPUs de alta gama y presentan una latencia elevada, haciendo inviable el control de bucle cerrado a alta frecuencia (30–60 Hz) en hardware de bajo costo.
2. **Olvido Catastrófico (*Catastrophic Forgetting*):** Al entrenar o adaptar el modelo a una nueva habilidad física, se degradan o destruyen las habilidades previamente aprendidas.
3. **Ambigüedad Visual (*Visual Ambiguity*):** Los comandos en lenguaje natural (ej. *"recoge la taza"*) fallan frecuentemente cuando el entorno contiene múltiples objetos distractores o visualmente similares.

### La Solución: Arquitectura de "Cerebro Dividido" (*Divided Brain*)

Este proyecto de grado propone desacoplar el razonamiento lógico de alto nivel del movimiento físico de bajo nivel a través de un esquema jerárquico:

* **El Orquestador (Nivel Alto - VLM / LLM):** Interpreta los comandos en lenguaje natural del usuario, descompone la meta global en una secuencia de subtareas atómicas y utiliza un modelo de visión por computador (YOLO / YOLO-World / Segmentación) para detectar, localizar y acotar el objeto de interés mediante *bounding boxes* o máscaras semánticas.
* **Los Micro-Expertos (Nivel Bajo - Políticas VLA / ACT / Diffusion):** Modelos motores pequeños, ligeros y altamente especializados que operan enfocándose únicamente en la región delimitada por la máscara o bounding box, eliminando la ambigüedad visual del entorno y ejecutando el control cinemático hacia los actuadores del robot en tiempo real.

---

## 🏛️ 2. Arquitectura del Sistema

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

## 🔗 3. Repositorios y Ecosistema de Código

El proyecto integra de manera modular los siguientes repositorios de GitHub:

| Repositorio | Enlace GitHub | Rol en el Proyecto |
| :--- | :--- | :--- |
| **`FLAG-Embodied-data`** | [FLAGlab/FLAG-Embodied-data](https://github.com/FLAGlab/FLAG-Embodied-data) | Grabación con SO-101, preprocesamiento, poda (`prune_dataset.py`) y partición de datasets en subtareas (`split_dataset.py`). |
| **`lerobot-vision-detector`** | [dcuevasa/lerobot-vision-detector](https://github.com/dcuevasa/lerobot-vision-detector) | Wrapper de visión multi-cámara en tiempo real con YOLO (Bbox, Seg, Open-Vocab) y aumentación offline de datasets. |
| **`lerobot-dataset-visualizer`** | [dcuevasa/lerobot-dataset-visualizer](https://github.com/dcuevasa/lerobot-dataset-visualizer) | Aplicación web interactiva (Next.js + FastAPI) para visualización 3D, inspección de trayectorias y anotación de subtareas en Hugging Face Hub. |
| **`lerobot_teleoperator_so101_ik`** | [SinfonIAUniandes/lerobot_teleoperator_so101_ik](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik) | Teleoperación por Cinemática Inversa (IK) en 3D (Viser + Pyroki) y wrapper de hardware `so101_physical_wrapped` (EE pose y profundidad). |
| **`lerobot_robot_so101_mujoco`** | [SinfonIAUniandes/lerobot_robot_so101_mujoco](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco) | Entorno de simulación en MuJoCo para experimentación y validación sintética. |

---

## ☕ 4. Caso Práctico: Suite `scripts/coffee`

En la carpeta [`scripts/coffee`](file:///home/sinfonia/Documents/experiments/python_experiments/mujoco_lerobot/scripts/coffee) se implementa y valida todo el flujo metodológico para la tarea compleja de preparación de café (manipulación de tazas, cápsulas, agarre de cinta y accionamiento):

* Calibración de motores Leader y Follower.
* Teleoperación directa Leader-Follower y mediante Cinemática Inversa (IK).
* Teleoperación asistida con detección en vivo (YOLO Bbox, Open-Vocabulary con YOLO-World, y Máscaras de segmentación de tazas).
* Grabación de datasets sincronizados con subida directa a Hugging Face Hub.
* Anotación visual temporal de subtareas y particionado automático en subdatasets de micro-expertos.

---

## 📚 5. Navegación de la Documentación

Explore los capítulos detallados de esta wiki:

1. [**Arquitectura del Sistema**](Arquitectura-del-Sistema.md) — Análisis detallado del orquestador, micro-expertos, model swapping vs. LoRA switching y flujo de inferencia.
2. [**Ecosistema y Repositorios**](Ecosistema-y-Repositorios.md) — Ficha técnica de cada repositorio de GitHub, arquitectura interna, CLIs e instalación.
3. [**Pipeline de Datos y Subtareas**](Pipeline-de-Datos-y-Subtareas.md) — Ciclo de vida del dato: teleoperación, detección de visión, anotación temporal, corte en subtareas y poda.
4. [**Guía de Scripts Coffee**](Guia-de-Scripts-Coffee.md) — Manual paso a paso de ejecución de los scripts en `scripts/coffee/`.
5. [**Hardware y Configuración Experimental**](Hardware-y-Configuracion.md) — Especificaciones del brazo SO-101, cámaras RealSense D435i / Arducam, puertos seriales y simulación MuJoCo.
