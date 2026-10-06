# Arquitectura del Sistema: Mezcla Jerárquica de Expertos

> **Documento de Diseño Arquitectural**  
> Proyecto de Grado: *Hierarchical Mixture of Experts for Generalized Robotic Manipulation*

---

## 1. El Problema de los Modelos VLA Monolíticos

En el estado del arte de la robótica impulsada por IA, la tendencia predominante son los modelos **VLA (*Vision-Language-Action*) de extremo a extremo** (como RT-2, OpenVLA, Octo). Estos intentan procesar imágenes sensoriales, comprender instrucciones en lenguaje natural y predecir directamente las trayectorias de control articular dentro de una **única red neuronal densa y monolítica**.

Sin embargo, para aplicaciones del mundo real con presupuestos y hardware moderados, este enfoque presenta tres barreras estructurales:

1. **Inviabilidad en Cómputo y Latencia (*Too Heavy*):**  
   Los modelos VLA cuentan con miles de millones de parámetros. Ejecutar inferencia a frecuencias de control estables (15–50 Hz) exige servidores GPU industriales. En computadores embebidos o estaciones de trabajo estándar, la latencia resultante genera inestabilidad y fallos en las trayectorias.
2. **Olvido Catastrófico (*Catastrophic Forgetting*):**  
   Al intentar entrenar al modelo en una nueva tarea o ajustar sus parámetros para un objeto diferente, los pesos compartidos sufren sobreescritura, degradando severamente el desempeño en destrezas previamente dominadas.
3. **Ambigüedad Visual y Distracción (*Visual Ambiguity*):**  
   Las instrucciones en texto libre como *"toma la taza"* resultan ambiguas en mesas con múltiples objetos, fondos desordenados o variaciones de iluminación. El modelo intenta prestar atención a toda la imagen, lo que incrementa el riesgo de colisión o fallo de agarre.

---

## 2. La Solución: Arquitectura de "Cerebro Dividido" (*Divided Brain*)

Para mitigar estas restricciones, este proyecto implementa un desacoplamiento estricto entre **razonamiento lógico y percepción semántica (nivel alto)** y **control físico y ejecución motora (nivel bajo)**.

```mermaid
graph TD
    A[Cámaras] --> B[Modelo Bounding Boxes o Máscaras]
    B -->|Consume| C[VLM / Orquestador]
    C -->|Tiene Tools| D[Modelos VLA / ACT de Subtareas]
    D -->|Envía comandos| E[Joints del robot]
```

### Componentes Principales

### 🧠 A. Orquestador de Alto Nivel (VLM / LLM + Detector Visual)
* **Responsabilidad:** Razonamiento estratégico, planificación de tareas, resolución de ambigüedad y supervisión del progreso.
* **Módulo de Visión:** Incorpora detectores rápidos (como YOLOv8, YOLO-World y modelos de segmentación por instancias). Identifica las coordenadas espaciales, cajas delimitadoras (*bounding boxes*) o máscaras de segmentación de los objetos relevantes.
* **Lógica del Orquestador:** El VLM recibe la instrucción del usuario (ej. *"prepara un café"*), observa las detecciones en la escena, desglosa la tarea en un grafo de subtareas atómicas y despacha la ejecución invocando herramientas (*Tools / Function Calling*).

### 🦾 B. Micro-Expertos de Bajo Nivel (Políticas VLA / ACT / Diffusion de Subtareas)
* **Responsabilidad:** Control dinámico fino y ejecución de trayectorias articulares en tiempo real.
* **Aislamiento Perceptual:** El micro-experto no necesita procesar toda la escena visual desordenada. Se le suministra la observación recortada o enmascarada del objeto objetivo (aislado por el detector).
* **Especialización:** Cada micro-experto es una política ligera (ej. entrenada con Action Chunking with Transformers - ACT, o Diffusion Policy) especializada en una única acción elemental (ej. `agarrar_taza`, `mover_hacia_cafetera`, `presionar_boton`).
* **Salida:** Envía secuencias de comandos de posición o velocidad directamente a los servomotores del brazo robótico (SO-101).

---

## 3. Estrategias de Enrutamiento y Ejecución

¿Cómo conmuta el sistema entre diferentes micro-expertos de forma segura y eficiente?

```mermaid
flowchart LR
    subgraph Entrada
        UserCmd["Instrucción Humana:\n'Prepara un café'"]
        Cams["Cámaras (RealSense + Muñeca)"]
    end

    subgraph Percepcion_y_Orquestacion ["Nivel Alto: Razonamiento & Visión"]
        YOLO["YOLO Detector / Seg\n(Bboxes & Máscaras)"]
        Orchestrator["Orquestador (VLM)\nPlanificador & Invocador de Tools"]
    end

    subgraph Enrutador ["Mecanismo de Despacho"]
        Router{"Model Swapping\nManager"}
    end

    subgraph MicroExpertos ["Nivel Bajo: Micro-Políticas Especializadas"]
        subgraph Exp1 ["Micro-Experto 1"]
            ACT1["ACT: Pick Mug\n(Entrada: Mug Mask/Crop)"]
        end
        subgraph Exp2 ["Micro-Experto 2"]
            ACT2["ACT: Place Under Spout\n(Entrada: Machine Crop)"]
        end
        subgraph Exp3 ["Micro-Experto 3"]
            ACT3["ACT: Press Button\n(Entrada: Button Crop)"]
        end
    end

    subgraph Hardware ["Actuación Física"]
        Robot["Brazo SO-101\n(Joint Commands a 30 Hz)"]
    end

    UserCmd --> Orchestrator
    Cams --> YOLO
    YOLO -->|Bounding Box / Máscara| Orchestrator
    Orchestrator -->|Tool: pick_mug| Router
    Router -->|Carga en Memoria| Exp1
    Exp1 --> Robot
    Robot -.->|Subtarea Completa| Orchestrator
    Orchestrator -->|Tool: place_under_spout| Router
    Router -->|Swapping| Exp2
    Exp2 --> Robot
```

### 1. Intercambio Dinámico de Modelos (*Dynamic Model Swapping*) — Enfoque Primario
* **Principio de Funcionamiento:** Los micro-modelos se almacenan como artefactos independientes en disco. Cuando el orquestador decide ejecutar una subtarea, se libera de la memoria GPU el micro-experto anterior y se monta el nuevo checkpoint correspondiente.
* **Garantía Estructural Anti-Olvido:** Dado que los pesos neuronales de cada micro-experto son físicamente independientes, es matemáticamente imposible que el entrenamiento de una nueva habilidad contamine o destruya el desempeño de las anteriores.
* **Eficiencia de Memoria:** Solo se mantiene un micro-modelo activo en la VRAM simultáneamente, permitiendo ejecutar el sistema en computadores personales o aceleradores modestos.

### 2. Conmutación por Adaptadores LoRA (*LoRA Switching*) — Línea Futura de Optimización
* **Principio de Funcionamiento:** Para entornos donde la latencia de carga de pesos desde disco sea una restricción, se mantiene un modelo motor base completamente congelado en GPU.
* **Mecanismo:** Únicamente se conmutan los adaptadores de bajo rango (*Low-Rank Adapters - LoRA*) asociados a cada subtarea. Las matrices de adaptación pesan solo unos pocos megabytes, permitiendo una transición entre subtareas prácticamente instantánea.

---

## 4. Aislamiento Visual mediante Bounding Boxes y Máscaras

Uno de los aportes centrales del diseño es cómo se acondiciona la entrada sensorial de los micro-expertos mediante el paquete [`lerobot-vision-detector`](https://github.com/dcuevasa/lerobot-vision-detector):

1. **Modo Bounding Box (`bbox`):**  
   El modelo detector traza la caja envolvente alrededor del objeto de interés. La política motora se enfoca espacialmente en esta región, minimizando el impacto de cambios en el fondo, objetos irrelevantes o personas en la sala.
2. **Modo Máscara de Segmentación (`mask`):**  
   Utilizando modelos como `yolov8n-seg.pt`, se calcula la segmentación pixel a pixel (ej. la taza de café). Esto permite superponer información visual de atención o filtrar el contexto no deseado.
3. **Modo Vocabulario Abierto (*Open-Vocabulary Detection*):**  
   Mediante `yolov8s-worldv2.pt`, el orquestador no está limitado a clases fijas de COCO. Si la orden menciona *"cinta verde"* o *"cápsula roja"*, el detector localiza dinámicamente el concepto en lenguaje natural en tiempo real sobre los flujos de las cámaras.

---

## 5. Ciclo de Ejecución de una Tarea Completa

A continuación se ilustra el ciclo de interacción en la tarea de café:

```mermaid
sequenceDiagram
    autonumber
    actor Usuario
    participant VLM as Orquestador (VLM)
    participant Vision as lerobot-vision-detector
    participant Swapper as Swapping Manager
    participant Policy as Micro-Experto (ACT)
    participant Robot as Brazo SO-101

    Usuario->>VLM: "Agarra la taza y colócala en la cafetera"
    VLM->>Vision: Consultar escena ("cup", "coffee machine")
    Vision-->>VLM: Bounding boxes y coordenadas visuales
    VLM->>VLM: Planifica: 1) Pick Mug -> 2) Place Under Machine
    
    rect rgb(240, 248, 255)
        Note over VLM,Policy: Fase 1: Subtarea 'Pick Mug'
        VLM->>Swapper: Invocar Tool: load_policy("act_pick_mug")
        Swapper->>Policy: Carga micro-experto 'act_pick_mug' en GPU
        loop Control en Bucle Cerrado (30 Hz)
            Vision->>Policy: Crop / Máscara de la taza
            Policy->>Robot: Comandos articulares (Joint Angles)
        end
        Robot-->>VLM: Confirmación de agarre exitoso
    end

    rect rgb(255, 248, 240)
        Note over VLM,Policy: Fase 2: Subtarea 'Place Under Machine'
        VLM->>Swapper: Invocar Tool: load_policy("act_place_mug")
        Swapper->>Policy: Descarga 'pick' -> Carga 'act_place_mug'
        loop Control en Bucle Cerrado (30 Hz)
            Vision->>Policy: Crop / Máscara de la cafetera
            Policy->>Robot: Comandos articulares (Joint Angles)
        end
        Robot-->>VLM: Brazo en posición final / Taza depositada
    end

    VLM->>Usuario: "Tarea completada con éxito."
```
