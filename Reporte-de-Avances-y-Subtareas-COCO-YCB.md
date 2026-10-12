# Reporte de avances e ideas: subtareas de manipulación con COCO y YCB

> **Estado:** propuesta de trabajo  
> **Propósito:** concretar un primer conjunto de tareas de manipulación y definir qué objetos conviene utilizar en las demostraciones iniciales.

## Resumen

La siguiente iteración del proyecto se enfocará en tareas domésticas de cocina que puedan descomponerse en acciones atómicas y ejecutarse con micro-expertos. Para reducir la ambigüedad visual del entorno, se propone comenzar con el modelo de detección basado en **COCO**, seleccionando objetos que tengan una correspondencia clara con sus clases.

El dataset **YCB** sigue siendo una referencia importante para robótica y sería deseable evaluar el sistema sobre él más adelante. Sin embargo, no se dispone actualmente de un modelo de *labels* de YOLO en tiempo real para las clases de YCB que pueda utilizarse directamente. Entrenar un detector propio para YCB es una tarea posterior; por eso, COCO se adopta como punto de partida práctico, no como reemplazo del estándar de evaluación robótica.

## Motivación de la elección de COCO

### Ventajas inmediatas

- Existen modelos YOLO preentrenados con clases de COCO y herramientas para inferencia en tiempo real.
- Las clases de COCO incluyen varios objetos habituales en una cocina: `bottle`, `bowl`, `cup`, `wine glass`, `banana`, `apple`, `orange`, `carrot`, `broccoli` y `knife`, entre otros.
- Las detecciones pueden alimentar el flujo existente de *bounding boxes* y el aislamiento visual de los micro-expertos.
- Permite validar rápidamente la descomposición de tareas, la captura de demostraciones y el entrenamiento de políticas sin introducir primero el coste de crear un detector nuevo.

### Limitaciones conocidas

COCO es un dataset de detección general, no un vocabulario completo de objetos de cocina ni un dataset diseñado específicamente para manipulación robótica. Por tanto:

- Las etiquetas no siempre distinguen la variante exacta del objeto que se desea manipular.
- La detección de una clase no garantiza que el objeto sea agarrable, que esté vacío o que contenga un líquido.
- Algunos objetos relevantes para las tareas pueden no tener una clase adecuada en COCO.
- Las *bounding boxes* no describen por sí solas el estado de la tarea, el contenido de un recipiente ni la relación espacial entre objetos.

Estas limitaciones deben resolverse en el orquestador y en las políticas motoras mediante contexto, precondiciones y verificación del resultado, no suponiendo que el detector resuelve toda la tarea.

## Criterio para seleccionar objetos

Para la primera colección de demostraciones se priorizarán objetos que cumplan la mayoría de estos criterios:

1. **Clase disponible en COCO:** la detección debe ser posible con un modelo preentrenado.
2. **Manipulación clara:** el objeto debe poder agarrarse con el gripper del SO-101.
3. **Relación funcional:** debe participar naturalmente en una acción como contener, verter, apilar, ordenar o trasladar.
4. **Baja ambigüedad inicial:** conviene usar objetos de tamaños y apariencias suficientemente diferentes.
5. **Repetibilidad:** la escena debe poder prepararse de forma consistente para obtener varias demostraciones.

### Objetos candidatos

| Grupo | Clases COCO candidatas | Uso inicial |
| --- | --- | --- |
| Recipientes | `bowl`, `cup`, `wine glass`, `bottle` | Recibir objetos, servir líquidos o transportar contenido |
| Frutas y alimentos | `banana`, `apple`, `orange`, `carrot`, `broccoli` | Clasificar, trasladar y colocar dentro de un recipiente |
| Utensilios | `knife`, `fork`, `spoon` | Ordenar o colocar en una zona designada, con precauciones de seguridad |
| Objetos auxiliares | `book`, `clock`, `remote` | Validar apilado, ordenamiento y colocación aunque no sean de cocina |

La selección final debe considerar también el peso, la geometría y el riesgo de daño. Por ejemplo, una copa de vino puede ser una buena clase visual para investigar, pero requiere una política de agarre y una velocidad de movimiento más conservadoras que una taza o un tazón.

## Tareas de alto nivel propuestas

Las tareas se expresan como instrucciones que el orquestador debe convertir en una secuencia de subtareas. Ejemplos iniciales:

- **Sirve una copa de vino.**
- **Ordena los objetos sobre la mesa.**
- **Pon las frutas en el tazón.**
- **Pon la fruta en el recipiente.**
- **Separa los utensilios y colócalos en su zona.**
- **Lleva la botella junto al tazón.**

Estas instrucciones no deben convertirse directamente en una única política. Cada una se descompone en operaciones atómicas, con un objeto fuente, un objeto destino y unas precondiciones explícitas.

## Catálogo inicial de subtareas

Las siguientes plantillas describen acciones que podrían convertirse en *tools* del orquestador y en datasets independientes de micro-expertos. `<objeto>` representa la instancia detectada, no solo el nombre de su clase.

### Selección y agarre

- `grasp_object_in_bounding_box(object)`
  - Acercar el efector a la *bounding box* seleccionada.
  - Cerrar el gripper y confirmar que el objeto quedó sujeto.
- `release_object(object)`
  - Abrir el gripper cuando se haya alcanzado la pose de destino.
- `regrasp_object(object)`
  - Ajustar el agarre cuando la orientación actual no permite ejecutar la siguiente acción.

### Traslado y colocación

- `move_holding_object(object, destination)`
- `place_object_next_to(object, reference_object)`
- `place_object_at(object, target_region)`
- `put_object_inside(object, container)`
- `pile_object_on_top_of(object, support_object)`

### Acciones con recipientes y líquidos

- `pour_liquid_from_held_object_into(source_object, destination_container)`
- `place_held_object_under(object, target_object)`
- `tilt_held_container_towards(container, destination_container)`

La acción de verter requiere más información que una detección COCO: orientación del recipiente, estimación de la pose, control de la velocidad y verificación de que el líquido fue servido. Debe tratarse como una subtarea de mayor riesgo y no como un simple traslado.

### Ordenamiento y organización

- `sort_object_into_group(object, group)`
- `arrange_object_at(object, target_region)`
- `move_object_away_from(object, reference_object)`
- `drag_held_object_across(object, surface_region)`

El arrastre solo debería habilitarse para objetos y superficies que no se dañen con el contacto. Para objetos frágiles o con líquido se priorizarán acciones de levantar, trasladar y colocar.

## Ejemplos de descomposición

### “Pon las frutas en el tazón”

1. Detectar las instancias `banana`, `apple` y/o `orange`, además del `bowl`.
2. Seleccionar una fruta y validar que su *bounding box* sea manipulable.
3. `grasp_object_in_bounding_box(fruit)`.
4. `put_object_inside(fruit, bowl)`.
5. `release_object(fruit)`.
6. Verificar que la fruta quedó dentro del tazón.
7. Repetir para las frutas restantes.

### “Ordena los objetos”

1. Detectar los objetos y las regiones de destino.
2. Resolver el orden de ejecución para evitar colisiones y oclusiones.
3. Para cada objeto: agarrar, trasladar, colocar y verificar.
4. Actualizar la escena después de cada colocación, porque las *bounding boxes* pueden cambiar.

### “Sirve una copa de vino”

1. Detectar la `bottle` y la `wine glass`.
2. Agarrar la botella desde una región segura.
3. Trasladarla a una pose de vertido sobre la copa.
4. Inclinar la botella de forma controlada.
5. Volver a una orientación estable y colocar o retirar la botella.
6. Verificar que la copa está en la zona esperada y que no se produjo una colisión.

Este ejemplo debe incorporarse después de validar primero el agarre, el traslado y la colocación de recipientes vacíos.

## Plan de trabajo inmediato

1. **Cerrar el vocabulario inicial:** elegir un conjunto pequeño de clases COCO y un inventario físico reproducible.
2. **Definir escenas y precondiciones:** especificar posiciones iniciales, regiones de destino, restricciones y criterio de éxito.
3. **Grabar demostraciones simples:** comenzar por `grasp`, `move` y `place` antes de incluir vertido o arrastre.
4. **Anotar intervalos temporales:** marcar cada subtarea en `lerobot-dataset-visualizer`.
5. **Particionar los episodios:** generar subdatasets por subtarea y conservar el nombre de la clase, la instancia y el destino.
6. **Entrenar y evaluar micro-expertos:** medir éxito del agarre, precisión de colocación, colisiones y tasa de finalización.
7. **Componer tareas de alto nivel:** conectar las subtareas validadas al catálogo de herramientas del orquestador.

## Ruta futura hacia YCB

Cuando el flujo COCO esté estable, se propone una segunda línea de trabajo:

1. Definir el subconjunto de objetos YCB que se desea manipular.
2. Obtener imágenes anotadas o generar datos sintéticos con las poses y condiciones de iluminación relevantes.
3. Entrenar y evaluar un detector YOLO compatible con las clases YCB seleccionadas.
4. Integrarlo en `lerobot-vision-detector` manteniendo la misma interfaz de detecciones.
5. Repetir las tareas y comparar COCO frente a YCB en detección, generalización y éxito de manipulación.

La interfaz del detector debe mantenerse independiente del vocabulario para que cambiar de COCO a YCB no obligue a rediseñar las subtareas ni el pipeline de datos. La comparación con YCB será especialmente útil para medir el desempeño sobre objetos y protocolos más cercanos al estándar de robótica, mientras que COCO seguirá siendo el camino rápido para validar la arquitectura y las políticas iniciales.

## Decisiones pendientes

- ¿Qué objetos físicos y qué clases COCO forman el primer conjunto mínimo?
- ¿Las tareas de cocina se ejecutarán con objetos vacíos antes de introducir líquidos?
- ¿La selección del objetivo se hará por clase, por instancia o por una región indicada por el usuario?
- ¿Qué señales se utilizarán para verificar un agarre y una colocación exitosos?
- ¿Qué subconjunto de YCB se utilizará para la comparación futura?

