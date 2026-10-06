# Hardware y Configuración Experimental

> **Plataforma Física, Sensores, Cinemática y Entorno de Simulación**  
> Proyecto de Grado: *Hierarchical Mixture of Experts for Generalized Robotic Manipulation*

La validación empírica de esta arquitectura se fundamenta en un banco de pruebas de bajo costo y alta accesibilidad, integrando el brazo robótico **SO-101**, visión multimodal RGB-D y simulación física en **MuJoCo**.

---

## 🦾 1. Brazo Robótico SO-101

El SO-101 es un manipulador de código abierto con 6 grados de libertad (6 DoF), accionado por servomotores serie con encoders magnéticos:

### Especificaciones de los Actuadores
* **Modelo de Servos:** Feetech STS3215 (comunicación serie half-duplex TTL).
* **Articulaciones y Mapeo:**
  1. `shoulder_pan`: Giro de la base (ID servo 1).
  2. `shoulder_lift`: Elevación del hombro (ID servo 2).
  3. `elbow_flex`: Flexión del codo (ID servo 3).
  4. `wrist_flex`: Flexión de muñeca (ID servo 4).
  5. `wrist_roll`: Rotación de muñeca (ID servo 5).
  6. `gripper`: Pinza paralela (ID servo 6).
* **Controlador Serie:** Adaptadores USB-UART (ej. Waveshare Bus Servo Adapter) conectados mediante puertos seriales Linux (`/dev/ttyACM0` y `/dev/ttyACM1`).

### Topología Leader-Follower
* **Brazo Follower (Esclavo):** Ejecuta físicamente las trayectorias motoras sobre los objetos de prueba.
* **Brazo Leader (Maestro):** Estructura desenergizada con sensores de posición manipulada manualmente por el operador para capturar demostraciones cinestésicas.

---

## 📷 2. Sistema de Percepción Visual Multi-Cámara

El sistema implementa una configuración complementaria de dos perspectivas visuales:

| Sensor | Posición / Rol | Especificaciones | Identificador / Conexión |
| :--- | :--- | :--- | :--- |
| **Intel RealSense D435i** | **Cámara Cenital (`cam_high`):** Visión global de la mesa, el robot y el contexto general. | RGB + Profundidad activa IR<br>640x480 @ 30 FPS | Serial: `944622074682` |
| **Arducam OV9281** | **Cámara de Muñeca (`cam_wrist`):** Visión de primer plano montada solidaria al gripper para aproximación fina y agarre. | Global Shutter / Baja Latencia<br>640x480 @ 30 FPS | V4L Path persistente en `/dev/v4l/by-id/` |

### Integración de Profundidad en el Espacio de Observaciones
A través de `So101PhysicalWrapper` (en [`lerobot_teleoperator_so101_ik`](https://github.com/SinfonIAUniandes/lerobot_teleoperator_so101_ik)):
* La cámara cenital no solo entrega frames RGB, sino también la matriz de profundidad alineada (`cam_high_depth`) en milímetros.
* Se genera simultáneamente una representación en mapa de calor falso-color (`cam_high_depth_vis`) para inspección y entrenamiento con encoders convolucionales estándar.

---

## 📐 3. Cinemática y Espacio de Estados Extendido

La clase `So101PhysicalWrapper` enriquece el espacio de observaciones nativo de LeRobot calculando la **cinemática directa (*Forward Kinematics*)** en cada ciclo de control:

1. **Carga del Modelo URDF:** Emplea `yourdfpy` con la descripción oficial `so_arm101_description`.
2. **Cálculo de Pose del Gripper:** A partir de los ángulos de los 6 servomotores, se calcula la matriz de transformación homogénea del eslabón objetivo `gripper`.
3. **Inyección en el Dataset:**
   * Posición cartesiana: `ee_pos_x`, `ee_pos_y`, `ee_pos_z` (en metros).
   * Orientación en cuaternión: `ee_quat_x`, `ee_quat_y`, `ee_quat_z`, `ee_quat_w` calculados con `scipy.spatial.transform.Rotation`.

Esto permite que los micro-expertos o el orquestador tengan acceso tanto al espacio articular (*joint space*) como al espacio cartesiano (*task space*).

---

## 💻 4. Configuración del Sistema Operativo y Permisos Seriales

En entornos Linux (Ubuntu 22.04 / 24.04), los dispositivos serie y cámaras USB requieren configuración de permisos:

```bash
# Otorgar permisos de lectura y escritura inmediatos a los puertos de los brazos
sudo chmod 666 /dev/ttyACM0 /dev/ttyACM1

# Regla udev permanente recomendada (/etc/udev/rules.d/99-so101.rules):
# KERNEL=="ttyACM*", MODE="0666"
```

---

## 🌐 5. Entorno de Simulación MuJoCo

Para experimentación previa sin riesgo mecánico, el ecosistema cuenta con el repositorio [`lerobot_robot_so101_mujoco`](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco):
* Modela la física de contacto, fricción en los dedos del gripper y dinámica de los actuadores del SO-101.
* Permite validar las políticas de control y el despachador de subtareas en simulación antes de ejecutarlas en el banco de pruebas físico.
* Comparte exactamente la misma interfaz de software que el robot físico, permitiendo intercambiar el parámetro `--robot.type=so101_mujoco` por `--robot.type=so101_follower` sin modificar el código del orquestador.
