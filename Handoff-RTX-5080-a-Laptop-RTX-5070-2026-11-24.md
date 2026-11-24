# Handoff RTX 5080 $\to$ Laptop RTX 5070 (`SinfonIA`, `2026-11-24`)

Este documento sincroniza la sesión de despliegue físico en la **laptop RTX 5070 (`SinfonIA`)** con todo lo entrenado, corregido y evaluado durante la noche del `2026-11-23` al `2026-11-24` en la estación RTX 5080.

*(Archivo fuente espejo en raíz de workspace: [`SESSION_HANDOFF_2026_11_24_TO_5070_LAPTOP.md`](file:///home/dcuevas/Documentos/Tesis/SESSION_HANDOFF_2026_11_24_TO_5070_LAPTOP.md).)*

---

## 1. Modelos Nuevos / Convergidos Listos en Hugging Face Hub

| Prioridad | Repositorio HF Hub | Arquitectura | Ckpt / SHA | Offline (`Pre-Grasp` / `Wrist %`) | Script 5070 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | [`bendca61/xvla-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/xvla-so101-red-block-blue-to-pink) | `xvla` (`0.9B`, `H=30`) | `020000` (`2696fe93`) | **`2.85°`** / **`1.95°`** / **`39.7%`** | `run_red_block_blue_to_pink_xvla_5070.sh` |
| **2** | [`bendca61/smolvla-so101-surface-transfer-and-red-block-mix`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-and-red-block-mix) | `smolvla` (`450M`, `H=50`) | `035000` (`721cfca2`) | `3.22°` / `2.02°` / `25.7%` | `run_red_block_blue_to_pink_smolvla_5070.sh` |
| **3** | [`bendca61/smolvla-so101-red-block-blue-to-pink-vlm`](https://huggingface.co/bendca61/smolvla-so101-red-block-blue-to-pink-vlm) | `smolvla` VLM descongelado (`306.5M`) | `025000` (`85b7b356`) | `3.37°` / `2.36°` / `27.9%` *(Pre)* | `run_red_block_blue_to_pink_smolvla_vlm_5070.sh` |
| **4** | [`bendca61/diffusion-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/diffusion-so101-red-block-blue-to-pink) | `diffusion` (`DDIM-16`, `H=32`) | `030000` (`079d2db2`) | `3.44°` / `2.23°` / `32.5%` / `d2=0.25` | `run_red_block_blue_to_pink_diffusion_5070.sh` |
| **5** | [`bendca61/act-so101-red-block-blue-to-pink`](https://huggingface.co/bendca61/act-so101-red-block-blue-to-pink) | `act` `v2` (`H=50`) | `030000` (`6a9aca73`) | `2.90°` / `2.97°` / `24.0%` | `run_red_block_blue_to_pink_act_5070.sh` |
| **6** | [`bendca61/xvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/xvla-so101-surface-transfer-gsam-obscure-init5) | `xvla` `Init-5` (`10.6` ep) | `015000` (`a734b632`) | **`2.21°`** / **`1.37°`** / **`41.6%`** | `run_masked_color_transfer_xvla_5070.sh` |
| **7** | [`bendca61/smolvla-so101-surface-transfer-gsam-obscure-init5`](https://huggingface.co/bendca61/smolvla-so101-surface-transfer-gsam-obscure-init5) | `smolvla` `Init-5` (`14.2` ep) | `020000` (`e7281c1e`) | `2.35°` / `1.71°` / `33.8%` | `run_masked_color_transfer_smolvla_5070.sh` |

---

## 2. Registro Generalista Automático de Telemetría y Sincronización de `config.json`

Se añadió [`lerobot_vision_detector/cli/rollout_logging.py`](https://github.com/dcuevasa/lerobot-vision-detector/blob/main/lerobot_vision_detector/cli/rollout_logging.py) (`lerobot-vision-analyze`):
1. **Sincronización segura de arquitectura (`--print-policy-args`):** Lee `config.json` del checkpoint (ACT, Diffusion, SmolVLA, X-VLA) e inyecta automáticamente sus campos arquitectónicos críticos (`chunk_size`, `horizon`, `n_obs_steps`, `noise_scheduler_type`, `num_inference_steps`, `action_mode`, `max_state_dim`, `max_action_steps`, `resize_imgs_with_padding`, etc.) filtrando campos incompatibles de `0.6.1` (`pretrained_revision`, `compile_model`) y respetando cualquier override explícito en CLI.
2. **Preservación de cada prueba (`local/eval_<slug>_<YYYYMMDD_HHMMSS>`):** Los 10 scripts `run_*_5070.sh` ya no ejecutan `rm -rf` ni sobrescriben corridas previas.
3. **Post-análisis automático en trap `EXIT`:** Cada corrida genera `rollout_analysis.json` / `rollout_analysis.md` dentro del dataset y acumula métricas de FPS, `dt p95/max`, suavidad `d1/d2/d3`, saltos de frontera vs. interior, rezago servo por articulación (`|action - state|`), excursión y ciclos de pinza en `eval_logs/eval_history.jsonl` y `eval_logs/EVAL_RESULTS_LOG.md`.
4. **Etiquetado posterior de resultado físico (`--update-last`):**
   ```bash
   python3 -m lerobot_vision_detector.cli.rollout_logging \
     --update-last --log-dir "$PWD/eval_logs" \
     --outcome success --notes "Comentario físico del intento"
   ```

---

## 3. Sincronización Git Sin Conflictos en la Laptop RTX 5070

La estación RTX 5080 mantuvo intactos `_runtime.py`, `record.py`, `eval_policy.py` y `test_cli_runtime.py` para evitar conflictos con los 3 commits locales (`d4811b7`, `f5c89d3`, `f83c894`) de la laptop:

```bash
cd lerobot-vision-detector
git remote set-url origin git@github.com:dcuevasa/lerobot-vision-detector.git
git fetch origin
git add lerobot_vision_detector/cli/_runtime.py tests/test_cli_runtime.py
git commit -m "feat(cli): add SmolVLA Option 1 chunk smoothing and boundary blending"
git checkout -- scripts/run_red_block_blue_to_pink_act_5070.sh scripts/run_red_block_blue_to_pink_smolvla_5070.sh
git rebase origin/main
pytest -v tests/test_cli_runtime.py tests/test_rollout_logging.py
git push origin main

# Limpiar caché de modelos init-5 actualizados anoche
rm -rf ~/.cache/huggingface/hub/models--bendca61--*init5*
```

*(Para la secuencia exacta de pruebas físicas recomendadas en laboratorio, consultar [Despliegue RTX 5070, Diagnóstico y Bitácora §6.E](Despliegue-RTX-5070-Diagnostico-y-Bitacora).)*
