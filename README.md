# Looper-Minimax-H3

Extensión para **ComfyUI** diseñada para crear **loops de video infinitos y sin costuras (seamless)** usando el modelo de video y audio **MiniMax H3 (Hailuo-01)**.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Extension-black.svg)](https://github.com/comfyanonymous/ComfyUI)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## ¿Qué hace este proyecto?

Crear un loop perfecto (donde el final de un video se conecte de forma invisible con su principio) normalmente requiere cortar el video en programas externos, hacer subgrafos gigantes en ComfyUI y lidiar con saltos bruscos de color o audio.

**Looper-Minimax-H3** automatiza todo el proceso:
1. Toma tu video (o tu `LATENT` generado en ComfyUI), lo divide en dos mitades (**Parte A** y **Parte B**) e invierte su orden para que el final y el principio queden frente a frente en el centro.
2. Usa la IA de **MiniMax H3** para generar un puente de transición fluido entre el final del video y el principio, siguiendo tu **prompt**.
3. Une todo automáticamente (`[Parte B] + [Puente Generado] + [Parte A]`) con audio sincronizado, de modo que cuando el reproductor llega al final, vuelve al fotograma 1 sin ningún corte visible.

---

## ¿Cómo se usa? (2 Formas de Trabajar)

Puedes usar estos nodos de **dos maneras distintas** según lo que tengas en tu workflow:

### Opción 1: Hacer Loop desde un Archivo de Video (MP4 / Video Cargado)
Usa esta opción cuando ya tienes un video guardado en tu computadora y quieres convertirlo en un loop infinito. **Solo necesitas 2 nodos**:

```
[ ModelLoader] ──► model (opcional) ┐
[ CLIPLoader ] ──► clip  ───────────┤
[ VAELoader  ] ──► vae   ───────────┼──► [ 1. Pre Looper (MiniMax H3) ]
[ Tu Prompt  ] ──► prompt ──────────┘      │
                                           ├──► model    ──────► [ BasicGuider ] / [ SamplerCustomAdvanced ]
                                           ├──► positive ──────► [ BasicGuider ] ──► [ SamplerCustomAdvanced ]
                                           ├──► latent   ──────────────────────────► [ SamplerCustomAdvanced ]
                                           ├──► chunk_a  ────────┐
                                           └──► chunk_b  ──┐     │
                                                           ▼     ▼
[ VAEDecode  ] ──► trans_image ────────────────────► [ 2. Post Looper Video (MiniMax H3) ] ──► [ VHS_VideoCombine ]
```

1. **`Pre Looper (MiniMax H3)`**: Cargas tu video directamente dentro del nodo (tiene un reproductor interactivo integrado para recortar el inicio `head_a`, el final `tail_b` o mover el punto de corte `seam_frame`). Prepara las guías para el Sampler.
2. **`Post Looper Video (MiniMax H3)`**: Recibe las dos partes del video (`chunk_a` y `chunk_b`) más la transición decodificada (`trans_image`) y entrega el loop final listo para guardar.

---

### Opción 2: Hacer Loop directamente desde un `LATENT` (Sin perder calidad)
Usa esta opción cuando acabas de generar un video dentro de ComfyUI y todavía está en formato **`LATENT`**. Trabaja 100% en la memoria VRAM sin decodificar y volver a codificar el video completo, manteniendo la máxima calidad y velocidad. **Solo necesitas 3 nodos** (+ 1 preview opcional):

```
[ In Latent  ] ──► [ Pre Looper Latent Preview (MiniMax H3) ] (Opcional: para ver y ajustar los cortes visualmente)
                         │
[ ModelLoader] ──► model (opcional) ┐
[ CLIPLoader ] ──► clip  ───────────┤
[ VAELoader  ] ──► vae   ───────────┼──► [ 1. Pre Looper Latent (MiniMax H3) ]
[ Tu Prompt  ] ──► prompt ──────────┘      │
                                           ├──► model          ──────► [ BasicGuider ] / [ SamplerCustomAdvanced ]
                                           ├──► positive       ──────► [ BasicGuider ] ──► [ SamplerCustomAdvanced ]
                                           ├──► latent         ──────────────────────────► [ SamplerCustomAdvanced ]
                                           ├──► chunk_latent_a ────────┐
                                           └──► chunk_latent_b ──┐     │
                                                                 ▼     ▼
[ Sampler    ] ──► trans_latent ─────────────────────────► [ 2. Post Looper Latent (MiniMax H3) ]
                                                                 │
                                                                 ▼
                                                           [ 3. Loop VAE Decode (MiniMax H3) ] ──► [ VHS_VideoCombine ]
```

1. **`Pre Looper Latent Preview (MiniMax H3)` *(Opcional)***: Si quieres ver el video antes de cortarlo y mover las barras de recorte con el ratón, conéctalo antes del Pre Looper Latent.
2. **`Pre Looper Latent (MiniMax H3)`**: Corta los tokens latentes directamente en VRAM, decodifica únicamente el mínimo necesario para la referencia (hasta ~85% menos trabajo de VAE) e inyecta las guías de continuación nativas de MiniMax H3.
3. **`Post Looper Latent (MiniMax H3)`**: Une los latentes en orden circular (`Chunk B -> Trans -> Chunk A`), armoniza exposición/contraste por canal para compatibilidad con Latent Upscalers y entrega un único `LATENT` limpio.
4. **`Loop VAE Decode (MiniMax H3)` *(Recomendado en lugar del `VAEDecode` estándar)***: Decodifica el loop completo con contexto circular (`pad_clips = 1`) para que `MiniMaxH3VideoVAE` opere con `pad_tokens = 0` — eliminando el destello causal del primer cuadro y la duplicación de los últimos 4 fotogramas que introduce el `VAEDecode` estándar sobre loops $5K + 0$ — y limpia automáticamente cualquier fotograma duplicado en las costuras.

---

## Los 6 Nodos Incluidos

Al buscar en la categoría **`LooperMinimaxH3`** de ComfyUI encontrarás únicamente los 6 nodos esenciales:

| Nodo | ¿Para qué flujo es? | Función principal |
| :--- | :--- | :--- |
| **1. Pre Looper (MiniMax H3)** | Video (MP4 / Imagen) | Carga el video con reproductor interactivo, recorta antes de reescalar para ahorrar memoria, prepara el prompt, las guías (`mode_reference`) y parchea opcionalmente el `model`. |
| **2. Post Looper Video (MiniMax H3)** | Video (MP4 / Imagen) | Recorta el solapamiento de la transición (`guide_frames`), corrige saltos de exposición en ambas costuras, elimina cuadros duplicados en costuras/cola, une el audio y permite interpolación circular. |
| **3. Pre Looper Latent (MiniMax H3)** | Latent (VRAM) | Corta el `LATENT` sin pérdida de calidad con decodificación VAE mínima selectiva, inyecta keyframes latentes en `positive` y parchea opcionalmente el `model`. |
| **4. Post Looper Latent (MiniMax H3)** | Latent (VRAM) | Ensambla el loop completo en espacio latente (`chunk_latent_b + trans_latent + chunk_latent_a`), armoniza el manifold de exposición/contraste y deduplica los tokens de extensión de Chunk A. |
| **5. Pre Looper Latent Preview (MiniMax H3)** | Latent (VRAM) | Genera una vista previa ligera e interactiva para elegir visualmente dónde cortar (`head_a`, `tail_b`, `seam_frame`) cuando trabajas con latentes. |
| **6. Loop VAE Decode (MiniMax H3)** | Latent (VRAM) | Decodificador VAE circular para loops MiniMax H3: envuelve contexto periódico (`pad_clips = 1`) para lograr `pad_tokens = 0` (cero cuadros repetidos al final y cero destello inicial) y aplica deduplicación estructural automática en las costuras. |

---

## Parámetros Principales Explicados de Forma Sencilla

En **`Pre Looper`** y **`Pre Looper Latent`** encontrarás estos ajustes clave:

* **`trans_duration`** *(Por defecto: `46`–`56`)*: Cuántos fotogramas netos durará el puente generado por la IA. Se autoajusta para que la generación total (`trans_duration + 2 * guías`) cumpla estrictamente la regla nativa de MiniMax H3 ($17k + 5$ fotogramas). Ajusta este valor proporcionalmente al movimiento que falta por cubrir (si es muy largo para un movimiento corto, el modelo tiende a desacelerar).
* **`head_a` / `tail_b` / `seam_frame`**: Controles para recortar fotogramas del inicio (`head_a`), del final (`tail_b`) o elegir el fotograma exacto donde se parte el video (`seam_frame`, `0` = mitad exacta).
* **`guide_tokens` / `guide_frames`** *(Por defecto: `7 tokens` / `22 frames`)*: Cantidad de contexto del video original que se inyecta desde los bordes internos de `Chunk B` y `Chunk A`. Usa valores fase-seguros $5k+2$ (`2 tokens` = 5f, `7 tokens` = 22f, `12 tokens` = 39f). Para rotaciones o movimientos continuos se recomienda `7` (22f) para heredar bien la velocidad.
* **`mode_reference`** *(Por defecto: `first_last_reference`)*:
  * `first_last_reference`: Envía referencia visual (`<Picture 1>`, y `<Picture 2>` si activas `dual_ref`) junto con las guías de continuación.
  * `add_guide_first_last`: Omite `ref_images` estáticas y confía al 100% en las guías temporales en movimiento (útil cuando una foto fija induce frenado en rotaciones).
  * `both`: Activa referencia visual dual (`<Picture 1>` + `<Picture 2>`) junto con las guías temporales.
* **`prompt_assist`** *(Por defecto: `True`)*: Formatea automáticamente tu prompt agregando `<Picture 1>` (cuando aplica), indicaciones de movimiento continuo a ritmo constante y etiquetas de sonido de MiniMax H3.
* **`model` *(Opcional)* + `pad_clips`**:
  * Si conectas tu modelo en la entrada `model` y lo sacas por la salida `model` hacia el Sampler, puedes activar **`pad_clips = 1`** para inyectar 1 clip (17 frames) de contexto real asimétrico (`bridge_context`: `Chunk B` a la izquierda y `Chunk A` a la derecha) durante la difusión Flow Matching, aportando inercia extra (especialmente útil con guías cortas de `2` tokens).

En **`Post Looper Video`**, **`Post Looper Latent`** y **`Loop VAE Decode (MiniMax H3)`**:

* **`guide_tokens` / `guide_frames`** *(En Post Looper Latent / Video)*: Debe coincidir con el valor configurado en `Pre Looper` (`7` tokens / `22` frames por defecto, o `2` / `5` y `12` / `39`).
* **`harmonize_manifold`** *(En Post Looper Latent, por defecto `True`)*: Interpola suavemente exposición y contraste por canal desde `Chunk B` hacia `Chunk A` sin alterar estructura espacial (ideal si pasas el loop por un Latent Upscaler / 2.º pase).
* **`ensure_5k2_tail`** *(En Post Looper Latent, por defecto `False`)*: Mantenlo en `False` para loops seamless sin fotogramas repetidos; actívalo solo si un nodo externo posterior exige estrictamente longitud $5k + 2$ antes de decodificar con `Loop VAE Decode (MiniMax H3)`.
* **`pad_clips`** *(En Loop VAE Decode, por defecto `1`)*: Envuelve 1 clip circular (17f al inicio y 22f al final) antes de `vae.decode()` y recorta al conteo exacto del loop, evitando el padding repetitivo de 4 frames del `VAEDecode` estándar.
* **`dedup_seam_frames`** *(En Loop VAE Decode y Post Looper Video, por defecto `True`)*: Detecta y elimina automáticamente fotogramas congelados o duplicados en la cola del video, en `Seam 1` (final de `Chunk B`), `Seam 2` (inicio de `Chunk A`) y el cierre circular usando movimiento estructural invariante a exposición y grano.
* **`seam_trim_frames`** *(En Loop VAE Decode y Post Looper Video, por defecto `0`)*: Recorte determinista opcional (`0`–`4` frames) en ambas fronteras de la transición (`0` = solo autodetección).
* **`interpolate_multiplier`** *(En Post Looper Video: `1`, `2`, `4`)*: Duplica o cuadruplica los FPS del loop completo de forma circular (incluyendo el cierre del último al primer fotograma).

---

## Instalación

Abre una terminal dentro de la carpeta `ComfyUI/custom_nodes` y ejecuta:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zze1l/Looper-Minimax-H3.git
```

Instala las dependencias en el entorno Python de tu ComfyUI:

```bash
# Si usas ComfyUI Portable (Windows):
ruta/a/python_embeded/python.exe -m pip install -r Looper-Minimax-H3/requirements.txt

# O si usas un entorno virtual activado:
pip install -r Looper-Minimax-H3/requirements.txt
```

Reinicia ComfyUI. Encontrarás todos los nodos dentro del menú **`LooperMinimaxH3`**.

---

## Créditos y Agradecimientos

* **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** por comfyanonymous.
* **[MiniMax AI](https://www.minimax.io/)**: Creadores del modelo base MiniMax H3 (Hailuo-01).
* **[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)** por Kosinkadink.

---

## Licencia

Distribuido bajo la licencia **Apache License 2.0**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
