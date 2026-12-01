# Producción · Cómo grabar el video (pantalla + cara en círculo + audio)

Guía práctica para grabar en Mac un tutorial de código con la cara en una burbuja circular abajo a la derecha,
como en la referencia (pantalla completa del navegador o notebook + círculo con la cámara).

> Los precios son aproximados en USD, solo para darte idea del rango. Verifícalos antes de comprar.

---

## 1. Lo más importante primero: el orden de prioridades

1. **Audio.** La gente perdona un video regular, pero no un audio malo. Es lo primero en lo que vale la pena gastar.
2. **Legibilidad del código.** Si no se lee la letra en un celular, el tutorial no sirve.
3. **Luz en la cara.** Una buena luz hace que una cámara barata se vea bien.
4. **Cámara.** Es lo último. Tu iPhone probablemente ya es mejor que cualquier webcam.

---

## 2. Equipo por presupuesto

| | Mínimo (~$0–60) | Recomendado (~$150–300) | Pro (~$500+) |
|---|---|---|---|
| **Micrófono** | Micrófono de solapa con cable USB-C (~$20–30) | Micrófono **dinámico USB**: Fifine AM8 (~$50), Samson Q2U (~$70) | Shure MV7+ (~$280) o Rode PodMic USB (~$200) |
| **Soporte del micro** | El que trae | Brazo articulado de escritorio (~$25–40) | Brazo de mejor calidad (Rode PSA1+) |
| **Cámara** | iPhone como webcam (Continuity Camera, gratis) | iPhone + soporte para monitor o tripié con clip (~$20–30) | Cámara mirrorless (Sony ZV-E10 o similar) + capturadora |
| **Luz** | Ventana enfrente de ti (nunca atrás) | Panel LED con difusor (~$30–60) | Elgato Key Light Air (~$130) + luz de fondo |
| **Software de grabación** | OBS (gratis) | Screen Studio (de pago) u OBS | Screen Studio + OBS |
| **Edición** | DaVinci Resolve (gratis) o CapCut | DaVinci Resolve / Descript | DaVinci Resolve Studio |

**Mi recomendación para empezar:** micrófono dinámico USB + brazo + iPhone como webcam + un panel LED.
Con eso (~$150) el video se ve y se escucha profesional.

### ¿Por qué un micrófono *dinámico* y no uno de condensador?

Los de condensador (Blue Yeti y similares) captan todo el cuarto: eco, aire acondicionado, teclado. Los dinámicos solo
captan lo que tienen cerca (5–10 cm de tu boca). En un cuarto sin tratar acústicamente, el dinámico suena mucho mejor.

**Alternativa:** un micrófono inalámbrico de solapa (DJI Mic Mini o Rode Wireless GO, ~$90–170). Te deja moverte y
no aparece en cuadro, pero capta un poco más de cuarto que un dinámico.

### Micrófonos que funcionan con MacBook Pro (USB-C, sin interfaz de audio)

Todos se conectan directo a un puerto USB-C/Thunderbolt y macOS los reconoce sin drivers.

| # | Micrófono | Tipo | Precio aprox. | Por qué |
|---|---|---|---|---|
| 1 | **Fifine AM8** | Dinámico · USB-C + XLR | ~$50 | El mejor para empezar. Rechaza bien el ruido del cuarto |
| 2 | **Maono PD200X** | Dinámico · USB-C + XLR | ~$70–90 | Igual de práctico, con perilla de ganancia y monitoreo |
| 3 | **Rode PodMic USB** | Dinámico · USB-C + XLR | ~$200 | Voz cálida "de podcast", muy buena construcción |
| 4 | **Shure MV7+** | Dinámico · USB-C + XLR | ~$280 | El estándar de YouTube. Software (MOTIV Mix) con ajuste automático de nivel |
| 5 | **Shure MV6** | Dinámico compacto · USB-C | ~$130 | Pequeño, sin brazo grande; bueno para escritorio con poco espacio |
| 6 | **DJI Mic Mini** | Inalámbrico de solapa · receptor USB-C | ~$90–170 | No sale en cuadro y te puedes mover. Capta algo más de cuarto |
| 7 | **Rode Wireless GO (Gen 3)** | Inalámbrico de solapa · USB-C | ~$200 | Graba también dentro del transmisor (respaldo si falla la conexión) |

- **Para tu caso** (sentado, hablando a la Mac durante 30 min): un **dinámico** (1–5) con brazo. Fifine AM8 si quieres
  gastar poco, Shure MV7+ si quieres comprar una sola vez.
- **Evita para empezar** los de condensador (Blue Yeti, AT2020USB-X) si tu cuarto tiene eco.
- **Respaldo:** el micrófono integrado de la MacBook Pro es decente para una prueba, pero se escucha lejano y capta el teclado.

---

## 3. Software: dos caminos

### Camino A · Screen Studio (el más fácil para tutoriales de código en Mac)

App de pago para macOS hecha justo para este tipo de video:

- Graba pantalla, cámara y micrófono **como archivos separados**, así que después puedes mover o agrandar la cámara.
- La cámara se puede poner en **círculo** o con esquinas redondeadas, en la esquina que quieras.
- **Zoom automático** a donde haces clic o escribes. Para código es oro: el espectador ve de cerca la celda que editas.
- Suaviza el movimiento del cursor y exporta en 16:9 aunque tu Mac sea 16:10.

**Flujo:**
1. Abre Screen Studio → elige "Display" (o una ventana) → elige cámara (iPhone) y micrófono.
2. Graba un capítulo.
3. En el editor: forma de cámara = círculo, posición abajo a la derecha, tamaño ~20 % de la altura.
4. En los capítulos `CARA` agranda la cámara a pantalla completa desde el mismo editor.
5. Exporta en 1080p o 4K, 30 fps (60 si haces mucho scroll).

### Estilo "ventana flotante" (fondo de wallpaper + ventana redondeada + cámara redondeada)

Es el look de muchos tutoriales de apps y código: la ventana flota sobre un fondo con margen, esquinas redondeadas y
sombra, el cursor se ve grande y la cámara va en un rectángulo redondeado abajo a la derecha. Ese estilo se hace
**en la edición**, no en tu pantalla. En Screen Studio:

1. **Graba en modo "Window"**, no "Display", y elige solo la ventana (VS Code, Jupyter o el navegador).
   Antes de grabar, dale a la ventana una proporción cercana a 16:9 y cierra las demás apps.
2. **Fondo:** en el editor → *Background* → un wallpaper, un degradado o tu propia imagen (por ejemplo con los colores del canal).
3. **Padding:** ~8–12 % para que se vea el fondo alrededor. **Roundness** para las esquinas y **Shadow** para la sombra.
4. **Cursor:** súbele el tamaño (1.5–2×) y activa *smooth movement*.
5. **Cámara:** forma rectángulo redondeado (o círculo), abajo a la derecha, ~25–30 % de la altura. Puede tapar un poco
   la ventana, como en la referencia, pero no el código que estás explicando.
6. **Zoom automático** a clics y escritura: déjalo en las partes de código y quítalo en las gráficas.
7. **Exporta en 16:9**, 1080p o 4K. El fondo rellena lo que sobra, así que da igual que la MacBook sea 16:10.

Alternativas con un look parecido: **Cap** (código abierto, Mac) y **Tella** (en el navegador). Con OBS se puede
imitar, pero requiere armar el fondo, la máscara y la sombra a mano.

**Cámara en MacBook Pro:** la cámara integrada sirve para empezar. El iPhone con Continuity Camera se ve claramente
mejor (más nitidez, mejor con poca luz).

**Si un video es patrocinado:** al subirlo, marca en YouTube "Contiene promoción pagada". Es lo que muestra la etiqueta
"Este canal recibió dinero o productos gratuitos…".

### Camino B · OBS (gratis, más configuración)

**Instalación y permisos**
1. Descarga OBS Studio de obsproject.com.
2. Ajustes del Sistema → Privacidad y seguridad → dale permiso a OBS para **Grabación de pantalla**, **Cámara** y
   **Micrófono**. Reinicia OBS.

**Lienzo**
3. OBS → Ajustes → Video: lienzo base **1920×1080**, salida 1920×1080, **30 fps**.
   Ojo: la pantalla de MacBook es 16:10. Para que no quede con barras, captura **la ventana** del navegador/VS Code
   y ajústala al lienzo, o usa un monitor externo 16:9.

**Escena "CÓDIGO" (como la imagen de referencia)**
4. Fuentes → `+` → **Captura de pantalla de macOS** (o captura de ventana).
5. Fuentes → `+` → **Dispositivo de captura de video** → elige tu iPhone o webcam.
6. Hacer el círculo:
   - Clic derecho en la cámara → Transformar → **Editar transformación** → recorta los lados para que quede **cuadrada**.
   - Crea (o descarga) un PNG cuadrado con un **círculo blanco sobre fondo transparente**.
   - Clic derecho en la cámara → **Filtros** → `+` → **Imagen máscara/mezcla** → tipo
     "Máscara alfa (canal alfa)" → selecciona el PNG.
   - Escálala a ~20 % de la altura y llévala abajo a la derecha, con ~40 px de margen.
   - Opcional: un segundo PNG con un aro de color detrás para el borde.
7. Duplica la escena para hacer **"CARA"** (cámara a pantalla completa, sin máscara) y **"PIZARRA"**
   (Excalidraw + la misma burbuja). Cambia de escena con atajos de teclado mientras grabas.

**Grabación**
8. Ajustes → Salida → modo **Avanzado** → Grabación:
   - Formato: **MKV** o "MP4 fragmentado" (si OBS se cierra, no pierdes el archivo). Para MKV: Archivo → Remux a MP4.
   - Codificador: **Apple VT H264 Hardware** (usa el chip del Mac y no se traba).
   - Calidad/bitrate: ~15–20 Mbps para 1080p.
9. Ajustes → Audio: 48 kHz.
10. Filtros del micrófono, en este orden: **Supresión de ruido** (RNNoise) → **Compresor** → **Limitador** (−1 dB).

### OBS paso a paso: el estilo "ventana flotante" con cámara

**La idea:** OBS funciona por **capas**, como Canva o Photoshop. Tú armas una vez la composición (fondo, ventana,
cámara) y cuando le das *Iniciar grabación*, OBS graba **todas las capas al mismo tiempo** en un solo video.
Tú trabajas normal en tu notebook; OBS va grabando tu pantalla y tu cara en paralelo.

Las máscaras ya están hechas en [`obs/`](obs/):

| Archivo | Para qué |
|---|---|
| `camara_redondeada.png` | Cámara en rectángulo redondeado (como la referencia) |
| `camara_circulo.png` | Cámara en círculo |
| `ventana_16x10.png` | Esquinas redondeadas de la ventana (si tu ventana es 16:10) |
| `ventana_16x9.png` | Esquinas redondeadas de la ventana (si tu ventana es 16:9) |
| `sombra_ventana_16x10.png` | Sombra para poner detrás de la ventana |

**Configuración (una sola vez)**

1. OBS → Ajustes → Video: lienzo y salida **1920×1080**, 30 fps.
2. Ajustes → Audio → *Mic/Aux*: elige tu micrófono USB.
3. Ajustes → Salida → Grabación: formato **MKV**, codificador **Apple VT H264 Hardware**.
4. Ajustes → Atajos: asigna una tecla a *Iniciar grabación* y otra a *Detener grabación*.

**Armar la escena** (en la lista de Fuentes de OBS, lo de **arriba** queda **adelante**)

Agrega las fuentes en este orden con el botón `+`:

1. **Fondo** → `+` → *Imagen* → elige un wallpaper. Clic derecho → Transformar → *Estirar a pantalla*.
2. **Sombra** → `+` → *Imagen* → `sombra_ventana_16x10.png`.
3. **Ventana** → `+` → *Captura de pantalla de macOS* → método *Captura de ventana* → elige VS Code o el navegador.
   - Clic derecho → **Filtros** → `+` → *Imagen máscara/mezcla* → tipo *Máscara alfa (canal alfa)* →
     ruta: `ventana_16x10.png`.
   - Arrástrala desde las esquinas para que ocupe ~85 % del lienzo y céntrala. Se ve el fondo alrededor.
   - Acomoda la sombra justo detrás, un poco más grande y desplazada hacia abajo.
4. **Cámara** → `+` → *Dispositivo de captura de video* → elige "Cámara FaceTime HD" o tu iPhone.
   - Clic derecho → Transformar → **Editar transformación** → en *Recortar*, recorta izquierda y derecha hasta que
     quede **cuadrada** (en 1920×1080: 420 px de cada lado).
   - Clic derecho → **Filtros** → `+` → *Imagen máscara/mezcla* → *Máscara alfa (canal alfa)* → `camara_redondeada.png`.
   - Hazla chica (~300 px) y llévala abajo a la derecha, con ~40 px de margen.

**Grabar**

5. Abre tu notebook y deja OBS minimizado u oculto (la captura de ventana no graba OBS).
6. Presiona tu atajo de *Iniciar grabación*, trabaja y habla normal, y al terminar presiona *Detener*.
7. Archivo → *Remux de grabaciones* → convierte el MKV a MP4.

**Lo que OBS no hace solo (y cómo resolverlo)**

| Screen Studio lo hace solo | En OBS |
|---|---|
| Cursor grande | Ajustes del Sistema → Accesibilidad → Pantalla → Puntero → **Tamaño del puntero** |
| Zoom automático al código | Agrégalo después en la edición (DaVinci Resolve: *Zoom* con keyframes) |
| Mover la cámara después de grabar | No se puede: queda "pegada" al video. Decide su posición antes de grabar |
| Cambiar de layout (`CARA`, `CÓDIGO`) | Haz una escena por layout y cambia con atajos mientras grabas |

### Camino C · Lienzo doble en OBS + composición en DaVinci Resolve

En vez de armar el círculo en OBS, grabas pantalla y cara **lado a lado** en un solo archivo, y en DaVinci decides
dónde va la cara en cada escena. Todo queda sincronizado porque es un solo video con un solo audio.

```
┌──────────────────────┬──────────────────────┐
│  Pantalla 1920×1080  │   Cámara 1920×1080   │   ← lienzo 3840×1080
└──────────────────────┴──────────────────────┘
```

**En OBS**
1. Ajustes → Video: lienzo base y salida **3840×1080** (los dos iguales, sin escalar), 30 fps.
2. Captura de ventana → Transformar → *Ajustar a pantalla*, y arrástrala a la mitad izquierda (0 a 1920).
3. Cámara → a la mitad derecha (1920 a 3840), llenándola completa. **Sin máscaras.**
4. Salida → Grabación: Apple VT H264 (o HEVC) Hardware, ~30–40 Mbps.

**En DaVinci Resolve (versión gratis)**
1. Configuración del proyecto → resolución de la línea de tiempo **1920×1080**. En *Escalado de imagen* → resolución
   no coincidente, elige **"Recortar al centro sin redimensionar"** (*Center crop with no resizing*). Así el clip
   entra a tamaño real, sin encogerse.
2. Pon el clip en **V1** y duplícalo en **V2** (Alt/Option + arrastrar hacia arriba, para que siga sincronizado).
3. **V1 = pantalla:** Inspector → Transformar → Posición X = **+960**. Se ve solo la mitad izquierda.
4. **V2 = cara:** Posición X = **−960**. Se ve solo tu cámara. Luego:
   - Inspector → *Recortar*: recorta izquierda y derecha (~420 c/u) para dejarla cuadrada.
   - Baja el *Zoom* y arrástrala en el visor a la esquina de abajo a la derecha.
5. **Forma redonda:** página **Color** → selecciona el clip de V2 → ventana circular (o rectangular, con *Roundness*
   para esquinas redondeadas) sobre tu cara, con suavizado en 0 → clic derecho en el área de nodos →
   **Agregar salida alfa** → conecta la salida azul (key) del nodo a la salida alfa. Lo de afuera queda transparente.
6. **Cambiar de layout:** corta V2 con la navaja (B). En los tramos `CARA`, quita el zoom de V2 para tener la cara a
   pantalla completa. En los tramos `GRÁFICA`, desactiva V2.

**Ventajas:** mueves o agrandas la cara por escena, la quitas cuando estorba, y no pierdes nada si te equivocaste de
posición. **Desventajas:** archivos más pesados y más trabajo de edición en cada video.

**Más fácil:** CapCut (escritorio) tiene la máscara de círculo o de rectángulo redondeado en un clic. Sirve igual con el
lienzo doble.

### Grabar la cara aparte (opcional, mejor calidad)

En vez de mandar el iPhone como webcam, graba la cara **en la app de Cámara del iPhone** (4K) al mismo tiempo que la
pantalla. Da un **aplauso** al inicio de cada toma para sincronizar en edición. Después, en DaVinci o CapCut, le
pones la máscara circular. Da más calidad y flexibilidad, pero es más trabajo de edición.

---

## 4. La cámara: encuadre y luz

- **iPhone como webcam (Continuity Camera):** con el iPhone cerca de la Mac, en la misma cuenta de Apple, con Wi-Fi y
  Bluetooth prendidos, aparece como cámara en OBS o Screen Studio. Usa la cámara trasera: es mucho mejor que la frontal.
- **Altura:** el lente a la altura de tus ojos. Desde abajo se ve mal.
- **Encuadre para el círculo:** cara centrada, con un poco de hombros. Se recorta mucho, así que deja aire arriba.
- **Luz:** la fuente principal enfrente de ti, ligeramente a un lado (~45°) y un poco arriba. **Nunca una ventana atrás.**
- **Fondo:** con algo de profundidad (un librero, una planta, una luz de color atrás). Evita una pared blanca pegada.
- **Mirada:** en los capítulos `CARA`, mira al lente, no a la pantalla.

---

## 5. Audio: configuración que sí importa

- Micrófono a **5–10 cm** de la boca, un poco de lado (evita las "p" explosivas). Usa la espuma que trae.
- Ganancia: que tus picos queden alrededor de **−12 dB** en el medidor. Si llega a 0 dB, se distorsiona y no tiene arreglo.
- Cuarto: alfombra, cortinas, cama, cobijas: todo lo suave quita eco. Apaga el aire acondicionado y los ventiladores.
- Teléfono en modo avión y notificaciones del Mac en **No molestar**.
- **Prueba de 30 s** antes de cada sesión: graba, escucha con audífonos y ajusta.

---

## 6. Preparar la pantalla para código

- **Resolución:** si puedes, graba en 1440p o 4K y exporta en 4K. YouTube suele darles mejor calidad a esos videos,
  y el código se ve nítido.
- **Tamaño de letra:** en VS Code / Jupyter, **18–22 pt** (`Cmd +` hasta que se lea en un celular).
  Prueba: si tú no lo lees con la pantalla a 2 m, el espectador tampoco.
- **Oculta todo lo que distrae:** barra de marcadores, minimapa, explorador de archivos, pestañas viejas, notificaciones.
- **Tema oscuro con buen contraste**, el mismo en todo el video.
- **Deja libre la esquina de abajo a la derecha** (donde va el círculo). En la imagen de referencia la burbuja tapa
  parte de la interfaz. Con zoom, procura que el código quede arriba y a la izquierda.
- **Notebooks:** reinicia el kernel y borra los outputs antes de cada toma. Las celdas lentas (grid search, cargar
  datos) córrelas antes o corta la espera en edición.
- Un perfil de navegador limpio, solo para grabar (sin extensiones ni historial a la vista).

---

## 7. Flujo de grabación (por capítulos, no de corrido)

1. **Graba por bloques** (A–F del guión), no 33 minutos seguidos. Si te equivocas, repites solo el capítulo.
2. **Graba primero todo lo de `CARA`** (hook, intro, limitaciones, cierre): misma luz, misma ropa, misma sesión.
3. Luego `PIZARRA` y luego `CÓDIGO`.
4. Nombra los archivos `cap_04_toma_02.mp4`. Te va a ahorrar horas.
5. Antes y después de cada toma, deja **2 segundos de silencio** (para poder cortar limpio).
6. Ten el guión en otro monitor o en el iPad, con **viñetas**, no texto completo. Leído se nota.
7. Si te trabas, haz una pausa, aplaude y repite la frase. En edición buscas el aplauso en la forma de onda.

---

## 8. Edición (resumen)

1. **Corte grueso:** quita errores, silencios largos y esperas de código.
2. **Zooms** en las celdas clave (automáticos en Screen Studio; manuales en DaVinci).
3. **Texto en pantalla** para fórmulas y números clave (los del guión marcados en negritas).
4. **Música** de fondo muy baja (−25 a −30 dB debajo de la voz), sin letra, de una biblioteca libre de derechos.
5. **Subtítulos:** generados (DaVinci, CapCut o Descript) y revisados. Mucha gente ve sin sonido.
6. **Exporta** en H.264, 1080p o 4K, 30 fps.
7. **Al subir:** pega los capítulos del guión en la descripción (el primero tiene que ser `0:00`), el link al repo
   y el disclaimer de apuestas.

---

## 9. Problemas comunes en OBS

| Problema | Causa | Solución |
|---|---|---|
| La voz solo suena de un lado | El receptor del DJI manda el micrófono por un solo canal (izquierdo) | Mezclador → ⚙ → *Propiedades de audio avanzadas* → marca **Mono** en el micrófono |
| Video borroso / pixelado | OBS viene con un bitrate de transmisión (~2,500 Kbps), muy bajo para texto | Ajustes → Salida → Grabación: calidad **"Indistinguible"** (modo simple) o **15,000–20,000 Kbps** (modo avanzado) |
| Texto borroso aunque el bitrate esté bien | La resolución de salida es menor que la del lienzo (OBS escala hacia abajo) | Ajustes → Video: base y salida **iguales** (1920×1080), filtro de escalado **Lanczos** |
| Texto de VS Code "suave", no del todo HD | Pantalla Retina reducida a 1080p (factor ~1.6) + letra chica + bitrate bajo (1–6 Mbps) | Letra más grande (`Cmd +`); lienzo y salida **2560×1440**; modo de salida avanzado a **~30,000 Kbps**; filtro de escalado de la captura en **Área**; subir a YouTube en 1440p |
| La cámara se ve con grano | Poca luz o preajuste de cámara bajo | Luz enfrente; en la cámara: resolución 1920×1080 |

## 10. Checklist del día de grabación

- [ ] Prueba de audio de 30 s escuchada con audífonos
- [ ] Luz prendida, ventana detrás cerrada o cubierta
- [ ] iPhone cargado, en modo avión (con Wi-Fi y Bluetooth prendidos para Continuity Camera)
- [ ] No molestar activado en el Mac
- [ ] Letra a 18–22 pt, esquina inferior derecha libre
- [ ] Kernels reiniciados, outputs borrados, celdas lentas precalculadas
- [ ] Números de 2026 actualizados (`python3 src/compare_models.py --tabla`)
- [ ] Agua a la mano (la voz se cansa en 30 min de grabación)
