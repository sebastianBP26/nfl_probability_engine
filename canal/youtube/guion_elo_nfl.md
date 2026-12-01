# Guión YouTube · "Construí un modelo Elo para predecir la NFL (desde cero, en Python)"

**Duración objetivo:** ~33 min · 21 capítulos · formato teórico-práctico
**Público:** gente que sabe algo de Python/pandas y le gusta la NFL. No hace falta saber estadística.
**Promesa del video:** al terminar, el espectador tiene su propio Elo de la NFL corriendo sobre 26 temporadas,
sabe calibrarlo con datos y sabe medir si sirve (Brier Score vs. Vegas).

Guía de grabación y equipo: [produccion_grabacion.md](produccion_grabacion.md)

---

## 0. Alcance: qué entra y qué no

| Entra en este video | Se queda para otro video |
|---|---|
| Teoría de Elo: probabilidad esperada, actualización, K, ventaja local, regresión | Regresión logística / Gradient Boosting (notebook 03) |
| Datos con `nflreadpy` y limpieza mínima (franquicias, variable objetivo) | Monte Carlo de la temporada completa (notebook 04) |
| Implementación desde cero (4 funciones + 1 loop) | **Modelo 2 · Elo + ausencias** (notebook 07) → episodio 2 |
| Calibración: HA algebraico, μ empírica, grid search de K y α | Pipeline semanal de contenido (`weekly_content.py`) |
| Evaluación: accuracy, Brier, calibration curve, vs. FiveThirtyEight y Vegas | |
| Cómo usarlo para predecir la semana actual (notebook 05, solo demo corta) | |

**Por qué cortarlo así:** el Elo puro es una historia completa (de la idea a la evaluación) y ya le gana
a la regresión logística en este proyecto. Meter ausencias o Monte Carlo duplica la duración y mata la retención
a la mitad del video. Ausencias es el gancho natural del episodio 2.

---

## 1. Repo del tutorial: `nfl-elo-desde-cero`

Los notebooks actuales importan de `src/` (`from src.elo import ...`), dependen de 15 paquetes y mezclan
temas de varios videos. Para que alguien lo replique en 10 minutos conviene un repo aparte, ligero y
autocontenido, donde el código se escribe en el notebook y **no** se importa de un módulo ya terminado.

```
nfl-elo-desde-cero/
├── README.md                  # cómo correrlo + link al video + capítulos
├── requirements.txt           # pandas, numpy, nflreadpy, matplotlib, scikit-learn
├── notebooks/
│   ├── 00_elo_a_mano.ipynb        # caps. 3–8: curva en S + mini-liga de 3 equipos
│   ├── 01_datos.ipynb             # cap. 10: nflreadpy, franquicias, home_team_win
│   ├── 02_elo_desde_cero.ipynb    # caps. 11–13: 4 funciones + loop + primer ranking
│   ├── 03_calibracion.ipynb       # caps. 14–15: HA, μ, Brier, grid K × α
│   └── 04_evaluacion.ipynb        # caps. 16–18: accuracy, calibración, Vegas, upsets, semana actual
├── elo.py                     # versión final (~150 líneas) para quien quiera solo usarlo
└── soluciones/                # los mismos notebooks resueltos y con outputs
```

### Detalles a corregir antes de grabar (los vi en el repo actual)

1. `load_nfl_data(seasons)` en [src/elo.py](../../src/elo.py) ignora el argumento `seasons` y siempre carga
   1999–2025. Si alguien cambia el rango en pantalla y no pasa nada, se rompe la confianza en el tutorial.
2. El decision log del notebook 01 dice `HOME_ADVANTAGE = 44` y el notebook 02 dice `42.2`. En el video usa solo 42.2.
3. Las gráficas del notebook 02 dibujan la línea de media en 1505, pero μ calibrada es 1503.1.
4. Color de Rams `"##003594"` (doble `#`) en la viz de evolución temporal del notebook 02.
5. El markdown del notebook 02 dice que el favorito gana el Super Bowl "en ~60–65 % de los casos". Con los datos
   reales, el favorito de Elo ganó **14 de 27** (52 %). Corrígelo: el dato real es mejor historia (cap. 17).

---

## 2. Cómo leer cada capítulo

Cada capítulo tiene:

- **Objetivo:** qué tiene que entender el espectador al terminar. Si no se cumple, el capítulo sobra.
- **Layout:** qué hay en pantalla (ver la tabla de abajo).
- **Orden en pantalla:** la secuencia exacta de lo que muestras, paso por paso.
- **Lo que dices:** frases clave. No es para leerlo palabra por palabra; son los puntos que no se pueden caer.
- **Transición:** la frase que engancha con el siguiente capítulo (evita que la gente se vaya entre bloques).

| Layout | Qué se ve | Cuándo |
|---|---|---|
| `CARA` | Tu cámara a pantalla completa (o 2/3 de la pantalla) | Hook, intro, limitaciones, cierre |
| `PIZARRA` | Excalidraw/iPad a pantalla completa + burbuja de cara abajo a la derecha | Teoría |
| `CÓDIGO` | Notebook a pantalla completa + burbuja abajo a la derecha | Práctica |
| `GRÁFICA` | Una gráfica a pantalla completa, sin burbuja | Momentos de "wow", tablas de resultados |

---

## 3. Guión detallado

### BLOQUE A · Gancho y contexto (0:00–3:00)

#### Cap. 0 · Lo que vamos a construir · [0:00–0:45] · `GRÁFICA` → `CARA`

- **Objetivo:** que en 45 segundos el espectador sepa qué gana si se queda.
- **Orden en pantalla:**
  1. (0:00) Gráfica de evolución Elo animada: Patriots subiendo en 2001–2019, Chiefs desde 2018. Sin hablar 1–2 s.
  2. (0:05) Corte a `CARA`.
  3. (0:20) Tabla Moneda / Elo / Vegas apareciendo fila por fila.
  4. (0:35) 1 segundo de los picks de esta semana (sin explicarlos).
  5. (0:40) Corte a `CARA` para la promesa.
- **Lo que dices:**
  - "Este número sabe que los Patriots fueron una dinastía. Nadie se lo dijo: lo descubrió solo con marcadores."
  - "Con una fórmula de los años 60, inventada para ajedrez, y datos gratis, este modelo acierta el **64 %** de los
    partidos de la NFL desde 2010."
  - "No le gana a Vegas. Pero cierra el **68 %** de la distancia entre tirar una moneda y Vegas."
  - "Hoy lo construimos juntos, desde cero, en Python. Al final vas a tener el tuyo prediciendo la semana que viene."
- **Transición:** "Antes de abrir el código, déjame decirte qué te vas a llevar."

#### Cap. 1 · Qué vas a aprender · [0:45–1:45] · `CARA` + lista en pantalla

- **Objetivo:** fijar expectativas y mostrar el mapa del video (los capítulos reducen el abandono).
- **Orden en pantalla:**
  1. Presentación de 1 frase: quién eres y la serie *"Pronosticando la NFL con un modelo de ELO"*.
  2. Mapa de 6 bloques en pantalla: Teoría → Datos → Código → Calibración → Evaluación → Predicción.
  3. Captura del repo en GitHub ("link en la descripción").
  4. Prerrequisitos en pantalla: Python básico + pandas.
- **Lo que dices:**
  - "Si no sabes estadística, mejor: todo lo explico con un ejemplo de tres equipos inventados."
  - "Cada capítulo tiene su notebook. Si te pierdes, en la carpeta `soluciones` está todo resuelto."
- **Transición:** "Empecemos por la pregunta obvia: ¿qué es Elo?"

#### Cap. 2 · ¿Qué es Elo? · [1:45–3:00] · `CARA` + imágenes de apoyo

- **Objetivo:** contexto histórico corto y la idea central en una frase.
- **Orden en pantalla:**
  1. Foto/ilustración de ajedrez + nombre "Arpad Elo".
  2. Mención de FiveThirtyEight (captura de su modelo NFL como referencia).
  3. Frase central en grande: **"Cada equipo es un número. Ese número se mueve según qué tan sorprendente fue el resultado."**
  4. Dos columnas: "Elo SÍ sabe" (resultados, localía, historial) / "Elo NO sabe" (lesiones, clima, quién juega).
- **Lo que dices:**
  - "En la NFL hay solo 17 partidos por equipo. Elo resume en un número qué tan bueno es un equipo hoy, sin
    necesitar estadísticas de jugadores."
  - "Te digo desde ya lo que NO sabe, porque al final del video te voy a enseñar el partido donde eso le costó caro."
    (siembra el cap. 17).
- **Transición:** "El modelo completo son cinco piezas. Vamos una por una."

---

### BLOQUE B · Teoría (3:00–11:45) · notebook `00_elo_a_mano`

> Regla del bloque: **una pieza = una fórmula = un ejemplo con números.** Nunca muestres una fórmula sin
> sustituir valores inmediatamente.

#### Cap. 3 · Pieza 1: un rating por equipo · [3:00–3:45] · `PIZARRA`

- **Objetivo:** entender 1500 de inicio y la suma cero.
- **Orden en pantalla:**
  1. Tres escudos inventados: **A, B, C**, cada uno con "1500".
  2. Una balanza: lo que gana uno, lo pierde el otro.
  3. Total de la liga escrito abajo: **4500** (lo vas a volver a mostrar en el cap. 8).
- **Lo que dices:** "El 1500 no significa nada por sí solo. Lo que importa es la **diferencia** entre dos equipos."
- **Transición:** "Y esa diferencia la convertimos en una probabilidad."

#### Cap. 4 · Pieza 2: de diferencia a probabilidad · [3:45–6:15] · `PIZARRA` → `CÓDIGO`

- **Objetivo:** que el espectador pueda leer la curva en S y entienda el 400.
- **Orden en pantalla:**
  1. Fórmula sin ventaja local primero (más simple):
     `P = 1 / (1 + 10^(−diff / 400))`
  2. Tres casos en una tabla que se va llenando:
     - diff = 0 → 50 %
     - diff = 100 → 64 %
     - diff = 400 → 91 % ("el favorito es 10 veces más probable")
  3. Cambio a `CÓDIGO`: 5 líneas que dibujan la curva en S (diff de −600 a 600 en X, probabilidad en Y).
  4. Marcar con puntos los tres casos sobre la curva.
- **Código:**
  ```python
  import numpy as np, matplotlib.pyplot as plt
  diff = np.linspace(-600, 600, 300)
  p = 1 / (1 + 10 ** (-diff / 400))
  plt.plot(diff, p); plt.axhline(0.5, ls="--"); plt.axvline(0, ls="--")
  ```
- **Lo que dices:**
  - "Fíjate que la curva se aplana en los extremos: nunca llega a 100 %. Elo nunca está seguro."
  - "El 400 es solo la escala. Podría ser 200 o 1000; lo importante es que es la misma para todos."
- **Transición:** "Ya sabemos predecir. Ahora: ¿qué pasa cuando el partido se juega?"

#### Cap. 5 · Pieza 3: actualización y K · [6:15–8:30] · `PIZARRA`

- **Objetivo:** entender que los puntos dependen de la sorpresa, y qué controla K.
- **Orden en pantalla:**
  1. Fórmula: `R_nuevo = R + K × (resultado − P_esperada)`
  2. Ejemplo: local 1550 vs visita 1500 (con HA = 42.2, que explicas en el cap. 6) → **P = 63 %**, K = 40.
  3. Dos ramas, lado a lado:
     - Gana el local (lo esperado): `40 × (1 − 0.63) = +14.8`
     - Pierde el local (sorpresa): `40 × (0 − 0.63) = −25.2`
  4. Animación de un "termostato": K bajo = terco, K alto = nervioso.
  5. Nota pequeña: playoffs usan K × 1.2 = 48.
- **Lo que dices:**
  - "Ganar lo que todos esperaban da pocos puntos. Perder lo que se esperaba ganar cuesta muchos."
  - "K es el único parámetro que decide qué tan rápido cambia de opinión el modelo. No lo vamos a adivinar:
    lo vamos a calibrar con datos."
- **Transición:** "En el ejemplo usé 42.2 puntos de ventaja para el local. ¿De dónde salen?"

#### Cap. 6 · Pieza 4: ventaja de local · [8:30–9:15] · `PIZARRA`

- **Objetivo:** HA como "puntos gratis" para el local.
- **Orden en pantalla:**
  1. Fórmula completa: `P_local = 1 / (1 + 10^(−(R_local − R_visita + HA) / 400))`
  2. Estadio con flecha "+42.2".
  3. Super Bowl con "+0" (campo neutral).
- **Lo que dices:** "Este número no me lo invento. Lo vamos a **despejar** de 26 años de datos en el capítulo 14."
- **Transición:** "Última pieza, y es la que más se olvida."

#### Cap. 7 · Pieza 5: regresión entre temporadas · [9:15–10:15] · `PIZARRA`

- **Objetivo:** entender por qué los ratings se "encogen" hacia la media cada año.
- **Orden en pantalla:**
  1. Fórmula: `R_inicio = (1 − α) × R_final + α × μ`
  2. Con α = 0.40 y μ = 1503.1:
     - Equipo de 1650 → arranca en **1591**
     - Equipo de 1400 → arranca en **1441**
  3. Flechas jalando ambos hacia el centro.
- **Lo que dices:** "Draft, agencia libre, salary cap. La NFL está diseñada para que los malos mejoren y los buenos
  se desarmen. Si no regresas los ratings, el modelo vive en el pasado."
- **Transición:** "Ya tenemos las cinco piezas. Pongámoslas a jugar una mini-temporada."

#### Cap. 8 · Mini-liga a mano: 3 equipos, 3 partidos · [10:15–11:45] · `CÓDIGO`

- **Objetivo:** ver todas las piezas funcionando juntas antes de tocar datos reales.
- **Orden en pantalla:** tabla que se va llenando partido por partido (K = 40, HA = 42.2):

  | Partido | P del local | Resultado | Cambio | A | B | C | Total |
  |---|---|---|---|---|---|---|---|
  | Inicio | | | | 1500 | 1500 | 1500 | 4500 |
  | A (local) vs B | 56.0 % | Gana A | +17.6 | 1517.6 | 1482.4 | 1500 | 4500 |
  | C (local) vs A | 53.5 % | Gana A (visita) | −21.4 para C | 1539.0 | 1482.4 | 1478.6 | 4500 |
  | B (local) vs C | 56.6 % | Gana B | +17.4 | 1539.0 | 1499.8 | 1461.2 | 4500 |

- **Lo que dices:**
  - "A ganó dos partidos y es el mejor. B perdió con A y le ganó a C: queda casi en 1500. Tiene sentido."
  - "Y el total sigue siendo **4500**. Nadie crea ni destruye puntos."
- **Pantalla final del bloque:** pizarra con los 5 parámetros: `1500 · HA · K · α · μ`.
  "Eso es todo el modelo."
- **Transición:** "Ahora hagamos esto mismo con 7,276 partidos reales. Y al rato vas a ver por qué mis parámetros
  no son los de FiveThirtyEight."

---

### BLOQUE C · Datos y código (11:45–21:45)

#### Cap. 9 · Setup del proyecto · [11:45–13:00] · `CÓDIGO` (terminal)

- **Objetivo:** que cualquiera tenga el entorno listo sin pausar el video 10 veces.
- **Orden en pantalla:**
  1. `git clone` del repo.
  2. `python3.11 -m venv .venv && source .venv/bin/activate`
  3. `pip install -r requirements.txt`
  4. Abrir `notebooks/01_datos.ipynb`.
- **Lo que dices:** "`nflreadpy` trae los datos abiertos de nflverse: gratis, sin API key, se actualizan cada semana."
- **Edición:** acelerar la instalación ×4 o cortarla.

#### Cap. 10 · Los datos · [13:00–15:45] · `CÓDIGO` · notebook `01_datos` (base: notebook 01 actual)

- **Objetivo:** entender qué es una fila, y por qué cada paso de limpieza importa.
- **Orden en pantalla:**
  1. Cargar el calendario y mostrar `df.shape` → **7,276 partidos**, 1999–2025.
     ```python
     import nflreadpy as nfl
     df = nfl.load_schedules(seasons=list(range(1999, 2026))).to_pandas()
     ```
  2. `df[['season','week','game_type','home_team','away_team','home_score','away_score']].head()`:
     "una fila = un partido".
  3. `game_type`: REG, WC, DIV, CON, SB.
  4. Unificar franquicias, con el porqué:
     ```python
     franquicias = {"STL": "LA", "LAR": "LA", "OAK": "LV", "LVR": "LV", "SD": "LAC"}
     df["home_team"] = df["home_team"].replace(franquicias)
     df["away_team"] = df["away_team"].replace(franquicias)
     ```
     "Si no hago esto, los Raiders 'nacen' de nuevo en 2020 con 1500 puntos."
  5. Variable objetivo: `df["home_team_win"] = (df["home_score"] > df["away_score"]).astype(int)`.
  6. Gráfica 1: home win rate por temporada. Señalar el 56 % histórico y el **~49 % de 2020** (COVID, sin aficionados).
  7. Gráfica 2: juegos por temporada. Marcar 2002 (llegan los Texans) y 2021 (17 juegos).
- **Lo que dices:**
  - "¿Por qué hay 271 juegos en 2022 y no 272? Se canceló el Bills–Bengals después del paro cardíaco de Damar Hamlin."
    (dato humano, retiene).
  - "El orden importa: Elo procesa partido por partido, así que ordeno por temporada y semana."
- **Transición:** "Datos listos. Ahora las cuatro funciones que ya hicimos a mano."

#### Cap. 11 · Programando Elo: 4 funciones · [15:45–18:30] · `CÓDIGO` · notebook `02_elo_desde_cero`

- **Objetivo:** pasar cada fórmula de la pizarra a código y **comprobarla con el mismo número**.
- **Orden en pantalla:** una función → una celda de prueba → el número de la pizarra en una esquina del video.
  1. `expected_win_prob(elo_home, elo_away, ha)` → prueba `1550, 1500, 42.2` → **0.63** ✅
  2. `update_elo(elo_home, elo_away, result, k, ha)` → prueba gana/pierde → **+14.8 / −25.2** ✅
  3. `apply_season_regression(ratings, alpha, mu)` → prueba `{"X": 1650}` → **1591** ✅
  4. Estado inicial: `{equipo: 1500 for equipo in equipos}`.
  5. Re-correr la mini-liga del cap. 8 con estas funciones → mismo resultado, total 4500 ✅
- **Código de referencia:** [src/elo.py](../../src/elo.py) líneas 85–148.
- **Lo que dices:** "Siempre que programes un modelo, pruébalo primero con un caso que puedas calcular a mano."
- **Transición:** "Con estas piezas, el sistema completo es un solo for."

#### Cap. 12 · El loop de 26 temporadas · [18:30–20:30] · `CÓDIGO`

- **Objetivo:** entender el flujo partido por partido y por qué se guarda el Elo **antes** del partido.
- **Orden en pantalla:**
  1. Diagrama rápido (3 s): ¿cambió la temporada? → regresión → calcular P → actualizar → guardar.
  2. Escribir `run_elo_system` por partes (dict de K por `game_type`, HA = 0 en SB, el `for`, el `records.append`).
  3. Resaltar `elo_home_pre` / `elo_away_pre` / `p_home`.
  4. Correr con parámetros de FiveThirtyEight: `HA = 65, K = 20, α = 0.33, μ = 1505`.
  5. Mostrar `history_df.head()` y `len(history_df)` → 7,276.
- **Lo que dices:** "Guardo el rating de **antes** del partido porque es lo único que el modelo sabía al momento
  de predecir. Si uso el de después, estoy haciendo trampa: a eso se le llama *data leakage*."
- **Transición:** "Corrió. ¿Pero tiene sentido lo que salió?"

#### Cap. 13 · Primer ranking y dinastías · [20:30–21:45] · `GRÁFICA`

- **Objetivo:** el momento "wow": el modelo encontró la historia de la NFL solo.
- **Orden en pantalla:**
  1. Gráfica de evolución al cierre de cada temporada: NE, KC, SEA, PIT, GB, LA.
  2. Señalar: dinastía Patriots 2001–2019, caída después de Brady, ascenso Chiefs desde 2018.
  3. Ranking de barras al cierre de 2025 (top: **SEA 1737, DEN 1656, NE 1653, HOU 1634, BUF 1630**; fondo: ARI, TEN, LV).
- **Lo que dices:** "Nunca le dije quién es Brady ni quién es Mahomes. Solo marcadores."
- **Transición:** "Pero estos números usan los parámetros de FiveThirtyEight, calibrados con datos desde 1920.
  ¿Sirven para la NFL de hoy? Vamos a dejar que los datos decidan."

---

### BLOQUE D · Calibración (21:45–26:00) · notebook `03_calibracion`

#### Cap. 14 · Calibrando la ventaja de local y μ · [21:45–23:30] · `PIZARRA` → `CÓDIGO`

- **Objetivo:** ver que un parámetro se puede **derivar** con álgebra, no solo buscar.
- **Orden en pantalla:**
  1. Pizarra: "Si los dos equipos valen lo mismo, la única razón por la que el local gana más del 50 % es la localía."
  2. Despeje en 3 líneas, partiendo de `WR = 1 / (1 + 10^(−HA/400))`, hasta `HA = −400 × log10(1/WR − 1)`.
  3. Código `estimate_home_advantage(df)` → WR 56.1 % → **HA = 42.2**.
  4. Tabla por ventana de tiempo:

     | Ventana | Home win rate | HA |
     |---|---|---|
     | 1999–2025 | 56.1 % | 42.2 |
     | Últimas 10 | 54.5 % | 31.0 |
     | Últimas 5 | 53.9 % | 27.4 |

  5. μ: correr una vez y medir la media real de los ratings → **1503.1**.
- **Lo que dices:** "La ventaja de jugar en casa en la NFL se está encogiendo. Por qué es otra discusión,
  pero el dato es claro." (pregunta abierta para los comentarios).
- **Transición:** "HA y μ salieron con álgebra. K y α no tienen fórmula: hay que probar. Pero, ¿probar contra qué?"

#### Cap. 15 · Brier Score y grid search · [23:30–26:00] · `PIZARRA` → `CÓDIGO` → `GRÁFICA`

- **Objetivo:** entender cómo se mide una probabilidad y cómo calibrar sin hacer trampa.
- **Orden en pantalla:**
  1. Pizarra · Brier en 30 s: `(probabilidad − resultado)²`, promediado.
     - Moneda siempre 50 % → 0.25.
     - Predijiste 63 % y ganó → `(0.63 − 1)² = 0.137`.
     - Menor es mejor.
  2. Pizarra · línea de tiempo: **calibrar 2010–2019 | validar 2020–2025**.
  3. Código del grid: K ∈ {10, 15, 20, 24, 28, 32, 40} × α ∈ {0.20, 0.25, 0.33, 0.40} = 28 combinaciones.
  4. Heatmap K × α coloreado por Brier (salta a la vista la mejor combinación).
  5. Resultado: **K = 40, α = 0.40**.
  6. Tabla "FiveThirtyEight vs. nosotros":

     | Parámetro | FiveThirtyEight | Nosotros |
     |---|---|---|
     | HA | 65 | 42.2 |
     | K | 20 | 40 |
     | α | 0.33 | 0.40 |
     | μ | 1505 | 1503.1 |

- **Lo que dices:**
  - "Nunca uses K-Fold aleatorio con series de tiempo: estarías usando el futuro para predecir el pasado."
  - "La NFL moderna es más volátil: salary cap, agencia libre, más paridad. Por eso K más alto y regresión más fuerte."
- **Edición:** el grid tarda; corta la espera ("lo dejé corriendo…").
- **Transición:** "Ya tenemos nuestro modelo calibrado. Momento de la verdad: ¿qué tan bueno es?"

---

### BLOQUE E · Evaluación (26:00–30:45) · notebook `04_evaluacion`

#### Cap. 16 · ¿Qué tan bueno es? Contra la moneda y contra Vegas · [26:00–28:00] · `GRÁFICA` → `CÓDIGO`

- **Objetivo:** leer resultados con honestidad: mejoramos, pero hay un techo.
- **Orden en pantalla:**
  1. Accuracy: `(p_home > 0.5) == result` → **64.0 %** (2010–2025, temporada regular).
  2. Tabla que se llena de abajo hacia arriba (4,175 juegos de temporada regular):

     | Modelo | Brier | Accuracy |
     |---|---|---|
     | Moneda 50/50 | 0.2500 | ~56 % (siempre local) |
     | Elo con parámetros FiveThirtyEight | 0.2267 | — |
     | **Elo calibrado** | **0.2235** | **64.0 %** |
     | Vegas | 0.2114 | ~67 % |

  3. Barra horizontal de "distancia cerrada": moneda 0 % → Elo calibrado 68 % → Vegas 100 %.
  4. Quitar el vig en 1 línea: `P_real = P_local / (P_local + P_visita)`.
  5. Calibration curve: "cuando el modelo dice 70 %, ¿pasa 70 % de las veces?". Leer puntos sobre/bajo la diagonal.
- **Lo que dices:**
  - "Vegas es el techo, no un ingrediente. Si lo meto como variable, mi modelo solo copia a Vegas."
  - "Que el accuracy sea 64 % no dice todo. Lo importante es que cuando digo 70 %, pase 70 %."
- **Transición:** "Y ahora la parte divertida: cuando el modelo se equivoca."

#### Cap. 17 · Upsets: cuando el modelo falla · [28:00–29:15] · `GRÁFICA` + clips/fotos

- **Objetivo:** probabilidad ≠ certeza, y sembrar el episodio 2.
- **Orden en pantalla:**
  1. Super Bowls: el favorito de Elo ganó **14 de 27** (52 %). "En el Super Bowl, Elo es casi una moneda."
  2. La mayor sorpresa de la historia del modelo: **2008, semana 3, Dolphins en Foxborough**. Elo le daba a NE
     **89 %**. Ganó Miami.
  3. Pregunta en pantalla: "¿Qué no sabía el modelo?" → Brady se había roto la rodilla en la semana 1.
  4. Otro: **2020, semana 17, KC vs LAC**: Elo le daba a KC **88 %**. KC descansó a sus titulares y perdió.
- **Lo que dices:**
  - "Un 65 % pierde 35 de cada 100 veces. Eso no es un error, es probabilidad."
  - "Pero estos dos no fueron mala suerte: el modelo no sabía quién jugaba."
- **Transición:** "Con todo y sus fallas, veamos qué dice para esta semana."

#### Cap. 18 · Predicciones de esta semana · [29:15–30:45] · `CÓDIGO` → `GRÁFICA` (base: notebook 05)

- **Objetivo:** cerrar el ciclo: del histórico a algo útil hoy.
- **Orden en pantalla:**
  1. Lógica en pantalla: Elo de cierre 2025 → regresión → actualizar con los resultados reales de 2026 ya jugados.
  2. Tabla de partidos de la semana actual con probabilidad.
  3. Heatmap equipo × semana.
  4. Récord real 2026 (semanas 1–11, 163 partidos): **Modelo 1 · Elo 96-66-1 (59 %)**, Brier 0.2199;
     Vegas 0.2087 en esos mismos partidos.
     (Actualiza estos números el día que grabes: `python3 src/compare_models.py --tabla`.)
- **Lo que dices:** "Cada martes publico estos picks en Instagram. Así puedes ver si el modelo acierta en tiempo real."
- **Transición:** "Y aquí viene lo que me tiene más emocionado."

---

### BLOQUE F · Cierre (30:45–33:00)

#### Cap. 19 · Limitaciones y el próximo video · [30:45–31:45] · `CARA`

- **Objetivo:** honestidad + razón para volver.
- **Orden en pantalla:**
  1. `CARA`: recordar el partido de los Dolphins.
  2. Gráfico teaser: "QB titular = **80 puntos de Elo**".
  3. Récord 2026: 96-66-1 → **106-56-1** con el Modelo 2.
- **Lo que dices:** "Cuando le enseñé al modelo quién falta, un QB titular resultó valer 80 puntos. Y el récord de
  esta temporada pasó de 96 a 106 aciertos. Eso es el próximo video."

#### Cap. 20 · Recap y reto · [31:45–33:00] · `CARA`

- **Orden en pantalla:**
  1. Recap en 3 frases (con texto en pantalla):
     un número por equipo · se mueve según la sorpresa · se calibra con datos y se mide con Brier.
  2. **Reto:** "Corre el grid con tus propios rangos de K y α y dime en los comentarios si le ganas a 0.2235."
  3. Link al repo, suscripción, serie semanal.
  4. Disclaimer: no es consejo de apuesta.
  5. Pantalla final de YouTube (20 s) con el video siguiente.

**Duración total estimada: ~33 min.**

---

## 4. Capítulos para la descripción de YouTube

```
0:00 Lo que vamos a construir
0:45 Qué vas a aprender
1:45 ¿Qué es Elo?
3:00 Teoría 1: un rating por equipo
3:45 Teoría 2: de rating a probabilidad
6:15 Teoría 3: K y la sorpresa
8:30 Teoría 4: ventaja de local
9:15 Teoría 5: regresión entre temporadas
10:15 Mini-liga a mano
11:45 Setup del proyecto
13:00 Los datos (nflreadpy)
15:45 Programando Elo: 4 funciones
18:30 El loop de 26 temporadas
20:30 Primer ranking y dinastías
21:45 Calibrando la ventaja de local
23:30 Brier Score y grid search
26:00 ¿Qué tan bueno es? vs Vegas
28:00 Upsets: cuando el modelo falla
29:15 Predicciones de esta semana
30:45 Limitaciones y próximo video
31:45 Recap y reto
```

---

## 5. Títulos y miniatura (opciones)

**Títulos**
1. Construí un modelo para predecir la NFL (y casi le gano a Vegas)
2. Cómo predecir la NFL con Python: modelo Elo desde cero
3. La fórmula de ajedrez que predice el 64 % de los partidos de la NFL

**Miniatura:** curva en S grande + "64 %" + gráfica de dinastía Patriots→Chiefs. Texto máximo 3 palabras
("¿LE GANO A VEGAS?").

---

## 6. Material a preparar antes de grabar

- [ ] Repo `nfl-elo-desde-cero` con los 5 notebooks (versión vacía para grabar + versión resuelta en `soluciones/`)
- [ ] Corregir los 5 detalles de la sección 1
- [ ] Pizarra/Excalidraw: curva en S, ejemplo 1550 vs 1500, regresión, mini-liga, despeje de HA, timeline calibrar/validar
- [ ] Gráficas exportadas en alta resolución: evolución Elo, ranking 2025, heatmap K × α, calibration curve, tabla Brier
- [ ] Números de 2026 actualizados el día de grabación (`compare_models.py --tabla`)
- [ ] Clips para Shorts/Reels (salen del mismo material):
  1. "La fórmula de 1 línea que predice la NFL" (curva en S, 45 s)
  2. "¿Por qué ganar no siempre te sube mucho el rating?" (K y sorpresa, 40 s)
  3. "Cuánto vale jugar en casa en la NFL… y se está encogiendo" (HA 42 → 27, 40 s)
  4. "El partido que mi modelo no vio venir" (Dolphins 2008, 89 %, 45 s)
  5. "Mi modelo vs Vegas" (tabla Brier, 30 s)
