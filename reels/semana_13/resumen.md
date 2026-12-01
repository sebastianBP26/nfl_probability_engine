# Semana 13 · Pronosticando la NFL con un modelo de ELO

## ¿Cómo va el modelo? (semanas 1–12 · pick si prob. > 50%)

- Récord del modelo en la temporada (aciertos-fallos-empates): **106-72-1 (59.5%)**
- Semana 12: 10-6 (62.5%)
- Aciertos que el propio modelo esperaba: 113.6 → reales: 106.5 (empate = ½)
- Brier: 0.218 (moneda al aire = 0.250) · Log loss: 0.626 (moneda = 0.693)
- Cuando eligió al local: 68-49-1 · al visitante: 38-23
- En esos mismos partidos, siempre el local: 91-87-1
- Favorito de Las Vegas: 121-56-1 (68.3%) · el modelo coincide con Las Vegas en 83.7% de los picks · Brier Las Vegas: 0.209
- El batacazo de la semana 12: **LV** ganó con solo 32% de probabilidad (LV 16–13 CLE)

### Calibración (temporada)

| Confianza | Partidos | Récord | Prob. media | % real |
|---|---|---|---|---|
| 50–60% | 72 | 32-39-1 | 55% | 45% |
| 60–70% | 64 | 36-28 | 65% | 56% |
| 70–80% | 37 | 32-5 | 75% | 86% |
| 80%+ | 6 | 6-0 | 84% | 100% |

## Modelo 1 (Elo) vs Modelo 2 (Elo + ausencias)

Pronósticos congelados antes de cada kickoff · semanas 1–12 · 179 partidos · pick si prob. > 50%

| Modelo | Récord | % aciertos | Brier | Log loss |
|---|---|---|---|---|
| Modelo 2 · Elo + ausencias | 117-61-1 | 65.6% | 0.211 | 0.613 |
| Modelo 1 · Elo | 106-72-1 | 59.5% | 0.218 | 0.626 |
| Las Vegas (referencia) | — | 68.3% | 0.209 | — |

- Mejor Brier hasta ahora: **Modelo 2 · Elo + ausencias** (más bajo = mejor).
- Eligieron distinto favorito en 13 partidos → acertó el Modelo 1 en 1 y el Modelo 2 en 12.
- Semanas 1–9: reconstruidas (backfill) con el reporte final de lesiones de cada semana.

### Semana 13: dónde difieren (ausencias según provisional: reporte sem. 12)

- LAC @ TB: Modelo 1 TB 61% · Modelo 2 TB 71%
    - LAC (-80 Elo): Justin Herbert (QB, inicia DJ Uiagalelei)
- HOU @ PIT: Modelo 1 PIT 61% · Modelo 2 PIT 51%
    - PIT (-80 Elo): Aaron Rodgers (QB, inicia Mason Rudolph)
- CIN @ CLE: Modelo 1 CIN 57% · Modelo 2 CIN 66%
    - CLE (-86 Elo): Deshaun Watson (QB, inicia Shedeur Sanders)
- BUF @ NE: Modelo 1 BUF 60% · Modelo 2 BUF 65%
    - NE (-49 Elo): Drake Maye (QB, Out sem. 12)
- KC @ LA: Modelo 1 LA 61% · Modelo 2 LA 56%
    - LA (-40 Elo): Puka Nacua (WRTE, IR)
- JAX @ CHI: Modelo 1 CHI 64% · Modelo 2 CHI 68%
    - JAX (-20 Elo): Parker Washington (WRTE, Out sem. 12)
- MIA @ DEN: Modelo 1 DEN 87% · Modelo 2 DEN 90%
    - MIA (-80 Elo): Malik Willis (QB, inicia Kyle McCord)
- SF @ NYG: Modelo 1 SF 66% · Modelo 2 SF 64%
    - SF (-67 Elo): Brock Purdy (QB, Out sem. 12); Jordan Watkins (WRTE, Out sem. 12)
    - NYG (-82 Elo): Jaxson Dart (QB, inicia J.J. McCarthy)
- GB @ NO: Modelo 1 GB 62% · Modelo 2 GB 60%

_Ojo: el reporte de lesiones de esta semana aún no sale. Vuelve a correr `python3 src/weekly_content.py --solo-pronosticos` el viernes/sábado para congelar la versión final del Modelo 2._

## Picks de la semana 13 (hora CDMX)

- jue 3 dic 19:15 · KC @ LA → **LA 61%**
- dom 6 dic 12:00 · CIN @ CLE → **CIN 57%**
- dom 6 dic 12:00 · DET @ ATL → **DET 68%**
- dom 6 dic 12:00 · GB @ NO → **GB 62%**
- dom 6 dic 12:00 · JAX @ CHI → **CHI 64%**
- dom 6 dic 12:00 · LAC @ TB → **TB 61%**
- dom 6 dic 12:00 · SF @ NYG → **SF 66%**
- dom 6 dic 12:00 · WAS @ TEN → **WAS 70%**
- dom 6 dic 15:05 · MIA @ DEN → **DEN 87%**
- dom 6 dic 15:05 · PHI @ ARI → **PHI 59%**
- dom 6 dic 15:25 · BUF @ NE → **BUF 60%**
- dom 6 dic 15:25 · CAR @ MIN → **MIN 69%**
- dom 6 dic 19:20 · HOU @ PIT → **PIT 61%**
- lun 7 dic 19:15 · DAL @ SEA → **SEA 77%**

## Destacados

- **El más claro** · MIA @ DEN: El favorito más claro de la semana: DEN gana con 87.1%
- **La moneda al aire** · CIN @ CLE: Solo 14.0 puntos de diferencia: el partido más parejo de la semana
- **La sorpresa** · HOU @ PIT: Las Vegas va con HOU (57.4%). El modelo va con PIT (61.2%).
