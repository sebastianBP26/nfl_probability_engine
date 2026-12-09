# Semana 14 · Modelo 2: Elo + ausencias

## ¿Cómo va el modelo? (semanas 1–13 · pick si prob. > 50%)

_Historial publicado · Semanas 1–9: modelo Elo · semanas 10–13: Elo + ausencias (pronósticos congelados antes de cada partido)._

- Récord del modelo en la temporada (aciertos-fallos-empates): **116-76-1 (60.4%)**
- Semana 13: 9-5 (64.3%)
- Aciertos que el propio modelo esperaba: 123.6 → reales: 116.5 (empate = ½)
- Brier: 0.216 (moneda al aire = 0.250) · Log loss: 0.622 (moneda = 0.693)
- Cuando eligió al local: 74-49-1 · al visitante: 42-27
- En esos mismos partidos, siempre el local: 101-91-1
- Favorito de Las Vegas: 129-62-1 (67.4%) · el modelo coincide con Las Vegas en 84.9% de los picks · Brier Las Vegas: 0.211
- El batacazo de la semana 13: **TEN** ganó con solo 32% de probabilidad (WAS 20–27 TEN)

### Calibración (temporada)

_Historial publicado · Semanas 1–9: modelo Elo · semanas 10–13: Elo + ausencias (gráfica 11_calibracion)._

| Confianza | Partidos | Récord | Prob. media | % real |
|---|---|---|---|---|
| 50–60% | 73 | 32-40-1 | 55% | 45% |
| 60–70% | 70 | 40-30 | 65% | 57% |
| 70–80% | 42 | 36-6 | 75% | 86% |
| 80%+ | 8 | 8-0 | 85% | 100% |

## Modelo 1 (Elo) vs Modelo 2 (Elo + ausencias)

Pronósticos congelados antes de cada kickoff · semanas 1–13 · 193 partidos · pick si prob. > 50%

| Modelo | Récord | % aciertos | Brier | Log loss |
|---|---|---|---|---|
| Modelo 2 · Elo + ausencias | 126-66-1 | 65.5% | 0.211 | 0.612 |
| Modelo 1 · Elo | 115-77-1 | 59.8% | 0.217 | 0.623 |
| Las Vegas (referencia) | — | 67.4% | 0.211 | — |

- Mejor Brier hasta ahora: **Modelo 2 · Elo + ausencias** (más bajo = mejor).
- Eligieron distinto favorito en 13 partidos → acertó el Modelo 1 en 1 y el Modelo 2 en 12.
- Semanas 1–9: reconstruidas (backfill) con el reporte final de lesiones de cada semana.

### Semana 14: dónde difieren (ausencias según provisional: reporte sem. 13)

- MIN @ NE: Modelo 1 NE 54% · Modelo 2 MIN 58% · **cambia el favorito**
    - NE (-82 Elo): Drake Maye (QB, inicia Tommy DeVito)
- ATL @ CLE: Modelo 1 CLE 66% · Modelo 2 CLE 57%
    - ATL (-29 Elo): Jahan Dotson (WRTE, Out sem. 13)
    - CLE (-90 Elo): Deshaun Watson (QB, inicia Shedeur Sanders)
- TB @ BAL: Modelo 1 BAL 55% · Modelo 2 TB 54% · **cambia el favorito**
    - BAL (-84 Elo): Lamar Jackson (QB, inicia Jacoby Brissett)
- IND @ PHI: Modelo 1 PHI 65% · Modelo 2 PHI 59%
    - IND (-30 Elo): Josh Downs (WRTE, otro equipo)
    - PHI (-103 Elo): Jalen Hurts (QB, inicia Joe Milton III); Dallas Goedert (WRTE, Out sem. 13)
- LA @ SF: Modelo 1 SF 71% · Modelo 2 SF 78%
    - LA (-69 Elo): Davis Allen (WRTE, IR); Puka Nacua (WRTE, IR)
- NO @ CAR: Modelo 1 CAR 70% · Modelo 2 CAR 76%
    - NO (-80 Elo): Tyler Shough (QB, inicia Spencer Rattler)
- CHI @ MIA: Modelo 1 CHI 83% · Modelo 2 CHI 88%
    - CHI (-23 Elo): Colston Loveland (WRTE, Out sem. 13)
    - MIA (-112 Elo): Malik Willis (QB, inicia Kyle McCord); Malik Washington (WRTE, IR)
- PIT @ JAX: Modelo 1 JAX 55% · Modelo 2 JAX 60%
    - PIT (-84 Elo): Aaron Rodgers (QB, inicia Mason Rudolph)
    - JAX (-38 Elo): Brenton Strange (WRTE, Out sem. 13); Parker Washington (WRTE, Out sem. 13)
- NYG @ SEA: Modelo 1 SEA 70% · Modelo 2 SEA 75%
    - NYG (-84 Elo): Jaxson Dart (QB, inicia J.J. McCarthy)
- HOU @ WAS: Modelo 1 HOU 51% · Modelo 2 HOU 53%
    - WAS (-29 Elo): Antonio Williams (WRTE, Out sem. 13)
- TEN @ DET: Modelo 1 DET 86% · Modelo 2 DET 89%
    - TEN (-34 Elo): Chimere Dike (WRTE, IR)

_Ojo: el reporte de lesiones de esta semana aún no sale. Vuelve a correr `python3 src/weekly_content.py --solo-pronosticos` el viernes/sábado para congelar la versión final del Modelo 2._

## Picks de la semana 14 (hora CDMX)

- jue 10 dic 19:15 · MIN @ NE → **MIN 58%**
- dom 13 dic 12:00 · ATL @ CLE → **CLE 57%**
- dom 13 dic 12:00 · CHI @ MIA → **CHI 88%**
- dom 13 dic 12:00 · DEN @ NYJ → **DEN 76%**
- dom 13 dic 12:00 · HOU @ WAS → **HOU 53%**
- dom 13 dic 12:00 · IND @ PHI → **PHI 59%**
- dom 13 dic 12:00 · KC @ CIN → **KC 53%**
- dom 13 dic 12:00 · NO @ CAR → **CAR 76%**
- dom 13 dic 12:00 · TB @ BAL → **TB 54%**
- dom 13 dic 12:00 · TEN @ DET → **DET 89%**
- dom 13 dic 15:05 · LAC @ LV → **LV 66%**
- dom 13 dic 15:25 · LA @ SF → **SF 78%**
- dom 13 dic 15:25 · NYG @ SEA → **SEA 75%**
- dom 13 dic 19:20 · BUF @ GB → **BUF 63%**
- lun 14 dic 19:15 · PIT @ JAX → **JAX 60%**

## Destacados

- **El más claro** · TEN @ DET: El favorito más claro de la semana: DET gana con 88.5%
- **La moneda al aire** · KC @ CIN: Solo 6.4 puntos de diferencia: el partido más parejo de la semana
- **La sorpresa** · TB @ BAL: Las Vegas va con BAL (54.8%). El modelo va con TB (54.3%).
