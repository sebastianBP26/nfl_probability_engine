# Mi modelo de la NFL se muda a AWS

Serie en español donde llevo este motor de pronósticos (ELO + Monte Carlo en Python)
de mi laptop a AWS, paso a paso, empezando sin experiencia previa en la nube.

## Qué corre en la nube y qué no

| Parte | Dónde corre |
|---|---|
| Datos (ELO base, registro de pronósticos, parámetros) | **S3** |
| ELO y probabilidades de la semana | **Lambda**, programada cada martes con **EventBridge Scheduler** |
| Página pública con los pronósticos | **S3 + CloudFront** |
| Imágenes para redes, Modelo 2 (ausencias), estadísticas del canal | Local (por ahora) |

## Episodios

| # | Tema | Servicios | Video | Artículo | Código |
|---|---|---|---|---|---|
| 1 | Detrás del modelo: ELO y Monte Carlo | — | _pendiente_ | _pendiente_ | [`src/`](../src) |
| 2 | Cuenta segura y datos en S3 | IAM, Budgets, S3 | _pendiente_ | _pendiente_ | tag `ep2` |
| 3 | El modelo corre en Lambda | Lambda, CloudWatch Logs | _pendiente_ | _pendiente_ | tag `ep3` |
| 4 | Pronósticos automáticos cada semana | EventBridge Scheduler | _pendiente_ | _pendiente_ | tag `ep4` |
| 5 | Los pronósticos en una página web | S3, CloudFront | _pendiente_ | _pendiente_ | tag `ep5` |
| 6 | La IA escribe el análisis de cada partido | Bedrock | _pendiente_ | _pendiente_ | tag `ep6` |

## Costos

Cada episodio anota lo que costó en AWS. Objetivo: menos de 1 USD al mes.

## Seguridad

- Sin llaves de acceso en el repo: solo credenciales temporales.
- La cuenta usa el plan gratuito: no se activan IAM Identity Center ni AWS Organizations (convierten la cuenta a plan de pago).
- `.aws/`, `.env` y `*.pem` están en `.gitignore`.
