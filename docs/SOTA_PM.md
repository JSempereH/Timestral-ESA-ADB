# SOTA en mantenimiento predictivo y deteccion de anomalias vs Timestral (borrador 1)

Estado: **borrador**. Cada afirmacion lleva su nivel de confianza:
- **[V]** leida en la fuente primaria durante esta investigacion.
- **[R]** leida en un resumen generado por modelo de la fuente (no verbatim).
- **[N]** no confirmada: viene de busquedas o de conocimiento previo y hay que verificarla antes de usarla.

## 1. Lo que se ha podido verificar

### 1.1 TimeCopilot
Fuentes: [repo](https://github.com/TimeCopilot/timecopilot), [docs](https://docs.timecopilot.dev/), [paper 2509.00616](https://arxiv.org/abs/2509.00616) (solo abstract).

- Son **dos productos**. `TimeCopilot` es el agente LLM, y exige un parametro `llm` sin valor por defecto (la docs usa `openai:gpt-4o-mini`). `FoundationForecast` es la libreria sin LLM, Apache-2.0, con 17-18 wrappers: Chronos, Moirai, TimesFM, TiRex, Toto, Sundial, FlowState, TabPFN, TimeGPT y **Timestral**, entre otros. [V]
- Todos los modelos comparten `forecast`, `cross_validation` y `detect_anomalies(df, h=None, freq=None, n_windows=None, level=99)`. [V]
- La deteccion es **por intervalo de prediccion**: cada modelo hace backtest del historico y marca los valores fuera del intervalo `level`. Es por serie (`unique_id`), sin atribucion por canal, sin parametro de covariables confirmado y **sin modo online** (reejecuta backtests sobre todo el historico). [V]
- Es zero-shot por defecto. Solo Chronos-2 y TimeGPT admiten fine-tuning, y se hace "al vuelo" en cada ventana. Chronos-3 no admite fine-tuning. [V]
- La explicabilidad es **texto del LLM** ("natural language explanations"), no atribucion a canales. [V]
- Licencias: Moirai, Tabby, PatchTST-FM r1 y TimeH2O no comerciales; TimesFM 3.0 pesos no comerciales; Timestral con umbral de ingresos; TimeGPT requiere clave de Nixtla. [V]
- Sin confirmar: tiempos en CPU, version y fecha de la ultima release, que `detect_anomalies` use un modelo con fine-tuning, y contenido del paper completo. [N]

**Conclusion provisional.** TimeCopilot no es un detector nuevo. Es una capa de orquestacion y un adaptador comun a 18 modelos. Para produccion online, no supervisada y desplegada en local no encaja: el agente exige un LLM externo, el AD no es online ni multicanal, y su criterio (intervalo al 99 %) equivale al que ya usamos con Timestral. **Si tiene sentido como arnes de comparacion**: permite correr Chronos, TimesFM, TiRex, Moirai o Toto con la misma API sobre nuestros hosts y comparar con Timestral, siempre que la licencia de cada modelo no impida el uso previsto.

### 1.2 Benchmarks generales
- **mTSBench** ([2506.21550](https://arxiv.org/abs/2506.21550)): 344 series multivariantes, 19 datasets, 12 dominios, 24 detectores, 3 selectores de modelo. **Ningun detector domina**. En VUS-PR, el selector PCA (0,348) supera a Orthus (0,333), FMMS (0,326) y MetaOD (0,229). El mejor posible a posteriori (Oracle) es 0,524. [V para la fila de la Tabla 2; R para el resto]
- **TSB-AD**: el README lista como detectores basados en foundation models OFA, Lag-Llama, Chronos, TimesFM y MOMENT. SAND es el unico descrito como streaming. KShapeAD es su version offline. M2N2 actualiza con instancias normales del test. [V]
- **TSB-AD-M, VUS-PR medio** calculado por mi a partir de `multi_mergedTable_VUS-PR.csv` del repo oficial (180 series, sin NaN) [V, calculo propio]:
  CNN 0,313; OmniAnomaly 0,312; PCA 0,310; LSTMAD 0,307; USAD 0,304; AutoEncoder 0,295; KMeansAD 0,295; CBLOF 0,273; MCD 0,271; OCSVM 0,265; Donut 0,260; RobustPCA 0,239; FITS 0,215; OFA 0,211; EIF 0,210; COPOD 0,203; IForest 0,203; HBOS 0,190; TimesNet 0,186; KNN 0,184; TranAD 0,176; LOF 0,139; AnomalyTransformer 0,118.
  - Coincide con la tabla del paper de MMPAD ([2604.02445](https://arxiv.org/abs/2604.02445)), que añade su propio metodo (0,354) por encima. Esa pagina no es la clasificacion de la web oficial, que no se pudo leer; hay envios posteriores (AxonAD, CHARM, StreamVAE, TSPulse, Time-RCD, xLSTMAD) en `leaderboard_results/` sin revisar.
  - **Los modelos profundos de moda (TimesNet, TranAD, AnomalyTransformer) quedan por debajo de PCA.** El unico foundation model con columna multivariante, OFA, queda en 0,211. Chronos, TimesFM, MOMENT y Lag-Llama **no tienen resultado multivariante** (MOMENT solo univariante: 0,386 ajustado y 0,379 zero-shot, segun el paper de MMPAD).
  - Es otro dominio, otra metrica (VUS-PR) y sin deteccion online: sirve como contexto, no como comparacion directa con E4.

### 1.3 ESA-ADB
- No se pudo leer el paper original ([2406.17826](https://arxiv.org/abs/2406.17826), HTML 404). Faltan sus tablas de baselines. [N]
- Estudio posterior ([2607.07335](https://arxiv.org/abs/2607.07335)), Mision 2, canales completos, F0.5 por evento: CNN multiescala 0,279; GCN 0,199; GAT 0,172; ECOD 0,062; Elliptic Envelope 0,073. En el subconjunto de canales 18-28, la CNN llega a 0,712. [V]
  - Los modelos supervisados entrenan con etiquetas, y ECOD y EE con la primera mitad de la serie con umbral al percentil 99,9 de validacion. No indica reentrenamiento ni manejo de drift. [V]
  - El texto tiene inconsistencias: el texto y la Tabla VI discrepan en tiempos, y la fila de GCN de la Mision 2 es identica a la de la Mision 1, probable error de copia. **Tratar con cautela.** [V]
- Esas cifras no son comparables con las de este repo: F0.5 por evento sin la correccion de tiempo (TNR en segundos) que usamos, y modelos supervisados.

### 1.4 Diagnostico (atribucion a canal)
[Garg et al. 2109.11428](https://arxiv.org/abs/2109.11428): el diagnostico se define como predecir los canales que se desvian y se puntua con RC-top-3 y HitRate@150. El mejor fue el autoencoder univariante totalmente conectado (UAE) con scoring gaussiano dinamico (RC-top-3 medio 0,77), frente a 0,62 de la senal cruda; la diferencia entre metodos no fue estadisticamente significativa. [R]

**Idea que se desprende:** un detector **por canal** (como nuestro CUSUM por canal sobre residuos) ya da atribucion de forma natural. Los metodos multivariantes necesitan un paso extra de diagnostico y, segun este estudio, no ganaron claramente al univariante.

### 1.5 Librerias (README/PyPI leidos; fechas de ultimo commit sin confirmar)
| Libreria | Version (PyPI) | Licencia | Online | Drift | Multivariante | Atribucion |
|---|---|---|---|---|---|---|
| [PySAD](https://github.com/selimfirat/pysad) | 0.10.1 | BSD-3 | si, un punto cada vez | ADWIN, Page-Hinkley, `DriftAdaptiveDetector` | si | solo `LODA.explain_partial` |
| [River](https://github.com/online-ml/river) | no confirmada | BSD-3 | si | familia "drift" (sin detalle) | no explicito | no |
| [STUMPY](https://github.com/stumpy-dev/stumpy) | 1.14.1 | BSD-3 | streaming citado, `stumpi` sin confirmar | no | si (`mstump`) | no |
| [PyOD](https://github.com/yzhao062/pyod) | **3.6.10** | BSD-2 | no (solo SAND, experimental) | solo SAND | si | no confirmada |
| [aeon](https://github.com/aeon-toolkit/aeon) | 1.7.0 | BSD-3 | no confirmado | no | no confirmado | modulo AD "en desarrollo" |
| [DeepOD](https://github.com/xuhongzuo/DeepOD) | 0.4.1 (2023) | BSD-2 (PyPI dice otra cosa) | no | no | si (USAD, TranAD) | no |
| [TimeEval](https://github.com/TimeEval/TimeEval) | no confirmada | MIT | no | no | adaptador | no |
| [Merlion](https://github.com/salesforce/Merlion) | 2.0.4 (jun 2024) | BSD-3 | modo streaming de evaluacion | cambio de punto | si | no |

Notas: PyOD esta en la linea 3.x, no 2. **Merlion esta archivado** (solo lectura desde 2026-03-11), asi que no sirve como base. DeepOD lleva sin release en PyPI desde 2023. Ninguna libreria da atribucion por canal lista para usar. [V para lo tabulado; fechas de commit y docs de la API sin leer]

### 1.6 Mantenimiento predictivo, tendencias y RUL (solo resumenes y abstracts)
- No existe un benchmark de RUL para ESA-ADB, que es solo de anomalias. Los benchmarks de RUL habituales (C-MAPSS, PHM) son run-to-failure de otro dominio.
- Metodo sin etiquetas y con fase online: Peters et al., [arXiv 2411.12159](https://arxiv.org/abs/2411.12159), RUL no supervisado para habitat espacial con modos de fallo desconocidos (EM sobre mezcla de regresiones gaussianas). Evaluado en simulacion y C-MAPSS. [R, abstract]
- Indices de salud sin etiquetas: Bajarunas et al., [arXiv 2405.04990](https://arxiv.org/abs/2405.04990). [N, snippet]
- Revisiones recientes: [arXiv 2506.20090](https://arxiv.org/pdf/2506.20090) (prognostico por clasificacion y regresion) y [Sensors 24(11):3454](https://www.mdpi.com/1424-8220/24/11/3454) (RUL profundo). No se encontro una revision reciente de indices de salud no supervisados. [N]
- Implicacion para E4: los 66 hosts tienen perturbaciones inyectadas, no degradacion real hasta fallo. El prognostico de E4 mide cuanto antes se detecta y la extrapolacion de la deriva, **no RUL validado**. No hay datos de fallo real para validarlo en ESA-ADB.

### 1.7 Atribucion por canal posterior a 2021 (abstracts y snippets)
- GDN (Deng y Hooi, AAAI 2021, [codigo](https://github.com/d-ailin/GDN)): grafo de sensores con atencion, diagnostico por ranking de desviacion por sensor. Mantenimiento sin verificar. [N]
- ChInf ([arXiv 2408.14763](https://arxiv.org/abs/2408.14763), NeurIPS 2025): influencia por canal; sin enlace a codigo. [R, abstract]
- Gradientes integrados sobre reconstruccion en control industrial ([Applied Sciences 15(13):7479](https://mdpi.com/2076-3417/15/13/7479)) y metodos de saliencia con LSTM-AE (DFKI, AIAI 2022). [N]
- No hay comparativa directa SHAP / IG / contrafactual / causal sobre telemetria multivariante. Hay avisos en snippets de que muchas anomalias etiquetadas se explican con un solo canal y de que la puntuacion F1 con ajuste por puntos infla los resultados (arXiv 2604.17616 y otros 2026, sin abrir). [N]
- **Para nuestro caso**: la evaluacion es sencilla, porque en E4 conocemos el canal inyectado. Se puede medir top-k hit rate de cada detector contra ese canal.

### 1.8 Evidencia sobre datos de entrenamiento y reentrenamiento
- Poenaru-Olaru et al., [arXiv 2311.10421](https://arxiv.org/abs/2311.10421) (AIOps): compara reentrenamiento periodico (a ciegas) con el disparado por drift, y ventana deslizante con historico completo. Los resultados cuantitativos no se leyeron (el PDF no se pudo extraer). Un snippet dice que mas del 50 % de las series de Yahoo y NAB tienen drift. [R, abstract]
- [arXiv 2510.10320](https://arxiv.org/abs/2510.10320): en prevision de capacidad (no anomalias), el reentrenamiento por drift necesito ~50 % menos reentrenamientos que el mensual sin diferencia significativa de MASE en la mayoria de series. [N, snippet]
- [arXiv 2506.15831](https://arxiv.org/abs/2506.15831): los detectores de drift suelen asumir que las anomalias son raras o inexistentes. [N, snippet]
- ESA-ADB y su estudio posterior no dan cadencia de reentrenamiento. Solo hay una recomendacion anecdotica de Sandia (regenerar el modelo periodicamente por degradacion y estacionalidad). [N]
- **No se encontro ningun estudio que mida cuantos datos hacen falta para un detector no supervisado en produccion.** No hay cifra de la literatura que citar: debe salir del experimento de la seccion 3.

## 2. Candidatos para comparar con Timestral (propuesta, sin ejecutar)
| Familia | Candidato | Libreria | Online | Entrenamiento | Atribucion a canal |
|---|---|---|---|---|---|
| Referencia ya medida | Climatologia, Timestral 5M/28M | este repo | si | ninguno | si (por canal) |
| Estadistico/PCA | PCA/SPE con contribuciones | scikit-learn / TSB-AD | si (ventana) | 7-60 dias nominales | contribucion por canal |
| Matrix profile | STUMPY streaming | stumpy [N] | si | ninguno | por canal |
| Streaming | Half-Space Trees, xStream, LODA | River, PySAD [N] | si | incremental | limitada |
| TSFM ajeno | Chronos-Bolt, TimesFM, TiRex | FoundationForecast | no nativo | ninguno | por canal |
| Profundo ligero | CNN / OmniAnomaly / DC-VAE | TSB-AD, TimeEval [N] | reentrenar | semanas de datos | por canal (residuo) |
| Drift | ADWIN / Page-Hinkley sobre el score | River [N] | si | ninguno | n/a |

Los detalles de libreria, version y mantenimiento marcados [N] hay que verificarlos antes de elegir (PyOD 2, TimeEval, DeepOD, Merlion, River, PySAD, STUMPY).

## 3. Politica de entrenamiento y reentrenamiento (diseno, a medir)
Los modelos no zero-shot necesitan una politica justificada con datos, no con la literatura. Propuesta de experimento sobre los 66 hosts de E4, que ya calibran con 26 dias nominales:
1. **Cuantos datos**: curva de aprendizaje con 7, 14, 26 y 60 dias de entrenamiento nominal. Se elige el menor numero de dias a partir del cual la deteccion y la tasa de falsas alarmas dejan de mejorar. El maximo util lo limitan los 26 dias nominales de calibracion actuales, asi que 60 requiere hosts con mas historia.
2. **Cuando reentrenar**: comparar calendario fijo (semanal / mensual) con disparo por drift (ADWIN / Page-Hinkley sobre el score no supervisado). La metrica es la perdida de deteccion y las falsas alarmas frente al coste de CPU.
3. **Hiperparametros**: umbral por canal y margen k por detector, como ya hace `bench_change.py`; se recalibran con cada reentrenamiento. Pendiente decidir si los hiperparametros de arquitectura se fijan una vez.
4. **Contaminacion**: el reentrenamiento no supervisado puede aprender las propias anomalias. El estudio de ESA-ADB no aclara si limpia el entrenamiento. Medir el efecto es parte del experimento (la deteccion pareada de E4 ayuda).

## 4. Que falta
- Leer el paper original de ESA-ADB (el HTML dio 404; probar el PDF) y los envios recientes de TSB-AD (`leaderboard_results/`).
- Verificar fechas de ultimo commit y la API de River (`HalfSpaceTrees`, ADWIN), STUMPY (`stumpi`) y aeon.
- Leer en texto completo 2311.10421 y 2411.12159. Solo se leyeron abstracts.
- Decidir los candidatos del arnes y ejecutarlos tras terminar `score`.

## 5. Lectura provisional (hipotesis a contrastar con E4, no conclusiones)
1. En TSB-AD-M los metodos simples (PCA, CNN, LSTMAD) igualan o superan a los profundos recientes y a los foundation models; esto es coherente con lo que ya vemos en E4, donde la climatologia empata con Timestral.
2. El candidato con mejor encaje en produccion online sin supervision parece una **combinacion barata**: detector por canal con umbral adaptativo (lo que ya hacemos), PCA/SPE como vista multicanal con contribuciones por canal, y un detector de drift (ADWIN o Page-Hinkley de PySAD) sobre el score para decidir el reentrenamiento. Hay que probarlo en E4.
3. TimeCopilot aporta el arnes comun y el LLM opcional para explicar en texto, pero no un detector mejor.

## 6. Resultados medidos en E4 (2026-12-19)
Fuentes: `results/change/tables.md` (Timestral), `results/change/baselines/tables.md` (baselines y Chronos-Bolt), `results/change/mv/tables.md` (PCA multicanal). Mismo pipeline: calibracion por canal, atribucion pareada, 20 hosts de calibracion y 20 de test. Los intervalos son anchos (la FA de test se resuelve a una sola alarma) y estas cifras **no pasaron aun las comprobaciones de sanidad de `NEXT_STEPS.md`**.

**Deteccion a 7 dias con FA objetivo 1/30 d.** Solo detectores cuya FA de test queda cerca del objetivo (<= ~0,08 alarmas/canal-dia):

| Detector | Deteccion media | FA test |
|---|---|---|
| PCA, banco fijo 7 dias | 0,38 | 0,079 |
| PCA, banco fijo 26 dias | 0,33 | 0,043 |
| PCA, banco fijo 60 dias | 0,28 | 0,021 |
| LODA (PySAD) | 0,20 | 0,050 |
| Timestral 5M-5min, embeddings | 0,19 | 0,029 |
| Climatologia 1 h | 0,16 | 0,007 |
| Chronos-Bolt-small 1 h | 0,10 | 0,036 |
| Timestral 28M-1h, residuos | 0,10 | 0,079 |
| Timestral 5M-1h, residuos | 0,03 | 0,043 |

- Los detectores de residuos a 5 min (Timestral, Chronos-Bolt y climatologia) dan FA de test de 0,19 a 3,0 frente a un objetivo de 0,033, por cambios de regimen nominales en la semana de test. No son utilizables con este criterio.
- Matrix profile (m = 24 h) detecta 0,06 con FA de test 0,17. Es insensible al nivel por construccion.
- Mas datos de entrenamiento no mejoran: 60 dias detecta menos que 7 o 14. Con 14 dias la FA de test sube a 0,23, asi que 26 dias es el punto estable de los tres que cumplen la FA. **Con 20 hosts de test esto es indicativo, no una regla.**
- La deteccion de cambios de amplitud es baja en todos (<= 0,17).

**PCA multicanal (47 canales, contribuciones por canal).**
- **Como detector no funciona** con este esquema: con banco fijo la puntuacion nominal se dispara en la calibracion (mediana de z = 39, p95 = 223, maximo de millones) por la deriva nominal de los canales, y la calibracion por canal los silencia: deteccion ~0. Estandarizar antes cada canal con su referencia retrasada de 7 dias no lo arregla (deteccion 0-0,02). No se ha probado un reajuste periodico del banco.
- **Como diagnostico si aporta senal.** Con la variante estandarizada, el canal inyectado queda en el top-1 de las contribuciones en el 25 % de los escenarios inyectados (mediana de rango 8 de 47) frente a 0 % en los gemelos nulos y 2,1 % por azar. En rampas de magnitud >= 1 llega a 55-58 % y en cambios de nivel de magnitud 2 al 42 %. No localiza cambios de varianza ni de amplitud, periodo o fase.
- Esa medida promedia la ventana de 7 dias tras el cambio **sin exigir que haya saltado una alarma**. Solo ~5 escenarios fueron detectados con este detector, asi que no hay cifra fiable de atribucion en el instante de la alarma.

**Lectura.** (1) Un PCA barato y por canal supera a Timestral y a Chronos-Bolt en deteccion de cambios lentos con FA comparable. (2) Timestral no aporta ventaja de deteccion a cambio de su coste en este benchmark. (3) La atribucion por canal exige una vista multicanal: la combinacion razonable es un detector por canal para alarmar y las contribuciones del PCA multicanal para localizar tras la alarma, pendiente de medir de extremo a extremo. (4) El coste medido en estos runs no es comparable con el del portatil: la CPU se compartio con otros trabajos.

## 7. Comprobaciones de sanidad de E4 (2026-12-19)
Scripts: `scripts/e4_sanity_injection_calibration.py` y `scripts/e4_sanity_baselines.py`. "Estables" = hosts con deriva nominal <= 1 sigma (29 de los 40 sinteticos); "con deriva" = los 11 restantes (dientes de sierra, escalones cuantizados, contadores).

1. **La inyeccion es correcta.** A los 7 dias el desplazamiento medio de la media horaria es exactamente la magnitud pedida en los cambios de nivel (0,25 / 0,5 / 1 / 2 sigma en estables y en todos) y ningun escenario queda por debajo de la mitad. Las rampas llegan a 1,6 / 3,2 / 6,5 / 13 sigma al dia 7.
2. **Canales silenciados** (ningun umbral de la rejilla queda en silencio en 26 dias): 1-9 de 66 hosts por detector. Apenas altera los resultados.
3. **Falsas alarmas de test frente a calibradas.** La mayoria queda cerca del objetivo, pero `ref-1h` y `ref-5min` dan 0,27 y 0,23 en test frente a 0,03 calibradas (x8), y los residuos a 5 min y `pca` con bancos moviles aun mas. Hay que mirar siempre las dos.
4. **Deteccion de cambios grandes en hosts estables** (nivel y rampa de magnitud 2, 7 dias, FA 1/30 d):

| Detector | Nivel+rampa | Amplitud/periodo/fase (max) | Varianza (max) | FA test |
|---|---|---|---|---|
| PCA fijo 7 d | 0,79 | 0,41 | 0,45 | 0,079 |
| PCA fijo 26 d | 0,74 | 0,37 | 0,38 | 0,043 |
| PCA fijo 60 d | 0,72 | 0,31 | 0,31 | 0,021 |
| ref-1h (CUSUM sin modelo) | 0,74 | 0,09 | 0,45 | 0,271 |
| Climatologia 1 h | 0,71 | 0,06 | 0,00 | 0,007 |
| HST | 0,69 | 0,11 | 0,14 | 0,100 |
| Timestral 5M-5min, embeddings | 0,67 | 0,17 | 0,24 | 0,029 |
| LODA | 0,64 | 0,13 | 0,10 | 0,050 |
| Chronos-Bolt 1 h | 0,43 | 0,15 | 0,03 | 0,036 |
| Timestral 5M-1h, residuos | 0,22 | 0,04 | 0,03 | 0,043 |

   - En hosts estables el benchmark es sensible: los detectores simples detectan ~0,7-0,8 de los cambios grandes. **No esta roto.**
   - En los **11 hosts con deriva nominal** ningun detector pasa de ~0,09 en cambios grandes. Un 27 % de los hosts es practicamente indetectable para todos, y ese techo rebaja las medias globales. Hay que presentar los dos grupos por separado.
   - **Timestral con embeddings iguala a la climatologia y a los CUSUM sin modelo en cambios grandes** (0,67) con FA de test 0,029, y supera a Chronos-Bolt y a sus propios residuos. Su media global (0,19) quedaba lastrada por los hosts con deriva y por amplitud/varianza.
   - **Timestral con residuos** pierde: 0,22 en cambios grandes, con el 28 % de sus alarmas descartadas por la regla del gemelo nulo.
5. **Absorcion.** Con cambios de nivel de +2 sigma, el forecast rodante sigue al nivel nuevo al 100 % (mediana por host, dias 3-7) en Timestral 5M, 28M y 5M con contexto 512, y al 106 % en Chronos-Bolt. Es la causa estructural de que los residuos rodantes detecten poco un cambio persistente.

**Conclusion de las comprobaciones.** Las cifras de E4 se sostienen. La conclusion "Timestral no detecta mejor que un detector barato" se mantiene, pero conviene matizarla: con embeddings es competitivo con los baselines simples en cambios grandes de nivel y rampa, sigue sin superar al PCA, y fallan todos con amplitud, periodo, fase y varianza pequenos.

## 8. Merece la pena probar mas arquitecturas? (2026-12-19)
Dos barridos bibliograficos (tags: [read] texto leido, [snippet] solo extracto; los PDF de ESA-ADB y TSB-AD no se pudieron extraer, asi que **no hay tablas por detector** de esas fuentes) y una medicion propia con AR y Kalman.

**Medido aqui** (mismos hosts y pipeline; 29 hosts estables, cambios grandes de nivel y rampa, FA objetivo 1/30 d):

| Detector (1-h) | Nivel+rampa | Amplitud/periodo/fase | Varianza | FA test |
|---|---|---|---|---|
| AR fijo, lags 1-3 y 24, 48 (tipo SARIMAX), banco 26 d | 0,64 | 0,06 | 0,07 | 0,014 |
| AR fijo, lags 24-168 | 0,69 | 0,17 | 0,14 | 0,179 |
| Kalman nivel local + perfil horario, q/r 1e-2 / 1e-3 / 1e-4 | 0,62 / 0,62 / 0,67 | 0,19 / 0,15 / 0,11 | 0,17 / 0,14 / 0,10 | 0,157 / 0,314 / 0,200 |
| Referencias: PCA fijo 26 d / climatologia / Timestral emb. / Timestral residuo | 0,74 / 0,71 / 0,67 / 0,22 | 0,37 / 0,06 / 0,17 / 0,04 | 0,38 / 0,00 / 0,24 / 0,03 | 0,043 / 0,007 / 0,029 / 0,043 |

- Un AR con coeficientes **fijos** ajustados al pasado nominal no absorbe el cambio: el residuo a un paso conserva (1 - suma de coeficientes) x desplazamiento. Detecta lo mismo que la climatologia y los embeddings de Timestral en cambios grandes, y **triplica** a los residuos de Timestral (0,64 frente a 0,22), con FA de test 0,014.
- El Kalman con ganancia casi estacionaria sigue al nivel nuevo (misma absorcion, mas lenta cuanto menor q/r) y da FA de test de 0,16-0,31: no es utilizable tal cual.
- **Ninguno mejora los cambios sutiles** (amplitud, periodo, fase, varianza: <= 0,19 frente a 0,37-0,45 del PCA).

**Arquitecturas profundas (LSTM, CNN, TCN, autoencoders, transformers).**
- TSB-AD-M, calculado de los datos oficiales (seccion 1.2): CNN 0,313, LSTMAD 0,307, USAD 0,304 y OmniAnomaly 0,312 **empatan con PCA (0,310)**; TranAD 0,176, TimesNet 0,186 y Anomaly Transformer 0,118 quedan por debajo.
- Sobre ESA-ADB Mision 2, los modelos profundos supervisados (CNN multiescala F0,5 0,28) superan a ECOD y Elliptic Envelope (0,06-0,07) [read, con errores de copia en el paper], pero necesitan etiquetas y no son no supervisados online.
- Los rankings con F1 ajustado por puntos son poco fiables: Kim et al., AAAI 2022 (arXiv 2109.05257) y Wu y Keogh, TKDE (arXiv 2009.13807) [snippets]; Herrmann et al., CEAS Space J. 2024, encuentran que el rendimiento de detectores profundos en telemetria espacial esta sobreestimado y que metodos simples a veces ganan [snippet]. Un PCA vence a muchos modelos profundos en arXiv 2308.13068 [snippet].
- **No se encontro ningun trabajo que mida si estos modelos absorben cambios persistentes**. Que lo hagan es inferencia (son pronosticadores o reconstructores condicionados por una ventana reciente, como Timestral).
- StrAD (arXiv 2609.39215, KDD 2026) [read, parcial]: bajo deriva continua, CNN, USAD y TimesNet entrenados una vez superan a las versiones que se actualizan en streaming. El entrenamiento con datos contaminados degrada LSTM-AE y Seq2SeqPred (arXiv 2208.01841) [read].
- Coste: en 8 nucleos sin GPU, 82 canales x 13 arquitecturas tardaron de ~3 h a mas de 1 dia en total (Ferreira et al., arXiv 2403.12864) [read]. Repos: `telemanom` (ultimo push 2025-01), `TranAD` (2024-07) y DeepOD (2025-07) inactivos; Merlion archivado; TSB-AD, TimeEval y PyOD 3 activos [GitHub, read].

**Estado-espacio y deteccion de cambios.**
- Principio bien establecido, pero sin comparativas: el filtro sin salto se mantiene como referencia no absorbente y se aplica GLR o CUSUM a sus innovaciones (Willsky y Jones, IEEE TAC 1976; Gustafsson 2000; Basseville y Nikiforov 1993) [snippets]. **No se encontro ningun benchmark** de Kalman, ARIMA, BOCPD, PELT o ADWIN frente a detectores de residuos de pronosticadores en telemetria espacial.
- Librerias: statsmodels (SARIMAX, UnobservedComponents), statsforecast 2.1.1 (solo batch), dynamax 1.0.3, pykalman 0.11.2, filterpy 2.0.0, river 0.27.0 (streaming), ruptures 1.1.10 (offline), `bayesian_changepoint_detection` (BOCPD online, MIT, mantenimiento escaso). `aeon` tiene el modulo de anomalias "en desarrollo" [PyPI/GitHub, read].

**Conclusion.** No parece rentable anadir una arquitectura mas (LSTM/CNN/transformer): la evidencia disponible las situa en el nivel de PCA en el mejor caso, no hay indicio de que superen la absorcion, cuestan mas y necesitan reentrenar con datos limpios. Lo que falta no es el tipo de pronosticador, sino **sensibilidad a la forma** (amplitud, periodo, fase, varianza) y a los hosts con deriva nominal. Pruebas con mayor retorno esperado (juicio mio, no probado): (1) PCA sobre ventanas con rasgos de forma y espectro; (2) GLR o BOCPD sobre los residuos o la puntuacion PCA para estimar inicio y magnitud, util tambien para pronostico; (3) fusion de PCA con embeddings de Timestral; (4) un CNN o USAD de TSB-AD como unico representante profundo, si se quiere cerrar la pregunta.

## 9. Las cuatro pruebas propuestas (2026-12-20)
Script: `scripts/bench_change_next.py`; tablas: `results/change/baselines/next/tables.md`. Mismo pipeline y hosts; 29 estables y 11 con deriva; 20 hosts de test. Detección a 7 días en cambios de magnitud 2 (nivel y rampa), amplitud/periodo/fase y varianza al mayor magnitud, FA objetivo 1/30 d.

| Detector | Nivel+rampa (estables) | Forma | Varianza | Nivel+rampa (con deriva) | FA test |
|---|---|---|---|---|---|
| PCA fijo 26 d (referencia) | 0,74 | 0,37 | 0,38 | 0,05 | 0,043 |
| PCA fijo 7 d (referencia) | 0,79 | 0,41 | 0,45 | 0,09 | 0,079 |
| **PCA con rasgos de forma**, banco 7 / 26 / 60 d | 0,78 / 0,71 / 0,71 | 0,30 / 0,28 / 0,30 | 0,31 / 0,28 / 0,28 | 0,14 / 0,14 / 0,05 | 0,071 / 0,014 / 0,014 |
| **GLR** sobre residuo AR | 0,66 | 0,00 | 0,00 | 0,00 | 0,021 |
| **GLR** sobre puntuación PCA-forma | 0,57 | 0,17 | 0,14 | 0,00 | 0,000 |
| **BOCPD** (AR y PCA-forma) | no valido (ver abajo) | | | | |
| **CNN** (pronosticador, 5 min, entrenado una vez) | 0,62 | 0,15 | **0,62** | **0,23** | 0,036 |
| Timestral 5M 5 min embeddings (referencia) | 0,67 | 0,17 | 0,24 | 0,00 | 0,029 |

1. **PCA con rasgos de forma: no mejora.** Detecta lo mismo en nivel y rampa (0,71-0,78) y **menos** en amplitud, periodo, fase y varianza (0,28-0,31 frente a 0,37-0,45). Sí baja la FA de test de la variante de 26 d (0,014 frente a 0,043).
2. **GLR no aporta sobre CUSUM.** Con residuo AR detecta 0,66 (CUSUM: 0,64) y cero en forma y varianza.
3. **BOCPD no funcionó.** Con verosimilitud gaussiana (NIG), la estadística (logit de P(cambio en las últimas 24 h)) satura (~27,6) también con datos nominales (2-3 alarmas por canal en 26 días hasta el umbral 25), así que ningún umbral de la rejilla la calibra y todos los canales quedan silenciados. Es un fallo de este modelo concreto (datos con retención y saltos, colas pesadas), **no una conclusión sobre BOCPD en general**; haría falta una verosimilitud robusta.
4. **El CNN es la única mejora clara en dos sitios**: varianza (0,62 frente a 0,24-0,45) y hosts con deriva (0,23 frente a <= 0,14), con FA de test de 0,036. Dos advertencias: opera a 5 min y los demás a 1 h, y sus alarmas de varianza vienen del componente de dispersión del CUSUM sobre un residuo con muchas muestras; no está probado que se deba a la arquitectura y no a la resolución. En nivel y rampa pierde con PCA (0,62 frente a 0,74). Coste: ~20 min de entrenamiento e inferencia para 66 hosts con 2 hilos.
5. **Fusión (OR de dos detectores, cada uno a FA 1/100 d)**: PCA fijo 26 d con embeddings de Timestral da nivel+rampa 0,69, varianza 0,28 y media 0,27 con FA de test 0,007. El mejor detector solo a ese mismo FA (PCA fijo 26 d a 1/100 d) da 0,67, 0,21 y 0,25. **La ganancia es de ~0,02-0,07 con 20 hosts de test: indistinguible del ruido.** Las fusiones con climatología y AR no ganan nada.

**Lectura.** Con las cuatro pruebas, **ningún detector supera claramente al PCA fijo** en detección global, y el único con una ventaja distinta es el CNN a 5 min en varianza y en hosts con deriva. Si se quisiera seguir, lo más rentable sería comprobar si esa ventaja se debe a la resolución (PCA y AR a 5 min), no probar otra arquitectura.

### 9.1 Comprobación de resolución (2026-12-20)
PCA y AR a 5 min, para ver si la ventaja del CNN (varianza y hosts con deriva) es de la resolución o de la arquitectura. Mismo protocolo (hosts estables salvo la columna de deriva; FA 1/30 d).

| Detector | Nivel+rampa | Forma | Varianza | Nivel+rampa (deriva) | FA test |
|---|---|---|---|---|---|
| PCA fijo 26 d, 1 h | 0,74 | 0,37 | 0,38 | 0,05 | 0,043 |
| **PCA fijo 26 d, 5 min** | 0,71 | 0,35 | **0,59** | 0,00 | 0,050 |
| **PCA fijo 7 d, 5 min** | 0,71 | 0,33 | 0,55 | 0,00 | 0,014 |
| CNN, 5 min | 0,62 | 0,15 | 0,62 | **0,23** | 0,036 |
| AR lags 1-3 y 288, 576 (5 min) | 0,31 | 0,04 | 0,31 | 0,00 | 0,029 |
| AR lags 288-2016 (5 min) | 0,71 | 0,13 | 0,52 | 0,09 | **0,686** |
| CUSUM sobre el valor, 5 min | 0,69 | 0,67 | 0,17 | 0,09 | **0,229** |

- **La ventaja del CNN en varianza es de la resolución**: el PCA a 5 min la iguala (0,55-0,59 frente a 0,62) y conserva mejor la detección de forma (0,33-0,35 frente a 0,15). Mejor a 5 min que a 1 h tambien para el PCA (varianza 0,38 a 0,59).
- **La ventaja del CNN en hosts con deriva (0,23 frente a 0 / 0,09) no se explica por la resolucion**, pero son 22 escenarios de 11 hosts (5 detecciones): no es concluyente.
- AR a 5 min con lags cortos pierde el cambio (0,31): a esta resolucion los coeficientes suman ~1 y el modelo lo absorbe; con lags de 1 dia detecta bien pero con FA de test inutilizable (0,69).
- A 5 min el CUSUM sobre el valor detecta la forma (0,67), pero con FA de test 0,23.

**Resultado final de las pruebas propuestas:** ninguna arquitectura alternativa supera al PCA fijo; el unico indicio de ventaja (CNN en hosts con deriva) es debil.
