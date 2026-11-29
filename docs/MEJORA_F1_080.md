# Mejora: llegar a F1 0,80

Responsable: Tiziano Bertorello. Rama `mejora/f1-080` del fork [tiziberto/iaproyecto](https://github.com/tiziberto/iaproyecto), desde el tag `base-final`.

Este es el registro técnico, escrito a medida que se tomaba cada decisión. El resumen de qué se probó, qué funcionó y qué no está en el [informe de la mejora](INFORME_MEJORA_F1_080.md).

## La pregunta

El modelo B tiene F1 0,744 y AUC 0,869 en la submuestra del test oficial. Con AUC ~0,90, ningún umbral pasa de 0,80 (se vio con el modelo C): hace falta un modelo que separe mejor las clases, no otro umbral. Esta mejora prueba cambios de a uno y mide cuánto acerca cada uno. Llegar a 0,80 no está garantizado; si no se llega, el resultado es cuánto aporta cada cambio.

## Protocolo, fijado antes de entrenar

Este documento se escribió y se commiteó antes de entrenar la primera variante y antes de abrir el test con cualquier modelo nuevo.

**Validación de elección.** La validación de B tiene otra mezcla de estudios previos que el test oficial: el 20% de sus positivas tiene 10 o más estudios previos, contra el 53% en test, y lo mismo pasa con las negativas (9% contra 25%). Por eso cada variante se elige con la validación de B reponderada a la mezcla del test (`rx-reponderar`): cada imagen recibe un peso según su clase y su grupo de estudios previos (0, 1-9, 10 o más). Del test se usa solo esa composición, nunca sus predicciones. Las 1.813 imágenes de validación equivalen a 1.222 con los pesos, así que los intervalos son más anchos.

**Referencia.** El modelo B en esa validación:

| | Umbral | F1 (IC 95%) | AUC | Recall | Especificidad |
|---|---|---|---|---|---|
| Validación sin reponderar | 0,414 | 0,800 (0,773 a 0,825) | 0,905 | 85,5% | 81,2% |
| Reponderada, umbral de B | 0,414 | 0,780 (0,741 a 0,817) | 0,895 | 86,0% | 77,0% |
| Reponderada, umbral reponderado | 0,523 | 0,791 (0,752 a 0,825) | 0,895 | 82,7% | 82,3% |

**Cada variante:**
- Usa la receta de B y cambia una sola cosa, sobre las mismas imágenes y pacientes de train, validación y test.
- La época se elige como en B, por AUC de validación sin reponderar, para que la diferencia con B venga solo del cambio probado.
- El umbral es el de máximo F1 en la validación reponderada.
- Se compara con B en la validación reponderada, con la diferencia pareada por paciente y su IC 95% (`rx-reponderar --modelos models/modelo_b_densenet121_v1 models/<variante>`), y también con `rx-comparar` en la validación sin reponderar.
- Se informan todas las variantes probadas, no solo la mejor.

**Test, una sola vez.** Cuando terminen las variantes, se elige la de mayor F1 en la validación reponderada, se fija su umbral reponderado en `modelo.pt` y se evalúa en test una sola vez con `rx-evaluar`. El objetivo es F1 ≥ 0,80 en la misma submuestra del test oficial que B (4.390 imágenes), para compararlo con el 0,744.

**Lo que hay que declarar.** El test oficial se abrió con B el 3/11, y las ideas de esta mejora (estudios previos, resolución) salen en parte de mirar los errores de B ahí. Además, para verificar la reponderación se miró el test de B, que ya estaba abierto: la validación reponderada anticipa parte de la caída (F1 0,780 contra 0,744 en test), y con el umbral reponderado el F1 de B en test sería 0,755. Ningún modelo nuevo se evaluó en test.

## Variantes

| # | Cambio | Estado |
|---|---|---|
| 1 | Resolución 384×384 en lugar de 224×224 | Hecha: no mejora (F1 reponderado 0,788 contra 0,791 de B) |
| 2 | Pesos preentrenados en radiografías: CheXpert (2a) y MIMIC-CXR (2b); nunca NIH | Hecha: no mejora (F1 reponderado 0,785 y 0,782 contra 0,791 de B) |
| 3 | Negativas difíciles como en C, con todas las positivas de B | Hecha: no mejora (F1 reponderado 0,789 contra 0,791 de B) |
| 4 | Ensamble con las semillas de Martin o la red de Marcos | Hecha con la red de Marcos (modelo D): F1 reponderado 0,794 contra 0,791 de B, dentro del ruido. Elegida para test: F1 0,765 contra 0,744 de B |
| 5 | Pesos de radiografías + 384, solo si la variante 2 supera a B | No corresponde: la variante 2 no supera a B |
| 6 | Placas AP y los 14 hallazgos de NIH, decidida después de abrir el test | Hecha: no mejora (F1 reponderado 0,784 contra 0,791 de B y 0,794 del ensamble). El test no se vuelve a abrir |

### 1. Resolución 384×384

Un ángulo costofrénico borrado es un detalle chico, que a 224×224 puede perderse.

- **Datos:** `rx-preparar --desde data/processed/nih_effusion_pa_modelo_b_v1 --tamaño 384` vuelve a leer las 28.797 radiografías originales de B, verifica cada una con su hash de píxeles y las lleva a 384×384. Los CSV, las etiquetas y la partición son idénticos a los de B; la media y el desvío se recalculan con train. Los arrays pesan unos 17 GB y quedan fuera de git y de iCloud, en `~/rx_datos/`, con un enlace en `data/processed/nih_effusion_pa_modelo_b_384`.
- **Entrenamiento:** `configs/modelo_b_384.json`. DenseNet121 a 384 con lotes de 32 no entra en una MacBook Air M4 de 16 GB, así que se usan lotes de 8 con acumulación de gradiente de 4: cada paso del optimizador ve 32 imágenes, como en B. Lo único que cambia además de la resolución es que la normalización por lotes (BatchNorm) calcula sus estadísticas con 8 imágenes en lugar de 32.
- **Costo:** unos 39 minutos por época en la MacBook Air, contra 16 de B. Entrenó 6 épocas (casi 4 horas): la mejor fue la 2 y las 4 siguientes no mejoraron. Para evaluar a 384 se usa `rx-evaluar --lote 16`, porque los lotes de 64 que usa por defecto no entran en 16 GB a esta resolución.

**Resultado en validación:**

| Modelo | Mejor época | AUC | F1 (umbral de val) | Umbral reponderado | F1 reponderado (IC 95%) | AUC reponderada |
|---|---|---|---|---|---|---|
| B, 224×224 | 1 | 0,905 | 0,800 (0,414) | 0,523 | 0,791 (0,752 a 0,825) | 0,895 |
| 384×384 | 2 | 0,905 | 0,810 (0,421) | 0,421 | 0,788 (0,748 a 0,826) | 0,892 |

Diferencia pareada por paciente, 384 menos B:
- **Validación reponderada** (`rx-reponderar`): F1 −0,002 (IC 95% −0,024 a +0,020) y AUC −0,003.
- **Validación sin reponderar** (`rx-comparar`, en `models/comparacion_val_b_384`):
  - F1 +0,010 (−0,006 a +0,026) y AUC −0,000 (−0,009 a +0,008).
  - El modelo a 384 cambia recall por especificidad: 5,2 puntos menos de recall y 6,9 más de especificidad.

**Conclusión:** a 384×384 el modelo no separa mejor las clases, porque la AUC es la misma que con B. El +0,010 de F1 sin reponderar sale de otro punto de corte entre recall y especificidad, y desaparece con la mezcla de estudios previos del test. Más resolución, sola, no acerca a 0,80, así que esta variante no se elige para test.

### 2. Pesos preentrenados en radiografías

B parte de pesos de ImageNet, entrenados con fotos. Una red que ya vio cientos de miles de radiografías de tórax, con derrame entre sus etiquetas, podría separar mejor las clases.

- **Pesos:** DenseNet121 del proyecto [torchxrayvision](https://github.com/mlmed/torchxrayvision) (release v1), en dos versiones: CheXpert (2a) y MIMIC-CXR (2b). Quedan afuera los entrenados con NIH, con RSNA (que usa imágenes de NIH) y el combinado que incluye NIH, porque las imágenes de test de este proyecto podrían estar entre las que vieron esos pesos. El SHA-256 de cada archivo original está en `src/rx_torax/training/xray_weights.py`.
- **Conversión:** `rx-convertir-pesos --nombre chexpert --origen <archivo bajado>` lee el archivo original sin ejecutar nada fuera de las clases de PyTorch y de torchxrayvision, verifica su SHA-256 y guarda los pesos en `data/pesos/`. Los pesos originales esperan un canal y la red del proyecto recibe tres iguales, así que el primer filtro se reparte entre los tres: la red da lo mismo que la original, con una diferencia relativa de 2e-7 en las dos versiones.
- **Entrada:** se escala como en torchxrayvision, de [0, 1] a [−1024, 1024], en lugar de usar la media y el desvío de train. Es parte del mismo cambio: son los valores con los que se entrenaron esos pesos.
- **Chequeo sin entrenar:** el clasificador original de torchxrayvision, sobre 1.500 imágenes de train de B, separa Effusion con AUC 0,799 (CheXpert) y 0,794 (MIMIC). Con la escala o la conversión mal hechas daría cerca de 0,5. El chequeo usa imágenes de train, no de validación.
- **Entrenamiento:** la receta de B a 224×224 (`configs/modelo_b_chexpert.json` y `configs/modelo_b_mimic.json`), con una capa final nueva, como en B, y toda la red reentrenada.
- **Regla, fijada antes de entrenar:** entre 2a y 2b se queda la de mayor F1 en la validación reponderada. Si supera a B, se entrena además a 384×384 (variante 5), para ver si la resolución ayuda cuando la red parte de pesos de radiografías. Elegir entre dos fuentes de pesos con la misma validación agrega un poco de optimismo al ganador, y por eso se informan las dos.
- **Registro:** esta sección, con la regla, se escribió antes de entrenar, pero se commiteó junto con los resultados, porque el commit esperaba aprobación.
- **Costo:** entre 13 y 20 minutos por época en la MacBook Air, según la memoria libre (con otras aplicaciones abiertas la Mac usaba swap y tardaba más). CheXpert entrenó 7 épocas (2 horas 40 minutos) y MIMIC 10 (2 horas 16 minutos). Durante la primera época de CheXpert la Mac se suspendió unas 11 horas con la tapa cerrada y el entrenamiento siguió solo al despertarla: el resultado no cambia, solo el tiempo.

**Resultado en validación:**

| Modelo | Mejor época | AUC | F1 (umbral de val) | Umbral reponderado | F1 reponderado (IC 95%) | AUC reponderada |
|---|---|---|---|---|---|---|
| B, ImageNet | 1 | 0,905 | 0,800 (0,414) | 0,523 | 0,791 (0,752 a 0,825) | 0,895 |
| 2a, CheXpert | 3 | 0,889 | 0,784 (0,420) | 0,420 | 0,785 (0,745 a 0,818) | 0,887 |
| 2b, MIMIC-CXR | 6 | 0,883 | 0,785 (0,425) | 0,531 | 0,782 (0,742 a 0,818) | 0,877 |

Diferencia pareada por paciente contra B:
- **Validación reponderada** (`rx-reponderar`):
  - CheXpert: F1 −0,006 (IC 95% −0,027 a +0,014) y AUC −0,008.
  - MIMIC: F1 −0,009 (−0,031 a +0,012) y AUC −0,017.
- **Validación sin reponderar** (`rx-comparar`, en `models/comparacion_val_b_chexpert` y `models/comparacion_val_b_mimic`):
  - CheXpert: F1 −0,016 (−0,033 a +0,001) y AUC −0,016 (−0,026 a −0,006).
  - MIMIC: F1 −0,015 (−0,033 a +0,002) y AUC −0,022 (−0,033 a −0,012).

**Conclusión:** con la receta de B, partir de pesos de radiografías separa peor que partir de ImageNet. La AUC baja con las dos fuentes, y sin reponderar el intervalo queda entero por debajo de cero. Las dos llegan más tarde a su mejor época (3 y 6, contra 1 de B) y aun así quedan por debajo. Por la regla, la mejor de las dos es CheXpert, que no supera a B, así que no se entrena la variante 5 y ninguna de las dos se elige para test. No se probó otra receta para estos pesos (otra tasa de aprendizaje o capas congeladas), porque eso sería cambiar más de una cosa a la vez.

### 3. Negativas difíciles

En el test oficial, los falsos positivos de B se concentran en pacientes con muchos estudios previos ([`MODELO_C.md`](MODELO_C.md)). C eligió las negativas de train con la mezcla de estudios previos del test y bajó los falsos positivos, pero entrenó con menos datos que B (2.901 positivas contra 4.108). Esta variante aplica la misma idea sobre la receta completa de B.

- **Datos:** `rx-preparar --config configs/nih_modelo_b_dificiles.json`. Es la configuración de B con una mezcla de estudios previos para las negativas de train, la misma tabla que usó C. La partición por paciente, la validación, el test y las 4.108 positivas de train son los de B. Lo único que cambia es qué negativas de train se eligen. Siguen siendo 18.486 (B repite cada positiva 3 veces), con 65% sin hallazgos y un máximo de 3 por paciente.
- **Verificación:** antes de entrenar se comprueba que `X_val`, `X_test`, `y_val` e `y_test` tengan el mismo SHA-256 que los de B (`configs/nih_effusion_pa_modelo_b_v1.sha256`) y que las positivas de train sean las mismas imágenes.
- **La mezcla del test no entra en el train de B.** Para tener el 24,8% de negativas con 10 o más estudios previos harían falta 4.591. Los pacientes de train de B tienen 3.917 en total, y 2.125 con el tope de 3 por paciente. Por eso la mezcla se aplica con `shortfall: fill_same_kind`: un grupo que no alcanza aporta todas las que tiene, y las que faltan pasan a los otros grupos del mismo tipo (sin hallazgos u otros hallazgos), en proporción a su parte de la mezcla. Sacar el tope o bajar la cantidad de negativas serían otros cambios, y sin tope tampoco alcanzaría.

| Negativas de train, por estudios previos | B | Variante 3 | Test oficial |
|---|---|---|---|
| 0 | 50,6% | 40,0% | 34,3% |
| 1 a 9 | 43,8% | 48,5% | 40,9% |
| 10 o más | 5,6% | 11,5% | 24,8% |

- **Lo que se prueba:** el doble de negativas difíciles que B, pero la mitad de las que tiene el test. Si no mejora, no descarta que la mezcla completa sí ayude. Como cada paciente con muchos estudios aporta hasta 3 negativas, train tiene menos pacientes distintos que B (13.135 contra 13.914). Es consecuencia del mismo cambio.
- **Entrenamiento:** `configs/modelo_b_dificiles.json`, la receta de B. La media y el desvío de la entrada se recalculan con el train nuevo, como en cualquier preparación.
- **Regla:** la de todas las variantes. Del test oficial se usa solo su composición por estudios previos, igual que en la reponderación, nunca sus predicciones.
- **Registro:** esta sección, hasta acá, se escribió antes de preparar los datos y de entrenar. Lo que sigue se agregó con los resultados.
- **Verificación hecha:** la comprobación automática del script de la corrida falló por una ruta relativa mal escrita a la lista de B, no por una diferencia en los datos, y frenó antes de entrenar. Se repitió a mano con la ruta correcta:
  - `X_val`, `X_test`, `y_val` e `y_test` son idénticos byte a byte a los de B.
  - Los CSV de validación y test tienen las mismas filas y los mismos valores que los de B; solo agregan la columna `follow_up`.
  - Las 4.108 positivas de train son las mismas imágenes.
  - De las 18.486 negativas de train, 8.306 ya estaban en B y 10.180 son nuevas. Las de 10 o más estudios previos son 2.125, como se calculó antes.
  - La lista de la preparación nueva está en `configs/nih_effusion_pa_modelo_b_dificiles.sha256`.
- **Costo:** la preparación llevó casi 5 horas, porque 37.038 de las imágenes originales habían quedado solo en iCloud por falta de espacio en disco y hubo que bajarlas. Con las imágenes en disco, preparar lleva unos minutos. El entrenamiento hizo 6 épocas de unos 13 minutos cada una (1 hora 17 minutos). La mejor fue la 2.

**Resultado en validación:**

| Modelo | Mejor época | AUC | F1 (umbral de val) | Umbral reponderado | F1 reponderado (IC 95%) | AUC reponderada |
|---|---|---|---|---|---|---|
| B | 1 | 0,905 | 0,800 (0,414) | 0,523 | 0,791 (0,752 a 0,825) | 0,895 |
| Negativas difíciles | 2 | 0,897 | 0,804 (0,406) | 0,406 | 0,789 (0,748 a 0,825) | 0,887 |

Diferencia pareada por paciente, variante 3 menos B:
- **Validación reponderada** (`rx-reponderar`): F1 −0,001 (IC 95% −0,023 a +0,019) y AUC −0,008.
- **Validación sin reponderar** (`rx-comparar`, en `models/comparacion_val_b_dificiles`):
  - F1 +0,004 (−0,012 a +0,021) y AUC −0,008 (−0,016 a +0,000).
  - Cambia recall por especificidad: 6,1 puntos menos de recall (−8,4 a −3,9) y 6,8 más de especificidad (+5,0 a +8,7).

**Conclusión:** con más negativas difíciles el modelo hace lo que se buscaba en los falsos positivos: la especificidad sube 6,8 puntos y el intervalo queda entero por encima de cero. Pero pierde casi lo mismo en recall, y la AUC no mejora (−0,008). Con la mezcla de estudios previos del test, el F1 queda igual que el de B (0,789 contra 0,791). La variante no supera a B y no se elige para test. Como solo llega a la mitad de las negativas difíciles que tiene el test, no descarta que la mezcla completa ayude, pero con los pacientes de train de B esa mezcla no se puede armar.

### 4. Ensamble de B y D

B y D usan las mismas imágenes y la misma receta, pero D es otra red: EfficientNet-B0, entrenada por Marcos García Mombello en su mejora ([`MarcouzisORG/iaproyecto-mejora`](https://github.com/MarcouzisORG/iaproyecto-mejora), rama `mejora`). Si las dos redes se equivocan en imágenes distintas, promediarlas puede separar mejor las clases que cada una sola. Las semillas de Martin, la otra opción de la tabla, no estaban publicadas.

- **Modelos:** B (`models/modelo_b_densenet121_v1`) y D (`models/modelo_d_efficientnet_b0`). De D se copiaron, sin cambios, el reporte de entrenamiento, el historial y la evaluación de validación del commit `d266125` de esa rama. Sus predicciones de validación tienen SHA-256 `e70d818391a9b700833491185b271476a2c882d7a211d672d74322c16bc2f86d`. Sus pesos y su test no se bajaron.
- **Verificación:** `rx-recalcular` rehace la evaluación de validación de D desde sus predicciones y llega a su reporte (F1 0,794, AUC 0,897, umbral 0,529). Las 1.813 imágenes, sus etiquetas y sus pacientes son los de B, en el mismo orden.
- **Combinación:** el puntaje de cada imagen es la media de las dos probabilidades, con el mismo peso para cada red. No se ajustan pesos ni se entrena un modelo encima: lo único que se elige con validación es el umbral, como en todas las variantes.
- **Herramienta:** `rx-ensamblar --modelos models/modelo_b_densenet121_v1 models/modelo_d_efficientnet_b0 --salida models/ensamble_b_d`. Lee las predicciones de validación que ya guardó `rx-evaluar`, así que no vuelve a predecir, no necesita GPU y sirve para redes de arquitecturas distintas. Deja la evaluación de validación con el mismo formato que `rx-evaluar`, así que `rx-reponderar`, `rx-comparar` y `rx-recalcular` la leen como a cualquier modelo.
- **Regla:** la de todas las variantes. El ensamble se compara con B en la validación reponderada, con su umbral de máximo F1 reponderado.
- **Lo que hay que declarar:**
  - Marcos ya evaluó D en test: F1 0,759 contra 0,744 de B. D se eligió para el ensamble sabiendo ese resultado, y eso puede favorecer al ensamble en test aunque se elija solo con validación.
  - Marcos eligió D entre D y E con esta misma validación, así que el F1 de D en validación es un poco optimista.
  - Antes de escribir esta sección se midió la correlación entre los puntajes de B y D en validación: 0,94. Es alta, así que la ganancia del ensamble puede ser chica.
- **Costo:** no hay entrenamiento. El ensamble se calcula en segundos a partir de las predicciones guardadas.
- **Registro:** esta sección se escribió antes de calcular cualquier métrica del ensamble.

**Resultado en validación:**

| Modelo | AUC | F1 (umbral de val) | Umbral reponderado | F1 reponderado (IC 95%) | AUC reponderada |
|---|---|---|---|---|---|
| B, DenseNet121 | 0,905 | 0,800 (0,414) | 0,523 | 0,791 (0,752 a 0,825) | 0,895 |
| D, EfficientNet-B0 | 0,897 | 0,794 (0,529) | 0,532 | 0,786 (0,745 a 0,822) | 0,886 |
| Ensamble de B y D | 0,907 | 0,804 (0,509) | 0,573 | 0,794 (0,756 a 0,830) | 0,897 |

Diferencia pareada por paciente, ensamble menos B:
- **Validación reponderada** (`rx-reponderar`): F1 +0,004 (IC 95% −0,011 a +0,019) y AUC +0,002.
- **Validación sin reponderar** (`rx-comparar`, en `models/comparacion_val_b_ensamble`):
  - F1 +0,004 (−0,010 a +0,019) y AUC +0,002 (−0,002 a +0,006).
  - Cambia recall por especificidad: 5,5 puntos menos de recall (−7,4 a −3,8) y 6,3 más de especificidad (+4,8 a +7,8).
  - El ensamble y B clasifican distinto 116 de las 1.813 imágenes: el ensamble acierta 72 de ellas y B, 44.

**Conclusión:** el ensamble es la única variante con F1 reponderado por encima del de B, pero por 0,004, y el intervalo de la diferencia incluye el cero. La AUC apenas sube (+0,002): las dos redes se equivocan casi en las mismas imágenes, como anticipaba la correlación de 0,94. D sola queda por debajo de B en validación (0,786 contra 0,791 reponderado), así que el ensamble no hereda la ventaja que D mostró en test.

## Test, una sola vez

- **Variante elegida:** el ensamble de B y D, que tiene el mayor F1 en la validación reponderada (0,794). Se elige por la regla del protocolo, aunque su diferencia con B está dentro del ruido.
- **Umbral:** 0,573, el de máximo F1 en la validación reponderada (`models/ensamble_b_d/evaluacion_val/reponderada.json`). Queda fijado antes de abrir el test.
- **Herramienta:** el ensamble no tiene `modelo.pt`, así que en lugar de `rx-evaluar` se usa `rx-ensamblar --salida models/ensamble_b_d --conjunto test --umbral reponderado`. Lee las predicciones de test que ya guardaron B y D, promedia sus probabilidades y aplica el umbral fijo. No predice nada nuevo y se niega a correr dos veces.
- **Predicciones de test de D:** se copiaron sin cambios del mismo commit `d266125`, con SHA-256 `3eac173fbcbdb0523dbae36b27c8e4dea7ebc2b0c8c4cdd6f32dbad8442dffcc`. `rx-recalcular` rehace su reporte (F1 0,759, AUC 0,868, umbral 0,529), y las 4.390 imágenes, sus etiquetas y sus pacientes son los de B, en el mismo orden.
- **Objetivo y referencias:** F1 ≥ 0,80. En esta misma submuestra, B tiene F1 0,744 con su umbral de validación (0,414) y 0,755 con su umbral reponderado (0,523); D tiene 0,759.
- **Comparación:** además del resultado del ensamble, se informa la diferencia pareada por paciente con B en test (`rx-comparar --conjunto test`), cada uno con el umbral que fijó en validación.
- **Lo que hay que declarar:**
  - B y D ya se habían evaluado en test, así que el ensamble combina predicciones de test que ya existían. Lo nuevo es solo la combinación y el umbral.
  - Para verificar las predicciones de D se recalcularon sus métricas de test, que Marcos ya había publicado.
  - Con la caída de B entre la validación reponderada y el test (0,791 contra 0,755), llegar a 0,80 es poco probable.
- **Registro:** esta sección se escribió antes de calcular cualquier métrica del ensamble en test.

**Resultado en test** (`models/ensamble_b_d/evaluacion_test`, 4.390 imágenes y 1.756 positivas):

| Modelo | Umbral | F1 (IC 95%) | AUC (IC 95%) | Recall | Especificidad | Precisión |
|---|---|---|---|---|---|---|
| B, umbral de validación | 0,414 | 0,744 (0,726 a 0,761) | 0,869 (0,858 a 0,880) | 93,1% | 61,8% | 61,9% |
| B, umbral reponderado | 0,523 | 0,755 | 0,869 | 90,4% | 67,4% | 64,9% |
| D, umbral de validación | 0,529 | 0,759 (0,742 a 0,777) | 0,868 (0,857 a 0,879) | 86,1% | 72,9% | 67,9% |
| Ensamble, umbral reponderado | 0,573 | 0,765 (0,747 a 0,781) | 0,874 (0,863 a 0,885) | 87,0% | 73,0% | 68,3% |

Diferencia pareada por paciente, ensamble menos B:
- **Con el umbral de validación de B** (`rx-comparar --conjunto test`, en `models/comparacion_test_b_ensamble`):
  - F1 +0,021 (0,013 a 0,030) y AUC +0,005 (0,002 a 0,008).
  - 6,1 puntos menos de recall (−7,4 a −4,9) y 11,2 más de especificidad (+10,0 a +12,6): los falsos positivos bajan de 1.005 a 710 y los falsos negativos suben de 122 a 229.
  - Clasifican distinto 404 de las 4.390 imágenes: el ensamble acierta 296 de ellas y B, 108.
- **Con el umbral reponderado de B (0,523):** F1 +0,009 (0,002 a 0,016). Se calculó con la misma función de `rx-comparar`, sobre las predicciones guardadas; no tiene carpeta propia.

**Conclusión:** el ensamble mejora a B en test, con F1 0,765 contra 0,744 y un intervalo de la diferencia que queda entero por encima de cero, pero no llega a 0,80. Le faltan 0,035, y el extremo superior de su intervalo (0,781) también queda por debajo. De los +0,021, cerca de la mitad sale del umbral reponderado (B con ese umbral llega a 0,755) y la otra mitad de combinar las dos redes (+0,009). La AUC sube apenas, de 0,869 a 0,874, como anticipaba la pregunta del principio: con AUC cerca de 0,87 ningún umbral llega a 0,80. La validación reponderada anticipó bien el orden de la caída: 0,794 en validación y 0,765 en test para el ensamble, contra 0,791 y 0,755 para B. D sola, con su umbral de validación, queda en 0,759, cerca del ensamble; D se eligió sabiendo ese resultado, así que la ventaja del ensamble sobre B en test puede estar un poco favorecida.

## Variante 6, después del test: placas AP y los 14 hallazgos

El ensamble quedó en F1 0,765 en test, con AUC 0,874. Para ver cuánto podía dar el umbral se calculó, con el test ya abierto y solo como techo, el F1 con el mejor umbral posible de test: 0,768 para el ensamble y 0,769 para B. Ningún umbral llega a 0,80. Con 40% de positivas, un modelo binormal necesita una AUC cercana a 0,92 para F1 0,80. Esta variante busca subir la AUC con más positivas y con más información por imagen.

- **Datos:** `rx-preparar --ampliar configs/nih_modelo_b_ap14.json`. Parte de la preparación de B:
  - Val y test se copian sin cambios, y train conserva sus 22.594 imágenes PA en el mismo orden.
  - Se suman placas AP de train_val oficial cuyos pacientes no están en val ni en test de B: las 3.422 positivas y 15.399 negativas (10.009 sin hallazgos y 5.390 con otros hallazgos).
  - Quedan afuera las 14.500 AP del test oficial y 2.499 de pacientes de val o test de B. Entran 2.906 pacientes que B no tenía en train.
  - Las negativas siguen la regla de B: 40% de positivas por época con cada positiva 3 veces, y 65% de negativas sin hallazgos.
- **Tope por paciente:** B usa hasta 3 negativas por paciente. Las AP se concentran en pacientes internados con muchos estudios, y con ese tope, contando las negativas que cada paciente ya tiene en train, no alcanzan. Se usa el tope mínimo con el que se cumple el resto de la regla: 7, contando PA y AP juntas. Se prefirió cambiar el tope y no la mezcla de clases, que mueve el umbral.
- **Los 14 hallazgos:** cada imagen de train lleva sus hallazgos de NIH (`y_train_hallazgos.npy`). La red tiene una salida por hallazgo. La pérdida es la BCE de Effusion más la BCE media de los otros 13, que en conjunto pesan lo mismo que Effusion. La época, el umbral y todas las métricas usan solo la salida de Effusion.
- **Entrenamiento:** `rx-entrenar --config configs/modelo_b_ap14.json`, con la receta de B y `multilabel`. Train pasa de 22.594 a 41.415 imágenes y de 30.810 a 56.475 muestras por época.
- **Verificación antes de entrenar:** val y test tienen el mismo SHA-256 que los de B, las primeras 22.594 filas de train son las de B, y ningún paciente nuevo está en val o test.
- **Cambia dos cosas a la vez:** las placas AP y los 14 hallazgos. Es a propósito, porque después del test el objetivo es acercarse a 0,80 y no medir cada cambio. Si mejora, no se sabe cuál de los dos aporta.
- **Regla para volver a abrir el test:** la variante se compara con B y con el ensamble en la validación reponderada. Solo si su F1 reponderado supera al del ensamble (0,794), se evalúa en test una vez, con su umbral reponderado. Sería la segunda mirada al test de esta mejora y se informaría así. Si no lo supera, el resultado final sigue siendo el del ensamble. No se arman ensambles nuevos con esta variante.
- **Lo que hay que declarar:** la variante se decidió después de abrir el test, mirando el techo de F1 que se calculó con él.
- **Costo:** bajar de iCloud unas 17.600 imágenes AP y entrenar alrededor de 3 horas (B tardó 1,3 horas con 30.810 muestras por época).
- **Registro:** esta sección se escribió antes de exportar los datos nuevos y de entrenar.

**Lo que pasó al exportar:**
- 5 de las 18.821 imágenes elegidas repetían los píxeles de otra placa nueva y se descartaron al leerlas (`exclusiones_ampliacion.csv`, motivo `duplicate_image`). Entraron 3.422 positivas y 15.394 negativas.
- Train quedó en 41.410 imágenes y 56.470 muestras por época, 5 menos que lo registrado arriba, con 2.905 pacientes nuevos en lugar de 2.906.
- La verificación dio lo esperado:
  - Val, test y `exclusiones.csv` tienen el mismo SHA-256 que los de B.
  - Las primeras 22.594 filas de train (imágenes, etiquetas y CSV) son las de B.
  - La columna Effusion de `y_train_hallazgos.npy` coincide con `y_train.npy`.
  - Ningún paciente de train está en val o test, y no hay imágenes repetidas en train.
- La lista de la preparación nueva está en `configs/nih_effusion_modelo_b_ap14.sha256`.
- **Costo real:**
  - Bajar de iCloud las 17.629 imágenes AP que no estaban en disco llevó 1 hora 45 minutos, y exportar, 5 minutos.
  - El entrenamiento hizo 6 épocas de unos 25 minutos (2 horas 31 minutos). La mejor fue la 2.

**Resultado en validación:**

| Modelo | Mejor época | AUC | F1 (umbral de val) | Umbral reponderado | F1 reponderado (IC 95%) | AUC reponderada |
|---|---|---|---|---|---|---|
| B | 1 | 0,905 | 0,800 (0,414) | 0,523 | 0,791 (0,752 a 0,825) | 0,895 |
| Ensamble de B y D | no aplica | 0,907 | 0,804 (0,509) | 0,573 | 0,794 (0,756 a 0,830) | 0,897 |
| AP y 14 hallazgos | 2 | 0,899 | 0,803 (0,527) | 0,515 | 0,784 (0,743 a 0,819) | 0,883 |

Diferencia pareada por paciente, variante 6 menos B:
- **Validación reponderada** (`rx-reponderar`): F1 −0,007 (IC 95% −0,029 a +0,015) y AUC −0,012.
- **Validación sin reponderar** (`rx-comparar`, en `models/comparacion_val_b_ap14`):
  - F1 +0,003 (−0,015 a +0,021) y AUC −0,006 (−0,015 a +0,003).
  - Cambia recall por especificidad: 7,6 puntos menos de recall (−10,0 a −5,4) y 8,1 más de especificidad (+6,2 a +9,9).

**Conclusión:**
- Sumar las placas AP y los 14 hallazgos no sube la AUC, que era lo que se buscaba. Baja de 0,905 a 0,899 sin reponderar, y de 0,895 a 0,883 con la mezcla del test.
- El F1 reponderado queda en 0,784, por debajo de B (0,791) y del ensamble (0,794). Por la regla registrada, el test no se vuelve a abrir, y el resultado final de la mejora sigue siendo el del ensamble: F1 0,765 en test.
- Como el modelo nuevo cambia recall por especificidad, igual que la variante 3 y el ensamble, mueve el punto de operación sin separar mejor las clases.
- Como cambian dos cosas a la vez, no se sabe cuál pesa más.
- Una explicación posible: val y test son solo placas PA, y las AP suelen venir de pacientes internados, acostados y con más dispositivos. Las AP casi duplican train, pero con imágenes de una población distinta de la que se evalúa.
