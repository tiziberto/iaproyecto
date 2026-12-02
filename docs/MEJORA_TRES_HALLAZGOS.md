# Mejora: detectar tres hallazgos

Responsable: Tiziano Bertorello. Rama `mejora/tres-hallazgos` del fork [tiziberto/iaproyecto](https://github.com/tiziberto/iaproyecto), que parte de `mejora/f1-080`.

Este es el registro técnico, escrito a medida que se tomaba cada decisión. El resumen de qué se hizo, qué resultados dio y qué límites tiene está en el [informe de la mejora](INFORME_MEJORA_TRES_HALLAZGOS.md).

## Por qué esta mejora

La primera mejora buscaba llegar a F1 0,80 en derrame pleural (Effusion) y no lo logró: el mejor modelo, el ensamble de B y D, quedó en F1 0,765 en test ([informe](INFORME_MEJORA_F1_080.md)). El docente pidió buscar otra mejora o enfocarse en otra parte del proyecto.

Esta mejora amplía lo que hace el sistema: hoy detecta un solo hallazgo y pasa a detectar tres. A Effusion se suman dos hallazgos que también se ven en una placa PA:
- **Cardiomegalia** (corazón agrandado), que se mide justamente en la vista PA y suele aparecer junto con el derrame en la insuficiencia cardíaca;
- **Neumotórax** (aire entre el pulmón y la pared del tórax), que es una urgencia y fue el primer hallazgo que había elegido el grupo.

Placas PA de NIH por hallazgo, según `Data_Entry_2017_v2020.csv` y las listas oficiales:

| Hallazgo | En train_val | En test oficial |
|---|---|---|
| Effusion | 4.833 | 1.756 |
| Pneumothorax | 1.856 | 1.551 |
| Cardiomegaly | 1.136 | 427 |

Se descartaron Infiltration, Nodule y Atelectasis porque, aunque tienen más positivas, son más difíciles de separar, y Edema y Hernia porque tienen menos de 200 placas PA en train_val.

## Protocolo, fijado antes de preparar y entrenar

- **Un modelo binario por hallazgo**, con la receta de B sin cambios: DenseNet121 con pesos de ImageNet, 224×224, AdamW con tasa 1e-4, hasta 15 épocas con paciencia 4, lotes de 32, aumento de datos, cada positiva 3 veces por época y semilla 42 (`configs/modelo_cardiomegalia.json` y `configs/modelo_neumotorax.json`).
- **Datos preparados como los de B**, cambiando solo el hallazgo (`configs/nih_cardiomegalia.json` y `configs/nih_neumotorax.json`):
  - solo placas PA;
  - test sale de la lista oficial de NIH, y validación sale de train_val, separada por paciente;
  - 40% de positivas en cada conjunto, 65% de las negativas sin hallazgos y como máximo 3 negativas por paciente.
- **Tamaños esperados**, calculados con la selección antes de leer los píxeles (pueden cambiar en pocas imágenes si aparecen duplicados exactos):

  | Hallazgo | Train | Validación | Test |
  |---|---|---|---|
  | Cardiomegalia | 5.313 (966 positivas) | 425 (170 positivas) | 1.067 (427 positivas) |
  | Neumotórax | 8.679 (1.578 positivas) | 695 (278 positivas) | 3.877 (1.551 positivas) |

- **Elección en validación:** la época por AUC de validación y el umbral por máximo F1 en validación, como en B.
- **Test una sola vez por modelo**, con `rx-evaluar --conjunto test` y el umbral de validación. El test de estos dos hallazgos no se abrió nunca, así que su resultado no está sesgado por decisiones tomadas mirándolo.
- **Métricas:** AUC, F1, recall, especificidad y precisión, con IC 95% por bootstrap por paciente (2.000 repeticiones).
- **Objetivo, para cada hallazgo en test:** AUC de 0,85 o más y F1 de 0,70 o más.
- **Línea de base sin IA:** un clasificador que marca todas las placas como positivas tiene, con 40% de positivas, F1 0,571 y AUC 0,5.
- **Referencia, no comparable:** CheXNet (Rajpurkar et al., 2017) informó AUC 0,925 en cardiomegalia y 0,889 en neumotórax sobre NIH, pero con placas AP y PA y otra partición.

## Lo que hay que declarar

- **Neumotórax y tubos de drenaje.** En NIH, muchas placas con neumotórax son controles de pacientes que ya tienen un tubo de drenaje. Un modelo puede aprender a reconocer el tubo en lugar del neumotórax. El test de neumotórax tiene muchas placas por paciente (3.877 placas de unos 1.467 pacientes), así que este efecto puede inflar el resultado. Se revisa con el mapa de calor de `rx-probar`.
- **Validaciones chicas.** Validación tiene 425 imágenes en cardiomegalia y 695 en neumotórax, menos que las 1.813 de B, así que la época y el umbral elegidos son más inciertos.
- **La mezcla del test.** En Effusion, el test oficial tenía más pacientes con muchos estudios previos que validación, y el F1 bajó de 0,800 a 0,744. Se espera una caída parecida entre validación y test en estos hallazgos.

## Integración: un sistema que detecta tres hallazgos

- `rx-predecir` y `rx-probar` informan, para cada radiografía, el puntaje y la decisión de cada hallazgo, cada uno con el umbral que eligió su modelo en validación.
- Effusion sigue usando el modelo B, el modelo final del MVP.
- Los pesos de los dos modelos nuevos se versionan como los de A, B, control y C, para que la predicción funcione apenas se clona el repositorio.

## Registro

Todo lo anterior se escribió antes de preparar los datos y de entrenar. Se commiteó junto con los resultados, porque el commit esperaba aprobación; lo que sigue se agregó con los resultados.

## Datos preparados

- **Comandos:** `rx-preparar --config configs/nih_cardiomegalia.json` y `rx-preparar --config configs/nih_neumotorax.json`, con la salida en `~/rx_datos/` y un enlace en `data/processed/`. Las listas SHA-256 están en `configs/nih_cardiomegalia_pa_v1.sha256` y `configs/nih_neumotorax_pa_v1.sha256`.
- **Exclusiones iguales a las de B:** 44.810 placas por no ser PA, 3 duplicadas y 9 duplicadas entre pacientes. Ninguna quedó afuera por ilegible.
- **Imágenes en iCloud:** antes de preparar hubo que bajar de iCloud unas 15.500 de las 67.310 placas PA, porque el disco estaba casi lleno. La preparación verifica cada imagen con su hash de píxeles, y que las exclusiones coincidan con las de B confirma que ninguna lectura falló.
- **Tamaños:**

  | Hallazgo | Train | Validación | Test |
  |---|---|---|---|
  | Cardiomegalia | 5.313 (966 positivas, 4.451 pacientes) | 425 (170 positivas) | 1.067 (427 positivas) |
  | Neumotórax | 8.673 (1.577 positivas, 6.174 pacientes) | 695 (278 positivas) | 3.877 (1.551 positivas) |

  Cardiomegalia quedó igual a lo calculado antes de leer los píxeles. Neumotórax tiene 6 imágenes menos en train (una de ellas positiva), por duplicados exactos que solo se ven al leer los píxeles.

## Cardiomegalia

- **Entrenamiento:** 5 épocas de unos 5 minutos (27 minutos). La mejor fue la 1, con AUC de validación 0,930; las 4 siguientes no mejoraron.
- **Umbral:** 0,512, el de máximo F1 en validación.

| Cardiomegalia | AUC (IC 95%) | F1 (IC 95%) | Recall | Especificidad | Precisión |
|---|---|---|---|---|---|
| Validación | 0,930 | 0,841 | 88,8% | 85,1% | 79,9% |
| Test, una sola vez | 0,928 (0,911 a 0,945) | 0,831 (0,795 a 0,862) | 86,2% | 85,8% | 80,2% |

En test hay 368 verdaderos positivos, 59 falsos negativos, 91 falsos positivos y 549 verdaderos negativos.

**Conclusión:** cumple el objetivo con margen. El intervalo de la AUC queda entero por encima de 0,85 y el del F1, por encima de 0,70. Casi no cae de validación a test (AUC 0,930 contra 0,928), a diferencia de Effusion. Queda en el orden de lo que informó CheXNet (0,925), aunque esa cifra no es comparable.

## Neumotórax

- **Entrenamiento:** 5 épocas de 7 a 10 minutos (43 minutos). La mejor fue la 1, con AUC de validación 0,871; las 4 siguientes no mejoraron.
- **Umbral:** 0,233, el de máximo F1 en validación.

| Neumotórax | AUC (IC 95%) | F1 (IC 95%) | Recall | Especificidad | Precisión |
|---|---|---|---|---|---|
| Validación | 0,871 | 0,769 | 79,5% | 81,8% | 74,4% |
| Test, una sola vez | 0,856 (0,834 a 0,877) | 0,726 (0,695 a 0,754) | 91,8% | 59,3% | 60,1% |

En test hay 1.424 verdaderos positivos, 127 falsos negativos, 947 falsos positivos y 1.379 verdaderos negativos.

**Conclusión:**
- Cumple el objetivo en el valor puntual (AUC 0,856 y F1 0,726), pero justo: los dos intervalos incluyen valores por debajo de 0,85 y de 0,70.
- Separa peor que cardiomegalia y cae de validación a test (AUC de 0,871 a 0,856).
- Con el umbral de validación, en test marca de más: recall 91,8% y especificidad 59,3%. Es el mismo patrón que tuvo B con Effusion. Una explicación posible es que el umbral se eligió con una validación chica (695 imágenes) y con otra mezcla de pacientes que el test.
- No se midió si el modelo se apoya en los tubos de drenaje. En las radiografías de ejemplo, marca neumotórax en una placa sin hallazgos y en otra con consolidación y masa.

## El sistema con tres hallazgos

`rx-predecir --hallazgos` y `rx-probar` usan los tres modelos finales: B para derrame pleural, `models/modelo_cardiomegalia` y `models/modelo_neumotorax`. Cada uno usa el umbral que eligió en validación.

| Hallazgo | Modelo | Umbral | AUC en test (IC 95%) | F1 en test (IC 95%) |
|---|---|---|---|---|
| Derrame pleural (Effusion) | B | 0,414 | 0,869 (0,858 a 0,880) | 0,744 (0,726 a 0,761) |
| Cardiomegalia | `modelo_cardiomegalia` | 0,512 | 0,928 (0,911 a 0,945) | 0,831 (0,795 a 0,862) |
| Neumotórax | `modelo_neumotorax` | 0,233 | 0,856 (0,834 a 0,877) | 0,726 (0,695 a 0,754) |

Para derrame pleural se mantiene B, el modelo final del MVP. El ensamble de B y D da algo más en test (F1 0,765), pero necesita la red de Marcos, cuyos pesos no están en este repositorio.

**Sobre las cuatro radiografías de ejemplo** (`rx-predecir --hallazgos examples/radiografias/*.png`):

| Imagen | Etiquetas de NIH | Derrame pleural | Cardiomegalia | Neumotórax |
|---|---|---|---|---|
| `00000643_006.png` | Pneumothorax | 0,575 sí (error) | 0,014 no | 0,394 sí |
| `00004526_023.png` | Cardiomegaly, Effusion | 0,345 no (error) | 0,930 sí | 0,124 no |
| `00022899_024.png` | Consolidation, Effusion, Mass | 0,940 sí | 0,223 no | 0,963 sí (error) |
| `00030344_002.png` | No Finding | 0,186 no | 0,115 no | 0,408 sí (error) |

- Cardiomegalia acierta las cuatro.
- Neumotórax acierta dos y marca de más en las otras dos, como en test.
- Las imágenes se eligieron en el MVP con una por cada celda de la matriz de confusión de B, así que no representan la exactitud de los modelos nuevos.

**`rx-probar`:**
- Cada tarjeta muestra los tres hallazgos, cada uno con su puntaje, su decisión y la marca de su umbral.
- El selector de hallazgo, o un toque sobre el hallazgo en la tarjeta, elige qué mapa de calor se ve y qué umbral mueve la barra.
- `--modelo`, que se puede repetir, elige otros modelos.

## Conclusión

- El sistema pasó de detectar un hallazgo a detectar tres, con el mismo protocolo que B y con el test de cada hallazgo nuevo abierto una sola vez.
- Los dos hallazgos nuevos cumplen el objetivo registrado:
  - cardiomegalia, con margen y con F1 por encima de 0,80;
  - neumotórax, justo y con más falsos positivos de lo deseable.
- Como en Effusion, el umbral elegido en validación es el punto débil cuando el test tiene otra mezcla de pacientes. Lo que se aprendió en la mejora de F1 (la validación reponderada) es lo primero que habría que aplicar a neumotórax.

**Costo:**
- Bajar de iCloud unas 15.500 placas PA llevó unas 3 horas, porque el disco estaba casi lleno y macOS volvía a desalojar archivos.
- Preparar los datos llevó 1 hora 42 minutos (cardiomegalia, mientras bajaban las imágenes) y 39 minutos (neumotórax).
- Entrenar llevó 27 y 43 minutos.

**Verificación:** 89 pruebas automáticas, y `rx-recalcular` reproduce 30 resultados: los 26 anteriores más validación y test de cada modelo nuevo.

## Cómo usarlo y reproducirlo

```bash
rx-predecir --hallazgos examples/radiografias/*.png
rx-probar
```

Para volver a preparar, entrenar y evaluar (hacen falta las imágenes de NIH en `data/raw/nih/`):

```bash
rx-preparar --config configs/nih_cardiomegalia.json
rx-verificar-datos data/processed/nih_cardiomegalia_pa_v1
rx-entrenar --config configs/modelo_cardiomegalia.json --salida models/otro_nombre
rx-evaluar --modelo models/otro_nombre --conjunto val
```

Para neumotórax, lo mismo con `nih_neumotorax` y `modelo_neumotorax`.
