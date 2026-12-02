# Informe de la mejora: detectar tres hallazgos

Tiziano Bertorello. Trabajo Final de Inteligencia Artificial, diciembre de 2026.
Fork [tiziberto/iaproyecto](https://github.com/tiziberto/iaproyecto), rama `mejora/tres-hallazgos`, integrada en `main`. Parte de la rama de la primera mejora, `mejora/f1-080`, que a su vez parte del tag `base-final` del repositorio del grupo ([Marcouzis11/iaproyecto](https://github.com/Marcouzis11/iaproyecto)).

Este informe cuenta la segunda mejora: qué se hizo, qué resultados dio y qué límites tiene. El registro técnico, con el protocolo escrito antes de entrenar y cada comando, está en [`MEJORA_TRES_HALLAZGOS.md`](MEJORA_TRES_HALLAZGOS.md).

## Resumen

- **Qué cambió:** el sistema del grupo detectaba un solo hallazgo, derrame pleural. Ahora detecta tres: derrame pleural, cardiomegalia y neumotórax, con un modelo por hallazgo. `rx-predecir --hallazgos` y la página de `rx-probar` muestran los tres para cada radiografía.
- **Objetivo, fijado antes de entrenar:** en test, AUC de 0,85 o más y F1 de 0,70 o más para cada hallazgo nuevo.
- **Resultado:** los dos hallazgos nuevos cumplen el objetivo, con el test de cada modelo abierto una sola vez.

  | Hallazgo | AUC en test (IC 95%) | F1 en test (IC 95%) | Objetivo |
  |---|---|---|---|
  | Cardiomegalia | 0,928 (0,911 a 0,945) | 0,831 (0,795 a 0,862) | Cumple con margen |
  | Neumotórax | 0,856 (0,834 a 0,877) | 0,726 (0,695 a 0,754) | Cumple justo |

- **Lo principal:**
  - Cardiomegalia tiene el F1 de test más alto del proyecto, con la misma red y la misma receta que el modelo B, y casi no cae de validación a test.
  - Neumotórax cumple, pero en test marca de más: detecta el 91,8% de los casos con una especificidad de 59,3%. El análisis por grupos muestra que falla en los pacientes con muchos estudios previos, igual que el modelo de derrame pleural.
  - Con la proporción real de casos, ninguno de los tres modelos sirve para diagnosticar; como mucho, para decidir qué placas mirar primero.

## Por qué esta mejora

La primera mejora buscaba llegar a F1 0,80 en derrame pleural y no lo logró: después de seis variantes, el mejor modelo quedó en F1 0,765 en test ([informe](INFORME_MEJORA_F1_080.md)). La conclusión fue que el límite estaba en cuánto separa el modelo las dos clases, y que subirlo pedía algo más que cambiar la receta. El docente sugirió entonces buscar otra mejora o enfocarse en otra parte del proyecto.

En lugar de seguir con el mismo hallazgo, esta mejora amplía lo que hace el sistema. Una radiografía puede tener más de un hallazgo, y un sistema que solo mira el derrame no avisa de nada más. Se eligieron dos hallazgos que se ven en una placa PA:

- **Cardiomegalia** (corazón agrandado). Se mide justamente en la vista PA, con el índice cardiotorácico, y suele aparecer junto con el derrame en la insuficiencia cardíaca.
- **Neumotórax** (aire entre el pulmón y la pared del tórax). Es una urgencia, y fue el primer hallazgo que analizó el grupo al principio del proyecto ([`SPLITS_NIH_PNEUMOTHORAX.md`](SPLITS_NIH_PNEUMOTHORAX.md)).

Placas PA de NIH ChestX-ray14 con cada hallazgo:

| Hallazgo | En train_val | En test oficial |
|---|---|---|
| Derrame pleural (Effusion) | 4.833 | 1.756 |
| Neumotórax (Pneumothorax) | 1.856 | 1.551 |
| Cardiomegalia (Cardiomegaly) | 1.136 | 427 |

Se descartaron Infiltration, Nodule y Atelectasis porque, aunque tienen más positivas, son más difíciles de separar, y Edema y Hernia porque tienen menos de 200 placas PA en train_val.

## Cómo se trabajó

1. **Protocolo antes de preparar y entrenar.** El objetivo, la receta, la forma de elegir y la regla para abrir el test se escribieron antes de tocar los datos ([registro](MEJORA_TRES_HALLAZGOS.md#protocolo-fijado-antes-de-preparar-y-entrenar)).
2. **Datos preparados como los de B, cambiando solo el hallazgo** (`configs/nih_cardiomegalia.json` y `configs/nih_neumotorax.json`):
   - solo placas PA;
   - test sale de la lista oficial de NIH, y validación sale de train_val, separada por paciente;
   - 40% de positivas en cada conjunto, 65% de las negativas sin hallazgos y como máximo 3 negativas por paciente;
   - antes de separar, la preparación lee las 67.310 placas PA y descarta las repetidas por el hash de sus píxeles. Las exclusiones fueron las mismas que en B: 44.810 placas que no son PA, 3 duplicadas y 9 duplicadas entre pacientes.

   | Hallazgo | Train | Validación | Test |
   |---|---|---|---|
   | Cardiomegalia | 5.313 imágenes (966 positivas) | 425 (170 positivas, 363 pacientes) | 1.067 (427 positivas, 669 pacientes) |
   | Neumotórax | 8.673 imágenes (1.577 positivas) | 695 (278 positivas, 494 pacientes) | 3.877 (1.551 positivas, 1.481 pacientes) |

3. **La receta de B, sin cambios** (`configs/modelo_cardiomegalia.json` y `configs/modelo_neumotorax.json`): DenseNet121 con pesos de ImageNet, 224×224, AdamW con tasa 1e-4, hasta 15 épocas con paciencia 4, lotes de 32, aumento de datos, cada positiva 3 veces por época y semilla 42. No se ajustó nada para los hallazgos nuevos, así la comparación con B es directa y no hay decisiones que dependan del test.
4. **Elección en validación.** La época, por AUC de validación; el umbral, el de máximo F1 en validación.
5. **Test una sola vez por modelo**, con el umbral de validación. Ninguno de los dos se había abierto antes.
6. **Métricas con intervalo.** AUC, F1, recall, especificidad y precisión, con IC 95% por bootstrap por paciente (2.000 repeticiones).
7. **Todo versionado.** Los pesos, las predicciones y los reportes de los dos modelos están en el repositorio, y `rx-recalcular` rehace cada número desde las predicciones guardadas.

## Entrenamiento

| Época | AUC de validación, cardiomegalia | AUC de validación, neumotórax |
|---|---|---|
| 1 | **0,930** | **0,871** |
| 2 | 0,928 | 0,852 |
| 3 | 0,919 | 0,835 |
| 4 | 0,916 | 0,857 |
| 5 | 0,913 | 0,848 |

- En los dos modelos la mejor época fue la primera, como en B. Desde la segunda, la pérdida de train sigue bajando y la de validación sube: la receta sobreajusta rápido. La paciencia de 4 cortó el entrenamiento en la época 5.
- En una MacBook Air M4 de 16 GB, cardiomegalia tardó 27 minutos (de 5 a 6 por época) y neumotórax 43 (de 7 a 10 por época).

## Resultados

### Cardiomegalia

Umbral elegido en validación: 0,512.

| Conjunto | AUC (IC 95%) | F1 (IC 95%) | Recall | Especificidad | Precisión |
|---|---|---|---|---|---|
| Validación | 0,930 (0,903 a 0,955) | 0,841 (0,800 a 0,879) | 88,8% | 85,1% | 79,9% |
| Test, una sola vez | 0,928 (0,911 a 0,945) | 0,831 (0,795 a 0,862) | 86,2% | 85,8% | 80,2% |

![Curva ROC, matriz de confusión y puntajes del modelo de cardiomegalia en test](img/test_modelo_cardiomegalia.png)

- En test hay 368 verdaderos positivos, 59 falsos negativos, 91 falsos positivos y 549 verdaderos negativos.
- Los dos intervalos quedan enteros por encima del objetivo (0,85 y 0,70).
- Casi no cae de validación a test: 0,002 de AUC y 0,011 de F1. Derrame pleural, con la misma receta, había caído 0,036 y 0,056.
- Queda en el orden de lo que informó CheXNet para cardiomegalia (AUC 0,925; Rajpurkar y otros, 2017), aunque esa cifra no es comparable: usa placas AP y PA, la proporción real de casos y otra partición.

### Neumotórax

Umbral elegido en validación: 0,233.

| Conjunto | AUC (IC 95%) | F1 (IC 95%) | Recall | Especificidad | Precisión |
|---|---|---|---|---|---|
| Validación | 0,871 (0,835 a 0,903) | 0,769 (0,712 a 0,814) | 79,5% | 81,8% | 74,4% |
| Test, una sola vez | 0,856 (0,834 a 0,877) | 0,726 (0,695 a 0,754) | 91,8% | 59,3% | 60,1% |

![Curva ROC, matriz de confusión y puntajes del modelo de neumotórax en test](img/test_modelo_neumotorax.png)

- En test hay 1.424 verdaderos positivos, 127 falsos negativos, 947 falsos positivos y 1.379 verdaderos negativos.
- Cumple el objetivo en el valor puntual, pero los dos intervalos incluyen valores por debajo de 0,85 y de 0,70.
- En validación el modelo estaba equilibrado (recall 79,5%, especificidad 81,8%). En test, con el mismo umbral, marca de más: 4 de cada 10 placas sin neumotórax salen marcadas como positivas.
- Solo como referencia, y sin usarlo para elegir nada: con umbral 0,5, el F1 de test habría sido 0,745 (recall 81,0%, especificidad 75,6%). El umbral de validación no fue el mejor para test, pero cambiarlo ahora sería elegir mirando el test.

### Los tres hallazgos juntos

| Hallazgo | Modelo | Umbral | AUC en test (IC 95%) | F1 en test (IC 95%) |
|---|---|---|---|---|
| Derrame pleural | B, del grupo | 0,414 | 0,869 (0,858 a 0,880) | 0,744 (0,726 a 0,761) |
| Cardiomegalia | `modelo_cardiomegalia` | 0,512 | 0,928 (0,911 a 0,945) | 0,831 (0,795 a 0,862) |
| Neumotórax | `modelo_neumotorax` | 0,233 | 0,856 (0,834 a 0,877) | 0,726 (0,695 a 0,754) |

- Un clasificador sin IA que marca todas las placas como positivas tiene, con 40% de positivas, F1 0,57 y AUC 0,5. Los tres modelos lo superan con intervalos que quedan lejos de esos valores.
- Para derrame pleural se mantiene B, el modelo final del MVP. El ensamble de la primera mejora da algo más (F1 0,765), pero necesita la red de Marcos, cuyos pesos no están en este repositorio.

## Por qué neumotórax marca de más en test

Derrame pleural ya había mostrado este patrón, y la explicación fue la mezcla de pacientes: el test oficial de NIH tiene muchos más pacientes con 10 o más estudios previos que validación. Esos pacientes suelen estar internados, con cables, catéteres y tubos, y ahí se concentran los falsos positivos. Los reportes de test (`subgroups` en cada `report.json`) muestran si pasa lo mismo con los hallazgos nuevos:

| Con 10 o más estudios previos | Derrame pleural | Cardiomegalia | Neumotórax |
|---|---|---|---|
| Positivas en validación | 19,6% | 8,2% | 25,5% |
| Positivas en test | 53,1% | 41,7% | 64,9% |
| Negativas en validación | 9,0% | 9,0% | 7,9% |
| Negativas en test | 24,8% | 36,6% | 26,4% |
| AUC en test dentro de ese grupo | 0,779 | 0,927 | 0,757 |
| Especificidad en test dentro de ese grupo | 35,0% | 86,8% | 34,3% |

- En los tres hallazgos, el test tiene muchos más pacientes con muchos estudios que validación, así que validación anticipa mal lo que pasa en test.
- Cardiomegalia resiste ese cambio: en ese grupo mantiene AUC 0,927 y especificidad 86,8%. Una explicación posible es que el tamaño del corazón no se confunde con cables ni tubos.
- Neumotórax no lo resiste: en ese grupo la AUC baja a 0,757 y solo el 34,3% de las negativas sale bien. Es el mismo comportamiento que tuvo derrame pleural.
- En test, solo 13 de las 1.551 placas con neumotórax son el primer estudio del paciente. Casi todas son controles de pacientes ya en seguimiento, y muchos de ellos probablemente tienen un tubo de drenaje. Esto es compatible con que el modelo use el tubo como pista, como describieron Oakden-Rayner y otros (2020) para NIH, pero no se pudo medir: NIH no indica qué placas tienen tubo.

## Con la proporción real de casos

Por pedido del docente, train, validación y test tienen 40% de positivas. En NIH la proporción real es mucho menor, y la precisión y el F1 dependen de ella. Con el mismo recall y la misma especificidad de test, quedarían así:

| Hallazgo | En todas las PA de NIH | Precisión | F1 | En el test oficial PA | Precisión | F1 |
|---|---|---|---|---|---|---|
| Derrame pleural | 9,8% | 20,9% | 0,34 | 15,8% | 31,4% | 0,47 |
| Cardiomegalia | 2,3% | 12,6% | 0,22 | 3,8% | 19,5% | 0,32 |
| Neumotórax | 5,1% | 10,7% | 0,19 | 14,0% | 26,8% | 0,42 |

- Con la proporción de todo NIH, 1 de cada 8 alarmas de cardiomegalia sería real, y 1 de cada 9 de neumotórax.
- Igual que con B, estos modelos sirven como mucho para ordenar qué placas mirar primero, no para diagnosticar. Para usarlos con la proporción real, habría que volver a elegir el umbral en una validación reponderada a esa proporción.
- Los `report.json` traen este cálculo con las proporciones de derrame pleural (9,8% y 15,8%), para comparar con B. Esta tabla usa la proporción de cada hallazgo y la misma fórmula (`at_prevalence` en `src/rx_torax/evaluation/metrics.py`).

## El sistema con tres hallazgos

`rx-predecir --hallazgos` y `rx-probar` usan los tres modelos: B para derrame pleural, `models/modelo_cardiomegalia` y `models/modelo_neumotorax`. Cada uno usa el umbral que eligió en validación.

```text
$ rx-predecir --hallazgos examples/radiografias/00022899_024.png
3 modelos · umbrales elegidos en validación: Effusion 0.414 · Cardiomegaly 0.512 · Pneumothorax 0.233
00022899_024.png  Effusion 0.940 sí · Cardiomegaly 0.223 no · Pneumothorax 0.963 sí
```

- `--json` devuelve los tres hallazgos con su puntaje, su decisión y el umbral de cada modelo, y `--salida` guarda un CSV con dos columnas por hallazgo.
- `--modelo`, que se puede repetir, elige otros modelos. Si dos modelos detectan el mismo hallazgo, el comando lo rechaza.
- En `rx-probar`, cada tarjeta muestra los tres hallazgos con su puntaje, su decisión y la marca de su umbral. El selector de hallazgo, o un toque sobre el hallazgo en la tarjeta, elige qué mapa de calor se ve y qué umbral mueve la barra.

Sobre las cuatro radiografías de ejemplo del repositorio:

| Imagen | Etiquetas de NIH | Derrame pleural | Cardiomegalia | Neumotórax |
|---|---|---|---|---|
| `00000643_006.png` | Pneumothorax | 0,575 sí (error) | 0,014 no | 0,394 sí |
| `00004526_023.png` | Cardiomegaly, Effusion | 0,345 no (error) | 0,930 sí | 0,124 no |
| `00022899_024.png` | Consolidation, Effusion, Mass | 0,940 sí | 0,223 no | 0,963 sí (error) |
| `00030344_002.png` | No Finding | 0,186 no | 0,115 no | 0,408 sí (error) |

Cardiomegalia acierta las cuatro y neumotórax marca de más en dos, como en test. Estas imágenes se eligieron en el MVP con una por cada celda de la matriz de confusión de B, así que no miden la exactitud de los modelos nuevos.

## Cambios en el código

| Archivo | Cambio |
|---|---|
| `src/rx_torax/inference/predict.py` | `--hallazgos` usa los tres modelos y `--modelo` se puede repetir; la salida en texto, JSON y CSV trae un resultado por hallazgo |
| `src/rx_torax/inference/app.py` | La clase `Hallazgos` junta varios modelos en el servidor de `rx-probar` y rechaza dos modelos del mismo hallazgo |
| `src/rx_torax/inference/pagina.html` | Tarjetas con los tres hallazgos, selector de hallazgo para el mapa de calor y un umbral por hallazgo |
| `configs/nih_cardiomegalia.json`, `configs/nih_neumotorax.json` | Preparación igual a la de B, con otro hallazgo, y sus listas SHA-256 |
| `configs/modelo_cardiomegalia.json`, `configs/modelo_neumotorax.json` | Receta de B |
| `models/modelo_cardiomegalia`, `models/modelo_neumotorax` | Pesos (28 MB cada uno), historial, predicciones y reportes de validación y test |
| `tests/` | Pruebas de varios hallazgos en `rx-predecir` y `rx-probar`, de los puntajes de los ejemplos y de los resultados de test |
| `.github/workflows/tests.yml` | Un paso que corre `rx-predecir --hallazgos` sobre las radiografías de ejemplo |

Las pruebas automáticas pasaron de 83 a 89, y `rx-recalcular` pasó de reproducir 26 resultados a 30.

## Lo que aprendí

1. **La receta de B sirve para otros hallazgos sin tocarla.** Con la misma red, los mismos datos de NIH y el mismo protocolo, cardiomegalia superó a derrame pleural. Lo que limita el resultado depende más del hallazgo que de la receta.
2. **La mezcla de pacientes del test pesa tanto como el modelo.** Los tres modelos se eligieron con validaciones que tienen pocos pacientes con muchos estudios. El que no depende de eso, cardiomegalia, llegó igual a test; los otros dos cayeron. Confirma lo que se vio en la primera mejora: el umbral de validación es el punto débil cuando el test tiene otra mezcla.
3. **La receta sobreajusta rápido.** En B y en los dos modelos nuevos la mejor época fue la primera. Puede haber margen con una tasa de aprendizaje menor o más aumento de datos, pero no se probó, para no cambiar la receta.
4. **Fijar el objetivo antes permite informar sin acomodar.** Neumotórax cumple justo, con intervalos que bajan del objetivo, y así se informa. El umbral 0,5 habría dado más F1 en test, pero cambiarlo después de mirar el test invalidaría el resultado.
5. **El costo estuvo en los datos, no en el entrenamiento.** Bajar de iCloud unas 15.500 placas llevó unas 3 horas, porque el disco estaba casi lleno y macOS volvía a desalojar archivos, y preparar los dos conjuntos llevó 2 horas 21 minutos. Entrenar los dos modelos llevó 70 minutos.

## Lo que hay que declarar

- **El registro se commiteó junto con los resultados.** El protocolo y el objetivo se escribieron antes de preparar los datos y de entrenar, pero entraron a git en el mismo commit que los resultados, porque el commit esperaba aprobación. Git no prueba ese orden.
- **Se eligieron hallazgos que se sabe que se separan bien.** CheXNet informó AUC 0,925 en cardiomegalia y 0,889 en neumotórax, y se descartaron hallazgos más difíciles. El objetivo (AUC 0,85 y F1 0,70) se fijó sabiendo eso: es modesto, pensado para un sistema útil y no para competir con el estado del arte.
- **El efecto del tubo de drenaje no se midió.** Ver la sección sobre neumotórax.
- **Las validaciones son chicas.** Tienen 425 y 695 imágenes, contra 1.813 de B, así que la época y el umbral elegidos son más inciertos.
- **Las etiquetas de NIH tienen errores.** Salen de procesar los informes con lenguaje natural, no de una lectura de radiólogos. Los números de este informe miden el acuerdo con esas etiquetas.
- **Derrame pleural sigue siendo del grupo.** En el sistema de tres hallazgos, derrame pleural usa B, el modelo del grupo. Lo nuevo de esta mejora son los modelos de cardiomegalia y neumotórax y la integración.

## Qué quedaría por hacer

- Para neumotórax, elegir el umbral con la validación reponderada de la primera mejora (`rx-reponderar`), que imita la mezcla de pacientes del test. Medirlo en test sería una segunda mirada, y habría que declararlo.
- Medir el efecto del tubo de drenaje: marcar a mano qué placas positivas de test tienen tubo y comparar la AUC con y sin tubo.
- Probar una sola red con tres salidas en lugar de tres redes, que usaría un tercio del cómputo por radiografía.
- Elegir umbrales para la proporción real de cada hallazgo, si el sistema se usara para ordenar placas.

## Cómo verificar los resultados

No hace falta NIH. Con el repositorio clonado y el entorno instalado como indica el [README](../README.md#instalación):

```bash
python -m unittest discover -s tests
rx-recalcular
rx-predecir --hallazgos examples/radiografias/*.png
```

Las 89 pruebas tienen que terminar en `OK`, `rx-recalcular` tiene que decir "30 de 30 resultados coinciden con sus report.json" y `rx-predecir` tiene que dar los puntajes de la tabla de ejemplos. Cada número de este informe sale de estas carpetas:

| Resultado | Carpeta |
|---|---|
| Cardiomegalia: historial, validación y test | `models/modelo_cardiomegalia` |
| Neumotórax: historial, validación y test | `models/modelo_neumotorax` |
| Derrame pleural (B) | `models/modelo_b_densenet121_v1` |

Para volver a preparar y entrenar hacen falta las imágenes de NIH (45 GB) y los comandos del [registro](MEJORA_TRES_HALLAZGOS.md#cómo-usarlo-y-reproducirlo).

## Referencias

- Rajpurkar, P. y otros (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*. arXiv:1711.05225.
- Oakden-Rayner, L., Dunnmon, J., Carneiro, G. y Ré, C. (2020). *Hidden Stratification Causes Clinically Meaningful Failures in Machine Learning for Medical Imaging*. ACM Conference on Health, Inference, and Learning.
- Wang, X. y otros (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. CVPR.
