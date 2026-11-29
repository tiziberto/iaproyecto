# Informe de la mejora: llegar a F1 0,80

Tiziano Bertorello. Trabajo Final de Inteligencia Artificial, noviembre de 2026.
Fork [tiziberto/iaproyecto](https://github.com/tiziberto/iaproyecto), rama `mejora/f1-080`, que parte del tag `base-final` del repositorio del grupo ([Marcouzis11/iaproyecto](https://github.com/Marcouzis11/iaproyecto)).

Este informe cuenta qué se intentó para llegar a F1 0,80, qué funcionó, qué no y por qué. El registro técnico completo, con cada comando, intervalo y decisión en el orden en que se tomó, está en [`MEJORA_F1_080.md`](MEJORA_F1_080.md).

## Resumen

- **Objetivo:** F1 de 0,80 o más en la misma submuestra del test oficial de NIH que usó el modelo B: 4.390 radiografías PA, 1.756 con derrame. B tenía F1 0,744 y AUC 0,869.
- **Resultado:** no se llegó. El mejor modelo es el ensamble de B con la EfficientNet-B0 de Marcos (modelo D), con F1 0,765 (IC 95% 0,747 a 0,781) y AUC 0,874 en test. Mejora a B por 0,021 (IC 95% 0,013 a 0,030, pareado por paciente), pero queda 0,035 por debajo del objetivo.
- **Qué se probó:** seis ideas. Cuatro se entrenaron y no superaron a B en validación: resolución 384, pesos de radiografías (CheXpert y MIMIC-CXR), negativas difíciles, y placas AP con los 14 hallazgos. Una no se corrió porque dependía de otra que falló. El ensamble fue la única que superó a B en validación, por 0,004, dentro del ruido, y fue la que se llevó a test.
- **Conclusión principal:**
  - Ningún cambio subió la AUC de forma clara; la mayoría solo movió el equilibrio entre recall y especificidad.
  - Con una AUC cercana a 0,87 en test, ningún umbral llega a 0,80. Haría falta una AUC cercana a 0,92.

## Punto de partida

La devolución del MVP marcó que el objetivo de F1 0,80 no se alcanzaba. El modelo B (DenseNet121 con pesos de ImageNet, 224×224) llegaba a F1 0,800 en validación, pero en test bajaba a 0,744.

Parte de esa caída se explica por cómo están armados los conjuntos. En el test oficial hay muchos más pacientes con 10 o más estudios previos:

| Con 10 o más estudios previos | Validación | Test oficial |
|---|---|---|
| Entre las positivas | 20% | 53% |
| Entre las negativas | 9% | 25% |

Esos pacientes suelen estar internados y tener placas más complejas, y ahí se concentran los falsos positivos de B ([`MODELO_C.md`](MODELO_C.md)). Además, el modelo C ya había mostrado que con AUC cercana a 0,90 ningún umbral pasa de 0,80. La mejora se planteó entonces como una búsqueda de un modelo que separe mejor las clases, no de otro umbral.

## Cómo se trabajó

1. **Protocolo antes de entrenar.** Las reglas se escribieron y se commitearon antes de la primera variante (commit `6d27563`): qué se prueba, cómo se elige y cuándo se abre el test.
2. **Un cambio por vez.** Cada variante usa la receta de B y cambia solo lo que prueba, sobre los mismos pacientes de train, validación y test:
   - DenseNet121 con pesos de ImageNet;
   - AdamW con tasa de aprendizaje 1e-4;
   - hasta 15 épocas, con paciencia de 4;
   - semilla 42.
3. **Validación reponderada.** Para que la elección no dependa de la mezcla de pacientes de validación, `rx-reponderar` le da a cada imagen de validación un peso según su clase y su grupo de estudios previos (0, de 1 a 9, 10 o más). Así la validación se parece al test. Del test se usa solo su composición, nunca sus predicciones. Con estos pesos, B baja de 0,800 a 0,791 con su mejor umbral (0,523), más cerca del 0,744 de test. La variante y el umbral se eligen con esta validación.
4. **Comparación pareada por paciente.** Cada variante se compara con B sobre las mismas imágenes, con bootstrap por paciente (2.000 repeticiones) y el IC 95% de la diferencia.
5. **Test una sola vez.** Se abre con la variante elegida y con el umbral fijado de antemano.
6. **Se informa todo.** Las variantes que fallaron quedan con sus números, y todos los resultados están versionados: `rx-recalcular` los rehace desde las predicciones guardadas.

## Qué se probó

| # | Idea | Por qué podía servir | AUC val | F1 val reponderado | Resultado |
|---|---|---|---|---|---|
| B | Referencia | | 0,905 | 0,791 | Test 0,744 |
| 1 | Resolución 384×384 | Un derrame chico puede perderse a 224×224 | 0,905 | 0,788 | No mejora |
| 2a | Pesos de CheXpert | Una red que ya vio radiografías con derrame | 0,889 | 0,785 | No mejora |
| 2b | Pesos de MIMIC-CXR | Lo mismo, con otro hospital | 0,883 | 0,782 | No mejora |
| 3 | Negativas difíciles | Bajar los falsos positivos en pacientes con muchos estudios | 0,897 | 0,789 | No mejora |
| 4 | Ensamble de B y D | Dos redes distintas pueden equivocarse en imágenes distintas | 0,907 | 0,794 | Elegida: test 0,765 |
| 5 | Pesos de radiografías a 384 | Solo si la 2 superaba a B | | | No se corrió |
| 6 | Placas AP y 14 hallazgos | Más positivas y más información por imagen | 0,899 | 0,784 | No mejora; el test no se reabre |

### 1. Resolución 384×384

- **Qué se hizo:**
  - `rx-preparar --desde` volvió a leer las 28.797 radiografías originales de B, verificó cada una con su hash de píxeles y las llevó a 384×384, con la misma partición.
  - A esa resolución, lotes de 32 no entran en 16 GB de memoria, así que se entrenó con lotes de 8 y acumulación de gradiente de 4: cada paso del optimizador ve 32 imágenes, como en B.
- **Qué pasó:**
  - La AUC quedó igual que la de B (0,905).
  - Sin reponderar, el F1 subió 0,010, pero porque el modelo eligió otro punto de corte: 5,2 puntos menos de recall y 6,9 más de especificidad.
  - Con la mezcla del test, el F1 quedó en 0,788, contra 0,791 de B.
- **Por qué no funcionó:** la información que separa las clases parece estar ya a 224×224. No se puede descartar que el lote de 8 haya perjudicado a la normalización por lotes, que calcula sus estadísticas con 8 imágenes en lugar de 32.
- **Costo:** 17 GB de datos y casi 4 horas de entrenamiento (39 minutos por época, contra 16 de B).

### 2. Pesos preentrenados en radiografías

- **Qué se hizo:**
  - Se usaron los pesos DenseNet121 de [torchxrayvision](https://github.com/mlmed/torchxrayvision) entrenados con CheXpert y con MIMIC-CXR.
  - Quedaron afuera los pesos entrenados con NIH, porque ya vieron las imágenes de nuestro test.
  - `rx-convertir-pesos` convierte cada archivo y verifica su SHA-256. Antes de entrenar se comprobó que la conversión estaba bien: el clasificador original separa Effusion con AUC 0,799 y 0,794 sobre imágenes de train, y no 0,5, que sería lo esperable con un error.
- **Qué pasó:**
  - Las dos versiones separan peor que B: AUC 0,889 y 0,883, contra 0,905. Sin reponderar, el intervalo de la diferencia de AUC queda entero por debajo de cero.
  - En la validación reponderada, el F1 quedó en 0,785 y 0,782.
- **Por qué no funcionó:**
  - Con la receta de B (toda la red reentrenada, tasa de aprendizaje 1e-4), partir de ImageNet anduvo mejor.
  - Estos pesos probablemente necesitan su propia receta, por ejemplo una tasa menor o capas congeladas al principio. No se probó, para no cambiar dos cosas a la vez.
  - Como esta variante no superó a B, la 5 (estos pesos a 384) no se corrió.
- **Costo:** 2 horas 40 minutos (CheXpert) y 2 horas 16 minutos (MIMIC) de entrenamiento.

### 3. Negativas difíciles

- **Qué se hizo:**
  - Se mantuvieron las mismas positivas de B.
  - Las negativas de train se eligieron con la mezcla de estudios previos del test, la idea del modelo C aplicada sobre la receta completa de B.
- **Qué pasó:**
  - La especificidad subió 6,8 puntos (IC 95% +5,0 a +8,7), pero el recall bajó casi lo mismo, 6,1 puntos.
  - La AUC no mejoró (−0,008) y el F1 reponderado quedó en 0,789.
- **Por qué no funcionó:**
  - El modelo se volvió más conservador, pero no aprendió a separar mejor: cambió un error por otro.
  - Además, con los pacientes de train de B y un tope de 3 negativas por paciente solo se llegó al 11,5% de negativas con 10 o más estudios, contra el 24,8% del test. Probó la mitad de la idea.
- **Costo:** casi 5 horas de preparación, porque 37.038 imágenes originales habían quedado solo en iCloud y hubo que bajarlas, y 1 hora 17 minutos de entrenamiento.

### 4. Ensamble de B y D: lo que sí funcionó, en parte

- **Qué se hizo:**
  - El puntaje de cada imagen es el promedio de las probabilidades de B y de D, la EfficientNet-B0 que entrenó Marcos con los mismos datos y la misma receta.
  - No se ajustaron pesos: lo único que se eligió con validación fue el umbral, 0,573.
  - El comando nuevo `rx-ensamblar` trabaja sobre las predicciones guardadas, así que no necesita GPU ni los pesos de D.
- **Validación:** F1 reponderado 0,794, +0,004 sobre B (IC 95% −0,011 a +0,019). Es una diferencia dentro del ruido, pero fue la variante con mayor F1, y por la regla del protocolo se eligió para test.
- **Test, abierto una sola vez:**

  | Modelo | Umbral | F1 (IC 95%) | AUC | Recall | Especificidad |
  |---|---|---|---|---|---|
  | B | 0,414 | 0,744 (0,726 a 0,761) | 0,869 | 93,1% | 61,8% |
  | Ensamble de B y D | 0,573 | 0,765 (0,747 a 0,781) | 0,874 | 87,0% | 73,0% |

  - Los falsos positivos bajan de 1.005 a 710 y los falsos negativos suben de 122 a 229.
  - La diferencia pareada con B, +0,021 (0,013 a 0,030), queda entera por encima de cero.
- **De dónde sale la ganancia:**
  - Cerca de la mitad sale del umbral elegido con la validación reponderada: B con ese mismo criterio (umbral 0,523) llega a 0,755.
  - La otra mitad sale de combinar las dos redes: +0,009 (0,002 a 0,016).
- **Por qué no llegó a 0,80:** los puntajes de B y D tienen correlación 0,94, así que las dos redes se equivocan casi en las mismas imágenes. La AUC subió apenas, de 0,869 a 0,874.

### 6. Placas AP y los 14 hallazgos, después del test

Con el test ya abierto, se calculó solo como referencia el F1 con el mejor umbral posible de test: 0,768 para el ensamble y 0,769 para B. Ningún umbral llegaba a 0,80. Esta variante buscó subir la AUC con más datos.

- **Qué se hizo:**
  - `rx-preparar --ampliar` sumó a train las placas AP de pacientes que no están en validación ni en test. Las positivas de train pasaron de 4.108 a 7.530.
  - La red se entrenó con los 14 hallazgos de NIH (`multilabel`): una salida por hallazgo, con la pérdida de Effusion más la media de los otros 13.
  - Validación y test quedaron idénticos byte a byte a los de B.
  - La regla, escrita antes de entrenar: volver a abrir el test solo si el F1 reponderado superaba al del ensamble (0,794).
- **Qué pasó:**
  - La AUC bajó a 0,899 y el F1 reponderado quedó en 0,784.
  - Otra vez cambió recall por especificidad: 7,6 puntos menos de recall y 8,1 más de especificidad.
  - El test no se reabrió.
- **Por qué no funcionó:** validación y test son solo placas PA. Las AP suelen ser de pacientes internados, acostados y con más cables y catéteres: se casi duplicó train, pero con imágenes de una población distinta de la que se evalúa. Como cambiaron dos cosas a la vez, no se sabe cuál pesó más.
- **Costo:** 1 hora 45 minutos para bajar de iCloud 17.629 imágenes y 2 horas 31 minutos de entrenamiento.

## Lo que aprendí

1. **El límite es la separación de clases, no el umbral.** Con 40% de positivas, como en el test, un modelo binormal da estos F1 máximos según la AUC:

   | AUC | 0,87 | 0,88 | 0,89 | 0,90 | 0,91 | 0,92 |
   |---|---|---|---|---|---|---|
   | F1 máximo | 0,748 | 0,759 | 0,770 | 0,782 | 0,794 | 0,807 |

   El ensamble tiene AUC 0,874 en test. Para llegar a 0,80 haría falta cerca de 0,92, y ninguna variante superó 0,907 en validación.

2. **Casi todos los cambios mueven el punto de operación.** La resolución 384, las negativas difíciles, el ensamble y las placas AP cambiaron recall por especificidad. El F1 de validación sin reponderar puede subir sin que el modelo sea mejor. Por eso se miraron siempre la AUC y la validación reponderada.
3. **La validación reponderada anticipó bien el test.** Ordenó los modelos igual que el test y anticipó la caída, aunque siguió siendo optimista en unos 0,03:

   | Modelo | Validación reponderada | Test |
   |---|---|---|
   | B, con umbral reponderado | 0,791 | 0,755 |
   | Ensamble de B y D | 0,794 | 0,765 |

4. **Más datos no ayudaron cuando eran de otra población.** Las placas AP casi duplicaron train y la AUC bajó.
5. **Pesos del mismo dominio no ayudan solos.** Los pesos de radiografías necesitan su propia receta; con la de ImageNet anduvieron peor.
6. **El hardware condicionó lo que se pudo probar.** En una MacBook Air M4 de 16 GB, la resolución 384 obligó a lotes de 8. Con poca memoria libre, el entrenamiento usaba swap y tardaba más. iCloud desalojó imágenes por falta de espacio, y hubo que bajar 54.667 en total; los datos grandes terminaron fuera de iCloud, en `~/rx_datos/`. En total fueron unas 13 horas de entrenamiento.

## Qué quedó sin probar

- Una receta propia para los pesos de radiografías: tasa de aprendizaje menor o capas congeladas al principio.
- El ensamble con las semillas de B que entrenó Martin, que no estaban publicadas cuando se armó la variante 4.
- Separar el efecto de las placas AP y el de los 14 hallazgos, con dos entrenamientos.
- Entrenar con imágenes de otros datasets además de NIH, como CheXpert o MIMIC-CXR.

## Lo que hay que declarar

- El test oficial se abrió con B el 3 de noviembre, antes de esta mejora. Las ideas de la mejora (estudios previos, resolución) salen en parte de mirar los errores de B en ese test.
- Para verificar la reponderación se miró el test de B, que ya estaba abierto.
- D se eligió para el ensamble sabiendo que Marcos ya lo había evaluado en test (F1 0,759). Eso puede favorecer un poco al ensamble en test, aunque se haya elegido solo con validación.
- La variante 6 se decidió después de abrir el test con el ensamble, mirando el techo calculado con él. No cambió el resultado final, porque no superó la regla para reabrir el test.

## Herramientas que quedaron en el código

| Comando u opción | Para qué sirve |
|---|---|
| `rx-preparar --desde <preparación> --tamaño N --salida <carpeta>` | Rehace una preparación a otra resolución, con las mismas imágenes y la misma partición |
| `accumulation_steps` en la configuración de entrenamiento | Acumulación de gradiente, para lotes que no entran en memoria |
| `rx-reponderar --modelos <B> <variante>` | Validación con la mezcla de estudios previos del test, umbral reponderado y diferencia pareada |
| `rx-convertir-pesos --nombre chexpert --origen <archivo>` | Convierte y verifica pesos de torchxrayvision (`chexpert` o `mimic`) |
| `shortfall: fill_same_kind` en la configuración de preparación | Completa una mezcla de negativas cuando un grupo no alcanza |
| `rx-ensamblar` | Ensamble por promedio en validación y, una sola vez, en test con un umbral fijado |
| `rx-preparar --ampliar <config>` y `multilabel` en el entrenamiento | Suma otras vistas a train y entrena con todos los hallazgos |

Las pruebas automáticas pasaron de 61 a 83, y `rx-recalcular` pasó de reproducir 10 resultados a 26.

## Cómo verificar los resultados

No hace falta NIH. Con el repositorio clonado y el entorno instalado como indica el [README](../README.md#instalación):

```bash
python -m unittest discover -s tests
rx-recalcular
```

Las pruebas tienen que terminar en `OK` y `rx-recalcular` tiene que decir "26 de 26 resultados coinciden con sus report.json". Cada número de este informe sale de esas carpetas:

| Resultado | Carpeta |
|---|---|
| Variantes en validación | `models/modelo_b_384`, `modelo_b_chexpert`, `modelo_b_mimic`, `modelo_b_dificiles`, `modelo_b_ap14` |
| Ensamble en validación y en test | `models/ensamble_b_d` |
| Modelo D (copiado del trabajo de Marcos) | `models/modelo_d_efficientnet_b0` |
| Comparaciones pareadas con B | `models/comparacion_val_b_*` y `models/comparacion_test_b_ensamble` |

Para volver a entrenar cualquier variante hacen falta las imágenes de NIH (45 GB) y los comandos de [`MEJORA_F1_080.md`](MEJORA_F1_080.md).
