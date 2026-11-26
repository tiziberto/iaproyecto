# Mejora: llegar a F1 0,80

Responsable: Tiziano Bertorello. Rama `mejora/f1-080` del fork [tiziberto/iaproyecto](https://github.com/tiziberto/iaproyecto), desde el tag `base-final`.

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
| 2 | Pesos preentrenados en radiografías (CheXpert o MIMIC; nunca NIH) | Pendiente |
| 3 | Negativas difíciles como en C, con todas las positivas de B | Pendiente |
| 4 | Ensamble con las semillas de Martin o la red de Marcos | Pendiente |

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
