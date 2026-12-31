# evals-bakeoff — Un arnés de evaluación que dice *cuán seguros estamos*, y un bake-off: reglas vs TF-IDF vs embeddings (vs LLM)

🇬🇧 Documentación completa en inglés: [README.md](README.md)

"El sistema A saca 91%, el B 89%, elijamos A" es como muchos proyectos de IA escogen su enfoque. Con 360 filas de prueba independientes, un porcentaje tiene ±3 puntos de incertidumbre: una diferencia de 2 puntos es ruido. Y las filas hechas con la misma plantilla no son independientes, así que la incertidumbre real es mayor. Este repo es un arnés pequeño (`evalkit/`, estadística con la librería estándar) que hace difícil cometer ese error, más un caso concreto: **¿qué clasificador debe derivar un ticket de soporte?**

## Qué hace el arnés

- **Intervalos de confianza del 95%** (Wilson para accuracy, bootstrap para macro-F1).
- **Incertidumbre por plantilla, no por fila** (bootstrap por grupos y prueba exacta de signos sobre el total de cada plantilla): las filas de una misma plantilla aciertan o fallan juntas.
- **Comparación pareada** sobre las mismas filas (prueba exacta + intervalo bootstrap de la diferencia; equivale a McNemar si las filas son independientes): solo nombra un ganador si los datos lo respaldan; si no, dice *"no hay evidencia de diferencia"*.
- **Cortes por tipo** (palabras clave, paráfrasis, redacción nueva, con ruido) para ver *dónde* falla cada sistema.
- **Costo, latencia y errores** junto a la precisión; un sistema que falla es un resultado medido, no una ejecución rota.
- **Huella del dataset** (SHA-256): solo se comparan ejecuciones sobre exactamente las mismas filas.
- **Compuerta de regresión para CI** (`PASS`/`WARN`/`FAIL`): falla ante una caída real, advierte ante ruido.

## Resultados

Las 360 filas salen de **83 plantillas** (las 108 de redacción nueva, de solo 18); los intervalos se calculan por plantilla.

| Sistema | Accuracy (IC 95%) | Redacción nueva |
|---------|------------------:|----------------:|
| mayoría (piso) | 11,1% (5,7–20,6) | 11% |
| reglas (repo 4, sin cambios) | 36,7% (26,3–48,4) | 22% |
| TF-IDF + regresión logística | 83,9% (73,0–90,9) | 46% |
| embeddings + regresión logística | **91,9%** (85,2–95,8) | **79%** |
| LLM | **no medido** (sin clave ni modelo local) | |

**Embeddings contra TF-IDF: no hay evidencia de diferencia.** Embeddings saca 8,1 puntos más, pero el intervalo pareado por plantilla va de -2,0 a +18,2 (p = 0,13). Solo en redacción nueva la brecha es de 32 puntos (2,5 a 61,5; p = 0,06): sugerente, no demostrada con 18 plantillas. Ambos superan de lejos a las reglas.

**Antes publiqué lo contrario** ("3,6–12,5; p = 0,0008"): esa prueba (McNemar) supone filas independientes y estas no lo son. Los porcentajes no cambiaron; cambió la certeza.

Además, **en 44 tickets escritos a mano el ranking se invierte**: reglas 100% (fueron desarrolladas con esos mismos tickets, así que es optimista), TF-IDF 75%, embeddings 70,5%, y entre estos dos *no hay evidencia de diferencia*. **La lección: los datos deciden; mide con datos parecidos a producción antes de elegir.**

## Límites honestos

Datos sintéticos con plantillas; un solo problema; el brazo LLM no se midió (el adaptador está implementado y probado sin red); el set externo tiene solo 44 filas; los números clasifican *estos* sistemas en *estos* datos.

```bash
python -m evalkit bakeoff
python -m evalkit gate baselines/tfidf.json runs/tfidf.json
python -m unittest discover -s tests      # 46 tests
```
