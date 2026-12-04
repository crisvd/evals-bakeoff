# evals-bakeoff — Un arnés de evaluación que dice *cuán seguros estamos*, y un bake-off: reglas vs TF-IDF vs embeddings (vs LLM)

🇬🇧 Documentación completa en inglés: [README.md](README.md)

"El sistema A saca 91%, el B 89%, elijamos A" es como muchos proyectos de IA escogen su enfoque. Con 360 filas de prueba, un porcentaje tiene ±3 puntos de incertidumbre: una diferencia de 2 puntos es ruido. Este repo es un arnés pequeño (`evalkit/`, estadística con la librería estándar) que hace difícil cometer ese error, más un caso concreto: **¿qué clasificador debe derivar un ticket de soporte?**

## Qué hace el arnés

- **Intervalos de confianza del 95%** (Wilson para accuracy, bootstrap para macro-F1).
- **Comparación pareada** sobre las mismas filas (McNemar exacto + intervalo bootstrap de la diferencia): solo nombra un ganador si los datos lo respaldan; si no, dice *"no hay evidencia de diferencia"*.
- **Cortes por tipo** (palabras clave, paráfrasis, redacción nueva, con ruido) para ver *dónde* falla cada sistema.
- **Costo, latencia y errores** junto a la precisión; un sistema que falla es un resultado medido, no una ejecución rota.
- **Huella del dataset** (SHA-256): solo se comparan ejecuciones sobre exactamente las mismas filas.
- **Compuerta de regresión para CI** (`PASS`/`WARN`/`FAIL`): falla ante una caída real, advierte ante ruido.

## Resultados

| Sistema | Accuracy (IC 95%) | Redacción nueva |
|---------|------------------:|----------------:|
| mayoría (piso) | 11,1% | 11% |
| reglas (repo 4, sin cambios) | 36,7% (31,9–41,8) | 22% |
| TF-IDF + regresión logística | 83,9% (79,7–87,3) | 46% |
| embeddings + regresión logística | **91,9%** (88,7–94,3) | **79%** |
| LLM | **no medido** (sin clave ni modelo local) | |

Embeddings superan a TF-IDF por 8,1 puntos (IC pareado 3,6–12,5; p = 0,0008). Pero **en 44 tickets escritos a mano el ranking se invierte**: reglas 100% (fueron desarrolladas con esos mismos tickets, así que es optimista), TF-IDF 75%, embeddings 70,5%, y entre estos dos *no hay evidencia de diferencia*. **La lección: los datos deciden; mide con datos parecidos a producción antes de elegir.**

## Límites honestos

Datos sintéticos con plantillas; un solo problema; el brazo LLM no se midió (el adaptador está implementado y probado sin red); el set externo tiene solo 44 filas; los números clasifican *estos* sistemas en *estos* datos.

```bash
python -m evalkit bakeoff
python -m evalkit gate baselines/tfidf.json runs/tfidf.json
python -m unittest discover -s tests      # 39 tests
```
