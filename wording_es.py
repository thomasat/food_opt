"""Every word the user reads, in Spain Spanish: the twin of `wording.py`.

When the app runs with FOODOPT_LANGUAGE=es, `wording` loads the names in
`__all__` over its English ones, so every module keeps writing `wording.X`.
Import `wording`, never this module: it is loaded by `wording` itself.

How a name is added:
- Same name, same kind as the English: a str for a str, a list or tuple of
  the same length, a dict with the same keys, a function with the same
  signature (a text default may be Spanish).
- Same order as `wording.py`. Append the name to `__all__`, and delete it from
  tests/spanish_todo.txt. tests/test_wording_es_parity.py checks all of this.
- Constants built from other constants in English are built the same way here.
- Functions are whole Spanish sentences with their own plurals
  ("1 formulación" / "3 formulaciones") and list joins ("a, b y c"; "e"
  before a word starting with "i" or "hi"), never English word order.
- Every number inside a sentence goes through `wording.num` (decimal comma,
  no thousands separator), never f"{x:.2f}".

Voice:
- Spain Spanish, informal tú; never usted or Latin-American forms.
- Buttons and menu items in the infinitive ("Guardar", "Generar
  formulaciones"). Instructions in sentences in the tú imperative ("Indica el
  mínimo…").
- Sentence case. Statuses ≤10 words, captions ≤8, labels ≤5; Spanish may run
  about 25% longer only where it can't be helped.
- User data is never translated: project, ingredient, measurement, unit,
  property, note and calculation names stay as typed. The app name stays
  "Food Optimizer".
- Stored project data keeps the English internal values; only what is shown
  is Spanish.
- Every key term goes through the glossary, so one English word always gets
  the same Spanish word. Add new terms as they appear.

Glossary:

| English | Spain Spanish |
|---|---|
| project / projects | proyecto / proyectos |
| New project | Proyecto nuevo |
| Open project | Abrir proyecto |
| Manage project | Gestionar proyecto |
| Samples | Ejemplos |
| 1 · Set up | 1 · Configurar |
| 2 · Make a round | 2 · Preparar una ronda |
| 3 · Results | 3 · Resultados |
| 4 · Review | 4 · Revisión |
| rest (calculation word) | resto |
| round / Round | ronda / Ronda |
| formulation | formulación |
| Generate formulations | Generar formulaciones |
| batch size | tamaño de lote |
| ingredient | ingrediente |
| process setting | parámetro de proceso |
| measurement | medición |
| result | resultado |
| score | puntuación |
| Share of score | Peso en la puntuación |
| Target | Objetivo |
| Lowest / Highest | Mínimo / Máximo |
| Scale minimum / maximum | Mínimo / Máximo de la escala |
| Unit | Unidad |
| fixed | fijo |
| limit | límite |
| property | propiedad |
| pre-mix | premezcla |
| Calculation | Cálculo |
| Fill to total | Completar hasta el total |
| Preparation | Preparación |
| Method | Método |
| Not scored | Sin puntuar |
| Note | Nota |
| best so far | la mejor hasta ahora |
| suggestion | sugerencia |
| close to the best | cerca de la mejor |
| closeness | proximidad |
| Engine's pick (display only) | Elegida por el motor |
| saved copy / Save a copy | copia guardada / Guardar una copia |
| safety copy | copia de seguridad |
| Round overview (sheet) | Resumen de la ronda |
| Import ingredients | Importar ingredientes |
| Upload | Subir |
| Download | Descargar |
| Start Here | Empieza aquí |
| Get Help | Obtener ayuda |
| Open Projects Folder | Abrir la carpeta de proyectos |
| Show Log File | Mostrar el archivo de registro |
| Bigger / Smaller Text, Actual Size | Texto más grande / más pequeño, Tamaño real |
| File / View / Help (Windows) | Archivo / Ver / Ayuda |
| File / Edit / View / Window / Help (Mac) | Archivo / Edición / Visualización / Ventana / Ayuda |
| Quit Food Optimizer / Exit | Salir de Food Optimizer / Salir |
"""
# Shared, not language: defined in `wording` before it loads this module.
from wording import SUPPORT_EMAIL, on_windows  # noqa: F401

# The translated names, in wording.py's order. Only these replace English.
__all__ = []
