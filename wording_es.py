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
- Style: Spain Spanish, informal tú; buttons and menu items in the infinitive
  ("Guardar cambios"), instructions in the tú imperative ("Introduce un
  número.").
- Sentence case as in English; ¿…? and ¡…! always opened; quoting as in
  English (“…” only where English has it); "p. ej.," for "e.g."; "100 %" with
  a space.
- Same brevity as the English (statuses ≤10 words, captions ≤8, labels ≤5);
  whole sentences rewritten in Spanish order, never word for word.
- Round: "Ronda 3" with a number, "ronda" without; plurals and agreement in
  Spanish ("1 formulación" / "3 formulaciones", "la mejor hasta ahora").
- Lists join with `_es_join`: "a, b y c", "e" before i-/hi- (not hie-), "u"
  for "o" before o-/ho-; numbers through num()/decimal_mark() (decimal comma).

| English | Spain Spanish |
|---|---|
| 1 · Set up / 2 · Make a round / 3 · Results / 4 · Review | 1 · Configurar / 2 · Preparar una ronda / 3 · Resultados / 4 · Revisión |
| actual (column) | real |
| Actual amounts | Cantidades reales |
| add | añadir |
| Additional records | Registros adicionales |
| Advanced | Avanzado |
| allowed amounts | cantidades permitidas |
| app (the) | la aplicación |
| At least / At most | Como mínimo / Como máximo |
| at upper / lower limit | en el límite superior / inferior |
| baseline | valor base |
| batch size | tamaño de lote |
| bench records | registros de laboratorio |
| best so far | la mejor hasta ahora |
| Between / Exactly | Entre / Exactamente |
| Bigger / Smaller Text, Actual Size | Texto más grande / más pequeño, Tamaño real |
| blend | mezcla |
| Blend compositions | Composición de las mezclas |
| Blend: vary each ingredient | Mezcla: variar cada ingrediente |
| calculated | calculado |
| Calculation (the app's) | Cálculo |
| calculation (in an Excel cell) | fórmula |
| Calculation help | Ayuda para cálculos |
| Cancel | Cancelar |
| cell | celda |
| check | comprobar |
| choose / pick | elegir |
| clear (a cell, project contents) | vaciar |
| Clear project contents | Vaciar el contenido del proyecto |
| click / double-click | hacer clic / hacer doble clic |
| close to the best | cerca de la mejor |
| closeness | proximidad |
| Composition (%) | Composición (%) |
| correct (a formulation) | corregir |
| Default batch size | Tamaño de lote predeterminado |
| Definitions | Definiciones |
| delete | eliminar |
| discard | descartar |
| Download | Descargar |
| Edit calculation | Editar cálculo |
| engine | motor |
| Engine's pick (display only) | Elegida por el motor |
| enter (a value) | introducir |
| example (burger example) | ejemplo (el ejemplo de la hamburguesa) |
| Examples (sidebar) | Ejemplos |
| File / Edit / View / Window / Help (Mac) | Archivo / Edición / Visualización / Ventana / Ayuda |
| File / View / Help (Windows) | Archivo / Ver / Ayuda |
| Fill to total | Completar hasta el total |
| Finished-product limit | Límite del producto terminado |
| fix (at one amount) / fixed | fijar / fijo |
| formulation | formulación |
| Generate formulations | Generar formulaciones |
| Get Help | Obtener ayuda |
| goal | meta |
| grid | tabla |
| headline | titular |
| Higher / Lower is better | Cuanto más alto / más bajo, mejor |
| Import ingredients | Importar ingredientes |
| ingredient | ingrediente |
| Ingredient limits | Límites de los ingredientes |
| Ingredient properties | Propiedades de los ingredientes |
| kernel / lengthscale prior / noise / acquisition | kernel / prior de la escala de longitud / ruido / adquisición |
| Less-tried area | Zona menos probada |
| limit | límite |
| loosen (a limit) | relajar |
| Lot / Lot numbers | Lote / Números de lote |
| Lowest / Highest | Mínimo / Máximo |
| make (a formulation) / made | preparar / preparada |
| Made by | Preparado por |
| Manage project | Gestionar proyecto |
| measured | medido |
| measurement | medición |
| Measurements and targets | Mediciones y objetivos |
| Method | Método |
| model settings / Recommended settings | configuración del modelo / Configuración recomendada |
| New project | Proyecto nuevo |
| new best | nueva mejor |
| Next best | Siguiente mejor |
| not measured | sin medir |
| Not scored | Sin puntuar |
| Note | Nota |
| off by | desviación |
| On target / too high / too low | En el objetivo / por encima / por debajo |
| Open project | Abrir proyecto |
| Open Projects Folder | Abrir la carpeta de proyectos |
| overall score | puntuación global |
| pair / pairs | par / pares |
| panel median | mediana del panel |
| Part / Part of | Parte / Parte de |
| partly filled | rellenada en parte |
| pilot (the yogurt pilot) | piloto (el piloto de yogur) |
| Play / Stop (replay) | Reproducir / Detener |
| Points earned | Puntos obtenidos |
| pre-mix | premezcla |
| Pre-mix: keep proportions fixed | Premezcla: proporciones fijas |
| Preparation | Preparación |
| Preparation and records | Preparación y registros |
| process setting | parámetro de proceso |
| project / projects | proyecto / proyectos |
| property | propiedad |
| Quit Food Optimizer / Exit | Salir de Food Optimizer / Salir |
| Range | Rango |
| record (results) / Recorded | registrar / Registrada |
| Recorded amounts | Cantidades registradas |
| records | registros |
| Reload project | Recargar el proyecto |
| Repeat / Repeats | Repetición / Repeticiones |
| replace | sustituir |
| rest (calculation word) | resto |
| result | resultado |
| round / Round | ronda / Ronda |
| Round overview (sheet) | Resumen de la ronda |
| row | fila |
| Save / Save changes | Guardar / Guardar cambios |
| saved copy / Save a copy | copia guardada / Guardar una copia |
| Saved copies | Copias guardadas |
| safety copy | copia de seguridad |
| Scale minimum / maximum | Mínimo / Máximo de la escala |
| score (noun / verb) | puntuación / puntuar |
| select | seleccionar |
| set (a value) | indicar |
| set-up (noun) / Set up (sheet) | configuración / Configuración |
| Share of score / share (bare) | Peso en la puntuación / peso |
| sheet / sheet tab | hoja / pestaña |
| Show Log File | Mostrar el archivo de registro |
| sidebar | barra lateral |
| Single ingredient | Ingrediente individual |
| SKU | SKU |
| Start Here | Empieza aquí |
| Start this example over | Reiniciar este ejemplo |
| Status | Estado |
| suggestion | sugerencia |
| Target | Objetivo |
| tasting / tasted | cata / catadas |
| tick / untick (a box) / Tick (column) | marcar / desmarcar / Marca |
| tied | empate / empatada |
| trial | prueba |
| type (verb) / Type (column) | escribir / Tipo |
| Unit | Unidad |
| Upload | Subir |
| Vendor | Proveedor |
| waiting (cell) / waiting for | pendiente / a la espera de |
| workbook | libro |
"""
import re

# Shared, not language: defined in `wording` before it loads this module.
from wording import SUPPORT_EMAIL, on_windows, num, decimal_mark  # noqa: F401

# The translated names, in wording.py's order. Only these replace English.
__all__ = [
    "ROUND", "ROUND_CAP", "FORMULATION", "FORMULATION_CAP", "BATCH_SIZE_NOUN",
    "BATCH_SIZE_NAME", "INGREDIENT", "PROCESS_SETTING", "LIMIT",
    "MEASUREMENT", "ROW", "plural", "NOTE", "NOT_SCORED", "APP_TITLE", "STARTING_APP",
    "TAB_SETUP", "TAB_BATCH_NAME", "TAB_BATCH", "TAB_RESULTS", "COPY_KEPT",
    "NAME_RULE", "name_reserved", "name_not_allowed", "NAME_EMPTY",
    "YES_CONTINUE", "CANCEL", "NEED_A_VARIABLE", "NEED_A_MEASUREMENT",
    "YOUR_RANGE", "ALLOWED_AMOUNTS", "value_outside", "AMOUNTS_YOU_ALLOWED",
    "WIDEN_RANGE_HINT", "SCORE_WORD_UNITS", "outside_scale",
    "SMALLER_TOTAL_HINT", "SMALLER_TOTAL_OR_LIMIT_HINT",
    "scaled_limit_caution", "scaled_amounts_note", "scaled_amounts_caution",
    "saved_line", "best_moved", "LANGUAGE_LINK_TO_SPANISH",
    "LANGUAGE_LINK_TO_ENGLISH", "PROJECTS_HEADER", "NEW_PROJECT_NAME_LABEL",
    "NEW_PROJECT_PLACEHOLDER", "CREATE_PROJECT", "name_taken",
    "name_used_by_copy", "OPEN_PROJECT_LABEL", "OPEN_YOGURT_LABEL",
    "OPEN_YOGURT_CAPTION", "OPEN_YOGURT_HELP", "SEE_EXAMPLE_SETUP_LABEL",
    "SEE_EXAMPLE_SETUP_CAPTION", "SAMPLES_HEADING", "NEW_PROJECT_FOLD",
    "BURGER_PROVENANCE_CAPTION", "BURGER_PROVENANCE_HELP",
    "BURGER_PROVENANCE_CAPTION_USED", "BURGER_PROVENANCE_HELP_USED",
    "BURGER_NO_RESULTS", "MORE_SETTINGS_EXPANDER",
    "sample_provenance_caption", "SAMPLE_PROVENANCE_CAPTION",
    "SAMPLE_PROVENANCE_HELP", "SAMPLE_PROVENANCE_HELP_ALL10", "no_such_field",
    "ALSO_RECORD_LABEL", "ALSO_RECORD_HELP", "RECORD_FIELD_LABELS",
    "METHOD_LABEL", "METHOD_HELP", "METHOD_PLACEHOLDER", "METHOD_SAVED",
    "METHOD_CLEARED", "METHOD_SHEET_HEADING",
    "PROJECT_LOAD_ERROR_SIDEBAR_NOTE", "SAVED_COPIES_HEADING",
    "SAVED_COPIES_CAPTION", "SAVED_COPIES_HELP", "COPY_UNAVAILABLE",
    "SAVE_A_COPY", "OPEN_A_SAVED_COPY", "OPEN_SAVED_COPY_CAPTION",
    "OPEN_SAVED_COPY_HELP", "CHECK_THIS_COPY", "SAFETY_COPIES_CAPTION",
    "SAFETY_COPY_REASONS", "OPEN_SAFETY_COPY", "older_copies_fold",
    "copies_by_day", "COPIES_TODAY", "COPIES_YESTERDAY", "day_month", "date_shown", "DELETE_OLD_COPIES",
    "delete_old_copies_question", "old_copies_deleted", "NO_OLD_COPIES",
    "copy_when", "safety_copy_line", "prefilled_outside_caption",
    "copy_downloaded", "COPY_DAMAGED", "NOT_A_COPY",
    "COPY_FROM_A_NEWER_VERSION", "copy_refused", "copy_missing",
    "open_saved_copy_warning", "YES_REPLACE", "copy_apply_failed",
    "copy_reason", "copy_kept_line", "restored_flash", "MANAGE_PROJECT",
    "START_OVER_LABEL", "YES_START_OVER", "START_SAMPLE_OVER_LABEL",
    "YES_START_SAMPLE_OVER", "start_sample_over_warning", "sample_restored",
    "start_over_warning", "DELETE_PROJECT_LABEL", "YES_DELETE_IT",
    "delete_project_warning", "copy_saved_as", "project_deleted_flash",
    "OPEN_BUTTON", "WELCOME_TAGLINE", "WELCOME_HEADER", "WELCOME_OWN_HEADER",
    "welcome_steps", "DOWNLOAD_TEMPLATE", "project_load_error_info",
    "SAVE_ERROR_WARNING", "SAVE_COPY_NOW", "RELOAD_PROJECT",
    "PROJECT_RELOADED", "SETUP_CHANGED_REASON", "batch_discarded_notice",
    "YES_SAVE_AND_DISCARD", "saving_discards_round", "project_created",
    "project_opened", "YOGURT_SAMPLE_NAME", "BURGER_SAMPLE_NAME",
    "sample_unreadable", "sample_opened", "batch_line_open",
    "batch_line_recorded", "GENERATE_FORMULATIONS_DISABLED", "BACK_TO_SETUP",
    "GENERATING_SPINNER", "GENERATE_FAILED", "REPEAT_OF_FORMULATION",
    "repeat_of_formulation",
    "batch_ready", "FORMULATIONS_TO_GENERATE", "ADD_OWN_EXPANDER",
    "ADD_OWN_NO_BATCH_CAPTION", "ADD_OWN_NO_BATCH_HELP",
    "OWN_NOTE_PLACEHOLDER", "ADD_TO_THIS_BATCH", "enter_amounts_for",
    "OWN_FORMULATION_NOTE", "own_formulation_added", "generate_button_label",
    "HOW_CHOSEN_2", "first_formulations_caption", "STEP_MAKE_HEADING",
    "STEP_PRINT_HEADING", "STEP_RECORD_HEADING", "make_these",
    "ONLY_OWN_FORMULATIONS_CAPTION", "batch_discarded_caption", "change_text",
    "SUGGESTION_CLOSE", "SUGGESTION_BALANCED", "SUGGESTION_DIFFERENT",
    "SUGGESTION_SPREAD", "OWN_FORMULATION_KIND", "COMPARED_WITH_ALLOWED",
    "compared_with_column", "short_no", "improve_on_caption",
    "improve_on_help", "CHOSEN_IN_PILOT", "COVER_CAPTION", "best_column",
    "best_tied_help", "LESS_TRIED", "less_tried_help", "AT_UPPER_LIMIT",
    "AT_LOWER_LIMIT", "TOTAL_ROW", "total_row", "compare_row_header",
    "compare_key_more", "compare_key_less", "compare_key_plain",
    "compare_key_help", "compared_with_line", "compared_with_cell",
    "near_copy_prefix", "NEEDS_ONE_UNIT", "batch_size_label", "TOTAL_LABEL",
    "total_column", "batch_size_help", "BATCH_SIZE_EMPTY_HELP",
    "BATCH_SIZE_PLACEHOLDER", "NO_BATCH_SIZE_OF_ITS_OWN",
    "total_mismatch_caption", "sheets_show_total_caption",
    "GENERATE_DIFFERENT_BATCH", "FORMULATIONS_SAVED_NEW_WORKBOOK",
    "regenerate_warning", "YES_DISCARD", "RECORDED_FALLBACK", "NOT_MEASURED",
    "waiting_for", "DOES_NOT_APPLY", "not_measured_tail",
    "recorded_line_partial", "recorded_line_note", "formulation_heading",
    "nothing_to_save", "ENTER_A_MEASUREMENT", "SAVE_RESULTS",
    "complete_counter", "not_scored_counter_suffix", "partly_filled_suffix",
    "could_not_save", "not_scored_with_note", "note_reason",
    "batch_recorded_flash", "UPLOAD_EXPANDER", "UPLOAD_HELP_CAPTION",
    "UPLOAD_HELP_DETAIL", "UPLOAD_SHEETS_ARE_BACK_CAPTION",
    "UPLOAD_SHEETS_ARE_BACK_HELP", "UPLOAD_RESULTS_FILE",
    "DOWNLOAD_ROUND6_RESULTS", "CHECK_THIS_FILE", "file_unreadable",
    "upload_found_caption", "SAVE_UPLOADED_RESULTS", "UPLOAD_PREVIEW_CAPTION",
    "upload_partial_flash", "KIND_INGREDIENT", "KIND_SETTING",
    "setting_unit_hint", "GOAL_LABELS", "target_value", "range_text", "span_text",
    "LIMIT_KEPT", "NO_FORMULATION_FITS_LIMIT", "unscaled_tail",
    "HOW_IT_WORKS", "HOW_CLOSENESS_HEADING", "HOW_CLOSENESS",
    "VARIABLES_HEADER", "made_before_units_caption",
    "UPLOAD_INGREDIENTS_EXPANDER", "NAME_LABEL", "TYPE_LABEL",
    "VARIABLE_TYPE_HELP", "LOWEST_LABEL", "HIGHEST_LABEL", "UNIT_LABEL",
    "BASELINE_LABEL", "BASELINE_HELP", "saved", "PROPERTY_BLANK_RULE",
    "ADD_BASELINE_ERROR", "added", "STATUS_LABEL", "fixed_status",
    "INGREDIENT_OR_SETTING_LABEL", "VENDOR_LABEL", "SKU_LABEL", "VENDOR_HELP",
    "SKU_HELP", "COL_SHARE", "SHARE_COLUMN", "SHARE_HELP",
    "SHARES_REBALANCED_CAPTION", "shares_scaled", "share_adjusted_to",
    "shares_rebalanced", "INGREDIENT_GRID_CAPTION", "INGREDIENT_GRID_HELP",
    "DISCARD_CHANGES_BUTTON", "PROPERTY_FIGURES_SET_ASIDE",
    "unsaved_grid_caption", "delete_rows_warning", "only_a_setting_has",
    "only_an_ingredient_has", "NAME_REQUIRED_ERROR", "NUMBER_REQUIRED_ERROR",
    "SHARE_REQUIRED_ERROR", "TYPE_LOCKED_ERROR", "cells_need_numbers",
    "type_locked", "share_not_above_zero", "NAME_ON_TWO_ROWS",
    "name_on_two_rows", "formulations_contain_none_of",
    "formulations_contain_baseline", "PROPERTIES_ROW_COLUMN",
    "PROPERTIES_NAME", "properties_grid_caption", "SAVE_BUTTON",
    "SAVE_PROPERTIES_BUTTON", "CLOSE_BUTTON", "PROPERTIES_SAVED",
    "DELETE_PROPERTY_PICK_LABEL", "DELETE_PROPERTY_POPOVER",
    "property_not_a_number", "no_such_ingredient", "UNIT_REQUIRED_ERROR",
    "unit_changed", "YES_DELETE", "delete_button", "DELETE_VS_FIXING_CAPTION",
    "DELETE_EVEN_IF_USED", "DELETE_EVEN_IF_USED_CHECKBOX", "deleted",
    "REPLACE_INGREDIENTS_BUTTON", "LOAD_INGREDIENTS_BUTTON",
    "INGREDIENTS_FILE_CAPTION", "INGREDIENTS_FILE_HELP",
    "UPLOAD_INGREDIENTS_FILE_LABEL", "blank_unit_cell_help",
    "ingredients_file_unreadable", "FILE_UNREADABLE_RETRY",
    "FILE_ALREADY_LOADED_CAPTION", "loaded", "property_limit_removed",
    "no_longer_ingredients", "quantity_limit_removed_missing",
    "quantity_limit_removed_unit_mismatch", "ALL_INGREDIENTS_LABEL",
    "ALL_INGREDIENTS_LOWER", "GOAL_LABEL", "TARGET_LABEL",
    "LOWEST_MEASURABLE_LABEL", "HIGHEST_MEASURABLE_LABEL",
    "MEASUREMENT_EXISTS_ERROR", "name_differs_only_by_case",
    "SAVE_CHANGES_BUTTON", "RECALCULATED_SUFFIX", "measurement_deleted",
    "typed_results_deleted", "MEASUREMENTS_HEADER", "MEASUREMENT_COLUMN",
    "RANGE_COLUMN", "delete_measurement_warning", "TARGETS_SOURCE_BUTTON",
    "ADD_TARGETS_SOURCE_BUTTON", "TARGETS_SOURCE_LABEL",
    "TARGETS_SOURCE_PLACEHOLDER", "targets_from_caption",
    "HOW_IT_WORKS_HEADING", "ADD_PROPERTY_LABEL", "ADD_PROPERTY_PLACEHOLDER",
    "ADD_PROPERTY_BUTTON", "property_added", "delete_property_warning",
    "property_deleted", "limit_went_with_it", "FINISHED_PRODUCT_LIMIT_NAME",
    "FINISHED_PRODUCT_LIMIT_HEADING", "per_100_caption",
    "INGREDIENT_PROPERTY_LABEL", "NO_PROPERTIES_YET_CAPTION",
    "AT_LEAST_LABEL", "AT_MOST_LABEL", "per_100_box_label",
    "NO_LIMIT_PLACEHOLDER", "ADD_PROPERTY_LIMIT_BUTTON",
    "ENTER_LOWEST_HIGHEST_ERROR", "LIMIT_BOUNDS_ORDER_ERROR",
    "limit_bounds_order", "limit_added_on", "limit_gap_tail",
    "ADVANCED_EXPANDER", "LIMITS_CAPTION", "LIMITS_HELP",
    "old_limit_basis_caption", "at_least", "at_most", "DELETE_THIS_LIMIT",
    "delete_limit_warning", "limit_deleted",
    "LIMIT_ON_CHOSEN_INGREDIENTS_HEADING", "INGREDIENTS_TO_LIMIT_LABEL",
    "ADD_INGREDIENT_LIMIT_BUTTON", "FORMULATION_TOTAL_NOUN",
    "FORMULATION_TOTAL_NAME", "FORMULATION_TOTAL_LOWER",
    "TOTAL_CHANGED_REASON", "formulation_total_label",
    "FORMULATION_TOTAL_HELP", "FORMULATION_TOTAL_PLACEHOLDER",
    "total_still_holds", "formulation_total_row", "round_stays_at",
    "batch_size_too_big", "batch_size_past_limits", "batch_size_under_limits",
    "batch_size_too_small", "batch_size_leaves_rest_below_zero",
    "total_not_reachable_at_most", "total_not_reachable_at_least",
    "limits_allow_at_most", "limits_allow_at_least",
    "total_not_reachable_at_all", "no_formulation_meets_limits",
    "no_formulation_reaches_total", "round_uses_the_default_size",
    "fixed_amounts_do_not_add_up", "fixing_breaks_the_total",
    "formulation_total_gone_unit", "formulation_total_gone_unreachable",
    "HOW_FORMULATIONS_CHOSEN_HEADING", "STANDARD_VS_EXPERT_CAPTION",
    "HOW_FORMULATIONS_CHOSEN_LABEL", "STANDARD_DEFAULT_OPTION",
    "EXPERT_SELECTED_OPTION", "REVERT_TO_STANDARD_BUTTON",
    "USING_DEFAULT_MODEL_SETTINGS", "KERNEL_LABEL", "LENGTHSCALE_PRIOR_LABEL",
    "NOISE_LABEL", "ACQUISITION_LABEL", "KERNEL_OPTIONS",
    "LENGTHSCALE_PRIOR_OPTIONS", "NOISE_OPTIONS", "ACQUISITION_OPTIONS", "MODEL_OPTION_LABELS",
    "LENGTHSCALE_PRIOR_OPTION_LABELS",
    "FIXED_TINY_NOISE_CAPTION", "APPLY_EXPERT_SETTINGS_BUTTON",
    "MODEL_SETTINGS_UPDATED", "PASTE_EXPERT_SETTINGS_CHECKBOX",
    "EXPERT_SETTINGS_JSON_LABEL", "APPLY_PASTED_SETTINGS_BUTTON",
    "invalid_json", "IN_USE_PREFIX", "round_results_heading",
    "round_results_caption", "ABOVE_TARGET", "BELOW_TARGET",
    "round_results_column", "NEW_BEST", "NEW_BEST_TIED",
    "round_results_row_label", "SCORE_WORKED_OUT_FOLD",
    "SCORE_WORKED_OUT_PICK", "score_point_line", "SCORE_ATTRIBUTE_COLUMN",
    "SCORE_RATING_COLUMN", "SCORE_TARGET_COLUMN", "SCORE_SHARE_COLUMN",
    "SCORE_POINTS_COLUMN", "SCORE_GOAL_HIGHER", "SCORE_GOAL_LOWER",
    "complete_results_caption", "complete_results_help",
    "NO_COMPLETE_FORMULATION", "OVERALL_SCORE_LOWER",
    "batch_recorded_progress", "batch_recorded_no_improvement",
    "MEASURED_COLUMN", "OFF_BY_COLUMN", "CHANGE_SETUP_FROM_RESULTS_BUTTON",
    "change_setup_from_results", "AMOUNTS_TO_MAKE_IT_HEADING",
    "amounts_to_make_it_heading", "AMOUNT_COLUMN", "NOT_USED_PREFIX",
    "scored_without_tail", "ALL_FORMULATIONS_HEADING", "SORT_LABEL",
    "SORT_BEST_FIRST", "SORT_NEWEST_FIRST", "SORT_BATCH_ORDER",
    "SORT_OPTIONS", "SHOW_AMOUNTS_TOGGLE", "DOWNLOAD_ALL_FORMULATIONS_BUTTON",
    "DOWNLOAD_ALL_FORMULATIONS_HELP", "CORRECT_A_FORMULATION_HEADING",
    "SCORE_A_FORMULATION_HEADING", "CORRECT_WHICH_LABEL",
    "CHOOSE_A_FORMULATION_PLACEHOLDER", "no_formulation_to_correct_caption",
    "NOT_SCORED_CAN_BE_SCORED_CAPTION", "CORRECTION_CAPTION",
    "SAVE_CORRECTION_BUTTON", "SAVE_RESULT_BUTTON", "formulation_scored",
    "formulation_unchanged", "formulation_corrected",
    "formulation_corrected_not_scored", "saved_waiting",
    "overall_score_waiting", "not_scored_missing", "saved_not_scored",
    "save_missing", "MOVE_TO_NOT_SCORED", "WAIT_AGAIN", "moved_to_not_scored",
    "waiting_again", "formulation_has_all_results", "START_NEXT_BATCH",
    "NO_RESULTS_YET", "OVERALL_SCORE_COLUMN", "BEST_SO_FAR_COLUMN",
    "DATE_RECORDED_COLUMN", "batch_open_record_first_caption",
    "DELETE_FORMULATIONS_HEADING", "FORMULATIONS_TO_DELETE_LABEL",
    "CHOOSE_MANY_PLACEHOLDER", "WHOLE_BATCH_LABEL",
    "CHOOSE_A_BATCH_PLACEHOLDER", "no_formulation_to_delete_caption",
    "delete_formulation_button", "delete_formulations_button",
    "delete_formulation_warning", "delete_formulations_warning",
    "formulation_deleted", "formulations_deleted",
    "ADD_PAST_FORMULATION_LABEL", "ADD_PAST_FORMULATION_HEADING",
    "TYPE_IT_IN", "UPLOAD_A_FILE", "IMPORTED_NOTE", "ENGINE_PICK_NOTE", "ADD_THIS_FORMULATION",
    "formulation_added", "EXTRA_COLUMNS_IGNORED", "import_columns_caption",
    "import_columns_caption_empty", "UPLOAD_FORMULATIONS_FILE_LABEL",
    "missing_columns", "blank_amount_columns", "past_file_unreadable",
    "IMPORT_ALL_ROWS_BUTTON", "row_error", "named_row_error", "NEW_GRID_ROW",
    "stopped_at_row", "rows_before_saved", "imported",
    "rows_with_nothing_measured", "SET_UP_THIS_PROJECT_BUTTON",
    "MAKE_YOUR_FIRST_BATCH_BUTTON", "ADD_MEASUREMENT_RESCORE_INFO",
    "DOWNLOAD_BATCH_SHEETS", "TICK_COLUMN", "PERCENT_COLUMN",
    "SETTINGS_SHEET_HEADING", "settings_step_note",
    "MEASUREMENTS_SHEET_HEADING", "LIMITS_SHEET_HEADING",
    "PROPERTY_LIMITS_SHEET_HEADING", "SHEET_NONE", "SHEET_GOAL_SEPARATOR",
    "TICK_BOX", "NOT_SCORED_CHECKBOX_SHEET", "SHEET_WRITE_IN_NOTE",
    "RECORDED_AMOUNTS", "TICKED_BOX", "MADE_BY_FOOTER", "SUMMARY_TICK_NOTE",
    "lots_are_on_the_round_sheet", "ALL_FORMULATIONS_SHEET", "SET_UP_SHEET",
    "INGREDIENTS_SHEET", "summary_title", "batch_sheet_name",
    "formulation_sheet_name", "sheet_title", "sheet_measurement_label",
    "workbook_note_without_numbers", "workbook_measurement_missing",
    "workbook_file_name", "all_formulations_file_name",
    "INGREDIENTS_TEMPLATE_FILE_NAME", "WORKBOOK_UNREADABLE",
    "workbook_unreadable", "workbook_sheet_missing",
    "workbook_no_formulations", "workbook_nothing_filled_in",
    "limit_fixed_rows_break", "fixed_rows_tail", "FORMULA_LABEL",
    "CALCULATED_ROW_HAS_NO_BASELINE", "FORMULA_IN_RANGE", "WORKED_OUT",
    "CALCULATED_RANGE", "RULE_GUIDE_LABEL", "INGREDIENT_MIN_HELP",
    "INGREDIENT_MAX_HELP", "MEASUREMENT_MIN_HELP", "MEASUREMENT_MAX_HELP",
    "OLD_VARIABLE_BLEND_MODE", "REST_TOKEN", "FILL_TO_TOTAL",
    "LIMIT_KIND_LABEL", "LIMIT_KIND_AT_LEAST", "LIMIT_KIND_AT_MOST",
    "LIMIT_KIND_BETWEEN", "LIMIT_KIND_EXACTLY", "LIMIT_KINDS",
    "LIMIT_WRITTEN_AS_LABEL", "LIMIT_NUMBER_NEEDED_ERROR",
    "PERCENT_OF_BATCH_SIZE_UNIT", "EXACTLY_ONE_INGREDIENT",
    "exactly_one_ingredient", "limit_number_needed",
    "limit_on_worked_out_rows", "exactly", "limit_exactly_row",
    "limit_percent_row", "premix_limit_row", "percent_limits_rebased",
    "percent_limit_removed", "quantity_limit_removed_percent_unreachable",
    "LOT_COLUMN", "ACTUAL_COLUMN", "upload_amounts_total",
    "SHEET_RETURN_PATH", "SHEET_IS_A_RECORD", "write_in_note",
    "MADE_BY_COLUMN", "summary_write_in_note", "sheet_write_in_note",
    "AMOUNTS_AS_WEIGHED", "amounts_as_weighed_note",
    "workbook_actual_below_zero", "workbook_actual_not_a_number",
    "LOTS_SHEET", "name_taken_by_variable", "name_taken_by_measurement",
    "name_taken_by_property", "name_taken_by", "reserved_name_message",
    "reserved_name_short", "name_is_a_variable", "MEASUREMENT_NAME_REQUIRED",
    "score_function_line", "score_term", "formulation_measurement",
    "LAST_VARYING_ROW_ERROR", "AMOUNTS_MISSING_DELETE_ERROR",
    "amounts_missing_delete", "LOWEST_ABOVE_HIGHEST_ERROR",
    "RANGE_ENDS_ERROR", "TARGET_REQUIRED_ERROR", "lowest_above_highest",
    "lowest_below_zero", "scale_ends_error", "target_outside_message",
    "baseline_outside_message", "CANNOT_ADD_WITHOUT_AMOUNTS",
    "CANNOT_RELOAD_INGREDIENTS", "BASELINE_REQUIRED_FOR_A_SETTING",
    "ingredients_file_missing_columns", "file_row_name_blank",
    "file_row_duplicate_name", "file_row_premix_in_premix",
    "file_row_share_not_a_number", "file_row_reserved_name",
    "file_amounts_not_numbers", "file_lowest_above_highest",
    "file_lowest_below_zero", "SHEET_NEEDS_A_FORMULATION_COLUMN",
    "SHEET_HAS_NO_ROWS", "sheet_missing_columns",
    "formulation_number_not_whole", "formulation_not_in_round",
    "formulation_twice_in_the_sheet", "formulation_value_not_a_number",
    "formulation_has_no_measurements", "formulation_is_not_not_scored",
    "property_limits_need_a_mass_unit", "limit_needs_one_unit",
    "EVERYTHING_IS_FIXED", "ADD_A_MEASUREMENT_FIRST", "no_measurement_named",
    "no_variable_named", "no_ingredient_named", "no_property_named",
    "cannot_change", "delete_the_process_setting_instead",
    "ingredient_was_used", "setting_took_several_values",
    "limit_unreachable_above", "limit_unreachable_below",
    "limit_pinned_amounts_exceed", "changing_rows", "LOOSEN_THE_LIMIT_FIRST",
    "enter_in_this_unit", "NO_UNIT", "per_amount_text", "AN_INGREDIENT",
    "A_PROCESS_SETTING", "AND_JOIN", "ON_TARGET", "off_by_high", "off_by_low",
    "project_not_found", "project_file_damaged", "project_file_unreadable",
    "project_file_locked", "not_saved", "nothing_changed", "copy_not_deleted",
    "changed_elsewhere", "FORMULA_REST_ALONE", "FORMULA_TWO_AMOUNTS",
    "FORMULA_DIVIDE_BY_AMOUNT", "FORMULA_DIVIDE_BY_ZERO",
    "FORMULA_UNREADABLE", "RULE_NEEDS_EQUALS", "RULE_USES_ITS_OWN_ROW",
    "RULE_INGREDIENTS_ONLY_PREFIX", "rule_ingredients_only",
    "formula_unknown_name", "formula_loop", "FORMULA_NEEDS_BATCH_SIZE",
    "PERCENT_NEEDS_BATCH_SIZE", "formula_below_zero",
    "balance_would_go_negative", "at_most_text", "at_least_text",
    "fill_range_text", "fill_outside_its_range",
    "no_formulation_with_fill_range", "formula_reads_this_row",
    "COPY_TWO_BALANCE_ROWS", "FORMULA_HELP", "CALCULATION_TERMS_TABLE",
    "CALCULATION_SYNTAX_LABEL", "CALCULATION_SYNTAX_DETAILS", "RULE_GUIDE",
    "one_balance_only", "worked_out_caption", "rest_row_keeps_the_others",
    "formulations_keep_their_amounts", "worked_out_label",
    "worked_out_row_note", "worked_out_row_rule", "setup_sheet_formula_text",
    "WORKED_OUT_BOXES_CAPTION", "WORKED_OUT_BOXES_HELP", "PREMIX_LABEL",
    "PART_OF_LABEL", "MADE_AS_LABEL", "OLD_MADE_AS_LABEL",
    "OLD_CALCULATED_LABEL", "OLD_CALCULATED_RANGE", "PREMIX_SHARE_LABEL",
    "PREMIX_MADE_AS_BOUGHT_IN", "PREMIX_MADE_AS_PORTIONED_WAS",
    "PREMIX_MADE_AS_PORTIONED", "PREMIX_MADE_AS_WEIGHED",
    "OLD_VARIABLE_RATIO_MODE", "A_PREMIX", "MADE_AS_REQUIRED_ERROR",
    "PART_SHARE_ERROR", "PREMIX_INSIDE_PREMIX", "PART_IS_ITS_OWN_PREMIX",
    "shares_adjusted_premix", "premix_amount_is_its_parts", "premix_unknown",
    "file_row_made_as_unknown", "file_row_unknown_premix", "PREMIX_MAKE_UP",
    "premix_portioned_consequence", "premix_weighed_consequence",
    "premix_row_band", "premix_part_bands", "premix_parts_need_amounts",
    "name_taken_by_part", "delete_the_premix_instead",
    "part_in_two_weighed_premixes", "MADE_AS_HELP", "BLEND_OILS_EXAMPLE",
    "PART_LABEL", "SUM_OF_ITS_PARTS", "PARTS_ADD_TO_NOTHING",
    "PREMIX_NEEDS_A_PART", "premix_has_no_parts", "PREMIX_QUANTITY_POSITIVE",
    "premix_fold_caption", "premix_grid_title", "premix_parts_total",
    "premix_no_longer_a_premix", "PREMIX_LIMIT_ON_ITS_OWN",
    "premix_limit_on_its_own", "PREMIXES_HEADING", "MAKE_FOR_ROUND_HEADING",
    "HAVE_ON_HAND_HEADING", "HAVE_ON_HAND_CAPTION", "ROUND_TOTAL_COLUMN",
    "PREMIX_LOT_LABEL", "PREMIX_BLENDED_BY_LABEL", "PREMIX_BLENDED_ON_LABEL",
    "PREMIX_BLEND_TIME_LABEL", "PREMIX_LOT_ON_ITS_PAGE",
    "premix_write_in_note", "premix_sheet_title", "PREMIX_SHEET_PREFIX",
    "premix_sheet_name",
    "premix_group_line", "premix_group_total_line", "workbook_lot_conflict",
    "premix_needs_parts", "RESULT_DRAFT_SAVED", "SAVE_RESULTS_HELP",
    "UPLOAD_AMOUNTS_HEADING", "UPLOAD_LOTS_HEADING", "BENCH_RECORDS_SHEET",
    "BENCH_RECORD_COLUMNS", "BENCH_RECORDS_CAPTION", "premix_page_pointer",
    "premix_members_line", "PART_AMOUNTS_REQUIRED", "EDIT_FORMULATIONS",
    "EDIT_FORMULATIONS_CAPTION", "EDIT_FORMULATIONS_ACTIVE",
    "EDITABLE_TABLE_HELP", "EDITABLE_AMOUNT_HELP", "READ_ONLY_AMOUNT_HELP",
    "PRINT_PACK_CHECKBOX", "FINISH_FORMULATION_EDITS", "COMPOSITION_AMOUNTS",
    "SETUP_INTRO", "COMPOSITION_AMOUNTS_HELP", "COMPOSITION_ENTRY_LABEL",
    "COMPOSITION_PERCENTAGES", "composition_basis_caption", "BY_MASS",
    "shared_unit_basis",
    "premix_quantity_label", "OLD_WEIGHED_MODE", "OLD_SINGLE_MODE",
    "OLD_COMPOSITION_LABEL", "OLD_COMPOSITION_LABEL_UNHYPHENATED",
    "EDIT_ONLY_PENDING", "EDIT_BALANCE_HELP", "EDITED_FORMULATION",
    "edit_calculated_error", "edit_number_error", "edit_formulation_error",
    "edit_negative_error", "edit_breaks_limit", "workbook_result_conflict",
    "SHARE_TOTAL", "SHARE_PREVIEW_HELP", "SCORING_DETAILS_CHECKBOX",
    "TARGET_REFERENCES_LABEL", "PROCESS_STUDY_INTRO",
    "PROCESS_SETTINGS_HEADER", "TRIAL_CAP", "for_project",
    "SHARE_SAVED_TOTAL", "BLEND_COMPOSITIONS_HEADING",
    "INGREDIENT_LIMITS_EXPANDER", "INGREDIENT_PROPERTIES_EXPANDER",
    "RECORDING_GUIDANCE", "RECORDING_GUIDANCE_HELP", "RECORDS_UPDATED",
    "CUSTOM_ADD_LABEL", "CUSTOM_ADD_BUTTON", "CUSTOM_FIELD_NAME",
    "CUSTOM_SCOPE_LABEL", "CUSTOM_SCOPE_NAMES", "CUSTOM_SECTION_NAMES",
    "CUSTOM_FIELD_HELP", "CUSTOM_FIELD_INVALID", "CUSTOM_FIELD_BUILTIN",
    "CUSTOM_FIELD_EXISTS", "custom_field_builtin", "custom_field_exists",
    "CUSTOM_VALUES_INVALID", "CUSTOM_WORKBOOK_CHANGED",
    "custom_record_conflict", "custom_record_calculation",
    "custom_record_too_long", "CUSTOM_RECORDS_HEADING", "CUSTOM_SHEET_HELP",
    "CUSTOM_AUTOSAVE_HELP", "CUSTOM_SUBJECT", "CUSTOM_VALUE",
    "CUSTOM_INGREDIENT_LABEL", "CUSTOM_ROUND_LABEL", "CUSTOM_IMPORT_FOUND",
    "CUSTOM_SAVED", "custom_record_option", "RECORD_SCOPE_LABELS",
    "record_chip", "ACTUAL_RECORD_OPTION", "ACTUAL_RECORD_HELP",
    "LOT_ENTRY_HEADING", "LOT_LOCATION_HELP", "LOT_ENTRY_HELP",
    "LIMIT_BOUND_HELP", "LIMIT_BOUND_DETAIL", "missing_property_values",
    "RESULT_VIEW_LABEL", "RESULT_VIEW_HELP", "RESULT_PERCENT_COLUMN",
    "RESULT_PERCENT_PROCESS_HELP", "RESULT_PERCENT_MIXED_HELP",
    "RESULT_PERCENT_ZERO_HELP", "RESULT_UNSCORED_HELP", "result_heading",
    "result_view_option", "CALCULATION_EDIT_BUTTON", "CALCULATION_EDIT_HINT",
    "CALCULATION_EDIT_HINT_HELP", "CALCULATION_EDITOR_TITLE",
    "CALCULATION_MODE_RANGE", "CALCULATION_MODE_AMOUNT",
    "CALCULATION_MODE_QUESTION", "CALCULATION_NEEDS_AN_INGREDIENT",
    "CALCULATION_RANGE_CAPTION", "CALCULATION_USE_RANGE_BUTTON",
    "CALCULATION_FILL_BODY", "CALCULATION_FILL_CAPTION",
    "CALCULATION_FILL_EXAMPLE", "CALCULATION_USE_FILL_BUTTON",
    "CALCULATION_BATCH_SIZE_CAPTION", "CALCULATION_EXAMPLES_CAPTION",
    "CALCULATION_TERMS_LABEL", "CALCULATION_EMPTY_INFO", "calculation_staged",
    "CALCULATION_APPLY_CAPTION", "CALCULATION_EXPRESSION_PLACEHOLDER",
    "CALCULATION_EXPRESSION_HINT", "CALCULATION_SUGGESTIONS_LABEL",
    "CALCULATION_INSERT_INGREDIENT", "CALCULATION_SEARCH_INGREDIENTS",
    "CALCULATION_BATCH_SIZE_BUTTON", "CALCULATION_BATCH_SIZE_TITLE",
    "CALCULATION_OPERATORS_LABEL", "CALCULATION_PERCENT_LABEL",
    "CALCULATION_PERCENT_PLACEHOLDER", "CALCULATION_PERCENT_OF_LABEL",
    "CALCULATION_INSERT_PERCENT", "CALCULATION_USE_BUTTON",
    "CALCULATION_PICK_AN_INGREDIENT", "CALCULATION_NEEDS_A_PERCENT",
    "calculated_range_caption", "OVERVIEW_SHEET", "PREPARATION_SHEET",
    "RESULTS_SHEET", "OVERVIEW_SHEET_INTRO", "sheet_navigation",
    "PREPARATION_SHEET_TITLE", "PREPARATION_SHEET_INTRO",
    "RESULTS_SHEET_TITLE", "RESULTS_SHEET_INTRO", "ACTUAL_SHEET_HEADING",
    "ACTUAL_SHEET_HELP", "INGREDIENT_OR_SETTING_COLUMN",
    "SHEET_LINK_FALLBACK", "PREMIX_LOT_ON_PREPARATION",
    "WORKBOOK_METADATA_ERROR", "workbook_calculation_without_value",
    "workbook_wrong_round", "workbook_formulation_changed",
    "workbook_sheet_gone", "workbook_results_calculation",
    "workbook_actual_calculation", "TAB_INSIGHTS", "SEE_WHAT_HAPPENED_NEXT",
    "INSIGHTS_NONE", "formulations_span", "CHART_FAILED", "pairs_text",
    "signed", "START_FROM_BEST_SO_FAR", "still_covering", "waiting_line",
    "WORKBOOK_TABS_HELP", "workbook_tabs_help", "workbook_sheets",
    "workbook_sheets_help", "RECORD_RESULTS_LINE", "RECORD_RESULTS_HELP",
    "NOT_SCORED_TICK_HELP", "MORE", "more_label", "BEST_RULE",
    "BEST_RULE_HELP", "BEST_RULE_WITHOUT", "BEST_RULE_WITHOUT_HELP",
    "score_shown", "overall_score_line", "OVERALL_SCORE_HELP",
    "runner_up_line", "tie_equal", "MEASURED_WAITING", "waiting_list",
    "MOVE_TO_NOT_SCORED_HELP", "move_to_not_scored_help",
    "never_coming_warning", "EDIT_PAST_FOLD", "result_view_waiting",
    "NEXT_MAKE_A_ROUND", "SETUP_FIRST_LINE", "setup_first_line",
    "MEASUREMENT_GOAL_CAPTION", "MEASUREMENT_GOAL_HELP", "best_repeats_line",
    "FILL_TO_TOTAL_IMPORT_ALIASES", "rest_needs_batch_size",
    "import_limits_not_numbers", "import_spreadsheet_formula",
    "open_round_lost", "YES_MOVE_TO_NOT_SCORED", "FOLD_METHOD",
    "WELCOME_REVIEW_STEP", "review_round_label", "REVIEW_ROUND_HELP",
    "PLOT_BO", "PLOT_BO_MODEL_FREE", "plot_point_name", "Q2_TITLE",
    "Q2_X_TITLE", "round_tick", "STORY_ROUND_AVERAGE", "Q5_TITLE",
    "own_source", "ENTERED_ROUND_CAPTION", "OFF_BY_TITLE",
    "back_to_batch_label", "PANEL_SCORE_TITLE", "REPLAY_PREV", "REPLAY_NEXT",
    "REPLAY_PLAY", "REPLAY_STOP", "REPLAY_BACK", "REPLAY_EARLIER",
    "REPLAY_LATEST", "replay_label", "replay_to", "REPLAY_STEP_TEXT",
    "replay_play_help", "tied_names", "rounds_text", "review_headline",
    "REVIEW_EACH_FORMULATION", "review_each", "review_top_line",
    "REVIEW_SCORE_CAPTION", "review_score_help", "review_score_title_help",
    "review_cost_example", "review_targets_title", "REVIEW_PANEL_MEDIAN",
    "REVIEW_MEASURED", "review_targets_axis", "REVIEW_KEY_TARGET",
    "REVIEW_KEY_ON", "REVIEW_KEY_NO_TARGET", "REVIEW_HIGHER", "REVIEW_LOWER",
    "review_target_value", "REVIEW_TOP_COUNT", "review_top_rule",
    "review_amounts_title", "review_amounts_help", "review_amounts_linked",
    "REVIEW_ALLOWED", "review_tried", "review_top_key", "review_best_key",
    "REVIEW_AT_UPPER", "REVIEW_AT_LOWER", "review_limit_help",
    "start_round_label", "REVIEW_REPLAY_HELP", "limit_definition",
    "method_definitions",
]


# ------------------------------------------------------------------ #
# Concepts
# ------------------------------------------------------------------ #
ROUND = "ronda"
ROUND_CAP = "Ronda"
FORMULATION = "formulación"
FORMULATION_CAP = "Formulación"

BATCH_SIZE_NOUN = "tamaño de lote"
BATCH_SIZE_NAME = "Tamaño de lote"

INGREDIENT = "ingrediente"
PROCESS_SETTING = "parámetro de proceso"
LIMIT = "límite"
MEASUREMENT = "medición"
ROW = "fila"

NOTE = "Nota"

NOT_SCORED = "Sin puntuar"


# Private helpers for Spanish plurals and lists.
def _es_n(n, one, many):
    """'1 formulación' / '3 formulaciones'."""
    return f"{n} {one}" if n == 1 else f"{n} {many}"


def _es_plural(word):
    """The plural of one of our own nouns: 'formulación' → 'formulaciones',
    'límite' → 'límites', 'luz' → 'luces', and the first word of a noun
    with a complement ('parámetro de proceso' → 'parámetros de proceso')."""
    head, sep, tail = word.partition(" de ")
    if sep:
        return _es_plural(head) + sep + tail
    last = word[-1:].lower()
    if last in "aeiouáéó":
        return word + "s"
    if last == "z":
        return word[:-1] + "ces"
    # A consonant takes -es, and an accent on the last syllable is no
    # longer needed once the word has one more ('medición' → 'mediciones').
    stressed = re.search(r"[áéíóú](?=[^aeiouáéíóú]*$)", word)
    if stressed:
        i = stressed.start()
        word = word[:i] + "aeiou"["áéíóú".index(word[i])] + word[i + 1:]
    return word + "es"


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {_es_plural(word)}"


def _es_join(items, word="y"):
    """'a, b y c' (or 'a, b o c' with word="o"). "y" turns to "e" before
    the i sound (i-, hi-, but not hia-/hie-/hio-/hiu-); "o" turns to "u"
    before o-/ho-. The one list joiner of this module."""
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    last = items[-1]
    low = last.strip().lower()
    if (word == "y" and low.startswith(("i", "í", "hi", "hí"))
            and not low.startswith(("hia", "hie", "hio", "hiu"))):
        word = "e"
    elif word == "o" and low.startswith(("o", "ó", "ho", "hó")):
        word = "u"
    return ", ".join(items[:-1]) + f" {word} " + last


# ------------------------------------------------------------------ #
# Shell
# ------------------------------------------------------------------ #
APP_TITLE = "Food Optimizer"

STARTING_APP = f"Iniciando {APP_TITLE}. Espera mientras se carga la aplicación."

TAB_SETUP = "1 · Configurar"
TAB_BATCH_NAME = f"Preparar una {ROUND}"
TAB_BATCH = f"2 · {TAB_BATCH_NAME}"
TAB_RESULTS = "3 · Resultados"

COPY_KEPT = ("Antes se guarda una copia. Para recuperarla, usa Copias "
             "guardadas en la barra lateral.")

NAME_RULE = "Hasta 64 caracteres. Empieza con una letra o un número."
_NAME_EXTRA = " _.-"


def name_reserved(name):
    return f"“{name}” es un nombre reservado por Windows. Elige otro."


def name_not_allowed(name):
    # Spec §19: any accented letter or ñ gets the plain "sin acentos ni ñ".
    if len(name) > 64:
        return f"Acorta el nombre a 64 caracteres; tiene {len(name)}."
    def ok(c):
        return c.isascii() and (c.isalnum() or c in _NAME_EXTRA)
    accented = any(c.isalpha() and not c.isascii() for c in name)
    no_accents = " Escríbelo sin acentos ni ñ."
    if not (name[0].isascii() and name[0].isalnum()):
        return ("Empieza el nombre con una letra o un número."
                + (no_accents if accented else ""))
    bad = "".join(dict.fromkeys(c for c in name if not ok(c)))
    if bad:
        shown = " ".join(f"“{c}”" for c in bad)
        if accented:
            return f"Quita {shown} del nombre." + no_accents
        return (f"Quita {shown} del nombre. Usa letras, números, espacios, "
                "puntos, guiones o guiones bajos.")
    return NAME_RULE
NAME_EMPTY = "Escribe primero un nombre de proyecto."


# ------------------------------------------------------------------ #
# ui_helpers
# ------------------------------------------------------------------ #
YES_CONTINUE = "Sí, continuar"
CANCEL = "Cancelar"

NEED_A_VARIABLE = "Añade al menos un ingrediente o parámetro de proceso."
NEED_A_MEASUREMENT = "Añade al menos una medición."

YOUR_RANGE = "tu rango"
ALLOWED_AMOUNTS = "sus cantidades permitidas"


def value_outside(value_text, what, reach_text):
    return f"{value_text} está fuera de {what} ({reach_text})."
AMOUNTS_YOU_ALLOWED = "las cantidades que permitiste"
# Must name the same words as LOWEST_/HIGHEST_MEASURABLE_LABEL (defined later).
WIDEN_RANGE_HINT = (" Comprueba el valor o ajusta el Mínimo de la escala o el "
                    "Máximo de la escala en Configurar.")
# Compared (lower-cased) with the unit a reader typed; same length as English.
SCORE_WORD_UNITS = ("puntuación", "puntuaciones", "punto", "puntos", "ptos",
                    "valoración")


def outside_scale(name, value_text, range_text, above=True):
    fix = (f"sube el {HIGHEST_MEASURABLE_LABEL}" if above
           else f"baja el {LOWEST_MEASURABLE_LABEL}")
    return (f"{name} {value_text} está fuera de {range_text}. Corrígelo o "
            f"{fix} en Configurar.")


SMALLER_TOTAL_HINT = (f"Imprime con un {BATCH_SIZE_NOUN} menor o amplíalas "
                      "en Configurar.")
SMALLER_TOTAL_OR_LIMIT_HINT = (f"Imprime con un {BATCH_SIZE_NOUN} menor o "
                               "cambia el límite en Configurar.")


def scaled_limit_caution(total_text, limit_text):
    return (f"Con {total_text}, no se cumple el {LIMIT} {limit_text}. "
            + SMALLER_TOTAL_OR_LIMIT_HINT)


def scaled_amounts_note(total_text, factor_text, size_text):
    return (f"Para {total_text} — cada cantidad es {factor_text} × la que "
            f"indicaste por cada {size_text}.")


def scaled_amounts_caution(total_text, names_text="", n_outside=0, n_total=0):
    who = (names_text if names_text
           else f"{n_outside} de {n_total} {INGREDIENT}s")
    goes = "superan" if (n_outside > 1 or not names_text) else "supera"
    return (f"Con {total_text}, {who} {goes} {AMOUNTS_YOU_ALLOWED}. "
            + SMALLER_TOTAL_HINT)


def saved_line(when):
    # `when` may carry a date ("12 Sep 14:32"), so no "a las".
    return (f"Guardado automáticamente ({when}) en este "
            f"{'PC' if on_windows() else 'Mac'}")


def best_moved(before, after):
    return (f"La formulación con mayor puntuación ha pasado de la "
            f"{FORMULATION_CAP} {before} a la {FORMULATION_CAP} {after}.")


# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
# Each language's own name, the same as in English.
LANGUAGE_LINK_TO_SPANISH = "Español"
LANGUAGE_LINK_TO_ENGLISH = "English"

PROJECTS_HEADER = "Proyectos"

NEW_PROJECT_NAME_LABEL = "Nombre del proyecto nuevo"
NEW_PROJECT_PLACEHOLDER = "p. ej., Galleta de avena v2"
CREATE_PROJECT = "Crear proyecto"


def name_taken(name):
    return (f"Ya existe un proyecto llamado {name}. Ábrelo desde "
            f"{OPEN_PROJECT_LABEL} o elige otro nombre.")


def name_used_by_copy(name, suffix=None):
    if suffix:
        return (f"Los nombres que terminan en {suffix} están reservados para "
                "las copias guardadas. Elige otro nombre.")
    return f"Ya hay una copia guardada llamada {name}. Elige otro nombre."


OPEN_PROJECT_LABEL = "Abrir proyecto"

OPEN_YOGURT_LABEL = "Probar el piloto de yogur"
OPEN_YOGURT_CAPTION = "Datos reales de cata; muestra resultados y la Revisión."
OPEN_YOGURT_HELP = (
    "Un piloto real de tipo yogur: 15 formulaciones puntuadas y la Ronda 6 "
    "preparada, a la espera de sus resultados.")
SEE_EXAMPLE_SETUP_LABEL = "Abrir el ejemplo de la hamburguesa"
SEE_EXAMPLE_SETUP_CAPTION = "Valores ilustrativos; muestra cálculos y premezclas."
SAMPLES_HEADING = "**Ejemplos**"
NEW_PROJECT_FOLD = "Proyecto nuevo"
BURGER_PROVENANCE_CAPTION = "Ejemplo de configuración; valores ilustrativos, sin resultados."
BURGER_PROVENANCE_HELP = (
    "Todas las cantidades, propiedades, límites y objetivos de este ejemplo "
    "son ilustrativos, no medidos. Muestra filas calculadas (el agua de "
    "hidratación como 2,2 × las proteínas texturizadas, el agua como el "
    "resto), premezclas, un parámetro de proceso, registros y un total por "
    "formulación. No tiene resultados; el piloto de yogur sí los tiene.")
BURGER_PROVENANCE_CAPTION_USED = "Ejemplo de configuración; valores ilustrativos."
BURGER_PROVENANCE_HELP_USED = (
    "Todas las cantidades, propiedades, límites y objetivos de este ejemplo "
    "son ilustrativos, no medidos. Muestra filas calculadas (el agua de "
    "hidratación como 2,2 × las proteínas texturizadas, el agua como el "
    "resto), premezclas, un parámetro de proceso, registros y un total por "
    "formulación.")
BURGER_NO_RESULTS = "Sin resultados: este ejemplo solo muestra la configuración."
MORE_SETTINGS_EXPANDER = "Preparación y registros"
def sample_provenance_caption(n_scored):
    return (f"Datos reales de cata; "
            f"{_es_n(n_scored, 'formulación puntuada', 'formulaciones puntuadas')}.")


SAMPLE_PROVENANCE_CAPTION = sample_provenance_caption(15)
_SAMPLE_PROVENANCE_FACTS = (
    "Las Rondas 1–2 fueron un conjunto inicial aleatorio generado por el "
    "motor; las Rondas 3–10 las eligió una versión anterior de este motor. "
    "Los límites son los del propio piloto: el Mínimo y el Máximo de cada "
    "ingrediente, y su total entre 97,6905 y 98,6905 g por cada 100 g. El "
    "aislado de proteína de soja (1 %) y el fosfato tricálcico (0,31 %) "
    "estaban fijos en todas las formulaciones, así que no aparecen. Cada "
    "resultado es la mediana de un panel entrenado de cinco personas, sin "
    "repeticiones. Cada formulación se mezcló, se coció a 90 °C durante "
    "8 min y se enfrió. El presupuesto era fijo: 10 rondas de 3")
# "Yogurt pilot - all 10 Rounds" is a sample project's name: stays English.
SAMPLE_PROVENANCE_HELP = (_SAMPLE_PROVENANCE_FACTS
                          + " (las Rondas 7–10 están en Yogurt pilot - all 10 Rounds).")
SAMPLE_PROVENANCE_HELP_ALL10 = _SAMPLE_PROVENANCE_FACTS + "."


def no_such_field(name):
    return f"{name} no es un campo de registro disponible."


ALSO_RECORD_LABEL = "Registros adicionales (opcional)"
ALSO_RECORD_HELP = ("Estas opciones añaden campos en la aplicación o en el "
                    "libro: Proveedor y SKU de cada ingrediente, en la tabla "
                    "Ingredientes; números de lote en Preparar una ronda; tus "
                    "propios campos para cada formulación o cada "
                    "ingrediente. Los valores guardados se conservan al "
                    "desactivar una opción.")
RECORD_FIELD_LABELS = {
    'vendor': "Proveedor",
    'sku': "SKU",
    'lot': "Lote",
    'actual': "Cantidades reales",
}


METHOD_LABEL = "Método de preparación"
METHOD_HELP = ("Pasos comunes a todas las formulaciones o pruebas. Se incluye "
               "en la hoja Resumen de la ronda del libro. Los cambios se guardan "
               "al salir de este campo.")
METHOD_PLACEHOLDER = ("p. ej., Mezcla la base seca con el agua, 60 s. Añade "
                      "los aceites. Forma hamburguesas de 100 g.")
METHOD_SAVED = "Método guardado."
METHOD_CLEARED = "Método borrado."
METHOD_SHEET_HEADING = "Método — el mismo para todas las formulaciones"

PROJECT_LOAD_ERROR_SIDEBAR_NOTE = ("No se ha podido abrir este proyecto. "
                                   "Consulta la explicación en la pantalla principal.")

SAVED_COPIES_HEADING = "**Copias guardadas**"
SAVED_COPIES_CAPTION = "Incluye todos los ingredientes, formulaciones y resultados."
SAVED_COPIES_HELP = ("Una copia guardada incluye los ingredientes, las "
                     "mediciones y todas las formulaciones y resultados.")

COPY_UNAVAILABLE = ("No se puede guardar una copia mientras no se pueda leer "
                    "el archivo del proyecto.")
SAVE_A_COPY = "Guardar una copia de este proyecto"

OPEN_A_SAVED_COPY = "Abrir una copia guardada"
OPEN_SAVED_COPY_CAPTION = "Antes se copia el proyecto actual."
OPEN_SAVED_COPY_HELP = ("Una copia que guardaste tú o que la aplicación "
                        "guardó antes de un cambio. Antes se copia el "
                        "proyecto actual.")
CHECK_THIS_COPY = "Abrir esta copia"

SAFETY_COPIES_CAPTION = "Copias que hizo la aplicación antes de un cambio:"
SAFETY_COPY_REASONS = {
    'pre_edit': "Antes de una edición en Configurar",
    'pre_correction': "Antes de corregir una formulación registrada",
    'pre_delete': "Antes de una eliminación",
    'pre_restore': "Antes de abrir una copia guardada",
    'sample_reset': "Antes de reiniciar este ejemplo",
    'archived': "Antes de vaciar el contenido del proyecto",
    'deleted': "Antes de eliminar el proyecto",
    'pre_rewind': "Antes de un cambio en lo registrado",
    'pre_undo': "Antes de un cambio en lo registrado",
}
OPEN_SAFETY_COPY = "Abrir"


def older_copies_fold(n):
    return f"Copias anteriores ({n})"


def copies_by_day(day_text):
    return day_text


COPIES_TODAY = "Hoy"
COPIES_YESTERDAY = "Ayer"

# Spain's month abbreviations (RAE), with their full stop.
_ES_MONTHS = ("ene.", "feb.", "mar.", "abr.", "may.", "jun.", "jul.", "ago.",
              "sept.", "oct.", "nov.", "dic.")


def day_month(moment):
    return f"{moment.day} {_ES_MONTHS[moment.month - 1]}"


def date_shown(day):
    return f"{day:%d/%m/%Y}"
DELETE_OLD_COPIES = "Eliminar copias de más de una semana"


def delete_old_copies_question(n, many=True):
    what = f"{n} copias guardadas" if many else "1 copia guardada"
    return (f"¿Eliminar {what} de más de una semana? Se conservan las tres "
            "más recientes y todo lo de los últimos siete días. Las copias "
            "que descargaste tú no están en esta carpeta.")


def old_copies_deleted(n, many=True):
    return (f"{n} copias guardadas eliminadas." if many
            else "1 copia guardada eliminada.")


NO_OLD_COPIES = "Ninguna copia tiene más de una semana."


def copy_when(clock, today=True):
    return f"hoy, {clock}" if today else clock


def safety_copy_line(reason, when):
    return f"{reason} · {when}"


def prefilled_outside_caption(no):
    return (f"La {FORMULATION_CAP} {no} se preparó con cantidades fuera del "
            f"{LOWEST_LABEL} y el {HIGHEST_LABEL} actuales. Aun así, puedes "
            "añadirla tal como está.")


def copy_downloaded(file_name):
    return f"Guardado como '{file_name}'."
COPY_DAMAGED = "Esta copia está dañada y no se puede abrir."
NOT_A_COPY = "Este archivo no es una copia de Food Optimizer."
COPY_FROM_A_NEWER_VERSION = (
    "Esta copia se hizo con una versión más reciente de Food Optimizer. "
    "Actualiza la aplicación y vuelve a intentarlo.")


def _copy_subject(file):
    return f"**{file}**" if file else "Esta copia"


def copy_refused(file, reason):
    subject = _copy_subject(file)
    if reason == NOT_A_COPY:
        return f"{subject} no es una copia de Food Optimizer. Elige otro archivo."
    if reason == COPY_FROM_A_NEWER_VERSION:
        return (f"{subject} es de una versión más reciente de Food Optimizer. "
                "Actualiza la aplicación y vuelve a abrirla.")
    # A file name is "el archivo" (masculine); the bare subject is "la copia".
    damaged = "dañado" if file else "dañada"
    return (f"{subject} está {damaged} y no se puede abrir. Prueba con otra "
            "copia de tu carpeta FoodOptimizer.")


def copy_missing(file):
    return (f"{_copy_subject(file)} ya no está en tu carpeta FoodOptimizer. "
            "Elige otra copia.")


def open_saved_copy_warning(name, holds, project_name, held, open_text=""):
    lost = f"{open_text} " if open_text else ""
    return (f"Esta copia contiene **{name}**: " + _es_join(holds)
            + f". ¿Sustituir **{project_name}**, que tiene {held}? " + lost
            + COPY_KEPT)


YES_REPLACE = "Sí, sustituir"


def copy_apply_failed(file, project_name):
    subject = f"**{file}**" if file else "esta copia"
    return (f"No se ha podido abrir {subject} y {project_name} no ha "
            "cambiado. Prueba con otra copia.")


def copy_reason(archived):
    name = str(archived or "")
    for suffix, reason in SAFETY_COPY_REASONS.items():
        tail = f"_{suffix}"
        stem = name.rstrip("0123456789")
        if name.endswith(tail) or (stem != name and stem.endswith(tail + "_")):
            return reason
    return None


def copy_kept_line(archived):
    reason = copy_reason(archived)
    if reason is None:
        return "Hay una copia en Copias guardadas."
    return f"Hay una copia en Copias guardadas: {reason}."


def restored_flash(count_text, project_name, archived=None):
    # "Restaurado en X: 3 formulaciones…" avoids number agreement with count_text.
    text = f"Restaurado en {project_name}: {count_text}."
    if archived:
        text += " " + copy_kept_line(archived)
    return text


MANAGE_PROJECT = "Gestionar proyecto"

START_OVER_LABEL = "Vaciar el contenido del proyecto"
YES_START_OVER = "Sí, vaciar el contenido"

START_SAMPLE_OVER_LABEL = "Reiniciar este ejemplo"
YES_START_SAMPLE_OVER = "Sí, reiniciar"


def start_sample_over_warning(name):
    return (f"{name} vuelve a su estado original. Tu versión se conserva en "
            "Copias guardadas.")


def sample_restored(name):
    return f"{name} ha vuelto a su estado original. Tu versión está en Copias guardadas."


def start_over_warning(project_name, held_text=None):
    count = f"Incluye: {held_text}. " if held_text else ""
    return (f"¿Vaciar todos los ingredientes, parámetros de proceso, "
            f"mediciones y resultados de **{project_name}**? "
            + count + "El proyecto conserva su nombre. " + COPY_KEPT)


DELETE_PROJECT_LABEL = "Eliminar este proyecto"
YES_DELETE_IT = "Sí, eliminarlo"


def delete_project_warning(project_name, held_text=None):
    if held_text is None:
        return (f"¿Eliminar **{project_name}**? Aún no tiene formulaciones. "
                + COPY_KEPT)
    return f"¿Eliminar **{project_name}**, con {held_text}? " + COPY_KEPT


def copy_saved_as(archived):
    return copy_kept_line(archived)


def project_deleted_flash(name, archived=None):
    if archived:
        return f"Se ha eliminado {name}. Se guardó una copia como {archived}."
    return f"Se ha eliminado {name}."


OPEN_BUTTON = "Abrir"


# ------------------------------------------------------------------ #
# Welcome panel
# ------------------------------------------------------------------ #
WELCOME_TAGLINE = "Sugiere qué preparar a continuación a partir de tus resultados."
WELCOME_HEADER = "## Empieza con un ejemplo"
WELCOME_OWN_HEADER = "#### O crea tu propio proyecto"


def welcome_steps():
    return (
        "1. **Ponle nombre a un proyecto** en la barra lateral de la izquierda.\n"
        "2. **Configura** los ingredientes, las mediciones y los objetivos.\n"
        "3. **Genera formulaciones**, prepara cada una y registra tus mediciones.\n"
        + WELCOME_REVIEW_STEP
    )


DOWNLOAD_TEMPLATE = "Descargar la plantilla de ingredientes (Excel)"


# ------------------------------------------------------------------ #
# Load-error / save-error banners, discarded-round notice
# ------------------------------------------------------------------ #
def project_load_error_info(sample=False):
    start_over = START_SAMPLE_OVER_LABEL if sample else START_OVER_LABEL
    return (f"En la barra lateral, usa {MANAGE_PROJECT} › {OPEN_A_SAVED_COPY} "
            f"o {start_over}. Antes se copia el archivo dañado.")


SAVE_ERROR_WARNING = ("**No se ha guardado tu último cambio.** Guarda una "
                      "copia ahora y luego haz clic en Recargar el proyecto.")
SAVE_COPY_NOW = "Guardar una copia ahora"
RELOAD_PROJECT = "Recargar el proyecto"
PROJECT_RELOADED = "Proyecto recargado desde la última copia guardada."

# Fits "Se ha descartado la Ronda 2: <reason>."
SETUP_CHANGED_REASON = "ha cambiado tu configuración"


def batch_discarded_notice(no=None, reason=SETUP_CHANGED_REASON):
    who = f"la {ROUND_CAP} {no}" if no is not None else f"la {ROUND} abierta"
    return f"Se ha descartado {who}: {reason}. Genera una nueva."


YES_SAVE_AND_DISCARD = "Sí, guardar y descartar"


def saving_discards_round(no, held_text, own=0):
    line = f"Al guardar se descartará la {ROUND_CAP} {no}: {held_text}"
    if own:
        line += (", 1 de ellas añadida por ti" if own == 1
                 else f", {own} de ellas añadidas por ti")
    line += "."
    if own:
        line += (f" Una {FORMULATION} que añadiste se descarta con la {ROUND} "
                 "— un cambio de configuración puede invalidarla.")
    return line


def project_created(name):
    return f"Se ha creado {name}."


def project_opened(name):
    return f"Se ha abierto {name}."


YOGURT_SAMPLE_NAME = "el piloto de yogur"
BURGER_SAMPLE_NAME = "el ejemplo de la hamburguesa"


def sample_unreadable(name):
    return (f"Falta el archivo de la aplicación para {name} o está dañado. "
            "Vuelve a descargar Food Optimizer para sustituirlo.")


def sample_opened(what, added=0, files=0):
    parts = []
    if added:
        parts.append(_es_n(added, "proyecto", "proyectos"))
    if files:
        parts.append(_es_n(files, "archivo de resultados", "archivos de resultados"))
    if not parts:
        return f"Se ha abierto {what}."
    many = len(parts) > 1 or added > 1 or files > 1
    return (f"Se ha abierto {what} ({_es_join(parts)} "
            f"{'añadidos' if many else 'añadido'}).")


def batch_line_open(no, n):
    return f"{ROUND_CAP} {no} · {n} por registrar"


def batch_line_recorded(no):
    return f"{ROUND_CAP} {no} · Registrada"


# ------------------------------------------------------------------ #
# Tab 2 · Preparar una ronda
# ------------------------------------------------------------------ #
GENERATE_FORMULATIONS_DISABLED = "Generar formulaciones"
BACK_TO_SETUP = "Volver a Configurar"

GENERATING_SPINNER = "Eligiendo las siguientes formulaciones…"
GENERATE_FAILED = ("No se han podido crear formulaciones. Pide menos o amplía "
                   f"un {LIMIT} en Configurar.")


REPEAT_OF_FORMULATION = f"Repetición de la {FORMULATION_CAP}"


def repeat_of_formulation(no):
    return f"{REPEAT_OF_FORMULATION} {no}"


def batch_ready(no):
    return f"La {ROUND_CAP} {no} está lista. Siguiente paso: descarga el libro."


FORMULATIONS_TO_GENERATE = "Formulaciones que generar"


ADD_OWN_EXPANDER = f"Añadir una {FORMULATION} a esta {ROUND}"
ADD_OWN_NO_BATCH_CAPTION = "Genera primero para ver también sugerencias."
ADD_OWN_NO_BATCH_HELP = ("¿Quieres también las sugerencias de la aplicación? "
                         "Haz clic primero en Generar y luego añade las tuyas.")
OWN_NOTE_PLACEHOLDER = "p. ej., Repetición de la 4 con más sal"
ADD_TO_THIS_BATCH = f"Añadir a esta {ROUND}"
def enter_amounts_for(names_text, n=1, zero_allowed=True):
    if not zero_allowed:
        return f"Introduce una cantidad para {names_text}."
    which = "dejarlo fuera" if n == 1 else "dejar alguno fuera"
    return f"Introduce una cantidad para {names_text}; escribe 0 para {which}."
OWN_FORMULATION_NOTE = f"{FORMULATION_CAP} propia"


def own_formulation_added(no, batch_no):
    return f"{FORMULATION_CAP} {no} añadida a la {ROUND_CAP} {batch_no}."


def generate_button_label(n):
    return f"Generar {_es_n(n, FORMULATION, 'formulaciones')}"


HOW_CHOSEN_2 = ("Hasta que cinco formulaciones tengan resultados, las nuevas "
                "cubren las cantidades permitidas. Después, cada "
                f"{ROUND} se acerca más a tus objetivos.")


def first_formulations_caption(n=5):
    return f"Las primeras {n} formulaciones exploran las cantidades permitidas."


STEP_MAKE_HEADING = "##### Preparar las formulaciones"
STEP_PRINT_HEADING = "##### Descargar el libro"
STEP_RECORD_HEADING = "##### Registrar los resultados"


def make_these(no, n):
    return f"**{ROUND_CAP} {no} · Preparar {_es_n(n, FORMULATION, 'formulaciones')}**"


# Redefined further down (as in English); the later text is the one shown.
ONLY_OWN_FORMULATIONS_CAPTION = (
    f"Esta {ROUND} solo contiene tus propias formulaciones. Para tener también "
    "sugerencias de la aplicación, descártala y haz clic en Generar."
)


def batch_discarded_caption(numbers_text, many=True):
    if many:
        return f"Se han descartado las Formulaciones {numbers_text}."
    return f"Se ha descartado la {FORMULATION_CAP} {numbers_text}."


def change_text(name, delta, size):
    return f"{name} {'+' if delta > 0 else '−'}{size}"


SUGGESTION_CLOSE = "cerca de la mejor"
SUGGESTION_BALANCED = "equilibrada"
SUGGESTION_DIFFERENT = "explora"
SUGGESTION_SPREAD = "cubre las cantidades permitidas"
OWN_FORMULATION_KIND = f"tu propia {FORMULATION}"

COMPARED_WITH_ALLOWED = "Comparada con las cantidades permitidas"


def compared_with_column(best_no):
    return f"Comparada con la {FORMULATION_CAP} {best_no}"


def short_no(no):
    return f"F{int(no)}"


def _tied_names(nos):
    names = ", ".join(short_no(n) for n in nos)
    return names if len(nos) < 2 else f"{names} (empate)"


def improve_on_caption(nos):
    return f"Mejores opciones para superar a {_tied_names(nos)}."


def improve_on_help(nos):
    return (f"Elegidas por lo mucho que podrían mejorar {_tied_names(nos)}, "
            "según lo buenas que parecen y la incertidumbre del modelo.")


CHOSEN_IN_PILOT = "Elegidas por el motor en el piloto"
COVER_CAPTION = "Estas cubren tus cantidades permitidas."


def best_column(no, score_text):
    return f"La mejor hasta ahora ({short_no(no)} · {score_text})"


def best_tied_help(no, others):
    return (f"Se muestra {short_no(no)}, la primera preparada; empatada con "
            f"{_es_join(short_no(n) for n in others)}.")


LESS_TRIED = "Zona menos probada"


def less_tried_help(share_pct):
    return (f"{LESS_TRIED}: a más del {num(share_pct)} % del rango permitido "
            f"de un ingrediente respecto a todas las formulaciones preparadas "
            f"antes de esta {ROUND}.")


AT_UPPER_LIMIT = "en el límite superior"
AT_LOWER_LIMIT = "en el límite inferior"
TOTAL_ROW = "Total"   # the same word in Spanish


def total_row(lo_text=None, hi_text=None, unit=""):
    u = f" {unit}" if unit else ""
    if lo_text is not None and lo_text == hi_text:
        return f"{TOTAL_ROW} (fijado en {lo_text}{u})"
    if lo_text is not None and hi_text is not None:
        return f"{TOTAL_ROW} (permitido {lo_text}–{hi_text}{u})"
    if hi_text is not None:
        return f"{TOTAL_ROW} (permitido hasta {hi_text}{u})"
    if lo_text is not None:
        return f"{TOTAL_ROW} (permitido desde {lo_text}{u})"
    return f"{TOTAL_ROW} ({unit})" if unit else TOTAL_ROW


def compare_row_header(unit=None):
    return f"Ingrediente ({unit})" if unit else "Ingrediente o parámetro de proceso"


def compare_key_more(no):
    return f"Más que {short_no(no)}"


def compare_key_less(no):
    return f"Menos que {short_no(no)}"


def compare_key_plain(pct):
    # "Plain" = a cell with no colour.
    return f"Sin color: cambio inferior al {num(pct)} % de su rango"


def compare_key_help(no, pct, row="ingredient"):
    # `row` is an internal value from ui_batch ("ingredient" or "setting").
    what = {"ingredient": "ese ingrediente",
            "setting": "ese parámetro"}.get(row, f"ese {row}")
    return (f"Naranja: más que {short_no(no)} en al menos un {num(pct)} % del "
            f"rango permitido de {what} (Mínimo–Máximo); morado: menos en la "
            "misma medida.")


def compared_with_line(column, cell):
    return f"{column}: {cell}"


def compared_with_cell(kind, changes=""):
    head = kind[:1].upper() + kind[1:]
    return f"{head} · {changes}" if changes else head


def near_copy_prefix(no, names_text):
    return (f"Casi igual que la {FORMULATION_CAP} {no}, aún "
            f"{waiting_for(names_text)}. ")


NEEDS_ONE_UNIT = (f"Para preparar cada {FORMULATION} con un {BATCH_SIZE_NOUN}, "
                  f"todos los {INGREDIENT}s necesitan la misma unidad.")


def batch_size_label(unit):
    return f"{BATCH_SIZE_NAME} ({unit})" if unit else BATCH_SIZE_NAME


TOTAL_LABEL = "Total"   # the same word in Spanish


def total_column(unit):
    return f"{TOTAL_LABEL} ({unit})" if unit else TOTAL_LABEL


def batch_size_help(unit=""):
    return (f"Cada {FORMULATION} de esta {ROUND} suma esta cantidad. Si la "
            "cambias, las cantidades se recalculan a ese tamaño; la columna "
            f"{total_column(unit)} de la tabla lo muestra.")
BATCH_SIZE_EMPTY_HELP = f"Déjalo vacío para mantener el total propio de cada {FORMULATION}."
BATCH_SIZE_PLACEHOLDER = "p. ej., 100"

NO_BATCH_SIZE_OF_ITS_OWN = "Opcional: escala todas las formulaciones a un tamaño de lote."


def total_mismatch_caption(no, made_text, total_text):
    return (f"La {FORMULATION_CAP} {no} suma {made_text}, no el "
            f"{BATCH_SIZE_NOUN} de {total_text}.")


def sheets_show_total_caption(total_text):
    return f"Las hojas muestran cada {FORMULATION} preparada para {total_text}."


GENERATE_DIFFERENT_BATCH = f"Descartar esta {ROUND} y volver a generar"
FORMULATIONS_SAVED_NEW_WORKBOOK = "Formulaciones guardadas. Descarga un libro nuevo."


def regenerate_warning(no, numbers_text, next_no, many=True):
    word = "las Formulaciones" if many else f"la {FORMULATION_CAP}"
    return (f"¿Descartar la {ROUND_CAP} {no} y {word} {numbers_text}? Las "
            f"nuevas formulaciones empiezan en la {FORMULATION_CAP} {next_no}.")


YES_DISCARD = "Sí, descartar"

RECORDED_FALLBACK = "Registrada"


NOT_MEASURED = "sin medir"


def waiting_for(names_text=""):
    return f"a la espera de {names_text or 'resultados'}"


DOES_NOT_APPLY = "—"   # a symbol: the same in both languages


def not_measured_tail(names_text):
    return f" · {names_text} {NOT_MEASURED}"


def recorded_line_partial(line, names_text):
    tail = not_measured_tail(names_text)
    return f"{line}{tail}" if line else tail.lstrip(" ·").lstrip()


def recorded_line_note(line, note):
    return f"{line} · Nota: {note}" if line else f"Nota: {note}"


def formulation_heading(no):
    return f"**{FORMULATION_CAP} {no}**"


def nothing_to_save(n):
    if n == 1:
        return (f"Esta {FORMULATION} está marcada como {NOT_SCORED}. "
                "Desmárcala e introduce resultados para guardar.")
    return (f"Las {n} formulaciones están marcadas como {NOT_SCORED}. "
            "Desmarca una e introduce resultados para guardar.")
ENTER_A_MEASUREMENT = "Introduce al menos un resultado."
SAVE_RESULTS = "Guardar resultados"


def complete_counter(complete_n, kept_n):
    return f"{complete_n} de {kept_n} completas"


def not_scored_counter_suffix(n):
    return f" · {n} sin puntuar"


def partly_filled_suffix(n):
    return f" · {_es_n(n, 'rellenada en parte', 'rellenadas en parte')}"


def could_not_save(e):
    return f"No se han podido guardar estos resultados: {e}"


def not_scored_with_note(note):
    return f"{NOT_SCORED} · {note}"


def note_reason(note):
    # Stored notes carry the English marker (stored values stay English).
    import wording
    markers = (NOT_SCORED, wording.EN.NOT_SCORED)
    text = str(note or "").strip()
    for marker in markers:
        prefix = f"{marker} · "
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return "" if text in markers else text


def batch_recorded_flash(no):
    return f"{ROUND_CAP} {no} registrada."


UPLOAD_EXPANDER = "O subir los resultados desde un archivo"
UPLOAD_HELP_CAPTION = "Sube el libro con los resultados rellenados."
UPLOAD_HELP_DETAIL = (
    "Introduce los resultados en la hoja Resultados del libro descargado "
    "arriba y súbelo aquí. Las formulaciones se emparejan por su número."
)
UPLOAD_SHEETS_ARE_BACK_CAPTION = "Sube aquí el libro completado."
UPLOAD_SHEETS_ARE_BACK_HELP = ("Sube aquí el libro completado. La aplicación "
                               "importa lo que haya en las celdas de entrada.")
UPLOAD_RESULTS_FILE = "Subir resultados (Excel o CSV)"
DOWNLOAD_ROUND6_RESULTS = "Descargar los resultados de la Ronda 6 del piloto"
CHECK_THIS_FILE = "Comprobar este archivo"
def file_unreadable(name):
    return (f"No se ha podido leer {name or 'este archivo'}. Sube el libro "
            "descargado arriba.")


def upload_found_caption(found_n, total_n, names_text):
    return (f"Hay resultados para {found_n} de "
            f"{_es_n(total_n, FORMULATION, 'formulaciones')}: {names_text}.")


SAVE_UPLOADED_RESULTS = "Guardar los resultados subidos"
UPLOAD_PREVIEW_CAPTION = "Comprueba los valores importados antes de guardar."


def upload_partial_flash(parsed_n, total_n, batch_no, left_n):
    return (f"Se han registrado {parsed_n} de {total_n} formulaciones en la "
            f"{ROUND_CAP} {batch_no} · {left_n} por registrar.")


# ------------------------------------------------------------------ #
# Tab 1 · Configurar (ui_setup.py).
# ------------------------------------------------------------------ #
KIND_INGREDIENT = "Ingrediente"
KIND_SETTING = "Parámetro de proceso"


def setting_unit_hint(rows):
    if len(rows) == 1:
        name, unit = rows[0]
        return f"{name} está en {unit}: ¿cambiar {TYPE_LABEL} a {KIND_SETTING}?"
    names = ", ".join(name for name, _ in rows)
    return (f"{names}: unidades de tiempo o temperatura. ¿Cambiar "
            f"{TYPE_LABEL} a {KIND_SETTING}?")

GOAL_LABELS = {
    "max": "Preferir valores más altos",
    "min": "Preferir valores más bajos",
    "target": "Valor objetivo",
}


def target_value(value):
    return f"Objetivo {num(float(value))}"


def range_text(low, high):
    return f"{num(float(low))} a {num(float(high))}"


def span_text(low_text, high_text):
    return f"{low_text} a {high_text}"


LIMIT_KEPT = (f"Las formulaciones ya preparadas se conservan. La próxima "
              f"{ROUND} respetará este límite.")
NO_FORMULATION_FITS_LIMIT = "Ninguna formulación que hayas preparado cumple este límite."


def unscaled_tail(batch_no):
    return (f"La {ROUND_CAP} {batch_no} conserva sus cantidades: tus "
            "ingredientes ya no comparten una unidad.")

HOW_IT_WORKS = [
    "Los ingredientes y los parámetros son lo que la aplicación hace variar. Las "
    "mediciones y sus metas, lo que persigue.",
    "El peso en la puntuación indica cuánto cuenta cada medición, sobre 100. "
    "La proximidad indica lo cerca que está un resultado de su meta, de 0 a 1.",
    HOW_CHOSEN_2,
    "Las formulaciones generadas cumplen los límites que fijes. Una "
    "formulación propia se registra tal y como la introdujiste.",
    f"Cada sugerencia muestra su cambio respecto a la mejor hasta ahora. Una "
    f"alejada de cualquier {FORMULATION} preparada se marca como {LESS_TRIED}.",
]

HOW_CLOSENESS_HEADING = "**Cómo se calcula la proximidad**"
HOW_CLOSENESS = [
    "Preferir valores más altos: proximidad = (medido − mínimo) ÷ (máximo − "
    "mínimo), así que el extremo superior de tu rango puntúa 1 y el inferior, 0.",
    "Preferir valores más bajos: lo contrario — el extremo inferior de tu "
    "rango puntúa 1 y el superior, 0.",
    "Valor objetivo: la proximidad es 1 en el objetivo y baja de forma "
    "uniforme con la distancia, un punto por cada rango completo; la "
    "puntuación más baja depende de lo lejos que esté el objetivo de los "
    "extremos de tu rango. Por ese suelo, una medición con objetivo puede "
    "influir en la puntuación menos de lo que sugiere su peso.",
    "La aplicación aprende una única puntuación global, así que cambiar un "
    "peso, una meta o un rango vuelve a puntuar todas las formulaciones "
    "anteriores.",
    "Una formulación propia cuenta como cualquier otra. Volver a preparar la "
    "mejor enseña a la aplicación cuánto varían tus mediciones.",
]

VARIABLES_HEADER = "Ingredientes y parámetros de proceso"


def made_before_units_caption(unit):
    return (f"Estas cantidades se registraron antes de que existieran las "
            f"unidades, así que se leen como {unit}. Indica abajo la unidad "
            "correcta.")


UPLOAD_INGREDIENTS_EXPANDER = "Importar ingredientes"

NAME_LABEL = "Nombre"
TYPE_LABEL = "Tipo"
VARIABLE_TYPE_HELP = ("Los ingredientes se pesan en la formulación y cuentan "
                      "para su total. Los parámetros de proceso, como la "
                      "temperatura o el tiempo, se ajustan en el equipo.")
LOWEST_LABEL = "Mínimo"
HIGHEST_LABEL = "Máximo"
UNIT_LABEL = "Unidad"
BASELINE_LABEL = "Valor base"
BASELINE_HELP = ("Para una fila añadida cuando ya hay resultados: el valor que "
                 "usaron todas las formulaciones anteriores. Un parámetro de "
                 "proceso lo necesita. Un ingrediente en blanco no estaba en "
                 "ninguna.")
# Takes a list of names: "Guardado: X." avoids gender and number agreement.
def saved(name):
    return f"Guardado: {name}."
PROPERTY_BLANK_RULE = ("Vacío significa desconocido. Para una propiedad usada en "
                       "un límite, rellena el valor de cada ingrediente; pon 0 "
                       "solo si es cero.")
ADD_BASELINE_ERROR = (f"Introduce un {BASELINE_LABEL}: el valor usado en las "
                      "formulaciones ya preparadas.")


def added(name):
    return f"Añadido: {name}."


STATUS_LABEL = "Estado"


def fixed_status(amount_text):
    return f"Fijo en {amount_text}"


INGREDIENT_OR_SETTING_LABEL = "Ingrediente o parámetro de proceso"

VENDOR_LABEL = "Proveedor"
SKU_LABEL = "SKU"
VENDOR_HELP = 'Nombre del proveedor, incluido en el libro como referencia. No afecta a las sugerencias.'
SKU_HELP = 'Código de producto del proveedor, incluido junto al proveedor en el libro. No afecta a las sugerencias.'
COL_SHARE = "Peso en la puntuación"
SHARE_COLUMN = f"{COL_SHARE} (%)"
SHARE_HELP = 'Lo que aporta esta medición a la puntuación global. Cambiar un peso ajusta los demás para que sumen 100 %.'
SHARES_REBALANCED_CAPTION = "Pesos ajustados para sumar 100 %."


def shares_scaled(pairs_text):
    return f"Pesos escalados para sumar 100 %: {pairs_text}."


def share_adjusted_to(name, share_text):
    # "pasa a" avoids agreeing with a user-typed name of unknown gender.
    return f"{name} pasa a {share_text}"


def shares_rebalanced(named):
    return f"{named} para que los pesos sumen 100 %."

INGREDIENT_GRID_CAPTION = "Indica cada mínimo y máximo. Si coinciden, queda fijo."
INGREDIENT_GRID_HELP = (
    "Introduce las cantidades o los valores mínimos y máximos que explorar. "
    "Usa el mismo número en las dos celdas para mantener un valor fijo.")


DISCARD_CHANGES_BUTTON = "Descartar cambios"
PROPERTY_FIGURES_SET_ASIDE = (
    "Tus valores de propiedades sin guardar se han apartado porque los "
    "ingredientes cambiaron.")


def unsaved_grid_caption(heading):
    return f"{heading} — aún sin guardar."


def delete_rows_warning(names_text):
    return (f"¿Eliminar {names_text}? Las formulaciones posteriores conservan "
            "sus números. " + COPY_KEPT)


def only_a_setting_has(column):
    return f"Vacía {column} o cambia {TYPE_LABEL} a {KIND_SETTING}."


def only_an_ingredient_has(column):
    if column == MADE_AS_LABEL:
        return (f"Pon {column} en {PREMIX_MADE_AS_BOUGHT_IN} o cambia "
                f"{TYPE_LABEL} a {KIND_INGREDIENT}.")
    return f"Vacía {column} o cambia {TYPE_LABEL} a {KIND_INGREDIENT}."


NAME_REQUIRED_ERROR = "Introduce un nombre."
NUMBER_REQUIRED_ERROR = "Introduce un número."
SHARE_REQUIRED_ERROR = f"Introduce un {SHARE_COLUMN} mayor que 0."
TYPE_LOCKED_ERROR = ("El tipo no puede cambiar una vez registrados los "
                     "resultados. Elimina la fila y vuelve a añadirla.")


def _cell_text(text, limit=24):
    text = str(text).strip()
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def cells_need_numbers(blank=(), typed=()):
    if typed:
        column, text = typed[0]
        return f"Introduce un número en {column}, no “{_cell_text(text)}”."
    return f"Introduce {_es_join(blank)}."


def type_locked(kind):
    return (f"{TYPE_LABEL} sigue siendo {kind} una vez registrados los "
            "resultados. Elimina la fila y vuelve a añadirla.")


def share_not_above_zero(value):
    return f"{SHARE_COLUMN} es {num(float(value))}; introduce más de 0."


NAME_ON_TWO_ROWS = "Otra fila tiene este nombre; cambia el de una de las dos."


def name_on_two_rows(name):
    return f"{name} está en dos filas; cambia el nombre de una o elimínala."


def formulations_contain_none_of(names_text):
    return f"Las formulaciones ya preparadas no contienen {names_text}."


def formulations_contain_baseline(name, amount_text):
    return f"Las formulaciones ya preparadas contienen {amount_text} de {name}."


PROPERTIES_ROW_COLUMN = "Ingrediente"
PROPERTIES_NAME = "Propiedades"


def properties_grid_caption(per_100_already_said=False):
    basis = "" if per_100_already_said else ", por 100 g"
    return f"Valor de cada propiedad por ingrediente{basis}. " + PROPERTY_BLANK_RULE


SAVE_BUTTON = "Guardar"
SAVE_PROPERTIES_BUTTON = "Guardar cambios"
CLOSE_BUTTON = "Cerrar"
PROPERTIES_SAVED = "Propiedades guardadas."
DELETE_PROPERTY_PICK_LABEL = "Propiedad que eliminar"
DELETE_PROPERTY_POPOVER = "Eliminar una propiedad"


def property_not_a_number(name):
    return f"Introduce un número en {name} o déjalo vacío."


def no_such_ingredient(name):
    return f"No hay ningún ingrediente llamado {name}."


UNIT_REQUIRED_ERROR = f"Introduce una {UNIT_LABEL}, como g o ml."


def unit_changed(name, written, is_ingredient):
    if not written:
        return f"{name} se muestra sin unidad."
    if is_ingredient:
        return (f"{name} está ahora en {written}. Las cantidades que ya "
                "registraste no se han convertido: compruébalas.")
    return (f"{name} está ahora en {written}. Los valores que ya registraste "
            "no se han convertido: compruébalos.")


YES_DELETE = "Sí, eliminar"


def delete_button(name):
    return f"Eliminar {name}"


DELETE_VS_FIXING_CAPTION = ("Eliminarlo lo quita de todas las formulaciones "
                            "ya preparadas; poner la misma cantidad en Mínimo "
                            "y Máximo conserva los datos.")
DELETE_EVEN_IF_USED = "Eliminar aunque se haya usado"
DELETE_EVEN_IF_USED_CHECKBOX = f"{DELETE_EVEN_IF_USED} — también se eliminarán las cantidades registradas"


def deleted(name):
    return f"Eliminado: {name}."


REPLACE_INGREDIENTS_BUTTON = "Sustituir ingredientes"
LOAD_INGREDIENTS_BUTTON = "Cargar ingredientes"
INGREDIENTS_FILE_CAPTION = "Columnas: Nombre, Mínimo, Máximo; el resto, opcionales."
INGREDIENTS_FILE_HELP = ("Un archivo con las columnas Nombre, Mínimo, Máximo "
                         "y, si quieres, Unidad, Cálculo, Parte de, Preparación "
                         "y Composición (%). Las demás columnas numéricas se "
                         "convierten en propiedades a las que puedes poner "
                         "límites.")
UPLOAD_INGREDIENTS_FILE_LABEL = "Subir ingredientes (Excel o CSV)"


def blank_unit_cell_help(unit):
    return (f"Si dejas vacía la columna {UNIT_LABEL}, la aplicación la lee "
            f"como {unit}.")


def ingredients_file_unreadable(file_name):
    return (f"No se ha podido abrir {file_name}; sube la plantilla de "
            "ingredientes como .xlsx o .csv.")


FILE_UNREADABLE_RETRY = ("No se ha podido leer este archivo. Sube una hoja de "
                         "cálculo con una fila por ingrediente y vuelve a "
                         "intentarlo.")
FILE_ALREADY_LOADED_CAPTION = ("Este archivo ya está cargado. Elige otro para "
                               "sustituir la lista de ingredientes.")


def _es_is_one(text):
    """True for a count text such as '1 ingrediente'."""
    return str(text).strip().split(" ", 1)[0] == "1"


def loaded(what):
    return f"Se ha cargado {what}." if _es_is_one(what) else f"Se han cargado {what}."


def property_limit_removed(metric):
    return (f"Se ha eliminado el límite de {metric} porque los ingredientes "
            "ya no comparten una unidad.")


def no_longer_ingredients(names_text, many):
    return (f"{names_text} ya no son ingredientes" if many
            else f"{names_text} ya no es un ingrediente")


def quantity_limit_removed_missing(label, who):
    return f"Se ha eliminado el límite de {label} porque {who}."


def quantity_limit_removed_unit_mismatch(label):
    return (f"Se ha eliminado el límite de {label} porque esos ingredientes "
            "ya no comparten una unidad.")


ALL_INGREDIENTS_LABEL = "Todos los ingredientes"
ALL_INGREDIENTS_LOWER = "todos los ingredientes"

GOAL_LABEL = "Meta"
TARGET_LABEL = "Objetivo"
LOWEST_MEASURABLE_LABEL = "Mínimo de la escala"
HIGHEST_MEASURABLE_LABEL = "Máximo de la escala"
MEASUREMENT_EXISTS_ERROR = 'Esa medición ya existe. Edita su fila en Mediciones y objetivos para cambiarla.'


def name_differs_only_by_case(stored):
    return (f"{stored} ya existe. Usa esa grafía para cambiarlo o elige otro "
            "nombre.")
SAVE_CHANGES_BUTTON = "Guardar cambios"

RECALCULATED_SUFFIX = " Se han recalculado todas las puntuaciones globales."


def measurement_deleted(name):
    return f"Se ha eliminado {name}."


def typed_results_deleted(names_text, n, round_no, many=False):
    what = ("Se ha eliminado 1 resultado introducido" if n == 1
            else f"Se han eliminado {n} resultados introducidos")
    return (f"{what} de {names_text} en la {ROUND_CAP} {round_no}, junto con "
            f"{'las mediciones' if many else 'la medición'}. Los demás "
            "resultados introducidos se conservan.")


MEASUREMENTS_HEADER = "Mediciones y objetivos"
MEASUREMENT_COLUMN = "Medición"
RANGE_COLUMN = "Rango"


def delete_measurement_warning(names_text, many=False):
    return (f"¿Eliminar {names_text}? Todas las puntuaciones globales se "
            f"recalculan sin {'ellas' if many else 'ella'}. " + COPY_KEPT)


TARGETS_SOURCE_BUTTON = "Editar esta nota"
ADD_TARGETS_SOURCE_BUTTON = "Añadir de dónde salen los objetivos"
TARGETS_SOURCE_LABEL = "De dónde salen los objetivos"
TARGETS_SOURCE_PLACEHOLDER = "p. ej., Hamburguesa de referencia, panel de 8"


def targets_from_caption(text):
    return f"{TARGETS_SOURCE_LABEL}: {text}"


HOW_IT_WORKS_HEADING = "**Cómo funciona**"

ADD_PROPERTY_LABEL = "Propiedad nueva"
ADD_PROPERTY_PLACEHOLDER = "p. ej., Sodio mg por 100 g"
ADD_PROPERTY_BUTTON = "Añadir propiedad"


def property_added(name):
    return f"Se ha añadido {name}. Introduce su valor para cada ingrediente."


def delete_property_warning(name, limits_text):
    head = (f"¿Eliminar {name} junto con {limits_text}? " if limits_text
            else f"¿Eliminar {name}? ")
    return (head + "También se eliminarán sus valores guardados para cada "
            "ingrediente. " + COPY_KEPT)


def property_deleted(name, gone_text=""):
    return f"Se ha eliminado {name}.{gone_text}"


def limit_went_with_it(limits_text):
    said = "Eliminado" if _es_is_one(limits_text) else "Eliminados"
    return f" {said} con ella: {limits_text}."


FINISHED_PRODUCT_LIMIT_NAME = "Límite del producto terminado"
FINISHED_PRODUCT_LIMIT_HEADING = f"**{FINISHED_PRODUCT_LIMIT_NAME}**"


def per_100_caption(unit):
    return (f"Por 100 {unit} de formulación, a partir de las propiedades de "
            "tus ingredientes.")


INGREDIENT_PROPERTY_LABEL = "Propiedad"
NO_PROPERTIES_YET_CAPTION = "Añade una en Propiedades de los ingredientes, más abajo."
AT_LEAST_LABEL = "Como mínimo"
AT_MOST_LABEL = "Como máximo"


def per_100_box_label(label, unit):
    return f"{label} (por 100 {unit})"
NO_LIMIT_PLACEHOLDER = "Sin límite"
ADD_PROPERTY_LIMIT_BUTTON = "Añadir límite de propiedad"
ENTER_LOWEST_HIGHEST_ERROR = (f"Introduce un número en {AT_LEAST_LABEL}, en "
                              f"{AT_MOST_LABEL} o en ambos.")
LIMIT_BOUNDS_ORDER_ERROR = f"{AT_LEAST_LABEL} debe ser menor que {AT_MOST_LABEL}."


def limit_bounds_order(low, high):
    if float(low) == float(high):
        return (f"{AT_LEAST_LABEL} y {AT_MOST_LABEL} valen "
                f"{num(float(low))}; aumenta {AT_MOST_LABEL}.")
    return (f"{AT_LEAST_LABEL} {num(float(low))} es mayor que {AT_MOST_LABEL} "
            f"{num(float(high))}; intercámbialos.")


def limit_added_on(who):
    return f"Límite de {who} añadido."


def limit_gap_tail(name, many):
    return (f" · Faltan valores: {name}. Complétalos antes de generar formulaciones." if many
            else f" · Falta un valor: {name}. Complétalo antes de generar formulaciones.")


ADVANCED_EXPANDER = "Avanzado"

LIMITS_CAPTION = "Las formulaciones generadas cumplen estos límites."
LIMITS_HELP = ("Las formulaciones generadas cumplen los límites de esta lista. "
               "Una formulación propia se registra tal y como la "
               "introdujiste. Un límite se aplica a una cantidad que pesas o "
               "a una propiedad de tus ingredientes; las mediciones tienen "
               "metas y objetivos.")


def old_limit_basis_caption(unit):
    return f"Un límite antiguo se lee ahora por 100 {unit} de formulación."


def _bound_number(value):
    return decimal_mark(value) if isinstance(value, str) else num(value)


def at_least(value, unit=""):
    text = f"como mínimo {_bound_number(value)}"
    return f"{text} {unit}".rstrip() if unit else text


def at_most(value, unit=""):
    text = f"como máximo {_bound_number(value)}"
    return f"{text} {unit}".rstrip() if unit else text


DELETE_THIS_LIMIT = f"Eliminar este {LIMIT}"


def delete_limit_warning(who):
    return (f"¿Eliminar el {LIMIT} de {who}? La próxima {ROUND} ya no tendrá "
            "que cumplirlo. " + COPY_KEPT)


def limit_deleted(who):
    return (f"Límite de {who} eliminado. No se aplicará a las próximas "
            "sugerencias.")


LIMIT_ON_CHOSEN_INGREDIENTS_HEADING = "**Límite de los ingredientes elegidos**"
INGREDIENTS_TO_LIMIT_LABEL = "Ingredientes que limitar juntos"
ADD_INGREDIENT_LIMIT_BUTTON = "Añadir límite de ingredientes"


FORMULATION_TOTAL_NOUN = f"{BATCH_SIZE_NOUN} predeterminado"
FORMULATION_TOTAL_NAME = f"{BATCH_SIZE_NAME} predeterminado"
FORMULATION_TOTAL_LOWER = f"el {FORMULATION_TOTAL_NOUN}"
# Fits "Se ha descartado la Ronda 2: <reason>." like SETUP_CHANGED_REASON.
TOTAL_CHANGED_REASON = f"ha cambiado {FORMULATION_TOTAL_LOWER}"


def formulation_total_label(unit):
    return (f"{FORMULATION_TOTAL_NAME} ({unit})" if unit
            else FORMULATION_TOTAL_NAME)


FORMULATION_TOTAL_HELP = (f"Cada {FORMULATION} suma esta cantidad, salvo que "
                          f"una {ROUND} fije su propio {BATCH_SIZE_NOUN}.")
FORMULATION_TOTAL_PLACEHOLDER = "p. ej., 100"

def total_still_holds(total_text):
    return f"Cada {FORMULATION} sigue sumando {total_text}."


def formulation_total_row(total_text):
    return f"{FORMULATION_TOTAL_NAME} · {total_text} (fijado en Configurar)"


def round_stays_at(size_text):
    return f"La {ROUND} se queda en {size_text}."


def _stays(stays_text):
    return " " + round_stays_at(stays_text) if stays_text else ""


def batch_size_too_big(most_text, stays_text):
    return (f"{BATCH_SIZE_NAME}: introduce {most_text} o menos, lo máximo que "
            f"suman estos {INGREDIENT}s." + _stays(stays_text))


def batch_size_past_limits(most_text, stays_text):
    return (f"{BATCH_SIZE_NAME}: introduce {most_text} o menos, lo máximo que "
            "permiten tus límites." + _stays(stays_text))


def batch_size_under_limits(least_text, stays_text):
    return (f"{BATCH_SIZE_NAME}: introduce {least_text} o más, lo mínimo que "
            "exigen tus límites." + _stays(stays_text))


def batch_size_too_small(least_text, stays_text):
    return (f"{BATCH_SIZE_NAME}: introduce {least_text} o más, lo mínimo que "
            f"suman estos {INGREDIENT}s." + _stays(stays_text))


def batch_size_leaves_rest_below_zero(name, least_text, unit, stays_text):
    zero = f"0 {unit}".strip()
    return (f"{BATCH_SIZE_NAME}: introduce {least_text} o más, o {name} "
            f"quedará por debajo de {zero}." + _stays(stays_text))


def total_not_reachable_at_most(total_text, most_text,
                                noun=FORMULATION_TOTAL_NOUN):
    return (f"Estos {INGREDIENT}s suman como máximo {most_text}; introduce "
            f"{most_text} o menos, o aumenta un {HIGHEST_LABEL}.")


def total_not_reachable_at_least(total_text, least_text,
                                 noun=FORMULATION_TOTAL_NOUN):
    return (f"Estos {INGREDIENT}s suman como mínimo {least_text}; introduce "
            f"{least_text} o más, o reduce un {LOWEST_LABEL}.")


def limits_allow_at_most(most_text):
    return (f"Tus límites permiten como máximo {most_text}; introduce "
            f"{most_text} o menos, o cambia un límite.")


def limits_allow_at_least(least_text):
    return (f"Tus límites exigen como mínimo {least_text}; introduce "
            f"{least_text} o más, o cambia un límite.")


def total_not_reachable_at_all(total_text, noun=FORMULATION_TOTAL_NOUN):
    return f"Introduce un {noun} mayor que 0."


def no_formulation_meets_limits(total_text):
    return (f"Ninguna {FORMULATION} cumple todos los {LIMIT}s con "
            f"{total_text}. Amplía un {LIMIT} o las cantidades.")


def no_formulation_reaches_total(total_text):
    return (f"Ninguna {FORMULATION} suma {total_text} dentro de las "
            f"cantidades permitidas. Cambia {FORMULATION_TOTAL_LOWER} o "
            "amplía las cantidades.")


def round_uses_the_default_size(no, size_text, previous_no, previous_text):
    return (f"La {ROUND_CAP} {no} usa el {FORMULATION_TOTAL_NOUN}, "
            f"{size_text}. La {ROUND_CAP} {previous_no} era de {previous_text}.")


def fixed_amounts_do_not_add_up(made_text, total_text):
    return (f"Las cantidades fijas suman {made_text}, no {total_text}. Cambia "
            f"una, o el {FORMULATION_TOTAL_NOUN}, en Configurar.")


def fixing_breaks_the_total(total_text, lead=None):
    return (f"{lead or 'Fijarlos'} no deja ninguna {FORMULATION} con "
            f"{total_text}; cambia el {BATCH_SIZE_NOUN} o deja variar más "
            f"{INGREDIENT}s.")


def formulation_total_gone_unit(total_text):
    return (f"Se ha quitado el {FORMULATION_TOTAL_NOUN} de {total_text}: tus "
            "ingredientes ya no comparten una unidad.")


def formulation_total_gone_unreachable(total_text):
    return (f"Se ha quitado el {FORMULATION_TOTAL_NOUN} de {total_text}: las "
            "cantidades permitidas ya no pueden sumarlo.")


HOW_FORMULATIONS_CHOSEN_HEADING = "**Cómo se eligen las formulaciones**"
STANDARD_VS_EXPERT_CAPTION = (
    "La configuración recomendada sirve para la mayoría de los proyectos. Los "
    "controles personalizados son para modelado estadístico.")

HOW_FORMULATIONS_CHOSEN_LABEL = "Cómo se eligen las formulaciones"
STANDARD_DEFAULT_OPTION = "Configuración recomendada"
EXPERT_SELECTED_OPTION = "Configuración del modelo personalizada"
REVERT_TO_STANDARD_BUTTON = "Volver a la configuración estándar"
USING_DEFAULT_MODEL_SETTINGS = "Se usa la configuración predeterminada del modelo."
# Specialist terms: "kernel" and "prior" are what Spanish GP texts say.
KERNEL_LABEL = "Kernel"
LENGTHSCALE_PRIOR_LABEL = "Prior de la escala de longitud"
NOISE_LABEL = "Ruido"
ACQUISITION_LABEL = "Adquisición"
# Internal ids, checked against stored configs: never translated.
KERNEL_OPTIONS = ["matern52", "matern32", "rbf", "linear", "poly2"]
LENGTHSCALE_PRIOR_OPTIONS = ["default", "long", "short"]
NOISE_OPTIONS = ["default", "low", "fixed_tiny"]
ACQUISITION_OPTIONS = ["qlognei", "qlogei", "qucb"]
# What the dropdowns show; the stored value stays the id. Kernel and
# acquisition names are the specialist's own and read the same.
MODEL_OPTION_LABELS = {
    "matern52": "matern52", "matern32": "matern32", "rbf": "rbf",
    "linear": "lineal", "poly2": "poly2",
    "default": "predeterminado", "long": "larga", "short": "corta",
    "low": "bajo", "fixed_tiny": "mínimo fijo",
    "qlognei": "qlognei", "qlogei": "qlogei", "qucb": "qucb",
}
# "Escala" is feminine: the prior's own options agree with it.
LENGTHSCALE_PRIOR_OPTION_LABELS = {"default": "predeterminada", "long": "larga",
                                   "short": "corta"}
FIXED_TINY_NOISE_CAPTION = (
    f"Usa «{MODEL_OPTION_LABELS['fixed_tiny']}» solo para mediciones "
    "deterministas. Para paneles sensoriales, deja "
    f"«{MODEL_OPTION_LABELS['default']}» salvo que tu estudio requiera otra "
    "configuración.")
APPLY_EXPERT_SETTINGS_BUTTON = "Aplicar configuración experta"
MODEL_SETTINGS_UPDATED = "Configuración del modelo actualizada."
PASTE_EXPERT_SETTINGS_CHECKBOX = "O pegar la configuración experta como JSON"
EXPERT_SETTINGS_JSON_LABEL = "JSON de configuración experta"
APPLY_PASTED_SETTINGS_BUTTON = "Aplicar configuración pegada"


def invalid_json(e):
    line, column = getattr(e, "lineno", None), getattr(e, "colno", None)
    if line is not None and column is not None:
        return (f"La configuración deja de tener sentido en la línea {line}, "
                f"carácter {column}; comprueba ahí las comillas y las comas.")
    return "Pega la configuración entre llaves, como en el ejemplo del cuadro."


IN_USE_PREFIX = "En uso: "


# ------------------------------------------------------------------ #
# Tab 3 · Resultados (ui_results.py).
# ------------------------------------------------------------------ #
def round_results_heading(no):
    return f"Resultados de la {ROUND_CAP} {no}"


def _scale_text(low, high):
    return f"{num(float(low))}–{num(float(high))}"


def round_results_caption(scale=None, panel_size=None):
    if panel_size:
        head = f"Mediana del panel (n = {panel_size})"
        head += f", {_scale_text(*scale)}" if scale else ""
        return f"{head}."
    if scale:
        return f"Rango {_scale_text(*scale)}."
    return ""


ABOVE_TARGET = "Por encima del objetivo"
BELOW_TARGET = "Por debajo del objetivo"


def round_results_column(name, goal, target=None, unit="", scale=None):
    said = []
    if scale and not str(unit).startswith("/"):
        said.append(_scale_text(*scale))
    if unit:
        said.append(str(unit))
    head = f"{name} ({', '.join(said)})" if said else name
    if goal == "target" and target is not None:
        return f"{head} · {target_value(target)}"
    if goal == "max":
        return f"{head} · {SCORE_GOAL_HIGHER}"
    if goal == "min":
        return f"{head} · {SCORE_GOAL_LOWER}"
    return head


NEW_BEST = "nueva mejor"
NEW_BEST_TIED = "nueva mejor (empate)"


def round_results_row_label(short, best=False, tied=False):
    if not best:
        return short
    return f"{short} · {NEW_BEST_TIED if tied else NEW_BEST}"


SCORE_WORKED_OUT_FOLD = "Cómo se calcula la puntuación"
SCORE_WORKED_OUT_PICK = FORMULATION_CAP


def score_point_line(span=None):
    if span is None:
        return (f"Cada unidad de desviación cuesta 1/({HIGHEST_MEASURABLE_LABEL} − "
                f"{LOWEST_MEASURABLE_LABEL}) de su peso.")
    return f"Cada unidad de desviación cuesta 1/{num(float(span))} de su peso."


SCORE_ATTRIBUTE_COLUMN = MEASUREMENT_COLUMN
SCORE_RATING_COLUMN = "Medido"
SCORE_TARGET_COLUMN = "Meta"
SCORE_SHARE_COLUMN = "Peso en la puntuación"
SCORE_POINTS_COLUMN = "Puntos obtenidos"
SCORE_GOAL_HIGHER = "Cuanto más alto, mejor"
SCORE_GOAL_LOWER = "Cuanto más bajo, mejor"


def complete_results_caption(compared=True):
    if compared:
        return "“—”: puntuada sin esa medición."
    return "“—”: puntuada sin esa medición, igual que la mejor hasta ahora."


def complete_results_help(compared=True):
    tail = (", así que no compite por ser la mejor hasta ahora." if compared
            else "; hasta que una formulación tenga todas las mediciones, la "
                 "mejor hasta ahora también se puntúa sin ella.")
    return ("Una formulación cuenta cuando tiene todos sus resultados; “—” "
            "significa que se puntúa sin esa medición" + tail)


NO_COMPLETE_FORMULATION = "Ninguna formulación tiene aún todos sus resultados."


OVERALL_SCORE_LOWER = "puntuación global"


def batch_recorded_progress(no, before, now):
    return (f"{ROUND_CAP} {no} registrada · Mejor {OVERALL_SCORE_LOWER} "
            f"{score_shown(before)} → {score_shown(now)}")


def batch_recorded_no_improvement(no):
    return (f"{ROUND_CAP} {no} registrada · Mejor {OVERALL_SCORE_LOWER} "
            "sin cambios.")


MEASURED_COLUMN = "Medido"
OFF_BY_COLUMN = "Desviación"

CHANGE_SETUP_FROM_RESULTS_BUTTON = "Cambiar mediciones o ingredientes"


def change_setup_from_results(settings_only=False):
    return ("Cambiar mediciones o parámetros" if settings_only
            else CHANGE_SETUP_FROM_RESULTS_BUTTON)
AMOUNTS_TO_MAKE_IT_HEADING = "**Cantidades para prepararla**"


def amounts_to_make_it_heading(total_text=""):
    return (f"**Cantidades para prepararla ({total_text})**" if total_text
            else AMOUNTS_TO_MAKE_IT_HEADING)
AMOUNT_COLUMN = "Cantidad"
NOT_USED_PREFIX = "Sin usar: "


def scored_without_tail(names_text):
    return f" · puntuada sin {names_text}" if names_text else ""


ALL_FORMULATIONS_HEADING = "**Todas las formulaciones**"
SORT_LABEL = "Ordenar"
SORT_BEST_FIRST = "Mejores primero"
SORT_NEWEST_FIRST = "Más recientes primero"
SORT_BATCH_ORDER = f"Orden de {ROUND}"
SORT_OPTIONS = [SORT_BEST_FIRST, SORT_NEWEST_FIRST, SORT_BATCH_ORDER]
SHOW_AMOUNTS_TOGGLE = "Mostrar cantidades"
DOWNLOAD_ALL_FORMULATIONS_BUTTON = "Descargar todas las formulaciones (Excel)"
DOWNLOAD_ALL_FORMULATIONS_HELP = (
    "Incluye formulaciones, mediciones y configuración del proyecto, además "
    "de los números de lote guardados o los registros adicionales. Incluye "
    "las formulaciones marcadas como Sin puntuar."
)


CORRECT_A_FORMULATION_HEADING = f"##### Corregir una {FORMULATION}"
SCORE_A_FORMULATION_HEADING = f"##### Puntuar una {FORMULATION}"
CORRECT_WHICH_LABEL = f"{FORMULATION_CAP} que corregir"
CHOOSE_A_FORMULATION_PLACEHOLDER = f"Elige una {FORMULATION}"


def no_formulation_to_correct_caption():
    return f"Aún no hay ninguna {FORMULATION} que corregir."


NOT_SCORED_CAN_BE_SCORED_CAPTION = "Aquí puedes puntuar las formulaciones sin puntuar."
CORRECTION_CAPTION = ("Cambia solo lo que esté mal. Lo que no toques se queda "
                      "como se registró.")
SAVE_CORRECTION_BUTTON = "Guardar corrección"
SAVE_RESULT_BUTTON = "Guardar resultado"


def _waiting_tail(waiting):
    return "" if waiting is None else f" · {waiting_for(waiting)}"


def formulation_scored(no, waiting=None):
    return f"{FORMULATION_CAP} {no} puntuada{_waiting_tail(waiting)}."


def formulation_unchanged(no):
    return f"{FORMULATION_CAP} {no} sin cambios."


def formulation_corrected(no, waiting=None):
    return f"{FORMULATION_CAP} {no} corregida{_waiting_tail(waiting)}."


def formulation_corrected_not_scored(no, names_text):
    return f"{FORMULATION_CAP} {no} corregida · {not_scored_missing(names_text)}."


def saved_waiting(numbers, names_text):
    numbers = list(numbers)
    said = "guardada" if len(numbers) == 1 else "guardadas"
    return f"{formulations_span(numbers)} {said}{_waiting_tail(names_text)}."


def overall_score_waiting(names_text):
    return f"{OVERALL_SCORE_COLUMN} {waiting_for(names_text)}."


def not_scored_missing(names_text):
    return f"{NOT_SCORED}{not_measured_tail(names_text)}" if names_text else NOT_SCORED


def saved_not_scored(no, names_text):
    return f"{FORMULATION_CAP} {no} guardada · {not_scored_missing(names_text)}."


def save_missing(names_text):
    return f"Guardar {names_text}"


MOVE_TO_NOT_SCORED = f"Mover a {NOT_SCORED}"
WAIT_AGAIN = "Volver a esperar sus resultados"


def moved_to_not_scored(no):
    return f"{FORMULATION_CAP} {no} movida a {NOT_SCORED}."


def waiting_again(no, names_text):
    return f"{FORMULATION_CAP} {no} vuelve a estar {waiting_for(names_text)}."


def formulation_has_all_results(no):
    return f"La {FORMULATION_CAP} {no} ya tiene todos sus resultados."


START_NEXT_BATCH = f"Empezar la siguiente {ROUND}"

NO_RESULTS_YET = "Aún no hay resultados."
OVERALL_SCORE_COLUMN = "Puntuación global"
BEST_SO_FAR_COLUMN = "La mejor hasta ahora"
DATE_RECORDED_COLUMN = "Fecha de registro"


def batch_open_record_first_caption():
    return f"Registra o descarta primero la {ROUND} abierta."


DELETE_FORMULATIONS_HEADING = "##### Eliminar formulaciones"
FORMULATIONS_TO_DELETE_LABEL = "Formulaciones que eliminar"
CHOOSE_MANY_PLACEHOLDER = "Elige una o más"
WHOLE_BATCH_LABEL = f"Seleccionar una {ROUND} entera para eliminarla"
CHOOSE_A_BATCH_PLACEHOLDER = f"Elige una {ROUND}"


def no_formulation_to_delete_caption():
    return f"Aún no hay ninguna {FORMULATION} que eliminar."


def delete_formulation_button(no):
    return f"Eliminar {FORMULATION_CAP} {no}"


def delete_formulations_button(numbers_text, n):
    if n > 3:
        return f"Eliminar {n} formulaciones"
    return f"Eliminar Formulaciones {numbers_text}"


def delete_formulation_warning(no):
    return (f"¿Eliminar la {FORMULATION_CAP} {no}? Las formulaciones "
            "posteriores conservan sus números. " + COPY_KEPT)


def delete_formulations_warning(numbers_text):
    return (f"¿Eliminar las Formulaciones {numbers_text}? Las formulaciones "
            "posteriores conservan sus números. " + COPY_KEPT)


def formulation_deleted(no):
    return f"{FORMULATION_CAP} {no} eliminada. " + COPY_KEPT


def formulations_deleted(numbers_text):
    return f"Formulaciones {numbers_text} eliminadas. " + COPY_KEPT


ADD_PAST_FORMULATION_LABEL = f"Añadir una {FORMULATION} anterior"
ADD_PAST_FORMULATION_HEADING = "##### " + ADD_PAST_FORMULATION_LABEL
TYPE_IT_IN = "Introducirla a mano"
UPLOAD_A_FILE = "Subir un archivo"
IMPORTED_NOTE = "Preparada antes"
ENGINE_PICK_NOTE = "Elegida por el motor"
ADD_THIS_FORMULATION = f"Registrar esta {FORMULATION}"


def formulation_added(no):
    return f"{FORMULATION_CAP} {no} registrada."


EXTRA_COLUMNS_IGNORED = " Las columnas adicionales se ignoran."


def import_columns_caption(names_text):
    return (f"Una fila por cada {FORMULATION} que ya hayas preparado. Las "
            f"columnas deben llamarse exactamente así: {names_text}."
            + EXTRA_COLUMNS_IGNORED)


def import_columns_caption_empty():
    return (f"Una fila por cada {FORMULATION} que ya hayas preparado. Añade "
            "primero ingredientes y mediciones; las columnas deben llamarse "
            "exactamente como ellos.")


UPLOAD_FORMULATIONS_FILE_LABEL = "Subir formulaciones (Excel o CSV)"


def missing_columns(names_text, n=1):
    return sheet_missing_columns(names_text, n)


def blank_amount_columns(names_text):
    return f"Rellena las celdas vacías de {names_text}; escribe 0 si no se usa."


def past_file_unreadable(name):
    return (f"No se ha podido leer {name or 'este archivo'}. Sube una hoja de "
            f"cálculo con una fila por {FORMULATION}.")


IMPORT_ALL_ROWS_BUTTON = "Registrar todas las filas"


def row_error(position, problem):
    return f"Fila {position}: {problem}"


def named_row_error(name, problem):
    if name and str(problem).startswith(f"{name} "):
        return problem
    return f"{name}: {_es_after_colon(problem)}"


# Imperatives that start a refusal: lowered after "Butter:".
_ES_LOWERED_VERBS = ("Introduce", "Indica", "Elige", "Escribe", "Usa", "Haz",
                     "Pon", "Elimina", "Añade", "Selecciona", "Da", "Aumenta",
                     "Reduce", "Intercambia", "Cambia", "Acorta", "Empieza",
                     "Rellena", "Completa", "Abre", "Mueve", "Deja", "Mantén",
                     "Guarda", "Vacía", "Quita", "Amplía", "Sube", "Baja",
                     "Fija", "Define", "Corrige", "Revisa", "Comprueba")


def _es_after_colon(problem):
    text = str(problem)
    first = text.split(" ", 1)[0]
    return text[0].lower() + text[1:] if first in _ES_LOWERED_VERBS else text


NEW_GRID_ROW = "La fila nueva"


def stopped_at_row(row_no, failure):
    return f"Detenido en la fila {row_no}: {failure}"


def rows_before_saved(rows_text):
    if _es_is_one(rows_text):
        return " La fila anterior se registró."
    return f" Las {rows_text} anteriores se registraron."


def imported(text):
    return (f"Se ha registrado {text}." if _es_is_one(text)
            else f"Se han registrado {text}.")


def rows_with_nothing_measured(rows_text, many):
    return (f" {rows_text} no tenían mediciones, así que no se registraron."
            if many
            else f" {rows_text} no tenía mediciones, así que no se registró.")


SET_UP_THIS_PROJECT_BUTTON = "Configurar este proyecto"
MAKE_YOUR_FIRST_BATCH_BUTTON = "Generar tus primeras formulaciones"
ADD_MEASUREMENT_RESCORE_INFO = ("Añade una medición en Configurar para volver "
                                "a puntuar estas formulaciones. No se ha "
                                "perdido nada de lo registrado.")


DOWNLOAD_BATCH_SHEETS = f"Descargar las hojas de la {ROUND} (Excel)"

TICK_COLUMN = "Marca"
# Column header, not a calculation: "del" reads naturally here.
PERCENT_COLUMN = f"% del {BATCH_SIZE_NOUN}"

SETTINGS_SHEET_HEADING = "Parámetros"


def settings_step_note(steps_text):
    return f"Los parámetros se ajustan en pasos de {steps_text}."
MEASUREMENTS_SHEET_HEADING = "Mediciones"
LIMITS_SHEET_HEADING = "Límites"
# English adds "s" to FINISHED_PRODUCT_LIMIT_NAME; Spanish pluralises its first word.
PROPERTY_LIMITS_SHEET_HEADING = FINISHED_PRODUCT_LIMIT_NAME.replace("Límite", "Límites", 1)
SHEET_NONE = "Ninguno"
SHEET_GOAL_SEPARATOR = " · "
TICK_BOX = "☐"
NOT_SCORED_CHECKBOX_SHEET = NOT_SCORED

SHEET_WRITE_IN_NOTE = ("Escribe lo que has medido. Si no lo has puntuado, "
                       f"marca la casilla {NOT_SCORED}.")

RECORDED_AMOUNTS = "Cantidades registradas"
TICKED_BOX = "☒"
MADE_BY_FOOTER = "Preparado por ____ el ____"

SUMMARY_TICK_NOTE = (f"Una casilla {NOT_SCORED} marcada prevalece sobre los "
                     "números escritos en esa columna.")


def lots_are_on_the_round_sheet(batch_no):
    return f"{LOTS_SHEET}: en la hoja {batch_sheet_name(batch_no)}."

# "formulación" + "es" would lose the accent, so the plural is written out.
ALL_FORMULATIONS_SHEET = "Todas las formulaciones"
SET_UP_SHEET = "Configuración"
INGREDIENTS_SHEET = "Ingredientes"


def summary_title(batch_no, project_name, made_on, total_text=""):
    line = (f"{batch_sheet_name(batch_no)} · {project_name} · "
            f"Impreso el {made_on}")
    return f"{line} · {BATCH_SIZE_NAME} {total_text}" if total_text else line


def batch_sheet_name(batch_no):
    return f"{ROUND_CAP} {batch_no}"


def formulation_sheet_name(no):
    return f"{FORMULATION_CAP} {no}"


def sheet_title(no, batch_no, project_name):
    return f"{FORMULATION_CAP} {no} · {ROUND_CAP} {batch_no} · {project_name}"


def sheet_measurement_label(label, goal):
    return f"{label}{SHEET_GOAL_SEPARATOR}{goal}"


def workbook_note_without_numbers(no):
    return (f"La {FORMULATION_CAP} {no} tiene una nota pero ningún número. "
            f"Marca {NOT_SCORED} para registrarla o rellena los números.")


def workbook_measurement_missing(name, sheet_name):
    return (f"No se ha encontrado {name} en la hoja {sheet_name}. Mantén "
            "las etiquetas de fila que escribió la aplicación.")


def workbook_file_name(project_name, batch_no):
    return f"{project_name} - {batch_sheet_name(batch_no)}.xlsx"


def all_formulations_file_name(project_name):
    return f"{project_name} - {ALL_FORMULATIONS_SHEET.lower()}.xlsx"


INGREDIENTS_TEMPLATE_FILE_NAME = "plantilla_ingredientes.xlsx"

WORKBOOK_UNREADABLE = ("No se ha podido leer este archivo como libro. Sube "
                       f"el que has descargado para esta {ROUND}.")


def workbook_unreadable(file_name):
    if not file_name:
        return WORKBOOK_UNREADABLE
    return (f"{file_name} no es un libro. Sube el que has descargado para "
            f"esta {ROUND}.")


def workbook_sheet_missing(wanted):
    return (f"Este libro no tiene la hoja {wanted}. Sube el libro "
            f"descargado para la {wanted}.")


def workbook_no_formulations(wanted):
    return (f"La hoja {wanted} no tiene columnas de formulación. Sube el "
            f"archivo que has descargado de esta {ROUND}.")


def workbook_nothing_filled_in(sheet):
    return (f"No hay nada rellenado en la hoja {sheet}. Introduce un "
            f"resultado o marca {NOT_SCORED}.")


def limit_fixed_rows_break(what, names_text, many=False):
    # "tener una cantidad fija" avoids guessing each ingredient's gender.
    return (f"Ninguna formulación puede cumplir un límite de {what} mientras "
            f"{names_text} {'tengan' if many else 'tenga'} una cantidad fija. "
            f"Cambia el límite o {'dales' if many else 'dale'} un "
            f"{LOWEST_LABEL} y un {HIGHEST_LABEL} distintos.")


def fixed_rows_tail(names_text):
    return f"Con cantidad fija: {names_text}."


FORMULA_LABEL = "Cálculo"

CALCULATED_ROW_HAS_NO_BASELINE = (f"Vacía {BASELINE_LABEL} o vacía "
                                  f"{FORMULA_LABEL}.")

FORMULA_IN_RANGE = "cálculo"
WORKED_OUT = "calculado"
CALCULATED_RANGE = "Calculado"
RULE_GUIDE_LABEL = "Ayuda para cálculos"
INGREDIENT_MIN_HELP = "Cantidad mínima que la aplicación puede sugerir. Completar hasta el total también respeta este mínimo."
INGREDIENT_MAX_HELP = "Cantidad máxima que la aplicación puede sugerir. Completar hasta el total también respeta este máximo."
MEASUREMENT_MIN_HELP = "Extremo inferior de la escala de medición con la que se puntúan y comprueban los resultados. No es un objetivo."
MEASUREMENT_MAX_HELP = "Extremo superior de la escala de medición con la que se puntúan y comprueban los resultados. Amplía la escala si un resultado real queda fuera de ella; las puntuaciones se recalcularán."
# Legacy spelling read back from older English files; never shown.
OLD_VARIABLE_BLEND_MODE = "ingredients varied separately"

REST_TOKEN = "resto"
FILL_TO_TOTAL = "Completar hasta el total"


LIMIT_KIND_LABEL = "El límite es"
LIMIT_KIND_AT_LEAST = "Como mínimo"
LIMIT_KIND_AT_MOST = "Como máximo"
LIMIT_KIND_BETWEEN = "Entre"
LIMIT_KIND_EXACTLY = "Exactamente"
LIMIT_KINDS = [LIMIT_KIND_AT_LEAST, LIMIT_KIND_AT_MOST, LIMIT_KIND_BETWEEN,
               LIMIT_KIND_EXACTLY]
LIMIT_WRITTEN_AS_LABEL = "Expresar como"
LIMIT_NUMBER_NEEDED_ERROR = "Introduce un número para este límite."
PERCENT_OF_BATCH_SIZE_UNIT = f"% del {FORMULATION_TOTAL_NOUN}"

# The example is calculation syntax: built-in words "% de" and "tamaño de lote".
EXACTLY_ONE_INGREDIENT = (
    f"Para un solo ingrediente, da a la fila el mismo {LOWEST_LABEL} y "
    f"{HIGHEST_LABEL} en la tabla, o escríbela como un {FORMULA_IN_RANGE} "
    f"como = 1,5 % de {BATCH_SIZE_NOUN}.")


def exactly_one_ingredient(name):
    return (f"Para fijar {name} en una sola cantidad, dale el mismo "
            f"{LOWEST_LABEL} y {HIGHEST_LABEL} en la tabla.")


def limit_number_needed(kind):
    if kind == LIMIT_KIND_BETWEEN:
        return ENTER_LOWEST_HIGHEST_ERROR
    return f"Introduce un número en {kind}."


def limit_on_worked_out_rows(names_text, many=False):
    if many:
        return (f"{names_text} se calculan; limita en su lugar los "
                f"{INGREDIENT}s que usan sus {FORMULA_IN_RANGE}s.")
    return (f"{names_text} se calcula; limita en su lugar los {INGREDIENT}s "
            f"que usa su {FORMULA_IN_RANGE}.")


def exactly(value):
    return f"exactamente {num(value)}"


def limit_exactly_row(who, amount_text):
    return f"{who}: exactamente {amount_text}"


def limit_percent_row(who, percent_text, grams_text, size_text=""):
    tail = (f"{grams_text} con el valor predeterminado de {size_text}"
            if size_text else grams_text)
    return (f"{who}: {percent_text} del {FORMULATION_TOTAL_NOUN} ({tail})")


def premix_limit_row(name, low_pct, high_pct, grams_text, size_text=""):
    if low_pct is not None and high_pct is not None:
        percent_text = f"{range_text(low_pct, high_pct)} %"
    elif low_pct is not None:
        percent_text = f"{at_least(low_pct)} %"
    else:
        percent_text = f"{at_most(high_pct)} %"
    tail = (f"{grams_text} con el valor predeterminado de {size_text}"
            if size_text else grams_text)
    return (f"{name} representa {percent_text} del {FORMULATION_TOTAL_NOUN} "
            f"({tail})")


def percent_limits_rebased(size_text):
    return (f"Los límites expresados como % del {FORMULATION_TOTAL_NOUN} "
            f"ahora se calculan a partir de {size_text}.")


def percent_limit_removed(who):
    return (f"Se ha eliminado el límite de {who}: era un % del "
            f"{FORMULATION_TOTAL_NOUN} y ya no hay ninguno.")


def quantity_limit_removed_percent_unreachable(label, size_text):
    return (f"Se ha eliminado el límite de {label}: un "
            f"{FORMULATION_TOTAL_NOUN} de {size_text} ya no puede alcanzarlo.")


LOT_COLUMN = "Lote"
ACTUAL_COLUMN = "Real"


def upload_amounts_total(number, planned, actual):
    return (f"{TOTAL_LABEL} de la {FORMULATION_CAP} {number}: "
            f"{planned} impresos, {actual} reales.")

SHEET_RETURN_PATH = (f"Después, sube este archivo en la aplicación: "
                     f"{TAB_BATCH} → {UPLOAD_EXPANDER}.")
SHEET_IS_A_RECORD = "Esta hoja es un registro. La aplicación no la vuelve a leer."


def write_in_note(columns):
    return (f"Escribe solo en las celdas recuadradas: {', '.join(columns)}. "
            + SHEET_RETURN_PATH)


MADE_BY_COLUMN = "Preparado por"


def summary_write_in_note(lot=True):
    columns = [MEASUREMENT_COLUMN, NOT_SCORED, NOTE]
    if lot:
        columns.append(LOT_COLUMN)
    columns.append(MADE_BY_COLUMN)
    return write_in_note(columns)


def sheet_write_in_note(actual_head=ACTUAL_COLUMN, weighs=True):
    columns = [TICK_COLUMN] if weighs else []
    if actual_head:
        columns.append(actual_head)
    columns += [MEASURED_COLUMN, NOT_SCORED, NOTE, MADE_BY_COLUMN]
    return write_in_note(columns)


AMOUNTS_AS_WEIGHED = "Cantidades reales"


def amounts_as_weighed_note(note):
    text = str(note or "").strip()
    return f"{AMOUNTS_AS_WEIGHED} · {text}" if text else AMOUNTS_AS_WEIGHED


def workbook_actual_below_zero(number, name):
    return (f"{FORMULATION_CAP} {number}: la celda {ACTUAL_COLUMN} de "
            f"{name} es menor que 0. Escribe lo que has pesado.")


def workbook_actual_not_a_number(number, name):
    return (f"{FORMULATION_CAP} {number}: la celda {ACTUAL_COLUMN} de "
            f"{name} no es un número. Escribe lo que has pesado o déjala "
            "vacía.")


LOTS_SHEET = "Lotes"


def name_taken_by_variable(name, category):
    kind = ("un ingrediente" if category == 'ingredient'
            else "un parámetro de proceso")
    return f"{name} ya es el nombre de {kind}. Elige otro nombre."


def name_taken_by_measurement(name):
    return f"{name} ya es el nombre de una medición. Elige otro nombre."


def name_taken_by_property(name):
    return f"{name} ya es una propiedad de este proyecto."


def name_taken_by(name, what):
    return f"{name} ya existe como {what}."


def reserved_name_message(name):
    # Adding "s" makes no Spanish plural for many names; a number always works.
    return (f"{name} es un nombre de columna que usa Food Optimizer; elige "
            f"otro, como {name} 2.")


def reserved_name_short(name):
    return (f"{name} es un nombre de columna que usa Food Optimizer; elige "
            "otro.")


def name_is_a_variable(name):
    return (f"{name} ya es el nombre de un ingrediente o parámetro de "
            "proceso. Elige otro nombre para la medición.")


MEASUREMENT_NAME_REQUIRED = "El nombre de la medición no puede estar vacío."


def score_function_line(terms, ceiling):
    return (f"{OVERALL_SCORE_COLUMN} = {terms}. Una {FORMULATION} que cumple "
            f"todas las metas obtiene {num(ceiling)}.")


def score_term(share_text, name):
    return f"{share_text} × proximidad de {name}"


def formulation_measurement(number, name):
    return f"{FORMULATION_CAP} {number}: {name}"


LAST_VARYING_ROW_ERROR = (
    f"No se puede eliminar el último {INGREDIENT} o parámetro que aún puede "
    f"variar. Antes, da a otro un {LOWEST_LABEL} y un {HIGHEST_LABEL} "
    "distintos.")
AMOUNTS_MISSING_DELETE_ERROR = (
    "Algunos resultados se registraron sin sus cantidades, así que no se "
    "puede eliminar. Fíjalo en una sola cantidad.")


def amounts_missing_delete(name):
    return (f"No se puede eliminar {name}: algunos resultados se registraron "
            "sin sus cantidades. Fíjalo en una sola cantidad.")

LOWEST_ABOVE_HIGHEST_ERROR = "Mínimo no puede ser mayor que Máximo."
RANGE_ENDS_ERROR = f"{LOWEST_MEASURABLE_LABEL} debe ser menor que {HIGHEST_MEASURABLE_LABEL}."
TARGET_REQUIRED_ERROR = f"Introduce un {TARGET_LABEL} o cambia {GOAL_LABEL}."


def lowest_above_highest(low, high):
    return (f"{LOWEST_LABEL} {num(float(low))} es mayor que {HIGHEST_LABEL} "
            f"{num(float(high))}; intercámbialos.")


def lowest_below_zero(low):
    return (f"{LOWEST_LABEL} {num(float(low))} es menor que 0; las "
            "cantidades empiezan en 0.")


def scale_ends_error(low, high):
    if float(low) == float(high):
        return (f"{LOWEST_MEASURABLE_LABEL} y {HIGHEST_MEASURABLE_LABEL} "
                f"valen ambos {num(float(low))}; aumenta "
                f"{HIGHEST_MEASURABLE_LABEL}.")
    return (f"{LOWEST_MEASURABLE_LABEL} {num(float(low))} es mayor que "
            f"{HIGHEST_MEASURABLE_LABEL} {num(float(high))}; intercámbialos.")


def target_outside_message(target, low, high):
    return (f"{TARGET_LABEL} {num(target)} debe estar entre "
            f"{LOWEST_MEASURABLE_LABEL} {num(low)} y "
            f"{HIGHEST_MEASURABLE_LABEL} {num(high)}.")


def baseline_outside_message(value, low, high):
    return (f"{BASELINE_LABEL} {num(float(value))} debe estar entre "
            f"{LOWEST_LABEL} {num(low)} y {HIGHEST_LABEL} {num(high)}.")


# START_OVER_LABEL is the Manage project item English names here as a literal.
CANNOT_ADD_WITHOUT_AMOUNTS = (
    "Algunas formulaciones ya preparadas se registraron sin sus cantidades, así "
    f"que ahora no se puede añadir esto. Usa {START_OVER_LABEL} o vuelve a "
    "añadir esas formulaciones con sus cantidades.")
CANNOT_RELOAD_INGREDIENTS = (
    "No se pueden volver a cargar los ingredientes después de registrar "
    f"resultados. Usa {MANAGE_PROJECT} › {START_OVER_LABEL} o abre una "
    "copia guardada.")
BASELINE_REQUIRED_FOR_A_SETTING = (
    "Un parámetro de proceso añadido ahora necesita un valor base (el que se "
    "usó en todas las formulaciones ya preparadas) para que esas formulaciones "
    "se lean bien.")


def ingredients_file_missing_columns(named):
    many = ", " in named
    if many:
        return (f"Al archivo le faltan las columnas {named}. Añádelas o "
                "empieza desde la plantilla.")
    return (f"Al archivo le falta la columna {named}. Añádela o empieza "
            "desde la plantilla.")


def file_row_name_blank(row_no):
    return (f"{ROW.capitalize()} {row_no}: introduce un {NAME_LABEL} o "
            "elimina la fila.")


def file_row_duplicate_name(row_no, name):
    return (f"{ROW.capitalize()} {row_no}: {name} aparece dos veces; elimina "
            "una de las filas.")


def file_row_premix_in_premix(row_no, name):
    return (f"{ROW.capitalize()} {row_no}: {name} es una premezcla; vacía su "
            f"celda {PART_OF_LABEL}.")


def file_row_share_not_a_number(row_no, text):
    return (f"{ROW.capitalize()} {row_no}: "
            + cells_need_numbers(typed=[(PREMIX_SHARE_LABEL, text)]))


def file_row_reserved_name(row_no, name):
    return f"{ROW.capitalize()} {row_no}: {reserved_name_message(name)}"


def file_amounts_not_numbers(name, typed=()):
    if not typed:
        return named_row_error(name, f"Introduce números en {LOWEST_LABEL} y "
                                     f"{HIGHEST_LABEL}.")
    return named_row_error(name, cells_need_numbers(typed=typed))


def file_lowest_above_highest(name, low, high):
    return named_row_error(name, lowest_above_highest(low, high))


def file_lowest_below_zero(name, low):
    return named_row_error(name, lowest_below_zero(low))


SHEET_NEEDS_A_FORMULATION_COLUMN = (
    f"La hoja necesita una columna {FORMULATION_CAP} con los números de las "
    f"hojas de la {ROUND} que has descargado.")
SHEET_HAS_NO_ROWS = (f"El archivo no contiene ninguna {FORMULATION}. Añade "
                     f"una fila por {FORMULATION}.")


def sheet_missing_columns(named, n=1):
    if n == 1:
        return f"Añade una columna {named} y vuelve a subirlo."
    return f"Añade columnas para {named} y vuelve a subirlo."


def formulation_number_not_whole(raw):
    return (f"Columna {FORMULATION_CAP}: {raw} no es un número de "
            f"{FORMULATION}. Usa los números de las hojas.")


def formulation_not_in_round(number, round_no, holds):
    return (f"La {FORMULATION_CAP} {number} no está en la {ROUND_CAP} "
            f"{round_no}, que tiene {holds}. Comprueba su número.")


def formulation_twice_in_the_sheet(number):
    return (f"La {FORMULATION_CAP} {number} aparece dos veces en el archivo. "
            "Deja solo una.")


def formulation_value_not_a_number(number, name, value=""):
    shown = str(value).strip()
    if len(shown) > 30:
        shown = shown[:29] + "…"
    tail = f", no “{shown}”" if shown else ""
    return f"{FORMULATION_CAP} {number}: introduce un número para {name}{tail}."


def formulation_has_no_measurements(number):
    return (f"La {FORMULATION_CAP} {number} no tiene resultados. Rellénalos "
            f"o marca {NOT_SCORED}.")


def formulation_is_not_not_scored(number):
    return (f"La {FORMULATION_CAP} {number} no está pendiente de puntuar en "
            "este proyecto.")


def property_limits_need_a_mass_unit(unit, fix_sentence):
    return (f"Los límites de propiedades necesitan todos los {INGREDIENT}s en "
            f"una misma unidad; {fix_sentence}")


def limit_needs_one_unit(fix_sentence):
    return (f"Estos {INGREDIENT}s necesitan una misma unidad para un "
            f"{LIMIT}; {fix_sentence}")


EVERYTHING_IS_FIXED = (
    "Todas las filas son fijas. En Configurar, da a una un "
    f"{HIGHEST_LABEL} mayor que su {LOWEST_LABEL}.")
ADD_A_MEASUREMENT_FIRST = "Añade una medición en Configurar antes de guardar resultados."


def no_measurement_named(name):
    return f"No hay ninguna medición llamada {name}."


def no_variable_named(name):
    return f"No hay ningún ingrediente ni parámetro de proceso llamado {name}."


def no_ingredient_named(name):
    return f"No hay ningún {INGREDIENT} llamado {name}."


def no_property_named(name):
    return f"No hay ninguna propiedad llamada {name}."


def cannot_change(named):
    return f"No se puede cambiar {named}."


def delete_the_process_setting_instead(name):
    return (f"{name} es un parámetro de proceso. Quítalo en la tabla "
            f"{VARIABLES_HEADER}.")


def ingredient_was_used(name, numbers_text, many=False):
    word = "las Formulaciones" if many else f"la {FORMULATION_CAP}"
    return (f"{name} se usó en {word} {numbers_text}, así que no se puede "
            f"eliminar. Marca {DELETE_EVEN_IF_USED} para descartar esa "
            "información.")


def setting_took_several_values(name, count):
    return (f"{name} ha tomado {count} valores, así que no se puede eliminar. "
            f"Pon {LOWEST_LABEL} = {HIGHEST_LABEL} o marca "
            f"{DELETE_EVEN_IF_USED}.")


def limit_unreachable_above(what, most_text, lead=None):
    return (f"{lead or 'Fijar estas filas'} incumple el {LIMIT} de {what}: "
            f"solo se alcanza {most_text}; antes, relájalo.")


def limit_unreachable_below(what, least_text, lead=None):
    return (f"{lead or 'Fijar estas filas'} incumple el {LIMIT} de {what}: "
            f"nada baja de {least_text}; antes, relájalo.")


def limit_pinned_amounts_exceed(what, pinned_text, lead=None):
    amounts = ("las cantidades fijas" if lead is None
               else f"las cantidades de {LOWEST_LABEL}")
    return (f"{lead or 'Fijar estas filas'} incumple el {LIMIT} de {what}: "
            f"{amounts} suman {pinned_text}; antes, relájalo.")


def changing_rows(names_text):
    return f"Cambiar {names_text}"


LOOSEN_THE_LIMIT_FIRST = "Antes, relaja el límite."


def enter_in_this_unit(names_text, unit, instead_of=None):
    tail = "" if instead_of is None else f" en lugar de {instead_of}"
    return f"introduce {names_text} en {unit}{tail}{'.'}"


NO_UNIT = "sin unidad"


def per_amount_text(unit):
    return f"por 100 {unit}"


AN_INGREDIENT = f"un {INGREDIENT}"
A_PROCESS_SETTING = f"un {KIND_SETTING.lower()}"

AND_JOIN = " y "

ON_TARGET = "En el objetivo"


def off_by_high(size_text):
    return f"{size_text} por encima"


def off_by_low(size_text):
    return f"{size_text} por debajo"


def project_not_found(name):
    return (f"**{name}.pkl** ya no está en tu carpeta FoodOptimizer. Puede "
            "que se haya renombrado o eliminado.")


def project_file_damaged(name):
    return f"**{name}.pkl** está dañado y no se puede abrir."


def project_file_unreadable(name):
    return (f"**{name}.pkl** no se puede abrir: está dañado o es de una "
            "versión antigua de Food Optimizer.")


def project_file_locked(name):
    return (f"No se ha podido leer **{name}.pkl**. Cierra cualquier otro "
            "programa que lo esté usando y vuelve a abrir el proyecto.")


_DISK_TROUBLE = {
    'full': ("el disco está lleno", "Libera espacio y vuelve a intentarlo."),
    'read_only': ("la carpeta FoodOptimizer es de solo lectura",
                  "Permite cambios en ella en el Finder y vuelve a intentarlo."),
    'in_use': ("otro programa está usando su archivo",
               "Cierra ese programa y vuelve a intentarlo."),
}
_DISK_OTHER = ("no se ha podido escribir el archivo", "Vuelve a intentarlo.")


def _disk_trouble(cause):
    what, fix = _DISK_TROUBLE.get(cause, _DISK_OTHER)
    if cause == 'read_only' and on_windows():
        fix = fix.replace("Finder", "Explorador de archivos")
    return what, fix


def not_saved(name, cause=None):
    what, fix = _disk_trouble(cause)
    return f"{name} no se ha guardado: {what}. {fix}"


def nothing_changed(name, cause=None):
    what, fix = _disk_trouble(cause)
    return f"No ha cambiado nada en {name}: {what}. {fix}"


def copy_not_deleted(cause=None):
    what, fix = _disk_trouble(cause)
    if cause == 'in_use':
        what = "otro programa la está usando"
    return f"No se ha podido eliminar una copia antigua: {what}. {fix}"


def changed_elsewhere(name):
    return f"{name} se ha cambiado en otra ventana."


FORMULA_REST_ALONE = (f"Escribe {REST_TOKEN} solo; significa "
                      f"{FILL_TO_TOTAL}.")
FORMULA_TWO_AMOUNTS = "Multiplica una cantidad por un número, no por otra cantidad."
FORMULA_DIVIDE_BY_AMOUNT = "Divide entre un número, no entre una cantidad."
FORMULA_DIVIDE_BY_ZERO = "Divide entre un número distinto de 0."
FORMULA_UNREADABLE = ("Usa solo nombres, números, tamaño de lote, %, "
                      "paréntesis y + − × ÷.")
RULE_NEEDS_EQUALS = "Empieza el cálculo con =."
RULE_USES_ITS_OWN_ROW = "Quita de su cálculo el nombre de esta misma fila."
RULE_INGREDIENTS_ONLY_PREFIX = "Un cálculo puede usar ingredientes y tamaño de lote, no"


def rule_ingredients_only(name):
    return f"{RULE_INGREDIENTS_ONLY_PREFIX} {name}."


def formula_unknown_name(name):
    return f"No hay ningún ingrediente llamado {name}; comprueba cómo se escribe."


def formula_loop(chain):
    return f"Estos cálculos forman un círculo: {chain}. Cambia uno."


FORMULA_NEEDS_BATCH_SIZE = (
    f"Indica primero {FORMULATION_TOTAL_NAME} en {MORE_SETTINGS_EXPANDER} o "
    f"introduce {LOWEST_LABEL} y {HIGHEST_LABEL}.")
PERCENT_NEEDS_BATCH_SIZE = (
    f"Indica {FORMULATION_TOTAL_NAME} en {MORE_SETTINGS_EXPANDER} para "
    "limitar por porcentaje.")


def formula_below_zero(name, unit):
    zero = f"0 {unit}".strip()
    return (f"{name} queda por debajo de {zero} con cualquier combinación de "
            f"las cantidades permitidas. Amplía una cantidad o cambia su "
            f"{FORMULA_IN_RANGE}.")


def balance_would_go_negative(name, size_text, least_text, unit="",
                              noun=None, floor_text=None):
    zero = f"0 {unit}".strip() if floor_text is None else floor_text
    return (f"{(noun or FORMULATION_TOTAL_NOUN).capitalize()} de {size_text} "
            f"deja {name} por debajo de {zero}; introduce como mínimo "
            f"{least_text}.")


def at_most_text(amount_text):
    return f"como máximo {amount_text}"


def at_least_text(amount_text):
    return f"como mínimo {amount_text}"


def fill_range_text(low_text, high_text, unit=""):
    if low_text is None:
        return at_most_text(f"{high_text} {unit}".strip())
    if high_text is None:
        return at_least_text(f"{low_text} {unit}".strip())
    return f"{low_text}–{high_text} {unit}".strip()


def _fill_range_phrase(range_text):
    if range_text.startswith(("como mínimo ", "como máximo ")):
        return range_text
    return f"dentro de {range_text}"


def fill_outside_its_range(name, range_text, reach_text):
    return (f"{name} debe quedarse {_fill_range_phrase(range_text)}; los "
            f"demás {INGREDIENT}s le dejan {reach_text}. Amplía una cantidad "
            f"o cambia el {BATCH_SIZE_NOUN}.")


def no_formulation_with_fill_range(total_text, name, range_text):
    return (f"Ninguna {FORMULATION} llega a {total_text} con {name} "
            f"{_fill_range_phrase(range_text)}. Amplía las cantidades o "
            f"cambia el {BATCH_SIZE_NOUN}.")


def formula_reads_this_row(name, row):
    return (f"{row} se calcula a partir de {name}. Cambia antes el "
            f"{FORMULA_IN_RANGE} de {row}.")


COPY_TWO_BALANCE_ROWS = (f"Esta copia pone = {REST_TOKEN} en dos filas, y "
                         "solo una fila puede tenerlo.")


FORMULA_HELP = (
    "Opcional. Calcula la cantidad de este ingrediente a partir de otros ingredientes o del tamaño de lote. "
    "Déjalo vacío para que la aplicación elija entre Mínimo y Máximo.")

# Example names and the built-in words are shown as a Spanish user would type them.
CALCULATION_TERMS_TABLE = """| Uso | Ejemplo |
|---|---|
| Nombres de ingredientes | `Harina` |
| Total de una formulación | `tamaño de lote` |
| Números | `2`, `0,5` |
| Sumar / restar | `Harina + Almidón`, `Harina - Almidón` |
| Multiplicar / dividir por un número | `2 * Harina`, `Harina / 2` |
| Porcentajes | `5% de tamaño de lote` |
| Paréntesis | `2 * (Harina + Almidón)` |"""

CALCULATION_SYNTAX_LABEL = "Detalles de sintaxis"
CALCULATION_SYNTAX_DETAILS = (
    "- Selecciona los nombres de ingredientes en **Editar cálculo** para evitar errores al escribir. La ortografía y los espacios deben coincidir; las mayúsculas no importan.\n"
    "- El editor añade el `=`. Funcionan tanto `* /` como `× ÷`.\n"
    "- `10% de Harina` también funciona. `tamaño de lote - Agua` resta solo el Agua; **Completar hasta el total** tiene en cuenta todos los demás ingredientes. Un `= resto` existente significa **Completar hasta el total**.\n"
    "- No se admiten: parámetros de proceso, referencias de celda, funciones de Excel, potencias, multiplicar dos cantidades, dividir entre una cantidad ni referencias circulares."
)
RULE_GUIDE = (
    "**Completar hasta el total** añade la cantidad justa de un ingrediente para llegar al tamaño de lote después de todos los demás ingredientes.\n\n"
    + CALCULATION_TERMS_TABLE
    + "\n\nUsa **Editar cálculo** para insertar ingredientes y operaciones. Los ejemplos ilustran la aritmética, no proporciones recomendadas."
)


def one_balance_only(names_text, many=False):
    return (f"Solo una fila puede usar {FILL_TO_TOTAL}; "
            f"{'todas estas lo usan' if many else 'las dos lo usan'}: "
            f"{names_text}. Deja una.")


def worked_out_caption(name, formula_text, low_text, high_text, size_text,
                       rest=False, outside_text=""):
    text = str(formula_text).strip()
    if rest:
        head = (f"{name} completa hasta el {FORMULATION_TOTAL_NOUN} de "
                f"{size_text}" if size_text
                else f"{name} completa la cantidad restante de la formulación")
    else:
        head = f"{name} se calcula a partir de {text}"
    span = (f"{head}: {high_text}" if low_text == high_text.split(" ")[0]
            else f"{head}: entre {low_text} y {high_text}")
    if size_text and not rest:
        span = f"{span} en una {FORMULATION} de {size_text}"
    if outside_text:
        return (f"{span}. Su {LOWEST_LABEL} y su {HIGHEST_LABEL} "
                f"({outside_text}) no se aplican mientras rija el cálculo.")
    return f"{span}."


def rest_row_keeps_the_others(size_text):
    return (f"Con {size_text}, las demás filas mantienen sus cantidades. Para "
            f"mantener las mismas proporciones, amplía también {LOWEST_LABEL} "
            f"y {HIGHEST_LABEL}.")


def formulations_keep_their_amounts(names_text, many=False):
    if many:
        tail = (f"{names_text} se calculan con sus "
                f"{FORMULA_IN_RANGE}s")
    else:
        tail = f"{names_text} se calcula con su {FORMULA_IN_RANGE}"
    return ("Las formulaciones ya preparadas mantienen sus cantidades. "
            f"{tail} a partir de la próxima {ROUND}.")


def worked_out_label(name):
    return f"{name} · {WORKED_OUT}"


def worked_out_row_note(lines_text):
    return f"{lines_text} Pesa la cantidad impresa."


def worked_out_row_rule(name, rule_text):
    # A rest row may be shown in either language's built-in word.
    if str(rule_text).replace(" ", "").lower() in ("=rest", "=resto"):
        return (f"{name} se calcula para que los ingredientes lleguen al "
                "total de la formulación.")
    return f"{name} se calcula: {rule_text}."


def setup_sheet_formula_text(text, rest=False):
    if rest:
        return (f"{FILL_TO_TOTAL} ({BATCH_SIZE_NOUN} − todos los demás "
                f"{INGREDIENT}s)")
    return text


WORKED_OUT_BOXES_CAPTION = "Calculado a partir de las cantidades de arriba."
WORKED_OUT_BOXES_HELP = "Se calculan a partir de las cantidades de arriba, por eso van al final."


PREMIX_LABEL = "Premezcla"
PART_OF_LABEL = "Parte de"
MADE_AS_LABEL = "Preparación"
# Legacy English headers/values read back from older files; never shown.
OLD_MADE_AS_LABEL = "Made as"
OLD_CALCULATED_LABEL = "worked out"
OLD_CALCULATED_RANGE = "From calculation"
PREMIX_SHARE_LABEL = "Composición (%)"
PREMIX_MADE_AS_BOUGHT_IN = "Ingrediente individual"
# Legacy English spellings read back from older files; never shown.
PREMIX_MADE_AS_PORTIONED_WAS = ("portioned from one pre-mix", "one pre-mix, portioned",
                                "one premix, portioned", "Fixed-ratio pre-mix")
PREMIX_MADE_AS_PORTIONED = "Premezcla: proporciones fijas"
PREMIX_MADE_AS_WEIGHED = "Mezcla: variar cada ingrediente"
OLD_VARIABLE_RATIO_MODE = "variable-ratio blend"
A_PREMIX = "una premezcla"

MADE_AS_REQUIRED_ERROR = (
    f"Elige un método de preparación: {PREMIX_MADE_AS_BOUGHT_IN}, "
    f"{PREMIX_MADE_AS_PORTIONED} o {PREMIX_MADE_AS_WEIGHED}.")
PART_SHARE_ERROR = f"Introduce la {PREMIX_SHARE_LABEL} como número o déjala vacía."
PREMIX_INSIDE_PREMIX = ("Una premezcla no puede formar parte de otra premezcla. "
                       "Escribe el nombre de un ingrediente en la celda Parte.")
PART_IS_ITS_OWN_PREMIX = PREMIX_INSIDE_PREMIX


def shares_adjusted_premix(pairs_text):
    return f"{PREMIX_SHARE_LABEL} ajustada para sumar 100 %: {pairs_text}."


def premix_amount_is_its_parts(name):
    return (f"Su cantidad es la {SUM_OF_ITS_PARTS}; cámbialas en "
            f"{BLEND_COMPOSITIONS_HEADING}.")


def premix_unknown(name):
    return f"{name} no es una premezcla de este proyecto."


def file_row_made_as_unknown(row_no, text):
    return (f"La fila {row_no} indica {MADE_AS_LABEL} {text}. Escribe "
            f"{PREMIX_MADE_AS_PORTIONED} o {PREMIX_MADE_AS_WEIGHED}.")


def file_row_unknown_premix(row_no, name):
    return (f"Fila {row_no}: añade una fila para {name} con su "
            f"{MADE_AS_LABEL}.")


PREMIX_MAKE_UP = "composición"


def premix_portioned_consequence(name):
    return (f"Las sugerencias varían la cantidad de {name} que se añade. Su "
            f"{PREMIX_MAKE_UP} no cambia en toda la {ROUND}, así que la "
            "preparas una sola vez.")


def premix_weighed_consequence(names_text):
    return (f"Las sugerencias varían {names_text} por separado. Cada "
            f"{FORMULATION} lleva sus propias cantidades de cada uno.")


def premix_row_band(name, low_text, high_text):
    return f"{name} se añade entre {low_text} y {high_text}."


def premix_part_bands(pairs_text):
    return (f"Ahora cada {PART_LABEL.lower()} tiene su propio {LOWEST_LABEL} "
            f"y {HIGHEST_LABEL}: {pairs_text}.")


def premix_parts_need_amounts(names_text, many=False):
    verb = "están" if many else "está"
    return (f"Da a {names_text} un {LOWEST_LABEL} y un {HIGHEST_LABEL} "
            f"antes de preparar una {ROUND}: ahora {verb} en 0,00.")


def name_taken_by_part(name, premix):
    return f"{name} ya es una parte de {premix}."


def delete_the_premix_instead(name, premix):
    if name == premix:
        return (f"{name} es una premezcla. Elige {PREMIX_MADE_AS_BOUGHT_IN} en "
                f"su celda {MADE_AS_LABEL} para que deje de ser una premezcla.")
    return f"{name} forma parte de {premix}. Quítalo de la premezcla."


def part_in_two_weighed_premixes(name, first, second):
    return (f"{name} ya tiene su propia cantidad como parte de {first}, así "
            f"que no puede formar parte también de {second}.")


MADE_AS_HELP = (
    f"**{PREMIX_MADE_AS_BOUGHT_IN}:** indica la cantidad de un ingrediente, incluida una mezcla comprada.\n\n"
    f"**{PREMIX_MADE_AS_PORTIONED}:** mantiene los mismos porcentajes de ingredientes en todas las formulaciones. "
    "La aplicación puede cambiar cuánta premezcla se usa.\n\n"
    f"**{PREMIX_MADE_AS_WEIGHED}:** indica Mínimo y Máximo para cada ingrediente de la mezcla. "
    "La aplicación elige sus cantidades por separado, así que sus proporciones y su cantidad conjunta pueden cambiar.\n\n"
    "Introduce en Nombre el nombre de tu ingrediente o mezcla.")

# Shown only for the sample's own rows, so their names stay as stored.
BLEND_OILS_EXAMPLE = (
    "Ejemplo: una formulación podría usar 8 g de Coconut oil y 4 g de Sunflower oil; "
    "otra, 6 g y 5 g. Fats and oils agrupa estos dos ingredientes.")


PART_LABEL = "Parte"
SUM_OF_ITS_PARTS = "suma de sus partes"
PARTS_ADD_TO_NOTHING = (f"La {PREMIX_SHARE_LABEL} suma 0; da a una "
                        f"{PART_LABEL.lower()} más de 0.")
PREMIX_NEEDS_A_PART = "Introduce al menos un nombre en la columna Parte antes de guardar."


def premix_has_no_parts(name):
    return (f"{name} aún no tiene partes; añádelas en "
            f"{BLEND_COMPOSITIONS_HEADING}.")
PREMIX_QUANTITY_POSITIVE = "La cantidad más pequeña que se mezcla de forma homogénea debe ser mayor que cero."


def premix_fold_caption(weighed):
    if weighed:
        return ("Indica Mínimo y Máximo para cada ingrediente. La aplicación elige una cantidad de cada uno "
                "en cada formulación. El total de la mezcla es la suma de estas cantidades.")
    return ("Mantén estos porcentajes de ingredientes iguales en todas las formulaciones. "
            "La aplicación puede cambiar cuánta premezcla se usa.")


def premix_grid_title(name):
    return f"{name} · Partes"


def premix_parts_total(share_text):
    return f"{TOTAL_LABEL} {share_text}"


def premix_no_longer_a_premix(name, parts_text="", many=False):
    line = f"{name} dejará de ser una premezcla."
    if parts_text:
        line += (f" {parts_text} también se "
                 f"{'eliminarán' if many else 'eliminará'}.")
    return f"{line} {COPY_KEPT}"


PREMIX_LIMIT_ON_ITS_OWN = "Elige sola una premezcla que se pese en cada formulación para limitar su total. Para limitar varios ingredientes juntos, elige sus nombres."


def premix_limit_on_its_own(name):
    return (f"Elige {name} sola para limitar su total, o elige sus partes "
            "en su lugar.")


PREMIXES_HEADING = "Premezclas"
MAKE_FOR_ROUND_HEADING = f"Preparar para esta {ROUND}"
HAVE_ON_HAND_HEADING = "Tener a mano"
# "calculada" agrees with "fila"; WORKED_OUT is masculine.
HAVE_ON_HAND_CAPTION = ("Sumando todas las formulaciones; el total de una fila "
                        f"calculada es lo que suma la {ROUND}, no una sola pesada.")
ROUND_TOTAL_COLUMN = f"Total de esta {ROUND}"
PREMIX_LOT_LABEL = "Lote de premezcla"
PREMIX_BLENDED_BY_LABEL = "Mezclado por"
PREMIX_BLENDED_ON_LABEL = "Fecha"
PREMIX_BLEND_TIME_LABEL = "Tiempo de mezcla (min)"
PREMIX_LOT_ON_ITS_PAGE = "Ver su hoja de preparación"


def premix_write_in_note(actual_head=None, lot=True):
    columns = ([actual_head] if actual_head else []) + ([LOT_COLUMN] if lot
                                                        else [])
    if lot:
        columns.append(PREMIX_LOT_LABEL)
    columns += [PREMIX_BLENDED_BY_LABEL, PREMIX_BLENDED_ON_LABEL, PREMIX_BLEND_TIME_LABEL]
    return (f"La {PREMIX_SHARE_LABEL} describe esta premezcla. Las cantidades son las que hay que pesar. "
            + write_in_note(columns))


def premix_sheet_title(name, total_text, need_text=""):
    line = f"{name} · Preparar {total_text}"
    return f"{line} (esta {ROUND} necesita {need_text})" if need_text else line


PREMIX_SHEET_PREFIX = "Premezcla · "


def premix_sheet_name(name):
    return f"{PREMIX_SHEET_PREFIX}{name}"


def premix_group_line(name):
    return f"{name} · se pesa en esta formulación"


def premix_group_total_line(name):
    return f"{name} · total (no se pesa)"


def workbook_lot_conflict(name):
    return (f"{name} tiene dos números de lote distintos. Haz que coincidan y "
            "vuelve a subirlo.")


def premix_needs_parts(name, here=False):
    # English names the tab through SET_UP_SHEET ("Set up"); in Spanish the tab
    # ("Configurar") and the sheet ("Configuración") differ, so the tab is named.
    where = f"en {BLEND_COMPOSITIONS_HEADING}" if here else "en Configurar"
    return (f"Añade al menos una {PART_LABEL.lower()} a {name} {where} antes "
            f"de preparar una {ROUND}.")


RESULT_DRAFT_SAVED = ("Los valores escritos se conservan si sales de esta pestaña, pero no se "
                      f"registran hasta que haces clic en {SAVE_RESULTS}.")
SAVE_RESULTS_HELP = "Guarda los resultados completos. Las formulaciones sin terminar siguen abiertas."
UPLOAD_AMOUNTS_HEADING = "Cantidades del archivo"
UPLOAD_LOTS_HEADING = "Números de lote del archivo"


BENCH_RECORDS_SHEET = "Registros de laboratorio"
BENCH_RECORD_COLUMNS = {'sheet': "Hoja", 'cell': "Celda", 'label': "Dato", 'value': "Escrito"}
BENCH_RECORDS_CAPTION = (
    f"Las celdas recuadradas rellenadas se guardan con esta {ROUND} y se incluyen en "
    f"{ALL_FORMULATIONS_SHEET}. Las cantidades y notas de preparación se guardan como "
    "registros de laboratorio; no cambian los porcentajes de composición de una premezcla "
    f"en las próximas {ROUND}s."
)


def premix_page_pointer(name):
    return f"{name} es una premezcla: consulta su hoja."


def premix_members_line(name, names):
    return f"{name}: {names}. Estas partes se pesan en cada formulación."

PART_AMOUNTS_REQUIRED = "Introduce un número en Mínimo y en Máximo para esta parte."


EDIT_FORMULATIONS = 'Editar formulaciones'
EDIT_FORMULATIONS_CAPTION = 'Los resultados de los cálculos y los totales son de solo lectura. Se actualizan al guardar.'
EDIT_FORMULATIONS_ACTIVE = '**Editando formulaciones** · Haz doble clic en un número para cambiarlo y, después, selecciona Guardar cambios.'
EDITABLE_TABLE_HELP = "Haz doble clic en una celda para editarla y guarda abajo."
EDITABLE_AMOUNT_HELP = 'Haz doble clic en este valor para editarlo. Selecciona Guardar cambios para aplicar tus cambios.'
READ_ONLY_AMOUNT_HELP = 'Solo lectura. Los resultados de los cálculos y los totales se actualizan al guardar.'
PRINT_PACK_CHECKBOX = 'Incluir una página por formulación para imprimir'
FINISH_FORMULATION_EDITS = 'Guarda o cancela los cambios en las formulaciones para seguir con la preparación y los resultados.'
COMPOSITION_AMOUNTS = 'Cantidades'
SETUP_INTRO = 'Define ingredientes, parámetros de proceso y mediciones. Después, genera tus primeras formulaciones.'
COMPOSITION_AMOUNTS_HELP = 'Introduce las cantidades de los ingredientes. Sus proporciones se guardan como porcentajes; la vista previa calcula las cantidades para la cantidad indicada abajo.'
COMPOSITION_ENTRY_LABEL = 'Introducir cantidades de ingredientes en su lugar'
COMPOSITION_PERCENTAGES = 'Porcentajes'
def composition_basis_caption(basis):
    return f"La composición se expresa en porcentajes {basis}. Las cantidades que hay que pesar se calculan abajo."

BY_MASS = "en masa"


def shared_unit_basis(unit):
    return f"sobre una base común en {unit}"

def premix_quantity_label(unit):
    return f"Cantidad de premezcla que preparar ({unit})"

# Legacy English values read back from older files; never shown.
OLD_WEIGHED_MODE = "weighed into each formulation"
OLD_SINGLE_MODE = "bought in"
OLD_COMPOSITION_LABEL = "% of pre-mix"
OLD_COMPOSITION_LABEL_UNHYPHENATED = "% of premix"
EDIT_ONLY_PENDING = f"Solo se pueden editar las formulaciones no registradas de esta {ROUND}."
EDIT_BALANCE_HELP = " Cambia sus cantidades para que coincidan."
EDITED_FORMULATION = "Formulación editada"

def edit_calculated_error(name):
    return f"{name} es un cálculo; cambia las cantidades que usa."

def edit_number_error(number, name):
    return f"{FORMULATION_CAP} {number}: introduce una cantidad para {name}."

def edit_formulation_error(number, error):
    return f"{FORMULATION_CAP} {number}: {error}"

def edit_negative_error(number, names_text, unit=""):
    # "dejarían … por debajo" reads right for one name or several.
    zero = f"0 {unit}".strip()
    return (f"{FORMULATION_CAP} {number}: las cantidades dejarían {names_text} "
            f"por debajo de {zero}. Cambia las demás cantidades.")

def edit_breaks_limit(number, limit_text):
    return (f"La {FORMULATION_CAP} {number} incumple el {LIMIT} {limit_text}. "
            "Cambia sus cantidades.")

def workbook_result_conflict(number, key):
    return (f"La {FORMULATION_CAP} {number} tiene dos entradas distintas de "
            f"{key}. Haz que coincidan y vuelve a subirlo.")


SHARE_TOTAL = "Total: 100 %"
SHARE_PREVIEW_HELP = "Al cambiar un peso, los demás se ajustan para que el total siga en 100 %. Abajo puedes ver cómo quedarán los pesos guardados."
SCORING_DETAILS_CHECKBOX = "Cómo se calcula la puntuación"
TARGET_REFERENCES_LABEL = "Objetivos y referencias"
PROCESS_STUDY_INTRO = "Cada prueba es un conjunto de parámetros de proceso. Haz cada prueba y registra sus mediciones."
PROCESS_SETTINGS_HEADER = "Parámetros de proceso"
# "Prueba" is feminine like "formulación", so swapped sentences keep agreeing.
TRIAL_CAP = "Prueba"


def for_project(opt, text):
    if opt.has_ingredients() or not opt._process_settings():
        return text
    return (str(text).replace(VARIABLES_HEADER, PROCESS_SETTINGS_HEADER)
            .replace(INGREDIENT_OR_SETTING_LABEL, KIND_SETTING)
            .replace(AMOUNTS_TO_MAKE_IT_HEADING.strip("*"), PROCESS_SETTINGS_HEADER)
            .replace("pesar las formulaciones", "hacer las pruebas")
            .replace("Formulaciones", "Pruebas").replace("formulaciones", "pruebas")
            .replace("Formulación", TRIAL_CAP).replace("formulación", "prueba"))


SHARE_SAVED_TOTAL = "Al guardar: 100 % en total"

BLEND_COMPOSITIONS_HEADING = "Composición de las mezclas"
INGREDIENT_LIMITS_EXPANDER = "Límites de los ingredientes (opcional)"
INGREDIENT_PROPERTIES_EXPANDER = "Propiedades de los ingredientes (opcional)"
RECORDING_GUIDANCE = "Usa Notas para todo lo demás."
RECORDING_GUIDANCE_HELP = ("Usa Notas para otras observaciones. Añade a Mediciones y objetivos "
                           "los resultados que quieras puntuar.")
RECORDS_UPDATED = "Opciones de registro guardadas. Se conservan los valores existentes."

CUSTOM_ADD_LABEL = "Añadir un campo de registro propio"
CUSTOM_ADD_BUTTON = "Añadir campo"
CUSTOM_FIELD_NAME = "Nombre del campo"
CUSTOM_SCOPE_LABEL = "Registrar para"
CUSTOM_SCOPE_NAMES = {'formulation': "Cada formulación", 'ingredient': "Cada ingrediente"}
CUSTOM_SECTION_NAMES = {'formulation': "Registros por formulación", 'ingredient': "Registros por ingrediente"}
CUSTOM_FIELD_HELP = "Por ejemplo, Operador para cada formulación o Fecha de caducidad para cada ingrediente. Estos registros no afectan a las puntuaciones."
CUSTOM_FIELD_INVALID = "Introduce un nombre de campo de 1 a 80 caracteres y elige qué registra."
CUSTOM_FIELD_BUILTIN = "Esa opción de registro ya existe. Selecciónala en Registros adicionales."
CUSTOM_FIELD_EXISTS = "Ya existe un campo con este nombre y ámbito. Selecciónalo en Registros adicionales."


def custom_field_builtin(name):
    return f"{name} ya es una opción de registro; selecciónala en Registros adicionales."


def custom_field_exists(name, scope_name):
    scope_name = scope_name[:1].lower() + scope_name[1:]
    return (f"{name} ya existe para {scope_name}; selecciónalo en "
            "Registros adicionales.")
CUSTOM_VALUES_INVALID = "Los valores registrados deben ser texto o números, de hasta 2000 caracteres por entrada."
CUSTOM_WORKBOOK_CHANGED = f"Estos campos de registro ya no coinciden con esta {ROUND}. Descarga un libro nuevo y pasa a él tus entradas."


def custom_record_conflict(field, subject):
    return (f"{subject} tiene dos entradas distintas de {field}. Haz que "
            "coincidan y vuelve a subirlo.")


def custom_record_calculation(field, subject):
    # Excel's own Spanish word for a cell calculation is "fórmula".
    return (f"La celda {field} de {subject} contiene una fórmula. Escribe el "
            "valor y vuelve a subirlo.")


def custom_record_too_long(field, subject):
    return (f"La entrada {field} de {subject} supera los 2000 caracteres. "
            "Acórtala y vuelve a subirlo.")
CUSTOM_RECORDS_HEADING = "Registros adicionales"
CUSTOM_SHEET_HELP = f"Texto o números opcionales. Estos registros se guardan con la {ROUND} y no afectan a las puntuaciones."
CUSTOM_AUTOSAVE_HELP = "Haz doble clic en una celda para introducir un valor. Se guarda automáticamente al salir de la celda y no afecta a las puntuaciones."
CUSTOM_SUBJECT = "Registrado para"
CUSTOM_VALUE = "Valor"
CUSTOM_INGREDIENT_LABEL = "Ingrediente"
CUSTOM_ROUND_LABEL = f"Registros de la {ROUND_CAP}"
CUSTOM_IMPORT_FOUND = "Se han encontrado registros adicionales. Comprueba las entradas de abajo antes de guardar."
CUSTOM_SAVED = "Registros adicionales guardados."

def custom_record_option(name, scope, opt=None):
    scope_text = CUSTOM_SCOPE_NAMES[scope]
    return f"{name} · {scope_text if opt is None else for_project(opt, scope_text)}"

RECORD_SCOPE_LABELS = {
    'vendor': "Proveedor",
    'sku': "SKU",
    'lot': "Números de lote",
}


def record_chip(name, scope, opt=None, name_twice=False):
    return custom_record_option(name, scope, opt) if name_twice else name
ACTUAL_RECORD_OPTION = "Registrar cambios respecto a las cantidades o parámetros previstos"
ACTUAL_RECORD_HELP = "En cada formulación, registra en el libro lo que realmente has pesado o los parámetros que has usado. Deja vacíos los valores sin cambios. Las correcciones importadas se usan al aprender de tus resultados."
LOT_ENTRY_HEADING = "Números de lote de los ingredientes"
LOT_LOCATION_HELP = "Introduce los números de lote debajo de las formulaciones en Preparar una ronda o en el libro."
LOT_ENTRY_HELP = f"Solo para esta {ROUND}. Haz doble clic en una celda {LOT_COLUMN} para introducir un número; se guarda automáticamente y se incluye en el libro."
LIMIT_BOUND_HELP = "Deja un lado vacío para no poner límite."
LIMIT_BOUND_DETAIL = ("Deja vacío un mínimo o un máximo para no restringir ese lado. "
                      "Las cantidades de los ingredientes y los demás límites siguen aplicándose.")

def missing_property_values(metric, names):
    return (f"Introduce {metric} para {names} en Propiedades de los ingredientes o "
            f"elimina el {LIMIT} de {metric}.")


RESULT_VIEW_LABEL = "Ver formulación"
RESULT_VIEW_HELP = "Elige una formulación registrada para ver abajo sus mediciones, cantidades y porcentajes."
RESULT_PERCENT_COLUMN = "% de la formulación"
RESULT_PERCENT_PROCESS_HELP = "Los porcentajes excluyen los parámetros de proceso."
RESULT_PERCENT_MIXED_HELP = "Sin porcentajes: las unidades de los ingredientes son distintas."
RESULT_PERCENT_ZERO_HELP = "Sin porcentajes: las cantidades de ingredientes suman cero."
RESULT_UNSCORED_HELP = "Sin puntuar. No se ha guardado ninguna medición para esta formulación."


def result_heading(no, round_no=None):
    return f"{FORMULATION_CAP} {no}" + (f" ({ROUND_CAP} {round_no})" if round_no is not None else "")


def result_view_option(no, round_no=None, best=False, unscored=False):
    label = result_heading(no, round_no)
    if best:
        label = "La mejor hasta ahora · " + label
    if unscored:
        label += " · Sin puntuar"
    return label

CALCULATION_EDIT_BUTTON = "Editar cálculo"
CALCULATION_EDIT_HINT = "Escribe un cálculo o usa Editar cálculo."
CALCULATION_EDIT_HINT_HELP = ("Escribe en Cálculo o usa Editar cálculo para ver sugerencias y "
                              "ejemplos.")


def _es_dm(text):
    """A number already written as text, with this language's decimal mark."""
    return decimal_mark(str(text))


CALCULATION_EDITOR_TITLE = "Editar cálculo"
CALCULATION_MODE_RANGE = "Variar entre límites"
CALCULATION_MODE_AMOUNT = "Calcular una cantidad"
CALCULATION_MODE_QUESTION = "¿Cómo se determina esta cantidad?"
CALCULATION_NEEDS_AN_INGREDIENT = (
    f"Añade un {INGREDIENT} y guárdalo antes de crear un cálculo.")
CALCULATION_RANGE_CAPTION = (
    f"La aplicación elige una cantidad entre {LOWEST_LABEL} y {HIGHEST_LABEL}. "
    "Usa el mismo valor en ambos para fijarla.")
CALCULATION_USE_RANGE_BUTTON = "Usar límites"
CALCULATION_FILL_BODY = (
    f"Este {INGREDIENT} completa lo que queda después de añadir todos los "
    "demás ingredientes.")
CALCULATION_FILL_CAPTION = (
    f"El {BATCH_SIZE_NOUN} es la cantidad total de ingredientes de una "
    f"{FORMULATION}. Solo un {INGREDIENT} puede completar la cantidad "
    "restante.")
CALCULATION_FILL_EXAMPLE = (
    f"Ejemplo: {BATCH_SIZE_NOUN} 100 g − otros ingredientes 72 g = 28 g.")
# FILL_TO_TOTAL is already an infinitive ("Completar hasta el total"): "Usar completar…" reads wrong.
CALCULATION_USE_FILL_BUTTON = f"{FILL_TO_TOTAL}"
CALCULATION_BATCH_SIZE_CAPTION = (
    f"El {BATCH_SIZE_NOUN} es la cantidad total de ingredientes de una "
    f"{FORMULATION}, incluido este {INGREDIENT}.")
CALCULATION_EXAMPLES_CAPTION = (
    "Los ejemplos explican la aritmética; no recomiendan proporciones de "
    "ingredientes. Elige los valores según tu propio protocolo.")
CALCULATION_TERMS_LABEL = "Cálculos admitidos"
CALCULATION_EMPTY_INFO = (
    "Introduce un cálculo o elige otro método arriba.")


def calculation_staged(name):
    who = f"El cálculo de {name}" if name else "El cálculo"
    return f"{who} está en la tabla. Selecciona {SAVE_CHANGES_BUTTON} para aplicarlo."


CALCULATION_APPLY_CAPTION = (
    f"Usa esta opción para actualizar la tabla y luego selecciona {SAVE_CHANGES_BUTTON}. "
    "Si cierras este panel, la tabla no cambia.")

CALCULATION_EXPRESSION_PLACEHOLDER = (
    f"Introduce un cálculo o inserta un {INGREDIENT} abajo")
CALCULATION_EXPRESSION_HINT = (
    f"Usa cantidades de ingredientes, {BATCH_SIZE_NOUN}, números y + − × ÷. "
    f"Empieza a escribir el nombre de un {INGREDIENT} para ver sugerencias.")
CALCULATION_SUGGESTIONS_LABEL = "Sugerencias de ingredientes"
CALCULATION_INSERT_INGREDIENT = "Insertar ingrediente"
CALCULATION_SEARCH_INGREDIENTS = "Buscar ingredientes"
CALCULATION_BATCH_SIZE_BUTTON = "Tamaño de lote"
CALCULATION_BATCH_SIZE_TITLE = (
    f"Cantidad total de ingredientes de una {FORMULATION}")
# calculation_editor.py uses the first word alone as each operator button's label prefix.
CALCULATION_OPERATORS_LABEL = "Insertar un operador"
CALCULATION_PERCENT_LABEL = "Porcentaje"
CALCULATION_PERCENT_PLACEHOLDER = "p. ej., 5"
CALCULATION_PERCENT_OF_LABEL = "Porcentaje de"
CALCULATION_INSERT_PERCENT = "Insertar porcentaje"
CALCULATION_USE_BUTTON = "Usar cálculo"
CALCULATION_PICK_AN_INGREDIENT = "Elige un ingrediente de la lista."
CALCULATION_NEEDS_A_PERCENT = "Introduce un porcentaje."


def calculated_range_caption(low_text, high_text, unit):
    span = f"{_es_dm(low_text)}–{_es_dm(high_text)} {unit}".rstrip()
    return (f"Rango calculado: {span}, según los límites actuales de los "
            "ingredientes. No es un resultado medido.")


OVERVIEW_SHEET = "Resumen de la ronda"
PREPARATION_SHEET = "Preparación"
RESULTS_SHEET = "Resultados"
OVERVIEW_SHEET_INTRO = (
    f"Revisa el plan, prepara cada {FORMULATION} por separado, luego introduce "
    f"las mediciones en {RESULTS_SHEET} y sube este archivo en la aplicación.")


def sheet_navigation(premixes=True):
    tabs = ((OVERVIEW_SHEET, PREPARATION_SHEET, RESULTS_SHEET) if premixes
            else (OVERVIEW_SHEET, RESULTS_SHEET))
    where = ("Excel" if on_windows()
             else "Excel y arriba en Numbers")
    return (f"Usa las pestañas de las hojas: {' → '.join(tabs)}. "
            f"Las pestañas están abajo en {where}. ")


PREPARATION_SHEET_TITLE = f"{PREPARATION_SHEET} — Premezclas de esta {ROUND}"
PREPARATION_SHEET_INTRO = (
    "Prepara aquí las premezclas con porcentajes fijos de ingredientes. Para "
    "mezclas en las que las cantidades de los ingredientes varían por separado, "
    f"sigue las cantidades individuales de la hoja {OVERVIEW_SHEET}.")
RESULTS_SHEET_TITLE = f"{RESULTS_SHEET} — Introduce aquí las mediciones"
RESULTS_SHEET_INTRO = (
    f"Cada {FORMULATION} tiene su propia columna. En blanco: aún sin registrar. "
    "Introduce los resultados, sube este libro, comprueba la importación y "
    "guarda en la aplicación.")
ACTUAL_SHEET_HEADING = "Cantidades y parámetros reales — opcional"
ACTUAL_SHEET_HELP = ("En blanco: se usa el valor previsto. Introduce lo que realmente "
                     "se preparó; estos valores se usan para aprender.")
INGREDIENT_OR_SETTING_COLUMN = "Ingrediente o parámetro"
SHEET_LINK_FALLBACK = (
    "Si un enlace no se abre, selecciona la pestaña de la hoja con el mismo nombre.")
PREMIX_LOT_ON_PREPARATION = f"Ver {PREPARATION_SHEET}"
WORKBOOK_METADATA_ERROR = (
    f"Los datos de la {ROUND} de este libro están dañados. Descárgalo de "
    "nuevo y vuelve a copiar tus datos.")


def workbook_calculation_without_value(sheet, address):
    return (f"La celda {address} de {sheet} tiene una fórmula pero no un valor. "
            "Escribe el número o vuelve a guardar el archivo en Excel.")


def workbook_wrong_round(file_round, open_round):
    return (f"Este libro es de la {ROUND_CAP} {file_round}; está abierta la "
            f"{ROUND_CAP} {open_round}. Sube el libro de la {ROUND_CAP} "
            f"{open_round}.")


def workbook_formulation_changed(number):
    return (f"La {FORMULATION_CAP} {number} cambió después de descargar este "
            "libro. Descárgalo de nuevo y vuelve a copiar tus resultados.")


def workbook_sheet_gone(sheet):
    return (f"Este libro no tiene la hoja {sheet}. Descárgalo de nuevo y "
            "vuelve a copiar tus resultados.")


def workbook_results_calculation(address):
    return (f"La celda {address} de la hoja {RESULTS_SHEET} contiene una fórmula. "
            "Escribe el número y vuelve a subir el archivo.")


def workbook_actual_calculation(number, name):
    return (f"{FORMULATION_CAP} {number}: la celda {ACTUAL_COLUMN} de "
            f"{name} contiene una fórmula. Escribe lo que has pesado.")


TAB_INSIGHTS = "4 · Revisión"
SEE_WHAT_HAPPENED_NEXT = "Ver las Rondas 7–10 del piloto"
INSIGHTS_NONE = f"Puntúa una {FORMULATION} en {TAB_RESULTS} para ver la Revisión."


def _contiguous(rounds):
    try:
        numbers = [int(r) for r in rounds]
    except (TypeError, ValueError):
        return False
    return numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def _es_span(word, words, numbers):
    """'Formulación 7'; 'Formulaciones 7–12'; 'Formulaciones 7, 9 y 12'."""
    numbers = [str(n) for n in numbers]
    if len(numbers) == 1:
        return f"{word} {numbers[0]}"
    if _contiguous(numbers):
        return f"{words} {numbers[0]}–{numbers[-1]}"
    return f"{words} {_es_join(numbers)}"


def formulations_span(numbers):
    return _es_span(FORMULATION_CAP, "Formulaciones", sorted(int(n) for n in numbers))


CHART_FAILED = "No se ha podido dibujar este gráfico."


def pairs_text(pairs):
    return "1 par" if pairs == 1 else f"{pairs} pares"


def signed(value, decimals=1):
    text = f"{value:+.{decimals}f}"
    if float(text) == 0:
        return decimal_mark(f"{0:.{decimals}f}")
    return decimal_mark(text.replace("-", "−"))


START_FROM_BEST_SO_FAR = "Partir de la mejor hasta ahora"


def still_covering(k):
    who = f"1 {FORMULATION} tenga" if k == 1 else f"{k} formulaciones tengan"
    return (f"Las sugerencias seguirán cubriendo las cantidades permitidas hasta que "
            f"{who} todos sus resultados.")


def waiting_line(n, names_text, many_measurements=False):
    them = "introdúcelos" if many_measurements or not names_text else "introdúcelo"
    who = (f"1 {FORMULATION} está" if n == 1 else f"{n} formulaciones están")
    close = "la" if n == 1 else "las"
    return (f"{who} {waiting_for(names_text)} ({them} en Resultados). El modelo aún no "
            f"{close} ha usado, así que una sugerencia podría casi repetir{close}.")


WORKBOOK_TABS_HELP = (f"El libro tiene dos hojas, {OVERVIEW_SHEET} y {RESULTS_SHEET}, y una hoja "
                      f"{PREPARATION_SHEET} cuando la {ROUND} tiene premezclas. "
                      "Marca “Incluir una página por formulación” para tener una página "
                      "imprimible de cada una.")


def workbook_tabs_help(print_pack=False):
    if print_pack:
        return (f"El libro tiene una hoja de la {ROUND} y una página imprimible por "
                f"{FORMULATION}. Si no marcas la casilla, tiene {OVERVIEW_SHEET} y "
                f"{RESULTS_SHEET}, y {PREPARATION_SHEET} cuando la {ROUND} tiene premezclas.")
    return WORKBOOK_TABS_HELP


def workbook_sheets(print_pack=False, preparation=False):
    if print_pack:
        return f"Hojas: {ROUND_CAP} · una página por {FORMULATION}"
    if preparation:
        return f"Hojas: {OVERVIEW_SHEET} · {PREPARATION_SHEET} · {RESULTS_SHEET}"
    return f"Hojas: {OVERVIEW_SHEET} · {RESULTS_SHEET}"


def workbook_sheets_help(print_pack=False):
    if print_pack:
        return (f"Una hoja de la {ROUND} y una página imprimible por {FORMULATION}. Desmarca "
                f"la casilla para tener {OVERVIEW_SHEET} y {RESULTS_SHEET}.")
    return (f"Se añade una hoja {PREPARATION_SHEET} cuando la {ROUND} tiene premezclas. Marca "
            f"“{PRINT_PACK_CHECKBOX}” para tener una página imprimible por {FORMULATION}.")
RECORD_RESULTS_LINE = "Deja un resultado en blanco hasta que lo tengas."
RECORD_RESULTS_HELP = ("Un número por medición; si lo valoró un panel, la puntuación del panel "
                       "(p. ej., una mediana o una media). Déjalo en blanco si aún no tienes el "
                       "resultado; puedes añadirlo después en Resultados.")
NOT_SCORED_TICK_HELP = f"Marca la casilla solo si esta {FORMULATION} falló y nunca se puntuará."
MORE = "Más"


def more_label(not_scored=False, noted=False):
    if not_scored:
        return f"{MORE} · {NOT_SCORED}"
    return f"{MORE} · nota" if noted else MORE


BEST_RULE = "La mejor hasta ahora: mayor puntuación con todos los resultados."
BEST_RULE_HELP = (f"La mejor hasta ahora: la {OVERALL_SCORE_COLUMN} más alta entre las "
                  "formulaciones con resultado en todas las mediciones.")
BEST_RULE_WITHOUT = "La mejor hasta ahora: mayor puntuación; ninguna tiene todas las mediciones."
BEST_RULE_WITHOUT_HELP = (f"La mejor hasta ahora: la {OVERALL_SCORE_COLUMN} más alta entre las "
                          "formulaciones con todos sus resultados; ninguna tiene aún todas las "
                          "mediciones.")


def score_shown(score):
    return num(float(score), 1)


def overall_score_line(score, ceiling, without_text=""):
    return (f"{OVERALL_SCORE_COLUMN} {score_shown(score)} de {num(ceiling)}"
            f"{scored_without_tail(without_text)}.")


OVERALL_SCORE_HELP = (f"{OVERALL_SCORE_COLUMN}, 0–100: la suma, en todas las mediciones, de la "
                      "proximidad a la meta (0–1) × Peso en la puntuación. Compara las "
                      "puntuaciones solo dentro de este proyecto; cambiar un peso, una meta o un "
                      "Rango recalcula todas las puntuaciones.")


def runner_up_line(no, score_text, lead_text):
    return (f"Siguiente mejor: {FORMULATION_CAP} {no}, {_es_dm(score_text)} "
            f"({_es_dm(lead_text)} menos).")


def tie_equal(best_no, other_no, score_text):
    return f"Las Formulaciones {best_no} y {other_no} empatan con {_es_dm(score_text)}."


MEASURED_WAITING = "pendiente"


def waiting_list(names_text, numbers, round_no=None):
    if len(numbers) == 1:
        where = f"{FORMULATION_CAP} {numbers[0]}" + (
            f", {ROUND_CAP} {round_no}" if round_no is not None else "")
    else:
        where = formulations_span(numbers)
    return f"A la espera de {names_text or 'resultados'}: {where}."


MOVE_TO_NOT_SCORED_HELP = ("Úsalo cuando este resultado no vaya a llegar nunca. Sigue en tus "
                           "registros, pero no se puntúa ni se usa para las sugerencias. Puedes "
                           "deshacerlo.")


def move_to_not_scored_help(n):
    if n == 1:
        return MOVE_TO_NOT_SCORED_HELP
    return (f"Úsalo cuando estos resultados no vayan a llegar nunca. La {FORMULATION} sigue en "
            "tus registros, pero no se puntúa ni se usa para las sugerencias. Puedes deshacerlo.")


def never_coming_warning(no, names_text):
    # Number agreement: the names may be one measurement or several, so they go in brackets.
    what = f"Los resultados de la {FORMULATION_CAP} {no}" + (
        f" ({names_text})" if names_text else "")
    return (f"¿{what} no llegarán nunca? La {FORMULATION} sigue en tus registros, sin "
            "puntuar, y deja de contar en la revisión.")


EDIT_PAST_FOLD = "Corregir, eliminar o añadir formulaciones anteriores"


def result_view_waiting(label, names_text):
    return f"{label} · {waiting_for(names_text)}"


NEXT_MAKE_A_ROUND = f"Siguiente: {TAB_BATCH_NAME}"
SETUP_FIRST_LINE = f"Añade tu primer {INGREDIENT} en la tabla o impórtalos."


def setup_first_line(settings_only=False):
    if settings_only:
        return "Añade tu primer parámetro de proceso en la tabla o impórtalos."
    return SETUP_FIRST_LINE
MEASUREMENT_GOAL_CAPTION = "La meta y el peso en la puntuación de cada medición."
MEASUREMENT_GOAL_HELP = "Indica una meta para cada medición y cuánto cuenta."


def best_repeats_line(best_no, score_texts, mean_text):
    head = "Repetición" if len(score_texts) == 1 else "Repeticiones"
    # Decimal commas: the scores are separated by semicolons, not commas.
    line = (f"{head} de la {FORMULATION_CAP} {best_no}: "
            f"{'; '.join(_es_dm(s) for s in score_texts)}")
    return (f"{line}. Media de {'ambas' if len(score_texts) == 1 else 'todas'}: "
            f"{_es_dm(mean_text)}.")


FILL_TO_TOTAL_IMPORT_ALIASES = (FILL_TO_TOTAL.lower(), f"= {REST_TOKEN}", f"={REST_TOKEN}")


def rest_needs_batch_size(name):
    return (f"{name} completa la cantidad restante de la {FORMULATION}. Indica un "
            f"{FORMULATION_TOTAL_NOUN} en {MORE_SETTINGS_EXPANDER} para calcular sus cantidades.")


def import_limits_not_numbers(name, labels=(LOWEST_LABEL, HIGHEST_LABEL)):
    return named_row_error(name, cells_need_numbers(blank=labels))


def import_spreadsheet_formula(name, label, text):
    return named_row_error(name, f"Sustituye {_cell_text(text)} en {label} "
                                 "por el propio número.")


def open_round_lost(round_no, n, typed=0):
    what = f"1 {FORMULATION}" if n == 1 else f"{n} formulaciones"
    if typed:
        what += (" y 1 resultado introducido" if typed == 1
                 else f" y {typed} resultados introducidos")
    return f"La {ROUND_CAP} {round_no} está abierta con {what}; se perderán."


YES_MOVE_TO_NOT_SCORED = f"Sí, mover a {NOT_SCORED}"


FOLD_METHOD = "Definiciones"


WELCOME_REVIEW_STEP = "4. **Revisa cada ronda**: la mejor hasta ahora, ¿y ahora qué?"


def review_round_label(no):
    return f"Revisar la {ROUND_CAP} {no}" if no is not None else "Revisar"


REVIEW_ROUND_HELP = (f"Abre {TAB_INSIGHTS}: la mejor hasta ahora, cómo se compara con los "
                     "objetivos y dónde están las cantidades de las mejores formulaciones.")


PLOT_BO = "Término BO"
PLOT_BO_MODEL_FREE = "sin modelo: los valores medidos"


def plot_point_name(no, round_label, score_text):
    when = round_label if round_label == IMPORTED_NOTE else f"{ROUND_CAP} {round_label}"
    return f"{FORMULATION_CAP} {no}, {when}, {OVERALL_SCORE_COLUMN} {_es_dm(score_text)}"


Q2_TITLE = "¿Estamos mejorando?"


Q2_X_TITLE = f"{FORMULATION_CAP} (en orden de preparación)"


def round_tick(n):
    return f"R{n}"


STORY_ROUND_AVERAGE = f"Media de la {ROUND}"


Q5_TITLE = "¿Y ahora qué?"


def own_source(note=None):
    note = str(note or "").strip()
    if not note or note == OWN_FORMULATION_NOTE:
        return OWN_FORMULATION_KIND
    return note


ENTERED_ROUND_CAPTION = (
    f"Esta {ROUND} contiene formulaciones introducidas (el origen está en sus notas). Para "
    "tener también sugerencias de la aplicación, descártala y haz clic en Generar."
)


OFF_BY_TITLE = "Mediciones frente a metas"


ENTERED_ROUND_CAPTION = (
    f"Esta {ROUND} contiene formulaciones introducidas (el origen está en sus notas). Para "
    f"tener también sugerencias: {GENERATE_DIFFERENT_BATCH}.")
ONLY_OWN_FORMULATIONS_CAPTION = (
    f"Esta {ROUND} solo contiene tus propias formulaciones. Para tener también sugerencias: "
    f"{GENERATE_DIFFERENT_BATCH}.")


STEP_PRINT_HEADING = f"##### Descargar el libro de la {ROUND}"
DOWNLOAD_BATCH_SHEETS = f"Descargar el libro de la {ROUND} (Excel)"


def back_to_batch_label(no, n):
    return f"Volver a la {ROUND_CAP} {no}"


ENTERED_ROUND_CAPTION = (
    f"Esta {ROUND} contiene formulaciones introducidas (el origen está en sus notas). Para "
    f"tener también sugerencias: {GENERATE_DIFFERENT_BATCH}.")
ONLY_OWN_FORMULATIONS_CAPTION = (
    f"Esta {ROUND} solo contiene tus propias formulaciones. Para tener también sugerencias: "
    f"{GENERATE_DIFFERENT_BATCH}.")


PANEL_SCORE_TITLE = BEST_SO_FAR_COLUMN


REPLAY_PREV = "◀"
REPLAY_NEXT = "▶"
REPLAY_PLAY = "Reproducir las rondas"
REPLAY_STOP = "Detener"
REPLAY_BACK = "Volver a la última"
REPLAY_EARLIER = f"{ROUND_CAP} anterior"
REPLAY_LATEST = "última"


def replay_label(round_no, last):
    tail = f" ({REPLAY_LATEST})" if round_no == last else ""
    return f"**{ROUND_CAP} {round_no}** de {last}{tail}"


def replay_to(round_no):
    return f"{ROUND_CAP} {round_no}"


REPLAY_STEP_TEXT = "una cada 2 segundos"


def replay_play_help(first, last):
    return f"Rondas {first} a {last}, {REPLAY_STEP_TEXT}."


def tied_names(names):
    names = list(names)
    return ", ".join(names) + (" empatadas" if len(names) > 1 else "")


def rounds_text(rounds):
    rounds = [str(r) for r in rounds]
    if not rounds:
        return ""
    return (f"{ROUND_CAP} {rounds[0]}" if len(rounds) == 1
            else f"Rondas {', '.join(rounds)}")


def review_headline(best, names, rounds, new=True, was=None, was_names=(), was_rounds=()):
    where = rounds_text(rounds)
    head = f"Mejor {_es_dm(best)}: {tied_names(names)}" + (f" ({where})." if where else ".")
    if not new:
        return f"{head} Ninguna mejor desde entonces."
    if was is None:
        return head
    before = ", ".join(list(was_names) + ([rounds_text(was_rounds)] if was_rounds else []))
    return f"{head} Antes {_es_dm(was)}" + (f" ({before})." if before else ".")


REVIEW_EACH_FORMULATION = f"Cada {FORMULATION}"


def review_each(n):
    return f"{REVIEW_EACH_FORMULATION} ({n})"


def review_top_line(top):
    return f"{_es_dm(top)} = todas las mediciones en su objetivo"


REVIEW_SCORE_CAPTION = f"Cada punto: una {FORMULATION}, medida una vez."


def review_score_help(panel_size=None):
    text = (f"Medir de nuevo la misma {FORMULATION} podría dar una puntuación algo "
            "distinta, así que las diferencias pequeñas pueden no ser reales.")
    if panel_size:
        text += f" Cada resultado es la mediana de un panel de {panel_size}."
    return text


def review_score_title_help(definition, example=None):
    return f"{definition} {example}" if example else definition


def review_cost_example(name, value, ideal, cost):
    unit = "punto" if cost in ("1.0", "1,0") else "puntos"
    return (f"Ejemplo: {name} {_es_dm(value)} en lugar de {_es_dm(ideal)} cuesta "
            f"{_es_dm(cost)} {unit}.")


def review_targets_title(names):
    return f"La mejor hasta ahora frente a los objetivos ({tied_names(names)})"


REVIEW_PANEL_MEDIAN = "Mediana del panel"
REVIEW_MEASURED = "Valor medido"


def review_targets_axis(label, low, high):
    return f"{label} ({_es_dm(low)}–{_es_dm(high)})"


REVIEW_KEY_TARGET = "Objetivo"
REVIEW_KEY_ON = "Mejor, en el objetivo"
REVIEW_KEY_NO_TARGET = "Mejor, sin objetivo"
REVIEW_HIGHER = "cuanto más alto, mejor"
REVIEW_LOWER = "cuanto más bajo, mejor"


def review_target_value(value, target=None, gap=None, goal="target"):
    value = _es_dm(value)
    if goal == "max":
        return f"{value} ({REVIEW_HIGHER})"
    if goal == "min":
        return f"{value} ({REVIEW_LOWER})"
    target = _es_dm(target)
    return (f"{value} (objetivo {target}, {_es_dm(gap)})" if gap
            else f"{value} (objetivo {target})")


REVIEW_TOP_COUNT = 3


def review_top_rule(count=REVIEW_TOP_COUNT):
    return f"las {count} con mayor {OVERALL_SCORE_COLUMN} hasta ahora (empates incluidos)"


def review_amounts_title(n, count=REVIEW_TOP_COUNT):
    if n == 1:
        return f"Cantidades en la mejor {FORMULATION}"
    if n <= int(count):
        return f"Cantidades en las {n} mejores formulaciones"
    # "top" (more than `count`, ties at the last place): said as the ties.
    return f"Cantidades en las {n} mejores formulaciones (con empates)"


def review_amounts_help(count=REVIEW_TOP_COUNT):
    return (f"Mejores: {review_top_rule(count)}. Cada fila es un "
            "ingrediente o parámetro entre sus límites: con contorno, permitido pero no "
            "probado; gris, el rango probado; azul, el rango de las mejores; las marcas, la "
            "mejor hasta ahora.")


def review_amounts_linked(n, total, settings=False):
    if settings:
        return f"Estos {n} ingredientes suman {_es_dm(total)}; los parámetros van aparte."
    return f"Estos {n} ingredientes suman {_es_dm(total)}, así que se mueven juntos."


REVIEW_ALLOWED = "Permitido, no probado"


def review_tried(n):
    return f"Probado ({n})"


def review_top_key(names, count=REVIEW_TOP_COUNT):
    names = list(names)
    rule = f" ({count} más empates)" if len(names) > int(count) else ""
    return f"Las {len(names)} mejores{rule}: {', '.join(names)}"


def review_best_key(name, tied=False):
    return f"{name} (empatada)" if tied else name


REVIEW_AT_UPPER = "en el límite superior"
REVIEW_AT_LOWER = "en el límite inferior"


def review_limit_help(names, upper=True):
    names = list(names)
    verb = "usa" if len(names) == 1 else "usan"
    most, change = ("máximo", "subirlo") if upper else ("mínimo", "bajarlo")
    return (f"{', '.join(names)} {verb} lo {most} que permite este límite. "
            f"Puedes {change} en Configurar.")


def start_round_label(n):
    return f"Empezar la {ROUND_CAP} {n}"


REVIEW_REPLAY_HELP = (f"◀ ▶ avanzan o retroceden una {ROUND}; Reproducir las muestra una tras "
                      f"otra. El titular y los gráficos muestran esa {ROUND}.")


def limit_definition(upper=True):
    if upper:
        return ("En el límite superior: la cantidad es la más alta que permitiste; puedes "
                "subirla en Configurar.")
    return ("En el límite inferior: la cantidad es la más baja que permitiste; puedes "
            "bajarla en Configurar.")


def method_definitions(top="100", span="15", count=REVIEW_TOP_COUNT, once=True, limits=()):
    cost = (f"1/{_es_dm(span)}" if span
            else f"1/({HIGHEST_MEASURABLE_LABEL} − {LOWEST_MEASURABLE_LABEL})")
    # The label already says "hasta ahora"; Spanish does not repeat it.
    best = f"la {OVERALL_SCORE_COLUMN} más alta."
    if once:
        best += f" Cada {FORMULATION} se prepara una vez y se mide una vez."
    return (
        f"{OVERALL_SCORE_COLUMN}: {_es_dm(top)} = todas las mediciones en su objetivo. Cada "
        f"{MEASUREMENT} aporta su peso; cada unidad de desviación cuesta {cost} de ese peso.",
        f"{ROUND_CAP}: las formulaciones preparadas y catadas juntas.",
        f"{BEST_SO_FAR_COLUMN}: {best}",
        f"Mejores formulaciones: {review_top_rule(count)}.",
        "Sugerencias: las mejores apuestas para superar a la mejor hasta ahora, sopesando lo "
        "buenas que parecen y la incertidumbre del modelo.",
    ) + tuple(limit_definition(kind == "upper") for kind in ("upper", "lower")
              if kind in limits)


# ------------------------------------------------------------------ #
# Translator notes
# ------------------------------------------------------------------ #
# The drafters' notes, one block per wording.py range (line numbers as
# drafted). UNSURE lines marked stored/read-back are for Task 10, which
# keeps stored values English and makes readers accept both languages.
#
# wording.py lines 71–1310:
# NEW TERMS: english → español (one per line; unified across the four drafts; see the glossary above)
# set-up (noun) / Set up (tab, in prose) → configuración / Configurar
# workbook → libro
# sheet → hoja
# app → la aplicación
# pilot (the yogurt pilot) → piloto (el piloto de yogur)
# example (burger example) → ejemplo (el ejemplo de la hamburguesa)
# tasting → cata
# records (Preparation and records) → registros
# record (verb, results) → registrar; Recorded → Registrada
# trial → prueba
# engine → motor
# delete → eliminar
# clear (project contents, a cell) → vaciar; Method cleared → Método borrado (a text field)
# Start … over (sample) → reiniciar
# Saved copies (sidebar heading) → Copias guardadas
# Reload project → Recargar el proyecto
# enter (a value) → introducir; type → escribir
# allowed amounts → cantidades permitidas
# Less-tried area → Zona menos probada
# tied → empate / empatada
# Vendor / SKU / Lot / Actual amounts → Proveedor / SKU / Lote / Cantidades reales
# partly filled → rellenada(s) en parte
# not measured → sin medir
# waiting for → a la espera de
# list joiner → _es_join (here; the only one in the module): "y"→"e" before i/hi, "o"→"u" before o/ho
# UNSURE: NOT_SCORED — stored/read-back (workbook column header, note marker; ui_batch, food_bo:5574)
# UNSURE: NOTE — stored/read-back (workbook column header food_bo:5185/5425/5788, dataframe key)
# UNSURE: OWN_FORMULATION_NOTE — stored/read-back (saved as a row's note; ui_batch:1189 compares notes with it)
# UNSURE: repeat_of_formulation — stored (prefills the note box, saved as the note)
# UNSURE: not_scored_with_note — stored (note written to the project); note_reason here strips both "Sin puntuar ·" and "Not scored ·"
# UNSURE: note_reason — reads stored notes; hard-codes the English marker in _ES_NOT_SCORED_EN (could use wording.EN.NOT_SCORED instead)
# UNSURE: RECORD_FIELD_LABELS — read-back (custom_records:71 refuses user field names equal to these labels; should accept both languages)
# UNSURE: METHOD_SHEET_HEADING — workbook text; check it is not read back
# UNSURE: SAFETY_COPY_REASONS — keys are file-name suffixes (kept); values display only
# UNSURE: SCORE_WORD_UNITS — compared with user-typed units; Spanish words replace English, so a unit "points" in an English project is no longer left off in Spanish (union of both would need a longer tuple)
# UNSURE: WIDEN_RANGE_HINT — literal (defined before LOWEST_/HIGHEST_MEASURABLE_LABEL, as in English); its words equal those labels now — keep them pinned together
# UNSURE: TOTAL_ROW, TOTAL_LABEL, DOES_NOT_APPLY — identical to English by nature ("Total", "—"); need IDENTICAL_OK entries in the parity test
# UNSURE: compare_key_help — row default "ingredient" kept English: ui_batch passes internal "ingredient"/"setting"
# UNSURE: ui_helpers.plural(n, word) appends "s": breaks "formulación"→"formulacions", "medición", "parámetro de proceso" in held_text/holds/count_text passed into this section
# UNSURE: wording.for_project replaces English "formulations"→"trials"; the Spanish for_project (section C) handles Spanish text
# UNSURE: _SAMPLE_PROVENANCE_FACTS — sample ingredient names (soy protein isolate, tricalcium phosphate) translated in prose; project name "Yogurt pilot - all 10 Rounds" kept English
# PUBLIC NAMES: 245
#
# wording.py lines 1311–2714:
# NEW TERMS: english → español (one per line; unified across the four drafts; see the glossary above)
# delete → eliminar
# record / recorded → registrar / registrada
# made (a formulation) → preparada (from "Preparar una ronda")
# enter (a value) → introducir ("Introduce un número."); set (a value) → indicar / fijar
# clear (a cell) → vaciar
# correct (a formulation) → corregir
# discard → descartar
# goal → meta (GOAL_LABEL = SCORE_TARGET_COLUMN = "Meta"); target → objetivo
# overall score → puntuación global
# share (of score, bare) → peso
# range (Range column) → rango
# baseline → valor base
# vendor → proveedor
# SKU → SKU
# at least / at most → como mínimo / como máximo (labels, limit kinds and sentences alike)
# finished-product limit → límite del producto terminado
# default batch size → tamaño de lote predeterminado
# (model) settings / recommended settings → configuración / configuración recomendada
# advanced → avanzado
# kernel / lengthscale prior / noise / acquisition → kernel / prior de la escala de longitud / ruido / adquisición
# measured (column) → medido
# off by → desviación
# points earned → puntos obtenidos
# higher / lower is better → cuanto más alto / más bajo, mejor
# above / below target → por encima / por debajo del objetivo
# panel median → mediana del panel
# new best (tied) → nueva mejor (empate)
# workbook → libro
# app → la aplicación
# row → fila
# Status (Set-up sheet column) → Estado
# Fixed at → Fijo en
# Ingredient properties (fold, section C) → Propiedades de los ingredientes
# UNSURE: NAME_LABEL, LOWEST_LABEL, HIGHEST_LABEL, UNIT_LABEL, TYPE_LABEL, BASELINE_LABEL, VENDOR_LABEL, SKU_LABEL — stored/read-back: ingredients file and Set-up sheet headers read back by food_bo
# UNSURE: KIND_INGREDIENT, KIND_SETTING — stored/read-back: Type cell values read back (food_bo `kind == wording.KIND_SETTING`)
# UNSURE: GOAL_LABELS (values), GOAL_LABEL, MEASUREMENT_COLUMN, SHARE_COLUMN, LOWEST_MEASURABLE_LABEL, HIGHEST_MEASURABLE_LABEL, TARGET_LABEL — stored/read-back: measurements grid/sheet values mapped back to keys
# UNSURE: OVERALL_SCORE_COLUMN, BEST_SO_FAR_COLUMN, DATE_RECORDED_COLUMN, MEASURED_COLUMN, AMOUNT_COLUMN, STATUS_LABEL, fixed_status — stored/read-back: workbook headers; also in food_bo's reserved-name list (food_bo.py ~65–78)
# UNSURE: PROPERTIES_ROW_COLUMN — stored/read-back + reserved name (a project may not name an ingredient/property "Ingredient"; Spanish "Ingrediente" must also be refused?)
# UNSURE: IMPORTED_NOTE — stored/read-back: written into project files as the note of imported rows
# UNSURE: KERNEL_OPTIONS, LENGTHSCALE_PRIOR_OPTIONS, NOISE_OPTIONS, ACQUISITION_OPTIONS — kept English on purpose (validated against stored config); byte-identical, needs allow-list; also KERNEL_LABEL "Kernel"
# UNSURE: SORT_OPTIONS / SORT_* — matched in food_bo.history_frame(order=…); fine while both read wording, but the default arg is bound at import
# UNSURE: saved, added, deleted — take number_list() of one or many names; "Guardado: X." form avoids agreement
# UNSURE: rows_before_saved, loaded, imported, limit_went_with_it — detect "1 …" in the count text from ui_helpers.plural to agree in number
# PUBLIC NAMES: 307 (English range: 307). DELETE_FORMULATIONS_HEADING, FORMULATIONS_TO_DELETE_LABEL, UPLOAD_FORMULATIONS_FILE_LABEL spell "formulaciones" literally: English builds the plural as FORMULATION + "s".
#
# wording.py lines 2716–4636:
# NEW TERMS: english → español (one per line; unified across the four drafts; see the glossary above)
# the app → la aplicación
# workbook → libro
# sheet (workbook) → hoja
# grid → tabla
# Enter (a value) → Introduce; Type → Escribe
# delete → eliminar; clear (a cell) → vaciar
# tick (a box) → marcar; Tick (column) → Marca
# Lot / Lots → Lote / Lotes
# Actual (column) → Real
# Made by → Preparado por (make a formulation → preparar)
# At least / At most / Between / Exactly → Como mínimo / Como máximo / Entre / Exactamente
# Write it as → Expresar como
# calculated (WORKED_OUT) → calculado; "is calculated" in sentences → se calcula
# a calculation in an Excel cell → una fórmula (the app's own calculations stay "cálculo")
# goal → meta
# baseline → valor base
# loosen (a limit) → relajar
# blend → mezcla; Blend compositions → Composición de las mezclas
# Composition (%) / make-up → Composición (%) / composición
# Part / Part of → Parte / Parte de
# Single ingredient → Ingrediente individual
# Pre-mix: keep proportions fixed → Premezcla: proporciones fijas
# Blend: vary each ingredient → Mezcla: variar cada ingrediente
# trial (process-only project) → prueba (feminine, matches formulación)
# bench records → registros de laboratorio
# Additional records → Registros adicionales
# Recorded amounts → Cantidades registradas
# Actual amounts (note marker) → Cantidades reales
# Edit calculation → Editar cálculo
# Calculation help → Ayuda para cálculos
# On target / too high / too low → En el objetivo / por encima / por debajo
# Vendor → Proveedor
# Round with no number → ronda (lower case); with a number → Ronda 3
# UNSURE:
# TICK_COLUMN, PERCENT_COLUMN, SETTINGS_SHEET_HEADING, MEASUREMENTS_SHEET_HEADING, LIMITS_SHEET_HEADING, PROPERTY_LIMITS_SHEET_HEADING — stored/read-back (workbook headings; MEASUREMENTS_SHEET_HEADING is matched in food_bo/workbook_flow)
# SHEET_NONE, TICK_BOX, TICKED_BOX, MADE_BY_FOOTER, RECORDED_AMOUNTS — stored/read-back (cell values compared on upload; TICK_BOX/TICKED_BOX unchanged symbols)
# ALL_FORMULATIONS_SHEET, SET_UP_SHEET, INGREDIENTS_SHEET, LOTS_SHEET, BENCH_RECORDS_SHEET, CUSTOM_RECORDS_HEADING — stored/read-back (sheet names); ALL_FORMULATIONS_SHEET no longer built from FORMULATION (plural)
# batch_sheet_name, formulation_sheet_name, premix_sheet_name, sheet_measurement_label, worked_out_label — stored/read-back (sheet names / row labels matched on upload); "Premezcla · " is 2 chars longer than "Pre-mix · " against Excel's 31-char sheet-name limit
# FORMULA_LABEL, PART_OF_LABEL, MADE_AS_LABEL, PREMIX_SHARE_LABEL, PART_LABEL — stored/read-back (grid columns and ingredients-file headers)
# LOT_COLUMN, ACTUAL_COLUMN, MADE_BY_COLUMN, ROUND_TOTAL_COLUMN, PREMIX_LOT_LABEL, PREMIX_BLENDED_BY_LABEL, PREMIX_BLENDED_ON_LABEL, PREMIX_BLEND_TIME_LABEL, BENCH_RECORD_COLUMNS, CUSTOM_SCOPE_LABEL, CUSTOM_SUBJECT, CUSTOM_FIELD_NAME-related headers — stored/read-back (workbook headers)
# WORKED_OUT, CALCULATED_RANGE, SUM_OF_ITS_PARTS — stored/read-back (range-cell placeholders compared in food_bo)
# PREMIX_MADE_AS_BOUGHT_IN, PREMIX_MADE_AS_PORTIONED, PREMIX_MADE_AS_WEIGHED — stored/read-back (select values, ingredients file, premix_mode compared against them)
# AMOUNTS_AS_WEIGHED, EDITED_FORMULATION — stored/read-back (written into a formulation's stored note)
# REST_TOKEN — stored/read-back (calculation built-in word; spec §17 keeps stored formulas English)
# OLD_VARIABLE_BLEND_MODE, OLD_MADE_AS_LABEL, OLD_CALCULATED_LABEL, OLD_CALCULATED_RANGE, PREMIX_MADE_AS_PORTIONED_WAS, OLD_VARIABLE_RATIO_MODE, OLD_WEIGHED_MODE, OLD_SINGLE_MODE, OLD_COMPOSITION_LABEL, OLD_COMPOSITION_LABEL_UNHYPHENATED — stored/read-back legacy English spellings of old files, never shown: deliberately left identical to English (needs the identical-string allow-list); readers should probably also accept the English current values (e.g. "Pre-mix: keep proportions fixed")
# INGREDIENTS_TEMPLATE_FILE_NAME — translated file name; harmless unless something matches on it
# LIMIT_KIND_*, PERCENT_OF_BATCH_SIZE_UNIT — compared in ui_setup within a run only
# EXACTLY_ONE_INGREDIENT, CALCULATION_TERMS_TABLE, CALCULATION_SYNTAX_DETAILS, FORMULA_UNREADABLE — calculation examples use "1,5"/"0,5" and "% de tamaño de lote"; correct only if the Spanish parser accepts the decimal comma and "% de" (spec §17 leaves the comma to the builder). Example ingredient names translated (Harina, Almidón, Agua)
# BLEND_OILS_EXAMPLE — keeps the sample's English row names (Fats and oils, Coconut oil, Sunflower oil) because the caption only shows when those exact stored names exist
# composition_basis_caption — `basis` is an English literal built in ui_setup.py:1061 ("by mass" / "on a shared … basis"); needs moving into wording to translate
# for_project — replaces Spanish phrases; relies on VARIABLES_HEADER, INGREDIENT_OR_SETTING_LABEL, AMOUNTS_TO_MAKE_IT_HEADING, KIND_SETTING from other ranges; "pesar las formulaciones" mirrors a dead English replacement
# reserved_name_message — suggests "{name} 2" instead of an English-style "{name}s" plural
# premix_needs_parts — names the tab "Configurar" literally where English reuses SET_UP_SHEET (the Spanish sheet is "Configuración")
# AND_JOIN — " y " (food_bo joins with it directly, so the "e" before i/hi rule does not apply there; _es_join in section A does apply it)
# PUBLIC NAMES: 363
#
# wording.py lines 4589–5462:
# NEW TERMS: english → español (one per line; unified across the four drafts; see the glossary above)
# the app → la aplicación
# workbook → libro (Round workbook → libro de la ronda)
# sheet / sheet tab → hoja / pestaña
# enter (data, results) → introducir
# goal (of a measurement) → meta  (Target stays Objetivo)
# Range (measurement column) / calculated range → Rango / rango
# waiting (cell value) → pendiente; waiting for (sentence) → a la espera de
# Repeat / Repeats → Repetición / Repeticiones
# tick / untick (checkbox) → marcar la casilla / desmarcar la casilla
# Top (formulations, ties included) → mejores (… con empates)
# tied → empatada(s)
# made / tasted → preparadas / catadas (in order made → en orden de preparación)
# a calculation in an Excel cell → una fórmula
# Play / Stop (replay) → Reproducir / Detener
# headline → titular
# blends → mezclas
# pair / pairs → par / pares
# at upper / lower limit → en el límite superior / inferior
# Definitions → Definiciones
# Next best → Siguiente mejor
# Select (a button by name) → Selecciona
# UNSURE: OVERVIEW_SHEET, PREPARATION_SHEET, RESULTS_SHEET — stored/read-back (food_bo.py:5503 and ui_batch.py:1265 look sheets up by name)
# UNSURE: ACTUAL_SHEET_HEADING — stored/read-back (workbook_flow.py:351 finds the block by this text)
# UNSURE: INGREDIENT_OR_SETTING_COLUMN — workbook header, possibly read back
# UNSURE: PREMIX_LOT_ON_PREPARATION — stored/read-back (the reader skips this text, food_bo.py:5664)
# UNSURE: FILL_TO_TOTAL_IMPORT_ALIASES — stored/read-back; built from Spanish FILL_TO_TOTAL/REST_TOKEN, so the English aliases must be added by the reader (§17)
# UNSURE: own_source — compares a stored note with OWN_FORMULATION_NOTE; stored notes are English
# UNSURE: plot_point_name — compares with IMPORTED_NOTE; fine only while ui_insights passes the display constant (it does, ui_insights.py:1470)
# UNSURE: score_shown — now "98,3"; ui_results.py keeps it as text (line 983), check nothing parses it with float()
# UNSURE: WORKBOOK_TABS_HELP — quotes the start of PRINT_PACK_CHECKBOX literally (“Incluir una página por formulación”), as English does; keep the two in step
# UNSURE: CALCULATION_USE_FILL_BUTTON — same text as FILL_TO_TOTAL (the mode option); English differs ("Use fill to total")
# UNSURE: CALCULATION_BATCH_SIZE_BUTTON — the editor's JS still inserts the English token 'batch size' and draws a literal " % of " (calculation_editor.py:77,94,111), not wording
# UNSURE: _contiguous, _es_span, _es_dm — private helpers defined here; _es_span uses section A's _es_join, import_spreadsheet_formula uses section B's _cell_text
# UNSURE: ENTERED_ROUND_CAPTION (×3), ONLY_OWN_FORMULATIONS_CAPTION (×2 here, ×1 in A) — redefined, as in English; the last one wins
# PUBLIC NAMES: 171 (168 unique; ENTERED_ROUND_CAPTION ×3 and ONLY_OWN_FORMULATIONS_CAPTION ×2, as in English)
