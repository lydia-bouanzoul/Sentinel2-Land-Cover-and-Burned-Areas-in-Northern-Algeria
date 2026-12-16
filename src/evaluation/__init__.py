"""Task 5 part 1 (student 1): the shared evaluator, the baselines, the demo application and the data
pipeline modules (A1-A9). See src/evaluation/README.md.

Modules
    metrics           scoring functions: valid pixels, confusion counts, IoU/Dice/precision/recall,
                      threshold choice, tile-bootstrap confidence intervals, burned hectares
    evaluator         event loading, threshold choice, event / macro / pooled rows, CSV / JSON outputs
    run_evaluation    command line of the evaluator (python -m src.evaluation.run_evaluation)
    baselines         offset-corrected dNBR and pixel Random Forest, in the shared prediction format
    synthetic         synthetic fire events, so everything runs without the team Drive data

The data-pipeline modules live at the top level of `src`: inventory (A1), preprocess (A2),
mask_audit (A3), make_manifest (A4), compare (A8), demo_predict (A9) and task5_app (A9 GUI).

Attributes are imported lazily (PEP 562) so that `python -m src.evaluation.run_evaluation` and the
other command lines run without importing the whole package first.
"""
_EXPORTS = {
    'DEFAULT_GRID': '.evaluator', 'Event': '.evaluator', 'choose_threshold': '.evaluator',
    'evaluate_methods': '.evaluator', 'FIELDS': '.evaluator', 'load_pred': '.evaluator',
    'counts_to_metrics': '.evaluator', 'tile_bootstrap_ci': '.evaluator',
    'confusion_counts': '.metrics', 'metrics_from_counts': '.metrics', 'segmentation_metrics': '.metrics',
    'per_tile_counts': '.metrics', 'bootstrap_ci_counts': '.metrics', 'best_threshold_on_val': '.metrics',
    'burned_area_ha': '.metrics',
    'dnbr_tiles': '.baselines', 'event_offset': '.baselines', 'pixel_features': '.baselines',
    'train_pixel_rf': '.baselines', 'write_dnbr_preds': '.baselines', 'write_rf_preds': '.baselines',
    'stored_offset': '.baselines', 'dnbr_event_mask': '.baselines',
    'build_synthetic_event': '.synthetic', 'write_mini_config': '.synthetic',
    'write_synthetic_project': '.synthetic',
}


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}; the submodules are '
                              'metrics, evaluator, run_evaluation, baselines, synthetic (see README.md)')
    from importlib import import_module
    value = getattr(import_module(mod, __package__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
