"""Decode literal author CSV parameters, without sampling or default merging.

The source is a union CSV. Absent model-specific fields remain absent. Nullable
tree depth/features/leaf limits map R's NA to None, as in upstream modify_config.
Any other NA is omitted and uses the original constructor's own signature.
"""
from decimal import Decimal, InvalidOperation
import math

BOOL_KEYS = {
    'model__bootstrap', 'model__lr_scheduler', 'model__use_checkpoints',
    'model__module__prenormalization', 'model__module__token_bias',
    'transform__2__deactivated', 'transform__0__keep_removed_features',
    'regression', 'data__regression', 'data__categorical', 'transformed_target',
    'one_hot_encoder', 'use_gpu',
}
INT_KEYS = {
    'model__batch_size', 'model__max_epochs', 'model__n_estimators',
    'model__min_samples_leaf', 'model__min_samples_split', 'model__max_depth',
    'model__max_leaf_nodes', 'model__n_iter_no_change',
    'model__module__n_layers', 'model__module__n_heads', 'model__module__d',
    'model__module__d_embedding', 'model__module__d_token',
    'transform__1__num_features', 'max_train_samples', 'max_val_samples',
    'max_test_samples', 'd_token',
}
STRING_KEYS = {
    'model_name', 'model_type', 'model__device', 'model__criterion', 'model__loss',
    'model__module__activation', 'model__module__normalization',
    'model__module__initialization', 'model__module__kv_compression_sharing',
    'model__optimizer', 'n_iter', 'data__method_name',
}
NULLABLE_TREE = {'model__max_depth', 'model__max_features', 'model__max_leaf_nodes'}
MISSING = {'', 'NA', 'NaN'}


def decode(key, literal):
    """No truthiness conversion: '0' and 'FALSE' are both false."""
    assert isinstance(literal, str) and literal not in MISSING, (key, literal)
    if key in BOOL_KEYS:
        assert literal.lower() in {'true', 'false', '1', '0'}, (key, literal)
        return literal.lower() in {'true', '1'}
    if key in STRING_KEYS or key.endswith(('__method_name', '__type', '__apply_on', '__model_to_use', '__covariance_estimation')):
        return literal
    if literal in {'None', 'null'}:
        assert key in NULLABLE_TREE
        return None
    if key == 'model__max_features' and literal in {'sqrt', 'log2', 'auto'}:
        return literal
    if key in INT_KEYS:
        number = Decimal(literal)
        assert number.is_finite() and number == number.to_integral_value(), (key, literal)
        return int(number)
    number = float(literal)
    assert math.isfinite(number), (key, literal)
    return number


def configuration(row, metadata, device):
    """Preserve logged params, adapt only task transport/device and apply_on."""
    fields = row['fields']
    cfg = {}
    omitted = []
    for key, literal in fields.items():
        if not key.startswith(('model__', 'transform__')):
            continue
        if literal in MISSING:
            omitted.append(key)
            continue
        cfg[key] = decode(key, literal)
    model = row['model']
    if model in {'rf', 'gbt'}:
        for key in NULLABLE_TREE:
            if fields.get(key) == 'NA':
                cfg[key] = None
    for key in ('model_name', 'model_type', 'n_iter', 'train_prop', 'val_test_prop',
                'max_train_samples', 'max_val_samples', 'max_test_samples', 'regression'):
        assert fields.get(key) not in MISSING, ('Required source setting missing', key)
        cfg[key] = decode(key, fields[key])
    assert not cfg['regression'] and not metadata['categorical']
    assert cfg['n_iter'] == 'auto' and cfg['max_train_samples'] == 10000
    assert fields['data__method_name'] == 'real_data'
    cfg.update(data__keyword=int(metadata['task']), data__method_name='openml_no_transform',
               data__regression=False, data__categorical=False)
    for key in ('transformed_target', 'one_hot_encoder'):
        if fields.get(key) not in MISSING:
            cfg[key] = decode(key, fields[key])
    if model in {'resnet', 'ft_transformer'}:
        assert cfg['model__max_epochs'] == 300
        cfg['model__device'] = device
        cfg['use_gpu'] = device == 'cuda'
    for key in list(cfg):
        if key.endswith('__method_name') and key.startswith('transform__'):
            cfg.setdefault(key.replace('__method_name', '__apply_on'), 'all')
    recipe = {k: v for k, v in cfg.items() if k.startswith('transform__')}
    proof = dict(
        source_record=row['source_record'], source_record_sha256=row['source_record_sha256'],
        source_dataset_name=fields['data__keyword'], processed_task=metadata['task'],
        processed_dataset_id=metadata['dataset_id'], no_default_config_merged=True,
        nullable_tree_fields={k: None for k in NULLABLE_TREE if model in {'rf','gbt'} and fields.get(k) == 'NA'},
        omitted_union_columns=omitted,
        transport_changes=['real_data/name to checksum-pinned processed OpenML task', 'numeric apply_on=all', 'device placement'],
        limit='Published-parameter rerun on the pinned processed dataset; not the historical random-search/shuffle replay',
    )
    return cfg, recipe, proof
