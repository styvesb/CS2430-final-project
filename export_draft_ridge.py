"""Fit selected draft Ridge once on frozen train; validate/export, never evaluate test.

No hyperparameter search. Matches benchmark_ridge_inference.py draft training:
float32 C-order flattening, StandardScaler, Ridge(alpha=10000, solver='cholesky').
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset_utils import ROW_METADATA, WORKLOAD, validate_metadata, save_npz
from residency.artifact import RidgeArtifact


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def selected_rows(path, name, indices):
    """Read selected NPY rows from a ZIP member without materializing test rows.

    ZIP decompression may traverse excluded bytes to seek forward; excluded
    feature/label rows are never converted to arrays or inspected/evaluated.
    """
    with zipfile.ZipFile(path) as archive, archive.open(name + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY version')
        if fortran or dtype.hasobject or not shape or indices[-1] >= shape[0]:
            raise ValueError('Expected C-order numeric arrays')
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        start = stream.tell()
        result = np.empty((len(indices), *shape[1:]), dtype=dtype)
        for out, index in enumerate(indices):
            stream.seek(start + int(index) * row_bytes)
            raw = stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError('Truncated dataset')
            result[out] = np.frombuffer(raw, dtype=dtype).reshape(shape[1:])
        return result


def load_training_validation(path):
    with np.load(path, allow_pickle=False) as source:
        if int(source['schema_version']) != 3 or str(source['workload_sha256']) != sha256(WORKLOAD):
            raise ValueError('Dataset does not match frozen workload schema/hash')
        splits = source['splits']
        indices = np.flatnonzero(np.isin(splits, ['train', 'validation']))
        if not len(indices):
            raise ValueError('No training/validation rows')
        metadata = {key: source[key][indices] for key in ROW_METADATA}
    validate_metadata(metadata)
    x = selected_rows(path, 'X', indices)
    y = selected_rows(path, 'Y', indices)
    if (x.shape != (len(indices), 2, 2048) or y.shape != (len(indices), 48, 128)
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError('Invalid train/validation features or labels')
    train = metadata['splits'] == 'train'
    validation = metadata['splits'] == 'validation'
    if not train.any() or not validation.any():
        raise ValueError('Both frozen train and validation must be nonempty')
    return x, y, train, validation, metadata


def recall(scores, labels, k):
    ids = np.argpartition(scores, -k, axis=2)[:, :, -k:]
    return float(np.take_along_axis(labels, ids, axis=2).sum() / labels.sum())


def export(dataset, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    x, y, train, validation, rows = load_training_validation(dataset)
    print(f'Train={int(train.sum())}; validation={int(validation.sum())}; test excluded', flush=True)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train].astype(np.float32).reshape(-1, 4096))
    model = Ridge(alpha=10000., solver='cholesky')
    start = time.monotonic()
    model.fit(x_train, y[train].astype(np.float32).reshape(int(train.sum()), 6144))
    del x_train
    print(f'Selected fit completed in {time.monotonic()-start:.1f}s', flush=True)
    metadata = {'schema_version': 1, 'alpha': 10000., 'solver': 'cholesky',
                'fit_intercept': True, 'feature_order': 'draft_step,hidden_dimension',
                'output_order': 'layer,expert', 'preprocessing': 'float16,float32,standard_scaler',
                'dataset_path': str(dataset.resolve()), 'dataset_sha256': sha256(dataset),
                'workload_sha256': sha256(WORKLOAD), 'train_passes': int(train.sum()),
                'validation_passes': int(validation.sum()), 'test_evaluated': False,
                'training_prompt_ids': sorted(set(rows['prompt_ids'][train].tolist())),
                'validation_prompt_ids': sorted(set(rows['prompt_ids'][validation].tolist())),
                'python': platform.python_version(), 'numpy': np.__version__,
                'sklearn': sklearn.__version__, 'export_source_sha256': sha256(__file__),
                'scaler_n_samples_seen': int(scaler.n_samples_seen_)}
    artifact_path = output_dir / 'draft_ridge.npz'
    save_npz(artifact_path, coef=model.coef_, intercept=model.intercept_,
             mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
             metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    artifact = RidgeArtifact(artifact_path)
    features = x[validation]
    reference = model.predict(scaler.transform(features.astype(np.float32).reshape(-1, 4096))).reshape(-1, 48, 128)
    exported = np.stack([artifact.predict(feature) for feature in features])
    np.testing.assert_allclose(exported, reference, rtol=1e-4, atol=1e-5)
    results = {str(k): {'sklearn': recall(reference, y[validation], k),
                        'exported': recall(exported, y[validation], k)} for k in (8, 16)}
    expected = {'8': .4269, '16': .6874}
    # Prior results are reported to 0.01 percentage points: allow rounding plus
    # tiny rank-boundary changes; do not tune/refit if reproduction fails.
    tolerance = 0.0001
    matches = all(abs(results[k]['exported'] - expected[k]) <= tolerance for k in expected)
    report = {**metadata, 'artifact_sha256': sha256(artifact_path), 'recall': results,
              'expected_recall': expected, 'recall_absolute_tolerance': tolerance,
              'matches_previous_validation': matches, 'projection_allclose': True,
              'projection_rtol': 1e-4, 'projection_atol': 1e-5,
              'max_abs_difference': float(np.max(np.abs(exported-reference)))}
    (output_dir / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('recall','matches_previous_validation','max_abs_difference')}, indent=2), flush=True)
    if not matches:
        raise RuntimeError('Previous validation recall did not reproduce; report retained, no tuning performed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        export(args.dataset, args.output_dir)


if __name__ == '__main__':
    main()
