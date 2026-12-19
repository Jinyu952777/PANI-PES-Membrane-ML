#!/usr/bin/env python3
"""Evaluate the manuscript models on their fixed literature validation sets."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_models import (
    FINAL_NAMES, ROOT, load_historical, frozen_predictions, member_predictions, metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/prediction')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    predictions = []
    statistics = []
    candidate_statistics = []
    for target, algorithm in FINAL_NAMES.items():
        data, features, _, _, _, _, _, model_path, unit, _, _ = load_historical(target)
        archived = frozen_predictions(target, data)
        reference = archived.loc[archived.algorithm.eq(algorithm) & archived.role.eq('Fixed_Test')].copy()
        validation = data.set_index('observation_id').loc[reference.observation_id]
        assert validation.Split.eq('Fixed_Test').all()
        model = joblib.load(model_path)
        inputs = validation[features]
        predicted = model.predict(inputs) if target == 'Conductivity' else member_predictions(model, inputs)
        if target == 'Rejection':
            predicted = np.clip(predicted, 0, 100)
        measured = validation.response_model_scale.to_numpy()
        np.testing.assert_allclose(predicted, reference.predicted, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(measured, reference.observed, rtol=1e-10, atol=1e-10)
        predictions.append(pd.DataFrame({
            'target': target, 'algorithm': algorithm, 'observation_id': reference.observation_id,
            'observed': measured, 'predicted': predicted,
        }))
        statistics.append({'target': target, 'algorithm': algorithm, 'scale': unit,
                           **metrics(measured, predicted)})
        for name, group in archived.loc[archived.role.eq('Fixed_Test')].groupby('algorithm'):
            candidate_statistics.append({'target': target, 'algorithm': name, 'scale': unit,
                                         **metrics(group.observed, group.predicted)})
    pd.concat(predictions, ignore_index=True).to_csv(args.out / 'validation_predictions.csv', index=False)
    result = pd.DataFrame(statistics)
    result.to_csv(args.out / 'validation_metrics.csv', index=False)
    pd.DataFrame(candidate_statistics).to_csv(args.out / 'candidate_validation_metrics.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
