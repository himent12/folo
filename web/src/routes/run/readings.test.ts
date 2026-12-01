// Failure titles/summaries and removed-dataset evaluation split inference (`./readings`).
import { describe, expect, it } from 'vitest';
import { scoresTitle } from '$lib/evaluated';
import { failedTitle, failureSummary, goneEvalOn } from './readings';
import { makeLog } from './testHelpers';

describe('readings: failure copy and goneEvalOn', () => {
  it('derives failedTitle from epoch/steps and maps error codes to plain summaries', () => {
    expect(failedTitle({ epoch: 1, step: 25, steps_per_epoch: 13 })).toBe('Failed in epoch 2');
    expect(failedTitle({ epoch: 2, step: 25, steps_per_epoch: 13 })).toBe('Failed in epoch 2');
    expect(failedTitle({ epoch: 0, step: 0, steps_per_epoch: 0 })).toBe('Failed before training started');

    expect(failureSummary('data_error', 'bccd-copy')).toBe('Files of dataset bccd-copy went missing or changed during training.');
    expect(failureSummary('training_failed', 'x')).toBe('Training diverged or produced no usable batch.');
    expect(failureSummary(undefined, 'x')).toBeNull();
    expect(failureSummary('data_error', 'gone-soon', false)).toBe('The files of dataset gone-soon are missing or could not be read.');
    expect(failureSummary('io_error', 'x', false)).toBe('Reading or writing a file failed.');
    expect(failureSummary('some_new_code', 'x')).toBeNull();
  });

  it('keeps Validation for removed datasets unless trainer logs warned of train-split fallback', () => {
    expect(scoresTitle(goneEvalOn('bccd', [makeLog('epoch 1/3: loss 13.998')]))).toBe('Validation');
    const onTrain = goneEvalOn('bccd', [makeLog('the dataset has no validation images; validating on the training split', 'warn')]);
    expect(scoresTitle(onTrain)).toBe('Training-split');
    expect(onTrain.fallback?.message).toBe('bccd has no validation images');
  });
});
