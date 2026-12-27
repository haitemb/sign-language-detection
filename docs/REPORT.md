# Sign recognition | Retraining report

The selected LSTM correctly classified **148 of 153 clips** (96.7%) with **0.965 macro F1**. All clips came from the same signer. The test split was reserved for the new model, with 6 to 14 examples per class. One error therefore changes a class's recall substantially.

![Test confusion matrix and training curves](evaluation.png)

## Comparison on the same 153 examples

| Checkpoint | Correct | Accuracy | Macro F1 | yes | you |
|---|---:|---:|---:|---:|---:|
| Original | 123 | 80.4% | 0.803 | 0/14 | 0/10 |
| Retrained | 148 | 96.7% | 0.965 | 14/14 | 10/10 |

The original model may have seen these examples during training or checkpoint selection. The comparison is diagnostic. It cannot isolate the effect of stratification because batch size, optimization schedule and training set also changed. The older model was previously run over the full archive.

## Errors on the new test split

- mother → father (2)
- please → mother (1)
- hello → father (1)
- great → see you later (1)

## Method

- Inputs are 90 frames × 138 features. The loader reads only numeric X and Y arrays with pickle disabled. All 1,020 sequences were finite and byte-distinct. Similar takes and session overlap remain possible.
- Within each class, a seed-42 permutation assigns approximately 15% each to test and validation and the balance to training. Totals were 714 training, 153 validation and 153 test. All 18 labels occur in each partition. No signer or session holdout was possible with the selected inputs.
- Fresh LSTMs with 256 and 128 units, dropout 0.3 after each, Dense 64 ReLU and 18-way softmax. Adam starts at 0.001 with sparse categorical cross-entropy and batch size 32. Validation loss controls learning-rate reduction after three stagnant epochs and early stopping after eight. The 40-epoch cap was fixed before training.
- Epoch **21 of 29** minimized validation loss (0.0596, validation accuracy 98.0%). Evaluation reloaded this HDF5 checkpoint. Macro F1 weights each sign equally. Undefined precision is recorded as zero.
- Python 3.11, TensorFlow 2.13.1, NumPy 1.24.3. The existing SciPy installation warned about NumPy compatibility. Training used TensorFlow and NumPy directly. A clean environment still needs verification.

## Recommended next test

Freeze this checkpoint and collect fresh, consented examples across new sessions and signers. Keep identities grouped, measure each sign separately and include idle hands. This model always selects one of 18 classes. Neither continuous signing nor an unknown-sign rejection rule was evaluated.

[Per-sign metrics](per_sign.csv) · [Confusion counts](confusion.csv)
