# Training on your own clips

Use the repository root as the working directory and install the dependencies in the main README. These commands assume the Windows PowerShell environment from that page.

## Prepare an 18-class dataset

Place consented video clips under `data/<label>/`, one clip per sign. The extractor accepts MP4, MOV, AVI and MKV files. Use enough distinct examples per class to reserve independent validation and test samples. Use the same 18 labels as the included label map for comparable outputs.

The optional `record.py` collector records **raw camera video**, including anything in view. It is separate from the landmark-only demo. It asks for explicit confirmation before opening the camera. Press Enter to record a clip or Q to quit. Keep all recordings private.

```powershell
$python = '.\\.venv\\Scripts\\python.exe'
& $python extract_landmarks.py
& $python train_lstm.py --archive latest_dataset_1/enhanced_signs_landmarks.npz --labels latest_dataset_1/label_map.json --out runs/experiment
& $python plot_results.py runs/experiment runs/experiment/report
& $python live_test.py --model-dir runs/experiment
```

Use fresh output directories. The extractor samples or pads clips to 90 frames and skips clips with low hand presence. Inspect skipped clips before training. The trainer expects finite X arrays shaped (N, 90, 138) with no identical sequences and integer Y labels 0 through 17. The model and label order must travel together. Only load trusted local models.

## Evaluate responsibly

The default split samples clips within classes using seed 42. Group by session and signer before training if you have multiple participants or sessions. Generate any augmented copies only after partitioning and keep them in training. A run stores the best checkpoint, labels, learning curves, private row indices and aggregate results. Use a fresh test set when comparing further revisions.

The optional `--baseline` argument takes a trusted checkpoint with the same label order. For the published experiment, the original checkpoint was evaluated on the same rows as a diagnostic. Its training overlap is unknown. The private archive and older weights are excluded from this repository.

The optional `remove.py SOURCE DESTINATION LABEL` utility writes a filtered archive with remapped labels to a fresh folder. Changing the number of labels also requires adapting the fixed 18-class trainer and demo.
