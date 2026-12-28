# Isolated sign recognition with MediaPipe and LSTMs

I recorded 1,020 clips of 18 signs and trained a sequence classifier to recognize one sign at a time. The webcam demo draws the hands on a blank canvas and saves only the landmark animation and prediction.

[![Hand landmark replay showing the predictions Hello, Name, I love you and Stop](media/demo.gif)](media/sign-recognition.mp4)

[Watch all 14 examples (42-second MP4)](https://github.com/haitemb/sign-language-detection/raw/refs/heads/main/media/sign-recognition.mp4) · [Evaluation report](docs/REPORT.md) · [Per-sign results](docs/per_sign.csv)

The preview shows four of the 14 examples in the full video. The model processed 90 frames per take. For the replay, I trimmed frames without visible hands and adjusted playback to three seconds per sign. Each label and score comes from the original prediction. The score is the largest softmax output rounded to two decimals, not a calibrated probability of correctness.

## What the model learned

The selected checkpoint classified **148 of 153 held-out clips correctly** (96.7% accuracy, 0.965 macro F1). I was the only signer in this dataset. Similar takes from the same session may occur across splits. Performance on new signers remains unmeasured.

A data-ordering issue shaped the experiment. The extractor processes one label folder at a time. Passing that ordered archive directly to Keras with a tail validation split would leave the training set without a single example of *yes* or *you*. The revised trainer shuffles within each class and reserves separate validation and test examples before fitting.

| Partition | Clips | Purpose |
| --- | ---: | --- |
| Training | 714 | Fit model weights |
| Validation | 153 | Select the checkpoint and adjust the learning rate |
| Test | 153 | Evaluate the selected checkpoint |

All 18 labels appear in every partition. The retrained model recognized all 14 *yes* clips and all 10 *you* clips in the test split. Two of the five mistakes were *mother* classified as *father*. The [report](docs/REPORT.md) explains why the original checkpoint comparison is diagnostic.

![Confusion counts and learning curves for the single-signer experiment](docs/evaluation.png)

## Try the included model

Use 64-bit Python 3.11 on Windows. The [inference checkpoint](model/best.h5) and [label map](model/label_map.json) are included. No training data or external service is required.

```powershell
git clone https://github.com/haitemb/sign-language-detection.git
cd sign-language-detection
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe live_test.py
```

The default command checks model loading, MediaPipe and a blank input without opening the camera. To start the interactive demo, run

```powershell
.\.venv\Scripts\python.exe live_test.py --camera
```

Type **START**, press **Enter** in the preview window and wait two seconds. Perform one sign while the counter advances. Press **Esc** to exit. A successful take saves a silent landmark-only MP4 in `recordings/`. Raw webcam frames are processed in memory. Capture duration depends on the camera and computer.

The vocabulary is *by by* (bye-bye), *come*, *father*, *great*, *hello*, *how*, *i*, *i love you*, *more*, *mother*, *name*, *no*, *please*, *see you later*, *stop*, *thanks*, *yes* and *you*. The model always chooses from these labels when hands are detected. It cannot reject unfamiliar signs or translate continuous signing.

## From video to prediction

```mermaid
flowchart LR
  A[90 frames] --> B[MediaPipe Hands]
  B --> C[138 features per frame]
  C --> D[LSTM 256]
  D --> E[LSTM 128]
  E --> F[Dense 64 with ReLU]
  F --> G[18 softmax scores]
```

[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) supplies pretrained hand tracking. My code turns the tracks into a fixed-length sequence and uses [TensorFlow and Keras](https://www.tensorflow.org/) to train the classifier.

| Frame features | Values | Representation |
| --- | ---: | --- |
| Hand coordinates | 126 | 2 hands × 21 landmarks × 3 coordinates, centered at the wrist and scaled by the distance to the index finger base |
| Handedness | 2 | One right-hand indicator per detected hand slot |
| Geometry | 10 | Three center coordinates, wrist-to-middle-tip distance and mean distance to four fingertips per hand |

Missing hands are zero-filled. The geometry features retain absolute position and scale. Both recurrent layers use 0.3 dropout after their outputs. The classifier has 611,026 parameters.

## Reproduce the analysis

The recordings and processed landmark archive are private. The [training log](docs/history.csv) and [aggregate counts](docs/results.json) are sufficient to regenerate the chart and per-class metrics.

```powershell
.\.venv\Scripts\python.exe plot_results.py docs runs/analysis
```

For training on your own consented clips, see the [data and training guide](docs/training.md). The next evaluation should hold out complete sessions and signers, then measure false predictions on idle hands and unfamiliar gestures.
