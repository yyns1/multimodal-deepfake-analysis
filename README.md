# Multimodal Deepfake Analysis

How much does a video score change when the audio looks genuine but the face does not? This prototype combines three signals and displays individual scores alongside a frame-level visualization.

## Try the fusion step

Python 3.10+ is sufficient. Both commands use synthetic inputs. The second changes only the audio probability.

```sh
python src/score_demo.py 0.70 0.15 1.2
python src/score_demo.py 0.70 0.80 1.2
```

The arguments are the visual probability, audio probability and lip-sync margin. The [demo](src/score_demo.py) standardizes each input, takes a weighted sum and applies a sigmoid using the [numeric calibration parameters](results/08d/model.json). The threshold is specific to this experiment. A high score alone cannot establish whether a recording is authentic.

## From a clip to a score

| Signal | How it is computed |
| --- | --- |
| Face | A ViT-Tiny model scores face crops. Occluding patches reveals regions that affect the prediction. |
| Audio | An ensemble estimates a probability from spectral features. |
| Synchronization | A temporal network compares aligned audio and lip motion against two shifted versions. The margin is the aligned score minus the stronger shifted score. |

The [inference engine](src/engine.py) withholds the combined score when it cannot extract a reliable audio or lip-motion signal. The [local interface](src/index.html) displays the available evidence and the reason for an incomplete result.

## Local video interface

This is a **source release**. The numeric demo runs independently. Full video inference requires compatible, trusted artifacts at these paths:

- `data/face_landmarker.task` for MediaPipe
- `models/en_iyi_vit.pt` for the visual model (epoch 16)
- `models/senkron07.pt` for the alignment network
- `models/audio.joblib` for the audio estimators

Only load model files you trust. With those files in place, install the dependencies in an isolated environment and run:

```sh
python -m pip install -r requirements.txt
python src/app.py --open
```

The [Flask server](src/app.py) listens on loopback at port 7869 and accepts MP4, M4V and MOV clips up to 150 MB. Use a recording with a single visible face and clear speech. Temporary video files are removed after the request. No cloud mount is required. Recordings, training data, notebooks, model weights and per-video results are excluded.
