# U-Net tracking: tests

Tests made on 2026-12-03 on the branch `multichannel-2d`. The table is also in
[unet_tracking_tests.pdf](unet_tracking_tests.pdf).

## Results

The table counts the disks followed whole: one track covers all 9 dates and
stays on the same disk the whole time. All three methods work on the same masks,
predicted by the model `unet_tracking_9ch`.

| Method    | 6 test images (25 disks) | 40 new images (139 disks) |
|-----------|:------------------------:|:-------------------------:|
| U-Net     | 23                       | 134 (96 %)                |
| Kalman    | 22                       | 125 (90 %)                |
| Hungarian | 19                       | 111 (80 %)                |

A second check uses the true displacements instead of the predicted ones, on
the 60 training images of `traces_9ch` (222 disks). U-Net links 213 of them,
Kalman 192 and Hungarian 168.

## Model

- The model was trained on the dataset `traces_9ch`: 60 images of 9 channels
  (dates), with the track labels `data_examples/training/traces_9ch/masks/*.tif`.
- Task: U-Net tracking. A window of 3 dates goes in. The network gives the
  presence and the displacement (dx, dy) to the next date.
- PyTorch on CPU: 8 epochs in about 26 min. Validation: IoU 0.91, displacement
  error 3.2 px.
- Tracking settings: max distance 30 px, min size 10 px, min length 2, no gap.

## Data

The data are made by `data_examples/make_traces_9ch.py [count] [folder] [prefix] [seed]`.

| Set           | Command                                                          |
|---------------|------------------------------------------------------------------|
| training      | `make_traces_9ch.py` (data_examples/training/traces_9ch)                  |
| 6 test images | `make_traces_9ch.py 6 data_examples/tests/traces_9ch_test test 12345`  |
| 40 new images | `make_traces_9ch.py 40 <folder> big 777` (not kept in the repo)  |

## Reproduce

Start the app with the model `unet_tracking_9ch`, then run:

    .venv/Scripts/python data_examples/score_tracking.py unet_tracking_9ch
    .venv/Scripts/python data_examples/score_tracking.py unet_tracking_9ch <folder of the 40 images>

The script creates an inference session, so its results can also be opened in
Processing › Tracking.
