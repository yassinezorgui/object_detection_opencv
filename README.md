# Object Detector (SSD MobileNet v3)

Simple real-time object detector using OpenCV's DNN module and a pretrained
SSD MobileNet v3 model trained on COCO.

## Features
- Detect objects from a connected camera in real time.
- Uses `ssd_mobilenet_v3_large_coco_2020_01_14` with OpenCV DNN.

## Prerequisites
- Linux / macOS / Windows with a camera
- Python 3.8+
- `pip` available

## Setup
1. Create and activate a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run
Start the detector:

```bash
python main.py
```

- The script will probe camera indices 0..2 and use the first opened camera.
- The display window is opened fullscreen. Close the window or press Ctrl+C in
  the terminal to stop the program.

## Files and their roles
- [main.py](main.py): Main application. Loads model and labels, opens the camera,
  performs detection with OpenCV's `dnn_DetectionModel`, applies NMS, and
  visualizes bounding boxes and class names.
- [coco.names](coco.names): Plain text file with COCO class names (one per line).
- [frozen_inference_graph.pb](frozen_inference_graph.pb): The pretrained TensorFlow
  frozen graph weights for the SSD MobileNet model.
- [ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt](ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt):
  Model configuration file used by OpenCV to interpret the frozen graph.
- [requirements.txt](requirements.txt): Python dependencies to install with
  `pip install -r requirements.txt`.

## Quick configuration notes
- `thres` in `main.py` controls the detection confidence threshold (default 0.45).
- Input size is set to `320x320` in the model; increasing this may improve
  accuracy at the cost of speed.
- NMS is applied with IoU=0.4 in the script to reduce duplicate boxes.

## Troubleshooting
- If no camera is found, ensure the camera is connected and not used by other
  applications. You can edit `main.py` to force a specific camera index.
- If model files are missing, re-download the correct `pb` and `pbtxt` for the
  model or verify paths.

## Attribution
Model and labels are trained/maintained by the COCO/ TensorFlow model zoo.
