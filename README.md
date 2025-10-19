# Apple Sorting System

This project is an automated apple sorting system that uses computer vision and machine learning to classify apples into three categories:
- Ripe Apples
- Unripe Apples
- Rotten Apples

## Hardware Requirements

- Raspberry Pi
- Camera (compatible with OpenCV)
- Two servo motors
- One stepper motor
- GPIO pins for controlling the motors

## Software Requirements

- Python 3
- TensorFlow Lite
- OpenCV
- NumPy
- RPi.GPIO

## Connection Setup

- Servo 1: GPIO pin 26
- Servo 2: GPIO pin 16
- Stepper motor:
  - Direction pin: GPIO 20
  - Step pin: GPIO 21

## File Structure

```
.
├── apple_sorter.py         # Main program file
├── ab/                     # Model directory
│   ├── detect.tflite       # TensorFlow Lite model
│   └── labelmap.txt        # Labels for classification
└── README.md               # This file
```

## Usage

1. Ensure the TensorFlow Lite model and labelmap are in the 'ab' directory
2. Connect the hardware according to the pin assignments
3. Run the program:

```bash
python apple_sorter.py
```

Optional arguments:
- `--modeldir`: Folder containing the .tflite file (default: current directory)
- `--graph`: Name of the .tflite file (default: detect.tflite)
- `--labels`: Name of the labelmap file (default: labelmap.txt)
- `--threshold`: Minimum confidence threshold for detection (default: 0.85)
- `--video`: Name of the video file for testing (default: test.mp4)
- `--edgetpu`: Use Coral Edge TPU Accelerator

## How It Works

1. The system continuously captures frames from the camera
2. For each frame, a TensorFlow Lite model detects and classifies apples
3. Based on the classification:
   - Unripe apples: Activates servo 1 after 12 detections
   - Rotten apples: Activates servo 2 after 2 detections
   - Ripe apples: Continues the conveyor belt (stepper motor) after 10 detections
4. The system keeps count of each type of apple processed

## Notes

- The program uses a stepper motor to simulate a conveyor belt
- Two servo motors are used to divert apples of different qualities
- Press 'q' to quit the application

## Troubleshooting

- Make sure the GPIO pins are correctly configured
- Verify that the TensorFlow Lite model and labelmap are in the correct location
- Adjust the confidence threshold if the detection is not accurate
- Check camera permissions if the video feed is not working
