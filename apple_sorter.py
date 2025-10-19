import os
import argparse
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.lite.python.interpreter import Interpreter
import RPi.GPIO as GPIO
import time

# Initialize GPIO
servo_pin = 26  # Change this to the GPIO pin connected to your servo
servo2_pin = 16  # Change this to the GPIO pin connected to your servo
cur = 0
cr = 0
cf = 0
counter_unripe = 0
counter_rotten = 0
counter_fresh = 0

GPIO.setmode(GPIO.BCM)
GPIO.setup(servo_pin, GPIO.OUT)
GPIO.setup(servo2_pin, GPIO.OUT)
servo = GPIO.PWM(servo_pin, 50)  # GPIO pin for PWM with 50Hz frequency
servo2 = GPIO.PWM(servo2_pin, 50)  # GPIO pin for PWM with 50Hz frequency
servo.start(0)
servo2.start(0)

DIR = 20  # Direction GPIO Pin
STEP = 21  # Step GPIO Pin
CW = 1  # Clockwise Rotation
CCW = 0  # Counterclockwise Rotation
SPR = 10

GPIO.setmode(GPIO.BCM)
GPIO.setup(DIR, GPIO.OUT)
GPIO.setup(STEP, GPIO.OUT)
GPIO.output(DIR, CW)
step_count = SPR * 10
delay = .0007

def move_stepper():
    GPIO.output(DIR, CCW)
    for x in range(step_count):
        print(x)
        GPIO.output(STEP, GPIO.HIGH)
        time.sleep(delay)
        GPIO.output(STEP, GPIO.LOW)
        time.sleep(delay)

# Function to move servo to a specific angle
def move_servo(angle):
    duty = angle / 18 + 2
    GPIO.output(servo_pin, True)
    servo.ChangeDutyCycle(duty)
    time.sleep(1)
    GPIO.output(servo_pin, False)
    servo.ChangeDutyCycle(0)

def move_servo2(angle):
    duty = angle / 18 + 2
    GPIO.output(servo2_pin, True)
    servo2.ChangeDutyCycle(duty)
    time.sleep(1)
    GPIO.output(servo2_pin, False)  # Fixed typo here (was GPIO2)
    servo2.ChangeDutyCycle(0)  # Fixed typo here (was using servo instead of servo2)

# Define and parse input arguments
parser = argparse.ArgumentParser()
parser.add_argument('--modeldir', help='Folder the .tflite file is located in', required=False)
parser.add_argument('--graph', help='Name of the .tflite file, if different than detect.tflite', default='detect.tflite')
parser.add_argument('--labels', help='Name of the labelmap file, if different than labelmap.txt', default='labelmap.txt')
parser.add_argument('--threshold', help='Minimum confidence threshold for displaying detected objects', default=0.85)
parser.add_argument('--video', help='Name of the video file', default='test.mp4')
parser.add_argument('--edgetpu', help='Use Coral Edge TPU Accelerator to speed up detection', action='store_true')
args = parser.parse_args()

MODEL_NAME = 'ab'
GRAPH_NAME = args.graph
LABELMAP_NAME = args.labels
VIDEO_NAME = 't1.mp4'
min_conf_threshold = float(args.threshold)
use_TPU = args.edgetpu  # Fixed typo here (was args.edgetp)

# If using Edge TPU, assign filename for Edge TPU model
if use_TPU:
    if (GRAPH_NAME == 'detect.tflite'):
        GRAPH_NAME = 'edgetpu.tflite'

CWD_PATH = os.getcwd()
VIDEO_PATH = os.path.join(CWD_PATH, VIDEO_NAME)
PATH_TO_CKPT = os.path.join(CWD_PATH, MODEL_NAME, GRAPH_NAME)
PATH_TO_LABELS = os.path.join(CWD_PATH, MODEL_NAME, LABELMAP_NAME)

with open(PATH_TO_LABELS, 'r') as f:
    labels = [line.strip() for line in f.readlines()]

if labels[0] == '???':
    del(labels[0])

if use_TPU:
    interpreter = Interpreter(model_path=PATH_TO_CKPT, 
                              experimental_delegates=[load_delegate('libedgetpu.so.1.0')])
else:
    interpreter = Interpreter(model_path=PATH_TO_CKPT)

interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]
floating_model = (input_details[0]['dtype'] == np.float32)
input_mean = 127.5
input_std = 127.5

video = cv2.VideoCapture(0)
imW = video.get(cv2.CAP_PROP_FRAME_WIDTH)
imH = video.get(cv2.CAP_PROP_FRAME_HEIGHT)

# Main loop
while video.isOpened():
    move_stepper()
    ret, frame = video.read()
    if not ret:
        print('Reached the end of the video!')
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_AREA)
    input_data = np.expand_dims(frame_resized, axis=0)

    if floating_model:
        input_data = (np.float32(input_data) - input_mean) / input_std

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    scores = interpreter.get_tensor(output_details[0]['index'])[0]
    boxes = interpreter.get_tensor(output_details[1]['index'])[0]
    num = interpreter.get_tensor(output_details[2]['index'])[0]
    classes = interpreter.get_tensor(output_details[3]['index'])[0]

    # Reset counter if "RottenApple" is not detected in the current frame
    rotten_apple_detected = False
    for i in range(len(scores)):
        if ((scores[i] > min_conf_threshold) and (scores[i] <= 1.0)):
            ymin = int(max(1, (boxes[i][0] * imH)))
            xmin = int(max(1, (boxes[i][1] * imW)))
            ymax = int(min(imH, (boxes[i][2] * imH)))
            xmax = int(min(imW, (boxes[i][3] * imW)))
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (10, 255, 0), 4)

            object_name = labels[int(classes[i])]
            if object_name == "UnripeApple":
                object_name = "UnripeApple Detected "
                cur += 1
                if cur == 12:
                    for i in range(110):
                        move_stepper()
                    move_servo(75)  # Move servo to 75 degrees if unripe apple is detected
                    time.sleep(1)
                    move_servo(0)  # Move servo to 0 degrees otherwise
                    cur = 0
                    counter_unripe += 1
            elif object_name == "RottenApple":
                object_name = "RottenApple Detected "
                cr += 1
                rotten_apple_detected = True  # Set flag if "RottenApple" is detected
                if cr == 2:
                    for i in range(110):
                        move_stepper()
                    move_servo2(60)  # Move servo to 60 degrees if rotten apple is detected
                    time.sleep(1)
                    move_servo2(0)  # Move servo to 0 degrees otherwise
                    cr = 0
                    counter_rotten += 1  # Fixed bug here (was counter_rotten+1 =0)
            elif object_name == "RipeApple":
                object_name = "RipeApple Detected "
                cf += 1
                if cf == 10:
                    for i in range(125):
                        move_stepper()
                    counter_fresh += 1
                    cf = 0

            label = '%s: %d%%' % (object_name, int(scores[i] * 100))
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            label_ymin = max(ymin, labelSize[1] + 10)
            cv2.rectangle(frame, (xmin, label_ymin - labelSize[1] - 10),
                         (xmin + labelSize[0], label_ymin + baseLine - 10), (255, 255, 255), cv2.FILLED)
            cv2.putText(frame, label, (xmin, label_ymin - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # Reset cr if "RottenApple" is not detected in the current frame
    if not rotten_apple_detected:
        cr = 0

    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
    cv2.imshow('Object detector', frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
GPIO.cleanup()
