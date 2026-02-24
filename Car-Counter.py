import cv2
from ultralytics import YOLO
import cvzone
import math
import os
from sort import *
import numpy as np

# --- 1. SETUP VIDEO PATH ---
video_path = "cars.mp4"

cap = cv2.VideoCapture(video_path)

# --- 2. LOAD STANDARD MODEL ---
model = YOLO("yolov8s.pt")

# --- 3. CLASS NAMES ---
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

mask = cv2.imread("mask.jpg")

# Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

limits = [300, 400, 800, 400]
totalCount = []
carCount = []
truckCount = []
busCount = []
motorbikeCount = []
id_to_class = {} # Memory bank for vehicle types

# --- 4. MAIN LOOP ---
while True:
    success, img = cap.read()


    if not success:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    img=cv2.resize(img,(1280,720))
# 2. Force the mask to be the EXACT same width and height as the video frame
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

# 3. NOW we can safely overlap them without crashing!
    imgRegion = cv2.bitwise_and(img, mask)

# 4. Feed the masked region to the AI (not the original img!)
    results = model(imgRegion, stream=True, imgsz=640)

    detections=np.empty((0, 5))
    current_frame_classes = []



    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            valid_vehicles =["car","truck","bus","motorbike","bicycle"]

            if currentClass in valid_vehicles and conf >0.15:
                #cvzone.cornerRect(img, (x1, y1, w, h), l=9,rt=5)
                cvzone.putTextRect(img, f'RAW:{currentClass} {conf}',
                                   (max(0, x1), max(35, y1)), scale=0.6, thickness=1, offset=3)
                current_frame_classes.append([x1,y1,currentClass])
                currentArray = np.array([x1, y1, x2, y2,conf])
                detections=np.vstack((detections, currentArray))


    resultsTracker = tracker.update(detections)

    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)



    for result in resultsTracker:
        x1,y1,x2,y2,Id = result
        x1,y1,x2,y2,Id= int(x1), int(y1), int(x2), int(y2), int(Id)
        w,h=x2-x1,y2-y1


        for det in current_frame_classes:
            dx1,dy1,vehicle_type = det

            if abs(x1-dx1)<75 and abs(y1 - dy1)<75:
                id_to_class[Id] = vehicle_type
                break

        my_class = id_to_class.get(Id, "unkown")

        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 0))
        cvzone.putTextRect(img, f'{my_class} {Id}', (max(0, x1), max(35, y1)), scale=1.5, thickness=2, offset=5)

        cx, cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        # --- THE SEPARATE COUNTING LOGIC ---
        if limits[0] < cx < limits[2] and limits[1] - 35 < cy < limits[1] + 35:
            if totalCount.count(Id) == 0:
                totalCount.append(Id)

                # Sort the vehicle into the correct list
                if my_class == "car":
                    carCount.append(Id)
                elif my_class == "truck":
                    truckCount.append(Id)
                elif my_class == "bus":
                    busCount.append(Id)
                elif my_class == "motorbike":
                    motorbikeCount.append(Id)

                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)

        # --- 5. DISPLAY ALL COUNTS ON THE SCREEN ---
    cvzone.putTextRect(img, f'Total: {len(totalCount)}', (50, 50), scale=2, thickness=2, colorR=(0, 0, 0))
    cvzone.putTextRect(img, f'Cars: {len(carCount)}', (50, 100), scale=2, thickness=2, colorR=(200, 50, 50))
    cvzone.putTextRect(img, f'Trucks: {len(truckCount)}', (50, 150), scale=2, thickness=2, colorR=(50, 200, 50))
    cvzone.putTextRect(img, f'Buses: {len(busCount)}', (50, 200), scale=2, thickness=2, colorR=(50, 50, 200))
    cvzone.putTextRect(img, f'Bikes: {len(motorbikeCount)}', (50, 250), scale=2, thickness=2, colorR=(200, 100, 50))



    cv2.imshow("Image", img)
    cv2.imshow("ImageRegion", imgRegion)

    # --- KEYBOARD CONTROLS ---
    key = cv2.waitKey(1) & 0xFF

    # Quit (q)
    if key == ord('q'):
        break

    # Pause (p)
    elif key == ord('p'):
        print("Paused. Press 'p' to resume.")
        while True:
            resume_key = cv2.waitKey(0) & 0xFF

            if resume_key == ord('p'):
                print("Resumed.")
                break
                # Still allow quitting while paused
            elif resume_key == ord('q'):
                exit()

    elif key == ord('f'):
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame +30)
        print('skipped forward 1 second')




    elif key == ord('b'):
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES,max(0, current_frame -30))
        print('skipped backward 1 second')


cap.release()
cv2.destroyAllWindows()