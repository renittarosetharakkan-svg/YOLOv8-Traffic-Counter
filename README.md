
# YOLOv8 Highway Traffic Counter 🚗🚛

A computer vision project that uses YOLOv8 and the SORT tracking algorithm to detect, track, and count vehicles crossing a designated line on a highway. 

## 📌 Features
* **Vehicle Classification:** Specifically programmed to detect cars, trucks, buses, and motorbikes while ignoring irrelevant objects.
* **Image Masking:** Utilizes `cv2.bitwise_and` with a custom mask image to focus the AI's processing power strictly on the drivable road.
* **SORT Tracking:** Assigns unique IDs to fast-moving vehicles to ensure accurate counting without duplicates.
* **Real-Time UI:** Live traffic counters categorized by vehicle type using OpenCV and cvzone.

## 🛠️ How to Run
1. Download the files in this folder.
2. Install the required libraries using `pip install -r requirements.txt`.
3. Ensure `sort.py` and `mask.jpg` are in the same folder as the script.
4. Run the Python file!
