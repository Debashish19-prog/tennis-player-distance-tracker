Tennis Player Tracking & Distance Analytics
This project is a computer vision pipeline that automatically detects, tracks, and calculates the real-world distance traveled by tennis players during a match. Using YOLOv8 for object detection and OpenCV for perspective transformation, it maps 2D pixel movements to real-world court dimensions (meters). It also features an automated identity re-assignment logic to distinguish between players based on their cumulative jersey brightness.

Python
OpenCV
YOLOv8

📋 Table of Contents
Key Features
[How It Works (Workflow)]#-how-it-works-workflow
Installation
Usage
Code Structure
Configuration
✨ Key Features
Player Detection: Utilizes YOLOv8n to detect persons (class 0) on the court.
Court Homography: Dynamically calculates a Homography matrix to map the camera view into a 2D top-down court coordinate system (50 pixels = 1 meter).
Intelligent Frame Filtering: Ignores camera cuts, replays, and crowd shots by analyzing image variance and court color ratios (Blue/Green HSV masks).
Robust Distance Calculation: Uses a 30-frame median filter on player foot positions to completely ignore YOLO "breathing" jitter. Only counts steps between 0.35m and 4.0m.
Identity Management: Re-identifies players (e.g., "Sharapova" vs "Wozniacki") dynamically by comparing the cumulative average brightness (HSV Value channel) of their torsos.
⚙️ How It Works (Workflow)
The code follows a strict frame-by-frame pipeline to ensure stable tracking:

Frame Validation:
The script reads a frame and checks if it's a valid gameplay shot. It calculates the variance of the grayscale image and the ratio of blue (court) and green (surroundings) pixels. If the variance is too high (fast camera movement/cuts) or colors don't match, the frame is skipped, and distances are reset.
Court Detection & Homography (h_m):
If the frame is valid, it isolates the blue court using HSV masks. It finds the largest contour, approximates it to a 4-point polygon, and calculates a Homography matrix (h_m) to translate those 4 points into a standard 23.77m x 10.97m top-down court layout.
Player Extraction (good_players):
YOLO detects persons. The code filters out referees/judges by ensuring the player's feet (warped via h_m) are strictly inside the court boundaries. It also filters out dark/corrupted bounding boxes using a brightness threshold.
Track Association (match):
Existing tracked players are matched to new YOLO detections using a cost function based on Euclidean distance between bounding box centers and the difference in bounding box heights.
Distance Calculation (Track.update):
Every valid detection has its foot coordinates warped to the top-down court view.
The median position over the last 30 frames is calculated.
The step distance between the previous median and current median is converted to meters.
If the step is between 0.35m (jitter threshold) and 4.0m (unrealistic teleport cap), it is added to the player's total distance.
Identity Re-assignment:
If both players are actively tracked, their cumulative average torso brightness is compared. The code ensures the brighter player is assigned the correct label (e.g., "Wozniacki") and swaps both labels and distance histories if they get swapped due to a crossing path or ID switch.
💻 Installation
Clone the repository:
bash

git clone https://github.com/your-username/tennis-tracker.git
cd tennis-tracker
Create a virtual environment (optional but recommended):
bash

python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
Install required dependencies:
You will need Python 3.8+, OpenCV, NumPy, and Ultralytics.
bash

pip install opencv-python numpy ultralytics
Download YOLOv8 weights:
The script expects yolov8n.pt in the root directory. It will auto-download on the first run if connected to the internet, or you can download it manually from the Ultralytics releases page.
🚀 Usage
Run the main script:
bash

python main.py
A window titled 'Tennis Tracking' will open.
Press q or ESC to quit the application early.
📂 Code Structure
The codebase is condensed into a single file but is logically divided into sections:

Helper Functions: e_dist, box_mid, get_b (torso brightness extraction).
Track Class: Manages the state of a single player. Handles bounding box smoothing, median-filtered distance accumulation, and cumulative brightness tracking.
good_players: Interfaces with YOLO and warps detections to court-space.
tracker_n / tracker_upd: Initializes new tracks and re-seeds players if they are lost for too long.
match: Greedy matching algorithm linking existing tracks to new YOLO bounding boxes.
Main Loop: Orchestrates video reading, court homography calculation, frame validation, and OpenCV visualizations.
🔧 Configuration
You can tweak these variables at the top of the script to adapt to different videos or court colors:

Variable
Default
Description
PPM	50	Pixels Per Meter. Defines the resolution of the warped top-down court.
ASSOC_THRESH	150	Maximum cost allowed to match a YOLO detection to an existing track.
MAX_MISSING	15	Number of frames a track can go undetected before being deleted.
lower_blue / upper_blue	[90, 40, 40] / [130, 255, 255]	HSV color range used to detect the blue tennis court.
100.0 (Brightness threshold)	100.0	Minimum V-channel brightness required to accept a YOLO person detection. Filters out shadows/background.
