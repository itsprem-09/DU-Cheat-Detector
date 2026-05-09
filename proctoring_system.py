import time
import math
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class ProctoringSystem:
    def __init__(self, violation_threshold=1.5, threshold_violation_count=10, max_absence_time=3.0):
        """
        Initializes the Proctoring System with configurable thresholds.
        """
        # --- 1. CONFIGURATION ---
        self.VIOLATION_THRESHOLD = violation_threshold      # Seconds needed to trigger a count
        self.THRESHOLD_VIOLATION_COUNT = threshold_violation_count     # Maximum number of violations before we stop counting (to prevent infinite cheating)
        self.MAX_ABSENCE_TIME = max_absence_time            # How long can they be gone? (Seconds)

        # --- 2. STATE VARIABLES ---
        self.cheat_count = 0                # Total number of confirmed cheats
        self.violation_start_time = None    # When did the current bad behavior start?
        self.violation_recorded = False     # Have we already counted this specific incident?
        self.exam_in_progress = False       # Is the exam active? (Waits for first face)
        self.face_missing_start_time = None # Timer for absence
        self.terminate_exam = False         # Kill switch
        self.disqualified = False           # Has the user been disqualified?
        
        # --- 3. MEDIAPIPE SETUP ---
        
        MODEL_FILE = 'face_landmarker.task'
        
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
       
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_FILE),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5, # initial detection confidence
            min_face_presence_confidence=0.5, # check if face is still there
            min_tracking_confidence=0.5, # confidence for tracking
            output_face_blendshapes=True, # instead of giving coordinates, give number values for expressions 
            # example : eye open => 0.0 and eye closed => 1.0
        )
        
        self.landmarker = FaceLandmarker.create_from_options(options)

        # --- 4. CONSTANTS (LANDMARKS) ---
        
        # These are the specific ID numbers for the eye parts in the 468-point mesh
        self.LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
 
        # Indices for the eye corners (Inner and Outer)
        # Left Eye: 33 (Outer-Corner/Ear side), 133 (Inner-Corner/Nose side)
        # Right Eye: 362 (Inner-Corner/Nose side), 263 (Outer-Corner/Ear side)
        self.LEFT_EYE_CORNERS = [33, 133]
        self.RIGHT_EYE_CORNERS = [362, 263]
        
        # The center points of the pupils
        # for left iris :
        # 468 - center
        # 469 - right edge of the iris
        # 470 - top edge of the iris
        # 471 - left edge of the iris
        # 472 - bottom edge of the iris
        self.LEFT_IRIS_CENTER = 468
        self.RIGHT_IRIS_CENTER = 473
        
        # Head Pose 
        # The 6 specific landmarks we use for PnP
        # Nose tip, Chin, Left Eye Corner, Right Eye Corner, Left Mouth, Right Mouth
        self.HEAD_POSE_INDICES = [1, 152, 33, 263, 61, 291]
        
        # 3D Face Model for PnP
        # The standard 3D coordinates of a human face (in arbitrary units)
        # These act as our "Reference Ruler"
        FACE_3D_POINTS = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right Mouth corner
        ], dtype=np.float64)
        
        self.FACE_3D = FACE_3D_POINTS

        print("Proctoring System Initialized.")

    def close(self):
        """Cleanup resources."""
        self.landmarker.close()
        print("Proctoring System Closed.")

    # ==========================================
    # INTERNAL HELPER METHODS (Math & Drawing)
    # ==========================================
    def _euclidean_distance(self, point1, point2):
        """Calculates distance between two (x,y) coordinates."""
        # point1 and point2 are landmark objects with .x and .y attributes
        x1, y1 = point1.x, point1.y
        x2, y2 = point2.x, point2.y
        distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        return distance

    def _get_gaze_ratio(self, face_landmarks, eye_corners_indices, iris_center_index):
        """
        Calculates the position of the iris relative to the corners.
        Returns a number (Ratio).
        """
        # 1. Get the 3 key points from the list of all landmarks
        corner_left = face_landmarks[eye_corners_indices[0]]  # Outer corner
        corner_right = face_landmarks[eye_corners_indices[1]] # Inner corner
        iris = face_landmarks[iris_center_index]            # Iris Center

        # 2. Calculate distances from Iris to both corners
        dist_to_left_corner = self._euclidean_distance(iris, corner_left)
        dist_to_right_corner = self._euclidean_distance(iris, corner_right)

        # 3. Calculate Ratio
        # If the eye is closed or tracking fails, distance might be 0
        if dist_to_right_corner == 0:
            return 1.0

        ratio = dist_to_left_corner / dist_to_right_corner
        return ratio
    

    def _rotation_matrix_to_euler_angles(self, R):
        """
        Calculates rotation angles (x, y, z) from a 3x3 Rotation Matrix.
        Result is in Degrees.
        """
        
        # Pitch: Nose up/down.
        # Yaw: Nose left/right.
        # Roll: Wings tilt left/right.
        
        # we have to check first if singularities are present
        # imagine looking straight up or down then we couldn't determine yaw and roll
        sy = math.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])
        singular = sy < 1e-6
        # here singular means that how much we're looking forward
        # if sy is almost zero, then we're looking straight up or down

        if not singular:
            # we have used Arc Tangent because we know height and weidth of a triangle 
            # so we can calculate the angle
            x = math.atan2(R[2,1] , R[2,2])
            y = math.atan2(-R[2,0], sy)
            z = math.atan2(R[1,0], R[0,0])
        else:
            x = math.atan2(-R[1,2], R[1,1])
            y = math.atan2(-R[2,0], sy)
            z = 0

        return np.array([x, y, z]) * 180 / math.pi
    
    def _get_head_pose(self, face_landmarks, img_w, img_h):
        """
        Calculates the Yaw (Left/Right rotation) of the head.
        Returns: yaw_angle (in degrees)
        """
        # 1. Extract the 2D coordinates of the 6 key points
        face_2d = []
        for idx in self.HEAD_POSE_INDICES:
            lm = face_landmarks[idx]
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append([x, y])
        
        face_2d = np.array(face_2d, dtype=np.float64)

        # 2. Estimate Camera Matrix (The Lens)
        focal_length = 1 * img_w
        cam_matrix = np.array([ 
            # Row 1: X-Axis (Zoom, Skew, Center X)                           
            [focal_length, 0, img_w / 2],
            # Row 2: Y-Axis (Skew, Zoom, Center Y)
            [0, focal_length, img_h / 2],
            # Row 3: Scaling Anchor (Constant for 3d projection)
            [0, 0, 1]
        ])
        
        # Distance Matrix (Assuming no lens distortion for simplicity)
        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        # 3. Solve PnP (Perspective-n-Point)
        # Finds the rotation (rvec) that matches 3D points to 2D pixels
        # rvec = Rotation Vector - A vector describing how the head is tilted.
        # tvec = Translation Vector - A vector describing where the head is in room.
        success, rvec, tvec = cv2.solvePnP(self.FACE_3D, face_2d, cam_matrix, dist_matrix)

        # 4. Convert Rotation Vector to Angles
        # We use Rodrigues to convert vector to matrix
        # rmat = Rotation Matrix (3x3) - describes where the user's "Nose Axis," "Ear Axis," and "Head Axis" are pointing in 3D space.
        # jac = jacobian Matrix - rate of change of rmat with respect to changes in rvec
        rmat, jac = cv2.Rodrigues(rvec)
        
        # We calculate Euler angles from the matrix
        # This formula extracts Pitch, Yaw, Roll
        angles = self._rotation_matrix_to_euler_angles(rmat)

        # x = Pitch, y = Yaw, z = Roll
        # Extract Yaw (Index 1) and ensure it's a simple float
        yaw = angles[1]

        return float(yaw)
        
    # 4. Draw ONLY Eyes
    def _draw_eyes_only(self, rgb_image, detection_result):
        # it is list of list where outer list contains number of faces(peoples) and inner list contains landmarks of that face
        # since we use num_faces=1, we will get only one face's landmarks
        # so shape will be like face_landmarks_list[0][landmark_index] 
        # each landmark has x,y,z attributes in range of 0 to 1 (percentage of image width and height)
        
        face_landmarks_list = detection_result.face_landmarks
        annotated_image = rgb_image.copy() # create a photo copy from video frame's image
        h, w, _ = rgb_image.shape # height and width of the image

        for face_landmarks in face_landmarks_list:
            
            # Helper function to draw a list of indices
            def draw_indices(indices, color, radius=1):
                for idx in indices:
                    landmark = face_landmarks[idx]
                    
                    # Convert percentage to pixel coordinates
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    
                    # Draw circle at each landmark point
                    # parameters: image, center_coordinates, radius, color, thickness
                    cv2.circle(annotated_image, (x, y), radius, color, -1) # -1 means filled circle

            # Draw Left Eye (Green)
            draw_indices(self.LEFT_EYE_INDICES, (0, 255, 0), radius=1)
            
            # Draw Right Eye (Green)
            draw_indices(self.RIGHT_EYE_INDICES, (0, 255, 0), radius=1)
            
            # Draw Left Iris Center (Red & Large) - ID 468 is the center
            # instead of drawing all iris points, we draw only the center point for clarity
            draw_indices([468], (0, 0, 255), radius=2)
            
            # Draw Right Iris Center (Red & Large) - ID 473 is the center
            # instead of drawing all iris points, we draw only the center point for clarity
            draw_indices([473], (0, 0, 255), radius=2)

        return annotated_image

    # ==========================================
    # CORE LOGIC (MAIN PROCESSING LOGIC)
    # ==========================================
    def process_frame(self, frame):
        """
        Takes a BGR frame, processes it, and returns the Data Dictionary + Annotated Frame.
        """
        
        # Initialize Response Data
        base_data = {
            "status": "SAFE",
            "face_detected": False,
            "violation_type": "NONE",
            "cheat_count": self.cheat_count,
            "message": ""
        }
        
        # 0. Check Critical States
        if self.terminate_exam:
            base_data["status"] = "TERMINATED"
            base_data["violation_type"] = "USER_LEFT"
            base_data["message"] = "EXAM TERMINATED"
            return base_data, frame
        
        if self.disqualified:
            base_data["status"] = "DISQUALIFIED"
            base_data["violation_type"] = "MAX_VIOLATIONS"
            base_data["message"] = "DISQUALIFIED"
            return base_data, frame

        # cv gives image in BGR format, we need to convert it to RGB because mediapipe uses RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # create a mediapipe image using the converted rgb data
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Dimensions
        h, w, _ = frame.shape
        
        # Process
        frame_timestamp_ms = int(time.time() * 1000)
        detection_result = self.landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        # Draw visuals
        annotated_frame = self._draw_eyes_only(frame, detection_result)

        # Initialize Response Data
        data = base_data.copy()

        # Absence Detection
        face_found = len(detection_result.face_landmarks) > 0
        data["face_detected"] = face_found

        # Exam hasn't started yet
        if not self.exam_in_progress:
            if face_found:
                self.exam_in_progress = True # Student arrived! Start the exam.
                data["status"] = "STARTED"
                print("Student Detected. Exam Started.")
            else:
                # Still waiting...
                data["status"] = "WAITING"
                data["message"] = "WAITING FOR STUDENT..."
                return data, frame

        # If we reach here, the exam is in progress. We need to check for violations.
        if not face_found:
            
            # Face just disappeared
            if self.face_missing_start_time is None:
                self.face_missing_start_time = time.time()
            
            # Check how long they have been gone
            absence_duration = time.time() - self.face_missing_start_time
            data["message"] = f"FACE MISSING: {absence_duration:.1f}s"
            data["status"] = "WARNING"

            if absence_duration > self.MAX_ABSENCE_TIME:
                # TERMINATE EXAM (Kill Switch)
                self.terminate_exam = True
                data["status"] = "TERMINATED"
                data["violation_type"] = "USER_LEFT"
                              
            return data, frame
        
        else:
            # Face IS present. Reset absence timer.
            self.face_missing_start_time = None

        # --- BEHAVIOR ANALYSIS ---
        
        # Check for Head Pose and Eye Gaze Violations
        # If we are here, the Face IS present. Proceed with normal checks.
        
        landmarks = detection_result.face_landmarks[0] # Get landmarks for the first face
        
        yaw = self._get_head_pose(landmarks, w, h)  # Head Pose (Yaw)
                
        # default assuption : User safe
        is_looking_away = False
        violation_type = "SAFE"

        # Check Head First (Higher Priority)
        if yaw < -27:
            is_looking_away = True
            violation_type = "HEAD_LEFT"
            data["message"] = "VIOLATION: HEAD LEFT"
        elif yaw > 27:
            is_looking_away = True
            violation_type = "HEAD_RIGHT"
            data["message"] = "VIOLATION: HEAD RIGHT"
            
        else:
            # EYE TRACKING (Only run if Head is SAFE)
            
            # A. Calculate Ratio for Left and Right Eye
            ratio_left = self._get_gaze_ratio(landmarks, self.LEFT_EYE_CORNERS, self.LEFT_IRIS_CENTER)
            ratio_right = self._get_gaze_ratio(landmarks, self.RIGHT_EYE_CORNERS, self.RIGHT_IRIS_CENTER)
            
            # B. Average them for stability
            avg_ratio = (ratio_left + ratio_right) / 2
            
             # C. Decide Direction 
            # Ratio < 1.0 means Iris is closer to the Left side of the screen
            # In a mirrored view, this means YOU are looking LEFT.
            if avg_ratio < 0.6:
                is_looking_away = True
                data["message"] = "VIOLATION: EYES RIGHT"
                violation_type = "EYES_RIGHT"
            elif avg_ratio > 1.6:
                is_looking_away = True
                data["message"] = "VIOLATION: EYES LEFT"
                violation_type = "EYES_LEFT"

         # The Timer Logic       
        if is_looking_away:
            data["status"] = "SUSPICIOUS"
            data["violation_type"] = violation_type
            
            # Case 1: Just started looking away
            if self.violation_start_time is None:
                self.violation_start_time = time.time() # Start the stopwatch
                
            # Case 2: Continuing to look away    
            else:
                elapsed_time = time.time() - self.violation_start_time
                
                # Has it been long enough to be a cheat?
                if elapsed_time >= self.VIOLATION_THRESHOLD:
                    
                    data["status"] = "VIOLATION"
                    
                    # Only add to score if we haven't counted this incident yet
                    if not self.violation_recorded:
                        self.cheat_count += 1
                        self.violation_recorded = True # Lock it so we don't count it again
                        
                        
                        # Check Max Violations
                        if self.cheat_count >= self.THRESHOLD_VIOLATION_COUNT:
                            self.disqualified = True
                            data["status"] = "DISQUALIFIED"
                            
        else:
            # Case 3: User is Safe (Reset everything)
            self.violation_start_time = None
            self.violation_recorded = False

        data["cheat_count"] = self.cheat_count
        return data, frame