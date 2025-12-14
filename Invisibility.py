import cv2
import numpy as np
from ultralytics import YOLO
import os

# Configuration
MODEL_PATH = 'yolov8s-seg.pt' 
COCO_PATH = "coco.txt"
TEXTURE_PATH = "texture.jpg"

def nothing(x):
    pass

WINDOW_NAME = "Real-Time Invisibility & Portal"

# Load class names from COCO file
class_names = []
if os.path.exists(COCO_PATH):
    with open(COCO_PATH, "r") as f:
        lines = f.readlines()
        for line in lines:
            if "-" in line:
                parts = line.split("-")
                if len(parts) >= 2:
                    class_names.append(parts[1].strip())
else:
    print(f"ERROR: {COCO_PATH} not found!")
    exit()

texture_img = None
if os.path.exists(TEXTURE_PATH):
    texture_img = cv2.imread(TEXTURE_PATH)
    print("Texture loaded successfully!")
else:
    print(f"WARNING: '{TEXTURE_PATH}' not found. Portal mode will behave like Invisibility.")

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

background = None
mode = None
target_class_id = 67

# Create Trackbars
cv2.namedWindow(WINDOW_NAME)
cv2.createTrackbar("Erosion Adj", WINDOW_NAME, 2, 15, nothing) 
cv2.createTrackbar("Dilate Adj", WINDOW_NAME, 6, 15, nothing)
cv2.createTrackbar("Blur Adj", WINDOW_NAME, 16, 50, nothing)

print("\n--- CONTROLS ---")
print("'b': Capture Background")
print("'s': Change Target")
print("'m': Return to Mode Selection Menu")
print("'q': Quit")
print("------------------\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)

    if background is None:
        cv2.putText(frame, "STEP 1: Press 'b' to capture background", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('b'):
            background = frame.copy()

            if texture_img is not None:
                texture_img = cv2.resize(texture_img, (frame.shape[1], frame.shape[0]))
        continue

    if mode is None:

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (1280, 200), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        cv2.putText(frame, "STEP 2: Select Mode", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, "1 - Invisibility", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "2 - Portal Mode (Texture)", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow(WINDOW_NAME, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('1'):
            mode = 'invisibility'
            print("Mode Selected: Invisibility")
        elif key == ord('2'):
            mode = 'portal'
            print("Mode Selected: Portal")
            if texture_img is None:
                print("Texture not found! Falling back to invisibility.")
        elif key == ord('q'):
            break
        continue

    # Get trackbar values
    k_erode_size = cv2.getTrackbarPos("Erosion Adj", WINDOW_NAME) * 2 + 1
    k_dilate_size = cv2.getTrackbarPos("Dilate Adj", WINDOW_NAME) * 2 + 1
    k_blur_size = cv2.getTrackbarPos("Blur Adj", WINDOW_NAME) * 2 + 1
    if k_blur_size < 1: k_blur_size = 1

    results = model(frame, verbose=False)

    if results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy()
        boxes = results[0].boxes.data.cpu().numpy()

        for mask, box in zip(masks, boxes):
            class_id = int(box[5])

            if class_id == target_class_id:
                # resize mask
                mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                mask_binary = (mask > 0.5).astype(np.uint8)
                # padding
                pad_size = 20
                mask_padded = cv2.copyMakeBorder(mask_binary, pad_size, pad_size, pad_size, pad_size, cv2.BORDER_REPLICATE)
                # morphological operations
                kernel_erode = np.ones((k_erode_size, k_erode_size), np.uint8)
                mask_padded = cv2.erode(mask_padded, kernel_erode, iterations=2)

                kernel_dilate = np.ones((k_dilate_size, k_dilate_size), np.uint8)
                mask_padded = cv2.dilate(mask_padded, kernel_dilate, iterations=1)

                mask_padded = cv2.GaussianBlur(mask_padded * 255, (k_blur_size, k_blur_size), 0) / 255.0
                # crop back to original size
                h, w = mask_binary.shape
                mask_blurred = mask_padded[pad_size:pad_size+h, pad_size:pad_size+w]
                
                mask_blurred = mask_blurred.astype(np.float32)
                mask_blurred_3ch = cv2.merge([mask_blurred, mask_blurred, mask_blurred])

                frame_float = frame.astype(np.float32)

                if mode == 'portal' and texture_img is not None:
                    replacement_float = texture_img.astype(np.float32)
                else:
                    replacement_float = background.astype(np.float32)

                foreground = cv2.multiply(frame_float, (1.0 - mask_blurred_3ch))
                replacement_part = cv2.multiply(replacement_float, mask_blurred_3ch)

                output = cv2.add(foreground, replacement_part)
                frame = output.astype(np.uint8)

    target_name = class_names[target_class_id] if target_class_id < len(class_names) else "Unknown"

    mode_text = "PORTAL" if mode == 'portal' else "INVISIBILITY"
    color = (0, 165, 255) if mode == 'portal' else (0, 255, 0)
    
    cv2.putText(frame, f"MODE: {mode_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Target: {target_name} (ID: {target_class_id})", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('b'):
        background = frame.copy() # Capture new background
    elif key == ord('m'): # Return to mode selection menu
        mode = None 
        print("Returning to Menu...")
    elif key == ord('s'):
        print("\n--- CHANGE TARGET ---")
        try:
            new_id = int(input("Enter new Target ID: "))
            if 0 <= new_id < len(class_names):
                target_class_id = new_id
                print(f"Selected: {class_names[new_id]}")
        except: pass

cap.release()
cv2.destroyAllWindows()