# obj_detection.py

import os
import cv2
import random
import numpy as np
from ultralytics import YOLO


def get_grid_density():

    image_folder = r"D:\NIDHIPA sem6\internship\VisDrone2019-DET\VisDrone2019-DET-test-challenge\images"
    image_list = os.listdir(image_folder)

    model = YOLO("yolov8m.pt")

    # -----------------------------
    # FIND IMAGE WITH PEOPLE
    # -----------------------------
    while True:
        img_name = random.choice(image_list)
        img_path = os.path.join(image_folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (1024, 1024))

        results = model(img, conf=0.1, imgsz=1024)

        person_boxes = []

        for box in results[0].boxes:
            cls = int(box.cls[0])
            if model.names[cls] == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_boxes.append((x1, y1, x2, y2))

        if len(person_boxes) > 0:
            break

    print("✅ Selected image:", img_name)
    print("👤 People detected:", len(person_boxes))

    # -----------------------------
    # DENSITY MAP
    # -----------------------------
    H, W = img.shape[:2]
    density_map = np.zeros((H, W))

    for (x1, y1, x2, y2) in person_boxes:
        density_map[y1:y2, x1:x2] += 1

    density_map = cv2.GaussianBlur(density_map, (31, 31), 0)

    # -----------------------------
    # GRID
    # -----------------------------
    grid_size = 10
    cell_h = H // grid_size
    cell_w = W // grid_size

    grid_density = np.zeros((grid_size, grid_size))

    for i in range(grid_size):
        for j in range(grid_size):
            cell = density_map[i*cell_h:(i+1)*cell_h,
                               j*cell_w:(j+1)*cell_w]
            grid_density[i][j] = np.mean(cell)

    return grid_density, img, person_boxes