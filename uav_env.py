# uav_env.py

import numpy as np
import matplotlib.pyplot as plt
import cv2


class UAVEnvironment:
    def __init__(self, grid_density, num_uavs=5):
        self.grid = grid_density
        self.grid_size = grid_density.shape[0]
        self.num_uavs = num_uavs

        # Normalize for visualization
        self.grid = self.grid / (self.grid.max() + 1e-6)

        self.uav_positions = []

    # -----------------------------
    # ASSIGN UAVs BASED ON DENSITY
    # -----------------------------
    def assign_uavs_to_hotspots(self):
        flat = self.grid.flatten()

        # get indices of top K values
        top_indices = np.argsort(flat)[-self.num_uavs:]

        positions = []
        for idx in top_indices:
            x = idx // self.grid_size
            y = idx % self.grid_size
            positions.append([x, y])

        self.uav_positions = positions

    # -----------------------------
    # RUN
    # -----------------------------
    def run(self):
        self.assign_uavs_to_hotspots()
        print("🚁 UAV assigned positions:", self.uav_positions)

    # -----------------------------
    # VISUALIZE
    # -----------------------------
    def visualize(self, img, boxes):

        img_vis = img.copy()

        # draw detected people
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        img_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(15, 5))

        # IMAGE
        plt.subplot(1, 3, 1)
        plt.title("Detected People")
        plt.imshow(img_vis)
        plt.axis("off")

        # GRID
        plt.subplot(1, 3, 2)
        plt.title("Density Grid + UAV")
        plt.imshow(self.grid, cmap="hot")
        plt.colorbar()

        for i, (x, y) in enumerate(self.uav_positions):
            plt.text(y, x, f"U{i}", color="blue", ha='center', va='center')

        # OVERLAY
        plt.subplot(1, 3, 3)
        plt.title("UAV Allocation (Global)")
        plt.imshow(self.grid, cmap="hot")

        for (x, y) in self.uav_positions:
            plt.scatter(y, x, color="blue", s=120)

        plt.tight_layout()
        plt.show()


# -----------------------------
# MAIN CALL
# -----------------------------
def run_uav_simulation(grid_density, img, boxes):
    env = UAVEnvironment(grid_density)
    env.run()
    env.visualize(img, boxes)