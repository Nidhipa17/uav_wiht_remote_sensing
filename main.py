from obj_detection import get_grid_density
from uav_env import run_uav_simulation

grid, img, boxes = get_grid_density()
run_uav_simulation(grid, img, boxes)