import numpy as np
import cv2 as cv
from pathlib import Path
import torch
import torch.nn as nn
import config as c

# This script is adapted from OpenCV's dense optical flow tutorial, modified to overlay quiver arrows on the original video

# Read video data
base_path = Path(__file__).parent
video_capture = cv.VideoCapture(base_path / 'data' / 'example_flow_1' / 'video.mov')
read, previous_frame = video_capture.read()  # previous_frame is a 3D array (height, width, color)
previous_frame_gray = cv.cvtColor(previous_frame, cv.COLOR_BGR2GRAY)  # convert to grayscale for optical flow

# Establish video dimensions
previous_frame_torch = torch.from_numpy(previous_frame)
height = previous_frame_torch.size()[0]
width = previous_frame_torch.size()[1]

ema_alpha = 0.05
save_gif = False

fourcc = cv.VideoWriter_fourcc(*'mp4v')
output_path = base_path / 'flow_arrows.mp4'
if save_gif: video_writer = cv.VideoWriter(str(output_path), fourcc, 30, (width, height))

smoothed_flow = None

# Initial flow condition
initial_flow_torch = torch.ones((height, width, 2), dtype=torch.float32) 
initial_flow_torch[..., 0] *= 0  # initial horizontal flow
initial_flow_torch[..., 1] *= 1  # initial vertical flow
initial_flow_numpy = initial_flow_torch.numpy()
prev_flow_numpy = initial_flow_numpy.copy()

# Main loop
while True:
    # Read the next frame
    read, next_frame = video_capture.read()
    next_frame_gray = cv.cvtColor(next_frame, cv.COLOR_BGR2GRAY)

    # Calculate dense optical flow using the Farneback algorithm
    flow_numpy = cv.calcOpticalFlowFarneback(
        previous_frame_gray, 
        next_frame_gray, 
        None,  # initial flow estimate
        0.5,  # pyramid scale
        10,  # pyramid levels
        20,  # window size
        5,  # iterations
        5,  # polynomial expansion size
        0.2,  # standard deviation for Gauss smoothing
        0  # flags
        )
    
    prev_flow_numpy = flow_numpy
    
    # Convert to torch
    flow_torch = torch.from_numpy(flow_numpy)

    # Temporal smoothing
    if smoothed_flow is None: smoothed_flow = flow_torch.clone()  # Initialize with first frame, saved for the next iteration as the previous frame
    else: smoothed_flow = ema_alpha * flow_torch + (1 - ema_alpha) * smoothed_flow
    
    # Convert to numpy
    flow_numpy = smoothed_flow.numpy()

    # Visuals
    frame_with_arrows = next_frame.copy()
    grid_spacing = 8

    height, width = flow_numpy.shape[:2]
    y, x = np.mgrid[grid_spacing // 2:height:grid_spacing, grid_spacing // 2:width:grid_spacing].reshape(2, -1).astype(int)
    fx, fy = flow_numpy[y, x].T

    # magnitude and unit vector
    mag = np.sqrt(fx**2 + fy**2)
    mag = np.where(mag == 0, 1, mag)
    # fx, fy = fx / mag, fy / mag # Uncomment to normalize arrows

    lines = np.vstack([x, y, x + fx * 5, y + fy * 5]).T.reshape(-1, 2, 2)
    lines = np.int32(lines + 0.5)

    for (x1, y1), (x2, y2) in lines: cv.arrowedLine(frame_with_arrows, (x1, y1), (x2, y2), (0, 255, 0), 1, tipLength=0.5)
    cv.imshow('next_frame', frame_with_arrows)

    if save_gif: video_writer.write(frame_with_arrows)

    # Handle user input
    k = cv.waitKey(30) & 0xff
    if k == 27: break
    elif k == ord('s'):
        cv.imwrite('opticalfb.png', next_frame)
        cv.imwrite('optical_arrows.png', frame_with_arrows)

    # Update the previous frame
    previous_frame_gray = next_frame_gray

cv.destroyAllWindows()
video_capture.release()  # Release the webcam
if save_gif: video_writer.release()