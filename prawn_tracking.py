

import cv2
import numpy as np
from skimage.measure import label, regionprops
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import os
from scipy.ndimage import binary_fill_holes


# Parameters
video_in = 'source_sequence.avi'
video_out = 'result_traditional.mp4'
mask_path = 'bwmask.png'
num_frames = 250
num_prawns = 3


# Read mask and dilate
mask = cv2.imread(mask_path, 0)
mask = cv2.resize(mask, (640, 480))
mask_bin = (mask > 127).astype(np.uint8)
mask_dilated = cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241,241)))


# Open video
cap = cv2.VideoCapture(video_in)
if not cap.isOpened():
    raise IOError(f'Cannot open video file: {video_in}')
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)


# Background modeling (mean of first 50 frames)
bg_frames = []
for i in range(50):
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bg_frames.append(gray)
bg_model = np.mean(bg_frames, axis=0)


# Save mask and background for debugging
cv2.imwrite('debug_mask_bin.png', mask_bin*255)
cv2.imwrite('debug_mask_dilated.png', mask_dilated*255)
cv2.imwrite('debug_bg_model.png', bg_model.astype(np.uint8))


# Tracking data
tracking_data = np.full((num_frames, num_prawns, 2), np.nan)



# Reset video stream
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)

out = None
for frame_idx in range(num_frames):
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    diff_frame = np.abs(gray.astype(float) - bg_model)
    if frame_idx == 0:
        cv2.imwrite('debug_frame0_gray.png', gray)
        cv2.imwrite('debug_frame0_diff.png', diff_frame.astype(np.uint8))

    # Adaptive threshold
    binary_frame = cv2.adaptiveThreshold(diff_frame.astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 35, -10)
    binary_frame = cv2.bitwise_and(binary_frame, binary_frame, mask=mask_dilated)
    if frame_idx == 0:
        cv2.imwrite('debug_frame0_binary.png', binary_frame)
    binary_frame = cv2.morphologyEx(binary_frame, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
    # Remove small noise (connected regions with area < 20)
    label_img = label(binary_frame > 0)
    cleaned = np.zeros_like(binary_frame)
    for region in regionprops(label_img):
        if region.area > 20:
            coords = region.coords
            cleaned[coords[:,0], coords[:,1]] = 255
    # Fill small holes
    filled = binary_fill_holes(cleaned > 0).astype(np.uint8) * 255
    # Slightly dilate prawn regions
    binary_filled = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7)))
    if frame_idx == 0:
        cv2.imwrite('debug_frame0_filled.png', binary_filled)



    # Connected region analysis
    label_img = label(binary_filled)
    props = regionprops(label_img)
    # Print all region areas and centroids
    print(f'Frame {frame_idx}: {len(props)} regions detected.')
    for idx, prop in enumerate(props):
        print(f'  region {idx}: area={prop.area}, centroid={prop.centroid}')
    # Lower area threshold
    centroids = np.array([prop.centroid for prop in props if prop.area > 30])
    print(f'Frame {frame_idx}: {len(centroids)} centroids (area>30): {centroids}')
    if frame_idx == 0:
        if len(centroids) >= num_prawns:
            tracking_data[0, :, :] = centroids[:num_prawns]
            if out is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(video_out, fourcc, fps, (frame.shape[1], frame.shape[0]))
            print(f'Frame {frame_idx}: tracking_data init: {centroids[:num_prawns]}')
        else:
            print(f'Frame {frame_idx}: tracking_data init failed, not enough centroids.')
    if frame_idx > 0:
        prev_positions = tracking_data[frame_idx-1, :, :]
        if len(centroids) >= num_prawns:
            dists = cdist(prev_positions, centroids)
            row_ind, col_ind = linear_sum_assignment(dists)
            # Only take the first num_prawns assignments to avoid more targets than prawns
            tracking_data[frame_idx, :, :] = centroids[col_ind[:num_prawns], :]
        else:
            tracking_data[frame_idx, :, :] = prev_positions
    print(f'Frame {frame_idx}: tracking_data: {tracking_data[frame_idx]}')


    # Visualization
    vis = frame.copy()
    prawn_colors = [ (0,0,255), (0,255,0), (255,0,0) ]  # Red, Green, Blue
    for pid in range(num_prawns):
        pos = tracking_data[frame_idx, pid, :]
        color = prawn_colors[pid % len(prawn_colors)]
        if not np.isnan(pos[0]):
            cv2.circle(vis, (int(pos[1]), int(pos[0])), 10, color, -1)
            cv2.putText(vis, f'Prawn {pid+1}', (int(pos[1])+10, int(pos[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            # Draw trajectory
            for t in range(1, frame_idx+1):
                prev = tracking_data[t-1, pid, :]
                curr = tracking_data[t, pid, :]
                if not np.isnan(prev[0]) and not np.isnan(curr[0]):
                    cv2.line(vis, (int(prev[1]), int(prev[0])), (int(curr[1]), int(curr[0])), color, 2)
    # Write to video if out is initialized
    if out is not None:
        out.write(vis)
        cv2.imwrite(f'debug_out_frame_{frame_idx:03d}.png', vis)
        print(f'Frame {frame_idx} written to video and saved as debug_out_frame_{frame_idx:03d}.png')


cap.release()
if 'out' in locals() and out is not None:
    out.release()
    print('Tracking video strictly replicating MATLAB logic has been saved as', video_out)
else:
    print('No video file generated, please check the tracking process.')


