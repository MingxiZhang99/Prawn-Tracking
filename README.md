# Prawn Tracking Project

This project provides two approaches for tracking prawns in video sequences: a traditional background subtraction and region analysis method, and a dense optical flow method. Both methods are implemented in Python, with reference MATLAB code for the traditional approach.

## Project Structure

- `prawn_tracking.py`: Traditional prawn tracking using background subtraction, adaptive thresholding, and region analysis.
- `optical_flow.py`: Prawn tracking using dense optical flow (Farneback method).
- `VideoUtilities.m`: Reference MATLAB implementation of the traditional tracking pipeline.
- `bwmask.png`: Binary mask image for region of interest (ROI) selection (required for traditional tracking).
- `source_sequence.avi`: Input video file (not included).

## Traditional Tracking Approach (`prawn_tracking.py`)

The traditional tracking pipeline follows these steps:

1. **Mask Preparation**: A binary mask (`bwmask.png`) is loaded and dilated to define the region of interest (ROI) for tracking.
2. **Background Modeling**: The background is estimated by averaging the first 50 frames of the video.
3. **Foreground Segmentation**: For each frame:
   - The background is subtracted from the current frame (grayscale).
   - Adaptive thresholding is applied to segment moving objects.
   - Morphological operations (opening, hole filling, dilation) clean up the binary mask.
   - Small regions are filtered out based on area.
4. **Object Detection and Tracking**:
   - Connected regions are labeled and their centroids are extracted.
   - In the first frame, the largest detected regions are assigned as initial prawn positions.
   - In subsequent frames, the Hungarian algorithm (linear sum assignment) matches detected centroids to previous positions, ensuring consistent prawn identity tracking.
5. **Visualization**: The tracked positions and trajectories are drawn on the video and saved as an output file.

This approach closely replicates the logic of the provided MATLAB code (`VideoUtilities.m`).

## Optical Flow Tracking Approach (`optical_flow.py`)

The optical flow pipeline uses the Farneback dense optical flow algorithm:

1. **Frame Preprocessing**: Each frame is converted to grayscale and denoised with Gaussian blur.
2. **Optical Flow Calculation**: The Farneback method computes the flow field between consecutive frames, capturing pixel-wise motion.
3. **Visualization**: The flow vectors are converted to HSV color space for visualization, where hue encodes direction and value encodes magnitude. The result is saved as a video.

This method provides a dense motion field, which can be useful for visualizing overall movement patterns, but does not directly output object trajectories.

## Usage

### Traditional Tracking

1. Place your input video as `source_sequence.avi` and the binary mask as `bwmask.png` in the project directory.
2. Run the traditional tracking script:

    ```bash
    python prawn_tracking.py
    ```

3. The output video with tracked prawn positions and trajectories will be saved as `result_traditional.mp4`.

### Optical Flow Tracking

1. Place your input video as `source_sequence.avi` in the project directory.
2. Run the optical flow script:

    ```bash
    python optical_flow.py
    ```

3. The output video visualizing the optical flow will be saved as `result_opticalflow.mp4`.

## Requirements

- Python 3.x
- OpenCV (`cv2`)
- NumPy
- SciPy
- scikit-image

Install dependencies with:

```bash
pip install opencv-python numpy scipy scikit-image
```