1 % Load and preprocess the video
2 videoReader = VideoReader('source_sequence.avi'); % Input video
3 mask = imresize(imread('bwmask.png'), [480, 640]); % Load and ...
resize mask
4 se = strel('disk', 120);
5 mask = imdilate(mask, se); % Expand mask for ROI
6
7 % Build background model from the first 50 frames
8 bg_frames = zeros(480, 640, 50);
9 for i = 1:50
10 frame = readFrame(videoReader);
11 bg_frames(:, :, i) = rgb2gray(frame); % Convert to grayscale
12 end
13 bg_model = mean(bg_frames, 3); % Average to create background ...
model
14
15 % Track prawn positions
16 num_frames = 250;
17 tracking_data = NaN(num_frames, 3, 2); % [Frame, PrawnID, X/Y]
18 for frame_idx = 1:num_frames
19 % Read and preprocess frame
20 frame = readFrame(videoReader);
21 gray_frame = rgb2gray(frame);
22 diff_frame = abs(double(gray_frame) - bg_model); % ...
Background subtraction
23 binary_frame = imbinarize(uint8(diff_frame), 'adaptive', ...
'Sensitivity', 0.5);
24 binary_frame = imopen(binary_frame & mask, strel('disk', 5));
25 binary_frame = imfill(binary_frame, 'holes'); % Cleanup ...
binary mask
26
27 % Detect objects and track
28 stats = regionprops(binary_frame, 'Centroid', 'Area'); % ...
Get object data
29 centroids = cat(1, stats.Centroid);
30 areas = [stats.Area];
31 valid_centroids = centroids(areas > 100, :); % Filter ...
small objects
32 if frame_idx == 1
33 if size(valid_centroids, 1) ≥ 3
34 tracking_data(1, :, :) = valid_centroids(1:3, :); ...
% Initialize
35 else
36 error('Insufficient prawns detected in frame 1.');
17
HT 2023, Uppsala University • Mingxi Zhang, Tingting Lyu
37 end
38 else
39 % Match objects based on nearest neighbor
40 prev_positions = squeeze(tracking_data(frame_idx - 1, ...
:, :));
41 distances = pdist2(prev_positions, valid_centroids); % ...
Distance matrix
42 [¬, min_idx] = min(distances, [], 2);
43 tracking_data(frame_idx, :, :) = ...
valid_centroids(min_idx, :);
44 end
45 end