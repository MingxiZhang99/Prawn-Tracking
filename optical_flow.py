import cv2
import numpy as np

def track_with_optical_flow(video_in, video_out,
                           pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0):
    """
    使用Farneback稠密光流法进行视频运动跟踪，并保存可视化结果。
    参数可调以优化性能和效果。
    """
    cap = cv2.VideoCapture(video_in)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    ret, prev = cap.read()
    if not ret:
        print('Cannot read video')
        return
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    # 降噪
    prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)
    hsv = np.zeros_like(prev)
    hsv[...,1] = 255

    frame_idx = 1
    skip = 1  # 可调：每隔多少帧计算一次光流
    print_interval = max(1, total_frames // 100)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if skip > 1 and (frame_idx % skip != 0):
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 降噪
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # 可选：边缘增强
        # gray = cv2.Canny(gray, 50, 150)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
        )
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        hsv[...,0] = ang * 180 / np.pi / 2
        hsv[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        out.write(bgr)
        prev_gray = gray
        if frame_idx % print_interval == 0:
            print(f"OpticalFlow: {frame_idx}/{total_frames} frames processed...")
    cap.release()
    out.release()
    print("Optical flow tracking finished. Output saved to:", video_out)

if __name__ == '__main__':
    # 直接在程序中指定输入输出文件
    video_in = 'source_sequence.avi'
    video_out = 'result_opticalflow.mp4'
    print(f'输入: {video_in}\n输出: {video_out}')
    track_with_optical_flow(video_in, video_out)
