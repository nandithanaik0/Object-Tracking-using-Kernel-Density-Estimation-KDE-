##one that works
##Nanditha Naik....
##EE5571
import cv2
import numpy as np
from sklearn.neighbors import KernelDensity

def extract_color_features(frame):
    ycbcr = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_hist = cv2.calcHist([ycbcr], [0], None, [256], [0, 256])
    return y_hist.ravel() / y_hist.sum()  # Normalize

def motion_estimation(prev_frame, curr_frame):
    ##Estimate motion betn two frames by optical flow
    flow = cv2.calcOpticalFlowFarneback(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY),
                                        cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY),
                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    motion_hist = np.histogram(mag, bins=30, range=(0, 30))[0]
    return motion_hist.astype(np.float32) / motion_hist.sum()  # Normalize

def main(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, prev_frame = cap.read()
    prev_frame = cv2.resize(prev_frame, (640, 480))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        color_features = extract_color_features(frame)
        motion_features = motion_estimation(prev_frame, frame)
        combined_features = np.hstack((color_features, motion_features))

        ## KDE setup and density calculation###
        kde = KernelDensity(kernel='gaussian', bandwidth=0.1)
        kde.fit(combined_features.reshape(-1, 1))
        
        #$#density at each pix###
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).flatten()
        log_density = kde.score_samples(img_gray.reshape(-1, 1))
        density = np.exp(log_density)
        mask = density > np.percentile(density, 99)  ##percentile threshold

        output_frame = frame.copy()
        output_frame[mask.reshape(frame.shape[0], frame.shape[1])] = [0, 0, 255]

        cv2.imshow("Detected Objects", output_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

        prev_frame = frame

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main("car.mp4")
