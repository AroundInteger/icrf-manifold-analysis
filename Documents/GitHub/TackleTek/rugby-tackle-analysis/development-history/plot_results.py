import matplotlib.pyplot as plt
import numpy as np

def plot_results(self):
    plt.figure(figsize=(15, 10))
    shoulder_positions = np.array(self.shoulder_positions)
    hip_positions = np.array(self.hip_positions)
    plt.plot(shoulder_positions[:, 0], shoulder_positions[:, 1], label='Right Shoulder')
    plt.plot(hip_positions[:, 0], hip_positions[:, 1], label='Right Hip')
    plt.xlabel('X Position (pixels)')
    plt.ylabel('Y Position (pixels)')
    plt.title('Relative Positions of Right Shoulder and Right Hip')
    plt.legend()
    plt.gca().invert_yaxis()
    plt.show()

    plt.figure(figsize=(15, 10))
    plt.plot(self.shoulder_speeds, label='Right Shoulder Speed')
    plt.plot(self.hip_speeds, label='Right Hip Speed')
    plt.xlabel('Frame')
    plt.ylabel('Speed (pixels/second)')
    plt.title('Speed of Right Shoulder and Right Hip')
    plt.legend()
    plt.show()

    plt.figure(figsize=(15, 10))
    plt.plot(self.ankle_distances, label='Right Ankle Distance')
    plt.plot(self.shoulder_distances, label='Right Shoulder Distance')
    plt.plot(self.hip_distances, label='Right Hip Distance')
    plt.xlabel('Frame')
    plt.ylabel('Distance (pixels)')
    plt.title('Distances from Point (2755, 1678)')
    plt.legend()
    plt.show()