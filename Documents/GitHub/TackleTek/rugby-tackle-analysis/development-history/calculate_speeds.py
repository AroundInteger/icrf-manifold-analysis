import numpy as np

def calculate_speeds(self, fps):
    for i in range(1, len(self.shoulder_positions)):
        shoulder_speed = np.sqrt((self.shoulder_positions[i][0] - self.shoulder_positions[i-1][0])**2 + 
                                 (self.shoulder_positions[i][1] - self.shoulder_positions[i-1][1])**2) * fps
        hip_speed = np.sqrt((self.hip_positions[i][0] - self.hip_positions[i-1][0])**2 + 
                            (self.hip_positions[i][1] - self.hip_positions[i-1][1])**2) * fps
        self.shoulder_speeds.append(shoulder_speed)
        self.hip_speeds.append(hip_speed)