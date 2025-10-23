# 📦 EGriDTBP_Dynamics_*_class.py Dependencies

## 🎯 **Complete Dependency Analysis**

### **📁 Files Found:**
- `EGriDTBP_Dynamics_3_class.py` ✅
- `EGriDTBP_Dynamics_4_class.py` ✅
- `EGriDTBP_Dynamics_5_class.py` ✅
- `EGriDTBP_Dynamics_6_class.py` ✅
- `EGriDTBP_Dynamics_7_class.py` ✅
- `EGriDTBP_Dynamics_8_class.py` ✅
- `EGriDTBP_Dynamics_9_class.py` ✅

**Note:** Files 1 and 2 are missing from the sequence.

---

## 📋 **Dependencies by File:**

### **🔹 EGriDTBP_Dynamics_3_class.py:**
```python
import cv2                    # OpenCV for computer vision
import numpy as np            # NumPy for numerical operations
import matplotlib.pyplot as plt  # Matplotlib for plotting
import mediapipe as mp        # MediaPipe for pose estimation
```

### **🔹 EGriDTBP_Dynamics_4_class.py through 9_class.py:**
```python
import cv2                    # OpenCV for computer vision
import numpy as np            # NumPy for numerical operations
import matplotlib.pyplot as plt  # Matplotlib for plotting
import mediapipe as mp        # MediaPipe for pose estimation
from scipy.stats import norm  # SciPy for statistical functions
```

---

## 🎯 **Complete Dependencies List:**

### **Core Dependencies:**
1. **`opencv-python`** (cv2) - Computer vision and image processing
2. **`numpy`** (np) - Numerical computing and array operations
3. **`matplotlib`** (plt) - Plotting and visualization
4. **`mediapipe`** (mp) - Google's pose estimation framework

### **Additional Dependencies (Files 4-9):**
5. **`scipy`** - Scientific computing (specifically `scipy.stats.norm`)

---

## 📦 **Installation Requirements:**

### **pip install commands:**
```bash
pip install opencv-python
pip install numpy
pip install matplotlib
pip install mediapipe
pip install scipy  # Only needed for files 4-9
```

### **Or use requirements.txt:**
```txt
opencv-python>=4.5.0
numpy>=1.21.0
matplotlib>=3.5.0
mediapipe>=0.8.0
scipy>=1.7.0
```

---

## 🔍 **Dependency Usage Analysis:**

### **OpenCV (cv2):**
- Color space conversion (`cv2.cvtColor`)
- HSV color filtering (`cv2.inRange`)
- Morphological operations (`cv2.morphologyEx`)
- Contour detection (`cv2.findContours`)
- Drawing operations (`cv2.rectangle`, `cv2.circle`)

### **NumPy (np):**
- Array operations (`np.array`, `np.ones`)
- Mathematical operations
- Data manipulation

### **Matplotlib (plt):**
- Plotting and visualization
- Figure creation and management
- Data visualization

### **MediaPipe (mp):**
- Pose estimation (`mp.solutions.pose.Pose`)
- Drawing utilities (`mp.solutions.drawing_utils`)
- Pose connections (`mp.solutions.pose.POSE_CONNECTIONS`)

### **SciPy (scipy.stats.norm):**
- Statistical functions
- Normal distribution operations
- Probability calculations

---

## 🎯 **Key Differences:**

### **Files 3 vs 4-9:**
- **File 3**: Basic dependencies only (cv2, numpy, matplotlib, mediapipe)
- **Files 4-9**: Additional `scipy.stats.norm` for statistical analysis

### **Evolution Pattern:**
- Files appear to be **progressive versions** with increasing functionality
- Later files (4-9) include statistical analysis capabilities
- All files share the same core computer vision and pose estimation functionality

---

## ✅ **Summary:**

**All EGriDTBP_Dynamics_*_class.py files require:**
- **4 core dependencies**: opencv-python, numpy, matplotlib, mediapipe
- **1 additional dependency** (files 4-9): scipy

**Total packages needed:** 5 Python packages for full functionality across all files.
