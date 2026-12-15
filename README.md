# TraitementImages

Version de OpenCV utiliser

#A face detection
#python -m pip uninstall opencv-python -y
#python -m pip install opencv-python==4.10.0.84
#python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'CascadeClassifier'))"

problème connu :
AttributeError: module 'cv2' has no attribute 'CascadeClassifier'
Cela signiefie que il faut opencv-python==4.10.0.84