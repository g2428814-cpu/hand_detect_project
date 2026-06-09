import sys
import mediapipe as mp

print("Python:", sys.executable)
print("sys.path[0]:", sys.path[0])
print("mediapipe module:", mp)
print("mediapipe __file__:", getattr(mp, "__file__", None))
print("mediapipe __path__:", getattr(mp, "__path__", None))
print("mediapipe __version__:", getattr(mp, "__version__", None))
print("has solutions:", hasattr(mp, "solutions"))
print("dir(mp) contains 'solutions':", "solutions" in dir(mp))