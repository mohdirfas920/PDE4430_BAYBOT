# One thing BayBot has perceived, expressed relative to base_link
# (x forward, y left). Published by the camera and LiDAR detectors.

# What it is:
#   "large_sphere", "small_sphere", "cylinder", "object" (unclassified),
#   "bay_strip"   (coloured floor strip seen by the camera),
#   "bay_opening" (opening of the three-wall bay found in the LiDAR scan)
string label

# Which sensor produced it: "camera" or "lidar"
string source

# Colour class from perception.yaml (camera only, "" otherwise)
string colour

# Position of the object (ground contact point / centre) in base_link
float32 x
float32 y

# Same position in polar form: bearing in rad (+ = left), distance in m.
# distance < 0 means "too close to measure" (e.g. the object is inside the funnel
# and its bottom is hidden below the image).
float32 bearing
float32 distance

# Estimated diameter / width in metres (0 if unknown)
float32 size

# For "bay_strip" / "bay_opening": direction pointing INTO the bay, in base_link (rad)
float32 orientation

# 0..1, how much the detector trusts this result
float32 confidence
