DECISIONS

This is a log of the decisions and steps I have taken to build 3D Anything.

## 2026-12-23

- **Data:** use the Sketchfab objects listed in TRELLIS-500K. It has 168,307 objects that were already picked for quality.
- **Streaming:** download each object, use it, then delete it. The full set is too big to store on a laptop.

## 2026-12-24

- **Dots:** use 8,192 per object instead of 2,048. The gap between dots is then about one pixel of our pictures.
- **Cameras:** take most pictures from the side or above. From below, many objects only show their base.
- **Huge objects:** skip those with more than 2,000 parts. They take too long to open.
- **Buildings and places:** keep them, but score them separately because they are harder.
- **Training:** use the school cluster's GPUs, never the laptop.
- **First model:** a small baseline, trained on 2,966 objects. It uses the picture, but it stopped improving early, so the next model needs more data and a better design.
- **Direction:** build and train our own model instead of fine-tuning TRELLIS.2, because the main goal is to learn machine learning.
