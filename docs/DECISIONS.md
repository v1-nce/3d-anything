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
- **Ready-made data:** use Cap3D's pictures and coloured dots instead of making our own. This replaces the streaming, dots, cameras and huge objects decisions above.
- **What the model answers:** solid cells in a grid, with a colour for each. Dots alone cannot be saved as a surface.
- **Second model:** version 1 squeezed the whole picture into a short summary and gave blobs. In version 2 each cell looks up its own spot in the picture. The error on validation objects fell from 4.9% to 3.9%.
- **Thin walls:** a cell counts as solid when it is 30% full, not 50%. The higher limit left holes in thin objects.
- **Outline:** fit the shape to the photo's outline after the model answers, which brings back thin parts.

## 2026-12-25

- **Clean-up:** remove the first small model, and the code that made our own pictures and dots with Blender. Cap3D and the second model replaced them. Commit `3de1618` still has both.
- **Folders:** group the code by step: `data`, `model`, `training`, then `mesh.py` and `make.py`.
- **Model versions:** each trained model gets its own folder, starting with `models/v1`. A new run cannot replace an old one.

## 2026-12-29

- **Code style:** names explain the code instead of comments, with one step per line and a blank line between steps. Ruff now also fails functions that are too complex.
- **No hints from the answer:** the model no longer gets the size and position of the object, because a real photo does not come with them. On 38 validation pictures, leaving them out raised the error of version 1 from 3.5% to 4.3%, so its earlier scores were too good.
- **Scores:** also show the share of the surface within 1%, and the front and back apart. One average hid how wrong the shapes were.
