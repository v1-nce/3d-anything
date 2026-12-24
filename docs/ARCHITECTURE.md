# Architecture

How a 3D object from the internet teaches our model to turn a picture into a shape.

```
list of objects  →  download one  →  pictures + dots  →  delete the file  →  train  →  score
```

## The data code: `src/data/`

- `stream.py` lists the objects and downloads them one at a time from Hugging Face. Each file is deleted after use, so nothing piles up.
- `sample.py` opens an object, centres it and makes its longest side 1.
- `render.py` takes the pictures, which are the questions.
- `shape.py` puts dots on the surface, which are the answers.
- `split.py` splits the objects into three groups: training, validation and test.

[DATA.md](DATA.md) shows what the data looks like at each step.

## The model code: `src/`

- `model.py` is the model. It takes one picture and gives back 2,048 dots.
- `score.py` measures how far those dots are from the correct ones. Lower is better.
- `train.py` improves the model step by step and saves the version that does best on validation objects.

```
python -m src.train --objects 100 --steps 3000
```

## What is missing

This first model is a small baseline: it gives dots, without colour or a surface. The next one must give a coloured 3D file that people can open and reuse.
