# Data

This page follows one object, a baby elephant, from a row in a list to the numbers our model learns from.

| Step | File type | What it is for |
|---|---|---|
| 1 | `.csv` | Lists the objects worth using |
| 2 | `.json.gz` | Says where each object's file is |
| 3 | `.glb` | The 3D object itself |
| 4 | `.png` | Pictures of the object |
| 5 | Tensors | The numbers the model learns from |

## 1. The list of objects (`.csv`)

A table from the TRELLIS-500K dataset. We use its Sketchfab part, which has 168,307 objects, one per row.

| Column | The elephant's row |
|---|---|
| `file_identifier` | `https://sketchfab.com/3d-models/bc8a954d36ce481fb8c31ec05d854bac` |
| `captions` | 11 descriptions, from long to short. The shortest is "Baby elephant." |
| `aesthetic_score` | 5.75, a score for how good the object looks |
| `sha256` | A fingerprint of the file, for checking that it hasn't changed |

The last part of `file_identifier`, `bc8a…4bac`, is the object's **id**. We use it in the next step.

## 2. Where each file is (`.json.gz`)

A lookup table from the Objaverse dataset, which stores the objects. Give it an id and it returns the file's location:

```json
"bc8a954d36ce481fb8c31ec05d854bac": "glbs/000-001/bc8a954d36ce481fb8c31ec05d854bac.glb"
```

It covers 798,759 objects. We only look up the 168,307 from step 1, and all of them are there. The `.gz` ending means the file is compressed.

## 3. The 3D object (`.glb`)

A common file format for 3D objects. It has two main parts:

- **A description**, written as text (JSON). It says what the object is made of.
- **The raw data**, which holds the actual numbers and images.

The description has four lists that matter to us:

| List | What it holds | The elephant |
|---|---|---|
| `nodes` | The object's parts and where each one goes | 4 |
| `meshes` | The shapes, made of triangles | 2, with 214,120 triangles in total |
| `materials` | How the surface looks, such as its colour | 1 |
| `images` | Pictures wrapped around the shape | 1 |

A triangle is three corners, and each corner is three numbers: `x`, `y` and `z`.

## 4. The pictures (`.png`)

We move each object to the centre and make its longest side 1. Then Blender, a 3D program, takes 4 pictures of it from random angles.

Each picture is 256 × 256 pixels. Each pixel is four whole numbers from 0 to 255:

| Red | Green | Blue | Alpha |
|---|---|---|---|
| 38 | 32 | 28 | 255 |

This is a dark brown pixel on the elephant. **Alpha** says how solid the pixel is: 255 is the object and 0 is the empty background.

## 5. What the model learns from (tensors)

A **tensor** is a block of numbers, and its **shape** is its size. Each object becomes three tensors:

| Tensor | Shape | What it holds |
|---|---|---|
| `images` | 4 × 4 × 256 × 256 | 4 pictures, each with 4 values (red, green, blue, alpha) for every pixel |
| `cameras` | 4 × 4 × 4 | One 4 × 4 grid per picture, saying where the camera was and where it pointed |
| `points` | 2,048 × 3 | 2,048 random dots on the object's surface, each with `x`, `y` and `z` |

The pictures are the **question** and the dots are the **answer**: the model sees a picture and must work out the shape.

We then delete the `.glb` and `.png` files, so the full dataset is never stored on the computer.
