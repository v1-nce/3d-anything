# Data

Schema of every data type used in this project:

```
.csv        which objects to use
.json.gz    where each object's file is
.zip        Cap3D: ready-made pictures and coloured dots of each object
.pt         our prepared objects
tensors     what the model learns from
.glb        the 3D file we make
```

---

## 1. `.csv`: the list of objects

From the TRELLIS-500K dataset. We use its Sketchfab file: 168,307 rows, one per object.

```
sha256:           text      "247cf81a961b..."      fingerprint of the file, to check it hasn't changed
file_identifier:  text      "https://sketchfab.com/3d-models/bc8a954d36ce481fb8c31ec05d854bac"
aesthetic_score:  decimal   5.75                   how good the object looks
captions:         text      '["A chubby baby elephant with...", ..., "Baby elephant."]'
```

- The last part of `file_identifier` (`bc8a...4bac`) is the object's **id**. We need it in steps 2 and 3.
- `captions` is a list of descriptions, from long to short. Some objects have none.

---

## 2. `.json.gz`: where each file is

From the Objaverse dataset, which stores the objects. It is one big lookup from id to file path, with 798,759 entries. `.gz` means the file is compressed.

```
{
  "bc8a954d36ce481fb8c31ec05d854bac": "glbs/000-001/bc8a954d36ce481fb8c31ec05d854bac.glb",
  id: path,
  ...
}
```

---

## 3. `.zip`: pictures and dots from Cap3D

[Cap3D](https://huggingface.co/datasets/tiange/Cap3D) is a public dataset (licence: ODC-By) that already has pictures and coloured dots of these objects, so we do not make them ourselves. It has both for 167,050 of our 168,307 objects. We read only the objects we need, straight from the internet.

One object has:

```
20 pictures   512 × 512 pixels    red, green, blue, alpha
20 depths     512 × 512 pixels    how far away each pixel is
20 cameras                        where each picture was taken from
dots          [16384, 6]          x, y, z, red, green, blue
```

**Alpha** says how solid a pixel is: 255 is the object and 0 is see-through.

---

## 4. `.pt`: one prepared object

`src/data/prepare.py` turns each object into this, and saves 500 objects per file:

```
{
  uid:       text                         the object's id
  pictures:  12 small images              256 × 256, cut out around the object
  turns:     float32   [12, 3, 3]         how to turn the object to face each picture
  solid:     compressed                   128 × 128 × 128 cells, each solid or empty
  dots:      float16   [16384, 3]         dots on the surface
  colours:   uint8     [16384, 3]         each dot's red, green and blue
}
```

**How do we know which cells are solid?** We start with a full block and carve it. If any of the 20 pictures sees past a cell, that cell is empty. What is left is the object.

**Why shade the pictures?** Cap3D's pictures are flat, with no light or shadow, but real photos have both. So we add light from a random direction to every second picture.

---

## 5. Tensors: what the model learns from

A **tensor** is a block of numbers. Its **shape** is its size in each direction. A batch is `B` pictures at once:

```
{
  images:     uint8     [B, 4, 256, 256]      the question: red, green, blue, alpha
  placement:  float32   [B, 3]                where the object was in the full picture, and how big
  solid:      float32   [B, 64, 64, 64]       answer: 1 for a solid cell, 0 for an empty one
  colour:     float32   [B, 3, 64, 64, 64]    answer: each cell's colour, from 0 to 1
  coloured:   yes/no    [B, 64, 64, 64]       which cells have a known colour
  dots:       float32   [B, 16384, 3]         the correct surface, used for the score
}
```

`uint8` is a whole number from 0 to 255. `float32` is a decimal.

The answers are always turned to face the picture: x is right, y is up and z points towards the viewer. The model sees a picture and must work out which cells are solid, and what colour they are.

---

## 6. `.glb`: what we make

A common file format for 3D objects, and the one our program saves. The example is the original baby elephant from Objaverse. Our own files store a colour for each corner, called `COLOR_0`, instead of wrapping images around the shape.

The file is three pieces, one after another:

```
header      12 bytes          "glTF", version (2), size of the whole file (6,846,868 bytes)
JSON        3,024 bytes       a text description of the object
BIN         6,843,816 bytes   the raw numbers and images
```

The JSON and BIN pieces each start with 8 extra bytes that give their size and type.

### Inside the JSON piece

These are the fields that matter to us. A `?` means the field can be missing.

```
{
  nodes: [                           the object's parts
    {
      name?:         text
      mesh?:         whole number    which entry in meshes is this part's shape
      children?:     [whole number]  parts attached to this one
      translation?:  [x, y, z]       where the part is
      rotation?:     [x, y, z, w]    how it is turned
      scale?:        [x, y, z]       how much it is stretched
      matrix?:       16 decimals     position, turn and stretch in one, used instead of the three above
    }
  ]

  meshes: [                          the shapes
    {
      name?: text
      primitives: [
        {
          attributes: {
            POSITION:     whole number    where the corners are stored
            NORMAL?:      whole number    which way the surface faces, for lighting
            TEXCOORD_0?:  whole number    which spot of the image goes on each corner
          }
          indices?:   whole number        which corners join into triangles
          material?:  whole number        which entry in materials to use
        }
      ]
    }
  ]

  materials: [...]                   how the surface looks: colour, shininess
  images:    [...]                   pictures wrapped around the shape

  accessors:   [{ bufferView, byteOffset?, componentType, count, type }]
  bufferViews: [{ buffer, byteOffset?, byteLength }]
}
```

**Why are so many fields just a number?** The JSON piece doesn't hold the corners themselves. `POSITION: 0` means "see entry 0 in `accessors`". That entry says what kind of numbers they are and how many, and points to a `bufferView`, which says where they sit in the BIN piece:

```
POSITION: 0  →  accessors[0]: 65,532 corners  →  bufferViews[2]  →  the numbers in BIN
```

### Inside the BIN piece

Once you follow those pointers, a shape is two lists:

```
corners:    [[x, y, z], ...]     decimals
triangles:  [[0, 1, 2], ...]     whole numbers: "join corners 0, 1 and 2"
```

Corners are listed separately because neighbouring triangles share them. The elephant has 125,531 corners and 214,120 triangles.

---

## 7. Three groups

Every object goes into one group, and no object is in two:

```
test:         1,000 objects      used once, at the end, for the final score
validation:   1,000 objects      used to check progress while we improve the model
training:     166,307 objects    what the model may learn from
```

Cap3D has 993 of the test objects and 991 of the validation objects. Our model learned from 40,000 of the training objects.

The objects are shuffled the same way every time, so the groups never change.
