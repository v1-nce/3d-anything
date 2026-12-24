# Data

The schema of every data type we use, in the order the code uses them. All example values come from one real object: a baby elephant.

```
.csv        which objects to use
.json.gz    where each object's file is
.glb        the 3D object
.png        pictures of the object
tensors     what the model learns from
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

- The last part of `file_identifier` (`bc8a...4bac`) is the object's **id**. We need it in step 2.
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

## 3. `.glb`: the 3D object

A common file format for 3D objects. The file is three pieces, one after another:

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

## 4. `.png`: the pictures

Before taking pictures, we move the object to the centre and make its longest side 1. Blender, a 3D program, then takes 4 pictures from random angles, mostly from the side or above. Objects with more than 2,000 parts are skipped, because Blender takes too long to open them.

```
picture:  256 rows × 256 columns of pixels
pixel:    [red, green, blue, alpha]     whole numbers from 0 to 255

[38, 32, 28, 255]     a dark brown pixel on the elephant
[0, 0, 0, 0]          empty background
```

**Alpha** says how solid a pixel is: 255 is the object and 0 is see-through.

---

## 5. Tensors: what the model learns from

A **tensor** is a block of numbers. Its **shape** is its size in each direction. Each object becomes three of them:

```
{
  images:   uint8     [4, 4, 256, 256]     [picture, channel, row, column]
  cameras:  float32   [4, 4, 4]            [picture, row, column]
  points:   float32   [8192, 3]            [dot, xyz]
}
```

`uint8` is a whole number from 0 to 255. `float32` is a decimal.

**`images`** holds the 4 pictures. The 4 channels are red, green, blue and alpha. A `.png` keeps each pixel's four values together, but PyTorch expects all the reds first, then all the greens, and so on.

**`cameras`** says where each picture was taken from, as a 4 × 4 grid:

```
[ right_x   up_x   back_x   position_x ]
[ right_y   up_y   back_y   position_y ]
[ right_z   up_z   back_z   position_z ]
[ 0         0      0        1          ]
```

The last column is where the camera stood. The first three say which way it was turned: its right, its up, and the direction behind it.

**`points`** holds 8,192 random dots on the object's surface:

```
[[-0.0793, -0.2826, 0.2076],
 [-0.1714,  0.2166, -0.1790],
 ...]
```

Every value is between -0.5 and 0.5, because the object is centred and its longest side is 1.

The pictures are the question and the dots are the answer: the model sees a picture and must work out the shape. After this step the `.glb` and `.png` files are deleted.

---

## 6. Three groups

Every object goes into one group, and no object is in two:

```
test:         1,000 objects      used once, at the end, for the final score
validation:   1,000 objects      used to check progress while we improve the model
training:     166,307 objects    what the model may learn from
```

The objects are shuffled the same way every time, so the groups never change.
