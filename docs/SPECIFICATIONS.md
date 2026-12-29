# Specifications

The exact sizes and settings of `ShapeModel`. [ARCHITECTURE.md](ARCHITECTURE.md) shows how the parts fit together.

## Input and output

`B` is how many pictures go in at once.

```
in:   images      [B, 4, 256, 256]        red, green, blue, alpha, from 0 to 255
      placement   [B, 3]                  middle (x, y) and size of the object in the full picture

out:  solid       [B, 64, 64, 64]         a score for each cell; a sigmoid turns it into a chance
      colour      [B, 3, 64, 64, 64]      red, green, blue, from 0 to 1
```

## Settings

```
width       768      numbers per transformer token
depth       12       transformer layers
heads       12       attention heads per layer, 64 numbers each
channels    24       numbers per cell at 64³; doubles each time the grid halves: 24, 48, 96, 192
tokens      768      512 blocks of the grid + 256 patches of the picture
```

## Weights

```
DINOv3 ViT-L/16         303,079,424      ready-made, not trained

transformer              85,056,000
3D U-Net                  1,192,564      shrink, grow back and the last layer
linear layers             1,099,472      between DINOv3, the U-Net and the transformer
learned positions           589,824      one for each block and patch
trained by us            87,937,860
```

## Training

```
loss              solid or empty (cross-entropy) + overlap (Dice) + colour (average difference)
optimizer         AdamW, weight decay 0.05
learning rate     rises to 0.0001 over the first 5%, then falls to 0 along a cosine
gradient limit    1.0
```
