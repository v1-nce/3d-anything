# Architecture

How one picture becomes a coloured 3D file, and how the model learned to do it.

```
Using it: photo → remove the background → model → fit the outline → .glb file
Training it: Cap3D objects → prepare once → train → score → keep the best version
```

## The model

The model is called `ShapeModel`. It answers for a grid of 64 × 64 × 64 small cells that surrounds the object: is each cell solid, and what colour is it?

![The whole model, from picture to coloured cells](../assets/model.svg)

`64³ cells × 24` means a 64 × 64 × 64 grid where each cell holds 24 numbers. The model works in 5 steps:

1. **Read the picture.** DINOv3, a ready-made model, cuts the picture into 16 × 16 patches and describes each one with 1,024 numbers. We never train it.
2. **Look up.** Each cell finds the spot in the picture where it would appear, and copies what is there.
3. **Shrink.** Conv blocks let neighbouring cells share what they know. The grid halves three times, from 64³ to 8³.
4. **Think.** A transformer compares each of the 512 remaining blocks with every other block and with all 256 patches. This lets it use the whole picture to guess the hidden sides.
5. **Grow back.** The grid doubles three times, back to 64³. The dashed arrows add the details from before the shrinking. A last layer gives four numbers per cell: one for solid and three for colour.

Steps 3 and 5 form a **3D U-Net**, named after the U shape of going down and back up.

## Inside the parts

![Zoomed in: the look up, the conv block and the transformer layer](../assets/parts.svg)

- **A. Look up:** cells that lie behind each other see the same spot in the picture. Their own place (x, y, z) is what tells them apart.
- **B. Conv block:** a small 3 × 3 × 3 window slides over the grid and mixes each cell with its neighbours. GroupNorm keeps the numbers in a steady range, and GELU lets the model learn more than straight lines.
- **C. Transformer layer:** self-attention lets every token look at every other token, and feed-forward then works on each token alone. The side arrows add the input back, so each layer only has to learn a change. The design comes from [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), but with LayerNorm before each part instead of after it.
