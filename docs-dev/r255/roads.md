# R255 -- the fill's two roads are one law

The item, as `realtime.md` and the CHANGELOG carried it under "not right
yet": *the fill's small-batch loop is not its sweep's equal, and is older
than this round: it is not handed Painter's polygon key and it settles a
depth tie against the buffer by another rule.* The round's empty-box reject
had hit it by accident (section 6 of `realtime.md`): it ran before the count
that picks the loop or the sweep, a dense mesh seen small changed road, and
540 of 4,800 pixels of a Painter's frame differed from 1.92.0's. Taking the
count first put that right and left the cause where it was: which road a
batch took depended on how many triangles it had, and the picture could
depend on the road.

What was asked: make the loop the sweep's equal for both differences, or
remove the loop if the sweep is no slower at small counts (measure); prove
it with a test that fills the same batches through both roads over the
encodings and requires identical buffers; then check neutrality against the
release before -- frames that never took the loop must not change -- and
say which frames do.

What was found on the way: the two differences were four, there was a
second count one level up, and all of it was in 1.92.0's pictures.

Everything here was measured headless, on four cores, with NumPy 2.5.3 on
Python 3.13; the proof was run again on NumPy 1.26.4 with Python 3.11.

## 1. The roads

`core/raster.py` fills emitted triangles three ways.

- **`fill`** visits one triangle at a time and writes as it goes. Its depth
  test is the named tie rule: nearer wins, equal depth goes to the lowest
  triangle id, against whatever the buffer holds.
- **`fill_batched`** hands the *big* triangles of a call (a pixel box of
  more than `LARGE_TRI_PX` = 16,384) to `fill`, then fills the *small* ones
  by a **sweep**: every candidate pixel of a size class at once, the
  fragments of the whole batch sorted per pixel, the winners written.
- Between the two, until this change, two counts chose. Inside
  `fill_batched`, fewer than `BATCH_MIN_TRIS` = 24 small triangles went to
  a **loop** in place of the sweep -- and the loop was plain `fill`. And in
  `rasterize`, a call of fewer than 24 triangles in all never reached
  `fill_batched`: it went to `fill` whole.

The loop and the sweep computed every fragment with the same arithmetic,
operation for operation (6,048 fills of disjoint triangles into empty
buffers, over the seven depth formats at three widths, three cull modes,
Painter's, coverage, affine weights and jitter: every plane the same bits).
What they did with the fragments was not the same:

| | the loop (`fill`) | the sweep |
| --- | --- | --- |
| Painter's polygon key | not handed it: z-buffered by the triangle's own depth, against a buffer of keys | handed it |
| a fragment level with the buffer | the lower triangle id takes the pixel | the buffer keeps it (a strict `<` before the tie rule is asked) |
| an A-buffer's fragments | appended in submission order | appended size class by size class, submission order within one |
| two pieces of one polygon, level in depth and id | the piece submitted first wins the pixel | the piece of the smaller size class does |
| a punch-through test into a buffer with affine weights | fills it | raised (section 4) |

The first two were on the list. The third matters because
`render._composite_abuffer` sorts by pixel and depth with a stable sort, so
between fragments of equal depth the append order IS the compositing order.
The fourth decides whose barycentric weights and whose coverage a seam
pixel carries.

`rasterize`'s own count repeated the second, third and fourth rows one
level up (there `fill` was handed the key): a call of 23 triangles was
`fill`'s law throughout, a call of 24 the batch's.

## 2. It was in 1.92.0's pictures

None of this needed the round's reject. Each of the following was rendered
on the 1.92 tag.

- **Painter's presets.** `PSX`, `PSX_HIRES`, `SATURN`, `THREEDO` and
  `GBA_MODE5` snap vertices to the pixel grid. A dense mesh seen small then
  has almost no live triangle left: on the scene `test_o7` was written for
  (a floor, a box standing in it, a ball of 47,000 triangles two pixels
  wide, 80 x 60) the camera's call held 11 small ones. Fewer than 24: the
  loop, without the key. 533 to 535 of 4,800 pixels under each of the five.
  `NAMCO_S21` and `SUPERFX` cull back faces without snapping; with the five
  they make seven presets that looped a floor of nine tiles with a box
  standing in it (23 small triangles; 621 to 644 of 76,800 pixels) and two
  boxes through each other on a floor (15; 861 to 923 of 19,200). The four
  Painter's presets that neither snap nor cull (`DOOM`, `MEGA_DRIVE`,
  `SEGA_32X`, `SNES`) kept 27 or more small triangles on those scenes and
  were swept.
- **A count.** A decal lying on a floor, and a box: 16 triangles, 160 x 120
  at a 4x supersample, default settings. The call goes to `fill` and the
  decal's lower ids take the shared pixels. Add a second box that the first
  one hides completely -- it owns no pixel of the G-buffer -- and the call
  holds 28 triangles, 26 of them small: the sweep, and the floor keeps the
  pixels. 1,630 of 19,200 pixels of the frame change. A third box, the
  same.
- **Worker processes.** `core/render.py` renders a band with a scissor, and
  a band's raster holds only the triangles that reach its rows. A decal on
  a floor with a ball of 576 triangles in one corner, 160 x 120 at 4x: the
  frame's call is swept; a band below the ball holds four triangles and
  was `fill`'s. The frame rendered in 2, 4 or 8 bands differs from the
  frame rendered whole on 1,396 of 19,200 pixels (rows 30 to 56).
- **The A-buffer.** Two see-through sheets at one height over a floor, one
  larger than the other, Transparency: A-Buffer, 6 triangles. Beside twelve
  more small sheets elsewhere in the frame the two composite in another
  order: 49 pixels (larger sheet submitted first, no supersample), 19 (the
  same at 4x) and 70 (smaller first, 4x) beyond the new sheets' own, and
  none in the fourth arrangement. Under Sorted Blend, none.

## 3. Remove the loop, or make it equal

**The sweep is not as quick at small counts.** `fill_batched` alone, the
small triangles of a call and nothing else, 1920 x 1080, a 24-bit depth
buffer, an empty buffer; milliseconds, the best of sixty interleaved runs
on the idle machine. "Before" is the loop of the tree before this change
(1.92.0's `fill`), "equal" the loop as it is now.

| triangles across | count | loop before | the sweep | equal loop | sweep / before | equal / before | sweep / equal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 to 6 px | 1 | 0.25 | 0.32 | 0.40 | 1.31 | 1.62 | 0.81 |
| | 2 | 0.31 | 0.32 | 0.48 | 1.04 | 1.56 | 0.67 |
| | 4 | 0.42 | 0.43 | 0.61 | 1.03 | 1.46 | 0.71 |
| | 8 | 0.66 | 0.44 | 0.89 | 0.67 | 1.36 | 0.49 |
| | 16 | 1.15 | 0.47 | 1.55 | 0.41 | 1.35 | 0.31 |
| | 23 | 1.58 | 0.51 | 1.95 | 0.32 | 1.24 | 0.26 |
| 10 to 30 px | 1 | 0.26 | 0.35 | 0.40 | 1.35 | 1.54 | 0.88 |
| | 2 | 0.35 | 0.41 | 0.52 | 1.17 | 1.48 | 0.79 |
| | 4 | 0.52 | 0.61 | 0.73 | 1.18 | 1.41 | 0.84 |
| | 8 | 0.83 | 0.76 | 1.11 | 0.91 | 1.34 | 0.68 |
| | 16 | 1.61 | 1.41 | 1.96 | 0.87 | 1.22 | 0.72 |
| | 23 | 2.20 | 1.59 | 2.63 | 0.72 | 1.20 | 0.60 |
| 40 to 80 px | 1 | 0.41 | 0.75 | 0.58 | 1.82 | 1.41 | 1.29 |
| | 2 | 0.62 | 1.18 | 0.78 | 1.90 | 1.26 | 1.51 |
| | 4 | 1.16 | 2.20 | 1.42 | 1.90 | 1.22 | 1.55 |
| | 8 | 2.18 | 4.07 | 2.54 | 1.87 | 1.17 | 1.60 |
| | 16 | 3.79 | 7.01 | 4.38 | 1.85 | 1.15 | 1.60 |
| | 23 | 5.68 | 11.75 | 6.60 | 2.07 | 1.16 | 1.78 |
| 100 to 126 px | 1 | 0.78 | 1.44 | 1.00 | 1.86 | 1.28 | 1.45 |
| | 2 | 1.48 | 2.82 | 1.77 | 1.91 | 1.20 | 1.59 |
| | 4 | 2.92 | 5.80 | 3.46 | 1.99 | 1.19 | 1.68 |
| | 8 | 4.86 | 10.27 | 5.74 | 2.11 | 1.18 | 1.79 |
| | 16 | 10.13 | 25.07 | 11.63 | 2.47 | 1.15 | 2.16 |
| | 23 | 15.80 | 35.87 | 18.22 | 2.27 | 1.15 | 1.97 |

On triangles 40 pixels and more across -- the frame at a high supersample,
where everything is large in pixels, which is what the loop was kept for --
the sweep takes 1.8 to 2.5 times the loop's time at every count from 1 to
23. So the loop stays, by the measure asked for. (On triangles a few pixels
across the sweep was the quicker road from eight up before this change and
is at every count now; the count is a crude guess at which road is quicker,
and since the roads are one law a better guess is free to replace it.)

**Where the sweep's time goes.** The same 23 triangles of 100 to 126
pixels (137,256 fragments), an instrumented copy of the sweep, the best of
25: 48 ms, against 24 for the equal loop on the same triangles.

| phase | ms |
| --- | --- |
| edge functions over the bucket grid | 5.3 |
| which candidates are inside; their weights, depth, rounding | 6.8 |
| the depth test and its filter | 3.1 |
| the perspective divide, the corner-weight gather, the combine | 7.4 |
| concatenating the slices | 0.9 |
| sorting the fragments by pixel, depth and id | 11.3 |
| picking the winners and writing them, in sorted order | 12.8 |

Half of it is the resolve, which a loop that writes as it goes does not
have.

**The first equal loop was no quicker than the sweep.** The obvious way to
make the loop equal is to make it of the sweep's own statements: one
triangle at a time over its exact box (no padding to a size class), every
fragment into the sweep's sort. It is exactly equal and it took 38.5 ms
where the sweep took 38.6 (23 triangles of 100 to 126 pixels; the old loop
17.7 in the same run), and up to four times the sweep's time on triangles
a few pixels across. With that loop the right answer would have been to
remove the loop. The loop worth keeping is the one that writes as it goes,
so that is the one that was made equal: `fill` itself, taught the batch's
law.

**What equality costs.** The "equal / before" column: 15 to 28 % on
triangles 40 pixels and more across (41 % on a single one of 60 pixels,
which is 0.17 ms), 20 to 62 % on smaller ones, where the sweep is the
quicker road anyway. The extra work is a plane of marks read and written per
triangle and the sweep's combine in place of `fill`'s (which is the cheaper
of the two statements: 2.4 against 3.1 ms on 137,000 fragments).

**`rasterize` on whole small scenes**, the camera of the demo scene, a
24-bit depth buffer; milliseconds, the best of 80 over two rounds in each
tree:

| scene | size | 1.92.0 | before | now | now / before |
| --- | --- | --- | --- | --- | --- |
| a floor and a box, 14 triangles | 320 x 240 | 5.42 | 5.88 | 6.27 | 1.07 |
| | 1280 x 960 | 91.5 | 100.6 | 100.7 | 1.00 |
| | 2560 x 1920 | 396 | 406 | 406 | 1.00 |
| a decal, a floor and a box, 16 | 320 x 240 | 6.06 | 6.41 | 6.67 | 1.04 |
| | 1280 x 960 | 91.8 | 99.4 | 89.0 | 0.90 |
| | 2560 x 1920 | 447 | 475 | 417 | 0.88 |
| nine tiles and a box, 30 | 320 x 240 | 13.4 | 11.6 | 11.4 | 0.98 |
| | 1280 x 960 | 80.2 | 81.1 | 81.1 | 1.00 |
| | 2560 x 1920 | 322 | 325 | 310 | 0.95 |
| a floor and a coarse ball, 50 | 320 x 240 | 7.44 | 7.02 | 6.67 | 0.95 |
| | 1280 x 960 | 95.8 | 91.1 | 91.9 | 1.01 |
| | 2560 x 1920 | 397 | 402 | 404 | 1.01 |
| the demo scene, 782 | 320 x 240 | 14.9 | 13.8 | 15.1 | 1.09 |
| | 1280 x 960 | 158 | 149 | 147 | 0.99 |
| | 2560 x 1920 | 711 | 667 | 630 | 0.94 |

Between 0.88 and 1.09, which is the spread of the machine: these frames
spend their raster in the big triangles, which this change does not touch.

## 4. The law, and the loop written to it

**THE BATCH LAW** is stated once, in `fill_batched`'s docstring, and is
what a call resolves to whichever road computes it.

1. The big triangles are filled first by `fill`, in submission order, each
   fragment by the named tie rule against whatever the buffer holds.
2. The small triangles are then ONE BATCH against the buffer as step 1 left
   it. A fragment is a candidate when it is strictly nearer than that
   buffer (within the tolerant limit when an A-buffer collects; always,
   without a depth test). Among the candidates on a pixel the nearest wins,
   equal depth goes to the lowest id, and a tie in both to the earlier in
   the batch's order: size class (width, then height), then submission. An
   A-buffer receives the candidates in that order, after step 1's.

That is the sweep, read off its statements; not one of them was changed
(but for the raise below). So a small triangle never takes a pixel from an
equal depth already in the buffer, whatever the ids, where `fill` gives
that pixel to the lower id. It is not `fill`'s law, and it is the law every
frame of a dense mesh has been drawn by (section 8 says what follows from
that).

**The loop is `fill(as_batch=True)`**, and four things make it the sweep's
equal.

- *The order.* `fill_batched` hands it the small triangles sorted as the
  sweep takes them -- `np.argsort(key, kind='stable')` over the same size
  classes the sweep walks with `np.unique`. That order is the A-buffer's
  append order and the winner between two fragments level in depth and id,
  so it is part of the law.
- *The depth test.* One boolean plane, `own`, marks the pixels this call
  has written. Where it is unset the buffer still holds what the call
  found, and the test is the strict `<` -- the sweep's candidacy. Where it
  is set the holder is a fragment of this call, itself strictly nearer than
  what was there, and the test is the tie rule: a fragment that beats or
  ties the holder is strictly nearer than the old buffer too, so it is a
  candidate, and a fragment that does not beat the holder cannot be the
  batch's winner. What stands at the end is, per pixel, the first of the
  candidates in (depth, id, batch order): the sweep's sort. The plane is
  one `np.zeros` a call (0.05 ms at 1920 x 1080; only the pages under the
  batch are ever touched).
- *Painter's key.* It is handed the key, and it casts the key to float32
  and adds the offset in float32, as the sweep does. `fill`'s own statement
  adds in float64 and casts the sum: the same float for a float32 key and
  an offset a float32 holds, which is what every caller passes
  (`polygon_depths` returns float32; a Z Offset is a float32 product), and
  another float for other pairs -- 614 of 2,100 float64 keys under an
  offset of 1e-4.
- *The combine.* The perspective weights and the affine weights are
  combined over the corner weights with the sweep's own statement,
  `np.einsum('nk,nkc->nc', ...)` on contiguous float32 arrays. `fill`
  writes three products and two sums, which is the same float on this
  machine and need not be on every one: `einsum` adds each product into its
  accumulator in one C statement, which a build for a processor with fused
  multiply-add may fuse, and three separate ufunc calls never are. (The
  proof also holds `einsum` to give a row the same bits whatever rows are
  beside it, 1 to 256 at a time: both roads, and the sweep's own slices,
  stand on that.)

Everything else in `fill` was the sweep's arithmetic already: the edge
functions and the watertight window, the weights, the depth and its
rounding or encoding, the coverage of the winner.

**Which calls the loop takes.** `raster.loop_is_sweep` names the two shapes
it is proven for, which are the two every caller of the rasteriser uses: a
z-tested write with no A-buffer (the opaque pass, Painter's, punch-through,
the bakes), and a collection that writes no depth (the A-buffer, the shadow
volumes, the volume spans; depth-tested or not). A depth write beside an
A-buffer, or one without a depth test, is resolved by the sweep's sort
against the buffer the call found; nothing calls the fill that way, and
`fill_batched` sweeps such a call whatever its count, so it has one road
too. `fill(as_batch=True)` raises on those shapes instead of drawing another
picture.

**`rasterize` chooses by no count.** `batched=None`, every caller's choice,
is `fill_batched`. A census of overdraw (Debug Pass: Overdraw) keeps the
sequential fill, which it needs to count, and `batched=False` asks for
`fill`'s law by name; its docstring says that is another law and not
another way to the same one.

**The count before the reject stays where section 6 put it.** It no longer
protects the picture. It still picks the road, and what a dense mesh leaves
the reject is triangles a pixel or two across, which the sweep fills
quicker than the loop at every count (in a quarter of its time at 23).

**A raise the proof found in the sweep.** The first run of the proof's
punch-through shape died in the sweep with a shape error from `einsum`.
When a `frag_test` drops some fragments of a slice, the sweep filtered the
weights it had computed and not the corner weights it had gathered, and
the affine combine then read all of the latter against the kept former. It
needs a buffer with the affine plane, and the one caller that passes a
`frag_test` (the Alpha Clip promotion) fills a buffer without it: affine
texturing refuses the promoted road by name. So no frame reached it; the
loop never had it, which made it a fifth way the two differed. One line:
the corner weights follow their fragments.

## 5. The proof

`tests/test_r255_roads.py`, 11 tests and 41 checks, about 25 seconds,
registered in `tests/run_all.py`. A fill is forced down a road by
`BATCH_MIN_TRIS` (0 sweeps, a large number loops), and each test that
claims a road watches that it was taken: `fill(as_batch=True)` is the loop,
a request for a bucket's grid is the sweep.

The batches are made to collide. Their triangles come from a small pool of
polygons, and the pieces of one polygon lie about one place and, for seven
polygons in ten, in one plane -- so two pieces of a polygon are level in
depth and id wherever they overlap, and different polygons (this call's or
an earlier call's, drawn in the same places) are level in depth alone.
Corners are free, on the integer grid, on the pixel centres or on a quarter
grid; boxes run from a pixel to most of the 64 x 48 frame, and the line
between big and small is lowered for half the batches so that there are
big triangles too.

- **a. The same batches through both roads** (`test_a`): 2,160 fills, every
  plane of the G-buffer (`tri`, `bary`, `depth`, `zndc`, `front`, and
  `zkey`, `bary_lin`, `cvg` where they exist) and every array of the
  fragment list compared bit for bit. Six shapes (opaque; Painter's; the
  A-buffer; the A-buffer without a depth test; Painter's A-buffer with a Z
  Offset; a punch-through test) x fifteen formats (LINEAR at 16, 24 and 32
  bits; N64_FLOAT18, the three GameCube layouts, W_FIXED and VOODOO_W16 at
  16 and 24) x three cull modes x four starting buffers (empty; a backdrop
  with holes; an earlier call's triangles of higher ids; of lower ids),
  twice over 23 batches, each fill with or without the coverage plane,
  affine weights, jittered samples and a triangle map. A check counts the
  pairs covered: all 317 of shape x format, shape x cull, shape x buffer,
  format x cull, format x buffer, and each of shape, format, cull and
  buffer with each of the four options.
  `test_a2`: a float64 key table and an offset no float32 holds, 36 fills,
  the same bits -- the pair that shows which key statement the loop runs.
  `test_a3`: `einsum` over a slice is `einsum` over the whole.
- **b. Both roads are the law** (`test_b`): the law written out a second
  time in the test. Each triangle's own fragments come from a fill of that
  triangle alone into an empty buffer, where there is nothing to resolve;
  who keeps a pixel is then decided in plain Python -- the big ones in
  order by the tie rule, the small ones with a dictionary keyed by pixel
  that holds the least (depth, id) among the strictly nearer. 192 fills
  (four formats, two cull modes, six shapes, four buffers), the loop and
  the sweep each compared with it. The size classes are worked out there
  with integers, not with the module's logarithm.
- **c. A count picks nothing.** `test_c1`: eleven small triangles in the
  left half of the frame, alone (looped) and interleaved with thirty more
  in the right half (swept), at the shipped count: the left half is the
  same bits, planes and fragment list, over 384 fills of every shape.
  `test_c2`: through `rasterize`, a decal lying on a floor, alone (4
  triangles) and with 19, 20, 21, 22 and 60 slivers elsewhere -- calls of
  23, 24, 25, 26 and 64 triangles, which cross both of the old lines -- the
  same bits under the decal at 16, 24 and 32 bits. The check after it says
  who the law gives the tie to (the floor: its triangles are big and in the
  buffer first), and the one after that that `batched=False` gives it to
  the decal.
- **d. A band is the frame's own rows.** `test_d`: the raster with a
  scissor, 168 bands of 8, 30 and 60 rows over a floor, a decal on it and
  two boxes, under the z-buffer, Painter's and the A-buffer of each; every
  band's rows are the whole frame's rows in every plane and in the
  fragment list. The frame is swept and its bands looped. `test_d2`:
  through `core/render.py`, the frame of section 2 in 2, 4 and 8 bands is
  the whole frame.
- **e. The comparison can fail** (`test_e`, and the last check of c2, d2
  and g). Each old habit is put back as a mutant and must be caught on the
  fills it touches, and only there. The loop not handed the key: 48 of 48
  Painter's fills whose depth code reads z, none of 144 others (and none of
  24 under W_FIXED, whose code reads w and never the key). `fill`'s tie
  rule against the buffer: 22 of 27 written fills over an earlier call of
  higher ids, none of 108 collections (that mutant is `fill` as it stands,
  three products and all, so its comparison leaves the weight planes out
  and does not hang on whether a build fuses). Submission order: 82 of 108
  collections, and 32 of 108 written fills (two pieces of one polygon).
  `rasterize`'s count: the banded frame is 1,396 pixels from the whole one,
  1.92.0's figure exactly; and with both counts put back the decal has its
  2,400 pixels up to 25 triangles and none from 26.
- **f. Another law is asked for by name** (`test_f`): the shapes with one
  road are swept under a count that asks for the loop; `fill(as_batch=True)`
  refuses them; the census of overdraw still runs the sequential fill.
- **g. Frames** (`test_g`): two frames through `core/render.py` that the
  old roads drew another way, the same bits by the count's own choice, by
  the loop and by the sweep. Painter's, a box standing half in a floor of
  nine tiles, 640 x 480: 31 emitted triangles, 20 of them small -- the call
  1.92.0 looped without the key (6,561 pixels with that habit put back).
  And a decal lying on a floor and a box, 16 triangles: the call 1.92.0
  sent to `fill` (3,421 pixels).

**On the tree before the change** ten of the eleven tests fail (the
eleventh is `einsum`'s): `test_a`, `test_c1` and `test_e` die on the sweep's
own raise, a2 on all 36 fills, c2 at 26 and 64 triangles, d on its bands,
d2 by 1,396 pixels, g by 6,561 and 3,421; b and f ask for a keyword that
tree does not have.

**Two NumPys.** The module passes on NumPy 2.5.3 (Python 3.13) and on NumPy
1.26.4 (Python 3.11), which matters here: under 1.x a Python float next to
a float32 scalar makes a float64 (`1.0 / area` in the loop), under 2.x a
float32, and the loop's scalars meet the sweep's arrays in exactly those
places. They land on the same floats either way (a quotient of float32
operands computed in float64 and rounded once more is the float32
quotient), and the proof says so on both.

**`test_o7`** (`tests/test_r255_realtime.py`) told the road by whether the
size classes were asked for. Both roads ask now (the loop takes its order
from them), so it would have passed with the count moved back behind the
reject. It tells the road by `fill(as_batch=True)` instead, and fails that
mutant again -- on the road, while its frame check passes: the frame is the
same bits whichever road the reject leaves, which is this change seen from
that test.

## 6. Neutrality against 1.92.0

Three trees side by side, one process each: the 1.92 tag, this tree before
the change, and this tree. The same inputs in each (one seeded generator);
results compared by SHA-256 over every plane, or over the frame.

**The fill.** 5,400 calls of `fill_batched` on batches of 2 to 2,500
colliding triangles (section 5's generator at 96 x 72), across the fifteen
formats, three cull modes, six shapes, four starting buffers and the
options. For each call the road 1.92.0 took is worked out from its inputs
by 1.92.0's own rule, and each tree also fills it with the sweep forced.

| 1.92.0 took | calls | this tree is 1.92.0 | the tree before is 1.92.0 | this tree is 1.92.0 with its sweep forced |
| --- | --- | --- | --- | --- |
| the sweep | 1,785 | 1,785 | 1,785 | 1,785 |
| neither (no small triangle) | 60 | 60 | 60 | 60 |
| the loop | 3,555 | 925 | 3,555 | 3,555 |

**The raster.** 900 cases through `rasterize`: nine scenes (decals on
floors, tiles, boxes through each other, coarse and dense balls, the demo
mesh) at four sizes, with the clipper, vertex snapping, affine subdivision,
the half-pixel shift, bands, two calls into one buffer, and an A-buffer
collected over an opaque depth, with or without a Z Offset.

| in the case 1.92.0 took | cases | this tree is 1.92.0 | the tree before is 1.92.0 | this tree is 1.92.0 swept |
| --- | --- | --- | --- | --- |
| no loop | 554 | 554 | 554 | 554 |
| a loop (`fill` directly with small triangles, or the small-batch loop) | 346 | 149 | 346 | 346 |

So at both levels: where 1.92.0 swept, the same bits; where it looped, the
bits of its own sweep. The new tree draws every call as 1.92.0's sweep
draws it.

**Frames.** Eleven scenes under each of the 121 presets, 1,331 frames
through `core/render.py`: `apply_preset`, then the size below, Output Scale
off, square pixels, `aa_samples` as the preset has it up to 4, one thread,
no worker processes, Device: CPU, every cache cold. In the 1.92.0 process
`fill` and `fill_batched` are wrapped to record the road each raster call
of each frame took.

| scene | size | no raster call of 1.92.0 looped | the same bits | one did | the same bits |
| --- | --- | --- | --- | --- | --- |
| the demo scene | 160 x 120 | 121 | 121 | 0 | |
| a floor, a sunk box, a dense ball two pixels wide (`test_o7`'s) | 80 x 60 | 115 | 115 | 6 | 1 |
| a decal on a floor, a dense ball a pixel wide (`test_o7`'s) | 160 x 90 | 115 | 115 | 6 | 1 |
| a decal on a floor and a box (16 triangles) | 160 x 120 | 0 | | 121 | 51 |
| nine floor tiles and a box half in them (30 triangles) | 320 x 240 | 37 | 37 | 84 | 77 |
| the demo scene, its box see-through | 160 x 120 | 5 | 5 | 116 | 116 |
| a see-through decal on a floor, a see-through box in it, a ball | 160 x 120 | 5 | 5 | 116 | 116 |
| two boxes through each other on a floor (26 triangles) | 160 x 120 | 107 | 107 | 14 | 7 |
| the demo scene, every preset at a 4x supersample | 160 x 120 | 121 | 121 | 0 | |
| nine tiles and a box, every preset at 4x | 200 x 150 | 107 | 107 | 14 | 7 |
| a decal on a floor and a box, every preset at 4x | 160 x 120 | 0 | | 121 | 14 |
| **all** | | **733** | **733** | **598** | **390** |

The tree before the change is 1.92.0 on all 1,331. Every one of the 208
frames that differ took a loop on 1.92.0.

The 34 parked viewport frames of `realtime.md`'s Neutrality section were
measured before this change and their scene (S2) is not in the repository,
so they were not run again; what stands in their place is the table above
and the two before it.

## 7. Which frames change

The 208, by kind.

- **Painter's, where a call of 24 triangles or more holds fewer than 24
  small ones: 31 frames.** The loop drew its triangles without the key.
  `test_o7`'s two scenes under the five presets that snap (533 to 535 of
  4,800 pixels; 59 to 68 of 14,400), the nine tiles and the two boxes under
  the seven that cull (621 to 644 of 76,800; 861 to 923 of 19,200; 320 to
  332 of 30,000 at 4x).
- **A small triangle lying exactly at a depth already drawn, in a call of
  fewer than 24 small triangles: 177 frames**, all of them the decal on its
  floor. Under the 70 presets that supersample four times the floor's two
  triangles are big: they are drawn first and keep the shared pixels, where
  `fill` gave them to the decal's lower ids -- 1,609 to 2,643 of 19,200.
  Under the other 51 all 16 triangles are small, one batch; the lower id
  wins as it did, and the frame is the same bits. With every preset at 4x,
  107 of 121 (the other 14: the eleven Painter's presets, whose polygon
  keys are level on no pixel; the two wireframe presets; and `NDS`).
- **Equal-depth see-through fragments in a call of fewer than 24 small
  triangles: none of the 208.** The 232 frames whose transparent pass
  1.92.0 gave to `fill` -- twelve see-through triangles of a box, a decal
  and a box -- are the same bits. A frame can still differ this way: the
  two sheets of section 2 under A-Buffer, 6 triangles, are 49 of 19,200
  pixels from 1.92.0's frame with the larger sheet submitted first and none
  with the smaller first (19 and 70 at a 4x supersample), because the batch
  takes the smaller size class first whatever the submission. Under Sorted
  Blend, none in any arrangement.

Beyond the three, and in no frame of the corpus: where two pieces of one
clipped or subdivided polygon meet in a call of fewer than 24 small
triangles, the seam pixel may carry the other piece's weights and coverage.
The weights are the same polygon's, equal to the last bit or two.

None of the three kinds depends any longer on how many triangles the call
holds, on what else stands in the scene, or on the band a worker was
handed.

## 8. What is left

- **The batch law is not `fill`'s law.** A tie between a small triangle
  and the buffer goes to the buffer, whatever the ids; a tie between two
  small triangles, or between a big one and the buffer, goes to the lower
  id. Two things follow.

  *The size a triangle is drawn at can choose between coincident surfaces.*
  The decal of section 7 takes the shared pixels where its floor is drawn
  small (one batch: the lower id) and loses them under the 70 presets that
  supersample the floor past 16,384 pixels. That was true of every call of
  24 small triangles or more in 1.92.0; it is true of every call now.

  *The GPU Rasteriser disagrees with the CPU on such a tie.* The compute
  kernel (`gpu/craster.py`), its NumPy mirror and the tie referral's replay
  run the named tie rule over all the triangles of a pixel -- `fill`'s law.
  On the decal test of `test_c2` at 320 x 200 the kernel's mirror gives the
  decal 2,400 of 64,000 pixels and the CPU gives it none. On 1.92.0 the two
  agreed in a call of fewer than 24 triangles and disagreed above; they
  disagree at any count now. (At 160 x 100 the floor's triangles are small
  too, the batch gives the tie to the lower id, and the two agree: 600
  pixels each.) A card's own depth test (LESS) gives a tie to the triangle
  drawn first, which is the lower id wherever triangles are drawn in order.

  It was kept because moving it moves frames that never took the loop,
  which this change was not to do. The other direction was measured on the
  same 1,331 frames -- `fill`'s tie rule on every road, one line in the
  sweep and one in the loop:

  | frames that differ from 1.92.0 | this change | `fill`'s rule on every road |
  | --- | --- | --- |
  | of the 733 where no call of 1.92.0 looped | 0 | 70 |
  | of the 598 where one did | 208 | 31 |

  The 70 are the decal under a dense ball (`test_o7`'s second scene) in
  the 70 presets that supersample four times; the 31 are the Painter's
  frames, which either direction puts right. Closing it is a choice between
  two changes of picture: teach the kernel and the replay the batch law
  (the GPU Rasteriser's frames move to the CPU's on such ties, and the size
  dependence stays), or teach the sweep `fill`'s rule (those 70 frames and
  their like move, the size dependence goes, and the CPU, the kernel and a
  card agree).
- **The count is a crude guess at the quicker road.** Section 3: a batch
  of eight triangles a few pixels across is swept in half the loop's time
  and still looped. Since the roads are one law, a guess that reads the
  boxes (they are in hand) can replace the count with no picture at stake.
  Not done here: the call it would speed up takes a millisecond or two.

## Files

`core/raster.py` (`loop_is_sweep`, `fill(as_batch=)`, THE BATCH LAW and the
loop branch of `fill_batched`, the corner weights after a `frag_test`,
`rasterize`'s choice, `BATCH_MIN_TRIS`'s note), `gpu/craster.py` (a
paragraph of the module's docstring: the kernel's law is `fill`'s),
`tests/test_r255_roads.py` (new), `tests/test_r255_realtime.py`
(`test_o7` tells the road by the loop's call), `tests/run_all.py`,
`CHANGELOG.md`, `README.md` (the suite's count), `realtime.md` (its "not
proven" item, its Neutrality and Pins notes), this file.
