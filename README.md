# Models creator

A FastAPI application to annotate images, train U-Net segmentation models (black and white
masks) on 512×512 images, and test them, with PyTorch or TensorFlow. It does the same for 3D
volumes (multi-class labels) with [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet).

## Install

One file, the same for Windows and Linux: **`install.cmd`**.

- **Windows**: double-click `install.cmd`.
- **Linux**: in a terminal, `sh install.cmd`.

It installs [uv](https://docs.astral.sh/uv/) if it is missing. uv then installs Python 3.12
and the libraries into `.venv`, with the PyTorch that suits the machine (see
[Computation](#computation)). This takes a few GB, mostly PyTorch, TensorFlow and nnU-Net, and needs
an Internet connection. The installer then puts a "Models creator" icon on the Desktop and in
the applications menu (the Start menu on Windows), and offers to start the application.
Nothing is installed outside this folder, except uv (in `~/.local/bin`) and Python (in uv's
cache).

It is safe to run it again, for example after updating the folder or moving it: it brings
the libraries and the icons up to date.

## Start and stop

The icon runs `launch.py`. It starts the server with no window and opens the page in the
browser as soon as the server answers. If the application is already running, it only opens
the page. The server's messages go to `logs/server.log`.

The **Quit** button, at the top right, stops the server and closes the window when the
browser allows it.

Closing the browser also stops it, after a while: each open page tells the server it is
there every 15 s, and the server started by the icon stops once no page has been open for
2 minutes. It never stops while a training or 3D predictions run; it waits for their end,
so a training can be left to run with the browser closed. Settings > **Stop when closed**
sets the delay (2 or 15 minutes, or never). A server started by hand (`launch.py --console`,
`uvicorn`) does not stop on its own.

To see the server's messages live, for example when it does not start:

```
uv run --no-sync launch.py --console
```

then open http://127.0.0.1:8765.

## Tabs

**Data**: choose **2D images · U-Net** or **3D volumes · nnU-Net** above the drop zone.

*2D*: drop a folder containing `imgs/` and `masks/`. Masks are matched to images by
name (`img1.png` ↔ `img1.png`, `img1_mask.png`, `img1_label.png`…). A folder that holds only
images is accepted too (an `imgs/` folder alone, for instance): the dataset, under the name
asked, holds the images and a black mask for each, to draw in Annotation. A folder can be
dropped anywhere in the Data tab. Images are resized to 512×512, and
every non-black pixel of a mask counts as object. `data_examples/` holds a folder of each
kind to try it: `training/` the datasets to train on, `tests/` the images kept apart to
test the models (picked in Inference once put in Data), each with the C. elegans and yeast
sets in `celegans/` and `yeast/`, and the scripts that make them. `data_examples/training/celegans/vers_celegans/` is another one: 10 synthetic brightfield
images of C. elegans worms (adults and larvae, crossing at times) among eggs and dust, which
are not in the masks; `data_examples/make_vers_celegans.py [count] [folder] [seed]` makes
more of them. `data_examples/tests/celegans/vers_celegans_3/` holds 3 other ones, for a quick try
(`make_vers_celegans.py 3 data_examples/tests/celegans/vers_celegans_3 7`), and
`data_examples/tests/celegans/celegans_test_12imgs/` 12 others, e.g. to test a model trained on
`vers_celegans` (`make_vers_celegans.py 12 data_examples/tests/celegans/celegans_test_12imgs 12`);
`data_examples/tests/celegans/celegans_test_12imgs_classes/` has the same 12 images with the 3 classes
of `vers_celegans_classes` (the same command, followed by `classes`).
`data_examples/training/yeast/levures/` holds 10 synthetic brightfield images of budding yeast (15 to 60
cells each, alone or in clumps, many with a bud; dark rim, bright halo, vacuoles) among
debris and air bubbles, which are not in the masks; `data_examples/make_levures.py [count]
[folder] [seed] [classes]` makes more of them. `data_examples/tests/yeast/levures_test_12imgs/` holds 12
others to test a model trained on `levures` (`make_levures.py 12
data_examples/tests/yeast/levures_test_12imgs 12`), and `data_examples/training/yeast/levures_classes/` the same 10
images as `levures` with 2 classes, 1 = cell and 2 = bud (`make_levures.py 10
data_examples/training/yeast/levures_classes 2026 classes`).
`data_examples/training/yeast/yeast_classes_10imgs_training/` holds 10 images of yeast whose cells partly
overlap, with 6 classes that keep them apart: 1, 2, 3 for the cells and 4, 5, 6 for the
buds, two cells (or two buds) that touch or overlap never having the same class, so that
each one is found again as a connected component of its class; the object on top takes the
pixels where they overlap (`data_examples/make_levures_6classes.py [count] [folder] [seed]`).
`data_examples/training/yeast/levures_timelapse/` is a timelapse of yeast growing on glucose: 21 images,
one every 6 min for 2 hours, from 3 cells to 6 cells and 3 buds. The cells follow a model of
the budding cycle in rich medium at 30 °C (doubling in about 90 min, G1 ended by size,
about 75 min budded, axial budding of haploid cells, cells pushed by their neighbours as
they grow). `masks/` holds the cells and buds (0 / 255), `ids/` the number of each cell as
16-bit images (a bud has the number of the daughter it becomes), `lineage.csv` who comes
from whom and when, and `timelapse.gif` the sequence to look at.
`data_examples/make_levures_timelapse.py [folder] [seed] [minutes] [every]` makes others;
with `confluence` in place of the minutes, it runs until the cells cover 85 % of the field.
`data_examples/training/yeast/levures_confluence/` is the same culture until then: 99 images, 9 h 48 min,
the three microcolonies growing, merging and filling the field (193 cells and 141 buds).
`data_examples/training/bacteries_timelapse/` is the same for rod-shaped bacteria (E. coli on an
agarose pad with LB, 37 °C) in phase contrast: 49 images, one every 3 min, from 3 cells
until confluence at 2 h 24 min (477 cells). The rods grow in length, doubling in about
20 min, and divide in the middle once they have added about 2 µm (the "adder"), with a
septum pinching them before; they push each other and form domains of aligned cells. In
the masks a line of background parts two cells that touch. `ids/`, `lineage.csv` and
`timelapse.gif` as for the yeast; `data_examples/make_bacteries_timelapse.py [folder]
[seed] [minutes|confluence] [every]` makes others.

*Several classes*: masks holding several values give a dataset of several classes, the
masks then holding the class of each pixel. Values 1 to 20 are taken as class numbers
(0 = background); masks in colors give a class per color, in that color; other gray levels,
up to 20 of them, give classes in increasing order. A mask of a single value, or of more
than 20 (anti-aliased edges, JPEG), is one class: every non-black pixel. Classes can also
be added in Annotation. `data_examples/training/celegans/vers_celegans_classes/` holds the same 10 worm images
with 3 classes (1 = adult, 2 = larva, 3 = egg), made by
`make_vers_celegans.py 10 data_examples/training/celegans/vers_celegans_classes 2026 classes`. On disk the
classes are named in `classes.json`; masks of one class stay 0 / 255, and 255 still reads
as class 1 once there are several, so classes can be added without touching the masks.
A `classes.json` in the dropped folder gives the dataset its classes (names, colors, and
whether they overlap), unless the dataset already has masks drawn.

*Overlapping classes*: by default a pixel has one class (softmax over the classes, argmax).
When classes overlap (a nucleus inside its cell, a bud over its mother, two cells one over
the other), check **overlapping classes** under the classes in Annotation (at most 8
classes). The masks then hold one bit per class: class 1 = 1, class 2 = 2, class 3 = 4,
class 4 = 8…, so 5 means classes 1 and 3 (`classes.json` becomes `{"overlap": true,
"classes": [...]}`). Painting adds the class picked without removing the others; the eraser
(and Shift) take away only that class; Invert toggles only that class. Turning it on keeps
the masks as they are (each class number becomes its bit); turning it off gives each pixel
the last of its classes (the highest number). Dropped into such a dataset, masks of gray
levels below 2^N are read as these bits, a binary mask (0 / 255) as class 1.
The U-Net trained on it gives N outputs, a sigmoid each, learnt with a binary cross-entropy
on the logits (BCEWithLogits) plus a soft Dice averaged over the classes: each class is a
yes / no of its own. The option **Overlapping classes** of the training form is then
checked and fixed; it can also be checked for a dataset of one class per pixel (the network
then learns each class on its own, without competition between them). Precision, recall and
IoU are computed per class (sigmoid > 0.5) and averaged. In Inference, such a model offers
**one threshold for all classes** or **one per class**, each class with its slider; the
predicted masks hold the bits, shown with the colors of the classes of a pixel mixed, and
the share of each class under each image (their sum may pass the coverage). → Dataset puts
them in a dataset of overlapping classes (one of one class takes them, its masks becoming
class 1). Overlapping classes separate *different* classes that overlap; two objects of the
same class that overlap still form one blob, hence the coloring of
`yeast_classes_10imgs_training`. `data_examples/training/yeast/yeast_overlap_10imgs_training/` holds the
same kind of images with these 6 classes overlapping: each cell and bud keeps its whole
shape, also under the one on top, and two objects of the same class never touch over their
whole shapes (`make_levures_6classes.py 10 overlap`, with its `classes.json`). The
letters A, B, C only keep neighbors apart: nothing in the image tells a cell A from a cell
B, so trained as such the network says A, B and C at once.

*Separating objects that overlap*: in Training, a model of overlapping classes takes
**Interchangeable classes**, groups such as `1-3, 4-6` (Cell A / B / C, Bud A / B / C;
guessed from the names "X A", "X B"…, PyTorch only). At each batch, the objects of the
truth of a group are given its classes again by position (from the top, then the left, each
object takes the first class its neighbors within 2 px have not taken): the network learns
to put two objects that touch or overlap in different classes, so each connected component
of a class is one object, with its whole shape (after Kulikov et al. 2018, *deep
coloring*). The validation then also counts the **objects found** (IoU > 0.5) and their
F1. In Inference, the **Objects** bar separates the objects of the predicted masks of any
segmentation model, with one of two methods:

- **Channels**: the connected components of each class, the way of interchangeable
  classes (done at once for such a model);
- **Shapes**: watershed on the distance to the background of each class (of the union of a
  group of interchangeable classes), then a circle fitted by least squares on the outer
  edge of each piece gives back its part hidden under the neighbor. It needs round objects
  but no special classes: a model of one class "cell" will do.

**Min. size** (px at 512 × 512) leaves out the small pieces, often a cell split between
two classes. **Objects** shows each object in its color (mixed where they overlap), each
image gives the number of objects and of those overlapping another one, and the zip holds
`instances/` (the pictures) and `instances.csv` (image, id, class, area, centroid, the
objects it overlaps). **A corrected by B** (when comparing two models): model A gives the
overlapping objects, model B, trained on the parts of objects that no other covers (one
blob per object, as `yeast_nonoverlap_100imgs_training`), corrects them. Each blob of B goes
to the object of A it shares most pixels with, which takes it (union); the other objects of
A lose its pixels, so an object A cut in pieces becomes one again; two blobs of B in one
object of A both go to it; a blob touching no object of A is a new object. A third picture
shows the result, the zip holds `combined/` and `combined.csv`, and the HTML export
adds it as a third picture on each image, with a line in its Models tab. With the 300-image
model as A and the non-overlap one as B, the false objects drop by a third (38 to 26 on the
12 test images, 102 to 64 on the 30), F1 0.949 to 0.958 and 0.945 to 0.957, the cells
gaining most. `data_examples/tests/yeast/yeast_overlap_test_12imgs/` holds 12 other images to
test (`make_levures_6classes.py 12 data_examples/tests/yeast/yeast_overlap_test_12imgs 12 overlap`), and
`data_examples/tests/yeast/yeast_overlap_test_30imgs/` 30 more of the same kind (seed 30, 1003 cells and
493 buds). On the 12 (415
mother cells, 285 overlapping another one), a model trained 200 epochs on the 10 training
images finds 318 mother cells by Channels (F1 0.61) and 387 by Shapes on its cell mask
(F1 0.86); trained 100 epochs on the 60 images of `data_examples/training/yeast/yeast_overlap_60imgs_training/`
(`make_levures_6classes.py 60 data_examples/training/yeast/yeast_overlap_60imgs_training 777 overlap`, an hour on a CPU), 354 by Channels (F1 0.87, 225 of the overlapping
ones) and 373 by Shapes (F1 0.93, 244): Channels gains most from more images, Shapes still
does better on such round cells.
`data_examples/training/yeast/yeast_overlap_200imgs_training/` has 200 such images, 43 of them confluent
(300 to 500 cells covering 65-85 % of the image, almost all in clumps): `make_levures_6classes.py
200 yeast_overlap_200imgs_training 200 overlap confluent=0.25` (the share of confluent images;
without it the images are those of before). In the confluent ones the recoloring by position
finds no free class for about 3 % of the cells (they stay merged with a neighbor in the
target).
`data_examples/training/yeast/yeast_overlap_300imgs_training/` holds those 200 images and 100 new ones
(`yeast_201` to `yeast_300`, 29 of them confluent): `make_levures_6classes.py 100 folder 300
overlap confluent=0.25`, renumbered after the first 200.
`data_examples/training/yeast/yeast_nonoverlap_100imgs_training/` takes 100 of these 300 images at random
with one-class masks for a simple U-Net (one output): only the parts of a cell or bud that
no other object covers, parted from every neighbor by a band of background (2 pixels on each
side), each object being exactly one blob (its largest piece; one almost hidden under others
is dropped). `make_yeast_nonoverlap.py 100` (seed 100; a 5th argument sets the gap).
`data_examples/tests/yeast/yeast_timelapse_50imgs/` is a timelapse to try the overlap models on a
sequence: yeast drawn as the overlap sets (same look, same 6 classes, the cells the same size)
growing on an agar pad as in `make_levures_timelapse.py` (the population doubling in about 90
min, axial budding, the cells pushed by their neighbors). 50 images, one every 5 minutes
(`make_yeast_timelapse.py`, seed 5050): 20 cells scattered at t = 0, each at its own point of
the cycle, grow into microcolonies, 100 cells and 76 buds covering 39 % of the field at 4 h 05.
Each cell keeps its class from image to image when no neighbor has it (no two neighbors of the
same class in any image); `ids/` numbers the cells for tracking (a bud has the number of the
daughter it becomes), with `tracks.csv` and `lineage.csv`. The model trained on the 300 images
finds 3761 of the 4123 objects of the 50 images (F1 0.89 at IoU 0.5, 0.92 corrected by the
non-overlap model). Its errors are mostly the buds grown big, close to division: of the buds
12 px in radius or more, larger than most buds of the training sets, it takes 332 of 518 for
cells, while it finds 1028 of the 1167 smaller ones.
`data_examples/training/celegans/celegans_overlap_200imgs_training/` gives worms that cross each other
(`make_celegans_overlap.py`, 200 images, seed 2027). It has 4 overlapping classes: Worm A,
Worm B and Worm C, interchangeable (group 1-3), and Egg. The images hold 985 worms, 582 of
them lying across another one. Each worm keeps its whole body in its class, the part under
the other worm included. The worms are translucent: where two of them cross, the image
shows both. `data_examples/tests/celegans/celegans_overlap_test_12imgs/` holds 12 other images to test
(`make_celegans_overlap.py 12 data_examples/tests/celegans/celegans_overlap_test_12imgs 1212`, 54 worms,
32 lying across another one). A fourth argument zooms out: `make_celegans_overlap.py 100
folder 2027 3` draws a field 3 times wider at 1536 px and reduces it to 512, so the worms
are 3 times smaller (about 10 px wide) and 9 times as many per image. On such images a
depth-5 U-Net gets twice the field of view of a worm: trained 100 epochs on 100 images, it
finds 284 of the 456 worms of 12 test images made the same way (F1 0.49), where the same
network trained on full-size worms gets F1 0.29 on them.
`data_examples/training/celegans/celegans_overlap_zoom6_150imgs_training/` goes twice as far:
`make_celegans_overlap.py 150 folder 2027 6`, a field 6 times wider drawn at 3072 px, the
worms half the size of zoom 3 (adults about 53 px long, 5 px wide), 150 images holding
22239 worms, 13037 of them lying across another one (about 5 s an image, each worm, egg
and speck being computed over its own box only). `data_examples/tests/celegans/celegans_overlap_zoom6_test_33imgs/`
holds 33 other images to test it (`make_celegans_overlap.py 33 folder 3333 6`, 5187 worms,
3041 lying across another one).
`data_examples/training/celegans/celegans_overlap_zoom6_300imgs_training/` doubles it:
`make_celegans_overlap.py 300 folder 2027 6`, the same seed, so its first 150 images are those
of the 150-image set; 300 images holding 44459 worms, 26072 of them lying across another one.
`data_examples/tests/celegans/celegans_timelapse_zoom6_50imgs/` is a timelapse of the same
zoom-6 worms crawling on agar: 50 images, one a second (`make_celegans_timelapse.py`, seed
4242). The head sweeps from side to side and the body follows its track (a wavelength of
about 0.65 body length); adults go about 0.2 mm/s, larvae 0.1 mm/s; about 1.5 reversals a
minute, 2 to 5 s each; worms crawl over each other, and come in and leave the field (320
worms seen, 87 of them in all 50 images; an adult moves about 10 px an image). Each image
has its masks of overlapping classes as above, a worm keeping its class while no neighbor
takes it (classes.json), so the overlap models can be tested on it image by image; `ids/`
holds the number of each worm, the same in every image (16-bit, the one on top where two
cross), `tracks.csv` each worm in each image (class, head, centre, area, backing up), and
`timelapse.gif` the sequence. Three classes do not always suffice when worms move: about 5
worms in an image (2 %) touch a neighbor of the same class (259 in the 50 images).
`make_celegans_timelapse.py [frames] [folder] [seed] [zoom out] [every]` makes others.

*Images of N channels*: a TIFF of 2, 4, 9… channels (not RGB) keeps its channels, and the
U-Net trained on it takes N channels in. Every axis besides Y and X counts as channels: the
C axis, but also the pages of a multi-page TIFF (an ImageJ hyperstack `CYX`, a stack of
dates…). Channels that are not 8-bit are brought to 0–255 together (0.5 and 99.5
percentiles of all of them). They are stored as `imgs/<image>.npy` (N × 512 × 512);
Annotation shows them in colors, channel 0 red to the last one violet, the brightest at each
pixel. All the images of a dataset have the same number of channels: another number is
refused. Gray images, RGB and RGBA are read as before (3 channels). 3D volumes (nnU-Net)
still get one gray channel.

`data_examples/training/traces_9ch/` is such a dataset: 60 images of 9 channels, each channel a date
t = 0…8, with 2 to 5 disks moving in the plane from one date to the next, and blobs seen at
one date only. The mask of an image is the track of each disk, the area it sweeps from t = 0
to t = 8; the blobs are not in it, so the network has to look at all the channels.
`data_examples/make_traces_9ch.py` builds it again (`uv run --no-sync data_examples/make_traces_9ch.py`).
`data_examples/tests/traces_9ch_test/` holds 6 other images of the same kind, with their masks, to
test a model in Inference: a U-Net trained on `traces_9ch` (PyTorch, 16 base filters, 40
epochs, about 14 minutes on a CPU) found their tracks with a mean IoU of 0.95.

*Track labels*, for the U-Net tracking (see Training): a mask given as a TIFF of one page
per date, each object with its number (0 = background, 1, 2…, the same number at every
date), is kept as `masks/<image>.npy` (dates × 512 × 512). The PNG mask beside it shows the
objects of all the dates, unless a PNG mask of the same name is dropped too (both are
kept: the PNG for a classic U-Net, the labels for the tracking one). Annotation edits the
PNG only. The dataset card counts the images with track labels. `traces_9ch` and
`traces_9ch_test` hold both: `masks/trace_01.png` (the tracks) and `masks/trace_01.tif`
(the disks, numbered, at each date).

*3D*: a volume is a multi-page TIFF file, or a folder of 2D slices (PNG, TIFF…, stacked in
name order). Put the volumes in `imgs/` and their labels in `masks/` (same names, or
`vol1_mask.tif`…), or drop volumes only: their labels start empty. A dropped folder that
holds only loose slices is one volume. Volumes keep their size and their values (8 or 16
bits); colors and channels are averaged to gray. The spacing (z, y, x) is read from ImageJ
TIFF tags, 1 otherwise. Labels: 0 is the background and every other value a class; small
integers (up to 20) are kept as class numbers, other values (0/255 masks, colors) become
classes 1, 2, 3… in increasing order. In 2D mode, a folder whose `imgs/` holds sub-folders
of slices is offered as 3D.

`data_examples/training/noyaux_3d/` is a small synthetic 3D example to try it: five 16-bit volumes
of 32×64×64 voxels of 1 µm with nuclei (class 1) and their nucleoli (class 2). Four are
multi-page TIFF files, the fifth a folder of PNG slices, with their labels in `masks/`
(`noyaux_01_mask.tif`…, values 0 / 127 / 254). On a CPU, 20 epochs of 10 iterations in
`3d_fullres` (about 7 minutes) reach a validation Dice of 0.97 for the nuclei and 0.81 for
the nucleoli; the nucleoli, small, only appear after about ten epochs.

**Annotation**: the image with its mask overlaid.

| Tool | Key | Use |
|---|---|---|
| Brush | B | Shift = erase |
| Eraser | E | |
| Polygon | P | click = add a point, double-click or Enter = close, Backspace = remove the last point, Esc = cancel, Shift = erase |
| Rectangle | R | Shift = erase |
| Fill | F | fills the clicked area, Shift = empties it |
| Pan | hold Space, or right / middle button drag | |

Mouse wheel: zoom. `[` `]`: brush size. H: hide the mask. O: outline only.
Ctrl+Z / Ctrl+Y: undo / redo. Ctrl+S: save (also done automatically when changing image).

Classes are named and colored in the side panel, as in Annotation 3D: **+ Class** adds
one (a dataset of one class then becomes one of several), double-click a name to rename
it, × removes a class (its pixels become background in every mask, the classes after it
move down by one). 1 to 9 pick the class the tools paint; erasing gives background. "keep
other classes" makes painting change only the background, and erasing only the pixels of
the class picked. Invert swaps the class picked and the background.
← → or A D: previous / next image. 0: fit to the window.

**Annotation 3D**: a volume slice by slice, in the XY, XZ or YZ plane (V), with its labels,
one color per class. Classes are named and colored in the side panel (double-click a name to
rename it, + Class to add one); 1 to 9 pick the class to paint. "keep other classes" makes the
brush paint only the background. Each thumbnail shows how many Z slices hold labels; the
strip under the slice slider shows them along the current axis.

| Tool | Key | Use |
|---|---|---|
| Brush | B | Shift = erase |
| Eraser | E | |
| Fill | F | fills the clicked area of the slice, Shift = empties it |
| Copy slice | C | copies the labels of the previous slice onto this one, Shift = of the next one |
| Pan | hold Space, or right / middle button drag | |

Mouse wheel, ↑ ↓ or W S: change slice (Shift = 10 at a time). Ctrl + wheel: zoom. ← → or A D:
previous / next volume. `[` `]`, H, O, 0, Ctrl+Z / Ctrl+Y and Ctrl+S as in Annotation.

**3D** (next to XY, XZ, YZ, or T): the surfaces of the labels, one color per class, drawn
with [Three.js](https://threejs.org/) in the box of the volume, the current slice as a
translucent plane (↑ ↓ and the slider move it). Drag: rotate, right drag: pan, wheel: zoom,
double-click: fit. The Opacity slider makes the surfaces translucent, to see the classes
inside others. The surfaces are those of the saved labels (unsaved changes are saved
first), made by the server (marching cubes on each class, slightly smoothed; a volume larger
than 192 voxels on a side is first reduced). It shows; it does not edit.

**Training**: choose the dataset, epochs, batch size, learning rate, validation split and
U-Net size. Loss, Accuracy and Recall, as well as IoU, are followed live for training and
validation. Precision is computed too and kept in the model file. The best model (lowest
validation loss) is saved after each epoch that improves it, so stopping a training keeps
the best model so far. The message at the end gives the training time and when the best
model was reached (the "Best epoch" box too); each model card gives them as well (for a
model trained before this was recorded, an estimate from the times of its epochs).

*Continuing a training* (2D): when a model has not learnt enough, **Continue this
training…** under the curves (or **Continue** on its card) fills the form to train it
further, from its own weights and under its own name: its epoch numbers, curves and time go
on (epochs 31 to 60 after 30), and it is replaced only by an epoch better than its best one
(validation loss), so a continuation that does not help leaves it as it was. Choose how many
more epochs, and perhaps a smaller learning rate. Change the name to keep it and make a new
model instead (that is "Start from" below). A PyTorch model also holds the state of its Adam
optimizer at its best epoch (the running means of the gradients and of their squares): a
continuation takes it back, so its first steps are as calibrated as the last ones, the
learning rate being the one of the form (the cosine schedule starts again from it, down to 0
at the last epoch; about 10 times less than the first training's goes on smoothly). The
training says "Adam state resumed"; models saved before hold no such state (Adam restarts).
The file is about 3 times bigger (the 2 moments of each weight): **Settings › Models ›
Optimizer state** can leave it out of the models trained from then on (on by default).

*Scores of a saved model*: each model card gives the validation metrics of its best epoch
(the weights it holds): loss, IoU (mean IoU with classes), objects found and their F1 with
interchangeable classes, the move error for tracking. **Scores** shows its curves again,
epoch by epoch, in the panel above, with the best epoch marked (dotted line) and the metrics
of that epoch, also while another training runs; **close** goes back to the training.
A card also gives the number of images the training used (training + validation). Models
trained before this number was recorded give instead the images their dataset has now. The
size it gives is that of the model file.

### Correcting predictions and training again

1. **Inference**: predict new images with a model, then **→ Dataset** copies the images and
   their predicted masks into a dataset (existing or new). These masks are marked **to
   verify** (an orange `?` on the thumbnail).
2. **Annotation** (or Annotation 3D): the "to verify" filter shows only them. Correct each
   mask, then **✓ Verified** (key V in Annotation): the mark goes, and the next image to
   verify opens. A count of those left is under the filters, and on the dataset card.
3. **Training**: "Leave out the masks still to verify" (checked by default) trains only on
   the verified masks and the ones annotated by hand, so that the errors of the old model are
   not learnt back. **Start from** an existing model trains its weights further
   (fine-tuning) instead of random ones: the network keeps the size of that model (base
   filters and depth; for nnU-Net its configuration and plans: patch, spacing,
   normalization) and its framework, whatever Settings say. Only the models that fit the
   dataset are offered: same number of channels, same kind (one mask or tracking), nnU-Net
   for a 3D dataset. A smaller learning rate (e.g. 0.0001) keeps more of what the model
   learnt. With nnU-Net and other classes than the starting model's, only the last layer
   starts afresh. The model card then says what it was started from.

The marks are kept in `to_review.json` in the folder of a 2D dataset, and in `meta.json`
(`"to_review": true`) for a 3D one.

*Model*: "U-Net · one mask" is the classic U-Net. On a dataset of N classes it gives N + 1
outputs (background first), learnt with a cross-entropy plus a Dice averaged over the
classes, so that a small class counts as much as a large one; precision, recall and IoU
are then means over the classes, and the IoU of each class is shown too. A training can
start from a model only if it gives the same classes. "U-Net tracking" is for images whose
channels are dates, with track labels (see Data): the network looks at a window of three
dates (t − 1, t, t + 1) and gives where the objects are at t and, on their pixels, how far
they move (dx, dy) to t + 1. The same network runs on every date, so each image of 9 dates
gives 9 examples, and a model works on any number of dates. The curves show the error of
the displacements (pixels) instead of the recall. PyTorch only. On `traces_9ch`, 8 epochs
(16 base filters, about 26 minutes on a CPU) reach a presence IoU of 0.91 and a
displacement error of 3.2 pixels (the disks move 10 to 26 pixels per date).

With a 3D dataset the training is nnU-Net's: it plans the network, the patch size, the
spacing and the augmentation from the volumes, then trains its standard `nnUNetTrainer`.
Configuration: `3d_fullres` (default), `2d` (slice by slice, faster) or `3d_lowres` (planned
only for large volumes). nnU-Net's defaults are 1000 epochs of 250 iterations plus 50
validation iterations; the form starts at 100 epochs and lets you lower the iterations.
The validation split works as in 2D (at least one volume; with a single volume it is also
the validation volume). "Slices without labels are not annotated" uses nnU-Net's ignore
label: the Z slices holding no label are not learnt as background, for volumes annotated on
a few slices only. The curves are the losses, the pseudo Dice of the validation batches and
its moving average (EMA), and the pseudo Dice per class; the best model (highest EMA) is
saved after each improvement. At the end, nnU-Net predicts the whole validation volumes
with the best model and gives their Dice. Its log can be unfolded under the curves.

**Inference**: choose a model, or drop a `.pt`, `.keras`, `.h5` file or the `.zip` of an
nnU-Net model, then drop images, or pick a test set and **Add** all its images: the folders of
`data_examples/tests/`, listed by species (`celegans/`, `yeast/`, the others last), read where
they are, then the datasets of Data whose name holds "test".
They can be of any size: the prediction is made at 512×512, then brought back to the image's
size. Results show as a mosaic, or stacked with a before/after slider. Image size (slider or
Ctrl + wheel), opacity, color and threshold can be adjusted. **Zoom**: Shift + wheel on an image
zooms at the cursor (up to ×40, the pixels sharp from ×4), a drag moves the view, a
double-click shows the whole image again; when comparing two models, both show the same
area. Results can be downloaded as a
zip, or copied into a dataset to be corrected in Annotation. A model of N channels takes
images of N channels (TIFF, as in Data); an image with another number of channels is
refused, with both numbers in the message.

*Comparing two models*: under the model, **Compare with** a second one (2D). The same images
are then predicted by both, and each card shows them side by side (A and B, each with its
share of the image, and its objects when they are separated). In Stacked mode, the
before/after slider moves in both at once. Each model separates its objects with its own
method, channels for a model with interchangeable classes and shapes otherwise, unless
**Separate** is pressed, which applies the chosen method to both. The zip and → Dataset take
the first model's results.

*Exporting an inference*: **Export (HTML)** saves a single HTML file that opens in a browser
without the app, so it can be sent to someone else. The images are inside it.
- Its **Results** tab shows the images as Inference does: mosaic or stacked with the
  before/after slider, overlay, mask, image or objects, size, opacity, zoom (Shift + wheel),
  the two models side by side when comparing, and a filter by name.
- Its **Models** tab describes the model or models used:
  - the dataset and the images the model was trained on;
  - the training time, the epochs and their settings;
  - the architecture;
  - the validation scores at the best epoch (per class too);
  - the classes, and which of them are interchangeable;
  - the curves of the training;
  - the settings of the inference: thresholds, method of separation, number of objects.

The file takes about 0.4 MB per image and model.

A model of several classes shows each class in its color, with the share of the image of
each one under it (the threshold does not apply: each pixel gets its likeliest class). Its
masks hold the class numbers; → Dataset gives a dataset of one class the model's classes,
and refuses a dataset with another number of classes.

With a U-Net tracking model, each image (a TIFF of several dates) gives its tracks: the
objects of every date in the color of their track, with the path of their centroids. The
number of tracks is under the image; "open" shows them in Processing › Tracking, date by
date, with their table and CSV.

With an nnU-Net model the tab takes volumes (TIFF files or folders of slices). They are
predicted one after the other at their own size and shown slice by slice in a viewer like
Annotation 3D, with the share of each class. "Test-time mirroring" also predicts the
mirrored volumes and averages them: a little more accurate, up to 8 times slower. Results
download as a zip of label TIFFs (one value per class, listed in `classes.txt`), or go into
a 3D dataset to be corrected in Annotation 3D. The 3D button shows the predicted surfaces.

**Processing**: processings of the masks, after inference. The first one is **Tracking**: it
follows the objects of a sequence from frame to frame. A sequence is an inference session
(the images or volumes predicted together) or a dataset (its masks), its frames in name
order (`frame_01`, `frame_02`… or `t1`, `t2`…). The objects of a frame are the connected
components of its mask (in 3D, of one class or of all), smaller ones than "Min object size"
left out; each is placed at its centroid. Three ways of linking them:

- *Nearest*: nearest neighbours, step by step: the closest pair (track, object) is linked
  first, then the closest among those left, and so on. Simple; identities may swap when two
  objects come close.
- *Hungarian*: the links of a frame are chosen together, by the Hungarian algorithm: as many
  objects as possible, then the smallest sum of squared distances. Better with dense
  objects.
- *Kalman*: a Kalman filter per track, at constant velocity, predicts where its object will
  be; predictions and objects are then paired by the Hungarian algorithm. Objects that cross
  keep their identity. "Acceleration σ" is how much the velocity may change from one frame
  to the next, "Measurement σ" the error of the centroids (pixels).
- *U-Net*: for an image predicted by a U-Net tracking model (source "U-Net tracking", one
  frame per date). The network gave on each object its move to the next date: each track
  goes where its move points, to the object found there. Objects that touch or cross form
  one blob for a moment; the tracks that point into it share it (each pixel to the nearest
  predicted point), so they keep their identity. "Max distance" is for a track whose point
  falls outside every object; no gap. The three other methods can be run on the same
  predicted objects, to compare.
- *Labels*: the track labels of a dataset image as they are, to check or correct them.

A dataset of images of N channels gives one more kind of source, "Dataset · dates as
channels": each image, one date per channel. The objects of date t are the pixels of
channel t above its Otsu threshold (inside the mask of the image when one is drawn in
Annotation, e.g. the objects of all the dates).

An object farther than "Max distance" from a track (its last position, or the Kalman
prediction) is not linked to it. A track may miss up to "Max gap" frames (an object not
detected, or merged with another for a moment). An object linked to no track starts a new
one. Tracks shorter than "Min track length" are left out, their objects gray. The view
shows each frame with its objects in the color of their track, the trails and the IDs; ← →
change frame, Space plays. A click on an object or a row of the table selects its track.
The table gives for each track its frames, its path, net displacement and speed (pixels
per frame) and the mean size of its object. Download (CSV) saves every point (track, frame,
x, y, size, and the Kalman estimate). With 3D volumes the objects and distances are in 3D (z
in X pixels, from the spacing), and the view is a projection along Z. The last result of
each sequence is kept, in `data/processing/tracking/`.

**Correcting the tracks, to make track labels** (2D). This is how track labels are made for
new data, without drawing them:

1. Track an image of a dataset ("Dataset · dates as channels") or one predicted by a U-Net
   tracking model, with Hungarian, Kalman or U-Net.
2. Tick *Correct* under the view. A click then picks an object (A), a second click another
   one (B), at the same date or another (← →).
3. Correct with the buttons or their keys. Ctrl+Z undoes, Esc clears the picks.
   - *Swap from here* (S): A and B, of the same date, exchange their tracks from this date
     on. This is the fix for two objects that crossed and were swapped.
   - *Join* (J): the track of B goes into the track of A, for a track cut in two. An object
     in no track (gray) joins the other's track.
   - *Cut before A* (C): A and what follows become a new track.
   - *Untrack A* (U): A leaves its track, for noise.
   - *Delete track* (Delete): the whole track of A is removed.
4. Press *Save as track labels*. A dataset image gets them as its labels. A predicted
   image is added, with its channels, to the dataset you name (existing or new), then
   gets them. Saving again overwrites the same item.

The objects in no track are left out of the labels. The dataset is then ready for a U-Net
tracking model. With the *Labels* method, the saved labels can be opened again and checked.

`data_examples/training/suivi_2d/` is a sequence to try it, to drop in Data: 30 frames with their
masks, small cells wandering, three pairs of fast ones that cross, one that leaves the
field, one that enters, and one missing from a mask for a frame. With the default
parameters, Nearest and Hungarian give the same tracks there (the objects are sparse), and
turn back where the cells of a pair cross, swapping them; Kalman follows them through.

On 40 new images like `traces_9ch` (139 disks), the U-Net tracking model above follows 134
disks through their 9 dates in one track (96 %), Kalman 125 (90 %) and Hungarian 111 (80 %)
on the same predicted objects. With the true displacements, the U-Net method gets 213 of
the 222 disks of `traces_9ch`, Kalman 192 and Hungarian 168.

**Info**: the framework in use and the other one, their versions and builds (CPU or CUDA),
the compute device and, when no GPU is used, why. For each GPU (through `nvidia-smi`): name,
VRAM used and total, load, temperature, power, clocks and driver, refreshed every 2 s. Also
the system (OS, processor, RAM, Python) and the versions of the libraries (TensorFlow, JAX,
ONNX Runtime… when installed).

**Settings**: dark, light or system theme; the framework for new trainings, PyTorch (`.pt`
models) or TensorFlow / Keras (`.keras` models), while Inference opens both whatever this
setting; the device (auto or CPU only) and the number of CPU threads; Models > **Copy after
training**, a folder (full path, on the computer the application runs on) where each trained
model, with its `.json`, is also copied at the end of the training (stopped ones too), the
message of the training saying where, or why not (folder gone). Only this computer can change
it when the network is open. Settings are kept in
`data/settings.json`. TensorFlow reads the device and threads only when it is first loaded:
after changing them, restart the application.

**Network access** (Settings > Network): *This computer only* (the default) or *Open to the
network*. The change takes effect at once, with no restart: the server always listens on
every interface (`launch.py` binds `0.0.0.0`), and `app/netaccess.py` answers 403 to every
request from another computer while the setting is *local*. When open, the panel shows the
addresses to use from another computer (`http://<name or IP>:8765/`). There is no password:
anyone who reaches the application can change or delete the data, so open it only on a
trusted network. The access can only be changed from the computer the application runs on.
A firewall may block port 8765 (on Windows, the first launch may ask whether Python can use
the network: allow it for private networks to use the open mode). A server started another
way (`uvicorn --host 127.0.0.1`) cannot be opened: the panel says so.

## Where the models are

In `data/models/`, named after the model name given in Training (by default
`unet_<dataset>_<date>_<time>`):

- PyTorch: one `.pt` file holding the weights, the architecture and the training history.
- TensorFlow: a `.keras` file, with a `.json` file of the same name for the history and
  scores.
- nnU-Net: a folder `<name>.nnunet/` in nnU-Net's own trained-model layout (`plans.json`,
  `dataset.json`, `fold_0/checkpoint_best.pth`), plus `meta.json` for the history and
  scores. Its checkpoint holds only what prediction needs. The folder also works with
  nnU-Net's command `nnUNetv2_predict_from_modelfolder -m <folder> -f 0 -chk checkpoint_best.pth`.

The **Download** button of each model card in Training saves a copy elsewhere (a zip for
nnU-Net). 3D datasets are in `data/volumes/` (`.npy` volumes and labels), tracking results in
`data/processing/tracking/`. `data/nnunet/` is
the work folder of the last nnU-Net training (its dataset in nnU-Net's format, the
preprocessed data, `train.log`): it is emptied when the next one starts. `data/` (datasets,
models, results, settings) is not versioned.

## Files

```
install.cmd        the installer (Windows and Linux)
launch.py          what the icon runs
app/main.py        FastAPI routes
app/installer.py   creates the icons (second half of install.cmd)
app/storage.py     datasets and model files on disk
app/unet.py        the U-Net model (PyTorch)
app/training.py    background training and metrics
app/tf_backend.py  the same U-Net, training and prediction in TensorFlow / Keras
app/inference.py   loading models and predicting
app/volumes.py     3D datasets: reading TIFF and slice folders, labels, classes
app/tracking.py    Processing > Tracking: objects of the masks, linking, results
app/nnunet_backend.py  nnU-Net: training (dataset, worker process), models, 3D prediction
app/nnunet_worker.py   the nnU-Net training process (plan, preprocess, train, export)
app/settings.py    settings (data/settings.json)
app/netaccess.py   network access: this computer only, or open
app/sysinfo.py     what the Info tab shows
static/            the interface (HTML, CSS, JavaScript; no dependency but Three.js)
static/vendor/three/   Three.js 0.170.0 and its OrbitControls (MIT), for the 3D view
data_examples/     example folders to drop in the Data tab
data/              datasets, models, results (not versioned)
```

Dropped models are read without running code: `torch.load(weights_only=True)` for PyTorch
(models from this application, the `state_dict` of a U-Net with the same architecture, or
TorchScript) and for nnU-Net checkpoints, and `keras.models.load_model` in safe mode for
`.keras` / `.h5`. An nnU-Net zip may come from this application or from
`nnUNetv2_export_model_to_zip`; its model must take one channel (grayscale).

## Computation

`install.cmd` chooses the PyTorch build. It takes the CUDA 13.2 build when `nvidia-smi` shows
a driver for CUDA 13 and a card that CUDA 13 supports (compute capability 7.5 or more: RTX
20xx and newer). Otherwise it takes the CPU build, which is smaller and computes just as fast
on the CPU. It prints its choice ("PyTorch: cpu" or "PyTorch: cu132"). To force one, set
`MC_TORCH=cpu` or `MC_TORCH=cu132` before running it; by hand, it is
`uv sync --group cpu` or `uv sync --group cu132`. A plain `uv sync`, or `uv run` without
`--no-sync`, puts back PyTorch from PyPI (the CPU build on Windows).

With the CUDA build, the application uses the GPU automatically, unless Settings > device is
"CPU only"; otherwise it computes on the CPU. Info shows which device is used. On a CPU, keep a small network (8 or 16 base filters).
Measured on a Xeon W-2223, per image and per epoch: 0.3 s with 8 filters, 0.6 s with 16,
1.5 s with 32, so about 1 minute per epoch for 100 images with 16 filters.

nnU-Net trains in its own process, with a few data augmentation processes beside it;
Stop and Quit end them all. On a CPU, a 3D network is slow: with the small synthetic volumes
of the tests (32×64×64), an epoch of 4 iterations took 10 s; real volumes and 250 iterations
take far longer, so check a dataset with few epochs or iterations, or train on a machine
with an NVIDIA GPU and bring the model back as a zip. `torch.compile` is off (no Triton on
Windows).

TensorFlow does not use GPUs on native Windows since version 2.11 (only under WSL2), so it
always computes on the CPU there. Its first loading takes up to half a minute; it is loaded
only when it is selected in Settings or a `.keras` model is used.
