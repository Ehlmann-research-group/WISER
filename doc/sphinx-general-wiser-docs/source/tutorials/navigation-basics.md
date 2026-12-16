# Navigation Basics

How to move around an image in WISER: which pane is which, how to pan and zoom
in each one, and what the boxes and outlines drawn over the images mean. Read
it before {doc}`Tutorial 1 <01-first-look>`, or come back to it whenever a pane
is not doing what you expect.

:::{figure} ../_static/tutorials/nav_panes.png
:width: 100%
:align: center
:alt: The WISER window with each pane outlined and labelled: Context and Dataset Info on the left, the main window in the centre, Zoom and Spectrum Plot on the right
:::

---

## The panes

WISER shows the same image at several magnifications at once. Each pane has one
job.

| Pane | What it is for | Shown at startup |
|---|---|---|
| **Main window** | The main working view. Click a pixel to read its spectrum, draw regions of interest, split it to compare images side by side. Zooms up to 1600% | Yes |
| **Context** | The whole image scaled to fit, so you can see where you are. Click it to jump the main window there | Yes |
| **Zoom** | A close-up around the last pixel you clicked, for picking exact pixels. Zooms from 100% to 1600% | No |
| **Spectrum Plot** | The spectrum of the pixel you clicked, plus any spectra you have collected or loaded | No |
| **Dataset Info** | The header of each open dataset: size, bands, wavelengths, data ignore value | No |

Show or hide a pane with its button on the main toolbar (**Show/hide the zoom
pane**, **Show/hide the spectrum pane** and so on), or from the **View** menu.
The main window stays in the centre. The other panes can be dragged by their
title bars out of the window entirely, or to another side of it: the Context
pane to any side, and the Zoom, Spectrum Plot and Dataset Info panes to the
left or right.

---

## Panning and zooming

### Panning (moving around)

| To do this | Mouse | Trackpad |
|---|---|---|
| Move up and down | Scroll wheel | Two-finger drag |
| Move in any direction | Hold the **middle button** (press the wheel) and drag | Two-finger drag |
| Move a long way | Drag the scroll bars at the edge of the pane | Same |
| Jump to a place | Click that place in the **Context** pane | Same |

Panning works in the main window and the Zoom pane. The Context pane shows the
whole image and normally has nothing to pan.

### Zooming

| To do this | How |
|---|---|
| Zoom in or out one step | **Zoom in** and **Zoom out** buttons on the toolbar |
| Zoom with the mouse or trackpad | Hold **Ctrl** (Windows, Linux) or **Cmd** (macOS) and scroll. Scrolling up zooms in and keeps the point under the pointer in place |
| Zoom with the keyboard | Click the image first, then press **Ctrl++** or **Ctrl+=** to zoom in and **Ctrl+-** to zoom out (**Cmd** instead of Ctrl on macOS). The keys act on the pane you last clicked: the main window (its active panel, when split) or the Zoom pane |
| Go to an exact zoom | Choose a value from the percentage box, or type a number into it and press Enter |
| See the whole image | **Zoom to fit** (main window only) |
| See one image pixel per screen pixel | **Zoom to actual size** (main window only) |

On macOS it is **Cmd**, not Control, that zooms with the scroll wheel.

Pinching on a trackpad does not zoom; use Cmd or Ctrl with a two-finger drag
instead. TODO(verify): pinch on a Windows precision touchpad, which Windows can
deliver as Ctrl+scroll.

:::{figure} ../_static/tutorials/nav_zoom_toolbar.png
:width: 60%
:align: center
:alt: The zoom group of the main toolbar, labelled from left to right: Zoom in, Zoom out, Zoom to actual size, Zoom to fit and the zoom percentage box
:::

### Which panes zoom

| Pane | Zoom controls |
|---|---|
| **Main window** | All of the above. Each panel of a split main window has its own zoom (see [Split main window](#split-main-window)) |
| **Zoom** | **Zoom in**, **Zoom out**, the percentage box, Ctrl/Cmd+scroll and the zoom keys, in whole steps from 100% to 1600%. The first time it shows an image it starts at four times the main window's zoom, rounded up to a whole step and capped at 1600% |
| **Context** | None. It always fits the image to the pane. Its **Fit image to window** button switches between fitting the whole image and fitting just one side, which leaves the other side scrollable. Ctrl/Cmd+scroll over it changes its size for the moment, but resizing the pane puts it back |
| **Spectrum Plot** | Turn on **Zoom to box** on the plot toolbar and drag a box over the part of the spectrum to see. **Zoom back** steps back one zoom and **Reset zoom** returns to the full plot, or to the range set in **Configure plot...** (both are also on the plot's right-click menu when it is zoomed). Ctrl/Cmd+scroll does nothing there. For an exact range, use **Configure plot...** (see {doc}`Spectra and Spectral Libraries <../user-content/spectra-and-libraries>`) |

---

## What the boxes and outlines mean

WISER draws three kinds of mark over the images. Their colours are set in the
WISER settings dialog (**WISER ▸ Preferences** on macOS, **File ▸
Settings...** on Windows and Linux).

**The viewport box** (yellow by default, **Viewport highlight color**)
: Shows the area another pane is looking at.

  - In the **Context** pane, it outlines what the main window is showing. With a
    split main window, it outlines each panel that shows the same image.
  - In the **main window**, it outlines what the **Zoom** pane is showing,
    while the Zoom pane is open.

  Drag around in one pane and watch the box move in the other. When the box is
  as large as the whole image, the pane it belongs to is showing everything.

**The pixel cursor** (red by default, **Pixel cursor color**)
: Marks the pixel you last clicked, the one whose spectrum is in the Spectrum
  Plot. Its shape is set by **Pixel cursor type**:

  | Pixel cursor type | Draws |
  |---|---|
  | **Crosshair** (the default) | A small cross centred on the pixel |
  | **Large crosshair** | Thin lines through the pixel's centre across the whole image. Zoomed in, they are narrower than the pixel |
  | **Crosshair with box** | The small cross, plus a box around the pixel from 400% zoom up |
  | **Row and column** | Shades the pixel's whole row and column across the image in a see-through fill of the cursor colour, so the data still shows. Each is one image pixel wide from 100% zoom up, and one screen pixel wide below 100%. The selected pixel, where the two cross, is shaded darker. While the mouse pointer is over the image, the row and column under it are shaded too, much more faintly |

  **Row and column** marks the image row and column the pixel lies on, for a
  quick check of striping or calibration along them. The arrow keys move it one
  row or column at a time (see
  [Stepping with the arrow keys](#stepping-with-the-arrow-keys)), and the faint
  shading follows the row and column under the pointer, even as the image
  scrolls. The shading appears in the main window and the Zoom pane only.

  :::{figure} ../_static/tutorials/nav_row_column.png
  :width: 100%
  :align: center
  :alt: The WISER window with the Row and column pixel cursor: a see-through red band one image pixel wide runs along the selected pixel's row and column across the main window, a much fainter pair of bands marks the row and column under the mouse pointer lower right, the Zoom pane shows the selected pixel's bands magnified, and the Spectrum Plot shows the spectrum at pixel (60, 60)
  :::

**The active-panel outline** (your system's selection colour, often blue)
: Appears only when the main window is split. It marks the panel the zoom
  buttons, percentage box, **Zoom to fit** and **Zoom to actual size** act on.
  A panel becomes active when you click it or Ctrl/Cmd+scroll over it.
  Middle-button panning does not change the active panel.

:::{figure} ../_static/tutorials/nav_split_active.png
:width: 100%
:align: center
:alt: A main window split into two panels, the right one outlined as the active panel, with the Context pane showing a yellow viewport box for each panel
:::

---

## Clicking a pixel

Clicking a pixel in the main window or the Zoom pane:

- moves the pixel cursor there,
- centres the Zoom pane on it,
- plots its spectrum in the Spectrum Plot,
- reports its values and its pixel (and, for a georeferenced image, map)
  coordinates in the status bar along the bottom.

If you click a panel showing a different image, the Context and Zoom panes
switch to that image. Clicking in the Context pane only moves the main window;
it does not plot a spectrum.

### Stepping with the arrow keys

After clicking a pixel, press the **arrow keys** to move the pixel cursor one
pixel at a time: left, right, up or down. Each press does exactly what clicking
the neighbouring pixel would: the Zoom pane, the Spectrum Plot, the status bar
and, with linked views, the other panels all follow. This is the quick way to
step through neighbouring pixels while collecting spectra.

- The keys act on the image pane you last clicked or dragged in: the main
  window (the panel you clicked, when split) or the Zoom pane. If you have since
  clicked a text box or another control, click the selected pixel again first;
  a click anywhere else on the image selects that pixel instead.
- Holding an arrow key moves the cursor continuously in the pane you are in.
  The Spectrum Plot, the status bar and the other pane (main window or Zoom
  pane) catch up once you release the key, so a large image does not stall
  while you hold it.
- The cursor stops at the edge of the image.
- When the cursor steps out of view, the pane scrolls to centre it.
- Only the plain arrow keys move the cursor; with Shift, Ctrl, Cmd or Alt held
  they do nothing. To pan, use the scroll wheel, the scroll bars or a
  middle-button drag (see [Panning](#panning-moving-around)).
- The arrow keys do nothing in the Context pane, and nothing before a pixel has
  been clicked.

---

## Split main window

The **Split/unsplit the main view** button on the main toolbar divides the main
window into panels: **1 row x 2 columns**, **2 rows x 1 column**, **2 rows x 2
columns**, or **Other layout...** for any grid.

Each panel has its own small toolbar with a dataset chooser, **Band chooser**
and **Stretch builder**, so each panel can show a different image.

- **Zoom is per panel.** The zoom controls act on the active (outlined) panel
  only. Click a panel before zooming it.
- **Bands and stretch.** In the band chooser and stretch builder, the **Apply
  to every pane showing this dataset** box decides what changes. Ticked, the
  change goes to every pane showing that image. Unticked, it changes only the
  panel you opened it from, so two panels can show the same image in different
  bands. A panel's own bands and stretch are not saved in a project. See
  {doc}`Display and Contrast Stretch <../user-content/display-and-stretch>`.

:::{figure} ../_static/tutorials/nav_split_bands.png
:width: 100%
:align: center
:alt: A main window split into one row and two columns showing the same Caltech image, in true colour on the left and colour infrared on the right, where vegetation shows red
:::

### Linked views

**Link view scrolling** on the main toolbar ties the panels together: panning
or zooming one pans or zooms the others to match, and a click in one puts the
pixel cursor on the same place in all of them.

- Panels showing georeferenced images line up by location on the ground, so an
  image with 60 m pixels and one with 5 m pixels show the same patch of ground
  side by side, even though they are at different zoom percentages.
- Georeferenced images can only be linked if they overlap on the ground.
  Images that are not georeferenced can only be linked if they have the same
  width and height. Otherwise WISER says **Cannot Link Views** and leaves the
  button off.
- With linked views, the Zoom pane keeps its image and follows the clicked
  location onto it, and the Context pane outlines every panel that can be
  mapped onto its image.

The status bar briefly reads **Linked view scrolling is ON** or **OFF** when
you click the button.

---

## The cases people find hardest

### "I zoomed, but the wrong panel changed"

With a split main window, the zoom buttons and the percentage box act on the
outlined panel. Click the panel you want first, or Ctrl/Cmd+scroll over it.

### "I can't zoom with my trackpad"

Plain two-finger scrolling pans; it never zooms. Hold **Cmd** (macOS) or
**Ctrl** (Windows, Linux) while you scroll, or click the image and use the
zoom keys (**Cmd/Ctrl++** and **Cmd/Ctrl+-**). Pinching does not zoom.

### "Where did my PCA result go?"

PCA, MNF, K-means, linear unmixing and band math add their result to the list
of open datasets but do not display it. A PCA result is named **PCA on** followed
by the source image's name. Show it with **Select dataset to view** on the main
toolbar, or with a panel's dataset chooser in a split main window. It has the
same size and georeferencing as the image it came from, so you can show the two
in side-by-side panels and turn on **Link view scrolling** to compare them pixel
for pixel.

A component image usually needs a contrast stretch before it shows anything:
open the **Stretch builder** and choose **2.5% linear**.

### "How do I zoom the scree plot or the scatter plot?"

Plot windows (the PCA scree plot, the **Interactive Scatter Plot**) are not
image panes, and Ctrl/Cmd+scroll does nothing there. Use the toolbar across the
top of the plot:

| Button | Does |
|---|---|
| **Zoom** (magnifying glass) | Drag a rectangle to zoom into it |
| **Pan** (four arrows) | Drag to move; right-drag to stretch the axes |
| **Home** | Back to the original view |
| **Back** / **Forward** | Step through the views you have zoomed to |

Click **Pan** or **Zoom** again to turn it off. In the Interactive Scatter
Plot, the polygon selection does not respond while Pan or Zoom is on, so turn
them off before drawing a selection. The **Axes Limits** button sets the plot's
range by typing values instead.

:::{figure} ../_static/tutorials/nav_scatter_toolbar.png
:width: 75%
:align: center
:alt: The Interactive Scatter Plot with each plot toolbar button named, and the Pan and Zoom buttons highlighted
:::

### "The Spectrum Plot won't zoom"

Scrolling does not zoom it. Turn on **Zoom to box** on the plot toolbar and drag
a box; **Reset zoom** zooms back out. To type exact ranges,
right-click the plot, choose **Configure plot...**, and set them under **X
Axis** and **Y Axis**.

---

**Next:** {doc}`Tutorial 1 — Your First Scene <01-first-look>` puts these
controls to work on a real image.
