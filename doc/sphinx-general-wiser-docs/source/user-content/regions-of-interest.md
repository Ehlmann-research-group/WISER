# Regions of Interest

A **Region of Interest (ROI)** is a named, colored set of pixels on a raster
dataset. ROIs turn "that patch of ground" into something the rest of WISER can
compute with: a mean spectrum, an endmember, a training set, a background
estimate for MTMF, a mask, or an exported file.

For a walkthrough see {doc}`Tutorial 3 <../tutorials/03-regions-of-interest>`.

---

## Structure

One ROI holds any number of **selections**, each one of:

- **Rectangle selection** — drag a box
- **Polygon selection** — click vertices, close the shape
- **Multi-pixel selection** — click pixels to add or remove them, then press
  Enter or right-click to finish; Esc cancels

Starting another selection tool while one is still in progress cancels the one
in progress: a shape you were drawing is discarded, and a selection you were
editing (with **Edit selection *n* geometry**) goes back to its shape before the
edit. Esc while editing works differently by shape: it cancels a multi-pixel
edit, but keeps the edits to a rectangle or polygon.

Selections may be scattered anywhere in the scene and may overlap. **Overlap is
not a problem**: every operation counts each pixel once.

Building one ROI from several small, well-separated selections usually gives a
better class signature than one large block, because it samples more of the
illumination and material variation.

---

## Creating one

1. Click **Add new Region of Interest** (the map-pin button) on the main toolbar
   or the zoom
   pane's toolbar.
2. Enter a **name**, a **description** if you want one, and pick a **color**.
   Use a different color for each ROI, because it is the only thing distinguishing
   them on screen.
3. Click **OK**.

:::{figure} ../_static/images/roi_create.png
:width: 400px
:align: center
:alt: The create-Region-of-Interest dialog
:::

## Adding selections

1. Check that the **ROI dropdown** in the toolbar shows the ROI you want to add
   to. This decides where a new selection lands.
2. Click the **selection tool** button and choose the shape.

   :::{figure} ../_static/images/roi_add_selection.png
   :width: 400px
   :align: center
   :alt: The selection-tool menu: rectangle, polygon and multi-pixel selections
   :::

3. Draw on the image.

:::{figure} ../_static/images/roi_tools_annotated.png
:width: 400px
:align: center
:alt: The Region of Interest toolbar buttons, annotated
:::

:::{figure} ../_static/tutorials/t3_rois_drawn.png
:width: 90%
:align: center
:alt: Three colored ROIs drawn over a scene, visible in every pane
:::

The **status bar** describes the interaction for whichever selection type is
active. Selections may be drawn in the main window or the zoom pane and appear
in every pane at once.

---

## Working with an ROI

Right-click **inside a selection** for the ROI context menu:

| Action | Result |
|---|---|
| **Edit ROI information...** | Rename, recolor, change the description |
| **Show ROI average spectrum** | Plots the mean spectrum of every pixel in the ROI. Collect it to keep it. |
| **Make ROI into mask** | Creates a new single-band dataset, 1 inside the ROI and 0 outside — usable directly in band math |
| **Export ROI...** | Writes the ROI geometry as GeoJSON, in longitude and latitude (see [Persistence](#persistence)) |
| **Export all spectra in ROI...** | Writes every pixel's spectrum to an ASCII file |
| **Edit selection *n* geometry** | Adjust one shape |
| **Delete selection *n* from ROI...** | Remove one shape |
| **Delete Region of Interest...** | Remove the whole region |

:::{figure} ../_static/images/rois.png
:width: 600px
:align: center
:alt: The ROI context menu
:::

Session-wide equivalents:

- **File ▸ Import regions of interest...** — read ROIs from a GeoJSON file onto
  the image in the active Main View tile (see [Persistence](#persistence))
- Image context menu ▸ **Export all ROIs...** — write every ROI at once, placed
  on the image you right-clicked. WISER does not record which image an ROI was
  drawn on, so an ROI drawn on a different image is written as if it had been
  drawn on this one; WISER asks before exporting. Export such an ROI with
  **Export ROI...** from the image it was drawn on.

:::{figure} ../_static/tutorials/t3_roi_spectra.png
:width: 60%
:align: center
:alt: Mean spectra of three ROIs plotted together
:::

```{note}
Exporting the per-pixel spectra of a large ROI produces a large file, and WISER
asks for confirmation above 200 pixels. Export the mean spectrum when you want a
signature; export per-pixel spectra when you need the *distribution*: to report
a standard deviation, or to check whether a class is bimodal and should be
split.
```

---

## Where ROIs are used

| Tool | How it uses an ROI |
|---|---|
| {doc}`Linear Unmixing <data-analysis-tools/linear-unmixing>` | An ROI's mean spectrum, collected, becomes an endmember |
| {doc}`SAM <data-analysis-tools/spectral-angle-mapper>` / {doc}`SFF <data-analysis-tools/spectral-feature-fitting>` | **Add Collected Spectrum** uses an ROI mean as a reference |
| {doc}`MTMF <data-analysis-tools/mtmf>` | **ROI Based** noise estimation uses an ROI as the background sample |
| {doc}`K-Means <data-analysis-tools/kmeans>` | Manual initialization can start from ROI mean spectra |
| {doc}`Band Math <band-math>` | **Make ROI into mask** gives you a 0/1 band to multiply by |
| {doc}`Interactive Scatter Plot <data-analysis-tools/interactive-scatter-plot>` | **Create ROI from Selection** turns a feature-space cluster into an ROI |

That last one runs the other way around: instead of drawing a region on the
image and asking what it is, you select a cluster in feature space and find out
where on the ground it lives.

---

## Persistence

ROIs, their selections and their average spectra are saved in a
{doc}`project <projects>`. If you exclude an ROI's source dataset from a project
save, its average spectrum is kept as a **snapshot**: it still plots, but WISER
can no longer recompute it from the image.

GeoJSON export is the route for taking ROIs to GIS software or to a colleague
not using WISER. WISER writes RFC 7946 GeoJSON: WGS84 longitude and latitude
in degrees, mapped through the geotransform and coordinate system of the dataset
in the view you right-clicked. Each pixel is exported as the square of its four
corners, a rectangle by its outer corners, and a polygon by its vertices. Each
ring starts at the selection's first corner or vertex and runs
counter-clockwise in longitude and latitude, as RFC 7946 asks. An
image that is not georeferenced has no longitude or latitude, so WISER refuses
the export and says why.

An image on another body, such as Mars, has no transformation to WGS84. WISER
warns that the file will not line up with Earth maps and asks before exporting.
If you go ahead, the file holds longitude and latitude in the image's own
geographic coordinate system, named by a `crs` member that GDAL and QGIS read.

Importing places the ROIs on the image in the active Main View tile (or the
tile you right-clicked for **Import ROIs...**): WISER converts each coordinate
from the file's coordinate system to that image's pixels. A file with no `crs`
member is WGS84 longitude and latitude. Vertices are rounded to the nearest
pixel corner, and a point selects the pixel it falls in, so a file WISER
exported comes back as the same selections on the same image. A pixel square
always comes back as a single-pixel selection, even if it was drawn as a
one-pixel rectangle. WISER refuses the import, and creates no ROI, when the
image is not georeferenced, when the file's coordinate system cannot be
transformed to the image's (for example a Mars file onto an Earth image), or
when none of the file's coordinates falls on the image. The last catches a
GeoJSON file written by an older WISER version, which holds pixel coordinates
rather than longitude and latitude. An ROI only partly on the image is
imported.

---

## See also

- {doc}`Tutorial 3 — Regions of Interest <../tutorials/03-regions-of-interest>`
- {doc}`Spectra and Spectral Libraries <spectra-and-libraries>`
- {doc}`Saving and Opening Projects <projects>`
