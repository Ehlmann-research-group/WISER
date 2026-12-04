# Display and Contrast Stretch

This page covers everything that decides **what you see**: which bands are
drawn, and how their values are mapped to color. None of it changes the
underlying data: spectra, band math and every analysis tool read the raw
values, never the stretched display values.

---

## Choosing bands

The **band chooser** button, on the main toolbar and above each panel in grid
view, controls which bands are displayed.

:::{figure} ../_static/tutorials/t1_band_chooser.png
:width: 45%
:align: center
:alt: The band chooser dialog set to RGB with three bands selected
:::

**RGB** draws three bands as red, green and blue. **Grayscale** draws one band,
optionally through a **colormap**.

Two shortcuts fill the bands in for you:

- **Choose Default Bands** — the combination named in the data file's own
  header. Disabled when the file names none.
- **Choose Visible-Light Bands** — the bands nearest the red, green and blue
  wavelengths configured in WISER's preferences. Disabled when the dataset has
  no wavelength information, or none in the visible range.

**Apply to every pane showing this dataset**, when ticked, changes the
dataset's shared display: the Context pane, the Zoom pane and every panel of the
main window that has not been given its own bands. Untick it to change only the
panel you opened the band chooser from; that panel keeps its own bands until you
choose bands for it again with the box ticked, which returns it to the shared
display. The box opens ticked unless the panel already has its own bands.

To compare band combinations side by side, split the main window, show the same
dataset in two panels, and choose bands for one of them with the box unticked.
The Context and Zoom panes always show the shared display.

```{note}
A panel's own bands and stretch last for the session only: a saved project
keeps the shared display, and every panel starts from it when the project is
opened again (see [Projects](projects.md)).
```

### Colormaps

In grayscale mode a **colormap** maps the single band's values to color. Any
Matplotlib colormap is available, with a preview.

:::{figure} ../_static/images/colormap.png
:width: 45%
:align: center
:alt: Colormap selection in the band chooser
:::

Choose one that suits the quantity:

| Data | Colormap family | Examples |
|---|---|---|
| A quantity with a meaningful zero or midpoint (an index, a difference) | **Diverging** | `RdYlGn`, `RdBu`, `coolwarm` |
| A quantity that only increases (band depth, abundance, radiance) | **Sequential** | `viridis`, `magma`, `Blues` |
| Class labels (K-means output, a classification) | **Categorical** | `tab10`, `tab20`, `Set1` |

:::{figure} ../_static/tutorials/t4_ndvi.png
:width: 85%
:align: center
:alt: An NDVI image displayed with the diverging RdYlGn colormap
:::

```{warning}
A rainbow colormap such as `jet` on continuous data invents visual boundaries
where the data has none, and is unreadable to a large fraction of people with
color-vision deficiency. Use a perceptually uniform sequential map such as
`viridis` instead.
```

---

## Grid view and linking

:::{figure} ../_static/images/grid_options.png
:width: 40%
:align: center
:alt: The grid-view dimension dialog
:::

The **grid** button splits the main window into a grid of any dimensions, so
you can view several datasets at once, such as a result next to its input.

:::{figure} ../_static/tutorials/t4_ndvi_vs_rgb.png
:width: 90%
:align: center
:alt: A true-color image and an NDVI result side by side in a 1x2 grid
:::

In grid view the dataset chooser, band chooser and contrast-stretch controls
move from the main toolbar to a strip **above each panel**.

The **link** button ties the panels together: pan or zoom one and the others
follow. Every pair of displayed datasets must be linkable. Two georeferenced
datasets (each with a geotransform and a spatial reference system) are linked
by ground location, so they must overlap on the ground. Otherwise two datasets
are linked pixel for pixel, which requires the **same width and height**.

Each panel has its own zoom. The toolbar zoom controls act on the active
panel, outlined in the highlight colour: the last one clicked or zoomed with
Ctrl+scroll. Unlinked panels zoom independently. Linked panels follow the
active one: pixel-linked panels share its zoom, and georeferenced panels show
the same area of ground, so a dataset with larger pixels is drawn at a higher
zoom percentage.

The spectrum plot has its own control, at its top left, for choosing which
dataset it reads from. Pin it to one dataset and clicking any linked panel
gives you that dataset's spectrum at the corresponding pixel (the same ground
location when both are georeferenced). The pixel marked and read in a linked
dataset is the one containing the centre of the pixel you clicked. This is how
you compare an original cube against a smoothed or transformed version at the
same location.

---

## Contrast stretch

Band values are rarely spread evenly across their range, so mapping them
directly to 0–255 usually produces a flat, dark image. The contrast stretch
decides the mapping.

:::{figure} ../_static/tutorials/t1_stretch_default.png
:width: 55%
:align: center
:alt: The stretch builder showing one histogram per color channel
:::

You get one histogram per displayed channel, with the current endpoints marked.
Changes apply to the image immediately. **OK** keeps the result; **Cancel**
discards it.

On a large image, applying a stretch can take a few seconds; a progress dialog
appears when it does. Its **Cancel** puts back the previous stretch in every
view and in the stretch builder. Opening a large dataset shows the same kind of
progress dialog, without a Cancel button.

A stretch is kept per dataset and band. The stretch builder has the same
**Apply to every pane showing this dataset** box as the band chooser: ticked,
the stretch applies to every pane and panel showing that dataset with those
bands, except main-window panels given their own stretch; unticked, it applies
only to the panel you opened the stretch builder from. The box opens ticked
unless that panel already has its own stretch for a band it shows. **Cancel**
puts back both the shared stretch and the panel's own stretch as they were when
you opened the stretch builder.

### Stretch types

**Full Linear Stretch** — maps each band's own minimum and maximum to 0 and
255. Usually too flat to be useful, because a single bright outlier compresses
everything else. The minimum and maximum are those of the band's finite values;
NaN and infinite pixels do not count.

**Linear Stretch** — maps a range `[low, high]` you choose to 0–255, clipping
outside it. Set the endpoints with the sliders or by typing values into
**Stretch Low** and **Stretch High**; a typed value applies when you press
Enter, press Tab or click elsewhere. Values are shown to six decimal places, and
typing the value shown for the minimum or maximum selects that bound exactly.
The **2.5% linear** and **5% linear** buttons choose the endpoints for you,
excluding that percentage of extreme values split evenly between the tails.
**A 2.5% linear stretch is the right default for almost any scene.**

**Equalize Stretch** — histogram equalization. Redistributes values so the
output is uniformly dense across the display range, maximizing apparent detail
everywhere but destroying any linear relationship between brightness and value.
Good for inspection, wrong for a figure whose grayscale readers will interpret.

**Decorrelation Stretch** — available only in **RGB** mode, since it is a
cross-band transform. It computes the covariance of the three display bands,
eigendecomposes it, stretches along the principal axes, and rotates back.

```{admonition} When to reach for the decorrelation stretch
:class: note
Adjacent bands of a hyperspectral cube are highly correlated, so an RGB
composite of three nearby bands comes out nearly gray no matter how you stretch
the channels individually. The information is in the small differences between
them, and a per-channel stretch cannot expose it. A decorrelation stretch
exaggerates exactly those differences and turns a gray image into a strongly
colored one where color tracks spectral **shape**.

It is standard practice for thermal-infrared imagery and for SWIR composites over
altered terrain. Treat the colors as qualitative: they are a rotated, rescaled
coordinate system, not radiance.
```

In RGB mode all three channels use the **same stretch type**: you cannot mix a
linear red channel with an equalized green one. The *parameters* of each
channel are independent.

A band with no range to stretch, because every pixel holds the same value or
no pixel holds a finite value, is left unstretched under a linear or equalize
stretch and displays as it does with no stretch, at the bottom of its channel. Its
**Stretch Low**, **Stretch High**, **Minimum** and **Maximum** controls and its
**Apply** and **Reset** buttons are disabled, and the other channels stretch as
usual.

```{admonition} A known rough edge
:class: warning
Applying a stretch and then changing the same view between **Grayscale** and
**RGB** leaves the dialog's channel state out of step with the view's band
count, and reopening it raises an error. Set your bands before stretching, or
reopen the dataset, until that is fixed.
```

### Conditioners

A conditioner is applied to the normalized data **before** the stretch:

- **None** — identity
- **Square root** — `sqrt(x)` for `x` in [0, 1]; brightens the dark end
- **Logarithmic** — `log₂(x + 1)`; brightens the dark end more strongly

Use one when values are concentrated at the low end and you want detail in the
shadows without blowing out the highlights.

### Minimum and maximum limits

The **Minimum** and **Maximum** boxes for each channel restrict which values
are considered at all. **Apply** uses the typed limits and **Reset** returns to
the band's own minimum and maximum. A limit that is not a number, or a Minimum
that is not below the Maximum, is reported and the limits stay as they were.

```{important}
Values outside the min/max limits are **filtered out**, not clamped. They are
excluded from the histogram, which means excluded from the calculation of an N%
linear stretch and of an equalization. This is what the control is for: set a
maximum below your cloud tops and the stretch is computed on the ground rather
than on the clouds.
```

Use it when a dataset has no data ignore value, or when a computed result has a
huge theoretical range but a narrow interesting one. An example is an NDVI over
a full-size flight line, where the scene edges drag the minimum far below the
real range and flatten the whole scene to one color.

**Link sliders across all channels** and **Apply minimum/maximum values across
all channels** make the same change to every channel at once.

---

## How display values are computed

For each displayed channel, in order:

1. Band data is normalized to floating point in [0.0, 1.0], as 32-bit float
   unless the input is 64-bit. Min/max limits are **not** applied here; they
   only affect the histograms used to configure the stretch.
2. The **conditioner** is applied: normalized in, normalized out.
3. The **stretch** is applied: normalized in, normalized out.
4. The result is multiplied by 255 and cast to an 8-bit unsigned integer.

Values flagged by the dataset's **data ignore value** become NaN before any of
this, and every stretch calculation ignores NaN throughout.

---

## See also

- {doc}`Tutorial 1 — Your First Scene <../tutorials/01-first-look>`
- {doc}`Stretch Builder internals <../developer-content/stretch-builder>`
- {doc}`Rendering Pipeline <../developer-content/rendering-pipeline>`
