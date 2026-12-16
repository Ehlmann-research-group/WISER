# Spectra and Spectral Libraries

The Spectrum Plot shows the spectrum of any pixel you click. Collect several
spectra to compare them, and import a library to identify them.

Show the plot with the **Spectrum Plot** pane toggle on the main toolbar.

:::{figure} ../_static/tutorials/t2_collected.png
:width: 90%
:align: center
:alt: The spectrum plot with several collected AVIRIS spectra listed below it
:::

For a guided first pass see {doc}`Tutorial 2 <../tutorials/02-spectra>`.

---

## Getting a spectrum

Click any pixel in the main window or the zoom pane. A crosshair marks it and
its spectrum is plotted. Press the arrow keys to step the selection to the
neighbouring pixel and plot its spectrum (see
{doc}`Navigation Basics <../tutorials/navigation-basics>`).

- The **x-axis** is wavelength when the dataset supplies wavelengths, band
  number otherwise. Units follow the header, in any unit WISER recognizes (see
  "Unrecognized wavelength unit" in {doc}`Opening data files <opening-data-files>`).
- The **y-axis** is labeled with the quantity the data declares: a netCDF
  variable's `long_name` and `units` (EMIT reflectance reads "Surface
  Reflectance (unitless)"), an ENVI header's `z plot titles` y title and
  `data units`, or a GeoTIFF unit type shared by every band. When the displayed
  spectra declare different quantities, or some declare one and others none,
  the label is "Data value (mixed units)"; when none declares one it is
  "Value". WISER never guesses a quantity the file does not declare.
- A **single-band** dataset, such as an NDVI band-math result, gives a
  one-value spectrum. It is drawn as a large marker in the selected-point
  symbol, with its value written beside it to 4 significant figures, and the
  x-axis is centered on it.
- A pixel whose values are all NaN or masked has nothing to draw; the plot
  shows **No data at this pixel** instead (followed by the spectra's names when
  only some of the displayed spectra have no data).
- **Bad bands** flagged in the header are left out of the line, which is why a
  spectrum from an airborne cube has gaps at the atmospheric water-vapor
  regions.
- Pixels equal to the dataset's **data-ignore value** are left out as gaps
  too. Integer datasets behave the same way: no-data and bad bands are gaps,
  never 0, and a real value of 0 stays 0.
- The **status bar** reports the pixel coordinate and, for georeferenced data,
  the ground position.
- Clicking on the plot itself shows the `(x, y)` value at that point;
  right-click to hide it.

### Active versus collected

The spectrum you just clicked is the **active** spectrum, replaced the moment
you click elsewhere. Press **Collect spectrum** to keep it. Collected spectra
are listed under **Spectra and Spectral Libraries** below the plot, stay drawn
together, and are saved in a {doc}`project <projects>`.

From the list you can untick a spectrum to hide it, **Edit...** to rename it or
change its color, or **Save to file...** to write it out. Rename and recolor
spectra as you collect them: WISER gives each one a random color, which says
nothing about what it is.

### Which dataset the plot reads

:::{figure} ../_static/images/plot_clicked_dataset.png
:width: 55%
:align: center
:alt: The spectrum plot's dataset selector
:::

The control at the plot's top left chooses which dataset spectra are pulled
from. Left alone, the plot follows whichever image you click. Pinned to one
dataset, a click anywhere, including on a different linked image in grid view,
gives you that dataset's spectrum at the corresponding pixel (the same ground
location when both images are georeferenced).

---

## Averaging

A single pixel's spectrum carries the sensor's full noise. In the
configuration dialog (the **gear** icon), **Default area-average size**
averages an *n* × *n* box around each click, with a choice of **mean** or
**median**.

- **Mean** suppresses random noise.
- **Median** is better when a few pixels in the box are outliers, such as a bad
  detector element, a specular highlight, a mixed edge pixel.

This changes the spectrum you extract, not the cube. For a stable class
signature use a
{doc}`Region of Interest <regions-of-interest>` instead: it averages over an
area you chose deliberately rather than a square box.

---

## Zooming the plot

Three buttons on the plot toolbar zoom the plot without changing the spectra,
the active spectrum or the selected point:

| Button | Does |
|---|---|
| **Zoom to box** (magnifying glass with +) | While it is on, drag a box on the plot to zoom into it. A drag that is nearly flat zooms the x-axis only, and the y-axis keeps fitting the data (or keeps the range you entered in **Configure plot...**); a nearly vertical drag does the same for the y-axis. A plain click still selects a point. Click the button again to turn it off |
| **Zoom back** (magnifying glass with −) | Step back to the view before the last box zoom |
| **Reset zoom** | Return to the axis ranges set in **Configure plot...**: the full extent of the plotted spectra, unless you entered a range there |

:::{figure} ../_static/images/spectrum_plot_zoom.png
:width: 80%
:align: center
:alt: The spectrum plot of a Cuprite pixel zoomed to 2080–2280 nm, with Zoom to box switched on in the toolbar and the selected point on the 2210 nm absorption
:::

When the plot is zoomed, its right-click menu also offers **Zoom back** and
**Reset zoom**. With **Zoom to box** off, dragging on the plot moves the
selected point along the spectrum, as before.

The zoom stays while you click other pixels or collect spectra, so you can step
through pixels with one absorption feature filling the plot. It is discarded
when the x-axis changes between wavelengths and band numbers or changes units.

The box zoom is a view on top of the axis ranges in **Configure plot...**:

- **Reset zoom** returns to those ranges: the full extent of the data, or the
  range you entered under **Manually specify X axis range** (or the Y axis
  one).
- The dialog shows those ranges, not the zoomed one.
- Pressing **OK** after changing a range setting discards the zoom history and
  shows the range you entered. Pressing **OK** after changing only other
  settings (fonts, legend, tick marks) keeps the zoom.

---

## Configuring the plot

The **gear** icon opens the configuration dialog. The plot's right-click menu
offers the same thing as **Configure plot...**:

| Section | Settings |
|---|---|
| **Plot** | **Font:** family; **Font Sizes** for the title, legend, axis labels, selected point and tick labels; **Plot Title:**; **Legend:** placement |
| **Selected Point** | **Draw with symbol:** and **Draw crosshair through selected point** |
| **X Axis** | **Manually specify X axis range** (**Minimum value:**, **Maximum value:**); **X Axis Units:**; **Manually configure X axis tick marks** (**Major tick marks every**, **Minor tick marks every**); **X Axis Label:** |
| **Y Axis** | The same range, tick-mark and label settings as the X axis. A **Y Axis Label:** you enter replaces the automatic label (the data's declared quantity); clearing the field returns to the automatic label |
| **New Spectra** | **Default area-average size** (X and Y) and **Default average mode:** (mean or median) |

:::{figure} ../_static/images/plot_config.png
:width: 55%
:align: center
:alt: The spectrum plot configuration dialog
:::

The **x-axis range** brackets one absorption feature: a 400–2500 nm plot hides
a 40 nm-wide band that a 2100–2300 nm plot makes obvious. For a quick look,
**Zoom to box** (above) does the same with a drag; enter the range here when
you want a fixed, exact range, for example for a figure.

To save a figure, right-click the plot and choose **Export plot to image...**:
EPS, PDF, PNG or SVG at 72, 100 or 300 dpi. The image is the plot as shown, so
it names the spectra only if the plot has a legend. The legend defaults to **No
legend**; choose a **Legend:** position under **Configure plot...** before you
export. The export dialog says so when the plot has no legend.

---

## Importing spectra

The **Load or import spectra** button in the plot toolbar offers:

- **Load spectral library...** — an ENVI spectral library, `.sli` with its
  `.hdr`
- **Import ASCII spectral data...** — a text file; WISER opens a dialog to pick
  the column delimiter and identify which column holds wavelength and which the
  values

:::{figure} ../_static/images/spectra_import.png
:width: 55%
:align: center
:alt: The import-spectra dialog for ASCII files
:::

The same operation is on the **File** menu as **Import spectra from text
file...**.

### Text file layout

WISER reads the table of numbers at the end of the file: each row holds a
wavelength and one or more values, separated by a delimiter. Lines above the
table, such as the instrument metadata that ASD ViewSpecPro writes with **Print
Header Information**, are skipped. With **File has header row** checked, the
line directly above the first row of numbers holds the column names, or the
first line of the file when the table starts there; the names become the
spectrum names. Blank lines at the end of the file are ignored.

WISER reads the file the same way on every computer: as UTF-8 (with or without a
byte-order mark), or, if the file is not valid UTF-8, as Windows-1252, the
encoding most Windows programs write. Windows (CRLF) and Unix (LF) line endings
both work. Other encodings, such as the UTF-16 "Unicode Text" that Excel can
save, are not read; save the file as UTF-8 or plain text instead.

When the dialog opens, WISER detects the delimiter (**Tab**, **Comma**, or
**Whitespace (runs of spaces or tabs)**) and whether a header row is present,
and selects them under **Column delimiter:** and **File has header row**. Change
either if the guess is wrong; the **Results** pane updates. Changing the
delimiter guesses the header row and the wavelength columns again.

A wavelength column needs a unit. WISER reads it from a header such as
`Wavelength (nm)`, the form WISER's own exports write; otherwise choose it under
**Wavelength units:**. Until a unit is known, the **Results** pane reports "The
wavelength units are not known" and **OK** is disabled, so the wavelengths are
never silently dropped. When the file parses, the **Results** pane lists each
spectrum with its band count and the wavelength range it read, for example
"2151 bands, 350-2500 nm"; check the range before clicking **OK**. **OK** is
enabled only while the current settings parse the file.

An ASD ViewSpecPro ASCII export, written with column titles and organized in
columns, has one **Wavelength** column and then one column per spectrum. Select
**First column specifies wavelength values** if it is not already selected
(for a file with one spectrum, **Odd columns specify wavelength values** reads
the same), and choose **Nanometers** under **Wavelength units:**, because the
ASD header says `Wavelength` without a unit. Binary `.asd`
files are not read; export them to text in ViewSpecPro first.

If the file cannot be read, the **Results** pane names the line that broke the
table and what was expected there, for example a line of text between two rows
of numbers, or a delimiter that does not split the rows into numbers.

Imported libraries are **listed but not drawn**, because several hundred spectra
at once would be unreadable. Right-click a spectrum name and choose **Show
spectrum** to draw that one. Right-click the library name and choose **Show all
spectra** or **Hide all spectra** to draw or hide all of it.

### Libraries that ship with WISER

- A **USGS mineral spectral library** is preloaded in the
  {doc}`SAM <data-analysis-tools/spectral-angle-mapper>` and
  {doc}`SFF <data-analysis-tools/spectral-feature-fitting>` tools.
- `src/test_utils/test_spectra/usgs_resampHeadwallSWIR.hdr` in the source tree
  holds 481 USGS mineral spectra resampled to a 285-band Headwall SWIR sensor.

### Where to get more

- [USGS Spectral Library Version 7](https://dx.doi.org/10.5066/F7RR1WDJ) — the
  standard mineral reference, with versions convolved to AVIRIS-Classic, HyMap,
  Hyperion, CRISM, M3, VIMS, ASTER, Landsat 8 OLI, Sentinel-2 MSI and
  WorldView-3
- [ECOSTRESS Spectral Library](https://speclib.jpl.nasa.gov/) — minerals,
  rocks, soils, vegetation, water, snow and man-made materials

```{tip}
Prefer a library **convolved to your sensor** where one exists. The detection
tools interpolate references onto the target's wavelength grid anyway, but
starting from the right sampling is better.
```

---

## Continuum removal

Right-click a spectrum's name in the list below the plot for:

- **Continuum Removal: Single Spectrum** — that spectrum
- **Continuum Removal: Collected Spectra** — everything collected

WISER fits the upper convex hull of the spectrum and divides by it. For each
spectrum it processes, WISER adds two collected spectra:
`<name> Continuum Removed` and the hull, `Convex Hull <name>`. Overall
brightness and slope are removed; the position, depth and shape of every
absorption band remain.

That is what makes a sunlit and a shadowed pixel of the same material
comparable, and what makes two spectra from different instruments comparable at
all. It is also the first step
{doc}`Spectral Feature Fitting <data-analysis-tools/spectral-feature-fitting>`
performs internally. Full detail:
{doc}`Continuum Removal <data-analysis-tools/continuum-removal>`.

The same operation runs on a whole cube: right-click the image and choose
**Continuum Removal: Image**.

---

## Exporting spectra

- **Right-click a spectrum ▸ Save to file...** — one spectrum as text
- **Right-click the Collected Spectra group ▸ Save to file...** — every
  collected spectrum, as tab-delimited wavelength/value column pairs. Where
  spectra have different numbers of bands, the rows past the end of a shorter
  spectrum are left blank, and **Import ASCII spectral data...** with
  **Odd columns specify wavelength values** reads the file back unchanged
- **ROI context menu ▸ Export all spectra in ROI...** — every pixel's spectrum
  in a region. See {doc}`Regions of Interest <regions-of-interest>`.
- **Save Project** — collected spectra, the active spectrum and imported
  libraries all travel in a `.wiserproj`

---

## See also

- {doc}`Tutorial 2 — Reading Spectra <../tutorials/02-spectra>`
- {doc}`Spectrum Plot internals <../developer-content/spectrum-plot>`
