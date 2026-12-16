# Known Issues

This page is written against **WISER 3.1.0**. The first half lists the problems
you can still run into in that release, each with a way around it. The second
half covers which data sizes work well, how long things take, where the install
instructions are, and where to report problems.

To check which version you are running, open **WISER ▸ About WISER** on macOS,
or **Help ▸ About WISER** on Windows and Linux.

---

## Known issues

### Display and navigation

**Per-panel bands and stretches are not saved in projects.**
: A main-window panel given its own bands or stretch (the **Apply to every pane
  showing this dataset** box unticked) returns to the dataset's shared display
  when the project is reopened. Note the band numbers and stretch you used, and
  set them again on the panel after opening the project.

**With linked views, Ctrl+scroll over an empty panel zooms off-centre.**
: The active panel zooms, but the point under the pointer moves. Ctrl+scroll
  (Cmd+scroll on macOS) over a panel that shows an image instead.

**On macOS, the interactive scatter plot may not redraw after Create Plot.**
: Reported on an older release and not yet checked on 3.1.0 (#515). If the plot
  area stays blank after you click **Create Plot**, resize the scatter-plot
  window slightly and it redraws.

**Quitting WISER waits for running tasks to finish.**
: If you quit while a task such as spectral feature fitting is running, the
  window stops responding until that task finishes (#918). Wait for running
  tasks to finish before quitting. If WISER still does not close, force it to
  quit: **Force Quit** from the Apple menu on macOS, or **End task** in Task
  Manager on Windows. Unsaved work is lost.

### Opening data

**Full EMIT granules are slow to display.**
: Opening a full EMIT L2A granule (about 1.8 GB), and each change of displayed
  bands, takes about 7–8 seconds; stretch changes are near-immediate. Download
  a spatial subset from AppEEARS instead, which opens in well under a second
  (see [Recommended data sizes](#recommended-data-sizes)).

**PDS4 labels give no wavelengths.**
: A PDS4 product opened through its `.xml` label plots spectra against band
  number. For CRISM, open the `.img` beside the label instead; its ENVI header
  lists the wavelengths, and WISER tells you when such a header is there.

### Band math

**An expression with an image takes a few seconds to start.**
: WISER runs an expression that uses an image or image band in a separate
  process, which has to start before the calculation begins. Expect about 5
  seconds, and up to about 30 seconds the first time after launching WISER,
  even on a small image. The status bar says when the expression is running,
  and the **Activity Monitor** shows its progress. An expression that uses only
  spectra and numbers does not wait and finishes as soon as you click **OK**.

**A running band math expression cannot be cancelled.**
: The cancel button for band math in the **Activity Monitor** is disabled, so
  an expression that uses an image runs until it finishes or fails.

**Functions cannot be used on very large cubes.**
: WISER refuses an expression that calls a function, such as `sin(d)`, when the
  cube is too large to evaluate in one piece, and says so before anything runs
  (#913). Run the expression on a spatial or band subset small enough to fit in
  memory.

### Regions of interest

**Export all ROIs... places every ROI using the right-clicked image.**
: WISER does not record which image an ROI was drawn on, so an ROI drawn on a
  different image is written at wrong coordinates (#912). WISER asks before
  exporting and names the image it uses. Export each ROI with **Export ROI...**
  from the image it was drawn on.

**GeoJSON files exported by earlier WISER versions no longer import.**
: They hold pixel coordinates, not longitude and latitude, and WISER refuses
  them with a message saying why. Redraw the ROIs, or keep them in a project file
  instead of exporting them.

**Polygon ROI statistics differ slightly from earlier versions.**
: Polygon ROIs now include the pixels along the edge from the last vertex back
  to the first, which earlier versions left out, so pixel counts, statistics and
  mean spectra change slightly. This is a fix, not a fault: regenerate any
  results built on polygon ROIs with 3.1.0.

---

## Data, installation and support

### Recommended data sizes

Work with spatial subsets, not full scenes, where you can.

| Data | Size | Open and first display | Changing bands | Contrast stretch |
|---|---|---|---|---|
| EMIT L2A reflectance subset from AppEEARS | about 30 MB | under 0.2 s | immediate | immediate |
| Full EMIT L2A reflectance granule | about 1.8 GB | about 7–8 s | about 7–8 s | under 1 s |
| Tutorial fixtures (`src/test_utils/test_datasets/`) | under 1 MB each | immediate | immediate | immediate |

The full-granule figures were measured on a recent laptop with a full-size
synthetic granule (1280 × 1242 pixels, 285 bands) that uses the same chunking
and compression as a real EMIT L2A file: 7.6 s to open and display, 7.4 s to
change the RGB bands in all three panes, 0.5 s to open the Stretch Builder and
0.7 s to apply a 2.5% linear stretch. A real LP DAAC granule has not yet been
timed on a typical laptop.

WISER keeps up to 128 MB of decoded bands per open netCDF dataset, so having
several full granules open at once adds to memory use. The install page asks
for 8 GB of memory at minimum and recommends 16–32 GB; band math and several
analysis tools load their inputs into memory, so a full scene on an 8 GB laptop
is where slowdowns are most likely.

Tools that run in the background (band math on images, PCA, MNF, K-means,
filters) show their progress in the **Activity Monitor**, opened from the button
at the right of the status bar. All of them except band math can be cancelled
there (see [Band math](#band-math)). How long each takes
on a full granule on a typical laptop has not been measured.

### Tutorial data

The {doc}`tutorials <index>` use small datasets that ship with the WISER source,
not with the installers. If you installed WISER from a release, you need to
download the repository once (**Code ▸ Download ZIP** on the GitHub page, or
`git clone`), as the tutorials index describes.

### Installing

{doc}`Install WISER <../installation>` covers choosing the right file (Apple
Silicon or Intel Mac, Windows, Linux), the first launch on each platform,
checking the version, and the common failures. The most common ones:

- **macOS 14 (Sonoma) or newer is required.** Older Macs need a macOS update
  first.
- **Apple Silicon or Intel.** The `macos-arm64` file does not run on an Intel
  Mac. The `macos-x64` file runs on Apple Silicon, but more slowly.
- **Windows.** Windows 10 or 11, 64-bit. The 3.1.0 installer is code-signed,
  but Windows may still show the blue **Windows protected your PC** window
  until the certificate builds a reputation; click **More info**, then
  **Run anyway**, as {doc}`Install WISER <../installation>` describes. If there
  is no **Run anyway** button, the computer's administrator has blocked
  unrecognized apps.

### What a saved project keeps

A project (**File ▸ Save Project As...**) saves the open datasets, regions of
interest, collected spectra, contrast stretches, saved band-math expressions,
analysis runs (PCA, MNF, K-means, linear unmixing), imported spectral
libraries and custom coordinate systems. By default it points at the data files
rather than copying them, so a project moved to another computer needs the data
moved with it, or saving as self-contained. Bands and stretches given to a
single main-window panel are not saved. See
{doc}`Projects <../user-content/projects>` for the details.

### Reporting problems

Report problems through the
[WISER feedback form](https://forms.gle/eqkdnv9b2ogEUbPp6), which needs no
GitHub account, or through
[GitHub Issues](https://github.com/Ehlmann-research-group/WISER/issues/new/choose).
A useful report names the operating system and version, the WISER version from
the About dialog, the dataset used, the steps taken and the exact text of any
error message. See {doc}`Contributing <../contributing>` for more.
