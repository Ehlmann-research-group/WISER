Install WISER
=============

Installing WISER takes three steps: pick the right file for your computer,
install it, and check that the version is the one you expected. Download from
the release marked **Latest** on the
`WISER Releases page <https://github.com/Ehlmann-research-group/WISER/releases>`_.
The installers are also listed at
`lasp.colorado.edu/ehlmann-lab/wiser/ <https://lasp.colorado.edu/ehlmann-lab/wiser/>`_.

Before you start
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Platform
     - Supported versions
   * - **macOS**
     - macOS 14 (Sonoma) or newer, on Apple Silicon or Intel
   * - **Windows**
     - Windows 10 or 11, 64-bit
   * - **Linux**
     - Ubuntu 20.04+, Debian 12+ or Fedora 39+, on x86_64 (amd64) or aarch64

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Component
     - Requirement
   * - **Memory**
     - 8 GB minimum; **16--32 GB recommended.** Band math and several analysis
       tools load their operands into memory, so a full flight line needs the
       larger figure
   * - **Storage**
     - ~1 GB for the installation; an SSD is strongly recommended, since WISER
       caches raster data to disk
   * - **GPU**
     - Not required

Step 1: Choose the file for your computer
-----------------------------------------

Which Mac do I have?
^^^^^^^^^^^^^^^^^^^^

Macs come with two kinds of processor, and each needs its own WISER file.

1. Click the Apple menu in the top-left corner of the screen and choose
   **About This Mac**.
2. Read the first line of the window that opens:

   - **Chip: Apple M1** (or M2, M3, M4 ...) --- you have an **Apple Silicon**
     Mac. Download the file ending in ``macos-arm64.dmg``.
   - **Processor:** followed by a name containing **Intel** --- you have an
     **Intel** Mac. Download the file ending in ``macos-x64.dmg``.

.. note:: Screenshot to add: the About This Mac window on an Apple Silicon Mac
   and on an Intel Mac, with the Chip / Processor line highlighted.

Which file to download
^^^^^^^^^^^^^^^^^^^^^^

Open the `Releases page <https://github.com/Ehlmann-research-group/WISER/releases>`_,
find the release marked **Latest**, and scroll to its **Assets** list. Each file
name states the platform and processor it is for, with ``<version>`` replaced by
the release number (for example ``3.1.0``):

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Your computer
     - File to download
   * - Mac with Apple Silicon (M1, M2, ...)
     - ``WISER-<version>-macos-arm64.dmg``
   * - Mac with an Intel processor
     - ``WISER-<version>-macos-x64.dmg``
   * - Windows 10 or 11
     - ``WISER-<version>-windows-x64-setup.exe``
   * - Linux, x86_64 / amd64
     - ``WISER-<version>-linux-<distro>-x64.tar.gz``
   * - Linux, aarch64 / arm64
     - ``WISER-<version>-linux-<distro>-arm64.tar.gz``

For Linux, ``<distro>`` is ``ubuntu2004``, ``debian12`` or ``fedora39``; pick
the one that matches your distribution. Run ``uname -m`` in a terminal to see
your processor: ``x86_64`` means ``x64``, ``aarch64`` means ``arm64``.

Do not download **Source code (zip)** or **Source code (tar.gz)**; those are
the source tree, not an installer.

.. note:: Screenshot to add: the Assets list of the latest release, with the
   macOS arm64, macOS x64 and Windows files marked and numbered to match the
   table above.

Step 2: Install and open WISER
------------------------------

macOS
^^^^^

1. Double-click the downloaded ``.dmg`` file. A Finder window opens showing the
   WISER application.
2. Drag **WISER** into your **Applications** folder (for example onto
   **Applications** in the Finder sidebar). Run WISER from Applications, not
   from the disk image window.
3. Eject the disk image (click the eject button next to it in the Finder
   sidebar). You can then delete the ``.dmg``.
4. Open **WISER** from your Applications folder, Launchpad or Spotlight.

WISER for macOS is signed and notarized by Apple. The first time you open it,
macOS warns that WISER was downloaded from the Internet and asks whether you
want to open it. Click **Open**. macOS asks this only once.

.. note:: Screenshot to add: the macOS first-launch prompt for WISER
   ("downloaded from the Internet"), with the Open button marked.

If macOS instead says it **cannot verify the developer** of WISER, or that
WISER **is damaged**, do not work around the warning. A correctly downloaded
release does not produce it. See :ref:`install-troubleshooting`.

Windows
^^^^^^^

1. Double-click ``WISER-<version>-windows-x64-setup.exe``.
2. If a blue **Windows protected your PC** window appears, click **More info**,
   check that the file name is the WISER installer you downloaded, and click
   **Run anyway**. If this window does not appear, carry on.
3. Accept the license agreement and choose where to install. The default
   installs WISER for your user account only and needs no administrator
   rights. Choosing a folder under **Program Files** asks for administrator
   permission.
4. When the installer finishes, open WISER from the Start menu: it is listed
   as **WISER-<version>**.

.. note:: Screenshot to add: the Windows SmartScreen window before and after
   clicking More info, with More info and Run anyway marked.

Linux
^^^^^

The Linux download is a ``.tar.gz`` archive containing a WISER AppImage, an
installer script, ``RUN.txt`` with these instructions, and ``SHA256SUMS``.

.. code-block:: bash

   mkdir wiser && tar -xzf WISER-<version>-linux-<distro>-x64.tar.gz -C wiser
   cd wiser

   # Install a desktop launcher for your user (no sudo needed)
   bash install_wiser_appimage.sh WISER-x86_64.AppImage

   # Or run it in place without installing
   chmod +x WISER-x86_64.AppImage
   ./WISER-x86_64.AppImage

On arm64 the AppImage is named ``WISER-aarch64.AppImage``.

Step 3: Check the version
-------------------------

Open the About dialog and check that the version is the release you
downloaded:

- **macOS:** **WISER** menu > **About WISER**
- **Windows and Linux:** **Help** > **About WISER**

The dialog shows ``Version:`` followed by the release number. Linux builds
before 3.1.0 have no About entry on the Help menu; for those, the version is in
the name of the file you downloaded.

.. note:: Screenshot to add: the About WISER dialog showing the release
   version.

If an earlier version of WISER is installed:

- Each version keeps its preferences and log in its own folder named for the
  version (``%LOCALAPPDATA%\WISER-<version>`` on Windows,
  ``~/Library/WISER-<version>`` on macOS, ``~/.wiser-<version>`` on Linux).
  The first time a new version starts, it copies the preferences of the newest
  earlier version you have run; a preference the new version no longer has is
  left behind, and a new one starts at its default. The 3.1b0 preview reports
  its version as 3.0b0 and shares the 3.0b0 folder.
- On Windows the new version installs alongside the earlier one, in its own
  ``WISER-<version>`` folder with its own Start menu entry. Uninstall the
  earlier one from **Settings** > **Apps** when you no longer need it.
- On macOS, dragging the new WISER into Applications replaces the earlier one.

Once a day WISER asks GitHub for the newest release. When one is newer than
yours, a **WISER <version> is available** link appears at the right of the
status bar; click it to open the release page. The request sends nothing but
your WISER version. To turn it off, clear **Check GitHub once a day for a newer
WISER release** in **Preferences**.

You are ready to start the :doc:`Tutorials <tutorials/index>`. Their data comes
from the WISER source repository, not the installer; the tutorials page says
how to get it.

.. _install-troubleshooting:

Troubleshooting
---------------

**I downloaded the wrong Mac file.**
   The ``macos-arm64`` file does not run on an Intel Mac; macOS reports that
   the application is not supported on this Mac. The ``macos-x64`` file does
   run on an Apple Silicon Mac through Rosetta 2 (macOS may first offer to
   install Rosetta), but more slowly. In either case, delete WISER from
   Applications, check your Mac with **About This Mac** (Step 1), and install
   the matching file.

**macOS says it cannot verify the developer, or that WISER is damaged.**
   The release builds are notarized, so this means the copy you have is not
   the file from the Releases page or was altered on the way. Do not bypass
   the warning. Delete WISER from Applications and the ``.dmg`` from your
   Downloads folder, download the file again from the
   `Releases page <https://github.com/Ehlmann-research-group/WISER/releases>`_,
   and install it again. If the warning persists, report it (see below) with
   the exact wording of the message.

**macOS says WISER needs a newer version of macOS.**
   WISER needs macOS 14 (Sonoma) or newer. Update macOS from **System
   Settings** > **General** > **Software Update**.

**Windows will not run the installer.**
   If the **Windows protected your PC** window has no **Run anyway** button
   after you click **More info**, your computer's administrator has blocked
   unrecognized apps; ask them for help.

**Something else went wrong.**
   Report it through the `WISER feedback form <https://forms.gle/eqkdnv9b2ogEUbPp6>`_
   (no GitHub account needed) or a
   `GitHub Issue <https://github.com/Ehlmann-research-group/WISER/issues/new/choose>`_.
   Include your operating system and version, your Mac's chip if you use a Mac,
   the exact file name you downloaded, and the text of any error message. See
   :doc:`Contributing <contributing>` for more on reporting problems.

Running from source
-------------------

Running from source is for developers, or for trying changes before they are
released.

.. code-block:: bash

   git clone https://github.com/Ehlmann-research-group/WISER.git
   cd WISER/etc
   make install-dev-env          # macOS/Linux
   # On a Mac, name the architecture: make install-dev-env ENV=arm  (or ENV=intel)

   conda activate wiser-dev
   cd ..
   make generated                # generates the Qt UI and resource modules
   cd src
   python -m wiser

Full instructions, including Windows and the lockfile workflow, are in
:doc:`Environment Setup <developer-content/environment-setup>`.

Getting release announcements
-----------------------------

Send an email to ``sympa@lists.lasp.colorado.edu`` with the subject line
**subscribe wiser-announcements** and an empty body.
