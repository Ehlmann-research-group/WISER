# Code-signing WISER on Windows

Code-signing is a widely-accepted technique for verifying that distributable
binaries come from a known source and have not been tampered with since they
were built. On Windows, an unsigned installer triggers a Microsoft Defender
SmartScreen warning ("Windows protected your PC"), and many browsers and
anti-virus tools will flag the download. Code-signing the WISER installer and
uninstaller removes these warnings and lets users trust that the application
came from us.

This document describes how WISER is code-signed on Windows, what tools you
need installed, and how the installer script itself works.

Release installers are signed in GitHub Actions with
[Azure Artifact Signing](#signing-in-ci) and need nothing installed locally. The
local tools and USB token described next are the fallback for when the workflow
cannot run.

Unlike macOS, Windows code-signing does not require a separate notarization
step: the signature is embedded directly into the `.exe`.

## Tools You Need

To build and code-sign the WISER installer on your own Windows machine you need
two pieces of software installed locally — **NSIS** and the **Windows SDK** —
plus the physical code-signing key. The CI workflow installs its own.

### NSIS

The [Nullsoft Scriptable Install System (NSIS)](https://nsis.sourceforge.io/Main_Page)
compiles `install-win/win-install.nsi` into the WISER installer. Download the
installer from the [NSIS download page](https://nsis.sourceforge.io/Download)
and run it; the default options are fine. After installation, `makensis.exe` is
typically located at `C:\Program Files (x86)\NSIS\makensis.exe`, which is the
path the WISER `Makefile` expects (see the `NSIS` variable near the top of the
`Makefile`).

### Windows SDK (signtool)

The actual signing is performed by `signtool.exe`, which ships with the
[Windows 10/11 SDK](https://developer.microsoft.com/en-us/windows/downloads/windows-10-sdk/).
Download and run the SDK installer. You only need the **"Windows SDK Signing
Tools for Desktop Apps"** component, though installing the full SDK is fine.

After installation, `signtool.exe` lives under a versioned path such as:

```
C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe
```

The version number in that path (`10.0.26100.0` above) depends on which SDK
version you installed, so it will likely differ on your machine. See
[Configuring the Signtool Path](#configuring-signtool) below for how to find
your exact path and point the install script at it.

### Code-signing certificate (USB token)

Signing locally uses a certificate stored on a physical USB hardware token
(for example a YubiKey or a SafeNet/eToken device). To sign, you must:

1. Plug the USB token into your machine.
2. Install the token vendor's driver/middleware (e.g. SafeNet Authentication
   Client) so Windows can talk to it. Once installed, the token's certificate
   is automatically registered in the Windows Certificate Store.
3. Know the certificate's **SHA-1 thumbprint** (see
   [Finding Your Certificate Thumbprint](#finding-thumbprint)), which is how
   the install script selects the right certificate.

Because the script identifies the certificate by thumbprint and resolves it
from the Windows Certificate Store at signing time, the only machine-specific
secret you need is the thumbprint — there is nothing else to copy off of the
original build machine.

(signing-in-ci)=
## Signing in CI (Azure Artifact Signing)

The `Build and Smoke Test WISER` action builds an unsigned `dist/WISER` tree. The
**Sign Windows release assets** workflow (`.github/workflows/sign-windows.yml`)
takes that build's run ID, signs `WISER.exe`, compiles the installer with NSIS
(which signs the uninstaller and the installer), checks all three signatures,
and attaches the installer to the release when given a tag. See
[CI/CD and Releases](ci-cd-and-releases.md) for where it fits in a release.

The certificate comes from Azure Artifact Signing, under LASP's Azure
subscription:

| Setting | Value |
|---|---|
| Signing account | `LASPArtifactSigning` |
| Certificate profile | `WISER-Public` |
| Endpoint | `https://eus.codesigning.azure.net/` |
| Publisher (certificate subject) | The Regents of the University of Colorado |

Three things differ from a certificate on a USB token:

*   **The key never leaves Microsoft.** The workflow signs in to Azure with
    GitHub's OIDC token. Azure trusts only tokens issued to this repository's
    `release` environment, so a run waits for a maintainer to approve the
    deployment, and no signing secret is stored in GitHub. The IDs in the
    workflow file identify the Azure resources; they are not credentials.
*   **The certificate is reissued every day** and is valid for three days. It is
    selected by account and profile name, never by thumbprint, and every
    signature must carry a timestamp from `http://timestamp.acs.microsoft.com`,
    or it stops verifying when that day's certificate expires.
*   **The certificate chains to Microsoft Identity Verification Root CA 2020.**
    Windows fetches that root through automatic root updates, so a machine with
    root updates disabled may need it installed by its administrator.

Azure access (the signer role, the GitHub identity, billing) is managed by
LASP IT.

### When the Azure sign-in fails

The workflow signs in as the **WISER Git Hub** app registration (client ID
`06b9ec93-25f6-4081-8087-adf790bf04fd`). Azure accepts the GitHub token only
when it matches the app's federated credential, which must read exactly:

| Field | Value |
|---|---|
| Issuer | `https://token.actions.githubusercontent.com` |
| Subject | `repo:Ehlmann-research-group/WISER:environment:release` |
| Audience | `api://AzureADTokenExchange` |

If the **Sign in to Azure** step fails with `AADSTS700213` (no matching
federated identity record), compare the subject quoted in the error with the
credential's subject. The portal's *GitHub Actions* scenario builds the subject
from the organization and repository IDs
(`repo:Ehlmann-research-group@71520690/WISER@313465544:environment:release`),
but GitHub sends that form only when the organization opts in to ID-based
subject claims; by default it sends the name-based form above. Edit the
credential's subject to the name-based form, or add a credential with the
*Other issuer* scenario and type the three values in.

## Building and Signing Locally

When the workflow cannot run, sign on a Windows machine with the USB token by
running `make sign-windows LINK=<link-to-windows-artifact>`. We get the link to
the Windows artifact by right-clicking on `wiser-Windows-X64` and selecting
_Copy Link Address_. Once the installer is signed, we upload it.

You can also build and sign in a single Make target. Because building is so
machine-dependent, however, we prefer to build on the runners using the steps
above. If you still want to build and sign locally, activate the `wiser-prod`
conda environment, change to the root directory of WISER, and run:

```
make dist-win
```

This first runs the `build-win` target (which freezes WISER with PyInstaller
into `dist/WISER`) and then invokes NSIS. The build-and-sign line in the
`Makefile` is:

```
$(NSIS) /NOCD /DWISER_VERSION="$(APP_VERSION)" /DSHA1_THUMBPRINT=$(SHA1_THUMBPRINT) install-win\win-install.nsi
```

Here is what each part does:

*   **`$(NSIS)`** — the path to the NSIS compiler, `makensis.exe`. It is
    defined once near the top of the `Makefile` as
    `NSIS="C:\Program Files (x86)\NSIS\makensis.exe"`. This is the program that
    reads the `.nsi` script and produces the installer `.exe`.

*   **`/NOCD`** — "no change directory." By default `makensis` changes its
    working directory to the folder containing the script. `/NOCD` tells it to
    stay in the directory where `make` was invoked (the repository root) so
    that the relative paths inside the script — like `dist\WISER\*.*` and
    `install-win\license.rtf` — resolve correctly.

*   **`/DWISER_VERSION="$(APP_VERSION)"`** — defines the `WISER_VERSION` symbol
    inside the script. The `/D` flag is NSIS's "define" option, analogous to a
    compiler's `-D`. `$(APP_VERSION)` is computed by the `Makefile` by running
    `python src/wiser/version.py`, so the version is never hard-coded. The
    script uses `WISER_VERSION` to name the install directory, the registry
    keys, and the output file (e.g. `WISER-3.1.0-windows-x64-setup.exe`). The script
    deliberately `!error`s out if this symbol is not provided.

*   **`/DSHA1_THUMBPRINT=$(SHA1_THUMBPRINT)`** — defines the `SHA1_THUMBPRINT`
    symbol: the SHA-1 thumbprint of your code-signing certificate.
    `$(SHA1_THUMBPRINT)` comes from your `Secret.mk` file — a copy of
    `Secret-template.mk` that is **not** checked into git. `signtool` uses this
    thumbprint to pick the correct certificate out of the Windows Certificate
    Store. The script also `!error`s out if this symbol is not provided.

*   **`install-win\win-install.nsi`** — the NSIS script to compile. This is the
    last argument, and is the script described in
    [How the Install Script Works](#how-the-install-script-works) below.

The related `quick-sign-win` target runs the exact same `makensis` command
*without* first rebuilding with PyInstaller. It is handy when `dist/WISER` is
already built and you only want to (re)build and sign the installer.

(configuring-signtool)=
## Configuring the Signtool Path

The `win-install.nsi` script needs to know where `signtool.exe` lives on your
machine. This is set near the top of the script with a single define:

```
!ifndef SIGN_TOOL
  !define SIGN_TOOL "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool"
!endif
```

Because the SDK version number in that path differs between machines, you will
likely need to change it. To find your own `signtool.exe`:

1. Open File Explorer and navigate to
   `C:\Program Files (x86)\Windows Kits\10\bin`.
2. You will see one or more version folders (e.g. `10.0.22621.0`,
   `10.0.26100.0`). Open the newest one.
3. Open the `x64` subfolder. `signtool.exe` should be inside.
4. Copy that folder path (without the trailing `.exe`) into the `SIGN_TOOL`
   define.

Alternatively, from a PowerShell prompt you can search for it directly:

```
Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter signtool.exe |
  Where-Object { $_.FullName -like "*x64*" }
```

Use the path to the `x64` build for 64-bit Windows.

(finding-thumbprint)=
## Finding Your Certificate Thumbprint

The `SHA1_THUMBPRINT` value comes from your code-signing certificate. With the
USB token plugged in and its middleware installed, list the certificates in
your personal store from PowerShell:

```
Get-ChildItem Cert:\CurrentUser\My | Format-List Subject, Thumbprint
```

Find the WISER code-signing certificate in the output and copy its
`Thumbprint` value (a 40-character hex string). Put it in your `Secret.mk`:

```
SHA1_THUMBPRINT=your.sha1.thumbprint.here
```

The thumbprint is a property of the certificate itself, so it is the same on
any machine the token is plugged into. It is the only signing secret you need
to carry between machines.

(how-the-install-script-works)=
## How the Install Script Works

`install-win/win-install.nsi` does two jobs that have to be carefully ordered
so that **both** the installer and the uninstaller end up code-signed. NSIS
normally embeds the uninstaller into the installer at compile time, but an
uninstaller created that way cannot itself be signed. To work around this, the
script uses the
[two-pass technique from the NSIS wiki](https://nsis.sourceforge.io/Signing_an_Uninstaller):

1.  **Inner pass.** The script invokes `makensis` on itself a second time with
    the `INNER` symbol defined (see the `!makensis` call in the outer block).
    When `INNER` is defined, the script's only job is to write the uninstaller
    binary out to `%TEMP%` and quit. The outer pass then runs that temporary
    installer, which drops a standalone `Uninstall WISER-<ver>.exe`.

2.  **Sign the uninstaller.** Back in the outer pass, the script runs
    `${SIGN_CMD}` on the just-created uninstaller. Which command that is
    depends on the defines passed to `makensis`:

    *   `AZURE_SIGNING_DLIB` and `AZURE_SIGNING_METADATA` (the CI workflow):

        ```
        "${SIGN_TOOL}" sign /fd SHA256 /tr http://timestamp.acs.microsoft.com /td SHA256 /dlib "${AZURE_SIGNING_DLIB}" /dmdf "${AZURE_SIGNING_METADATA}" "%TEMP%\Uninstall WISER-<ver>.exe"
        ```

        The dlib is Microsoft's signtool plug-in for Artifact Signing, and the
        metadata file names the endpoint, account, and certificate profile.

    *   `SHA1_THUMBPRINT` (a USB token, via `make`):

        ```
        "${SIGN_TOOL}" sign /sha1 "${SHA1_THUMBPRINT}" /fd SHA256 /tr http://timestamp.sectigo.com /td SHA256 "%TEMP%\Uninstall WISER-<ver>.exe"
        ```

    With neither, the script `!error`s out.

3.  **Build the real installer.** The outer pass continues, packaging the
    frozen `dist\WISER` tree, the icon, and the now-signed uninstaller into the
    final `WISER-<ver>-windows-x64-setup.exe`.

4.  **Sign the installer.** The `!finalize` directive runs after the installer
    is written and signs it the same way (`%1` is the installer filename that
    NSIS just produced).

The signing commands themselves are straightforward:

*   **`/dlib ... /dmdf ...`** (Azure) hands signing to the Artifact Signing
    plug-in, which signs with the profile named in the metadata file.
*   **`sign /sha1 "${SHA1_THUMBPRINT}"`** (USB token) selects the certificate by
    thumbprint from the Windows Certificate Store (populated by the token's
    middleware).
*   **`/fd SHA256`** sets the file digest algorithm to SHA-256.
*   **`/tr <timestamp server> /td SHA256`** requests an RFC 3161 timestamp,
    with a SHA-256 digest, so the signature stays valid after the signing
    certificate expires. Each mode uses its certificate authority's server:
    Microsoft's for Azure, Sectigo's for the token. `/td` must follow `/tr`;
    signtool otherwise requests a SHA-1 timestamp.

After signing, check the installer for the timestamp countersignature, using
the full `signtool.exe` path (see [Configuring the Signtool Path](#configuring-signtool)):

```
signtool verify /pa /v WISER-<ver>-windows-x64-setup.exe
```

The output must list a timestamp ("The signature is timestamped: ..."). An
installer without one stops verifying when the certificate expires. Check the
uninstaller the same way: `Uninstall WISER-<ver>.exe` in the folder WISER
installs to.

Both signing commands reference the single `SIGN_TOOL` define, so updating that
one line (see [Configuring the Signtool Path](#configuring-signtool)), or passing
`/DSIGN_TOOL=<path>` to `makensis` as the CI workflow does, is enough to point
the whole script at your `signtool.exe`.
