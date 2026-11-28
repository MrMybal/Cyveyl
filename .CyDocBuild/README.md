# Cyveyl manual sources

The human manual is authored here and exported to `../Documentation/`. The complete English and French editions share page IDs, explicit anchors and revisions. Edit these sources and regenerate; do not edit the exported reader or its manifest.

Generation requires Node.js 22+ and the **official CyDoc 0.2.0** built checkout or package from [MrMybal/CyDoc](https://github.com/MrMybal/CyDoc). CyDoc is not currently distributed through the npm registry. Do not install an unrelated registry package named `cydoc`.

With an already built CyDoc 0.2.0 checkout, from the repository root in PowerShell:

```powershell
$env:CYDOC_ROOT = (Resolve-Path ../CyDoc).Path
node .CyDocBuild/build.mjs build
node .CyDocBuild/build.mjs check
```

Adjust the sibling checkout location to your installation. Alternatively, run `npm ci` and `npm pack` in the official CyDoc 0.2.0 checkout, then install its resulting `cydoc-0.2.0.tgz` with `npm install --prefix .CyDocBuild --no-save /path/to/cydoc-0.2.0.tgz`. Leave `CYDOC_ROOT` unset to use `.CyDocBuild/node_modules/cydoc`. The wrapper rejects other versions and verifies the package's declared upstream repository.

Both commands validate and write the complete export. The wrapper preserves the CyDoc license and copies the separate agent guide after generation. The human manual contains no build logs or maintenance records. Keep any working records under the ignored `internal/` directory.

Open `Documentation/Documentation.html` directly, check both languages, navigation, search and deep links. Distribute the complete `Documentation/` folder; CMake installs it under `share/Cyveyl/Documentation/`. Do not distribute `.CyDocBuild/`, `node_modules/` or local tool archives in an SDK package.
