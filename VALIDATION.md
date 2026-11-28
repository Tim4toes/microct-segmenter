# MicroCT Segmenter validation

## Version 1.3.0

ROI5 image-region validation used one CTAn-generated pair covering 566 resized and 1,131 original sections, plus a non-empty 1-bit BMP from the same segmentation. Binary comparison distinguishes agreement with CTAn's resized-to-full-size mapping from pixel differences introduced before or during saving the resized ROI. Automated tests cover absolute numbering, odd/even endpoints, offset corrections, empty planes, disconnected pixels, holes and incompatible target grids. Native Windows execution and loading a newly generated mask-derived ROI in CTAn remain field checks.

## Version 1.2.1

On Linux, 63 tests passed and the optional nnInteractive plugin test was skipped because the plugin was absent. Tests confirmed that the lock persists, export stays available, and project and dataset settings still load while the controls are locked. A native wheel test on the virtual X display scrolled the panel over all five mask coverage controls and the export mode selector without changing their values, with the lock on and off.

## Version 1.2.0

The GUI tests used napari with a virtual X display on Linux. 61 tests passed. The optional test that opens the real nnInteractive plugin was skipped because that plugin was absent from the test environment. The coverage tests verified persistence across app instances, selection of a named preset, both BMP bit depths, the default for new datasets, and restoration of a saved project's own coverage settings. Package versions are pinned to the same builds as in 1.1.0.

## Version 1.1.0

### Export comparison

Versions 1.0 and 1.1.0 loaded the supplied original slice `115813NEM__rec_Tra00001919.bmp` independently. The test applied the same synthetic segmentation to each version, including foreground near image boundaries, then exported with the original Y +1 shift and two XY dilations. For both bit depths the entire BMP files matched byte for byte.

| Output | Dimensions | File size | SHA-256 |
|---|---|---:|---|
| 1-bit BMP | 2752 × 2752 | 946,750 bytes | `a014934fd45beeb00c54a1520a28f8afb279273e0c34052ed39b2c84b9353b0d` |
| 8-bit BMP | 2752 × 2752 | 7,574,582 bytes | `35f8a1c2dab8b2fc43dd6018aa795a244de11351cfd2b362933f704c0a22466f` |

A separate stack test used mixed-case BMP extensions, padded numbering, rectangular slices and blank first and last masks. It checked filenames, dimensions, bit depth, foreground pixel counts and the sibling output location.

### Application and launcher

- 62 Python tests passed on Linux with a virtual X display. Coverage included project round-trips, geometry, alignment, the export checklist, removal of the two former controls and a real nnInteractive widget and scribble layer.
- Three native bootstrap tests passed on Linux. They exercised unpacking and reusing the interpreter, two or more simultaneous first launches and rejection of paths outside the destination.
- Release-manager tests exercised initial setup, update, rollback, interrupted installations, download resumption, checksum failures, release-folder discovery, offline startup lookup and session locking. One test ran the production venv creation, offline pip installation and dependency check with a small fixture package.
- A separate Linux environment with the real local nnInteractive backend and the matching CPU build of PyTorch imported the inference session. The nnInteractive dock recognised the selected test dataset. The plugin's own result-layer method created a layer from known labels, which the exporter used to produce three 37 × 23 BMPs.
- The Windows lock was resolved for CPython 3.12 on x86-64. All 173 dependency wheels, including the CUDA 12.8 PyTorch build, were downloaded, SHA-256 checked, and their wheel tags and declared dependency versions checked. The embedded Python release archive was also checked against its upstream SHA-256. The app wheel and release launcher each have a separate checksum.
- First setup runs a local smoke test for Qt, the napari viewer, the app dock, plugin registration and backend imports before activating the release. It also checks for a CUDA build and tries a small GPU operation when CUDA is available. Setup records this result in the version's ready.json.

### What remains hardware-dependent

Native Windows installation, Windows application-control policy, CUDA predictions on the lab GPUs, work on a 16 GB workstation at full dataset size, and import into CTAn have not been exercised here. The release has no Authenticode signature. Model selection and model weights are managed by nnInteractive. Existing checkpoint folders can be selected in the plugin.

The complete ROI5 masks decoded from the resized CTAn reference were re-encoded on both grids. Both outputs matched their CTAn files byte-for-byte, including blank sections and headers with thresholds 60–255. The full-size file contained sections 972–2102 (1,131). An independent check using the actual exported BMP at resized section 590 confirmed identical pixels in the new resized ROI and exact 2×2 copies at full sections 1179 and 1180. On that slice the supplied CTAn-resaved ROI differed from the supplied BMP at 344 pixels. The cause of this earlier difference is undetermined. The test suite passed 68 tests with one optional nnInteractive integration test skipped.
