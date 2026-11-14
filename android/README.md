# Photo Search for Android (private, on-device)

Semantic photo search that runs entirely on the phone: SigLIP2-B/16-384 (ONNX Runtime, int8), OCR fused with RRF, date phrases ("dogs last summer"), "more like this", and "why it matched" chips. Kotlin, Jetpack Compose, Material 3. minSdk 30 (Android 11), needed for `MediaStore.createTrashRequest` (system-confirmed, restorable trash); compileSdk/targetSdk 37 (Android 17).

**New in 0.2 (the Mac app's features, docs/mac-app.md):**
- One search field routes to search, question or command (`agent/Router.kt`, a port of the Swift one). A question searches for its subject and says answers need an on-device model. Commands use `RulePlanner` behind a `Planner` interface, where a model-based planner can plug in later.
- Commands make albums, add to them, delete (system trash) and open Clean Up. A preview card shows what will change; nothing changes before Confirm.
- Multi-select: long-press a photo, then tap to add more. The bar offers Add to album, Save as album and Delete. "these" in a command means the selection.
- Match card: keyword chips (tap one to search for it) and Same place (our place head plus shooting sessions). On large screens the card is a side pane.
- Clean Up: exact duplicates, near-duplicates and bursts, blurry, screenshots, documents and accidental shots. Each group pre-selects the photo to keep, and Delete others goes to the system trash. A stats pass (SHA-1, 384 px pixel stats, near-duplicate pairs) runs in WorkManager after indexing, under the same constraints and Pause.
- Android 16/17 targets: edge to edge, predictive back only, no orientation or size limits, dynamic color, workers that resume after quota stops.

**Versions:** AGP 9.5.1 (built-in Kotlin), Kotlin 2.4.21, Gradle 9.7.1, Compose BOM 2026.09.00, activity 1.13.0, core 1.19.1, lifecycle 2.11.0, work 2.12.0, coroutines 1.11.0, ONNX Runtime 1.31.1 (16 KB pages).

**Models** (offline, from the HF cache; usage is in each script's docstring): `ml/android/convert_siglip2_onnx.py all`, then `export_tokenizer.py`. They write `app/bigassets/models/` (image tower 97 MB, text tower 87 MB, int8 token table 198 MB) and `app/src/main/assets/models/` (tokenizer, 284 concept vectors, calibration). Parity vs PyTorch fp32 on 20 images and 20 texts, as min cosine: image 0.996, text 0.9988. `ml/android/parity.json` has the details.
- The same-place head and keyword vocabulary are shared with iOS: the build copies `place_head.{f32,json}` and `siglip2_tags.{json,f16}` from `../ios/Core/Models` and stops with the `ml/` command to run if they are missing.

**Build** (JDK 17+; `local.properties` sdk.dir; on the shared Mac only through the guard, which needs 10 GB free):
```
~/Library/Android/sdk/cmdline-tools/latest/bin/sdkmanager "platforms;android-37.0" "build-tools;36.0.0"
cd android
python3 tools/guarded.py -- ./gradlew testDebugUnitTest
python3 tools/guarded.py -- ./gradlew assembleDebug
```
- No `cmdline-tools`? Install "Android SDK Platform 37.0" from Android Studio's SDK Manager instead.
- `-PbundleModels=false` leaves the ~380 MB of models out of the APK. Then `adb push app/bigassets/models /sdcard/Android/data/app.photosearch/files/`.
- Unit tests cover the tokenizer (ids identical to open_clip on 30 strings), text cleaning, bicubic resize vs PIL, cosine/RRF/search, date parsing, fp16, the explainer, routing, command plans, the place head vs PyTorch, sessions, and the Clean Up rules.

**Run.** Allow photo access: all photos, or "selected photos" on Android 14+. Indexing runs in WorkManager. Type in the floating capsule, or tap the camera button to search with a photo. Tap a photo for "why it matched", keywords, "More like this" and "Same place". Back unwinds Clean Up, the card, the selection and then the search, with a predictive-back preview.

**Architecture** (`app/src/main/java/app/photosearch/`):
- `ml/`: the Gemma BPE tokenizer and open_clip text cleaning in Kotlin. Token embeddings are looked up from a memory-mapped int8 table. The ORT towers are memory-mapped from the APK. Images are decoded at a short side of at least 768 px, then a PIL-compatible bicubic resize (cos ≥ 0.995 vs open_clip on 12 MP inputs; bilinear: 0.967).
- `data/`: SQLite holds metadata, OCR text (FTS4), albums and Clean Up stats. Embeddings go to an append-only fp16 file in `noBackupFilesDir`, loaded into `VectorIndex` for brute-force cosine search.
- `index/`: `IndexWorker` is resumable and works in batches of 16. It requires battery-not-low (plus charging if you choose), re-runs on a MediaStore content trigger and nightly while idle and charging, and shows a foreground notification for long runs. It also projects each photo into the place head's space.
- `search/`: `Searcher` (a port of search.py: cosine top-K + RRF with OCR, session propagation for image queries), `DateParser`, `Explainer`, `PlaceHead`/`PlaceIndex` (Same place) and `Tagger` (keywords).
- `agent/`: `Router` and `RulePlanner`. `ui/Assistant.kt` executes plans: preview, Confirm, then albums or the trash dialog.
- `cleanup/`: a port of ios/Core/Cleanup (cleanup.py): `PixelStats`, `CleanupDetector`, the `StatsWorker` pass and `CleanupService`.
- `tools/PhotoTools`: `schemas()` and `call(name, args)`, with the same tool names and arguments as `search/photosearch/tools.py`. Albums are app-private collections. `trash_photos` does a dry run plus a confirm token, then shows the system trash dialog.
- `ui/`: full-bleed grid plus a translucent capsule. On Android 12+ the capsule blurs the grid with RenderEffect; older versions get a near-solid surface.

**Privacy.**
- The app has no INTERNET permission. Network permissions that libraries add are stripped, and `verifyNoNetwork<Variant>` fails the build if one survives.
- No analytics. Backup and device transfer are excluded.
- OCR uses ML Kit's bundled model, which sends usage metrics to Google with no documented opt-out. It is therefore **off by default**, and when you enable it the OS blocks the upload because the app has no network permission.
- Exact duplicates hash the bytes MediaStore serves; without ACCESS_MEDIA_LOCATION (not requested) Android zeroes GPS in that stream, so sessions are split by time only.
