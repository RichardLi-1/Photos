# iOS app

An on-device version of the search engine (SwiftUI, iOS 18.5+, built with Xcode 16.4 today; iOS 26/27 features switch on when built with Xcode 26+). No network in Release, and photos, the index and queries never leave the phone.

## Status (2026-11-11)
- **Features** (parity with the Mac app): search, photo search, More Like This, **Same Place**, Why it matched with **keyword chips**, one search field that routes to **search, questions or commands**, **multi-select** with Add to Album / New Album / Delete, **Clean Up** (duplicates, bursts, blurry, screenshots, documents, accidental shots). Anything that changes the library shows a preview and waits for Confirm; iOS then asks once more, and deleted photos stay in Recently Deleted for 30 days.
- **Shared engine:** `ios/Core` is compiled into both the iOS and Mac apps, including `Agent/` (Router, RulePlanner), `Cleanup/`, `Library/` (PhotoKit albums and delete) and `Search/PlaceHead.swift`.
- **Verified:** the iOS app, its unit tests and the Mac app pass `swiftc -typecheck` against the Xcode 16.4 SDKs.
- **Not yet verified:** a full `xcodebuild`, the XCTest run, the simulator self-test, and on-device speed and memory. They are blocked until the Mac has ≥ 10 GB free (the guard refuses below that).
- **Model:** SigLIP2-B/16-384 as two fp16 Core ML mlprograms: image encoder 177 MB, text encoder 539 MB, of which the 256k-token embedding table is most.
  - Parity vs PyTorch fp32, measured by the iOS agent and not recorded in the repo: image min cosine 0.99915 (mean 0.99978), text min 0.99999.
  - logit_scale 112.846, logit_bias −16.772.
  - Convert with `ml/convert_siglip2.py` (plus `--part tags` for keywords) and `ml/export_place_head.py` (Same Place); check parity with `ml/check_siglip2_parity.py`. All write to `ios/Core/Models/` (gitignored).
- **Tokenizer:** the Swift BPE matches HF/open_clip token ids on 20 fixture strings (`ios/PhotosTests/siglip2_token_fixtures.json`).

## iOS 26 / 27 (compiled only with Xcode 26+; untested until then)
- **Liquid Glass:** `GlassBackground` uses `glassEffect` and `GlassGroup` uses `GlassEffectContainer`; Confirm buttons use `.glassProminent`.
- **Apple Intelligence** (`Core/Agent/OnDeviceModel.swift`): questions are answered on the device from the matches' dates, places, text and concepts; commands the rules don't understand are planned by the model. No Private Cloud Compute. Without it, questions show the matching photos and commands use RulePlanner.
- **Places:** MapKit `MKReverseGeocodingRequest` replaces the deprecated CLGeocoder (still opt-in, still the only networked feature).
- **Next:** iOS 27's model accepts images (`ImageReference`), so Ask could look at the top photos themselves, still on the device.

## Architecture
- `Core/ML`: `SigLIPTokenizer`, `SigLIPEncoder`.
- `Core/Storage`: `LibraryStore`, an actor over sqlite3 with FTS5 and Float16 embeddings, in Application Support, excluded from backup; `IndexReader`, a read-only second connection.
- `Core/Indexing`: PhotoKit with `isNetworkAccessAllowed=false`; Vision OCR; `Indexer`, which is resumable and backs off on thermal state, Low Power Mode, battery < 20% and low disk; BGProcessingTask, which also runs Clean Up's stats pass.
- `Core/Search`:
  - vDSP cosine, plus RRF with OCR hits;
  - `QueryParser`, using NSDataDetector for dates;
  - `ConceptExplainer` for the "why it matched" chips, `Tagger` for keywords;
  - `PlaceHead` / `PlaceIndex` for Same Place.
- `Core/Agent`: `Router` (search / question / command), `RulePlanner`, `OnDeviceModel` (Foundation Models planner and answers).
- `Core/Cleanup`, `Core/Library`: Clean Up's stats and groups; PhotoKit albums and delete.
- `Core/Tools/PhotoTools`: the same tool names as `search/photosearch/tools.py`, for an agent loop.
- `Features`:
  - grid with multi-select, search capsule, match card, assistant card (`Assistant/`), Clean Up (`CleanUp/`);
  - `GlassBackground`, the single glass modifier.

## Apple guidelines checklist
SF Symbols · Dynamic Type everywhere (text styles, `ViewThatFits`) · Dark Mode · safe areas · 44 pt targets ·
VoiceOver labels/traits on all controls and photo cells · Reduce Motion · Reduce Transparency / Increase Contrast fall back from glass ·
standard navigation · haptics only for errors · `PrivacyInfo.xcprivacy` (no tracking; UserDefaults CA92.1, DiskSpace E174.1,
FileTimestamp C617.1) · usage descriptions · limited-library support (`presentLimitedLibraryPicker`) · no network in Release
(CLGeocoder opt-in, labelled) · PhotoKit deletion confirmation · BGProcessingTask registered in Info.plist · String Catalogs ·
placeholder icon (light/dark/tinted) + launch screen · no private APIs · `ITSAppUsesNonExemptEncryption = NO`.
Still to do: an Accessibility Inspector pass on a device.

## Build and test (needs ≥ 10 GB free)
`make check ARGS=--ios`, or `python3 ios/scripts/guarded_xcodebuild.py -project ios/Photos.xcodeproj -scheme Photos -destination 'platform=iOS Simulator,name=iPhone 16' test`. The DEBUG self-test (`-selftest "beach" "receipt"`) now also prints Same Place, keywords, command plans and Clean Up groups.
