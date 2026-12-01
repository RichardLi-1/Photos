# Photo Search for Mac

**Download:** [PhotoSearch-macOS.dmg](https://github.com/RichardLi-1/Photos/releases/latest/download/PhotoSearch-macOS.dmg) (Apple Silicon, macOS 15 or later, about **700 MB** because the models ship inside). A [zip](https://github.com/RichardLi-1/Photos/releases/latest/download/PhotoSearch-macOS.zip) of the same app is there too. Check either one against its `.sha256` file on the release page.

**Install it.** Open the disk image and drag **PhotoSearch** onto **Applications**. A notarized release opens with the usual "downloaded from the internet" question. A build signed ad hoc is blocked the first time:
1. Double-click it. macOS says it "can't be opened". Click **Done**.
2. Open **System Settings → Privacy & Security**, scroll down to "PhotoSearch was blocked", and click **Open Anyway**. Confirm with your password.
3. Or, in Terminal: `xattr -dr com.apple.quarantine /Applications/PhotoSearch.app`

**Set it up.** The first launch opens a short setup for your Photos library. It explains what the app reads before macOS asks anything, asks for **library access**, and shows the first index filling up. It also asks once whether Photo Search may **control Photos**, which is what **Show in Photos** and the optional **keywords** use. Keywords stay off unless you switch them on. Prefer plain folders? Choose **Use Folders Instead**. The setup is always one click away under **File → Set Up Photos Library…**, and **Settings → Photos** shows both permissions with a button to fix each one.

**What it does.** Type what you remember: "dog on the beach", "menu with prices", "receipts last month". Click a photo to see why it matched, then **More like this**. Drop an image onto the window to search with it, or a folder to add it. Indexing runs at a low priority, picks up where it left off, and pauses when the Mac is hot or in Low Power Mode.

**Privacy.** It's the same engine as the iOS app (`ios/Core`: SigLIP2 on Core ML and the Neural Engine, Apple Vision OCR, SQLite), and it runs entirely on your Mac. The app is sandboxed *without* network permission, so macOS itself refuses any connection, and its privacy manifest declares no tracking and no collected data. Folders are read-only. In the Photos library it changes only what you confirm (albums, deletes to Recently Deleted) and the keywords you opt into. iCloud originals are never downloaded. The index lives in `~/Library/Containers/app.photosearch.mac`. Delete that folder to forget everything.

**Build it yourself.** You need Xcode 16 and xcodegen, plus the models from `ml/convert_siglip2.py`. Then `desktop/macos/scripts/build.sh` writes `dist/PhotoSearch-macOS.dmg` and `.zip`, each with a `.sha256`. `desktop/macos/scripts/self_test.sh` indexes 20 photos headlessly and runs three searches.

## Releasing

The version lives in one place, `MARKETING_VERSION` in [`macos/project.yml`](macos/project.yml). The build number is the git commit count, so it only goes up.

**Signing** decides how smooth the first launch is. `build.sh` picks up a **Developer ID Application** certificate from the keychain by itself (`SIGN_IDENTITY` overrides it, and `SIGN_IDENTITY=-` forces ad hoc). An ad-hoc build works, but users have to click Open Anyway, and because macOS ties permissions to the signature, **every update asks for Photos access again**. A Developer ID needs a paid Apple Developer membership.

**Notarizing** removes Open Anyway entirely. Store the credentials once, then build with the profile name:

```sh
xcrun notarytool store-credentials photosearch --apple-id <apple id> --team-id <TEAMID>
NOTARY_PROFILE=photosearch desktop/macos/scripts/build.sh
```

The script notarizes and staples the disk image, staples the app's own ticket, and zips that stapled app.

**Same place stays out of the Mac app.** Our same-place head is trained on Hotels-50K, whose license is unverified ([data & licenses](../docs/data-and-licenses.md)), so the project doesn't bundle its weights and the app hides the button. It comes back once the head is retrained on data we're allowed to ship.

**Checks.** Every build runs [`verify_release.sh`](macos/scripts/verify_release.sh) on the app and the disk image. It fails on a broken signature, a missing sandbox or hardened runtime, any network entitlement, a debuggable build, missing models or usage strings, an unexpanded version, or the same-place head. It warns about anything a user will run into, such as an ad-hoc signature or a missing notarization ticket. The script ends by printing the `gh release create` command for the four files.

Before a release, run the setup once on a fresh account or a throwaway Photos library (hold ⌥ while opening Photos to make one) and turn on keywords there, never on a real library first.
