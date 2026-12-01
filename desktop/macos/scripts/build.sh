#!/bin/bash
# Build, sign and package Photo Search for macOS (Apple Silicon):
#   dist/PhotoSearch-macOS.dmg   drag-to-Applications disk image (what most people should download)
#   dist/PhotoSearch-macOS.zip   the same app, zipped
# plus a .sha256 next to each. The names never change, so releases/latest/download/<name> links keep working.
#
#   desktop/macos/scripts/build.sh           # build, sign, package, check
#   desktop/macos/scripts/build.sh --clean   # …and delete the DerivedData afterwards
#
# The Same place head is never bundled: its training data's license is unverified (docs/data-and-licenses.md).
#
# Version: MARKETING_VERSION in desktop/macos/project.yml; the build number is the git commit count.
#
# Signing: a "Developer ID Application" identity in the keychain is picked up automatically. Without one the app is
# signed ad hoc, which works but costs users two things: the first launch needs "Open Anyway", and since macOS ties
# permissions to the signature, each update asks for Photos access again. Choose explicitly with
#   SIGN_IDENTITY="Developer ID Application: NAME (TEAMID)"   or   SIGN_IDENTITY=-   (ad hoc)
#
# Notarizing (Developer ID only, removes "Open Anyway"): set NOTARY_PROFILE to a notarytool keychain profile, made once:
#   xcrun notarytool store-credentials photosearch --apple-id <apple id> --team-id <TEAMID>   (asks for an app-specific password)
#   NOTARY_PROFILE=photosearch desktop/macos/scripts/build.sh
# The DMG is notarized and stapled, the app's own ticket is stapled too, and the zip is made from that stapled app.
#
# Needs: Xcode 16+, xcodegen, and the Core ML models from ml/convert_siglip2.py (ios/Core/Models/).
# Only notarizing and timestamping use the network.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MAC="$ROOT/desktop/macos"
DD="${DERIVED_DATA:-$MAC/build/DerivedData}"
DIST="$ROOT/dist"
APP="$DD/Build/Products/Release/PhotoSearch.app"
ENTITLEMENTS="$MAC/Resources/PhotoSearch.entitlements"
NAME="PhotoSearch-macOS"
ZIP="$DIST/$NAME.zip"
DMG="$DIST/$NAME.dmg"

clean=0
for arg in "$@"; do
  case "$arg" in
    --clean) clean=1 ;;
    *) echo "unknown option: $arg (see the top of $0)" >&2; exit 2 ;;
  esac
done

free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 10 ]; then
  echo "Only ${free_gb} GB free on $HOME. The build, DMG and zip need ~4 GB, and the repo rule is to stop below 10 GB." >&2
  exit 1
fi

for f in SigLIP2ImageEncoder.mlpackage SigLIP2TextEncoder.mlpackage siglip2_tokenizer.json siglip2_merges.bin \
         siglip2_meta.json siglip2_concepts.json siglip2_concepts.f16 siglip2_tags.json siglip2_tags.f16; do
  [ -e "$ROOT/ios/Core/Models/$f" ] || { echo "missing ios/Core/Models/$f: run ml/convert_siglip2.py first (see docs/ios.md)" >&2; exit 1; }
done

VERSION="$(sed -n 's/^[[:space:]]*MARKETING_VERSION:[[:space:]]*"\{0,1\}\([0-9][0-9.]*\)"\{0,1\}.*/\1/p' "$MAC/project.yml" | head -1)"
BUILD="$(git -C "$ROOT" rev-list --count HEAD)"
[ -n "$VERSION" ] || { echo "no MARKETING_VERSION in $MAC/project.yml" >&2; exit 1; }

if [ -z "${SIGN_IDENTITY+set}" ]; then
  SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null \
    | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)"
  SIGN_IDENTITY="${SIGN_IDENTITY:--}"
fi
if [ -n "${NOTARY_PROFILE:-}" ] && [ "$SIGN_IDENTITY" = "-" ]; then
  echo "NOTARY_PROFILE is set, but there is no Developer ID identity to sign with. Apple only notarizes Developer ID apps." >&2
  exit 1
fi
echo "Photo Search $VERSION ($BUILD), signing: $([ "$SIGN_IDENTITY" = "-" ] && echo "ad hoc" || echo "$SIGN_IDENTITY")"

if command -v xcodegen >/dev/null; then (cd "$MAC" && xcodegen generate --spec project.yml --quiet); fi

python3 "$MAC/scripts/guarded.py" --weight 1 -- xcodebuild -project "$MAC/PhotoSearch.xcodeproj" -scheme PhotoSearch \
  -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath "$DD" \
  MARKETING_VERSION="$VERSION" CURRENT_PROJECT_VERSION="$BUILD" build -quiet

# Sign explicitly (hardened runtime, our entitlements) so the shipped signature never depends on Xcode defaults.
# Developer ID needs a secure timestamp (network); ad hoc can't have one.
if [ "$SIGN_IDENTITY" = "-" ]; then timestamp=(--timestamp=none); else timestamp=(--timestamp); fi
codesign --force --sign "$SIGN_IDENTITY" --options runtime "${timestamp[@]}" --entitlements "$ENTITLEMENTS" "$APP"
"$MAC/scripts/verify_release.sh" "$APP"   # fails before anything is packaged or sent to Apple

mkdir -p "$DIST"
[ -f "$DIST/.gitignore" ] || echo "*" > "$DIST/.gitignore"   # release artifacts go to GitHub Releases, not git
rm -f "$ZIP" "$ZIP.sha256" "$DMG" "$DMG.sha256"

# DMG: the app next to an Applications link. The staging copy is an APFS clone, so it costs no disk space.
stage="$(mktemp -d "${TMPDIR:-/tmp}/photosearch-dmg.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
cp -Rc "$APP" "$stage/"
ln -s /Applications "$stage/Applications"
hdiutil create -volname "Photo Search" -srcfolder "$stage" -format ULFO -ov -quiet "$DMG"
rm -rf "$stage"
if [ "$SIGN_IDENTITY" != "-" ]; then codesign --force --sign "$SIGN_IDENTITY" --timestamp "$DMG"; fi

if [ -n "${NOTARY_PROFILE:-}" ]; then
  echo "notarizing $(basename "$DMG") (usually a few minutes)…"
  result="$(xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json)"
  status="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("status", ""))' <<<"$result")"
  if [ "$status" != "Accepted" ]; then
    id="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("id", ""))' <<<"$result")"
    echo "notarization: ${status:-no status}. Details: xcrun notarytool log $id --keychain-profile $NOTARY_PROFILE" >&2
    exit 1
  fi
  xcrun stapler staple -q "$DMG"
  xcrun stapler staple -q "$APP"   # notarizing the DMG issued the app's ticket too
fi

ditto -c -k --keepParent --sequesterRsrc "$APP" "$ZIP"   # ditto keeps the signature intact (zip -r can break it)
(cd "$DIST" && shasum -a 256 "$(basename "$DMG")" > "$(basename "$DMG").sha256" \
            && shasum -a 256 "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")

"$MAC/scripts/verify_release.sh" "$DMG"

echo
echo "app: $(du -sh "$APP" | cut -f1)   dmg: $(du -h "$DMG" | cut -f1)   zip: $(du -h "$ZIP" | cut -f1)"
echo "To publish (check the release notes first):"
echo "  gh release create v$VERSION dist/$NAME.dmg dist/$NAME.dmg.sha256 dist/$NAME.zip dist/$NAME.zip.sha256 \\"
echo "    --title \"Photo Search $VERSION\" --generate-notes"

if [ "$clean" = 1 ]; then rm -rf "$DD"; echo "removed $DD"; fi
