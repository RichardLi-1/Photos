#!/bin/bash
# Read-only checks on a Photo Search build before it ships. scripts/build.sh runs it on the app and on the DMG.
#
#   desktop/macos/scripts/verify_release.sh path/to/PhotoSearch.app [path/to/PhotoSearch-macOS.dmg …]
#
# Fails on what would break the app or its privacy promise: a broken signature, no hardened runtime, no sandbox, any
# network entitlement, get-task-allow, a missing model, manifest or usage string, a non-arm64 binary, an unexpanded
# version, or the Same place head (its training data's license is unverified: docs/data-and-licenses.md). Warns about
# what users will notice: an ad-hoc or un-notarized build (Gatekeeper blocks the first launch).
set -uo pipefail
[ $# -gt 0 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

fails=0
warns=0
ok()   { printf '  ok    %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; fails=$((fails + 1)); }
warn() { printf '  warn  %s\n' "$1"; warns=$((warns + 1)); }

check_app() {
  local app="${1%/}" plist="$1/Contents/Info.plist" res="$1/Contents/Resources" bin="$1/Contents/MacOS/PhotoSearch"
  echo "$app"
  [ -f "$plist" ] && [ -x "$bin" ] || { fail "not a PhotoSearch.app bundle"; return; }
  key() { /usr/libexec/PlistBuddy -c "Print :$1" "$plist" 2>/dev/null; }

  if codesign --verify --strict "$app" 2>/dev/null; then ok "signature is valid"; else fail "signature is broken (codesign --verify --strict)"; fi
  local info ents
  info="$(codesign -dvvv "$app" 2>&1)"
  ents="$(codesign -d --entitlements - --xml "$app" 2>/dev/null)"
  if grep -q 'flags=.*runtime' <<<"$info"; then ok "hardened runtime"; else fail "hardened runtime is off"; fi
  if grep -q 'com.apple.security.app-sandbox' <<<"$ents"; then ok "sandboxed"; else fail "not sandboxed"; fi
  if grep -q 'com.apple.security.network' <<<"$ents"; then fail "has a network entitlement"; else ok "no network entitlement"; fi
  if grep -q 'get-task-allow' <<<"$ents"; then fail "has get-task-allow (debuggable)"; else ok "not debuggable"; fi
  if grep -q 'com.apple.security.personal-information.photos-library' <<<"$ents" \
     && grep -q 'com.apple.security.automation.apple-events' <<<"$ents"; then ok "Photos and Apple events entitlements"
  else fail "missing the Photos library or Apple events entitlement"; fi

  local archs; archs="$(lipo -archs "$bin" 2>/dev/null)"
  if [ "$archs" = "arm64" ]; then ok "arm64"; else fail "architectures: ${archs:-unknown} (expected arm64)"; fi

  local v b
  v="$(key CFBundleShortVersionString)"; b="$(key CFBundleVersion)"
  if [[ "$v" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] && [[ "$b" =~ ^[0-9]+$ ]]; then ok "version $v ($b)"
  else fail "version '$v' build '$b' (expected like 0.2.0 and a number)"; fi
  [ "$(key CFBundleIdentifier)" = "app.photosearch.mac" ] && ok "bundle id app.photosearch.mac" || fail "bundle id is $(key CFBundleIdentifier)"
  [ -n "$(key LSMinimumSystemVersion)" ] && ok "minimum macOS $(key LSMinimumSystemVersion)" || fail "no LSMinimumSystemVersion"
  for k in NSPhotoLibraryUsageDescription NSAppleEventsUsageDescription; do
    [ -n "$(key "$k")" ] && ok "$k" || fail "missing $k (macOS refuses to ask without it)"
  done

  local missing=()
  for f in SigLIP2ImageEncoder.mlmodelc SigLIP2TextEncoder.mlmodelc siglip2_tokenizer.json siglip2_merges.bin siglip2_meta.json \
           siglip2_concepts.json siglip2_concepts.f16 siglip2_tags.json siglip2_tags.f16 PrivacyInfo.xcprivacy Acknowledgements.txt; do
    [ -e "$res/$f" ] || missing+=("$f")
  done
  if [ ${#missing[@]} -eq 0 ]; then ok "models, privacy manifest and acknowledgements bundled"; else fail "missing in Resources: ${missing[*]}"; fi
  if compgen -G "$res/place_head.*" >/dev/null; then
    fail "contains the Same place head (Hotels-50K license unverified: docs/data-and-licenses.md)"
  else
    ok "no Same place head"
  fi

  if grep -q '^Authority=Developer ID Application' <<<"$info"; then
    ok "signed with $(sed -n 's/^Authority=\(Developer ID Application.*\)/\1/p' <<<"$info" | head -1)"
  elif grep -q 'Signature=adhoc' <<<"$info"; then
    warn "signed ad hoc: the first launch needs Open Anyway, and every update asks for Photos access again"
  else
    warn "not signed with a Developer ID: $(sed -n 's/^Authority=//p' <<<"$info" | head -1)"
  fi
  if spctl --assess --type execute "$app" 2>/dev/null; then ok "Gatekeeper accepts it"
  else warn "Gatekeeper will block the first launch (not notarized)"; fi
  if xcrun stapler validate -q "$app" 2>/dev/null; then ok "notarization ticket stapled"; else warn "no stapled notarization ticket"; fi
}

check_dmg() {
  local dmg="$1"
  echo "$dmg"
  if hdiutil verify -quiet "$dmg" 2>/dev/null; then ok "image checksum"; else fail "hdiutil verify failed"; fi
  if codesign --verify "$dmg" 2>/dev/null; then ok "disk image is signed"; else warn "disk image isn't signed (ad-hoc builds don't sign it)"; fi
  if spctl --assess --type open --context context:primary-signature "$dmg" 2>/dev/null; then ok "Gatekeeper accepts it"
  else warn "Gatekeeper will warn when it's opened (not notarized)"; fi
  if xcrun stapler validate -q "$dmg" 2>/dev/null; then ok "notarization ticket stapled"; else warn "no stapled notarization ticket"; fi
}

for target in "$@"; do
  case "$target" in
    *.app|*.app/) check_app "$target" ;;
    *.dmg) check_dmg "$target" ;;
    *) fail "don't know how to check $target (give a .app or a .dmg)" ;;
  esac
done

echo "$fails failed, $warns warnings"
[ "$fails" -eq 0 ]
