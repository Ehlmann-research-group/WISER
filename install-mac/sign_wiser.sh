#!/usr/bin/env bash
# Sign every executable object in a WISER .app bundle.
#
# Usage: sign_wiser.sh [path/to/WISER.app]
#
# The signing identity comes from $AD_CODESIGN_KEY_NAME. When that is unset, Secret.sh is
# sourced for it (the local developer path); CI sets the variable directly.
set -euo pipefail

APP="${1:-dist/WISER.app}"

if [ -z "${AD_CODESIGN_KEY_NAME:-}" ]; then
  SECRETS="$(dirname "${BASH_SOURCE[0]}")/../Secret.sh"
  if [ ! -f "$SECRETS" ]; then
    echo "ERROR: AD_CODESIGN_KEY_NAME is unset and $SECRETS does not exist." >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "$SECRETS"
fi

if [ -z "${AD_CODESIGN_KEY_NAME:-}" ]; then
  echo "ERROR: AD_CODESIGN_KEY_NAME is empty." >&2
  exit 1
fi

if [ ! -d "$APP" ]; then
  echo "ERROR: No app bundle at $APP" >&2
  exit 1
fi

IDENT="${AD_CODESIGN_KEY_NAME}"
ENTITLEMENTS="$(dirname "${BASH_SOURCE[0]}")/entitlements.plist"

# --timestamp contacts Apple's timestamp server once per signed object, well over a
# thousand times per bundle, so a single unanswered request is expected now and then.
# Only that failure is retried; any other codesign error stops the script at once.
SIGN_ATTEMPTS="${SIGN_ATTEMPTS:-6}"
SIGN_RETRY_DELAY="${SIGN_RETRY_DELAY:-10}"

sign() {
  local attempt=1 err
  while true; do
    if err="$(codesign --force --options runtime --timestamp "$@" 2>&1)"; then
      [ -n "$err" ] && echo "$err"
      return 0
    fi
    echo "$err" >&2
    if ! grep -q 'timestamp service is not available' <<<"$err"; then
      return 1
    fi
    if [ "$attempt" -ge "$SIGN_ATTEMPTS" ]; then
      echo "ERROR: Apple's timestamp service did not answer after $SIGN_ATTEMPTS attempts." >&2
      return 1
    fi
    echo "Timestamp service unavailable (attempt $attempt of $SIGN_ATTEMPTS); retrying in $((SIGN_RETRY_DELAY * attempt)) s." >&2
    sleep $((SIGN_RETRY_DELAY * attempt))
    attempt=$((attempt + 1))
  done
}

echo "Signing $APP with identity: $IDENT"

echo "-- Signing leaf binaries (dylib, so, exec)..."
find "$APP/Contents" -type f -print0 | xargs -0 file | grep 'Mach-O' | cut -d: -f1 |
while read -r BIN; do
  sign --sign "$IDENT" "$BIN"
done

echo "-- Signing nested bundles (Frameworks, plug-ins)..."
find "$APP/Contents" -type d \( -name '*.framework' -o -name '*.bundle' \) |
while read -r BND; do
  sign --sign "$IDENT" "$BND"
done

echo "-- Signing top-level app..."
sign --entitlements "$ENTITLEMENTS" --sign "$IDENT" "$APP"

echo "-- Verifying..."
codesign --verify --strict --deep --verbose=2 "$APP"
echo "Signed: $APP"
