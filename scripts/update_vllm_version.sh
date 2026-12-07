#!/usr/bin/env bash
#
# Copyright © 2015 The Gravitee team (http://gravitee.io)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

set -euo pipefail

# --- Configuration ---
UPSTREAM_REPO="vllm-project/vllm"
PROJECT_DIR="$HOME_DIR/vLLM4j"
SETUP_VENV_FILE="$PROJECT_DIR/scripts/setup-venv.sh"
README_FILE="$PROJECT_DIR/README.md"
METAL_WHEEL_FILE="$PROJECT_DIR/scripts/vllm_metal_wheel_url.sh"

# --- Get latest stable vLLM version ---
echo "Fetching latest vLLM release from GitHub..."
# Tags are "v0.23.0"; strip the leading v to match VLLM_VERSION.
NEW_VLLM_VERSION=$(gh release list -R "$UPSTREAM_REPO" --exclude-pre-releases --exclude-drafts --limit 1 --json tagName | jq -r '.[0].tagName' | sed 's/^v//')

# --- Get current version from project ---
cd "$PROJECT_DIR"
OLD_VLLM_VERSION=$(grep -oE '^VLLM_VERSION="[0-9]+\.[0-9]+\.[0-9]+"' "$SETUP_VENV_FILE" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')

echo "Current: $OLD_VLLM_VERSION — Latest: $NEW_VLLM_VERSION"
if [[ "$NEW_VLLM_VERSION" == "$OLD_VLLM_VERSION" ]]; then
  echo "Already on the latest vLLM release — nothing to do."
  exit 0
fi

# --- Create a branch for the update ---
branch_name="chore/vllm-$OLD_VLLM_VERSION-to-$NEW_VLLM_VERSION"
echo "Creating branch $branch_name..."
git checkout -b "$branch_name"

# --- Update version in files ---
# Blanket replace: the version appears in the VLLM_VERSION pin, in comments
# documenting version-specific behaviour, in the README badges and target note,
# and in the vllm-metal wheel script's usage example. vllm_metal_wheel_url.sh
# itself takes the version from VLLM_VERSION, so the pin is all it needs.
# Escape the dots so 0.31.0 cannot also match 0x31y0.
echo "Updating versions from $OLD_VLLM_VERSION to $NEW_VLLM_VERSION..."
OLD_VLLM_VERSION_RE="${OLD_VLLM_VERSION//./\\.}"
for file in "$SETUP_VENV_FILE" "$README_FILE" "$METAL_WHEEL_FILE"; do
  sed -i'' -E "s/$OLD_VLLM_VERSION_RE/$NEW_VLLM_VERSION/g" "$file"
done

# --- Follow vLLM's own xgrammar and apache-tvm-ffi pins ---
# setup-venv.sh pins both (see install_common), and they must equal what vLLM
# requires or `uv pip check` flags the venv. Read them from the new release's
# requirements instead of leaving the old pair for CI to trip over.
# Usage: sync_pin <VARIABLE> <requirements file> <package>
sync_pin() {
  local var="$1" req="$2" pkg="$3" old new
  old=$(grep -oE "^${var}=\"[^\"]+\"" "$SETUP_VENV_FILE" | cut -d'"' -f2)
  new=$(curl -fsSL "https://raw.githubusercontent.com/$UPSTREAM_REPO/v$NEW_VLLM_VERSION/requirements/$req" \
    | grep -oE "^${pkg} *== *[0-9][0-9.]*" | grep -oE '[0-9][0-9.]*$' | head -1 || true)
  if [[ -z "$new" ]]; then
    echo "No ${pkg} pin found in vLLM's requirements/$req — keeping ${var}=${old}."
  elif [[ "$new" != "$old" ]]; then
    echo "Updating ${var} from ${old} to ${new} to match vLLM ${NEW_VLLM_VERSION}..."
    sed -i'' -E "s/^${var}=\"[^\"]+\"/${var}=\"${new}\"/" "$SETUP_VENV_FILE"
  fi
}
sync_pin XGRAMMAR_VERSION common.txt xgrammar
sync_pin TVM_FFI_VERSION cuda.txt apache-tvm-ffi

# --- Commit and push changes ---
echo "Committing and pushing changes..."
git add "$SETUP_VENV_FILE" "$README_FILE" "$METAL_WHEEL_FILE"

TITLE="feat(deps): update vLLM from $OLD_VLLM_VERSION to $NEW_VLLM_VERSION"
git commit -m "$TITLE"
git push origin "$branch_name"

# --- Create GitHub PR ---
echo "Creating pull request..."
gh pr create --title "$TITLE" \
  --body "This PR updates vLLM from $OLD_VLLM_VERSION to $NEW_VLLM_VERSION.

Release notes: https://github.com/$UPSTREAM_REPO/releases/tag/v$NEW_VLLM_VERSION"
