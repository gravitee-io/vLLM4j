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

#
# Publishes a temporary version of the branch to the gravitee-snapshots Azure
# Artifacts feed, and lists it in the branch's pull request description.
#
# This follows the gravitee CircleCI orb's common_publish-on-artifactory job:
# the version is the next release version, computed the way release_tag.sh
# computes it, followed by the branch name, as a SNAPSHOT:
#
#   0.8.0-chore-vllm-0-31-0-to-0-34-0-SNAPSHOT
#
# Called by the CircleCI publish_snapshot job, which provides:
#   - the jextract bindings of both platforms under target/generated-sources,
#     persisted by the build-and-test jobs. The jar has to carry both, so it
#     cannot be built on a single machine.
#   - .gravitee.azure.settings.xml, with AZURE_ARTIFACTS_PAT exported.
#   - GITHUB_TOKEN, to edit the pull request description.
#   - semver and conventional-recommended-bump on the PATH.
#

set -euo pipefail

cd "$HOME_DIR/vLLM4j/"

SETTINGS=".gravitee.azure.settings.xml"
FEED="gravitee-snapshots"
FEED_URL="https://pkgs.dev.azure.com/graviteeio/packages/_packaging/${FEED}/maven/v1"

# Both platforms' bindings, or the jar would not load on the missing one.
for platform in linux macosx; do
  if [[ ! -d "target/generated-sources/io/gravitee/vllm/${platform}" ]]; then
    echo "Missing the ${platform} jextract bindings in target/generated-sources." >&2
    exit 1
  fi
done

# conventional-recommended-bump reads the commits since the last release tag.
git fetch --tags --force --quiet origin

CURRENT_VERSION=$(mvn -s "$SETTINGS" help:evaluate -Dexpression=project.version -q -DforceStdout)
RECOMMENDED_BUMP=$(conventional-recommended-bump -p conventionalcommits --quiet || true)
NEXT_VERSION=$(semver "$CURRENT_VERSION" -i "${RECOMMENDED_BUMP:-patch}")

# Same shape as the orb: every run of non-alphanumerics becomes one dash, and
# no trailing dash.
CLEAN_BRANCH_NAME=$(echo "$CIRCLE_BRANCH" | sed -r 's/[^a-z0-9]+/-/gi' | sed -r 's/-$//')
SNAPSHOT_VERSION="${NEXT_VERSION}-${CLEAN_BRANCH_NAME}-SNAPSHOT"

echo "Publishing ${SNAPSHOT_VERSION} to the ${FEED} feed..."
mvn -s "$SETTINGS" versions:set -DgenerateBackupPoms=false -DnewVersion="$SNAPSHOT_VERSION" --no-transfer-progress

# No profile: the jextract profiles would regenerate the bindings of this
# machine alone, and the release profiles sign and publish to Central.
# altDeploymentRepository takes the id::layout::url form that the
# maven-deploy-plugin of the image's Maven (2.7) expects.
mvn deploy -DskipTests -Dskip.validation --update-snapshots --no-transfer-progress -s "$SETTINGS" \
  -DaltDeploymentRepository="azure-artifacts-gravitee-snapshots::default::${FEED_URL}"

# --- Pull request description ---
REPO="${CIRCLE_PROJECT_USERNAME}/${CIRCLE_PROJECT_REPONAME}"
PR_NUMBER=$(gh pr list --repo "$REPO" --head "$CIRCLE_BRANCH" --state open \
  --json number --jq '.[0].number // empty')
if [[ -z "$PR_NUMBER" ]]; then
  echo "No open pull request for ${CIRCLE_BRANCH}: the description is left alone."
  exit 0
fi

# The orb's message, without the link to the feed. Delimited by the same
# placeholders as the orb, so a later run replaces the section instead of
# stacking another one.
VERSION_SECTION="
<!-- Version placeholder -->

---
**Gravitee.io Automatic Deployment**

🚀 A prerelease version of this package has been published on Gravitee's private Azure Artifacts feed, you can:
 - use it directly by updating your project with version: \`${SNAPSHOT_VERSION}\`
<!-- Version placeholder end -->
"

CURRENT_BODY=$(gh api "repos/${REPO}/pulls/${PR_NUMBER}" --jq '.body // ""')
CLEAN_BODY=$(printf '%s' "$CURRENT_BODY" | sed '/Version placeholder -->/,/Version placeholder end -->/d')

gh api -X PATCH "repos/${REPO}/pulls/${PR_NUMBER}" -f body="${CLEAN_BODY}${VERSION_SECTION}" > /dev/null
echo "Listed ${SNAPSHOT_VERSION} in pull request #${PR_NUMBER}."
