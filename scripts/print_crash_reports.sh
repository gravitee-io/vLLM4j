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
# Prints what a test JVM that died natively left behind, in a few dozen lines.
# A dead fork leaves surefire with nothing better than "Error occurred in
# starting fork" or "The forked VM terminated without properly saying
# goodbye"; the reason is in one of these:
#
#   - the .dumpstream files: whatever native code (CPython, MLX, Metal,
#     torch) wrote to the fork's stdout, which is surefire's channel, such
#     as "libc++abi: terminating" or "Fatal Python error";
#   - hs_err_pid*.log: HotSpot's report of a signal it caught (SIGSEGV...);
#   - the macOS .ips crash report of a process killed by a signal HotSpot
#     does not catch (SIGABRT...), with the crashed thread's native frames.
#
# Usage: print_crash_reports.sh [project dir]   (defaults to the current one)
#

cd "${1:-.}" || exit 0
shopt -s nullglob

echo
echo "================ crash reports ================"

for f in target/surefire-reports/*.dumpstream; do
  echo "---- ${f##*/}: last native lines that look like an error"
  sed -n 's/.*Stream .\(.*\).\.$/\1/p' "$f" \
    | grep -E -i 'fatal|abort|terminat|signal|segmentation|assert|exception|error|traceback' \
    | grep -v -E 'Repository Not Found|retrying|401 Client Error' \
    | tail -n 25
  echo "---- ${f##*/}: last native lines"
  sed -n 's/.*Stream .\(.*\).\.$/\1/p' "$f" | tail -n 10
done

for f in hs_err_pid*.log; do
  echo "---- $f"
  grep -E -A2 '^# (SIG|Problematic frame|Internal Error)|^#  [A-Z]' "$f" | head -n 20
  sed -n '/^Native frames:/,/^$/p' "$f" | head -n 25
done

for f in "$HOME"/Library/Logs/DiagnosticReports/java*.ips /Library/Logs/DiagnosticReports/java*.ips; do
  echo "---- ${f##*/}"
  # Line 1 is a JSON header, the rest one JSON document.
  tail -n +2 "$f" | python3 -c '
import json, sys
r = json.load(sys.stdin)
images = r.get("usedImages", [])

def where(entry):
    i = entry.get("imageIndex", -1)
    image = images[i].get("name", "?") if 0 <= i < len(images) else "?"
    return image + " " + entry.get("symbol", hex(entry.get("imageOffset", 0)))

print("captured:", r.get("captureTime"), "launched:", r.get("procLaunch"))
print("exception:", r.get("exception"))
print("termination:", r.get("termination"))
for m in r.get("asi", {}).values():
    print("abort message:", m)
threads = r.get("threads", [])
index = r.get("faultingThread")
if index is None or index >= len(threads):
    index = next((i for i, t in enumerate(threads) if t.get("triggered")), 0)
thread = threads[index] if threads else {}
# A Java thread is named "Java: <name>"; an unnamed one was started natively.
print("crashed thread:", index, "of", len(threads), repr(thread.get("name") or thread.get("queue") or ""))
frames = thread.get("frames", [])
for fr in frames[:30]:
    print("  ", where(fr))
if not frames:
    state = thread.get("threadState", {})
    for reg in ("pc", "lr"):
        v = state.get(reg, {})
        print("  ", reg, hex(v.get("value", 0)), v.get("symbol", ""))
    for fr in r.get("lastExceptionBacktrace", [])[:30]:
        print("   backtrace:", where(fr))
' 2>&1 | head -n 50
done

echo "================================================"
exit 0
