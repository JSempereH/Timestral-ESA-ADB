#!/bin/sh
# Download and unzip an ESA-ADB mission from Zenodo (record 15237121) into data/raw/.
# Adapted from JSempereH/ESA-ADB-anomaly-detection scripts/download_raw_data.sh +
# unzip_raw_data.sh, adding resume (-C -) and md5 verification.
#
# Usage: scripts/download_mission.sh [1|2|3]   (default 2)
set -eu

MISSION="${1:-2}"
case "$MISSION" in
  1) MD5=9770ad12ed730238f37c42d5c27ab436 ;;
  2) MD5=bfc72012691427d9327eb41f726ce45e ;;
  3) MD5=d63943f09c81378acd9fc5e565ecc66e ;;
  *) echo "mission must be 1, 2 or 3" >&2; exit 1 ;;
esac

mkdir -p data/raw
ZIP="data/raw/ESA-Mission${MISSION}.zip"
URL="https://zenodo.org/records/15237121/files/ESA-Mission${MISSION}.zip?download=1"

if [ -d "data/raw/ESA-Mission${MISSION}" ]; then
  echo "data/raw/ESA-Mission${MISSION} already exists, nothing to do."
  exit 0
fi

echo "Downloading $URL ..."
curl -L --retry 5 -C - "$URL" -o "$ZIP"

echo "Verifying md5..."
echo "$MD5  $ZIP" | md5sum -c -

echo "Unzipping..."
unzip -q -o "$ZIP" -d data/raw
rm "$ZIP"
echo "Done: data/raw/ESA-Mission${MISSION}"
