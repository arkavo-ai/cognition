#!/bin/zsh
# Build, install, run three times and remove the bench on one connected device.
#   run.sh <device-udid> <team-id> <cases.json> <out.json> <pack-dir>...
set -euo pipefail
here=${0:A:h}
device=$1 team=$2 cases=$3 out=$4
shift 4
build=$(mktemp -d)
installed=
# The app carries held-out game text, so it must come off the device however this script ends.
cleanup() {
  rm -rf $build $here/BenchData $here/SystemOneBench.xcodeproj
  [[ -z $installed ]] || xcrun devicectl device uninstall app --device $device com.arkavo.systemonebench >/dev/null \
    || echo "WARNING: could not remove SystemOneBench from $device; delete it by hand" >&2
}
trap cleanup EXIT
trap 'exit 130' INT TERM

rm -rf $here/BenchData
mkdir -p $here/BenchData/packs
cp $cases $here/BenchData/cases.json
for pack in "$@"; do
  dst=$here/BenchData/packs/${pack:t}
  mkdir -p $dst
  cp $pack/{manifest.json,esc_head.json,vocab.txt} $dst/
  # Compile here: a device app cannot rely on compiling an .mlpackage copied as a plain resource.
  xcrun coremlcompiler compile $pack/*.mlpackage $dst >/dev/null
done

cd $here
xcodegen generate --quiet
xcodebuild -quiet -project SystemOneBench.xcodeproj -scheme SystemOneBench -configuration Release \
  -destination "id=$device" -derivedDataPath $build DEVELOPMENT_TEAM=$team -allowProvisioningUpdates build
installed=1
xcrun devicectl device install app --device $device $build/Build/Products/Release-iphoneos/SystemOneBench.app >/dev/null
for i in 1 2 3; do
  xcrun devicectl device process launch --console --terminate-existing --device $device com.arkavo.systemonebench > $build/log$i || true
  sed -n '/^BENCH_BEGIN/,/^BENCH_END/p' $build/log$i | sed '1d;$d' > $build/run$i.json
  [[ -s $build/run$i.json ]] || { cat $build/log$i; exit 1 }
done
python3 -c 'import json, sys; print(json.dumps({"launches": [json.load(open(p)) for p in sys.argv[1:]]}, indent=2))' $build/run{1,2,3}.json > $out
cat $out
