#!/usr/bin/env bash
# Run on a clean macOS runner after the app tests. Offstage uses XcodeGen
# 2.46.0 and launches the product itself, outside Xcode.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 https://github.com/yonaskolb/XcodeGen/releases/download/2.46.0/xcodegen.zip -o "$tmp/xcodegen.zip"
echo "4d9e34b62172d645eed6457cac13fc222569974098ef4ee9c3368bedf0196806  $tmp/xcodegen.zip" | shasum -a 256 -c -
unzip -q "$tmp/xcodegen.zip" -d "$tmp"

ruby -ryaml -e '
  config = YAML.safe_load(File.read(".offstage.yml"))
  app = config.fetch("app")
  abort "Expected a Mac review" unless app.fetch("platform") == "macos"
  config.fetch("flows").each do |flow|
    paths = flow.fetch("paths")
    unless paths.include?("App/Fixtures/UIHarness/default/harness.json")
      abort "Shared fixture does not select #{flow.fetch("name")}"
    end
    paths.each do |path|
      abort "Missing Offstage path: #{path}" unless File.exist?(path)
    end
  end
  puts app.fetch("xcodegen"), app.fetch("scheme")
' > "$tmp/target"
spec=$(head -1 "$tmp/target")
scheme=$(tail -1 "$tmp/target")
"$tmp/xcodegen/bin/xcodegen" generate --spec "$spec"
xcodebuild -project "$(dirname "$spec")/MferenceHarness.xcodeproj" -scheme "$scheme" \
    -configuration Debug -destination 'platform=macOS,arch=arm64' -derivedDataPath "$tmp/build" \
    CODE_SIGNING_ALLOWED=NO build

app="$tmp/build/Build/Products/Debug/MferenceHarness.app"
plist="$app/Contents/Info.plist"
codesign --verify --strict "$app"
[[ $(plutil -extract CFBundleIdentifier raw "$plist") == ai.mference.app.uiharness ]]
[[ $(plutil -extract LSEnvironment.MFERENCE_UI_HARNESS raw "$plist") == "$(pwd -P)/App/Fixtures/UIHarness/default" ]]
[[ $(plutil -extract LSEnvironment.HOME raw "$plist") == "$(pwd -P)/App/build/ui-harness/home" ]]
[[ ! -e App/build/ui-harness/harness.log ]]
