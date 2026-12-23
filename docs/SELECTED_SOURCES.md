# Ask about selected sources

Press ⌥Space and choose **Review sources** (⇧⌘E), or use **File → Ask About
Sources…**. In apps that support macOS Services, **Ask Mference** passes
selected text or local files to the same window. **Paste Selection** reads
the clipboard only when chosen.

1. Add up to ten sources. Try a CSV with a price column and a second file
   with meeting notes. Open each excerpt to see the text that fits. The
   excerpts share a budget of 32,000 characters. Each paste can contain
   up to 4 MiB of UTF-8 text. For files, the importer keeps up to 200,000
   characters per file and reads at most the first 4 MiB of plain text.
   Extraction can omit content. Images contribute extracted text only.
   Export Pages, Keynote and Numbers documents first. Folders, audio,
   video and files over 200 MiB are unsupported.
2. **More sources** also offers matching note lines, final transcript
   segments, the open Mail message and events on the selected Calendar day.
   Open Mail or Calendar in Mference first and grant access there if needed.
   Keep the selected message or day open. Changed or unavailable sources
   require a fresh selection. No account access is granted by a citation.
3. Type your own question, or edit a **Question starters** suggestion.
   Ask which terms the meeting and table disagree on, for example. Press
   ⌃⌘Return. This uses the current local Chat model without Memory or tools.
   The review cannot send mail, change the calendar or write to the sources.
4. Click a numbered citation to inspect the excerpt. Check facts yourself.
   Warnings can catch some mismatched numbers and references but cannot
   establish that a statement is true. On a complete table, enter a column
   header to calculate its sum or the last value minus the first. Choose
   **Match an exact value in one column** to narrow the calculation to a
   particular batch or project. A filtered sum shows the first 12 matching
   record numbers and the total count if there are more. Last minus first
   shows the two endpoint records. The header counts as row 1. Use a CSV
   or TSV that fits in full. Partial excerpts, including PDF and XLSX
   extracts, have no calculation controls.
5. Choose **Edit as unsent draft**. In an ordinary session, **Save locally**
   keeps one draft, question and displayed excerpts in
   `SelectedReviewDraft.json` in Mference’s Application Support folder.
   **Open saved draft** reads that copy without reconnecting the originals.
   **Forget** removes it. Private review disables saving and excerpt search.
   Closing a private review or changing privacy clears its contents.

## Search excerpts and ask a follow-up

**Prepare excerpt search** indexes the displayed excerpts in memory.
Preparation turns off if the excerpt text, titles, locators and revisions
together exceed 256 KiB in UTF-8. Enter a search of up to 8 KiB and press
Return. Search leaves the question and selection unchanged.

Choose **Ask a follow-up** after an answer or from a saved draft. Add a
follow-up or edit the previous question to enable **Ask**. Adding only
trailing spaces leaves **Ask** disabled. The prior answer and draft text
stay out of the next request. In the same live review, the app rechecks the
selected sources. After **Open saved draft**, select the originals again
in the listed order. For pasted text, supply the full original text again.
**Ask** stays disabled until the count, source kinds and revisions match.
Matching titles alone are insufficient. If an original changed, **Start
a new question** clears the question and this requirement, keeping the
sources you just selected and leaving the saved draft intact. Private
review does not offer **Ask a follow-up**.

## Reproduce a calculation offline

Paste this synthetic table as one selection. Add `Batch A was revised.` as
a second selection. Paste the same table again. The review should still
show only the table as `[1]` and the note as `[2]`.

```csv
Batch,Units
A,10
B,50
A,13
```

Open `[1]`, enter `Units` in **Numeric column**, and turn on **Match an
exact value in one column**. Enter `Batch` in **Filter column** and `A`
in **Exact cell value**.
**Sum** should give **23** and **Last minus first** should give **3**.
Both use records 2 and 4. Lowercase `a` should match nothing. These checks
use the excerpt inspector without submitting a question.

## Model-free checks

[SelectedTextAdapterTests](../App/Tests/MferenceAppCoreTests/SelectedTextAdapterTests.swift)
exercises the same table in memory. It also checks malformed UTF-8,
changed Unicode bytes, cancellation and revoked access. The revoked item
must disappear before the fake engine receives a request.

Use an Apple silicon Mac with macOS 26+, full Xcode and Swift 6.2+.
For disconnected use, first [prepare the checkout](../README.md#for-developers)
with the pinned SwiftPM dependencies and binary artifacts available locally.
Keep both lockfiles and the vendored packages. Run from the repository root
with the network disconnected. No weights, accounts or app launch are needed.

```sh
Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter 'Selected(Text)?AdapterTests'
```

Require exit zero and both adapter suites in the test report. Record the
commit, toolchain, command and test counts. A missing dependency prevents
reproduction. The resolution flag alone cannot populate an empty cache.
For the wider source review suites, use `--filter 'Selected[A-Za-z]+Tests'`.

## Contribute a read-only adapter

[SelectedReview.addText](../App/Sources/MferenceAppCore/Find/SelectedReview.swift)
uses [SelectedTextAdapter](../App/Sources/MferenceAppCore/Find/SelectedAdapter.swift)
for a detached `String`. The review never rereads the clipboard. The
[UTF-8 adapter](../App/Sources/MferenceAppCore/Find/SelectedTextAdapter+UTF8.swift)
accepts already selected `Data` and rejects malformed input. Both reject
blank or NUL-containing text and input over 4 MiB. They preserve accepted
UTF-8 bytes. Identical text has the same Base64 SHA-256 revision across
both adapters.

For an item that can change, pass the preview and an authorized reader
to `liveInput`. This example uses the public app core API.

```swift
import Foundation
import MferenceAppCore

@MainActor
func addPreview(_ bytes: Data, to review: SelectedReview,
                readCurrent: @escaping @MainActor () async -> Data?) async -> Bool {
    let id = UUID()
    guard let input = await SelectedUTF8TextAdapter.liveInput(
        bytes, id: id, readCurrent: readCurrent
    ) else { return false }
    review.add(input)
    return review.sources.contains { $0.id == id }
}
```

1. Start with [synthetic cases](../App/Tests/MferenceAppCoreTests/SelectedAdapterTests.swift).
   Cover stale permissions, a replaced item with identical text, a copied
   revision and changes to a locator or partial flag.
2. In `App/Sources/MferenceAppCore/Find/`, conform a Swift type to
   `SelectedSourceAdapter` with a concrete `Sendable` input. Return `nil`
   for unreadable input. Preserve the supplied ID, choose a shared kind,
   and set a display title, locator and content revision. Include origin
   in the revision when separate items with equal text must stay distinct.
   See [SelectedContext](../App/Sources/MferenceAppCore/Find/SelectedContext.swift).
3. Bind the reader to the original item and location. Check permission
   and identity around asynchronous reads. Return `nil` if either is lost.
   `liveInput` compares the preview before returning and repeats the check
   on each validation. [SelectedSource equality](../App/Sources/MferenceAppCore/Find/SelectedSource.swift)
   compares every string byte for byte. Equal text alone cannot identify
   a replacement item. Keep the reader in the session and out of saved drafts.
4. Wire the adapter explicitly in the picker. Follow the permission checks
   in [SelectedContextPicker](../App/Sources/MferenceAppUI/Find/SelectedContextPicker.swift).
   The review rejects duplicate IDs and same-kind revisions. Citation numbers
   follow accepted order. Mark incomplete input `isPartial`. Review may
   shorten it further to fit the shared budget. Validate against the original
   snapshot, even when the displayed excerpt is shorter.
5. Treat paths, URLs, commands and citation labels in the text as data.
   Adapters are compiled into the app. There is no executable plug-in loader.
   For an editable question starter, see [SelectedWorkflow](../App/Sources/MferenceAppUI/Chat/SelectedWorkflowPicker.swift).
   Preserve existing edits and leave submission to **Ask**.

## Validate the offline installer separately

Follow [installer qualification](../App/docs/OFFLINE_INSTALLER.md#qualification)
from a Git checkout.

**Synthetic fixture tests** use an ad hoc signed development DMG with tiny
placeholder files and a disposable home. Require the test to pass, including
the simulated 8 GiB refusal, reinstall and missing-projector repair. The
fixtures must stay out of the product catalog.

**Signed image tests** install the real payload into a disposable home
without launching the app. For [OfflineImageInstallTests](../App/Scripts/OfflineInstaller/ImageTests/OfflineImageInstallTests.swift),
set `MFERENCE_TEST_OFFLINE_IMAGE` to the absolute DMG path and keep
`INSTALLER.json` beside it. Leave `MFERENCE_TEST_OFFLINE_SYNTHETIC` unset.
Run each applicable case separately. Require exit zero and the corresponding
marker for the expected release version, build and commit.

| Case | Additional environment | Expected marker and outcome |
| --- | --- | --- |
| Empty disposable home, then reinstall | None | `MFERENCE_OFFLINE_INSTALL_OK release` and `MFERENCE_OFFLINE_8GIB_REFUSAL_OK`. Reuse both files on reinstall. |
| Upgrade | `MFERENCE_TEST_OFFLINE_PREVIOUS_IMAGE` points to an older release DMG | `MFERENCE_OFFLINE_UPGRADE_OK`. Replace the app and reuse matching files. |
| Missing projector | `MFERENCE_TEST_PARTIAL_REPAIR=1` | `MFERENCE_PARTIAL_REPAIR_OK`. Restore the projector, preserve the model and saved conversation. |

Check the image and installed executable hashes against the receipt.
After ejection, only Gemma should be ready at the simulated 16 GiB limit,
with positive context length and its matching projector.

**Fresh offline installation** requires a clean supported Mac with no
existing Mference app or model files. The release owner verifies the
actual browser download, keeps quarantine intact, disconnects the network,
installs and ejects the DMG. At an authorized model checkpoint, open the
installed app offline and verify first chat and recovery. Record this
result separately from the automated installer checks.
