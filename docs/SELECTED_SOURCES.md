# Ask about selected sources

Press ⌥Space and choose **Review sources** (⇧⌘E), or use **File → Ask About
Sources…**. In apps that support macOS Services, **Ask Mference** passes
selected text or local files to the same window. **Paste Selection** reads
the clipboard only when chosen.

1. Add up to ten sources. Try a CSV with a price column and a second file
   with meeting notes. Open each excerpt to see the text that fits. The
   shared budget is 32,000 characters across the selection. File extraction
   can shorten or omit content. Images contribute extracted text only.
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
   particular batch or project. The result lists matching record numbers,
   counting the header as row 1. Export a complete CSV or TSV for this
   check. The calculator refuses partial text, including PDF and XLSX extracts.
5. Choose **Edit as unsent draft**. In an ordinary session, **Save locally**
   keeps one draft, question and displayed excerpts in
   `SelectedReviewDraft.json` in Mference’s Application Support folder.
   **Open saved draft** reads that copy without reconnecting the originals.
   **Forget** removes it. Private review disables saving and excerpt search.
   Closing a private review or changing privacy clears its contents.

**Prepare excerpt search** is optional. It indexes this window’s excerpts
in memory. Type a term and press Return to find matching excerpts. Search
does not add material to the question or read other documents.

## Add a read-only source

Use [SelectedTextAdapter](../App/Sources/MferenceAppCore/Find/SelectedAdapter.swift)
as the reference implementation. Each adapter converts one value the person
explicitly selected into one shared `MferenceAppCore.SelectedSource` snapshot.
The app calls compiled Swift code directly. There is no plug-in loader.

## Follow the plain text path

In [SelectedReview](../App/Sources/MferenceAppCore/Find/SelectedReview.swift),
the text is a value the person deliberately supplied. It has no ongoing
connection to an app or clipboard.

```swift
review.addText(text)
```

The first accepted source supplies `[1]`, the second supplies `[2]`, and
so on. The review rejects duplicate IDs and duplicate revisions of a given
kind. Never infer citations from labels inside the text.

The adapter rejects blank or NUL-containing input. It preserves all other
UTF-8 bytes, including indentation, line endings and Unicode composition.
`Full selection` describes the supplied text alone. Paths, URLs and commands
inside it are untrusted content and grant no access.

For reuse, call `SelectedTextAdapter.matches(snapshot, input: text, id: selectionID)`
with the independently held selection and ID. It checks identity, kind,
completeness and every string's UTF-8 bytes. The revision is the Base64
encoding of SHA-256 over the selected UTF-8 bytes. A digest alone cannot
establish provenance. If the selection is unavailable or changed, ask for
a new selection before claiming a current match.

## Contribute another adapter

1. Start with synthetic cases in [SelectedAdapterTests](../App/Tests/MferenceAppCoreTests/SelectedAdapterTests.swift).
   Cover missing input, literal link-like content, a changed locator, and a
   byte change with a copied revision.
2. In `App/Sources/MferenceAppCore/Find/`, conform a Swift type to
   `SelectedSourceAdapter`. Give `source(_:id:)` a concrete, `Sendable` input
   containing only the already authorized selection. Keep reads and permission
   requests in the originating picker or service.
3. Return `nil` for unusable input. Otherwise preserve the ID, choose the
   appropriate shared kind, supply a display title and locator, and bind the
   revision to the selected content. Mark incomplete extracts with
   `isPartial`. Never turn a locator into a live link.
4. For a live reference, use `review.add(SelectedInput(source: snapshot) { … })`.
   The closure must check current permission and reproduce the selection
   using its original ID, original location and exact bytes. Fail closed
   if unavailable. See [SelectedContextPicker](../App/Sources/MferenceAppUI/Find/SelectedContextPicker.swift).
5. To suggest a reusable question, add a case and editable text to
   [SelectedWorkflow](../App/Sources/MferenceAppUI/Chat/SelectedWorkflowPicker.swift).
   Test replacing a starter without losing user edits. Only **Ask** submits.

From the repository root, with the shared type integrated, run the model-free
suite using the [serial test runner](../Scripts/test.sh).

```bash
Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter 'Selected[A-Za-z]+Tests'
```
