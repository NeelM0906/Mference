# Add a read-only source to Find

Use [SelectedTextAdapter](../App/Sources/MferenceAppCore/Find/SelectedAdapter.swift)
as the reference implementation. Each adapter converts one value the person
explicitly selected into one shared `MferenceAppCore.SelectedSource` snapshot.
The app calls compiled Swift code directly. There is no plug-in loader.

## Follow the plain text path

In the Find UI (`App/Sources/MferenceAppUI/Find/`), assign a UUID per
selection and pass the full string from the text field to the core adapter.
Keep the field available for correction on failure.

```swift
guard let source = SelectedTextAdapter.source(text, id: selectionID) else { return }
sources.append(source)
```

Pass that same array to the question and source review paths. The first
element supplies `[1]`, the second supplies `[2]`, and so on. Two selections
can have identical bytes and different IDs. Never sort or merge by revision,
or infer citations from labels inside the text.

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
4. Call the new adapter explicitly from the selection handler and append
   successful snapshots through the same path. Keep writes, tool execution
   and changes to permissions outside the adapter.

From the repository root, with the shared type integrated, run the model-free
suite using the [serial test runner](../Scripts/test.sh).

```bash
Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter SelectedAdapterTests
```
