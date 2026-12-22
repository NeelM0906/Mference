# Compare a meeting with a pricing sheet

Cedar is a scripted regression fixture in debug builds of Find. To work with
your own documents, use [Review sources](SELECTED_SOURCES.md). Mference contributors wrote the fictional
transcript and CSV for this example. Both live in [PricingExample.swift](../App/Sources/MferenceAppCore/Find/PricingExample.swift).
The example uses no accounts, model weights or personal files.

At 12:34 in the December 10 meeting, the team agreed on $120 per seat. Row 3
of the December 12 sheet lists $150. Its effective date is blank. Ask which
price governs and request the date. The $99 and January 1 date in row 2 belong
to Birch. Neither belongs in the Cedar reply.

## Try the scripted review

1. In a debug build, press ⌥Space and choose **Pricing fixture**.
   Find can stay off. The example has one fixed question.
2. Read the meeting and sheet before including each with ⌃⌘1 and ⌃⌘2.
   Press ⌃⌘Return to compare. Inspect each price to see its source.
   The sheet is $30 higher per seat. Neither date decides which price governs.
3. Try the sheet price (⇧⌘2), then switch to the meeting price (⇧⌘1).
   In the unsent reply, change $120 to $1200 and look for the price warning.
   Correct it and add a request for confirmation. The warning checks dollar
   amounts only. Review any other edits yourself.
4. Save locally with ⌘S. Saving keeps one draft with both excerpts in
   `PricingExampleDraft.json` under Mference’s Application Support folder.
   Quit and reopen Mference, return to the example and choose **Reopen draft**.
   Check the edit and both citations.
5. Choose **Revoke access** on the sheet, then **Reopen draft** again.
   The simulated revocation lasts for the current example session.
   The saved copy is read-only. **Restore example access** makes the
   bundled row available for selection again.
6. **Forget draft** deletes the saved example and excerpts after confirmation.
   In a private chat, the example has no archive access and discards the
   private edit on exit. Escape returns to Find.

The example never submits a Chat request. It does not consult saved Memory
or tools, including when edited or reopened. Private mode alone would not
provide this guarantee in an ordinary chat. The bundled transcript carries
a segment ID and start time. The sheet carries a stable attachment ID,
logical row and exact key. Changed identities, revisions or excerpt bytes
leave only a saved copy, with no link to a live source.

The reply has no recipient, send action or account connection. Choosing a
price only changes the proposed text. To check keyboard and VoiceOver
behavior, listen for each source name, date, price and selection state,
cancel a replacement, and check that focus returns to the Find field.

## Reproduce an ambiguous lookup

From the repository root on macOS 26 with Swift 6.2 or later, run the
[fixture tests](../App/Tests/MferenceAppCoreTests/PricingExampleTests.swift)
and [draft walkthrough](../App/Tests/MferenceAppCoreTests/PricingFlowTests.swift).

```sh
Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter 'Pricing(Example|Flow|DraftStore|ReviewView|Panel)Tests'
```

Set `MFERENCE_SNAPSHOT_DIR` to an empty local folder to keep the synthetic
window captures. SwiftPM may fetch the pinned package dependencies on first use. The tests
need no model download or GPU inference. In
`ambiguousOrIncompleteSheetsDoNotSupplyEvidence`, a second Cedar row changes
the lookup result to `nil`. A passing test confirms that the adapter refuses
to pick a winner.

## Try a different row

Add a case to `PricingExampleTests` using the existing `sheet` helper.

```swift
@Test func cedarHasAnEffectiveDate() throws {
    let table = sheet("BIRCH-2,$99,2027-01-01\nCEDAR-1,$140.25,2027-02-01")
    let source = try #require(PricingExample.row(in: table))
    #expect(source.locator == "Row 3")
    #expect(source.cents == 14_025)
    #expect(source.effectiveDate == "2027-02-01")
}
```

The read-only adapter takes a complete, unquoted CSV in a `ChatAttachment`.
It uses [identifierRows](../App/Sources/MferenceAppCore/Chat/TableIdentifiers.swift)
to check the full table, including at least two records and a unique code
column. Keep the header exactly `Plan,USD per seat,Effective date`. Prices
use a dollar sign and either whole dollars or two decimal places. Missing or
invalid values stay unknown. The quote contains only the header and the
selected row. A new revision lets the review distinguish a saved excerpt
from a changed sheet.

For a new bundled example, supply its own source date, lookup code and
meeting decision. Keep the same two [PricingSource](../App/Sources/MferenceAppCore/Find/PricingSource.swift)
slots and add a test for a missing or conflicting record. A bundled excerpt
grants no access to live files or notes.
