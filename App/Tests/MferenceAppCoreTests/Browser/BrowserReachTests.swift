import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// An action does what a person at the page could do, at the place where they
/// would do it: no less on pages as they are really written, and no more.
@MainActor
@Suite struct BrowserReachTests {
    static func run(_ action: (Int) -> BrowserAction, on name: String? = nil, _ html: String, then change: String = "") async throws -> (BrowserActionOutcome.Result, BrowserTestPage) {
        let page = try await BrowserTestPage.showing(html)
        for _ in 0..<50 where try await page.asPage("return [...document.querySelectorAll('iframe')].every(f => f.contentDocument?.querySelector('button, input'))") as? Bool == false {
            try await Task.sleep(for: .milliseconds(20))
        }
        let controls = try await BrowserPageReader().read(page.webView).controls
        let control = try #require(controls.first { name == nil || $0.name == name }, "\(controls.map(\.name)) in \(html)")
        if !change.isEmpty { try await page.asPage(change + "; return 1") }
        return (try await BrowserPageActions.run(action(control.number), in: page.webView).result, page)
    }

    static func value(_ page: BrowserTestPage, _ script: String) async throws -> String { try await page.asPage("return String(\(script))") as? String ?? "" }
    private func run(_ action: (Int) -> BrowserAction, on name: String? = nil, _ html: String, then change: String = "") async throws -> (BrowserActionOutcome.Result, BrowserTestPage) {
        try await Self.run(action, on: name, html, then: change)
    }
    private func value(_ page: BrowserTestPage, _ script: String) async throws -> String { try await Self.value(page, script) }

    // MARK: Out of reach

    nonisolated static let covers = ["document.querySelector('dialog').showModal()", "document.body.insertAdjacentHTML('beforeend', '<div style=\"position:fixed;inset:0;background:white\">Wait</div>')",
                                     "place.inert = true", "place.style.cssText = 'position:absolute;left:-9999px'"]

    @Test(arguments: covers) func whatIsOutOfReachIsNeitherFilledInNorChosen(_ change: String) async throws {
        let html = "<div id='place'><input aria-label='Name'><select aria-label='Size'><option>Small</option><option>Large</option></select><div contenteditable='true' aria-label='Note'>old</div></div><dialog>Wait</dialog>"
        for (name, action) in [("Name", { .type($0, "Ada") }), ("Size", { .choose($0, "Large") }), ("Note", { .type($0, "new") })] as [(String, (Int) -> BrowserAction)] {
            let (result, page) = try await run(action, on: name, html, then: change)
            #expect(result == .covered || result == .gone, "\(name): \(change)")
            #expect(try await value(page, "document.querySelector('input').value + document.querySelector('select').value + document.querySelector('[contenteditable]').textContent") == "Smallold", "\(name): \(change)")
        }
    }

    /// The page around a frame lies over it.
    @Test(arguments: covers.dropLast(1)) func aFrameUnderADialogIsOutOfReach(_ change: String) async throws {
        let html = "<div id='place'><iframe width='300' height='100' srcdoc=\"<button onclick='this.textContent = `pressed`'>Go</button><input aria-label='Name'>\"></iframe></div><dialog>Wait</dialog>"
        for (name, action) in [("Go", { .click($0) }), ("Name", { .type($0, "Ada") })] as [(String, (Int) -> BrowserAction)] {
            #expect(try await run(action, on: name, html).0 == .done, "\(name) in reach")
            let (result, page) = try await run(action, on: name, html, then: change)
            #expect(result == .covered, "\(name): \(change)")
            #expect(try await value(page, "frames[0].document.querySelector('button').textContent + frames[0].document.querySelector('input').value") == "Go")
        }
    }

    // MARK: Ordinary controls

    /// `done` when the press did what it does for a person.
    nonisolated static let ordinary: [(String, String, String)] = [
        ("link over two lines", "<div style='width:210px;font:16px sans-serif'>Please read all of it, then <a href='#read'>our terms</a> first</div>", "location.hash === '#read'"),
        ("button with words in a slot", "<my-b><span>Save</span></my-b><script>document.querySelector('my-b').attachShadow({mode:'open'}).innerHTML = '<button><slot></slot></button>'; document.querySelector('my-b').shadowRoot.querySelector('button').onclick = () => { document.title = 'saved' }</script>",
         "document.title === 'saved'"),
        ("box off the page with a label", "<input type='checkbox' id='a' style='position:absolute;left:-9999px'><label for='a'>Gift wrap</label>", "document.getElementById('a').checked"),
        ("box drawn over with a picture", "<span style='cursor:pointer;position:relative;display:inline-block;width:24px;height:24px'><input type='checkbox' style='opacity:0;position:absolute;inset:0;margin:0;width:100%;height:100%'><svg width='24' height='24'></svg></span>",
         "document.querySelector('input').checked"),
        ("tab with a link in it", "<ul role='tablist'><li role='tab' tabindex='0'><a href='#two'>Reviews</a></li></ul>", "location.hash === '#two'"),
        ("menu item with a link in it", "<ul role='menu'><li role='menuitem' tabindex='0'><a href='#' onclick=\"document.title = 'chosen'; return false\">Rename</a></li></ul>", "document.title === 'chosen'"),
        ("box whose label holds a link", "<label><input type='checkbox' style='position:absolute;opacity:0;width:1px;height:1px'>I have read the <a href='#terms'>terms</a> of this shop and like them</label>", "document.querySelector('input').checked && location.hash === ''"),
        ("button in a dialog that closes on presses beside it", "<dialog id='d'><button onclick=\"document.title = 'pressed'\">Next step</button></dialog><script>d.showModal(); d.onclick = e => { const b = d.getBoundingClientRect(); if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) d.close(); }</script>",
         "document.title === 'pressed' && d.open"),
        ("picture in a button", "<button aria-label='Close' onclick=\"document.title = 'closed'\"><svg width='30' height='30'><path d='M0 0h30v30H0z'/></svg></button>", "document.title === 'closed'"),
        ("button far down the page", "<div style='height:5000px'></div><button onclick=\"document.title = 'pressed'\">More</button>", "document.title === 'pressed'"),
        ("button in something fixed inside a clipped box", "<div style='overflow:hidden;height:40px'><div style='position:fixed;top:200px'><button onclick=\"document.title = 'pressed'\">OK</button></div></div>", "document.title === 'pressed'"),
        ("menu that hangs out of its bar", "<div style='overflow:hidden;height:30px;background:silver'><div style='display:inline-block'>Shop<div style='position:absolute;top:60px'><a href='#kettles'>Kettles</a></div></div></div>", "location.hash === '#kettles'"),
        ("dialog written inside a clipped card", "<div style='overflow:hidden;height:20px'><dialog id='d'><button onclick=\"document.title = 'pressed'\">Yes</button></dialog></div><script>d.showModal()</script>", "document.title === 'pressed'"),
        ("menu in the top layer", "<div style='overflow:auto;height:20px'><div popover id='p'><button onclick=\"document.title = 'pressed'\">Rename</button></div></div><script>p.showPopover()</script>", "document.title === 'pressed'"),
        ("button that sends its form", "<form onsubmit=\"document.title = 'sent'; return false\"><button><b>Send</b></button></form>", "document.title === 'sent'"),
    ]

    @Test(arguments: ordinary.indices) func anOrdinaryControlIsPressedWhereAPersonWould(_ index: Int) async throws {
        let (what, html, worked) = Self.ordinary[index], (result, page) = try await run({ .click($0) }, html)
        #expect(result == .done, "\(what)")
        try await Task.sleep(for: .milliseconds(50))
        #expect(try await value(page, worked) == "true", "\(what)")
    }

    /// Only what was numbered is pressed, never another thing drawn in it: the page's title then says what was.
    nonisolated static let nested: [(String, String, String, String)] = [
        ("card with a button in it", "Blue kettle", "<a href='#open' aria-label='Blue kettle'><img alt='' width='200' height='100'><button onclick=\"event.preventDefault(); event.stopPropagation(); document.title += ' cart'\">Add to cart</button></a>", "#open"),
        ("photo with a delete button", "Open photo", "<div role='button' tabindex='0' aria-label='Open photo' onclick=\"document.title += ' photo'\"><button onclick=\"event.stopPropagation(); document.title += ' deleted'\">Delete</button></div>", " photo"),
        ("card with an icon button in its middle", "Report", "<div role='button' tabindex='0' style='width:300px;height:90px;position:relative' onclick=\"document.title += ' report'\">Report<button style='position:absolute;inset:20px 80px' onclick=\"event.stopPropagation(); document.title += ' deleted'\"><svg width='20' height='20'></svg></button></div>", " report"),
        ("open branch of a tree", "Projects", "<ul role='tree'><li role='treeitem' aria-expanded='true' aria-label='Projects' tabindex='0' onclick=\"document.title += ' ' + event.target.closest('[role=treeitem]').firstChild.data.trim()\">Projects<ul role='group'>\(["One", "Two", "Three", "Four"].map { "<li role='treeitem' tabindex='-1'>\($0)</li>" }.joined())</ul></li></ul>", " Projects"),
        ("tab with a cross to close it", "Doc", "<ul role='tablist'><li role='tab' aria-label='Doc' tabindex='0' style='width:120px'><a href='#open' style='float:left'>Doc</a><span style='float:right;padding:0 30px;cursor:pointer' onclick=\"event.stopPropagation(); document.title += ' closed'\">×</span></li></ul>", "#open"),
        ("file with a bin", "Notes.txt", "<ul role='listbox'><li role='option' aria-label='Notes.txt' tabindex='0' style='width:140px'><a href='#open'>Notes.txt</a><i style='display:inline-block;width:70px;height:20px;cursor:pointer' onclick=\"event.stopPropagation(); document.title += ' binned'\"></i></li></ul>", "#open"),
        ("row whose words are a dead link", "Oslo", "<ul role='listbox'><li role='option' tabindex='0' onclick=\"document.title += ' chosen'\"><a style='pointer-events:none' href='#x'>Oslo</a></li></ul>", " chosen"),
        ("tab with a count", "Reviews 12", "<ul role='tablist'><li role='tab' tabindex='0'><a href='#open'>Reviews</a> <span>12</span></li></ul>", "#open"),
        ("menu item with a picture and a link", "Rename", "<ul role='menu'><li role='menuitem' aria-label='Rename' tabindex='0'><svg width='16' height='16'></svg><a href='#open'>Rename</a></li></ul>", "#open"),
        ("row with a box of its own", "Ada Lovelace", "<table><tr style='cursor:pointer' onclick=\"document.title += ' opened'\"><td><span><input type='checkbox' onclick='event.stopPropagation()' onchange=\"document.title += ' ticked'\" style='opacity:0;position:absolute'></span></td><td>Ada Lovelace</td></tr></table>", " opened"),
        ("tab with a link that closes it", "Report x", "<div role='tablist'><div role='tab' tabindex='0' onclick=\"document.title += ' shown'\">Report <a href='#' onclick=\"event.stopPropagation(); document.title += ' closed'; return false\">x</a></div></div>", " shown"),
        ("menu with a hidden link under it", "File", "<div role='menubar'><div role='menuitem' tabindex='0' onclick=\"document.title += ' menu'\">File<ul style='display:none'><a href='#quit'>Quit</a></ul></div></div>", " menu"),
    ]

    @Test(arguments: nested.indices) func onlyWhatWasNumberedIsPressed(_ index: Int) async throws {
        let (what, name, html, happened) = Self.nested[index], (result, page) = try await run({ .click($0) }, on: name, html, then: "document.title = ''")
        #expect(result == .done, "\(what)")
        try await Task.sleep(for: .milliseconds(50))
        #expect(try await value(page, "document.title.trim() ? ' ' + document.title.trim() + location.hash : location.hash") == happened, "\(what)")
    }

    @Test func aBoxWhoseLabelIsOnlyALinkIsTicked() async throws {
        let (result, page) = try await run({ .click($0) }, on: "Terms and conditions", "<label><input type='checkbox' style='position:absolute;opacity:0;width:1px;height:1px'><a href='#terms'>Terms and conditions</a></label>")
        #expect(result == .done)
        #expect(try await value(page, "document.querySelector('input').checked + location.hash") == "true")
    }

    /// What a page draws over its own field is part of the field, not something in front of it.
    @Test(arguments: [
        "<div style='position:relative;width:200px;height:30px'><input aria-label='City' style='width:200px;height:30px'><span style='position:absolute;inset:0;background:white'>Oslo</span></div>",
        "<div style='position:relative;width:200px;height:30px'><input aria-label='City' style='width:200px;height:30px'><div style='position:absolute;inset:0'>Where to?</div></div>",
        "<input aria-label='City' style='width:200px'><ul style='position:absolute;top:0;left:0;width:300px;height:200px;background:white;margin:0'><li>Oslo</li><li>Bergen</li></ul>",
        "<div style='pointer-events:none'><input aria-label='City'></div>",
        "<style>.f::after { content: ''; position: absolute; inset: 0 }</style><div class='f' style='position:relative;width:200px;height:30px'><input aria-label='City' style='width:200px;height:30px'></div>",
        "<div style='overflow-x:auto;height:20px'><div style='position:fixed;top:100px;left:50px'><input aria-label='City'></div></div>",
        "<iframe width='300' height='60' srcdoc=\"<div style='position:relative;width:200px;height:40px'><input aria-label='City' style='width:200px;height:40px'><span style='position:absolute;inset:0'>Oslo</span></div>\"></iframe>",
        "<iframe width='300' height='100' style='transform:scale(0.5);transform-origin:0 0' srcdoc=\"<div style='height:60px'></div><input aria-label='City'>\"></iframe>",
    ]) func aFieldDrawnOverByItsOwnPageTakesText(_ html: String) async throws {
        #expect(try await run({ .type($0, "Bergen") }, on: "City", html).0 == .done)
    }

    @Test func aMenuDrawnAnewOverTheRealOneIsStillChosenFrom() async throws {
        let html = "<div style='position:relative;width:200px;height:30px'><select aria-label='Size' style='width:200px;height:30px'><option>Small</option><option>Large</option></select><div style='position:absolute;inset:0;background:white'>Small</div></div>"
        let (result, page) = try await run({ .choose($0, "Large") }, on: "Size", html)
        #expect(result == .done)
        #expect(try await value(page, "document.querySelector('select').value") == "Large")
    }

    /// The middle of a card can be another button's place.
    @Test func aPressOnACardIsNotOneOnTheButtonInIt() async throws {
        let html = "<div role='button' tabindex='0' aria-label='Open the note' style='width:300px;height:90px;position:relative' onclick=\"document.title += 'open '\">Note<button style='position:absolute;inset:30px 100px' onclick=\"event.stopPropagation(); document.title += 'deleted '\">Delete</button></div>"
        let (result, page) = try await run({ .click($0) }, on: "Open the note", html, then: "document.title = ''")
        #expect(result == .done)
        #expect(try await value(page, "document.title") == "open")
    }

    @Test func aControlThatSaysItIsOffIsNotPressed() async throws {
        let (result, page) = try await run({ .click($0) }, "<button aria-disabled='true' onclick=\"document.title = 'pressed'\">Next</button>")
        #expect(result == .disabled)
        #expect(try await value(page, "document.title") == "Kettles")
        #expect(try await run({ .click($0) }, "<a href='#next' style='pointer-events:none;color:gray'>Next</a>").0 == .disabled, "greyed out")
    }

    // MARK: Typing as a page expects it

    /// Read from the page: a view that is not in front sends no focus event.
    @Test func aFieldIsFocusedAndItsOldTextSelectedFirst() async throws {
        let (typed, there) = try await run({ .type($0, "Ada") }, on: "Name", "<input aria-label='Other'><input aria-label='Name' value='Bob' id='name' onbeforeinput=\"this.dataset.heard = (document.activeElement === this) + ' ' + this.selectionStart + '-' + this.selectionEnd\">")
        #expect(typed == .done)
        #expect(try await value(there, "document.getElementById('name').dataset.heard") == "true 0-3")
    }

    /// A page may refuse a text, take it in its own way, or change it a moment later.
    @Test func whatThePageMakesOfATextIsTold() async throws {
        let refused = try await run({ .type($0, "Ada") }, "<input aria-label='Name' onbeforeinput='event.preventDefault()'>")
        #expect(refused.0 == .notTaken)
        #expect(try await value(refused.1, "document.querySelector('input').value") == "")
        #expect(try await run({ .type($0, "Ada") }, "<input aria-label='Name' onbeforeinput='event.preventDefault(); this.value = event.data'>").0 == .done, "the page writes it itself")
        #expect(try await run({ .type($0, "Ada") }, "<input aria-label='Name' oninput=\"setTimeout(() => { this.value = '' }, 0)\">").0 == .notTaken, "taken back at once")
    }

    @Test func richTextInAShadowTreeTakesText() async throws {
        let (result, page) = try await run({ .type($0, "Hello there") }, "<rich-text></rich-text><script>document.querySelector('rich-text').attachShadow({mode:'open'}).innerHTML = '<div contenteditable=true role=textbox aria-label=Message>old words</div>'</script>")
        #expect(result == .done)
        #expect(try await value(page, "document.querySelector('rich-text').shadowRoot.querySelector('div').textContent") == "Hello there")
    }

    /// A field that was one for a password when the page was read stays one.
    @Test func aPasswordFieldStaysOneAfterThePageShowsIt() async throws {
        #expect(try await run({ .type($0, "ada") }, "<input type='password' aria-label='Unlock'>", then: "document.querySelector('input').type = 'text'").0 == .needsPerson)
    }

    /// The size that is sold out is not swapped for the next one.
    @Test func aChoiceThatIsOffIsNotSwappedForAnother() async throws {
        let (result, page) = try await run({ .choose($0, "UK 6") }, "<select aria-label='Size'><option>Choose</option><option disabled>UK 6</option><option>UK 6.5</option></select>")
        #expect(result == .noSuchChoice)
        #expect(try await value(page, "document.querySelector('select').value") == "Choose")
    }

    /// Half a word names nothing.
    @Test func aChoiceIsNamedByWholeWords() async throws {
        let menu = "<select aria-label='Which'><option>10</option><option>25</option><option>Female</option><option>Extra large</option></select>"
        for (wanted, chosen) in [("5", ""), ("male", ""), ("extra", "Extra large"), ("25", "25")] {
            let (result, page) = try await run({ .choose($0, wanted) }, menu)
            #expect(result == (chosen.isEmpty ? .noSuchChoice : .done), "\(wanted)")
            #expect(try await value(page, "document.querySelector('select').value") == (chosen.isEmpty ? "10" : chosen), "\(wanted)")
        }
    }

    /// A call that failed because the page was busy has not pressed later on: trying again would press twice.
    @Test func aPressThatComesTooLateIsNotMade() async throws {
        let page = try await BrowserTestPage.showing("<button onclick=\"document.title = 'pressed'\">Next</button>")
        let number = try #require(try await BrowserPageReader().read(page.webView).controls.first).number
        let busy = Task { _ = try await page.asPage("const end = Date.now() + 1500; while (Date.now() < end); return 1") }
        try await Task.sleep(for: .milliseconds(100))
        await #expect(throws: BrowserPageError.self) { try await BrowserPageActions.run(.click(number), in: page.webView, limit: .milliseconds(400)) }
        try await busy.value
        try await Task.sleep(for: .milliseconds(100))
        #expect(try await value(page, "document.title") == "Kettles")
        #expect(try await BrowserPageActions.run(.click(number), in: page.webView).result == .done)
        #expect(try await value(page, "document.title") == "pressed")
    }

    /// Some sites let the body scroll and hold the page still.
    @Test func aPageWhoseBodyScrollsIsScrolled() async throws {
        let page = try await BrowserTestPage.showing("<style>html { overflow:hidden; height:100% } body { overflow:auto; height:100%; margin:0 }</style><div style='height:3000px'>Long</div>")
        #expect(try await BrowserPageActions.run(.scroll(.down), in: page.webView).result == .done)
        #expect(try await value(page, "document.body.scrollTop > 100") == "true")
    }
}
