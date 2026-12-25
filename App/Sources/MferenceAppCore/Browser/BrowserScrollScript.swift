/// Scrolls the page by most of a screen, after `BrowserCommonScript`. Down, it
/// moves on to where the last reading's text ended, near or far: a step past
/// it would leave lines out that nobody misses.
///
/// Argument: `isUp`. Returns "done", or "unchanged" at the page's end, when all its
/// text was read.
enum BrowserScrollScript {
    static let source = BrowserCommonScript.source + "\n" + #"""
    /** What a wheel would move: a part under the middle of the window that scrolls by itself, or the page. */
    const mainScroller = () => {
      for (let at = Document.prototype.elementFromPoint.call(document, innerWidth / 2, innerHeight / 2); isElement(at) && !['body', 'html'].includes(localName(at)); at = up(at)) {
        if (/^(?:auto|scroll)$/.test(getComputedStyle(at).overflowY) && at.scrollHeight > at.clientHeight + 1 && at.clientHeight >= innerHeight / 2) return at;
      }
      // Some sites hold the page still and let its body scroll.
      const body = bodyOf(document);
      if (body && getComputedStyle(document.documentElement).overflowY !== 'visible' && /^(?:auto|scroll)$/.test(getComputedStyle(body).overflowY) && body.scrollHeight > body.clientHeight + 1) return body;
      return scroller(document) ?? document.documentElement;
    };
    const moved = mainScroller(), before = moved.scrollTop, step = 0.85 * Math.min(moved.clientHeight, innerHeight);
    // Less than two lines is no step at all.
    const rest = moved === scroller(document) && Number.isFinite(state.next) ? state.next - before - 20 : 0;
    moved.scrollBy({ top: isUp ? -step : rest >= 40 ? rest : step, behavior: 'instant' });
    const stays = Math.abs(moved.scrollTop - before) < 1;
    // At its foot a page moves no further, and one that snaps to its parts moves back or too far. The next reading then goes on in the text itself.
    const isLeft = !isUp && Number.isFinite(state.next) && (stays || state.next < scrollY);
    state.goesOn = isLeft ? { at: scrollY, ...state.unread } : null;
    return stays && !isLeft ? 'unchanged' : 'done';
    """#
}
