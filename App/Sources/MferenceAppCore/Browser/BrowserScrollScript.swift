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
    // How far the unread text stands below the top of what moves, the window or a part of the page.
    const top = moved === scroller(document) ? 0 : Math.max(0, moved.getBoundingClientRect().top);
    const rest = Number.isFinite(state.next) ? state.next - scrollY - top : NaN;
    // Less than two lines is no step at all.
    moved.scrollBy({ top: isUp ? -step : rest >= 60 ? rest - 20 : step, behavior: 'instant' });
    const way = moved.scrollTop - before, stays = Math.abs(way) < 1;
    // At its foot a page moves no further, and one that snaps to its parts moves back or too far. The next reading then goes on in the text itself.
    const isLeft = !isUp && Number.isFinite(rest) && (stays || rest < way);
    state.goesOn = isLeft ? { moved: new WeakRef(moved), at: moved.scrollTop, ...state.unread } : null;
    return stays && !isLeft ? 'unchanged' : 'done';
    """#
}
