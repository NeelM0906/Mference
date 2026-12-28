/// Where the numbered controls are on screen, for the numbers the window
/// draws over them. It reads places only, no text.
enum BrowserMarkScript {
    static let source = BrowserCommonScript.source + "\n" + #"""
    const places = [];
    for (const number of numbers) {
      const element = state.controls.get(number)?.deref();
      if (!element) continue;
      const { left, top, width, height } = box(element);
      if (width > 0 && height > 0 && top + height > 0 && left + width > 0 && top < innerHeight && left < innerWidth) places.push([number, left, top]);
    }
    return JSON.stringify(places);
    """#
}
