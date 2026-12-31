/* Decimal download sizes from ProductWeights.swift, memory floors from EngineProductSlot. */
window.MF = {
  FAMS: [
    { id: "pico", short: "Pico · 3.7B", tiny: "Pico", base: "K2-Horizon", blurb: "For text and tools. Memory can be tight at 8 GB.", disk: 3.64, minRam: 8 },
    { id: "mezzo", short: "Mezzo · 12B", tiny: "Mezzo", base: "Gemma 4", blurb: "For everyday chat, files and images.", disk: 7.5, minRam: 16 },
    { id: "alto", short: "Alto · 30B", tiny: "Alto", base: "Muse-Glimmer 1.5", blurb: "For coding and complex tasks.", disk: 8.93, minRam: 32 },
    { id: "minicpm15b", short: "MiniCPM5 · 15B", tiny: "MiniCPM5", blurb: "For writing and editing text.", disk: 9.78, minRam: 16 },
    { id: "swiftqwen4", short: "Swift-Qwen4 · 35B", tiny: "Qwen4", blurb: "For research and planning.", disk: 25.54, minRam: 32 },
  ],
  fits: (model, ram) => ram >= model.minRam,
};
