import Foundation

/// A model being read into memory, as the chat shows it (issue #9): which
/// model, its size, and how long it should take. The engine reports only
/// that a load runs, so the time left is an estimate: the last load of the
/// same model on this Mac. A first load moves the bar by the model's size
/// but gives no time figure (a guess from size was off by 4x).
public struct ModelLoadProgress: Sendable, Hashable {
    public let model: AppModel
    /// Size on disk; 0 when unknown.
    public let sizeBytes: UInt64
    public let startedAt: Date
    public let expectedSeconds: Double
    /// `expectedSeconds` is a load measured on this Mac, not a guess from size.
    public let isMeasured: Bool

    public init(model: AppModel, sizeBytes: UInt64, startedAt: Date, expectedSeconds: Double,
                isMeasured: Bool) {
        self.model = model
        self.sizeBytes = sizeBytes
        self.startedAt = startedAt
        self.expectedSeconds = max(expectedSeconds, 1)
        self.isMeasured = isMeasured
    }

    /// How far along the bar is: elapsed over expected, held below full
    /// until the engine says the model is loaded.
    public func fraction(at now: Date) -> Double {
        min(max(now.timeIntervalSince(startedAt) / expectedSeconds, 0), Self.maximumFraction)
    }

    /// "about 30 s left", "about 2 min left", "almost ready", or "taking
    /// longer than usual" once well past the estimate; "no time estimate
    /// yet" when there is no measured load to go by (a first load, or the
    /// first since an update that did not time loads).
    public func timeLeft(at now: Date) -> String {
        guard isMeasured else { return "no time estimate yet" }
        let elapsed = now.timeIntervalSince(startedAt)
        let left = expectedSeconds - elapsed
        if left < -Self.lateAfterSeconds { return "taking longer than usual" }
        if left < 5 { return "almost ready" }
        if left >= 90 { return "about \(Int((left / 60).rounded())) min left" }
        return "about \(Int((left / 5).rounded()) * 5) s left"
    }

    /// An estimate for a model never loaded on this Mac: reading from disk
    /// at about 0.35 GB/s (Qwen 4's ~15 GB took ~45 s on an M1 Max), plus
    /// a few seconds of setup.
    public static func estimatedSeconds(sizeBytes: UInt64) -> Double {
        4 + Double(sizeBytes) / 350_000_000
    }

    static let maximumFraction = 0.95
    static let lateAfterSeconds = 15.0
}

/// Load times measured on this Mac, so the next estimate is the real one.
/// `AppSettings` keeps them.
@MainActor
public protocol ModelLoadTimes: AnyObject {
    func loadSeconds(for model: AppModel) -> Double?
    func recordLoadSeconds(_ seconds: Double, for model: AppModel)
}

extension ChatViewModel {
    /// The load to show in this chat: its own model's while it loads, or
    /// whichever load holds up this chat's answer (Gemma waiting behind
    /// the load it was switched away from).
    public var visibleLoad: ModelLoadProgress? {
        guard let loadProgress else { return nil }
        if isAnswerWaiting { return loadProgress }
        let chatModel = isGenerating && generatingConversationID == selectedID ? streaming?.model ?? model : model
        return loadProgress.model == chatModel ? loadProgress : nil
    }

    /// This chat's answer has started and nothing is written yet.
    private var isAnswerWaiting: Bool {
        isGenerating && generatingConversationID == selectedID && (streaming?.content.isEmpty ?? true)
    }

    /// A message in this chat (not another one) waits for the load.
    public var isWaitingForLoad: Bool {
        visibleLoad != nil && isGenerating && generatingConversationID == selectedID
    }

    /// The model of this chat's answer when it waits behind another
    /// model's load ("Gemma answers once this load ends"), else nil.
    public var modelWaitingBehindLoad: AppModel? {
        guard isAnswerWaiting, let load = loadProgress, let waiting = streaming?.model,
              waiting != load.model else { return nil }
        return waiting
    }

    /// "Use Gemma instead" is offered: another model is loading for this
    /// chat and Gemma is installed.
    public var canUseGemmaInstead: Bool {
        guard let load = visibleLoad, load.model != .gemma4_12b, modelWaitingBehindLoad == nil,
              let gemma = option(for: .gemma4_12b)?.availability else { return false }
        if case .notInstalled = gemma { return false }
        return true
    }

    /// "Use Gemma instead": the chat moves to Gemma, and a message waiting
    /// for the load is answered by Gemma. A load in progress cannot be
    /// interrupted, so Gemma answers once the engine is free.
    public func useGemmaInstead() {
        guard canUseGemmaInstead else { return }
        let waiting = isGenerating && generatingConversationID == selectedID
            && (streaming?.content.isEmpty ?? true)
        guard waiting else {
            selectModel(.gemma4_12b)
            return
        }
        // Switch now, so the chat says Gemma at once; answer once the
        // cancelled request has finished saving, and only in this chat:
        // the person may have moved to another one meanwhile.
        let conversationID = selectedID
        guard selectModelWhileStopping(.gemma4_12b) else { return }
        let selection = modelSelectionID
        stop()
        gemmaRetryTask = Task { [weak self] in
            await self?.waitUntilIdle()
            guard !Task.isCancelled, let self, self.selectedID == conversationID else { return }
            self.gemmaRetryTask = nil
            guard self.modelSelectionID == selection, self.model == .gemma4_12b,
                  self.selectedConversation?.model == .gemma4_12b else { return }
            self.regenerate()
        }
    }

    /// Follows the engine's status: starts the card when a load begins, and
    /// records how long it took when the model is in.
    func observeLoad(_ status: EngineServiceStatus) {
        if status.phase == .loading, let target = status.targetModel {
            guard loadProgress?.model != target else { return }
            let size = option(for: target)?.sizeBytes ?? 0
            let measured = loadTimes?.loadSeconds(for: target)
            let expected = measured ?? ModelLoadProgress.estimatedSeconds(sizeBytes: size)
            loadProgress = ModelLoadProgress(model: target, sizeBytes: size, startedAt: now(),
                                             expectedSeconds: expected, isMeasured: measured != nil)
        } else if let progress = loadProgress {
            if status.phase == .ready, status.residentModel == progress.model {
                loadTimes?.recordLoadSeconds(now().timeIntervalSince(progress.startedAt), for: progress.model)
            }
            loadProgress = nil
        }
    }
}

extension AppSettings: ModelLoadTimes {
    public func loadSeconds(for model: AppModel) -> Double? {
        guard let seconds = store.object(forKey: Self.loadSecondsKey(model)) as? Double, seconds > 0 else { return nil }
        return seconds
    }

    public func recordLoadSeconds(_ seconds: Double, for model: AppModel) {
        guard seconds > 0, seconds.isFinite else { return }
        store.set(seconds, forKey: Self.loadSecondsKey(model))
    }

    static func loadSecondsKey(_ model: AppModel) -> String { "\(Key.modelLoadSeconds).\(model.rawValue)" }
}
