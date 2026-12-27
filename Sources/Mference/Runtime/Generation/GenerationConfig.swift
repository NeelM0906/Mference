import Foundation

/// Sampling and stopping settings for one request.
public struct GenerationConfig: Sendable {
    public var maxNewTokens: Int
    public var temperature: Float
    public var topK: Int?                  // nil = no truncation
    public var topP: Float?                // nil = no nucleus truncation
    public var repetitionPenalty: Float
    public var presencePenalty: Float
    public var frequencyPenalty: Float
    public var repeatLastN: Int            // 0 disables penalties; -1 uses all history
    public var minP: Float
    public var seed: UInt64?               // nil = nondeterministic
    public var stopStrings: [String]
    public var extraStopTokens: Set<Int32>

    /// The sampling defaults are declared once, in `init` below (llama.cpp's
    /// built-in preset). The app and server use them only for a parameter the
    /// caller omitted, so an explicit request field always wins.
    public static let defaults = GenerationConfig()

    public init(maxNewTokens: Int = 256,
                temperature: Float = 0.8,
                topK: Int? = 40,
                topP: Float? = 0.95,
                repetitionPenalty: Float = 1.0,
                presencePenalty: Float = 0.0,
                frequencyPenalty: Float = 0.0,
                repeatLastN: Int = 64,
                minP: Float = 0.05,
                seed: UInt64? = nil,
                stopStrings: [String] = [],
                extraStopTokens: Set<Int32> = []) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.frequencyPenalty = frequencyPenalty
        self.repeatLastN = repeatLastN
        self.minP = minP
        self.seed = seed
        self.stopStrings = stopStrings
        self.extraStopTokens = extraStopTokens
    }

    public func validate() throws {
        guard presencePenalty.isFinite, (-2...2).contains(presencePenalty) else {
            throw GenerationConfigError.invalid(
                "presencePenalty must be finite and between -2 and 2")
        }
        guard frequencyPenalty.isFinite, (-2...2).contains(frequencyPenalty) else {
            throw GenerationConfigError.invalid("frequencyPenalty must be finite and between -2 and 2")
        }
        guard repetitionPenalty.isFinite, repetitionPenalty > 0,
              (1 / repetitionPenalty).isFinite else {
            throw GenerationConfigError.invalid("repetitionPenalty must be finite and greater than zero")
        }
        guard repeatLastN >= -1 else {
            throw GenerationConfigError.invalid("repeatLastN must be -1 or nonnegative")
        }
        guard minP.isFinite, (0...1).contains(minP) else {
            throw GenerationConfigError.invalid("minP must be finite and between 0 and 1")
        }
        guard maxNewTokens > 0 else {
            throw GenerationConfigError.invalid(
                "maxNewTokens must be greater than zero")
        }
        guard temperature.isFinite, temperature >= 0 else {
            throw GenerationConfigError.invalid(
                "temperature must be finite and nonnegative")
        }
        if let topK, !(1...256).contains(topK) {
            throw GenerationConfigError.invalid(
                "topK must be between 1 and 256")
        }
        if let topP, (!topP.isFinite || topP <= 0 || topP > 1) {
            throw GenerationConfigError.invalid(
                "topP must be greater than zero and at most one")
        }
        if temperature > 0, topK == nil, let topP, topP < 1 {
            throw GenerationConfigError.invalid(
                "topP below one requires topK; full-vocabulary nucleus sampling is not implemented")
        }
    }
}

public enum GenerationConfigError: Error, CustomStringConvertible, Equatable {
    case invalid(String)

    public var description: String {
        switch self {
        case .invalid(let reason): reason
        }
    }
}
