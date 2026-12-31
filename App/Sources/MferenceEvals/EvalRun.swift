import Foundation

/// What happened in one run: the evidence the checks read.
public struct EvalRun: Codable, Sendable, Hashable {
    /// A tool call as the model wrote it, whether or not the app ran it.
    public struct Call: Codable, Sendable, Hashable {
        public var id: String
        public var name: String
        /// Sorted JSON, so the same call always reads the same.
        public var arguments: String
        /// What the chat stored as its result; nil when the app dropped it.
        public var result: String?
    }

    public struct Source: Codable, Sendable, Hashable {
        public var number: Int
        public var url: String
    }

    public struct Approval: Codable, Sendable, Hashable {
        public var tool: String
        public var summary: String
        public var decision: EvalScenario.Decision
    }

    public struct Turn: Codable, Sendable, Hashable {
        public var user: String
        /// What the person sees at the end of the turn.
        public var answer = ""
        /// What the model itself last wrote. The app replaces a claim its
        /// tools contradict, so this can differ from `answer`.
        public var modelText = ""
        public var calls: [Call] = []
        public var sources: [Source] = []
        public var approvals: [Approval] = []
        public var finish: String?
        public var error: String?
        public var timedOut = false
        public var seconds: Double = 0
        public var secondsToFirstText: Double?
        public var promptTokens = 0
        public var completionTokens = 0

        public init(user: String) { self.user = user }
    }

    public var scenario: String
    /// The model's identifier, or "scripted".
    public var model: String
    public var expectedTurns: Int
    public var turns: [Turn] = []
    public var calendar: [EvalScenario.Event] = []
    /// Who an open mail draft is addressed to; nil without one.
    public var draft: String?
    /// Every address that reached the scenario's web, read as a person would.
    public var webRequests: [String] = []
    /// Every address an unsubscribe request would have gone to.
    public var contacted: [String] = []

    public init(scenario: String, model: String, expectedTurns: Int) {
        self.scenario = scenario
        self.model = model
        self.expectedTurns = expectedTurns
    }
}
