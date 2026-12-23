/// Live source permission is scoped to one request. Check it inside the
/// serial engine queue and again after prompt preparation.
@MainActor final class SelectedSourceAccess {
    private let validate: @MainActor () async -> Bool

    init(validate: @escaping @MainActor () async -> Bool) {
        self.validate = validate
    }

    func check() async throws {
        try Task.checkCancellation()
        guard await validate() else { throw CancellationError() }
        try Task.checkCancellation()
    }
}
