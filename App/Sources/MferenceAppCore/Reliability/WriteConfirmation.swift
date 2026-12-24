import Foundation

extension ToolCallResult {
    /// Check the saved receipt for a particular operation, never a model
    /// call ID or a success phrase. ChatWriteIntent owns the user-facing text.
    func confirmsWrite(_ receipt: UUID, tool: String) -> Bool {
        writeReceiptID == receipt && call.name == tool && effect?.isWrite == true && ToolResultMark(self) == .done
    }
}
