import Foundation

enum CheckedCalculation {
    enum Operation { case plus, minus, times, dividedBy }

    /// No locale inference or silent rounding. For repeating decimals the
    /// caller must obtain an explicit precision policy.
    static func evaluate(_ lhs: Decimal, _ operation: Operation, _ rhs: Decimal) -> Decimal? {
        // Keep products (including the division cross-check) inside
        // Decimal's exact precision even if Foundation omits lossOfPrecision.
        func fits(_ value: Decimal) -> Bool {
            !value.isNaN && (-18...18).contains(value.exponent) && value.significand < 1_000_000_000_000_000_000
        }
        guard fits(lhs), fits(rhs) else { return nil }
        var left = lhs, right = rhs, answer = Decimal()
        let status = switch operation {
        case .plus: NSDecimalAdd(&answer, &left, &right, .plain)
        case .minus: NSDecimalSubtract(&answer, &left, &right, .plain)
        case .times: NSDecimalMultiply(&answer, &left, &right, .plain)
        case .dividedBy: NSDecimalDivide(&answer, &left, &right, .plain)
        }
        guard status == .noError, fits(answer) else { return nil }
        switch operation {
        case .dividedBy: return answer * rhs == lhs ? answer : nil
        case .plus: return answer - lhs == rhs && answer - rhs == lhs ? answer : nil
        case .minus: return answer + rhs == lhs && lhs - answer == rhs ? answer : nil
        case .times: return answer
        }
    }

    static func day(_ offset: Int, after anchor: Date, in zone: TimeZone) -> DateComponents? {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = zone
        guard let date = calendar.date(byAdding: .day, value: offset, to: anchor) else { return nil }
        return calendar.dateComponents([.year, .month, .day], from: date)
    }
}
