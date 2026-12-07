import Foundation

/// Section 6 of the review's synthetic employee handbook (live pass F5), one
/// page and so one chunk: the paid-time-off paragraph follows a run of
/// remote-work boilerplate, past character 900, where the old Files tool
/// (the first 900 characters of the chunk) never reached it.
enum FindHandbookFixture {
    static let text = #"""
6. REMOTE WORK
Questions about this section go to people@northwind.example. Managers are responsible for applying this policy consistently across their teams. Exceptions require written approval from a director and People Operations.
Employees are expected to use good judgment and to ask their manager when a situation is not covered here. Exceptions require written approval from a director and People Operations. Questions about this section go to people@northwind.example.
Questions about this section go to people@northwind.example. Managers are responsible for applying this policy consistently across their teams. This policy is reviewed every year by People Operations and may change with notice.
Managers are responsible for applying this policy consistently across their teams. Questions about this section go to people@northwind.example. Employees are expected to use good judgment and to ask their manager when a situation is not covered here.
Managers are responsible for applying this policy consistently across their teams. Questions about this section go to people@northwind.example. Employees are expected to use good judgment and to ask their manager when a situation is not covered here.
Exceptions require written approval from a director and People Operations. Employees are expected to use good judgment and to ask their manager when a situation is not covered here. This policy is reviewed every year by People Operations and may change with notice.
PAID TIME OFF. Full-time employees accrue PTO each pay period. Years 1-2: 15 days per year. Years 3-5: 20 days per year. Year 6 onward: 25 days per year. Up to 5 unused days carry over to the next year; the rest is forfeited on January 1. Sick leave is separate: 10 days per year, no carry-over.
"""#

    /// The F5 question, and what it must reach the model with.
    static let question = "How many PTO days do I get in my third year?"
    static let answer = "Years 3-5: 20 days per year."
}
