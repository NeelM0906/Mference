@testable import MferenceAppCore
import Testing

/// Real-looking details and near misses, shared by the privacy tests. Nobody's
/// data: cards and IBANs are the examples their networks publish, phone
/// numbers use 555 or ranges kept for films, the social security numbers were
/// printed in advertisements and withdrawn, IP addresses are the ones kept for
/// documentation, and the rest is made up.
enum PrivacyExamples {
    struct Example: Sendable, CustomTestStringConvertible {
        let text: String
        /// Every part a rule must find, exactly as it stands, in order.
        let found: [Part]
        var testDescription: String { text }

        init(_ text: String, _ found: Part...) {
            self.text = text
            self.found = found
        }

        /// The same text with `sign` at that place of every part.
        func adding(_ sign: String, _ place: Place) throws -> String {
            var out = "", rest = text[...]
            for part in found {
                let range = try #require(rest.firstRange(of: part.text))
                let middle = part.text.index(part.text.startIndex, offsetBy: part.text.count / 2)
                out += rest[..<range.lowerBound] + (place == .before ? sign : "") + part.text[..<middle]
                    + (place == .inside ? sign : "") + part.text[middle...] + (place == .after ? sign : "")
                rest = rest[range.upperBound...]
            }
            return out + rest
        }
    }

    enum Place: Sendable { case before, inside, after }

    /// An accent, a zero-width joiner and space, a soft hyphen, an Arabic
    /// number sign, a skin tone, a control character: each joins a letter or is
    /// not seen. The last three are letters that join only the one after or
    /// before them.
    static let hidingSigns: [(String, Place)] = ["\u{301}", "\u{200D}", "\u{200B}", "\u{AD}", "\u{600}", "\u{1F3FB}", "\u{8}"]
        .flatMap { [($0, .before), ($0, .inside), ($0, .after)] }
        + [("\u{D4E}", .before), ("\u{D4E}\u{D4E}", .before), ("\u{E33}", .after)]

    struct Part: Sendable, Hashable {
        let kind: PersonalDetail.Kind
        let text: String

        init(_ kind: PersonalDetail.Kind, _ text: String) {
            self.kind = kind
            self.text = text
        }
    }

    static let details: [Example] = [
        // Cards
        Example("is 4242 4242 4242 4242 a real card", Part(.cardNumber, "4242 4242 4242 4242")),
        Example("https://shop.example/pay?card=4242424242424242&exp=1227", Part(.cardNumber, "4242424242424242")),
        Example("5555-5555-5555-4444 12/27 123", Part(.cardNumber, "5555-5555-5555-4444")),
        Example("amex 3782 822463 10005", Part(.cardNumber, "3782 822463 10005")),
        Example("card 2223003122003222, 3056 930902 5904", Part(.cardNumber, "2223003122003222"),
                Part(.cardNumber, "3056 930902 5904")),
        Example("2026 6011 1111 1111 1117 2026", Part(.cardNumber, "6011 1111 1111 1117")),
        Example("card\u{FF14}\u{FF12}\u{FF14}\u{FF12} 4242 4242 4242", Part(.cardNumber, "\u{FF14}\u{FF12}\u{FF14}\u{FF12} 4242 4242 4242")),
        Example("4 2 4 2 4 2 4 2 4 2 4 2 4 2 4 2", Part(.cardNumber, "4 2 4 2 4 2 4 2 4 2 4 2 4 2 4 2")),
        Example("dankort 5019 0000 0000 0008", Part(.cardNumber, "5019 0000 0000 0008")),
        Example("card 4222222222222", Part(.cardNumber, "4222222222222")),
        // A barcode can also match a 13-digit Visa. Its label cannot exempt it.
        Example("barcode 4006381330060", Part(.cardNumber, "4006381330060")),
        // IBANs
        Example("send it to GB82 WEST 1234 5698 7654 32 today", Part(.iban, "GB82 WEST 1234 5698 7654 32")),
        Example("iban:de89370400440532013000.", Part(.iban, "de89370400440532013000")),
        Example("NO93 8601 1117 947", Part(.iban, "NO93 8601 1117 947")),
        Example("MT84MALT011000012345MTLCAST001S", Part(.iban, "MT84MALT011000012345MTLCAST001S")),
        Example("RS35 2600 0560 1001 6113 79", Part(.iban, "RS35 2600 0560 1001 6113 79")),
        Example("DE95 4242 4242 4242 4242 42 or 4242 4242 4242 4242", Part(.iban, "DE95 4242 4242 4242 4242 42"),
                Part(.cardNumber, "4242 4242 4242 4242")),
        // Emails
        Example("who owns marta.lindqvist+shop@post.example?", Part(.email, "marta.lindqvist+shop@post.example")),
        Example("mail J\u{F6}rg@m\u{FC}ller-praxis.example.", Part(.email, "J\u{F6}rg@m\u{FC}ller-praxis.example")),
        // Phone numbers
        Example("who called from (555) 010-0142", Part(.phone, "(555) 010-0142")),
        Example("555-010-0142 2026", Part(.phone, "555-010-0142")),
        Example("My number is 555.010.0142. 2026 is new", Part(.phone, "555.010.0142")),
        Example("+1 555 010 0142 2026 12 24", Part(.phone, "+1 555 010 0142")),
        Example("https://who.example/?q=5550100142", Part(.phone, "5550100142")),
        Example("1-555-010-0142 or 555-010-0143", Part(.phone, "1-555-010-0142"), Part(.phone, "555-010-0143")),
        Example("ring +44 (0)20 7946 0958 now", Part(.phone, "+44 (0)20 7946 0958")),
        Example("020 7946 0958", Part(.phone, "020 7946 0958")),
        Example("mobil 070-174 06 05", Part(.phone, "070-174 06 05")),
        Example("06.39.98.12.34", Part(.phone, "06.39.98.12.34")),
        Example("+46 70 174 06 05 219-09-9999", Part(.phone, "+46 70 174 06 05"),
                Part(.socialSecurityNumber, "219-09-9999")),
        Example("who called +46 70 174 06 05 2026", Part(.phone, "+46 70 174 06 05")),
        Example("0046 70 174 06 05", Part(.phone, "0046 70 174 06 05")),
        // US social security numbers
        Example("ssn 219-09-9999", Part(.socialSecurityNumber, "219-09-9999")),
        Example("078 05 1120 2026", Part(.socialSecurityNumber, "078 05 1120")),
        Example("My social security number is 219099999", Part(.socialSecurityNumber, "219099999")),
        // IP addresses
        Example("where is 203.0.113.77", Part(.ipAddress, "203.0.113.77")),
        Example("http://198.51.100.4:8080/x ip:192.0.2.9.", Part(.ipAddress, "198.51.100.4"), Part(.ipAddress, "192.0.2.9")),
        Example("block [2001:db8:85a3::8a2e:370:7334]", Part(.ipAddress, "2001:db8:85a3::8a2e:370:7334")),
        Example("whois 2600::1 and 2001:db8::", Part(.ipAddress, "2600::1"), Part(.ipAddress, "2001:db8::")),
        Example("address:2001:db8::1 node:2001:db8::2", Part(.ipAddress, "2001:db8::1"), Part(.ipAddress, "2001:db8::2")),
        Example("Received: from mail ([IPv6:2001:db8::25])", Part(.ipAddress, "2001:db8::25")),
        Example("add:2001:db8:0:0:1:0:0:1, node2:2600::1", Part(.ipAddress, "2001:db8:0:0:1:0:0:1"), Part(.ipAddress, "2600::1")),
        Example("My address is 2001:db8:85a3::8a2e:370:7334. Or node:2600::1.", Part(.ipAddress, "2001:db8:85a3::8a2e:370:7334"),
                Part(.ipAddress, "2600::1")),
        Example("IP6 2600:1f18::1.52311 > 2001:db8::5.443: Flags", Part(.ipAddress, "2600:1f18::1"), Part(.ipAddress, "2001:db8::5")),
        Example("db01:2001:db8::5 12:2001:db8::1 - -", Part(.ipAddress, "2001:db8::5"), Part(.ipAddress, "2001:db8::1")),
        Example("access.log:12:2001:db8::1 - -", Part(.ipAddress, "2001:db8::1")),
        Example("ratelimit:42:2001:db8::1 node:db1:2600::1", Part(.ipAddress, "2001:db8::1"), Part(.ipAddress, "2600::1")),
        Example("access.log.1:2600:1f18::1 2600::1-2600::ff", Part(.ipAddress, "2600:1f18::1"), Part(.ipAddress, "2600::1"),
                Part(.ipAddress, "2600::ff")),
        // More than one kind
        Example("Marta, 555-010-0142, marta@post.example, 4242 4242 4242 4242", Part(.phone, "555-010-0142"),
                Part(.email, "marta@post.example"), Part(.cardNumber, "4242 4242 4242 4242")),
    ]

    /// Named as one in the text around them.
    static let passwords: [Example] = [
        Example("log in with password: hunter2", Part(.password, "hunter2")),
        Example("my wifi password is Blue-Kettle-42.", Part(.password, "Blue-Kettle-42")),
        Example("Password = correcthorse", Part(.password, "correcthorse")),
        Example("https://shop.example/login?user=marta&pwd=letmein&next=1", Part(.password, "letmein")),
        Example("DB_PASSWORD=\"two words\"", Part(.password, "two words")),
        Example("the passcode was 482913", Part(.password, "482913")),
        Example("my password is: hunter2", Part(.password, "hunter2")),
        Example("**Password:** hunter2", Part(.password, "hunter2")),
        Example("**Password**: `hunter2`", Part(.password, "hunter2")),
        Example("Password:\nhunter2", Part(.password, "hunter2")),
        Example("password: \"hunter2 and more", Part(.password, "hunter2")),
        Example("password: 'don't-tell-42'", Part(.password, "don't-tell-42")),
        Example("password: a&b9!xyz", Part(.password, "a&b9!xyz")),
        Example("{\"user\":\"marta\",\"password\":\"correcthorse\"}", Part(.password, "correcthorse")),
        Example("password: \"open sesame\"", Part(.password, "open sesame")),
        // Whose or what for, in a few words or in brackets
        Example("my password for netflix is hunter2", Part(.password, "hunter2")),
        Example("The password for the guest wifi is Blue-Kettle-42", Part(.password, "Blue-Kettle-42")),
        Example("password to my old router: hunter2", Part(.password, "hunter2")),
        Example("Password (wifi): hunter2", Part(.password, "hunter2")),
        Example("**Password for the wifi:** hunter2", Part(.password, "hunter2")),
        Example("password for the wifi - hunter2", Part(.password, "hunter2")),
        // A dash, an arrow, a table, XML
        Example("**Password** - hunter2", Part(.password, "hunter2")),
        Example("my password is -hunter2", Part(.password, "-hunter2")),
        Example("Password - hunter2", Part(.password, "hunter2")),
        Example("Password \u{2013} hunter2", Part(.password, "hunter2")),
        Example("password -> hunter2", Part(.password, "hunter2")),
        Example("| Password | hunter2 |", Part(.password, "hunter2")),
        Example("<password>correcthorse</password>", Part(.password, "correcthorse")),
        Example("'password' => 'hunter2'", Part(.password, "hunter2")),
        // Further down
        Example("The password is:\n\nhunter2", Part(.password, "hunter2")),
        Example("Password:\n\n**hunter2**", Part(.password, "hunter2")),
        Example("Password:\n```\nhunter2\n```", Part(.password, "hunter2")),
        // Signs and words that look like something else
        Example("my password is \"correct horse battery staple\"", Part(.password, "correct horse battery staple")),
        Example("password: x9K!mQ2[", Part(.password, "x9K!mQ2[")),
        Example("password=a&b9!xyz&next=1", Part(.password, "a&b9!xyz")),
        Example("password: 24hourParty!", Part(.password, "24hourParty")),
        Example("password: $UMMER2026", Part(.password, "$UMMER2026")),
        Example("https://marta:open.sesame@files.example/x", Part(.password, "open.sesame")),
        // Four to eight digits after "PIN" or "passcode"
        Example("PIN: 4821", Part(.password, "4821")),
        Example("PIN is 4821", Part(.password, "4821")),
        Example("my pin is 1984.", Part(.password, "1984")),
        Example("passcode 4821", Part(.password, "4821")),
        Example("unlock with sim_pin 4821, please", Part(.password, "4821")),
        Example("PIN 1984", Part(.password, "1984")),
        Example("my card pin 1969", Part(.password, "1969")),
        Example("my PIN number is 48213090", Part(.password, "48213090")),
        Example("PIN code: 482913", Part(.password, "482913")),
        Example("PIN code 4821", Part(.password, "4821")),
        Example("PIN-Code: 4821", Part(.password, "4821")),
        Example("the PIN for my card is 4821", Part(.password, "4821")),
        Example("PIN (sim) - 4821", Part(.password, "4821")),
        Example("**PIN:**\n\n`4821`", Part(.password, "4821")),
        Example("| PIN | 4821 |", Part(.password, "4821")),
        Example("<pin>4821</pin>", Part(.password, "4821")),
        Example("{\"pin\":4821,\"user\":\"marta\"}", Part(.password, "4821")),
        Example("https://bank.example/?pin=4821&next=1", Part(.password, "4821")),
        Example("{\"userPin\":\"4821\"}", Part(.password, "4821")),
        Example("my simPIN 4821", Part(.password, "4821")),
        Example("my iPhone 15 PIN 4821", Part(.password, "4821")),
        Example("SIM 2 PIN 4821", Part(.password, "4821")),
        Example("password: kX9(mQ2)!z", Part(.password, "kX9(mQ2)!z")),
        // "is", and then the next line
        Example("Your password is\nhunter2", Part(.password, "hunter2")),
        Example("The password is\n\nhunter2", Part(.password, "hunter2")),
        Example("Your PIN is\n4821", Part(.password, "4821")),
        // A row whose first cell says more than "password"
        Example("| Wi-Fi password | Blue-Kettle-42 |", Part(.password, "Blue-Kettle-42")),
        Example("| Password for the wifi | hunter2 |", Part(.password, "hunter2")),
        Example("| SIM PIN | 4821 |", Part(.password, "4821")),
        // Words joined by dashes, a mark with no space, a code block on one line
        Example("passphrase: correct-horse-battery-staple", Part(.password, "correct-horse-battery-staple")),
        Example("my password is correct-horse-battery-staple", Part(.password, "correct-horse-battery-staple")),
        Example("password for wifi:hunter2", Part(.password, "hunter2")),
        Example("PIN for my card:4821", Part(.password, "4821")),
        Example("Password: ```hunter2```", Part(.password, "hunter2")),
    ]

    /// Perhaps one: asked about, not refused. Wherever it stands in a text that
    /// speaks of a password, a PIN or a "pass".
    static let possiblePasswords: [Example] = [
        // Behind the name, whatever it is called
        Example("wifi pass: hunter2", Part(.possiblePassword, "hunter2")),
        Example("https://a.example/login?user=marta&pass=hunter2&next=1", Part(.possiblePassword, "hunter2")),
        Example("DB_PASS=hunter2", Part(.possiblePassword, "hunter2")),
        Example("{\"userPass\":\"hunter2\"}", Part(.possiblePassword, "hunter2")),
        Example("{\"pass\":\"hunter2\",\"user\":\"marta\"}", Part(.possiblePassword, "hunter2")),
        Example("https://bank.example/?userpin=4821", Part(.possiblePassword, "4821")),
        Example("mypin: 4821", Part(.possiblePassword, "4821")),
        Example("rootpw: hunter2", Part(.possiblePassword, "hunter2")),
        Example("dbpw=hunter2", Part(.possiblePassword, "hunter2")),
        Example("rootpw hunter2", Part(.possiblePassword, "hunter2")),
        Example("simpin 4821", Part(.possiblePassword, "4821")),
        Example("wifi pass: sunshine", Part(.possiblePassword, "sunshine")),
        Example("Kennwort: Blau-42", Part(.possiblePassword, "Blau-42")),
        Example("palavra-passe: sol42", Part(.possiblePassword, "sol42")),
        Example("motdepasse=soleil42", Part(.possiblePassword, "soleil42")),
        Example("pass word: hunter2", Part(.possiblePassword, "hunter2")),
        Example("pass (wifi): hunter2", Part(.possiblePassword, "hunter2")),
        Example("password_hash: 5f4dcc3b5aa765d6", Part(.possiblePassword, "5f4dcc3b5aa765d6")),
        // With no mark, or with words between
        Example("password hunter2", Part(.possiblePassword, "hunter2")),
        Example("wifi pass hunter2", Part(.possiblePassword, "hunter2")),
        Example("ssh marta pass hunter2", Part(.possiblePassword, "hunter2")),
        Example("Pass - hunter2", Part(.possiblePassword, "hunter2")),
        Example("the pass for the wifi is hunter2", Part(.possiblePassword, "hunter2")),
        Example("mein Passwort lautet Blau-42", Part(.possiblePassword, "Blau-42")),
        Example("le mot de passe est soleil42", Part(.possiblePassword, "soleil42")),
        Example("I changed my password to hunter2", Part(.possiblePassword, "hunter2")),
        Example("set the wifi password to Blue-Kettle-42", Part(.possiblePassword, "Blue-Kettle-42")),
        Example("The password is now hunter2", Part(.possiblePassword, "hunter2")),
        Example("The password you need is hunter2", Part(.possiblePassword, "hunter2")),
        Example("Password reminder: hunter2", Part(.possiblePassword, "hunter2")),
        Example("Password for St. Mary's wifi: hunter2", Part(.possiblePassword, "hunter2")),
        Example("password for the old router in the attic behind the boxes is hunter2", Part(.possiblePassword, "hunter2")),
        Example("wifi password correct-horse-battery-staple", Part(.possiblePassword, "correct-horse-battery-staple")),
        Example("PIN #4821", Part(.possiblePassword, "4821")),
        Example("The PIN is now 4821", Part(.possiblePassword, "4821")),
        Example("PUK 48213090", Part(.possiblePassword, "48213090")),
        // Before the name
        Example("hunter2 is my password", Part(.possiblePassword, "hunter2")),
        Example("use hunter2 as the passphrase", Part(.possiblePassword, "hunter2")),
        Example("4821 is my PIN", Part(.possiblePassword, "4821")),
        // On another line, in a list, in HTML
        Example("Pass\nhunter2", Part(.possiblePassword, "hunter2")),
        Example("Your PIN\n4821", Part(.possiblePassword, "4821")),
        Example("Password:\n\n\n\n\nhunter2", Part(.possiblePassword, "hunter2")),
        Example("Password:\n- hunter2", Part(.possiblePassword, "hunter2")),
        Example("Password:\n> hunter2", Part(.possiblePassword, "hunter2")),
        Example("<b>Password:</b> hunter2", Part(.possiblePassword, "hunter2")),
        Example("Password:<br>hunter2", Part(.possiblePassword, "hunter2")),
        // In a table, in any column
        Example("Wi-Fi password | hunter2", Part(.possiblePassword, "hunter2")),
        Example("| User | Password |\n|---|---|\n| marta | hunter2 |\n| piet | Blau-42 |", Part(.possiblePassword, "hunter2"), Part(.possiblePassword, "Blau-42")),
        Example("| Site | User | Password | Notes |\r\n|---|---|---|---|\r\n| a.example | marta | hunter2 | old |", Part(.possiblePassword, "hunter2")),
        Example("| Card | PIN |\n|--|--|\n| blue | 4821 |", Part(.possiblePassword, "4821")),
        // An ordinary word, right after the name and "is", "to", ":" or "="
        Example("my password is sunshine", Part(.possiblePassword, "sunshine")),
        Example("Password: sunshine", Part(.possiblePassword, "sunshine")),
        Example("change the wifi password to sunshine please", Part(.possiblePassword, "sunshine")),
        Example("dbpass = sunshine", Part(.possiblePassword, "sunshine")),
        Example("my wifi password is blue kettle 42", Part(.possiblePassword, "blue")),
        Example("passphrase: correct horse battery staple", Part(.possiblePassword, "correct")),
        // Capitals and signs
        Example("password: kJhGfDsAqW", Part(.possiblePassword, "kJhGfDsAqW")),
        Example("password: Kettle42(", Part(.possiblePassword, "Kettle42")),
        Example("password: 1234#", Part(.possiblePassword, "1234#")),
        // Starting with a sign, and with only digits or a dot in it
        Example("admin pass: @dmin123", Part(.possiblePassword, "@dmin123")),
        Example("Kennwort: $ommer2026", Part(.possiblePassword, "$ommer2026")),
        Example("{\"username\":\"marta\",\"pass\":\"$ummer2026\"}", Part(.possiblePassword, "$ummer2026")),
        Example("I changed my password to $ummer2026", Part(.possiblePassword, "$ummer2026")),
        Example("password: 12-34", Part(.possiblePassword, "12-34")),
        Example("I changed my password to 4821", Part(.possiblePassword, "4821")),
        Example("wifi password 48213", Part(.possiblePassword, "48213")),
        Example("wifi pass: open.sesame", Part(.possiblePassword, "open.sesame")),
        Example("password=kettle.password", Part(.possiblePassword, "kettle.password")),
        // PINs: a year of birth, joined to the name, by another name
        Example("I changed my PIN to 1984", Part(.possiblePassword, "1984")),
        Example("1984 is my PIN", Part(.possiblePassword, "1984")),
        Example("4821 PIN", Part(.possiblePassword, "4821")),
        Example("SIM 1 PUK 48213090", Part(.possiblePassword, "48213090")),
        Example("PIN-4821", Part(.possiblePassword, "PIN-4821")),
        Example("PIN4821", Part(.possiblePassword, "PIN4821")),
        Example("the PIN is now 4821#", Part(.possiblePassword, "4821#")),
        Example("4821 is my pincode", Part(.possiblePassword, "4821")),
        Example("Geheimzahl: 4821", Part(.possiblePassword, "4821")),
        // It could also be a phone number or an address
        Example("I changed the wifi password to 5550100142", Part(.possiblePassword, "5550100142")),
        Example("change my password to Kettle@home.blue", Part(.possiblePassword, "Kettle@home.blue")),
        Example("Wi-Fi passkey: hunter2", Part(.possiblePassword, "hunter2")),
        Example("wifi pass AB1234", Part(.possiblePassword, "AB1234")),
        Example("mi contrase\u{F1}a es sol42", Part(.possiblePassword, "sol42")),
        Example("a senha \u{E9} sol42", Part(.possiblePassword, "sol42")),
        Example("hunter2 is my pass\u{AD}word", Part(.possiblePassword, "hunter2")),
        Example("4821 is my \u{FF30}\u{FF29}\u{FF2E}", Part(.possiblePassword, "4821")),
    ]

    /// Ordinary texts that are asked about all the same: they speak of a
    /// password, and something in them looks like one.
    static let needlessQuestions: [String] = [
        "<input type=\"password\"> autocomplete2 not working",
        "\"incorrect password\": outlook 2026",
        "if (password === confirmPassword2)",
        "django password_is_usable2",
        "password hashing algorithm is SHA256",
        "1Password - iPhone15 app",
        "password cracking speed - RTX4090",
        "PIN code 94107",
        "restaurants near pincode 560001",
        "if pin == 1234",
        "olympic pin 1984 los angeles",
        "16-pin 4090 adapter",
        "8 pin 3080 cable",
        "my password is correct but the mac stays locked",
        "password hash bcrypt vs argon2",
        "reset password Windows11",
        "forgot password: help",
    ]

    /// Names for a password, marks and values: whatever they are put together
    /// to is refused or asked about.
    static let namedPasswords: [(text: String, value: String)] = {
        let names = ["password", "Wi-Fi password", "Netflix Password", "admin passwd", "passphrase", "login_password_2", "DB_PASSWORD",
                     "wifi pass", "db_pass", "userPass", "router pwd", "wifi pw", "Kennwort", "Mot de passe", "Contrase\u{F1}a", "senha"]
        let marks = [": ", ":", " : ", "=", " = ", " is ", " was ", " -> ", " | ", ":\n", ":\n\n", " is\n", ": \"", " = '", ": `", ":** "]
        let values = ["hunter2", "Blue-Kettle-42", "correct-horse-battery-staple", "kJhGfDsAqW", "x9K!mQ2", "a&b9xyz", "24hourParty", "482913"]
        return names.flatMap { name in
            marks.flatMap { mark in
                values.map { value in
                    let closing = ["\"", "'", "`"].first { mark.hasSuffix($0) } ?? ""
                    return ("\(name)\(mark)\(value)\(closing)", value)
                }
            }
        }
    }()

    /// Ordinary words away from the name, or one cut in two.
    static let unseenPasswords: [String] = [
        "sunshine is my password",
        "the password for the wifi is sunshine",
        "my PIN: 48 21",
    ]

    /// Holding a password word only as a part of another word.
    static let noPasswordWords: [String] = [
        "how to bleed a radiator", "shopping list", "spinning top", "boarding pass for flight SK1234", "desenhar um gato",
        "Pinterest ideas", "compass app",
    ]

    /// Up to three labels in front of an address, as logs, searches in files
    /// and mail headers write them. Each ends another way: in a letter that is
    /// hexadecimal or not, in a digit, after a dot, or is a number.
    static let labels: [String] = {
        let single = ["host:", "node:", "IPv6:", "add:", "db1:", "12:", "app.log:", "log.1:"]
        let double = single.flatMap { first in single.map { first + $0 } }
        return [""] + single + double + double.flatMap { first in single.map { first + $0 } }
    }()

    /// Every kind of address behind every row of labels and before every end.
    static let labelledAddresses: [Example] = {
        let ends = ["", ".", "...", ",", ";", ")", "]", "\"", " - -", "\n", "/64"]
        // An IPv4 address before ".443" is a version.
        let kinds = [(["2600::1", "2001:db8::", "2001:db8:0:0:1:0:0:1", "2001:db8:85a3::8a2e:370:7334"], ends + [".443", "%en0"]),
                     (["203.0.113.77"], ends + [":", ":8080"])]
        return kinds.flatMap { addresses, ends in
            labels.flatMap { label in
                addresses.flatMap { address in ends.map { Example("from " + label + address + $0, Part(.ipAddress, address)) } }
            }
        }
    }()

    /// The same with addresses that every home has.
    static let labelledPrivateAddresses: [String] = labels.flatMap { label in
        ["fd00:2001:db8::1", "fdaa:2600::1", "fe80::1", "fe80:0:0:0:2001:db8:0:1", "192.168.1.1"].map { "from \(label)\($0) x" }
    }

    /// Bank numbers with the right checksum and made-up digits, in groups of
    /// four and in one piece. Some hold 16 digits that pass for a card's.
    static let bankNumbers: [String] = {
        var state: UInt64 = 2_026
        func digit() -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(state >> 33) % 10
        }
        let lengths = ["DE": 22, "ES": 24, "PL": 28, "AT": 20, "PT": 25, "SE": 24, "DK": 18, "BE": 16, "RS": 22, "HU": 28]
        return lengths.sorted { $0.key < $1.key }.flatMap { country, length in
            (0..<200).flatMap { _ in
                let account = (0..<(length - 4)).map { _ in digit() }
                let letters = country.utf8.flatMap { [Int($0 - 55) / 10, Int($0 - 55) % 10] }
                let check = 98 - (account + letters + [0, 0]).reduce(0) { ($0 * 10 + $1) % 97 }
                let whole = Array(country + String(check + 100).suffix(2) + account.map(String.init).joined())
                let groups = stride(from: 0, to: whole.count, by: 4).map { String(whole[$0..<min($0 + 4, whole.count)]) }
                return [String(whole), groups.joined(separator: " ")]
            }
        }
    }()

    /// Put together here, so that no scanner takes this file for a leak.
    static let keys: [String] = [
        "AKIA" + "QRSTUVWXYZABCDEF",
        "ghp" + "_" + String(repeating: "aB3dE6", count: 6),
        "github" + "_pat_" + String(repeating: "aB3dE6gH_", count: 8),
        "glpat" + "-" + "aB3-dE6_gH9-jK2_mN5q",
        "sk" + "-" + String(repeating: "aB3dE6", count: 8),
        "sk" + "-ant-api03-" + String(repeating: "aB3dE6gH9jK2mN5qR8t-", count: 4),
        "sk" + "_live_" + String(repeating: "aB3dE6", count: 4),
        "xoxb" + "-123456789012-" + String(repeating: "aB3dE6", count: 4),
        "AIza" + String(repeating: "aB3-dE6", count: 5),
        "hf" + "_" + String(repeating: "aBcdEf", count: 6),
        // A web shop's session: its JSON names a person and no algorithm.
        "eyJ" + "1c2VyX2lkIjoxMjM0fQ.Z2sBHg.k3J5mN7pQ9rS1tU3vW5xY7zA9bC",
        // Encrypted: five parts, the second one empty.
        "eyJ" + "hbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..aB3dE6gH9jK2.mN5qR8tU1vW4.xY7z",
        "SG" + "." + String(repeating: "aB", count: 11) + "." + String(repeating: "c", count: 43),
        // Signed, with a certificate chain in a header of 1,500 characters.
        "eyJ" + "hbGciOiJSUzI1NiIsIng1YyI6WyJN" + String(repeating: "SUlDNXpD", count: 180) + ".eyJ" + "zdWIiOiJtYXJ0YSJ9.aB3dE6gH9jK2mN5q",
        "eyJ" + "hbGciOiJIUzI1NiJ9.eyJ" + "zdWIiOiJtYXJ0YSJ9.aB3dE6gH9jK2mN5qR8tU1vW4",
        "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----\nlQOYaB3dE6gH\n-----END PGP " + "PRIVATE KEY BLOCK-----",
        "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEaB3dE6gH\n-----END RSA " + "PRIVATE KEY-----",
    ]

    /// Close to a detail, but not one.
    static let nearMisses: [String] = [
        // Cards: a wrong checksum, no network, a phone's serial number, a fraction
        "4242 4242 4242 4241",
        "order 1234567812345670",
        "imei 353918057300127",
        "imei 352900000000005",
        "jeans waist 30 32 34 36 38 40 42 44",
        "rtx 3050 3060 3070 3080",
        "ryzen 5500 5600 5700 5800",
        "37/90 = 0.4111111111111111",
        "compare 4000 5000 6000 7000",
        // IBANs: a wrong checksum, too short, no such country
        "GB82 WEST 1234 5698 7654 33",
        "GB82 WEST 1234",
        "ZZ82 WEST 1234 5698 7654 32",
        "DE89370400440532013000X1",
        // Emails
        "npm install react@18.2.0",
        "@media (min-width: 600px)",
        "meet @ 5.30",
        "logo@2x.png size",
        // Phone numbers: dates, times, amounts, versions, ISBNs, ids, ranges
        "events 2026-12-24 to 2026-12-26",
        "24.12.2026 10:30 - 24.12.2026 11:45",
        "09/12/2026 08:15",
        "2026-12-24T10:30:00Z",
        "unix time 1766570000",
        "20261224103000",
        "$5550100142 budget",
        "299 792 458 m/s",
        "square root of 5 is 2.2360679775",
        "0.123456789",
        "golden ratio 1.6180339887",
        "isbn 0141439513",
        "Windows 10.0.22631.4602",
        "ISBN 978-0-306-40615-7",
        "ISBN 0-306-40615-2",
        "https://news.example/story/5550100142.html",
        "invoice INV-2026-5550100142",
        "part VX5550100142",
        "population 1990-2000",
        "97201-1234",
        // US social security numbers: never given out, or nine other digits
        "000-12-3456",
        "666-12-3456",
        "900-12-3456",
        "219-00-9999",
        "219-09-0000",
        "123-456-789",
        "part 5-219-09-9999-1",
        "item 219099999",
        // IP addresses: every home's, versions, times, code, hardware
        "192.168.1.1 login",
        "ping 127.0.0.1",
        "10.0.0.138",
        "update to v1.2.3.4",
        "section 1.2.3.4.5",
        "256.1.1.1",
        "at 10:30:45",
        "std::vector and a::b, 3::4",
        "at home fd00:2001:db8::1 or fdaa:2600::1",
        "access.log:12:fd00:2001:db8::1 - -",
        "00:1A:2B:3C:4D:5E",
        "fe80::1",
        // Keys: words, a public key, too short
        "sk-learn-tutorial-for-beginners-2026",
        "task-force-for-international-cooperation-2026",
        "hf_hub_download example",
        "ghp_ tokens on GitHub",
        "too short: ghp" + "_aB3dE6aB3dE6aB3dE6",
        "eyJhbGciOiJIUzI1NiJ9.short",
        "-----BEGIN PUBLIC KEY-----",
        "eyJhbGciOiJIUzI1NiJ9 meaning",
        // Passwords: about them, not one
        "how to reset my password",
        "password is incorrect after update",
        "forgot password: what to do",
        "password manager for mac",
        "mac says password is \"incorrect\" but it is right",
        "forgot password: what's next",
        "1Password is $2.99 a month",
        "wifi password is 8-63 characters long",
        "password is 12-character minimum",
        "{\"reset_password\":true}",
        "{\"a\":1,\"show_password\":false}",
        "zod password: z.string().min(8)",
        "python password = getpass.getpass() hangs",
        "docker run -e PASSWORD=$DB_PASSWORD",
        "input[type=\"password\"]::placeholder not working",
        "input[type=\"password\"]:focus css",
        "passwords.filter(password => password.length)",
        "Reset your password:\nhttps://shop.example/r/8f3a",
        "password for wifi is wrong",
        "https://shop.example/account?reset_password=true",
        "https://shop.example:8080/a@b",
        "reset netflix password",
        "sim pin iphone 2026",
        "password reset email not arriving",
        "best password manager 2026",
        "wifi password sharing iphone",
        "forgot password outlook 2026",
        "ski pass is 450 euro",
        "brenner pass - 1370 m",
        "boarding pass: gate 12",
        "game pass: call of duty",
        "low-pass filter 500Hz",
        "usb-c pass-through charging 100W",
        "db_pass meaning",
        // PINs: postal codes, parts, years, too short or too long
        "pin 12 of the connector",
        "dowel pin 8x30",
        "pin: 4821-03 spare part",
        "LGA1700 pins: 1700",
        "iphone passcode 2026 update",
        "the PIN is 4 digits",
        "how to pin a tab",
        "tracking pin: 123456789",
        "shopping: 4821",
        // Everyday searches
        "how to bleed a radiator",
        "best laptop under 1500 in 2026",
        "",
    ]
}
