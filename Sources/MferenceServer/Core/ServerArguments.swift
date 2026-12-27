import Foundation
import MferenceEngine

public struct ServerArguments: Equatable, Sendable {
    /// `--model`: a GGUF file to preload; without it the first request loads.
    public let model: String?
    public let port: Int
    public let bindMode: ServerBindMode
    /// `--max-context`, at most `defaultGGUFContext`; nil keeps the default.
    public let maxContext: Int?
    /// Apply the Mac app's adaptive memory policy.
    public let appGGUF: Bool
    public let queueLimit: Int
    public let promptCacheMode: EnginePromptCacheMode
    /// `--prompt-cache-bytes`; the retained-byte ceiling.
    public let promptCacheBytes: EnginePromptCacheBytes
    /// `--library`; the default roots when it is not given.
    public let library: ServerLibraryOption
    /// `--list-models`: run discovery, print what would be served, and
    /// exit without binding a port or loading a model.
    public let listModels: Bool
    /// The largest `--max-context` value accepted.
    static let largestMaxContext = 262_144

    public static let usage = """
    usage: MferenceServer [options]
           MferenceServer [--library [dir]] --list-models

    Serves the installed copies of the supported models:
      \(EngineProductSlot.shipping.map(\.modelID).joined(separator: "\n  "))
    A request naming a model that is not resident unloads the current one and
    loads it in place. One model is loaded at a time.

      --model <file.gguf>    Load this supported model at startup instead of
                             with the first request.
      --library [dir]        Look for models under <dir>, repeatable. With no
                             value, or without the flag, scans the default
                             roots: the Mference.libraryRoot default (or
                             MFERENCE_LIBRARY_ROOT), ~/llm-models,
                             the package checkout's scratch/, and
                             ~/Library/Application Support/Mference.
                             Files are found directly in each root and in
                             ~/llm-models/gguf, even with explicit roots.
                             Starting with nothing installed is fine: the
                             model list is then empty.
      --list-models          Print the models served (identifier, engine,
                             installed bytes, and path), then exit 0 without
                             binding a port or loading a model.
      --port <1...65535>     Listening port (default 8080).
      --bind <mode>          loopback or tailnet (default loopback). tailnet
                             binds only the machine's Tailscale IPv4 address
                             and fails when Tailscale is unavailable.
      --app-gguf             Use the Mac app’s memory and KV settings. Omit
                             --max-context.
      --max-context <tokens|max>
                             Context limit. Models use at most 32768 tokens,
                             including when omitted or set to max.
      --queue-limit <count>  Maximum queued requests (default 4).
      --prompt-cache-mode <off|single-prefix|multi-prefix>
                             Prompt KV reuse (default multi-prefix). A model
                             keeps one prefix, so multi-prefix is served as
                             single-prefix.
      --prompt-cache-bytes <bytes|auto>
                             RAM ceiling for the recurrent state kept beside
                             the live prefix (default auto: the smaller of
                             4 GiB and physical memory / 8 with at least
                             24 GiB, 1 GiB from 16 GiB, 0 below).
      --help                 Show this help.
    """

    public static func parse(_ input: [String]) throws -> ServerArguments {
        var model: String?
        var port = 8080
        var bindMode = ServerBindMode.loopback
        var maxContext: Int?
        var explicitContext = false
        var appGGUF = false
        var queueLimit = 4
        var promptCacheMode: EnginePromptCacheMode = .multiPrefix
        var promptCacheBytes = EnginePromptCacheBytes.auto
        var libraryRoots: [String] = []
        var wantsDefaultLibraryRoots = false
        var listModels = false
        var index = 0
        while index < input.count {
            let flag = input[index]
            if flag == "--help" || flag == "-h" { throw ServerArgumentError.help }
            if flag == "--list-models" {
                listModels = true
                index += 1
                continue
            }
            if flag == "--app-gguf" {
                appGGUF = true
                index += 1
                continue
            }
            // The only flag whose value is optional: bare `--library` means the
            // default roots, so a following `--flag` or the end of the argument
            // list terminates it rather than being eaten as a path.
            if flag == "--library" {
                let next = index + 1 < input.count ? input[index + 1] : nil
                if let next, !next.hasPrefix("--") {
                    guard !next.isEmpty else {
                        throw ServerArgumentError.invalid("--library must not be empty")
                    }
                    libraryRoots.append(next)
                    index += 2
                } else {
                    wantsDefaultLibraryRoots = true
                    index += 1
                }
                continue
            }
            guard index + 1 < input.count else {
                throw ServerArgumentError.invalid("\(flag) requires a value")
            }
            let value = input[index + 1]
            index += 2
            switch flag {
            case "--model":
                model = value
            case "--port":
                guard let parsed = Int(value), (1...65_535).contains(parsed) else {
                    throw ServerArgumentError.invalid("--port must be between 1 and 65535")
                }
                port = parsed
            case "--bind":
                guard let parsed = ServerBindMode(rawValue: value) else {
                    throw ServerArgumentError.invalid("--bind must be loopback or tailnet")
                }
                bindMode = parsed
            case "--max-context":
                explicitContext = true
                if value == "max" {
                    maxContext = nil
                } else {
                    guard let parsed = Int(value),
                          (1...largestMaxContext).contains(parsed) else {
                        throw ServerArgumentError.invalid(
                            "--max-context must be max or between 1 and \(largestMaxContext)")
                    }
                    maxContext = min(parsed, EngineModelDescriptor.defaultGGUFContext)
                }
            case "--queue-limit":
                guard let parsed = Int(value), parsed > 0 else {
                    throw ServerArgumentError.invalid("--queue-limit must be positive")
                }
                queueLimit = parsed
            case "--prompt-cache-mode":
                guard let parsed = EnginePromptCacheMode(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-mode must be off, single-prefix or multi-prefix")
                }
                promptCacheMode = parsed
            case "--prompt-cache-bytes":
                if value == "auto" {
                    promptCacheBytes = .auto
                } else {
                    guard let parsed = Int(value), parsed >= 0 else {
                        throw ServerArgumentError.invalid(
                            "--prompt-cache-bytes must be auto or a byte count of 0 or more")
                    }
                    promptCacheBytes = .bytes(parsed)
                }
            default:
                throw ServerArgumentError.invalid("unknown flag: \(flag)")
            }
        }
        let library = ServerLibraryOption(
            roots: libraryRoots,
            includesDefaultRoots: wantsDefaultLibraryRoots || libraryRoots.isEmpty)
        if appGGUF {
            guard !explicitContext else {
                throw ServerArgumentError.invalid("--app-gguf cannot be used with --max-context")
            }
        }
        return ServerArguments(model: model,
                               port: port,
                               bindMode: bindMode,
                               maxContext: maxContext,
                               appGGUF: appGGUF,
                               queueLimit: queueLimit,
                               promptCacheMode: promptCacheMode,
                               promptCacheBytes: promptCacheBytes,
                               library: library,
                               listModels: listModels)
    }
}

extension ServerArguments {
    /// Diagnostic, not a supported control: `MFERENCE_DRAFT_DECODING=off`
    /// turns draft (MTP) decoding off, so validation can compare a model
    /// with MTP on and off through the server. Output is the same either way
    /// (greedy-exact); only speed changes.
    public static let draftDecodingEnvironmentKey = "MFERENCE_DRAFT_DECODING"

    /// The runtime flags as engine load options, shared by discovery and load.
    public var engineLoadOptions: EngineLoadOptions {
        engineLoadOptions(environment: ProcessInfo.processInfo.environment)
    }

    public func engineLoadOptions(environment: [String: String]) -> EngineLoadOptions {
        var options = baseEngineLoadOptions
        if environment[Self.draftDecodingEnvironmentKey] == "off" {
            options.draftDecoding = .off
        }
        return options
    }

    private var baseEngineLoadOptions: EngineLoadOptions {
        var options = appGGUF ? EngineLoadOptions.standardApp : EngineLoadOptions()
        options.ggufMaxContext = maxContext
        options.promptCacheMode = promptCacheMode
        options.promptCacheBytes = promptCacheBytes
        return options
    }
}

/// How `--library` was requested. Explicit roots and the default roots
/// combine: `--library a --library` scans `a` and the defaults.
public struct ServerLibraryOption: Equatable, Sendable {
    public let roots: [String]
    public let includesDefaultRoots: Bool

    public init(roots: [String], includesDefaultRoots: Bool) {
        self.roots = roots
        self.includesDefaultRoots = includesDefaultRoots
    }

    /// Resolved roots, explicit ones first and relative paths made absolute
    /// against `currentDirectoryURL`.
    public func resolvedRoots(
        currentDirectoryURL: URL = URL(
            fileURLWithPath: FileManager.default.currentDirectoryPath,
            isDirectory: true),
        defaultRoots: () -> [URL] = { EngineCatalogDiscovery.defaultRoots() }
    ) -> [URL] {
        var resolved = roots.map { path -> URL in
            if path.hasPrefix("/") {
                return URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
            }
            return currentDirectoryURL.appendingPathComponent(path, isDirectory: true)
                .standardizedFileURL
        }
        if includesDefaultRoots { resolved.append(contentsOf: defaultRoots()) }
        var seen = Set<String>()
        return resolved.filter { seen.insert($0.path).inserted }
    }
}

/// Interface the server listens on. Resolution fails rather than widening:
/// there is no path from `.tailnet` to a wildcard or LAN address.
public enum ServerBindMode: String, Equatable, Sendable {
    case loopback
    case tailnet

    /// Resolves the listening address. `.tailnet` asks the Tailscale CLI for
    /// this machine's IPv4 address; `tailnetAddresses` is the seam tests use to
    /// supply that output without a Tailscale install.
    public func host(
        tailnetAddresses: () throws -> String = ServerBindMode.tailscaleIPv4Output
    ) throws -> String {
        switch self {
        case .loopback: "127.0.0.1"
        case .tailnet: try Self.tailnetHost(from: tailnetAddresses())
        }
    }

    /// Accepts exactly one Tailscale IPv4 address. Empty, ambiguous, IPv6-only,
    /// malformed, and off-range output all fail; none of them fall back.
    static func tailnetHost(from output: String) throws -> String {
        let fields = output.split(whereSeparator: \.isWhitespace)
        guard let first = fields.first else {
            throw ServerArgumentError.invalid(
                "tailscale reported no IPv4 address; ensure Tailscale is running and connected")
        }
        guard fields.count == 1 else {
            throw ServerArgumentError.invalid(
                "tailscale reported \(fields.count) IPv4 addresses; refusing to guess which to bind")
        }
        guard let address = tailscaleIPv4(String(first)) else {
            throw ServerArgumentError.invalid(
                "tailscale reported \"\(first.prefix(64))\", which is not a Tailnet IPv4 address")
        }
        return address
    }

    /// Returns the address unchanged when it is a dotted-quad IPv4 inside
    /// 100.64.0.0/10, the range Tailscale allocates from. Restricting to that
    /// range keeps a wildcard, loopback, or LAN address from ever being bound.
    private static func tailscaleIPv4(_ text: String) -> String? {
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var octets: [UInt8] = []
        octets.reserveCapacity(4)
        for part in parts {
            guard (1...3).contains(part.count),
                  part.allSatisfy({ $0.isASCII && $0.isNumber }),
                  part.count == 1 || part.first != "0",
                  let octet = UInt8(part) else { return nil }
            octets.append(octet)
        }
        guard octets[0] == 100, (64...127).contains(octets[1]) else { return nil }
        return text
    }

    /// Raw stdout of `tailscale ip -4`. Spawned directly with no shell, so
    /// nothing is interpolated into a command line.
    public static func tailscaleIPv4Output() throws -> String {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["tailscale", "ip", "-4"]
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            throw ServerArgumentError.invalid(
                "could not run tailscale; install its CLI and keep it on PATH")
        }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ServerArgumentError.invalid(
                "tailscale ip -4 exited with status \(process.terminationStatus); ensure the tailscale CLI is on PATH and Tailscale is running")
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw ServerArgumentError.invalid("tailscale ip -4 returned non-UTF-8 output")
        }
        return text
    }
}

public enum ServerArgumentError: Error, Equatable, CustomStringConvertible {
    case help
    case invalid(String)

    public var description: String {
        switch self {
        case .help: "help"
        case .invalid(let message): message
        }
    }
}
