import Darwin
import Foundation
import MferenceServerCore

let arguments: ServerArguments
do {
    arguments = try ServerArguments.parse(Array(CommandLine.arguments.dropFirst()))
} catch ServerArgumentError.help {
    print(ServerArguments.usage)
    exit(0)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n\n\(ServerArguments.usage)\n".utf8))
    exit(2)
}

do {
    let signals = ServerTerminationSignals()
    let host = try arguments.bindMode.host()
    let explicitModelURL = arguments.model.map {
        URL(fileURLWithPath: $0).standardizedFileURL
    }
    let library = ServerModelLibrary.serving(roots: arguments.library.resolvedRoots(),
                                             explicitModel: explicitModelURL,
                                             arguments: arguments)
    library.logDiscovery()
    if arguments.listModels {
        // Discovery is the whole job: nothing is loaded, no port is bound,
        // and the skip lines above already went to stderr.
        print(library.listing)
        exit(0)
    }
    // An empty library is a normal startup state, not a failure: a client is
    // meant to come up before the first model is installed.
    if let explicitModelURL {
        try await library.preload(file: explicitModelURL)
    }
    let server = MferenceHTTPServer(library: library, queueLimit: arguments.queueLimit)

    _ = try await server.start(host: host, port: arguments.port)
    print("MferenceServer ready at http://\(host):\(arguments.port) mode=library \(library.readyDetail) context=\(arguments.maxContext.map(String.init) ?? "max") prompt_cache=\(arguments.promptCacheMode.rawValue)")
    // Supervisors watch for the ready line through a pipe or log file, where
    // stdout is block-buffered and would otherwise hold it back indefinitely.
    fflush(stdout)

    _ = await signals.wait()
    try await server.shutdown()
    await signals.cancel()
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
