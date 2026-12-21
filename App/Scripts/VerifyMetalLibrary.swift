// Build-time only. Detect missing entry points without loading a model.
import Foundation
import Metal

struct VerificationFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func flatten(_ url: URL, root: URL, included: inout Set<URL>) throws -> String {
    guard included.insert(url.standardizedFileURL).inserted else { return "" }
    let contents = try String(contentsOf: url, encoding: .utf8)
    var result = ""
    for line in contents.components(separatedBy: .newlines) {
        let stripped = line.trimmingCharacters(in: .whitespaces)
        if stripped.hasPrefix("#include \""), let file = stripped.split(separator: "\"").dropFirst().first {
            let search = [root.appendingPathComponent("kernels"), root]
            guard !file.contains("/"), let target = search.map({ $0.appendingPathComponent(String(file)) })
                .first(where: { FileManager.default.isReadableFile(atPath: $0.path) }) else {
                throw VerificationFailure("Missing Metal include \(file)")
            }
            result += try flatten(target, root: root, included: &included)
        } else {
            result += line + "\n"
        }
    }
    return result
}

func verify(_ root: URL) throws {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw VerificationFailure("Metal verification requires a GPU")
    }
    let names = try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("kernels").path)
        .filter { $0.hasSuffix(".metal") && !$0.hasSuffix("_common.metal") }.sorted()
    let base = try device.makeLibrary(URL: root.appendingPathComponent("default.metallib"))
    let baseNames = Set(base.functionNames)
    let tensor = try device.makeLibrary(URL: root.appendingPathComponent("ggml-tensor.metallib"))
    let tensorNames = Set(tensor.functionNames)
    guard !baseNames.isEmpty, !tensorNames.isEmpty, tensorNames.contains(where: { $0.contains("mul_mm") }) else {
        throw VerificationFailure("Incomplete Metal resource set")
    }

    // Use the same source layout and include order as ggml-metal-device.m.
    // Verify the tensor entry points on a GPU which can actually use them.
    let modes = device.supportsFamily(.apple10) ? [false, true] : [false]
    for accelerated in modes {
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.preprocessorMacros = accelerated
            ? ["GGML_METAL_HAS_BF16": "1" as NSString, "GGML_METAL_HAS_TENSOR": "1" as NSString]
            : ["GGML_METAL_HAS_BF16": "1" as NSString]
        var expected = Set<String>()
        for file in names {
            if accelerated && !["conv.metal", "mul_mm_tensor.metal", "fa_tensor.metal"].contains(file) { continue }
            if !accelerated && file.hasSuffix("_tensor.metal") { continue }
            try autoreleasepool {
                var seen = Set<URL>()
                let source = try flatten(root.appendingPathComponent("kernels/\(file)"), root: root, included: &seen)
                expected.formUnion(try device.makeLibrary(source: source, options: options).functionNames)
            }
        }
        let actual = accelerated ? tensorNames : baseNames
        guard !expected.isEmpty, expected == actual else {
            throw VerificationFailure("Kernel inventory mismatch. Missing \(expected.subtracting(actual).sorted().prefix(10)), extra \(actual.subtracting(expected).sorted().prefix(10))")
        }
        print("\(device.name) verified \(expected.count) \(accelerated ? "tensor" : "base") entry points against source")
    }
    if modes.count == 1 {
        print("Tensor library contains \(tensorNames.count) entry points. Requires a tensor-capable GPU for source equivalence.")
    }
}

do {
    guard CommandLine.arguments.count == 2 else { throw VerificationFailure("Expected the staged GGML resources directory") }
    try verify(URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true))
} catch {
    FileHandle.standardError.write(Data("Metal library validation failed. \(error)\n".utf8))
    exit(1)
}
