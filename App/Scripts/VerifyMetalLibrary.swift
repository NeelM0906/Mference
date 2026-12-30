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

    let required: Set<String> = [
        "kernel_mul_mv_q5_K_f32_swift_down",
        "kernel_mul_mm_cast_f32_f16", "kernel_mul_mm_pack_q4_K", "kernel_mul_mm_pack_q6_K", "kernel_mul_mm_pack_q8_0",
        "kernel_mul_mm_short_q4_K", "kernel_mul_mm_short_down_q4_K", "kernel_mul_mm_short_down_q6_K",
        "kernel_mul_mm_short_8_q4_K", "kernel_mul_mm_short_8_q6_K",
        "kernel_mul_mm_short_iq1_s", "kernel_mul_mm_short_iq2_xxs", "kernel_mul_mm_short_iq2_xs",
        "kernel_mul_mm_short_iq2_s", "kernel_mul_mm_short_iq3_xxs", "kernel_mul_mm_short_iq3_s",
        "kernel_mul_mm_short_8_iq1_s", "kernel_mul_mm_short_8_iq2_xxs", "kernel_mul_mm_short_8_iq2_xs",
        "kernel_mul_mm_short_8_iq2_s", "kernel_mul_mm_short_8_iq3_xxs", "kernel_mul_mm_short_8_iq3_s",
        "kernel_mul_mm_wide_iq1_s", "kernel_mul_mm_wide_iq2_xxs", "kernel_mul_mm_wide_iq2_xs",
        "kernel_mul_mm_wide_iq2_s", "kernel_mul_mm_wide_iq3_xxs", "kernel_mul_mm_wide_iq3_s",
        "kernel_mul_mm_pack_f32_rows", "kernel_mul_mm_packed_f16_rows", "kernel_rms_residual",
        "kernel_mul_mv_q4_K_f32_gemma", "kernel_mul_mv_q6_K_f32_gemma",
        "kernel_mul_mv_q6_K_f32_swift_hc4",
        "kernel_mul_mv_q8_0_f32_swift_hc",
        "kernel_mul_mv_q8_0_f32_mini", "kernel_mul_mv_q5_K_f32_swift",
        "kernel_mul_mv_iq1_s_f32_packed", "kernel_mul_mv_iq2_xxs_f32_packed", "kernel_mul_mv_iq2_xs_f32_packed",
        "kernel_mul_mv_iq2_s_f32_packed", "kernel_mul_mv_iq3_xxs_f32_packed", "kernel_mul_mv_iq3_s_f32_packed",
        "kernel_flash_attn_ext_f16_gemma_global_h2", "kernel_flash_attn_ext_f16_gemma_local_h2",
        "kernel_flash_attn_ext_f16_minicpm_h4", "kernel_flash_attn_ext_f16_minicpm_packed_h4",
        "kernel_flash_attn_ext_f16_minicpm_pack_f16", "kernel_flash_attn_ext_f16_minicpm_pack_q8",
        "kernel_flash_attn_ext_f16_minicpm_lanes_h2",
        "kernel_flash_attn_ext_f16_gemma_pack_d512", "kernel_flash_attn_ext_f16_gemma_pack_d256",
        "kernel_flash_attn_ext_f16_gemma_lanes_d512", "kernel_flash_attn_ext_f16_gemma_lanes_d256",
        "kernel_flash_attn_ext_vec_f16_gemma_global_h2", "kernel_flash_attn_ext_vec_f16_gemma_local_h2",
        "kernel_flash_attn_ext_vec_f16_swift_h4", "kernel_flash_attn_ext_vec_q8_0_swift_h4",
        "kernel_flash_attn_ext_vec_q8_0_swift_stage", "kernel_swift_gdn_prepare",
        "kernel_flash_attn_ext_vec_q8_0_minicpm_h2",
        "kernel_flash_attn_ext_vec_f16_minicpm_h2", "kernel_flash_attn_ext_vec_f16_reduce_d512",
        "kernel_flash_attn_ext_vec_f16_reduce_d256", "kernel_flash_attn_ext_vec_f16_reduce_d128",
        "kernel_mul_mv_id_iq2_s_f32_swift",
        "kernel_mul_mv_id_q4_K_f32_minicpm_down", "kernel_mul_mv_id_q4_K_f32_minicpm_up",
        "kernel_mul_mv_id_q5_K_f32_minicpm_down",
        "kernel_mul_mv_id_q6_K_f32_minicpm_down", "kernel_mul_mv_id_q6_K_f32_minicpm_up",
        "kernel_mul_mv_id_q8_0_f32_minicpm_down", "kernel_mul_mv_id_q8_0_f32_minicpm_up",
        "kernel_moe_reduce_f32_ordered", "kernel_mul_mm_id_histogram", "kernel_mul_mm_id_q4_K_f32_minicpm",
        "kernel_mul_mm_id_histogram_minicpm", "kernel_mul_mm_id_q4_K_minicpm_up", "kernel_mul_mm_id_q4_K_minicpm_down",
        "kernel_mul_mm_id_iq2_s_swift_up", "kernel_mul_mm_id_iq3_s_swift_down",
        "kernel_mul_mm_id_iq2_s_swift_up_k64_paired",
        "kernel_mul_mm_id_iq3_xxs_swift_up", "kernel_mul_mm_id_iq3_xxs_swift_down"
    ]
    guard required.isSubset(of: baseNames) else {
        throw VerificationFailure("Missing Mference kernels \(required.subtracting(baseNames).sorted())")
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
