import Foundation
import LlamaCpp

/// Swift-Qwen4's compact Q1_0 n-gram table, which replaces the original IQ4_NL
/// part of the split GGUF. Its filename requires an explicit path.
enum SwiftCompactTable {
    static let pin = ProductWeights.swiftQwen4CompactTable
    static let tensor = "per_layer_token_embd.weight"
    static let shape: [Int64] = [128, 160_003_584, 1, 1]

    /// `EngineModelDescriptor.sizeBytes` of the pair.
    static let installBytes = ProductWeights.swiftQwen4.sizeBytes + pin.sizeBytes

    /// The table `descriptor` was discovered with, beside its main file; nil
    /// for the original table and for every other model.
    static func url(for descriptor: EngineModelDescriptor) -> URL? {
        guard descriptor.product == .swiftQwen4, descriptor.sizeBytes == installBytes else { return nil }
        return descriptor.location.deletingLastPathComponent().appendingPathComponent(pin.fileName)
    }

    /// Throws unless the file has the pinned size and holds exactly the
    /// expected tensor. Reads the header only.
    static func validate(_ url: URL) throws {
        let original = url.deletingLastPathComponent().appendingPathComponent(ProductWeights.swiftQwen4Table.fileName)
        var entry = stat()
        // Match server discovery and llama.cpp, which follow a symlink.
        // The app separately rejects links when verifying managed files.
        guard fstatat(AT_FDCWD, original.path, &entry, 0) != 0, errno == ENOENT else {
            throw EngineError.modelNotRunnable(id: EngineProductSlot.swiftQwen4.modelID,
                                               reason: "The Swift-Qwen4 files changed. Restart Mference to check them again.")
        }
        guard EngineCatalogDiscovery.bytesOnDisk(url) == pin.sizeBytes else { throw mismatch }
        guard let header = gguf_init_from_file(url.path, gguf_init_params(no_alloc: true, ctx: nil)) else {
            throw mismatch
        }
        defer { gguf_free(header) }
        guard gguf_get_n_tensors(header) == 1, gguf_find_tensor(header, tensor) == 0,
              gguf_get_tensor_type(header, 0) == GGML_TYPE_Q1_0,
              let sides = gguf_get_tensor_ne(header, 0), (0..<shape.count).allSatisfy({ sides[$0] == shape[$0] }),
              UInt64(gguf_get_data_offset(header)) + UInt64(gguf_get_tensor_offset(header, 0))
                + UInt64(gguf_get_tensor_size(header, 0)) == pin.sizeBytes else { throw mismatch }
    }

    private static var mismatch: EngineError {
        .modelNotRunnable(id: EngineProductSlot.swiftQwen4.modelID,
                          reason: "\(pin.fileName) is missing or isn't the expected table. Verify the installation.")
    }

    static func load(_ files: [String], _ params: llama_model_params) -> OpaquePointer? {
        guard files.count == 2 else { return nil }
        return files[0].withCString { main in
            files[1].withCString { table in
                var paths: [UnsafePointer<CChar>?] = [main, table]
                return llama_model_load_from_splits(&paths, paths.count, params)
            }
        }
    }
}
