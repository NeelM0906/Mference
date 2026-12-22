import Testing

/// Independent name expectations for ggml_metal_device_id_parse. The tests
/// still check the capabilities and layout needed by each operation.
enum MetalTestDevice {
    private static let m1: Set<String> = ["Apple M1", "Apple M1 Pro", "Apple M1 Max", "Apple M1 Ultra"]
    private static let m1ThroughM4Max = m1.union([
        "Apple M2", "Apple M2 Pro", "Apple M2 Max", "Apple M2 Ultra",
        "Apple M3", "Apple M3 Pro", "Apple M3 Max", "Apple M3 Ultra",
        "Apple M4", "Apple M4 Pro", "Apple M4 Max",
    ])

    static func isM1(_ name: String) -> Bool {
        m1.contains(name)
    }

    static func isM1ThroughM4Max(_ name: String) -> Bool {
        m1ThroughM4Max.contains(name)
    }
}

@Test func kernelExpectationsRequireARecognizedDeviceName() {
    for name in ["Apple M1", "Apple M1 Pro", "Apple M1 Max", "Apple M1 Ultra"] {
        #expect(MetalTestDevice.isM1(name))
        #expect(MetalTestDevice.isM1ThroughM4Max(name))
    }
    for name in ["Apple M2", "Apple M2 Ultra", "Apple M3 Pro", "Apple M3 Ultra", "Apple M4 Max"] {
        #expect(!MetalTestDevice.isM1(name))
        #expect(MetalTestDevice.isM1ThroughM4Max(name))
    }
    for name in ["Apple M1 Other", "Apple M10", "Apple M2 ", "Apple M3 Pro 2", "Apple M4 Ultra",
                 "Apple M5", "Apple M5 Max", "M1", ""] {
        #expect(!MetalTestDevice.isM1(name))
        #expect(!MetalTestDevice.isM1ThroughM4Max(name))
    }
}
