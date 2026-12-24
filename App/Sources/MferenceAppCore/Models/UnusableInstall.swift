/// The picker and Settings preserve an explicit install failure separately
/// from a missing download or the Mac's memory limit. Only a catalog entry
/// identified by its current model ID can supply the engine's reason.
public enum UnusableInstall {
    public static let prefix = "Can’t use: "
    public static let status = "Can’t use"

    public static func isUnusable(_ reason: String) -> Bool { reason.hasPrefix(prefix) }
}
