import Foundation

struct PairingConfig: Codable, Equatable {
    let app: String
    let v: Int
    let host: String
    let port: Int
    let token: String
    let tls: Bool?

    var webSocketURL: URL? {
        var components = URLComponents()
        components.scheme = (tls ?? true) ? "wss" : "ws"
        components.host = host
        components.port = port
        components.path = "/ws/dictate"
        components.queryItems = [URLQueryItem(name: "token", value: token)]
        return components.url
    }

    static func fromQRString(_ raw: String) -> PairingConfig? {
        // Support both native JSON QR and Camera URL QR (https://<host>:<port>/phone?token=...)
        if let data = raw.data(using: .utf8),
           let config = try? JSONDecoder().decode(PairingConfig.self, from: data),
           config.app == "meddictate" {
            return config
        }
        if let url = URL(string: raw),
           let comp = URLComponents(url: url, resolvingAgainstBaseURL: false),
           let host = comp.host,
           let token = comp.queryItems?.first(where: { $0.name == "token" })?.value {
            let port = comp.port ?? 8765
            let isTLS = (comp.scheme == "https" || comp.scheme == "wss")
            return PairingConfig(app: "meddictate", v: 1, host: host, port: port, token: token, tls: isTLS)
        }
        return nil
    }

    private static let storageKey = "meddictate.savedPairingConfig"

    func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.storageKey)
        }
    }

    static func loadSaved() -> PairingConfig? {
        guard let data = UserDefaults.standard.data(forKey: storageKey) else { return nil }
        return try? JSONDecoder().decode(PairingConfig.self, from: data)
    }
}

struct TranscriptEntry: Identifiable {
    let id = UUID()
    let timestamp = Date()
    let text: String
    let typed: Bool
    let inferenceMs: Double
}
