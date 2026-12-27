import Foundation

/// Accepts the paired PC's local self-signed LAN certificate for encrypted clinic Wi-Fi.
private final class LocalTLSDelegate: NSObject, URLSessionDelegate {
    var allowedHost: String = ""

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           challenge.protectionSpace.host == allowedHost,
           let trust = challenge.protectionSpace.serverTrust {
            completionHandler(.useCredential, URLCredential(trust: trust))
            return
        }
        completionHandler(.performDefaultHandling, nil)
    }
}

/// WebSocket client that streams 16 kHz PCM audio continuously to the paired Windows PC
/// and receives live medical transcripts as the doctor speaks.
@MainActor
final class DictationClient: ObservableObject {
    @Published var isConnected = false
    @Published var serverState = "disconnected"
    @Published var activeModel = ""
    @Published var specialty = "general"
    @Published var transcripts: [TranscriptEntry] = []
    @Published var lastError: String?

    private var webSocketTask: URLSessionWebSocketTask?
    private let tlsDelegate = LocalTLSDelegate()
    private lazy var session = URLSession(configuration: .default, delegate: tlsDelegate, delegateQueue: nil)
    private(set) var currentConfig: PairingConfig?

    func connect(with config: PairingConfig) {
        disconnect()
        guard let url = config.webSocketURL else {
            lastError = "Invalid pairing URL"
            return
        }
        currentConfig = config
        tlsDelegate.allowedHost = config.host
        config.save()

        let task = session.webSocketTask(with: url)
        webSocketTask = task
        serverState = "connecting"
        lastError = nil
        task.resume()
        receiveLoop()
    }

    func disconnect() {
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        webSocketTask = nil
        isConnected = false
        serverState = "disconnected"
    }

    func sendStartContinuous() {
        sendJSON(["type": "start", "mode": "continuous"])
    }

    func sendStopContinuous() {
        sendJSON(["type": "stop"])
    }

    func sendCancel() {
        sendJSON(["type": "cancel"])
    }

    func sendCommand(_ action: String) {
        sendJSON(["type": "command", "action": action])
    }

    func sendTranscribedText(_ text: String, inferenceMs: Double) {
        sendJSON(["type": "text", "text": text, "inference_ms": inferenceMs])
    }

    func setSpecialty(_ value: String) {
        specialty = value
        sendJSON(["type": "set_specialty", "specialty": value])
    }

    nonisolated func sendPCMChunk(_ data: Data) {
        Task { @MainActor in
            webSocketTask?.send(.data(data)) { [weak self] error in
                if let error {
                    Task { @MainActor in
                        self?.lastError = error.localizedDescription
                    }
                }
            }
        }
    }

    private func sendJSON(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let text = String(data: data, encoding: .utf8) else { return }
        webSocketTask?.send(.string(text)) { [weak self] error in
            if let error {
                Task { @MainActor in
                    self?.lastError = error.localizedDescription
                }
            }
        }
    }

    private func receiveLoop() {
        webSocketTask?.receive { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .failure(let error):
                    self.isConnected = false
                    self.serverState = "disconnected"
                    self.lastError = error.localizedDescription
                case .success(let message):
                    if case .string(let text) = message {
                        self.handleServerMessage(text)
                    }
                    self.receiveLoop()
                }
            }
        }
    }

    private func handleServerMessage(_ text: String) {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = json["type"] as? String else { return }

        switch type {
        case "connected":
            isConnected = true
            serverState = "idle"
            if let asr = json["asr"] as? [String: Any], let model = asr["model"] as? String {
                activeModel = model
            }
            if let spec = json["specialty"] as? String {
                specialty = spec
            }
        case "status":
            if let state = json["state"] as? String {
                serverState = state
            }
        case "transcript":
            if let formatted = json["formatted"] as? String, !formatted.isEmpty {
                let typed = json["typed"] as? Bool ?? false
                let ms = json["inference_ms"] as? Double ?? 0
                transcripts.insert(
                    TranscriptEntry(text: formatted, typed: typed, inferenceMs: ms),
                    at: 0
                )
            }
        case "error":
            lastError = json["message"] as? String
        default:
            break
        }
    }
}
