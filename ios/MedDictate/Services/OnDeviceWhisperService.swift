import AVFoundation
import Foundation
import WhisperKit

/// Runs WhisperKit CoreML models directly on the iPhone's Apple Neural Engine (ANE).
/// Captures continuous microphone audio, detects brief natural pauses, transcribes
/// locally on-device (~80-250 ms on ANE), and emits finished phrases to type on Windows.
@MainActor
final class OnDeviceWhisperService: ObservableObject {
    enum ModelChoice: String, CaseIterable, Identifiable {
        case baseEn = "openai_whisper-base.en"
        case smallEn = "openai_whisper-small.en"
        case distilLargeV3 = "distil-whisper_distil-large-v3"

        var id: String { rawValue }
        var label: String {
            switch self {
            case .baseEn: return "Base.en (Fastest ANE)"
            case .smallEn: return "Small.en (Balanced ANE)"
            case .distilLargeV3: return "Distil-Large-v3 (Best Clinical)"
            }
        }
    }

    @Published var selectedModel: ModelChoice = .smallEn
    @Published var isModelLoaded = false
    @Published var isLoadingModel = false
    @Published var loadStatus = "Not loaded"
    @Published var isRecording = false
    @Published var audioLevel: Float = 0.0

    private var whisperKit: WhisperKit?
    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16_000,
        channels: 1,
        interleaved: false
    )!

    // Continuous VAD phrase buffer (accessed from audio callback via serial queue)
    private let bufferQueue = DispatchQueue(label: "com.meddictate.ane.buffer")
    private var activeSamples: [Float] = []
    private var prerollSamples: [Float] = []
    private var inSpeech = false
    private var speechSamples = 0
    private var silenceSamples = 0
    private var onPhraseReady: ((String, Double) -> Void)?

    private let sampleRate = 16_000
    private let speechRmsThreshold: Float = 0.012
    private let silenceCommitSamples = 5_600   // 0.35s natural pause
    private let minSpeechSamples = 4_800       // 0.30s minimum speech
    private let maxUtteranceSamples = 56_000   // 3.5s continuous flush
    private let prerollMaxSamples = 3_200      // 0.20s pre-roll

    func loadModel(_ choice: ModelChoice? = nil) async {
        if let choice { selectedModel = choice }
        isLoadingModel = true
        isModelLoaded = false
        loadStatus = "Downloading/compiling \(selectedModel.label) for Apple Neural Engine..."

        do {
            let compute = ModelComputeOptions(
                audioEncoderCompute: .cpuAndNeuralEngine,
                textDecoderCompute: .cpuAndNeuralEngine
            )
            let config = WhisperKitConfig(
                model: selectedModel.rawValue,
                computeOptions: compute,
                verbose: false,
                prewarm: true,
                load: true,
                download: true
            )
            whisperKit = try await WhisperKit(config)
            isModelLoaded = true
            loadStatus = "ANE Ready: \(selectedModel.label)"
        } catch {
            loadStatus = "ANE load error: \(error.localizedDescription)"
        }
        isLoadingModel = false
    }

    func startLive(onPhrase: @escaping (String, Double) -> Void) throws {
        guard isModelLoaded else {
            throw NSError(
                domain: "MedDictate",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Wait for the Neural Engine model to finish loading."]
            )
        }
        onPhraseReady = onPhrase
        resetBuffers()

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .measurement,
            options: [.defaultToSpeaker, .allowBluetooth]
        )
        try session.setActive(true)

        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: inputFormat, to: targetFormat)

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 2048, format: inputFormat) { [weak self] buffer, _ in
            guard let self, let converter = self.converter else { return }

            let ratio = self.targetFormat.sampleRate / inputFormat.sampleRate
            let outCapacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
            guard let outBuffer = AVAudioPCMBuffer(
                pcmFormat: self.targetFormat,
                frameCapacity: outCapacity
            ) else { return }

            var error: NSError?
            var consumed = false
            converter.convert(to: outBuffer, error: &error) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }

            if error == nil, outBuffer.frameLength > 0, let ptr = outBuffer.floatChannelData?[0] {
                let count = Int(outBuffer.frameLength)
                let chunk = Array(UnsafeBufferPointer(start: ptr, count: count))
                self.ingestChunk(chunk)
            }
        }

        engine.prepare()
        try engine.start()
        isRecording = true
    }

    func stopLive() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        isRecording = false
        audioLevel = 0.0

        // Flush any remaining spoken tail
        bufferQueue.async { [weak self] in
            guard let self else { return }
            if self.inSpeech, self.speechSamples >= self.minSpeechSamples, !self.activeSamples.isEmpty {
                let phrase = self.activeSamples
                self.clearBuffersLocked()
                Task { @MainActor in
                    await self.transcribeOnANE(phrase)
                }
            } else {
                self.clearBuffersLocked()
            }
        }
    }

    private func resetBuffers() {
        bufferQueue.sync { clearBuffersLocked() }
    }

    private func clearBuffersLocked() {
        activeSamples.removeAll(keepingCapacity: true)
        prerollSamples.removeAll(keepingCapacity: true)
        inSpeech = false
        speechSamples = 0
        silenceSamples = 0
    }

    nonisolated private func ingestChunk(_ chunk: [Float]) {
        var sum: Float = 0
        for s in chunk { sum += s * s }
        let rms = sqrt(sum / max(Float(chunk.count), 1))
        let level = min(max(rms * 8.0, 0), 1)
        Task { @MainActor in
            self.audioLevel = level
        }

        bufferQueue.async { [weak self] in
            guard let self else { return }
            let isSpeech = rms >= self.speechRmsThreshold

            if !self.inSpeech {
                if isSpeech {
                    self.inSpeech = true
                    self.speechSamples = chunk.count
                    self.silenceSamples = 0
                    self.activeSamples.append(contentsOf: self.prerollSamples)
                    self.prerollSamples.removeAll(keepingCapacity: true)
                    self.activeSamples.append(contentsOf: chunk)
                } else {
                    self.prerollSamples.append(contentsOf: chunk)
                    if self.prerollSamples.count > self.prerollMaxSamples {
                        self.prerollSamples.removeFirst(self.prerollSamples.count - self.prerollMaxSamples)
                    }
                }
                return
            }

            self.activeSamples.append(contentsOf: chunk)
            if isSpeech {
                self.speechSamples += chunk.count
                self.silenceSamples = 0
            } else {
                self.silenceSamples += chunk.count
            }

            let shouldCommit =
                (self.silenceSamples >= self.silenceCommitSamples && self.speechSamples >= self.minSpeechSamples)
                || (self.activeSamples.count >= self.maxUtteranceSamples && self.speechSamples >= self.minSpeechSamples)

            if shouldCommit {
                let phrase = self.activeSamples
                self.activeSamples.removeAll(keepingCapacity: true)
                self.inSpeech = false
                self.speechSamples = 0
                self.silenceSamples = 0
                Task { @MainActor in
                    await self.transcribeOnANE(phrase)
                }
            }
        }
    }

    private func transcribeOnANE(_ samples: [Float]) async {
        guard let whisperKit else { return }
        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let options = DecodingOptions(
                language: "en",
                temperature: 0.0,
                usePrefillPrompt: true,
                skipSpecialTokens: true,
                withoutTimestamps: true
            )
            let results = try await whisperKit.transcribe(audioArray: samples, decodeOptions: options)
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let text = results
                .map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
                .joined(separator: " ")
            if !text.isEmpty {
                onPhraseReady?(text, elapsedMs)
            }
        } catch {
            // Keep streaming even if one short noise chunk fails to decode
        }
    }
}
