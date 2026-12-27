import AVFoundation
import Foundation

/// Captures microphone audio via AVAudioEngine and converts it in real time
/// to 16 kHz, 16-bit signed little-endian mono PCM frames for Whisper.
final class AudioStreamer: ObservableObject {
    @Published var isRecording = false
    @Published var audioLevel: Float = 0.0

    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: 16_000,
        channels: 1,
        interleaved: true
    )!

    func start(onPCMChunk: @escaping (Data) -> Void) throws {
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

            // Compute normalized RMS level for the mic halo animation
            if let floatData = buffer.floatChannelData?[0] {
                let count = Int(buffer.frameLength)
                var sum: Float = 0
                for i in 0..<count {
                    sum += floatData[i] * floatData[i]
                }
                let rms = sqrt(sum / max(Float(count), 1))
                let normalized = min(max(rms * 8.0, 0), 1)
                DispatchQueue.main.async {
                    self.audioLevel = normalized
                }
            }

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

            if error == nil, outBuffer.frameLength > 0, let int16Ptr = outBuffer.int16ChannelData?[0] {
                let byteCount = Int(outBuffer.frameLength) * MemoryLayout<Int16>.size
                let data = Data(bytes: int16Ptr, count: byteCount)
                onPCMChunk(data)
            }
        }

        engine.prepare()
        try engine.start()
        DispatchQueue.main.async {
            self.isRecording = true
        }
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        DispatchQueue.main.async {
            self.isRecording = false
            self.audioLevel = 0.0
        }
    }
}
