import SwiftUI

struct ContentView: View {
    @StateObject private var client = DictationClient()
    @StateObject private var pcAudio = AudioStreamer()
    @StateObject private var aneWhisper = OnDeviceWhisperService()
    @State private var showingScanner = false
    @State private var usePhoneNeuralEngine = true

    private let specialties = ["general", "cardiology", "orthopedics", "radiology", "emergency"]

    private var isLiveRecording: Bool {
        usePhoneNeuralEngine ? aneWhisper.isRecording : pcAudio.isRecording
    }

    private var liveAudioLevel: Float {
        usePhoneNeuralEngine ? aneWhisper.audioLevel : pcAudio.audioLevel
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                connectionCard

                if let error = client.lastError {
                    Text(error)
                        .font(.footnote)
                        .foregroundColor(.red)
                        .padding(.horizontal)
                }

                // AI Engine switcher: iPhone Apple Neural Engine vs PC Server
                Picker("AI Engine", selection: $usePhoneNeuralEngine) {
                    Text("iPhone Neural Engine").tag(true)
                    Text("PC Server AI").tag(false)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .disabled(isLiveRecording)

                if usePhoneNeuralEngine {
                    VStack(spacing: 6) {
                        HStack {
                            Text("On-Device Model")
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Picker("ANE Model", selection: $aneWhisper.selectedModel) {
                                ForEach(OnDeviceWhisperService.ModelChoice.allCases) { choice in
                                    Text(choice.label).tag(choice)
                                }
                            }
                            .pickerStyle(.menu)
                            .onChange(of: aneWhisper.selectedModel) { _, newValue in
                                Task { await aneWhisper.loadModel(newValue) }
                            }
                        }
                        HStack {
                            if aneWhisper.isLoadingModel {
                                ProgressView().controlSize(.small)
                            }
                            Text(aneWhisper.loadStatus)
                                .font(.caption)
                                .foregroundStyle(aneWhisper.isModelLoaded ? .green : .secondary)
                            Spacer()
                        }
                    }
                    .padding(.horizontal)
                } else {
                    HStack {
                        Text("Specialty")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("Specialty", selection: Binding(
                            get: { client.specialty },
                            set: { client.setSpecialty($0) }
                        )) {
                            ForEach(specialties, id: \.self) { spec in
                                Text(spec.capitalized).tag(spec)
                            }
                        }
                        .pickerStyle(.menu)
                    }
                    .padding(.horizontal)
                }

                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        if client.transcripts.isEmpty {
                            Text("Tap START once and speak naturally. Your iPhone's Apple Neural Engine transcribes locally and types directly onto your Windows PC.")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                                .padding()
                        } else {
                            ForEach(client.transcripts) { entry in
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(entry.text)
                                        .font(.body)
                                    HStack {
                                        Text(entry.typed ? "Typed on PC" : "Logged")
                                            .foregroundStyle(entry.typed ? .green : .orange)
                                        Spacer()
                                        Text("\(Int(entry.inferenceMs)) ms")
                                            .foregroundStyle(.secondary)
                                    }
                                    .font(.caption2)
                                }
                                .padding(12)
                                .background(Color(.secondarySystemBackground))
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                            }
                        }
                    }
                    .padding(.horizontal)
                }

                HStack(spacing: 12) {
                    Button {
                        client.sendCommand("newline")
                    } label: {
                        Label("New Line", systemImage: "return")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(!client.isConnected)

                    Button {
                        client.sendCommand("new_paragraph")
                    } label: {
                        Label("Paragraph", systemImage: "paragraphsign")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(!client.isConnected)
                }
                .padding(.horizontal)

                liveDictateButton
                Text(
                    isLiveRecording
                        ? (usePhoneNeuralEngine ? "Live on iPhone Neural Engine — typing on PC..." : "Live — streaming to PC...")
                        : "Tap once to start continuous live dictation"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.bottom, 8)
            }
            .navigationTitle("MedDictate")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showingScanner = true
                    } label: {
                        Label("Pair PC", systemImage: "qrcode.viewfinder")
                    }
                }
            }
            .sheet(isPresented: $showingScanner) {
                QRScannerView { raw in
                    showingScanner = false
                    if let config = PairingConfig.fromQRString(raw) {
                        client.connect(with: config)
                    } else {
                        client.lastError = "Unrecognized QR code. Scan the QR in MedDictate Desktop."
                    }
                }
            }
            .task {
                if let saved = PairingConfig.loadSaved() {
                    client.connect(with: saved)
                }
                if !aneWhisper.isModelLoaded && !aneWhisper.isLoadingModel {
                    await aneWhisper.loadModel()
                }
            }
        }
    }

    private var connectionCard: some View {
        HStack {
            Circle()
                .fill(isLiveRecording ? Color.red : (client.isConnected ? Color.green : Color.orange))
                .frame(width: 10, height: 10)
            VStack(alignment: .leading, spacing: 2) {
                Text(client.isConnected ? "Connected to PC" : "Not paired")
                    .font(.subheadline.weight(.semibold))
                Text(usePhoneNeuralEngine ? "AI: iPhone Apple Neural Engine" : "AI: \(client.activeModel)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button(client.isConnected ? "Re-Pair" : "Scan QR") {
                showingScanner = true
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
        }
        .padding(14)
        .background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .padding(.horizontal)
    }

    private var liveDictateButton: some View {
        let scale = 1.0 + CGFloat(liveAudioLevel) * 0.28
        let canStart = client.isConnected && (!usePhoneNeuralEngine || aneWhisper.isModelLoaded)
        return Button {
            if isLiveRecording {
                stopLiveDictation()
            } else {
                startLiveDictation()
            }
        } label: {
            ZStack {
                Circle()
                    .fill((isLiveRecording ? Color.red : Color.blue).opacity(0.22))
                    .frame(width: 118, height: 118)
                    .scaleEffect(scale)
                    .animation(.easeOut(duration: 0.08), value: liveAudioLevel)

                Circle()
                    .fill(isLiveRecording ? Color.red : Color.blue)
                    .frame(width: 88, height: 88)
                    .overlay(
                        VStack(spacing: 4) {
                            Image(systemName: isLiveRecording ? "waveform" : "mic.fill")
                                .font(.system(size: 28, weight: .semibold))
                            Text(isLiveRecording ? "LIVE" : "START")
                                .font(.caption2.weight(.bold))
                        }
                        .foregroundStyle(.white)
                    )
            }
        }
        .buttonStyle(.plain)
        .opacity(canStart ? 1.0 : 0.45)
        .disabled(!canStart)
    }

    private func startLiveDictation() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        if usePhoneNeuralEngine {
            do {
                try aneWhisper.startLive { text, ms in
                    client.sendTranscribedText(text, inferenceMs: ms)
                }
            } catch {
                client.lastError = error.localizedDescription
            }
        } else {
            client.sendStartContinuous()
            do {
                try pcAudio.start { chunk in
                    client.sendPCMChunk(chunk)
                }
            } catch {
                client.lastError = "Mic error: \(error.localizedDescription)"
                client.sendCancel()
            }
        }
    }

    private func stopLiveDictation() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        if usePhoneNeuralEngine {
            aneWhisper.stopLive()
        } else {
            pcAudio.stop()
            client.sendStopContinuous()
        }
    }
}
