// ytcc-rec: macOS meeting audio helper for `ytcc record`.
//
//   ytcc-rec detect
//       Print JSON listing the processes currently using a microphone.
//   ytcc-rec watch [--heartbeat FILE --idle-timeout SECONDS]
//       Print the same JSON once, then again on its own line whenever it
//       changes, driven by Core Audio property listeners instead of polling.
//       Exits when stdout closes, the parent exits, this binary is replaced,
//       or FILE (touched by the reader) is older than SECONDS.
//   ytcc-rec record --mic FILE --system FILE [--echo-cancel]
//       Record the microphone and all system audio output to two files until
//       SIGINT or SIGTERM. System audio comes from a Core Audio process tap
//       (macOS 14.4+), so the output device and volume stay untouched.
//
// Built on demand by ytcc/recorder.py with swiftc; Info.plist is embedded for
// the microphone and system audio permission prompts.

import AVFoundation
import CoreAudio
import Foundation

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func check(_ status: OSStatus, _ what: String) throws {
    if status != noErr { throw Failure("\(what) failed (OSStatus \(status))") }
}

// MARK: - Core Audio properties

func address(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
}

func readValue<T: BitwiseCopyable>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ initial: T) throws -> T {
    var addr = address(selector)
    var size = UInt32(MemoryLayout<T>.size)
    var value = initial
    try check(AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &value), "read property \(selector)")
    return value
}

func readArray(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) throws -> [AudioObjectID] {
    var addr = address(selector)
    var size: UInt32 = 0
    try check(AudioObjectGetPropertyDataSize(object, &addr, 0, nil, &size), "size of property \(selector)")
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    try check(AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &ids), "read property \(selector)")
    return ids
}

func readString(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var addr = address(selector)
    var size = UInt32(MemoryLayout<CFString?>.size)
    var value: Unmanaged<CFString>?
    guard AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &value) == noErr, let value else { return nil }
    return value.takeRetainedValue() as String
}

// MARK: - detect

let systemObject = AudioObjectID(kAudioObjectSystemObject)

/// `{"inputs": [{"bundle_id", "pid"}]}` for the processes using a microphone, as JSON.
func inputsJSON() throws -> Data {
    var inputs: [[String: Any]] = []
    for process in try readArray(systemObject, kAudioHardwarePropertyProcessObjectList) {
        let running = (try? readValue(process, kAudioProcessPropertyIsRunningInput, UInt32(0))) ?? 0
        guard running != 0 else { continue }
        let pid = (try? readValue(process, kAudioProcessPropertyPID, pid_t(0))) ?? 0
        if pid == getpid() { continue }
        inputs.append([
            "pid": pid,
            "bundle_id": readString(process, kAudioProcessPropertyBundleID) ?? "",
        ])
    }
    inputs.sort { ($0["pid"] as! pid_t) < ($1["pid"] as! pid_t) }
    return try JSONSerialization.data(withJSONObject: ["inputs": inputs], options: [.sortedKeys])
}

func printLine(_ data: Data) {
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

func detect() throws {
    printLine(try inputsJSON())
}

// MARK: - watch

/// Every new process connecting to coreaudiod costs it ~0.3 s of CPU (client
/// setup, HAL plugins, TCC checks), so polling `detect` every few seconds kept
/// it busy all day. One long-lived client with property listeners costs
/// nothing while nothing changes. Everything runs on the main queue.
final class Watcher: @unchecked Sendable {
    private var watched = Set<AudioObjectID>()
    private var last: Data?
    private var scheduled = false
    private lazy var listener: AudioObjectPropertyListenerBlock = { [unowned self] _, _ in self.changed() }

    func start() throws {
        var addr = address(kAudioHardwarePropertyProcessObjectList)
        try check(AudioObjectAddPropertyListenerBlock(systemObject, &addr, .main, listener), "watch process list")
        try refresh()
        emit()
    }

    /// Listen to "is using input" on processes that appeared since the last call.
    private func refresh() throws {
        let processes = Set(try readArray(systemObject, kAudioHardwarePropertyProcessObjectList))
        var addr = address(kAudioProcessPropertyIsRunningInput)
        for process in processes.subtracting(watched) {
            // A process may be gone already; the list listener catches up.
            if AudioObjectAddPropertyListenerBlock(process, &addr, .main, listener) == noErr {
                watched.insert(process)
            }
        }
        watched.formIntersection(processes)  // removed objects take their listeners with them
    }

    /// Coalesce bursts of notifications (a call starting touches several properties).
    private func changed() {
        guard !scheduled else { return }
        scheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [self] in
            scheduled = false
            try? refresh()
            emit()
        }
    }

    private func emit() {
        guard let data = try? inputsJSON(), data != last else { return }
        last = data
        printLine(data)  // SIGPIPE ends the process once the reader has gone
    }
}

func watch(heartbeat: String?, idleTimeout: TimeInterval) throws -> Never {
    let watcher = Watcher()
    try watcher.start()

    // Housekeeping once a minute; Core Audio does the actual watching.
    let parent = getppid()
    let binary = Bundle.main.executablePath ?? CommandLine.arguments[0]
    let timer = DispatchSource.makeTimerSource(queue: .main)
    timer.schedule(deadline: .now() + 60, repeating: 60, leeway: .seconds(10))
    timer.setEventHandler {
        if getppid() != parent { exit(0) }  // parent died
        if !FileManager.default.fileExists(atPath: binary) { exit(0) }  // rebuilt; a newer one takes over
        if let heartbeat, idleTimeout > 0 {
            let touched = (try? FileManager.default.attributesOfItem(atPath: heartbeat)[.modificationDate]) as? Date
            if Date().timeIntervalSince(touched ?? .distantPast) > idleTimeout { exit(0) }  // nobody reads it
        }
    }
    timer.resume()

    var sources: [DispatchSourceSignal] = []
    for sig in [SIGINT, SIGTERM] {
        signal(sig, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
        source.setEventHandler { exit(0) }
        source.resume()
        sources.append(source)
    }
    withExtendedLifetime((watcher, timer, sources)) { dispatchMain() }
}

// MARK: - record

/// Writes buffers to an ADTS AAC file (use a .aac path): its frames are self-
/// delimiting, so the file stays readable if the helper is killed mid-write.
///
/// Files are aligned to a shared start time: a stream that starts late, or
/// stops delivering buffers for a while (a tap with nothing playing), gets
/// silence written in its place, so both tracks share one timeline.
final class Writer {
    private var file: AVAudioFile?
    private let queue: DispatchQueue
    private let format: AVAudioFormat
    private let startHostTime: UInt64
    private var written: AVAudioFramePosition = 0

    init(url: URL, format: AVAudioFormat, startHostTime: UInt64, label: String) throws {
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: format.channelCount,
            AVEncoderBitRatePerChannelKey: 48_000,
        ]
        file = try AVAudioFile(
            forWriting: url, settings: settings,
            commonFormat: format.commonFormat, interleaved: format.isInterleaved
        )
        self.format = format
        self.startHostTime = startHostTime
        queue = DispatchQueue(label: "ytcc-rec.\(label)")
    }

    /// Copies the buffer, so callers may reuse theirs once this returns.
    /// hostTime is when the buffer's first sample was captured.
    func write(_ buffer: AVAudioPCMBuffer, hostTime: UInt64) {
        guard let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else { return }
        copy.frameLength = buffer.frameLength
        let src = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: buffer.audioBufferList))
        let dst = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
        for (s, d) in zip(src, dst) {
            memcpy(d.mData, s.mData, Int(min(s.mDataByteSize, d.mDataByteSize)))
        }
        queue.async { [self] in
            do {
                if hostTime > startHostTime {
                    let due = AVAudioFramePosition(
                        AVAudioTime.seconds(forHostTime: hostTime - startHostTime) * format.sampleRate
                    )
                    // Fill gaps over 100 ms; smaller ones are clock jitter
                    if due - written > AVAudioFramePosition(format.sampleRate / 10) {
                        try writeSilence(frames: due - written)
                    }
                }
                try file?.write(from: copy)
                written += AVAudioFramePosition(copy.frameLength)
            } catch {
                log("write failed: \(error)")
            }
        }
    }

    private func writeSilence(frames: AVAudioFramePosition) throws {
        let chunk = AVAudioFrameCount(format.sampleRate)
        guard let silence = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else { return }
        for b in UnsafeMutableAudioBufferListPointer(silence.mutableAudioBufferList) {
            memset(b.mData, 0, Int(b.mDataByteSize))
        }
        var left = frames
        while left > 0 {
            silence.frameLength = AVAudioFrameCount(min(left, AVAudioFramePosition(chunk)))
            try file?.write(from: silence)
            left -= AVAudioFramePosition(silence.frameLength)
            written += AVAudioFramePosition(silence.frameLength)
        }
    }

    func close() {
        queue.sync { file = nil }  // AVAudioFile finalizes on release
    }
}

final class MicRecorder {
    private let engine = AVAudioEngine()
    private let writer: Writer

    init(url: URL, startHostTime: UInt64, echoCancel: Bool) throws {
        let input = engine.inputNode
        if echoCancel {
            // Removes what the speakers play from the mic signal; keep other
            // apps' audio at full volume while it runs.
            try input.setVoiceProcessingEnabled(true)
            input.voiceProcessingOtherAudioDuckingConfiguration = .init(
                enableAdvancedDucking: false, duckingLevel: .min
            )
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw Failure("no microphone input available") }
        writer = try Writer(url: url, format: format, startHostTime: startHostTime, label: "mic")
        input.installTap(onBus: 0, bufferSize: 4096, format: format) { [writer] buffer, when in
            writer.write(buffer, hostTime: when.isHostTimeValid ? when.hostTime : mach_absolute_time())
        }
    }

    func start() throws { try engine.start() }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        writer.close()
    }
}

final class SystemRecorder {
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var deviceID = AudioObjectID(kAudioObjectUnknown)
    private var procID: AudioDeviceIOProcID?
    private let writer: Writer
    private let format: AVAudioFormat

    init(url: URL, startHostTime: UInt64) throws {
        let description = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        description.uuid = UUID()
        description.name = "ytcc system audio"
        description.isPrivate = true
        description.muteBehavior = .unmuted
        try check(AudioHardwareCreateProcessTap(description, &tapID), "create process tap")

        var asbd = try readValue(tapID, kAudioTapPropertyFormat, AudioStreamBasicDescription())
        guard let format = AVAudioFormat(streamDescription: &asbd) else { throw Failure("unsupported tap format") }
        self.format = format

        let output = try readValue(
            AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultSystemOutputDevice, AudioObjectID(0)
        )
        guard let outputUID = readString(output, kAudioDevicePropertyDeviceUID) else {
            throw Failure("no default output device")
        }
        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "ytcc-rec",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [
                [kAudioSubTapDriftCompensationKey: true, kAudioSubTapUIDKey: description.uuid.uuidString],
            ],
        ]
        try check(AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &deviceID), "create aggregate device")
        writer = try Writer(url: url, format: format, startHostTime: startHostTime, label: "system")
    }

    func start() throws {
        let queue = DispatchQueue(label: "ytcc-rec.tap", qos: .userInitiated)
        try check(
            AudioDeviceCreateIOProcIDWithBlock(&procID, deviceID, queue) { [writer, format] _, input, inputTime, _, _ in
                guard let buffer = AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: input, deallocator: nil)
                else { return }
                let valid = inputTime.pointee.mFlags.contains(.hostTimeValid)
                writer.write(buffer, hostTime: valid ? inputTime.pointee.mHostTime : mach_absolute_time())
            },
            "create IO proc"
        )
        try check(AudioDeviceStart(deviceID, procID), "start aggregate device")
    }

    func stop() {
        if let procID {
            AudioDeviceStop(deviceID, procID)
            AudioDeviceDestroyIOProcID(deviceID, procID)
        }
        writer.close()
        teardown()
    }

    func teardown() {
        if deviceID != kAudioObjectUnknown { AudioHardwareDestroyAggregateDevice(deviceID) }
        if tapID != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tapID) }
        deviceID = AudioObjectID(kAudioObjectUnknown)
        tapID = AudioObjectID(kAudioObjectUnknown)
    }
}

/// Whether this process (attributed to the app that launched it, e.g. Raycast)
/// may capture system audio, asking the user if they haven't decided yet.
/// Without permission the tap records silence instead of failing, so check up
/// front. There is no public API for this; the TCC calls are the ones
/// Apple's own audio-capture sample apps rely on. nil means unknown.
func systemAudioAllowed() -> Bool? {
    guard let tcc = dlopen("/System/Library/PrivateFrameworks/TCC.framework/Versions/A/TCC", RTLD_NOW),
          let preflightSym = dlsym(tcc, "TCCAccessPreflight"),
          let requestSym = dlsym(tcc, "TCCAccessRequest")
    else { return nil }
    typealias Preflight = @convention(c) (CFString, CFDictionary?) -> Int
    typealias Request = @convention(c) (CFString, CFDictionary?, @escaping (Bool) -> Void) -> Void
    let service = "kTCCServiceAudioCapture" as CFString
    switch unsafeBitCast(preflightSym, to: Preflight.self)(service, nil) {
    case 0: return true
    case 1: return false
    default:
        var granted = false
        let done = DispatchSemaphore(value: 0)
        unsafeBitCast(requestSym, to: Request.self)(service, nil) { granted = $0; done.signal() }
        done.wait()
        return granted
    }
}

struct PermissionDenied: Error, CustomStringConvertible {
    var description: String {
        "system-audio-denied: the app that started ytcc (e.g. Raycast) may not record system audio, "
            + "so the call would be silent. Allow it in System Settings > Privacy & Security > "
            + "Screen & System Audio Recording, then start again."
    }
}

func record(mic: URL, system: URL, echoCancel: Bool) throws -> Never {
    if systemAudioAllowed() == false { throw PermissionDenied() }
    let start = mach_absolute_time()
    // Microphone first, system audio second. Opening the input moves a
    // Bluetooth headset from A2DP to its call profile; when that happened
    // under an aggregate device that was created but had not run yet, the tap
    // delivered nothing for the whole recording, with no error (9 of 30 starts
    // in pasrom/meeting-transcriber's measurements, 0 of 30 in this order).
    // The order doesn't shift the tracks: both are aligned to `start`.
    let micRecorder = try MicRecorder(url: mic, startHostTime: start, echoCancel: echoCancel)
    try micRecorder.start()
    let systemRecorder: SystemRecorder
    do {
        systemRecorder = try SystemRecorder(url: system, startHostTime: start)
        do {
            try systemRecorder.start()
        } catch {
            systemRecorder.teardown()
            throw error
        }
    } catch {
        micRecorder.stop()
        throw error
    }
    print("recording")  // `ytcc record start` waits for this line
    fflush(stdout)

    var sources: [DispatchSourceSignal] = []
    for sig in [SIGINT, SIGTERM] {
        signal(sig, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
        source.setEventHandler {
            micRecorder.stop()
            systemRecorder.stop()
            print("stopped")
            exit(0)
        }
        source.resume()
        sources.append(source)
    }
    withExtendedLifetime(sources) { dispatchMain() }
}

// MARK: - main

func log(_ message: String) {
    FileHandle.standardError.write("ytcc-rec: \(message)\n".data(using: .utf8)!)
}

func usage() -> Never {
    log("usage: ytcc-rec detect | ytcc-rec watch [--heartbeat FILE --idle-timeout SECONDS]"
        + " | ytcc-rec record --mic FILE --system FILE [--echo-cancel]")
    exit(2)
}

let args = Array(CommandLine.arguments.dropFirst())
do {
    switch args.first {
    case "detect":
        try detect()
    case "watch":
        var heartbeat: String?, idleTimeout: TimeInterval = 0
        var rest = args.dropFirst().makeIterator()
        while let arg = rest.next() {
            switch arg {
            case "--heartbeat": heartbeat = rest.next()
            case "--idle-timeout":
                guard let value = rest.next().flatMap(TimeInterval.init) else { usage() }
                idleTimeout = value
            default: usage()
            }
        }
        try watch(heartbeat: heartbeat, idleTimeout: idleTimeout)
    case "record":
        var mic: String?, system: String?, echoCancel = false
        var rest = args.dropFirst().makeIterator()
        while let arg = rest.next() {
            switch arg {
            case "--mic": mic = rest.next()
            case "--system": system = rest.next()
            case "--echo-cancel": echoCancel = true
            default: usage()
            }
        }
        guard let mic, let system else { usage() }
        try record(mic: URL(fileURLWithPath: mic), system: URL(fileURLWithPath: system), echoCancel: echoCancel)
    default:
        usage()
    }
} catch {
    log("\(error)")
    exit(1)
}
