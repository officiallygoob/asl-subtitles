import CoreMedia
import Foundation
import LiveKit

/// On-device bridge from a remote LiveKit video track into the caption pipeline.
///
/// Pipeline (pixels never leave the phone):
/// 1. LiveKit calls `render(frame:)` with a `VideoFrame`.
/// 2. `VideoFrame.toCMSampleBuffer()` produces a `CMSampleBuffer`.
/// 3. The buffer is delivered to `ASLSessionController.noteRemoteCallSampleBuffer`,
///    which runs `HolisticPoseDetector` once and feeds `frameBuffer` → segmenter →
///    on-device Core ML / heuristics.
///
/// Vision stays in `ASLSessionController` so the call path does not create a second detector.
final class RemoteSignFrameBridge: NSObject, VideoRenderer, @unchecked Sendable {
    private let ingestor = RemoteSignIngestor()
    private var attachedObject: Track?
    private var detachRenderer: (@MainActor () -> Void)?

    /// Main-actor callback installed by `InAppCallController`.
    var onSampleBuffer: ((CMSampleBuffer) -> Void)? {
        get { ingestor.onSampleBuffer }
        set { ingestor.onSampleBuffer = newValue }
    }

    @MainActor var isAdaptiveStreamEnabled: Bool { false }
    @MainActor var adaptiveStreamSize: CGSize { .zero }

    @MainActor
    func attach(_ track: VideoTrack) {
        let object = track as Track
        if let attachedObject, attachedObject === object { return }
        detach()
        attachedObject = object
        track.add(videoRenderer: self)
        detachRenderer = { [weak self] in
            guard let self else { return }
            track.remove(videoRenderer: self)
        }
    }

    @MainActor
    func detach() {
        detachRenderer?()
        detachRenderer = nil
        attachedObject = nil
    }

    nonisolated func render(frame: VideoFrame) {
        ingestor.submit(frame)
    }
}

/// Background ingest so `render(frame:)` does not convert frames on the WebRTC callback thread.
private final class RemoteSignIngestor: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.aslsubtitles.call.remote-sign", qos: .userInitiated)
    private let callbackLock = NSLock()
    private var callback: ((CMSampleBuffer) -> Void)?
    private var seen = 0
    private var busy = false

    var onSampleBuffer: ((CMSampleBuffer) -> Void)? {
        get {
            callbackLock.lock()
            defer { callbackLock.unlock() }
            return callback
        }
        set {
            callbackLock.lock()
            callback = newValue
            callbackLock.unlock()
        }
    }

    func submit(_ frame: VideoFrame) {
        queue.async { [weak self] in
            self?.process(frame)
        }
    }

    private func process(_ frame: VideoFrame) {
        seen += 1
        // ~10 fps from a 30 fps stream. Skip if the previous convert is still running.
        guard seen % 3 == 0, !busy else { return }
        busy = true
        defer { busy = false }
        guard let sample = frame.toCMSampleBuffer() else { return }
        callbackLock.lock()
        let handler = callback
        callbackLock.unlock()
        guard let handler else { return }
        DispatchQueue.main.async {
            handler(sample)
        }
    }
}
