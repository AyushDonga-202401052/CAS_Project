import ARKit
import AVFoundation
import CoreMotion
import Foundation
import UIKit

/// One recording: its own files, writer and counters. Every write captures the session object,
/// so finishing one recording can never touch the files of the next one.
final class RecSession {
    let dir: URL
    let name: String
    let notes: String
    let start = Date()
    let frames: FileHandle
    let imu: FileHandle
    let depth: FileHandle
    let wp: FileHandle
    // arQueue only
    var writer: AVAssetWriter?
    var input: AVAssetWriterInput?
    var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    var firstT: Double?
    var frameIndex = 0
    var width = 0, height = 0
    var dropped = 0
    var lastT = -1.0                         // encQueue: last appended timestamp
    var dropBusy = 0, dropNotReady = 0, dropAppend = 0, dropOrder = 0   // encQueue / arQueue
    var writerError = ""
    var pool: CVPixelBufferPool?           // our own buffers (arQueue)
    var pending = 0                         // frames waiting in the encode queue (guarded by pendingLock)
    let pendingLock = NSLock()
    // ioQueue only
    var nFrames = 0, nDepth = 0, nImu = 0

    init?(dir: URL, name: String, notes: String) {
        self.dir = dir
        self.name = name
        self.notes = notes
        let fm = FileManager.default
        do { try fm.createDirectory(at: dir.appendingPathComponent("depth"), withIntermediateDirectories: true) } catch { return nil }
        func open(_ file: String, _ header: String) -> FileHandle? {
            let u = dir.appendingPathComponent(file)
            guard fm.createFile(atPath: u.path, contents: header.data(using: .utf8)),
                  let h = try? FileHandle(forWritingTo: u) else { return nil }
            h.seekToEndOfFile()
            return h
        }
        guard let f = open("frames.csv", "frame,t,fx,fy,cx,cy,ar_tx,ar_ty,ar_tz,ar_qx,ar_qy,ar_qz,ar_qw,tracking\n"),
              let i = open("imu.csv", "t,ax,ay,az,gx,gy,gz\n"),
              let d = open("depth.csv", "frame,t,file,conf_file,width,height\n"),
              let w = open("waypoints.csv", "t,name\n") else { return nil }
        frames = f; imu = i; depth = d; wp = w
    }

    func closeFiles() {
        for h in [frames, imu, depth, wp] { try? h.close() }
    }
}

/// Records ARKit camera frames (video), LiDAR depth, ARKit poses (reference only) and CoreMotion IMU.
/// Every timestamp is the iOS system uptime clock, so camera and IMU are synchronised by construction.
///
/// Output folder (Documents/<name>_<date>/), the format slam/dataset.py reads:
///   video.mp4, frames.csv, imu.csv, depth.csv + depth/*.bin, waypoints.csv, meta.json, manifest.json
final class Recorder: NSObject, ObservableObject, ARSessionDelegate {
    // UI state (main thread)
    @Published var isRecording = false
    @Published var finishing = false
    @Published var trackingText = "starting"
    @Published var cameraHz = 0.0
    @Published var imuHz = 0.0
    @Published var depthAvailable = false
    @Published var framesSaved = 0
    @Published var depthSaved = 0
    @Published var imuSaved = 0
    @Published var dropped = 0
    @Published var duration = 0.0
    @Published var position = SIMD3<Float>(0, 0, 0)
    @Published var lastWaypoint = ""
    @Published var recordings: [URL] = []
    @Published var resolution = ""

    let session = ARSession()
    private let motion = CMMotionManager()
    private let motionQueue = OperationQueue()
    private let arQueue = DispatchQueue(label: "ar.frames", qos: .userInitiated)
    private let ioQueue = DispatchQueue(label: "io.write", qos: .utility)
    private let encQueue = DispatchQueue(label: "video.encode", qos: .userInitiated)
    private let depthEvery = 3

    private let lock = NSLock()
    private var _cur: RecSession?
    private var current: RecSession? {
        get { lock.lock(); defer { lock.unlock() }; return _cur }
        set { lock.lock(); _cur = newValue; lock.unlock() }
    }

    // rate meters
    private var camTimes: [Double] = []      // arQueue
    private var imuTimes: [Double] = []      // motionQueue
    private var lastUI = 0.0

    var onFinished: ((URL) -> Void)?         // main queue, when a recording is complete on disk
    var experimentName = "E1_simple"
    var notes = ""

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = arQueue
        motionQueue.maxConcurrentOperationCount = 1
        refreshList()
    }

    // MARK: session

    func startSession() {
        let cfg = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            cfg.frameSemantics.insert(.sceneDepth)
        }
        if let f = ARWorldTrackingConfiguration.supportedVideoFormats.first(where: {
            $0.imageResolution == CGSize(width: 1920, height: 1440) && $0.framesPerSecond == 30
        }) {
            cfg.videoFormat = f
        }
        cfg.isAutoFocusEnabled = false        // fixed focus: the calibration stays valid
        cfg.worldAlignment = .gravity
        session.run(cfg, options: [.resetTracking, .removeExistingAnchors])
        let r = cfg.videoFormat.imageResolution
        resolution = "\(Int(r.width))x\(Int(r.height)) @ \(cfg.videoFormat.framesPerSecond) fps"
        depthAvailable = cfg.frameSemantics.contains(.sceneDepth)
        startMotion()
    }

    private func startMotion() {
        guard motion.isDeviceMotionAvailable, !motion.isDeviceMotionActive else { return }
        motion.deviceMotionUpdateInterval = 1.0 / 100.0
        motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] m, _ in
            guard let self, let m else { return }
            let t = m.timestamp
            self.imuTimes.append(t)
            if self.imuTimes.count > 200 { self.imuTimes.removeFirst(self.imuTimes.count - 200) }
            if self.imuTimes.count % 50 == 0 {
                let ih = Self.rate(self.imuTimes)
                DispatchQueue.main.async { self.imuHz = ih }
            }
            guard let s = self.current else { return }
            // specific force in m/s^2 (+g up at rest), device frame
            let g = 9.81
            let line = String(format: "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", t,
                              -(m.gravity.x + m.userAcceleration.x) * g,
                              -(m.gravity.y + m.userAcceleration.y) * g,
                              -(m.gravity.z + m.userAcceleration.z) * g,
                              m.rotationRate.x, m.rotationRate.y, m.rotationRate.z)
            self.ioQueue.async {
                s.imu.write(Data(line.utf8))
                s.nImu += 1
            }
        }
    }

    // MARK: recording

    func start() {
        guard current == nil else { return }
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        let safe = experimentName.replacingOccurrences(of: " ", with: "_")
        let dir = Self.documents.appendingPathComponent("\(safe)_\(fmt.string(from: Date()))")
        guard let s = RecSession(dir: dir, name: experimentName, notes: notes) else { return }
        framesSaved = 0; depthSaved = 0; imuSaved = 0; dropped = 0; lastWaypoint = ""; duration = 0
        current = s
        isRecording = true
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func stop() {
        guard let s = current else { return }
        current = nil                         // new frames / IMU samples stop going to s
        isRecording = false
        finishing = true
        UIApplication.shared.isIdleTimerDisabled = false
        encQueue.async {
            let done = {
                self.ioQueue.async {           // after every queued write of s
                    s.closeFiles()
                    self.writeMeta(s)
                    DispatchQueue.main.async {
                        self.finishing = false
                        self.refreshList()
                        self.onFinished?(s.dir)
                    }
                }
            }
            if let w = s.writer, w.status == .writing {
                s.input?.markAsFinished()
                w.finishWriting(completionHandler: done)
            } else {
                done()
            }
        }
    }

    func waypoint(_ name: String) {
        guard let s = current else { return }
        let t = ProcessInfo.processInfo.systemUptime   // same clock as ARFrame / CMDeviceMotion
        ioQueue.async { s.wp.write(Data(String(format: "%.6f,%@\n", t, name).utf8)) }
        lastWaypoint = "\(name) @ \(String(format: "%.1f", Date().timeIntervalSince(s.start))) s"
    }

    private func writeMeta(_ s: RecSession) {
        let meta: [String: Any] = [
            "device": "iPhone " + Self.modelId(), "ios": UIDevice.current.systemVersion,
            "width": s.width, "height": s.height, "fps": 30, "video": "video.mp4",
            "lidar_depth": depthAvailable, "depth_every": depthEvery,
            "frames": s.nFrames, "depth_maps": s.nDepth, "imu_samples": s.nImu, "dropped_frames": s.dropped,
            "drop_reasons": ["encoder_busy": s.dropBusy, "not_ready": s.dropNotReady, "append_failed": s.dropAppend,
                             "timestamp_order": s.dropOrder],
            "writer_status": s.writer?.status.rawValue ?? -1, "writer_error": s.writerError,
            "imu": "CMDeviceMotion 100 Hz: specific force -(gravity+userAcceleration)*9.81, rotationRate",
            "clock": "iOS system uptime (ARFrame.timestamp, CMDeviceMotion.timestamp)",
            "created": ISO8601DateFormatter().string(from: s.start),
            "synthetic": false, "app": "VIRecorder 1.2",
        ]
        let manifest: [String: Any] = ["experiment": s.name, "notes": s.notes]
        if let d = try? JSONSerialization.data(withJSONObject: meta, options: .prettyPrinted) {
            try? d.write(to: s.dir.appendingPathComponent("meta.json"))
        }
        if let d = try? JSONSerialization.data(withJSONObject: manifest, options: .prettyPrinted) {
            try? d.write(to: s.dir.appendingPathComponent("manifest.json"))
        }
    }

    // MARK: ARSessionDelegate (arQueue)

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let t = frame.timestamp
        camTimes.append(t)
        if camTimes.count > 60 { camTimes.removeFirst(camTimes.count - 60) }
        let cam = frame.camera
        let s = current
        if t - lastUI > 0.25 {
            lastUI = t
            let ch = Self.rate(camTimes)
            let pos = SIMD3<Float>(cam.transform.columns.3.x, cam.transform.columns.3.y, cam.transform.columns.3.z)
            let tr = Self.trackingString(cam.trackingState)
            DispatchQueue.main.async { self.cameraHz = ch; self.position = pos; self.trackingText = tr }
            if let s {
                let dropped = s.dropped
                ioQueue.async {
                    let a = (s.nFrames, s.nDepth, s.nImu)
                    let dur = Date().timeIntervalSince(s.start)
                    DispatchQueue.main.async {
                        self.framesSaved = a.0; self.depthSaved = a.1; self.imuSaved = a.2
                        self.dropped = dropped; self.duration = dur
                    }
                }
            }
        }
        guard let s else { return }
        // Keep this delegate fast: ARKit stops delivering frames while it is blocked.
        let src = frame.capturedImage
        if s.pool == nil { s.pool = Self.makePool(like: src) }
        s.pendingLock.lock()
        let busy = s.pending >= 8
        if !busy { s.pending += 1 }
        s.pendingLock.unlock()
        var copy: CVPixelBuffer?
        guard !busy, let pool = s.pool,
              CVPixelBufferPoolCreatePixelBuffer(nil, pool, &copy) == kCVReturnSuccess, let dst = copy,
              Self.copyPixels(src, dst) else {
            if !busy { s.pendingLock.lock(); s.pending -= 1; s.pendingLock.unlock() }
            s.dropped += 1
            if busy { s.dropBusy += 1 }
            return
        }
        let K = cam.intrinsics, T = cam.transform, q = simd_quatf(T)
        let tracking: Int
        switch cam.trackingState {
        case .normal: tracking = 2
        case .limited: tracking = 1
        default: tracking = 0
        }
        let rest = String(format: "%.6f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.6f,%.6f,%.6f,%.6f,%d\n",
                          t, K.columns.0.x, K.columns.1.y, K.columns.2.x, K.columns.2.y,
                          T.columns.3.x, T.columns.3.y, T.columns.3.z,
                          q.imag.x, q.imag.y, q.imag.z, q.real, tracking)
        let rawDepth = frame.sceneDepth.map { Self.rawDepth($0) }
        encQueue.async {
            defer { s.pendingLock.lock(); s.pending -= 1; s.pendingLock.unlock() }
            if s.writer == nil { self.setupWriter(s, dst, t) }
            // the encoder fails permanently on a non-increasing timestamp: skip such frames
            guard t > s.lastT + 0.001 else {
                s.dropOrder += 1
                self.arQueue.async { s.dropped += 1 }
                return
            }
            guard let w = s.writer, w.status == .writing, let input = s.input, let adaptor = s.adaptor else {
                if let e = s.writer?.error { s.writerError = "\(e)" }
                s.dropNotReady += 1
                self.arQueue.async { s.dropped += 1 }
                return
            }
            guard input.isReadyForMoreMediaData else {
                s.dropNotReady += 1
                self.arQueue.async { s.dropped += 1 }
                return
            }
            let pts = CMTime(seconds: t - (s.firstT ?? t), preferredTimescale: 600_000)
            guard adaptor.append(dst, withPresentationTime: pts) else {
                s.dropAppend += 1
                if let e = w.error { s.writerError = "\(e)" }
                self.arQueue.async { s.dropped += 1 }
                return
            }
            s.lastT = t
            let n = s.frameIndex
            s.frameIndex += 1
            let withDepth = (n % self.depthEvery == 0) ? rawDepth : nil
            self.ioQueue.async {
                s.frames.write(Data("\(n),\(rest)".utf8))
                s.nFrames += 1
                if let raw = withDepth {
                    let (d, c, w, h) = Self.convertDepth(raw)
                    let name = String(format: "depth/%06d.bin", n), cname = String(format: "depth/%06d_conf.bin", n)
                    try? d.write(to: s.dir.appendingPathComponent(name))
                    try? c.write(to: s.dir.appendingPathComponent(cname))
                    s.depth.write(Data(String(format: "%d,%.6f,%@,%@,%d,%d\n", n, t, name, cname, w, h).utf8))
                    s.nDepth += 1
                }
            }
        }
    }

    private func setupWriter(_ s: RecSession, _ pb: CVPixelBuffer, _ t: Double) {
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        s.width = w; s.height = h
        guard let writer = try? AVAssetWriter(outputURL: s.dir.appendingPathComponent("video.mp4"), fileType: .mp4) else { return }
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 16_000_000,
                                              AVVideoMaxKeyFrameIntervalKey: 30,
                                              AVVideoAllowFrameReorderingKey: false],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: CVPixelBufferGetPixelFormatType(pb),
            kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
        ]
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
        guard writer.canAdd(input) else { return }
        writer.add(input)
        guard writer.startWriting() else { return }
        writer.startSession(atSourceTime: .zero)
        s.writer = writer; s.input = input; s.adaptor = ad
        s.firstT = t
    }

    // MARK: helpers

    static func copyPixels(_ src: CVPixelBuffer, _ dst: CVPixelBuffer) -> Bool {
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(dst, [])
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
        }
        let planes = CVPixelBufferGetPlaneCount(src)
        guard planes == CVPixelBufferGetPlaneCount(dst) else { return false }
        for p in 0..<max(planes, 1) {
            let sp = planes > 0 ? CVPixelBufferGetBaseAddressOfPlane(src, p) : CVPixelBufferGetBaseAddress(src)
            let dp = planes > 0 ? CVPixelBufferGetBaseAddressOfPlane(dst, p) : CVPixelBufferGetBaseAddress(dst)
            guard let sp, let dp else { return false }
            let sRow = planes > 0 ? CVPixelBufferGetBytesPerRowOfPlane(src, p) : CVPixelBufferGetBytesPerRow(src)
            let dRow = planes > 0 ? CVPixelBufferGetBytesPerRowOfPlane(dst, p) : CVPixelBufferGetBytesPerRow(dst)
            let rows = planes > 0 ? CVPixelBufferGetHeightOfPlane(src, p) : CVPixelBufferGetHeight(src)
            if sRow == dRow {
                memcpy(dp, sp, sRow * rows)
            } else {
                let n = min(sRow, dRow)
                for r in 0..<rows { memcpy(dp + r * dRow, sp + r * sRow, n) }
            }
        }
        return true
    }

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    func refreshList() {
        let urls = (try? FileManager.default.contentsOfDirectory(at: Self.documents, includingPropertiesForKeys: nil)) ?? []
        recordings = urls.filter { $0.hasDirectoryPath }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    func delete(_ url: URL) {
        try? FileManager.default.removeItem(at: url)
        refreshList()
    }

    func zip(_ url: URL, done: @escaping (URL?) -> Void) { Self.zipFolder(url, done: done) }

    /// Zip a recording folder (NSFileCoordinator produces a .zip for directories).
    static func zipFolder(_ url: URL, done: @escaping (URL?) -> Void) {
        DispatchQueue.global().async {
            var out: URL?
            var err: NSError?
            NSFileCoordinator().coordinate(readingItemAt: url, options: .forUploading, error: &err) { zipURL in
                let dst = FileManager.default.temporaryDirectory.appendingPathComponent(url.lastPathComponent + ".zip")
                try? FileManager.default.removeItem(at: dst)
                try? FileManager.default.copyItem(at: zipURL, to: dst)
                out = dst
            }
            DispatchQueue.main.async { done(out) }
        }
    }

    /// Fast copy of the LiDAR maps inside the ARKit delegate; conversion happens later on ioQueue.
    struct RawDepth { let depth: Data; let conf: Data?; let w: Int; let h: Int; let rowBytes: Int; let confRow: Int }

    static func rawDepth(_ sd: ARDepthData) -> RawDepth {
        let dm = sd.depthMap
        CVPixelBufferLockBaseAddress(dm, .readOnly)
        let w = CVPixelBufferGetWidth(dm), h = CVPixelBufferGetHeight(dm), rb = CVPixelBufferGetBytesPerRow(dm)
        let d = Data(bytes: CVPixelBufferGetBaseAddress(dm)!, count: rb * h)
        CVPixelBufferUnlockBaseAddress(dm, .readOnly)
        var c: Data?
        var crb = 0
        if let cm = sd.confidenceMap {
            CVPixelBufferLockBaseAddress(cm, .readOnly)
            crb = CVPixelBufferGetBytesPerRow(cm)
            c = Data(bytes: CVPixelBufferGetBaseAddress(cm)!, count: crb * CVPixelBufferGetHeight(cm))
            CVPixelBufferUnlockBaseAddress(cm, .readOnly)
        }
        return RawDepth(depth: d, conf: c, w: w, h: h, rowBytes: rb, confRow: crb)
    }

    /// Float32 metres -> little-endian UInt16 millimetres, confidence -> UInt8, both without row padding.
    static func convertDepth(_ r: RawDepth) -> (Data, Data, Int, Int) {
        var mm = [UInt16](repeating: 0, count: r.w * r.h)
        r.depth.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            for y in 0..<r.h {
                for x in 0..<r.w {
                    let v = buf.load(fromByteOffset: y * r.rowBytes + x * 4, as: Float32.self)
                    mm[y * r.w + x] = v.isFinite && v > 0 ? UInt16(min(65535, v * 1000)) : 0
                }
            }
        }
        var conf = [UInt8](repeating: 2, count: r.w * r.h)
        if let c = r.conf {
            c.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
                for y in 0..<r.h { for x in 0..<r.w { conf[y * r.w + x] = buf[y * r.confRow + x] } }
            }
        }
        return (mm.withUnsafeBufferPointer { Data(buffer: $0) }, Data(conf), r.w, r.h)
    }

    static func makePool(like pb: CVPixelBuffer) -> CVPixelBufferPool? {
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: CVPixelBufferGetPixelFormatType(pb),
            kCVPixelBufferWidthKey as String: CVPixelBufferGetWidth(pb),
            kCVPixelBufferHeightKey as String: CVPixelBufferGetHeight(pb),
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
        ]
        var pool: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey as String: 12] as CFDictionary,
                                attrs as CFDictionary, &pool)
        return pool
    }

    static func rate(_ ts: [Double]) -> Double {
        guard ts.count > 2, let a = ts.first, let b = ts.last, b > a else { return 0 }
        return Double(ts.count - 1) / (b - a)
    }

    static func trackingString(_ s: ARCamera.TrackingState) -> String {
        switch s {
        case .normal: return "normal"
        case .notAvailable: return "not available"
        case .limited(let r):
            switch r {
            case .initializing: return "limited: initializing"
            case .excessiveMotion: return "limited: too fast"
            case .insufficientFeatures: return "limited: low texture"
            case .relocalizing: return "limited: relocalizing"
            @unknown default: return "limited"
            }
        }
    }

    static func modelId() -> String {
        var s = utsname()
        uname(&s)
        return withUnsafePointer(to: &s.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
    }
}
