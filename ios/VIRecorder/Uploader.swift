import Foundation

/// Finds the Mac (Bonjour _visilam._tcp, or a typed address), shows whether it is reachable,
/// and uploads a finished recording as a zip. Upload starts automatically after Stop.
final class Uploader: NSObject, ObservableObject, NetServiceBrowserDelegate, NetServiceDelegate, URLSessionTaskDelegate {
    @Published var macURL: String = UserDefaults.standard.string(forKey: "macURL") ?? ""
    @Published var connected = false
    @Published var macName = ""
    @Published var status = ""
    @Published var progress: Double = 0
    @Published var uploading = false
    @Published var autoUpload: Bool = UserDefaults.standard.object(forKey: "autoUpload") as? Bool ?? true
    @Published var uploaded: Set<String> = Set(UserDefaults.standard.stringArray(forKey: "uploaded") ?? [])

    private let browser = NetServiceBrowser()
    private var services: [NetService] = []
    private var timer: Timer?
    private lazy var session = URLSession(configuration: .default, delegate: self, delegateQueue: .main)
    private var queue: [URL] = []

    func start() {
        browser.delegate = self
        browser.searchForServices(ofType: "_visilam._tcp.", inDomain: "local.")
        timer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in self?.ping() }
        ping()
    }

    func setManual(_ s: String) {
        var u = s.trimmingCharacters(in: .whitespaces)
        if !u.isEmpty && !u.hasPrefix("http") { u = "http://" + u }
        if !u.isEmpty && !u.dropFirst(7).contains(":") { u += ":8502" }
        macURL = u
        UserDefaults.standard.set(u, forKey: "macURL")
        ping()
    }

    func setAuto(_ v: Bool) {
        autoUpload = v
        UserDefaults.standard.set(v, forKey: "autoUpload")
    }

    // MARK: Bonjour
    func netServiceBrowser(_ b: NetServiceBrowser, didFind s: NetService, moreComing: Bool) {
        services.append(s)
        s.delegate = self
        s.resolve(withTimeout: 5)
    }

    func netServiceDidResolveAddress(_ s: NetService) {
        guard let host = s.hostName else { return }
        let h = host.hasSuffix(".") ? String(host.dropLast()) : host
        macURL = "http://\(h):\(s.port)"
        macName = s.name
        UserDefaults.standard.set(macURL, forKey: "macURL")
        ping()
    }

    // MARK: reachability
    func ping() {
        guard let u = URL(string: macURL + "/ping") else { connected = false; return }
        var r = URLRequest(url: u)
        r.timeoutInterval = 2
        URLSession.shared.dataTask(with: r) { data, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200
            var name = ""
            if ok, let data, let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                name = j["host"] as? String ?? ""
            }
            DispatchQueue.main.async {
                let was = self.connected
                self.connected = ok
                if ok && !name.isEmpty { self.macName = name }
                if ok && !was { self.drain() }
            }
        }.resume()
    }

    // MARK: upload
    func enqueue(_ folder: URL) {
        if !queue.contains(folder) { queue.append(folder) }
        drain()
    }

    private func drain() {
        guard connected, !uploading, let next = queue.first else {
            if !connected && !queue.isEmpty { status = "waiting for Mac (\(queue.count) queued)" }
            return
        }
        uploading = true
        progress = 0
        status = "zipping \(next.lastPathComponent)"
        Recorder.zipFolder(next) { zip in
            guard let zip, var comps = URLComponents(string: self.macURL + "/upload") else {
                self.finish(next, ok: false, msg: "zip failed")
                return
            }
            comps.queryItems = [URLQueryItem(name: "name", value: next.lastPathComponent)]
            var req = URLRequest(url: comps.url!)
            req.httpMethod = "POST"
            req.setValue("application/zip", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 600
            self.status = "sending \(next.lastPathComponent)"
            self.session.uploadTask(with: req, fromFile: zip) { _, resp, err in
                try? FileManager.default.removeItem(at: zip)
                let ok = (resp as? HTTPURLResponse)?.statusCode == 200 && err == nil
                self.finish(next, ok: ok, msg: err?.localizedDescription ?? "")
            }.resume()
        }
    }

    private func finish(_ folder: URL, ok: Bool, msg: String) {
        uploading = false
        if ok {
            queue.removeAll { $0 == folder }
            uploaded.insert(folder.lastPathComponent)
            UserDefaults.standard.set(Array(uploaded), forKey: "uploaded")
            status = "✓ sent \(folder.lastPathComponent) — Mac is processing it"
            drain()
        } else {
            status = "upload failed: \(msg) (will retry)"
            DispatchQueue.main.asyncAfter(deadline: .now() + 5) { self.drain() }
        }
    }

    func urlSession(_ s: URLSession, task: URLSessionTask, didSendBodyData _: Int64, totalBytesSent sent: Int64,
                    totalBytesExpectedToSend total: Int64) {
        if total > 0 {
            progress = Double(sent) / Double(total)
            status = String(format: "sending… %.0f%%  (%.0f MB)", progress * 100, Double(total) / 1e6)
        }
    }
}
