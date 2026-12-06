import ARKit
import SceneKit
import SwiftUI

struct ARPreview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.debugOptions = [.showFeaturePoints]
        return v
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}

struct ContentView: View {
    @EnvironmentObject var rec: Recorder
    @EnvironmentObject var up: Uploader
    @State private var manualAddr = ""
    @State private var name = "E1_simple"
    @State private var notes = ""
    @State private var shareURL: URL?
    @State private var showList = false
    @State private var zipping = false
    private let presets = ["calib", "E1_simple", "E2_markerloss", "E3_loop", "E4_repeat", "E5_difficult"]

    var body: some View {
        ZStack(alignment: .top) {
            ARPreview(session: rec.session).ignoresSafeArea()
            VStack(spacing: 8) {
                status
                Spacer()
                if rec.isRecording { waypoints }
                controls
            }
            .padding()
        }
        .onAppear { rec.startSession() }
        .sheet(isPresented: $showList) { list }
        .sheet(item: $shareURL) { u in ShareSheet(items: [u]) }
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Circle().fill(rec.isRecording ? .red : .gray).frame(width: 12, height: 12)
                Text(rec.isRecording ? "REC \(String(format: "%.1f", rec.duration)) s" : "ready").bold()
                Spacer()
                Text("tracking: \(rec.trackingText)")
                    .foregroundColor(rec.trackingText == "normal" ? .green : .orange)
            }
            Text("camera \(String(format: "%.1f", rec.cameraHz)) Hz  |  IMU \(String(format: "%.0f", rec.imuHz)) Hz  |  LiDAR \(rec.depthAvailable ? "on" : "off")")
            Text("video \(rec.resolution)")
            Text("saved: \(rec.framesSaved) frames, \(rec.depthSaved) depth, \(rec.imuSaved) IMU, dropped \(rec.dropped)")
            Text(String(format: "ARKit position (reference): x %.2f  y %.2f  z %.2f m", rec.position.x, rec.position.y, rec.position.z))
            if !rec.lastWaypoint.isEmpty { Text("last waypoint: \(rec.lastWaypoint)").foregroundColor(.yellow) }
            Text(up.connected ? "Mac: connected ✓ \(up.macName)" : "Mac: not found (same Wi-Fi? dashboard open?)")
                .foregroundColor(up.connected ? .green : .orange)
            if !up.status.isEmpty { Text(up.status) }
            if up.uploading { ProgressView(value: up.progress).tint(.green) }
        }
        .font(.system(size: 13, design: .monospaced))
        .foregroundColor(.white)
        .padding(10)
        .background(.black.opacity(0.6))
        .cornerRadius(10)
    }

    private var waypoints: some View {
        HStack {
            ForEach(["WP0", "WP1", "WP2", "WP3"], id: \.self) { w in
                Button(w) { rec.waypoint(w) }
                    .font(.headline).padding(.vertical, 12).frame(maxWidth: .infinity)
                    .background(.yellow).foregroundColor(.black).cornerRadius(10)
            }
        }
    }

    private var controls: some View {
        VStack(spacing: 8) {
            if !rec.isRecording {
                Picker("Experiment", selection: $name) {
                    ForEach(presets, id: \.self) { Text($0) }
                }
                .pickerStyle(.menu)
                .padding(6).background(.white.opacity(0.85)).cornerRadius(8)
                TextField("notes (lighting, speed, ...)", text: $notes)
                    .textFieldStyle(.roundedBorder)
            }
            HStack {
                Button(rec.isRecording ? "STOP" : (rec.finishing ? "saving…" : "START")) {
                    if rec.isRecording { rec.stop() } else {
                        rec.experimentName = name
                        rec.notes = notes
                        rec.start()
                    }
                }
                .font(.title2.bold()).frame(maxWidth: .infinity).padding()
                .background(rec.isRecording ? .red : (rec.finishing ? .gray : .green)).foregroundColor(.white).cornerRadius(12)
                .disabled(rec.finishing)
                if !rec.isRecording {
                    Button("Recordings") { rec.refreshList(); showList = true }
                        .padding().background(.blue).foregroundColor(.white).cornerRadius(12)
                }
            }
            if !rec.isRecording {
                Text("Start ke baad 3 s bilkul ruko. Stop se pehle 2 s ruko.")
                    .font(.footnote).foregroundColor(.white).padding(4).background(.black.opacity(0.5)).cornerRadius(6)
            }
        }
    }

    private var list: some View {
        NavigationStack {
            List {
                Section("Mac connection") {
                    Text(up.connected ? "connected ✓ \(up.macURL)" : "not connected: \(up.macURL.isEmpty ? "searching…" : up.macURL)")
                        .font(.footnote)
                    HStack {
                        TextField("Mac address, e.g. 192.168.1.5", text: $manualAddr)
                            .textInputAutocapitalization(.never).keyboardType(.URL)
                        Button("Set") { up.setManual(manualAddr) }
                    }
                    Toggle("Send to Mac automatically after Stop", isOn: Binding(get: { up.autoUpload }, set: { up.setAuto($0) }))
                    if !up.status.isEmpty { Text(up.status).font(.footnote) }
                }
                if zipping { Text("zipping...") }
                ForEach(rec.recordings, id: \.self) { u in
                    HStack {
                        Text((up.uploaded.contains(u.lastPathComponent) ? "✓ " : "") + u.lastPathComponent)
                            .font(.system(size: 13, design: .monospaced))
                        Spacer()
                        Button("Mac") { up.enqueue(u) }
                            .buttonStyle(.bordered).disabled(!up.connected)
                        Button("Share") {
                            zipping = true
                            rec.zip(u) { z in zipping = false; shareURL = z }
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    .swipeActions { Button("Delete", role: .destructive) { rec.delete(u) } }
                }
            }
            .navigationTitle("Recordings")
            .toolbar { Button("Close") { showList = false } }
        }
    }
}

extension URL: @retroactive Identifiable {
    public var id: String { absoluteString }
}
