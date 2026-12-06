import SwiftUI

@main
struct VIRecorderApp: App {
    @StateObject private var recorder = Recorder()
    @StateObject private var uploader = Uploader()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(recorder)
                .environmentObject(uploader)
                .onAppear {
                    uploader.start()
                    recorder.onFinished = { [weak uploader] dir in
                        guard let uploader, uploader.autoUpload else { return }
                        uploader.enqueue(dir)
                    }
                }
        }
    }
}
