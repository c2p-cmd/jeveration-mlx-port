// A minimal app around the package. It reads the weights from Documents/weights. Started with `-prompt "<text>"`, it draws that
// image at once; every image is also written to Documents/last.png and its time and memory are printed.
import Jeveration
import MLX
import Photos
import SwiftUI

@main
struct JeverationApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

/// memory iOS still allows this app, in MB
func availableMB() -> Int { os_proc_available_memory() >> 20 }

func saveToPhotos(_ image: UIImage) async throws {
    guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
        throw CocoaError(.userCancelled, userInfo: [NSLocalizedDescriptionKey: "Allow it in Settings > Apps > Jeveration > Photos."])
    }
    let png = image.pngData()!
    try await PHPhotoLibrary.shared().performChanges {
        PHAssetCreationRequest.forAsset().addResource(with: .photo, data: png, options: nil)
    }
}

/// loads the model once and keeps the work off the main thread
actor Generator {
    private var pipeline: JeverationPipeline?

    func load() async throws {
        Memory.cacheLimit = 32 << 20
        pipeline = try await JeverationPipeline(folder: .documentsDirectory.appending(path: "weights"))
    }

    func image(_ prompt: String, seed: UInt64) -> (UIImage, String)? {
        guard let pipeline else { return nil }
        Memory.peakMemory = 0
        var image: CGImage?
        let time = ContinuousClock().measure { image = pipeline.textToImage(prompt, seed: seed) }
        let seconds = Double(time.components.seconds) + Double(time.components.attoseconds) / 1e18
        let ui = UIImage(cgImage: image!)
        try? ui.pngData()?.write(to: .documentsDirectory.appending(path: "last.png"))
        return (ui, String(format: "%.2f s, peak %d MB, %d MB left", seconds, Memory.peakMemory >> 20, availableMB()))
    }
}

struct ContentView: View {
    @State private var prompt = UserDefaults.standard.string(forKey: "prompt") ?? "A dragon's egg in a teacup"
    @State private var seed: UInt64 = 0
    @State private var image: UIImage?
    @State private var status = "Loading the model"
    @State private var busy = true
    @State private var generator = Generator()

    var body: some View {
        VStack(spacing: 16) {
            Group {
                if let image {
                    Image(uiImage: image).resizable().scaledToFit().accessibilityLabel(prompt)
                } else {
                    Rectangle().fill(.quaternary).aspectRatio(1, contentMode: .fit)
                }
            }
            .clipShape(.rect(cornerRadius: 16))
            TextField("Prompt", text: $prompt, axis: .vertical).textFieldStyle(.roundedBorder)
            Button("Generate") { Task { await generate() } }
                .buttonStyle(.borderedProminent).disabled(busy || prompt.isEmpty)
            if let image {
                HStack(spacing: 16) {
                    Button("Save to Photos", systemImage: "square.and.arrow.down") { Task { await save(image) } }
                    ShareLink(item: Image(uiImage: image), preview: SharePreview(prompt, image: Image(uiImage: image)))
                }
                .buttonStyle(.bordered)
            }
            Text(status).font(.footnote).foregroundStyle(.secondary)
            Spacer()
        }
        .padding()
        .task {
            report("\(availableMB()) MB allowed before loading")
            do {
                try await generator.load()
                report("Ready, \(availableMB()) MB left")
                busy = false
                if UserDefaults.standard.string(forKey: "prompt") != nil { for _ in 0 ..< 5 { await generate() } }
            } catch {
                report("Put the weights folder in this app's Documents as \"weights\". \(error.localizedDescription)")
            }
        }
    }

    private func report(_ text: String) {
        status = text
        print(text)
    }

    private func save(_ image: UIImage) async {
        do {
            try await saveToPhotos(image)
            report("Saved to Photos")
        } catch {
            report("Not saved. \(error.localizedDescription)")
        }
    }

    private func generate() async {
        busy = true
        if let (new, text) = await generator.image(prompt, seed: seed) {
            image = new
            report("Seed \(seed): \(text)")
            seed += 1
        }
        busy = false
    }
}
