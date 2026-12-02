import Foundation
import ImageIO
import Jeveration
import UniformTypeIdentifiers

let usage = """
    usage: jeveration-generate --weights <folder> --prompt <text> [--prompt <text> ...] [--seed 0] [--out samples]
    Writes <out>/<index>.png for every prompt; image i is drawn with seed + i.
    """

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

var weights: String?
var prompts = [String]()
var seed: UInt64 = 0
var out = "samples"
var args = CommandLine.arguments.dropFirst()
while let name = args.popFirst() {
    guard let value = args.popFirst() else { fail(usage) }
    switch name {
    case "--weights": weights = value
    case "--prompt": prompts.append(value)
    case "--out": out = value
    case "--seed":
        guard let number = UInt64(value) else { fail("--seed takes a whole number, not \(value)") }
        seed = number
    default: fail(usage)
    }
}
guard let weights, !prompts.isEmpty else { fail(usage) }

do {
    let clock = ContinuousClock()
    var start = clock.now
    let pipeline = try await JeverationPipeline(folder: URL(filePath: weights))
    print("loaded in \(clock.now - start)")
    try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
    for (i, prompt) in prompts.enumerated() {
        start = clock.now
        let image = pipeline.textToImage(prompt, seed: seed &+ UInt64(i))
        let time = clock.now - start
        let url = URL(filePath: out).appending(path: String(format: "%05d.png", i))
        guard let file = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            fail("cannot write \(url.path)")
        }
        CGImageDestinationAddImage(file, image, nil)
        guard CGImageDestinationFinalize(file) else { fail("cannot write \(url.path)") }
        print("\(url.path) (\(time)): \(prompt)")
    }
} catch {
    fail("\(error)")
}
