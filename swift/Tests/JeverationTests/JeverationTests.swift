// Against the Python MLX port. Needs a weights folder, with swift/make_reference.py run on it: JEVERATION_WEIGHTS, or
// ../weights/mlx-int4. Without one, only the CLIP tokenizer is tested.
import Foundation
import MLX
import MLXNN
import Testing

@testable import Jeveration

struct Row: Decodable {
    let prompt: String
    let qwen: [Int32]
    let clip: [Int32]
}

let rows = try! JSONDecoder().decode(
    [Row].self, from: Data(contentsOf: Bundle.module.url(forResource: "tokens", withExtension: "json")!))
let folder = URL(
    filePath: ProcessInfo.processInfo.environment["JEVERATION_WEIGHTS"]
        ?? URL(filePath: #filePath).appending(path: "../../../../weights/mlx-int4").standardized.path)
let reference = folder.appending(path: "swift_reference.safetensors")

@Test func clipTokens() throws {
    let tokenizer = try ClipTokenizer()
    for row in rows { #expect(tokenizer.encode(row.prompt) == row.clip, "\(row.prompt)") }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: reference.path)))
func matchesPython() async throws {
    let pipeline = try await JeverationPipeline(folder: folder)
    for row in rows { #expect(pipeline.promptIds(row.prompt) == row.qwen, "\(row.prompt)") }

    let r = try loadArrays(url: reference)
    let logits = pipeline.model.codeLogits(ids: r["ids"]!, state: r["state"]!, t: r["t"]!)
    let (p, q) = (logSoftmax(r["logits"]!, axis: -1), logSoftmax(logits, axis: -1))
    let kl = (exp(p) * (p - q)).sum(axis: -1).mean().item(Float.self)
    let same = (logits.argMax(axis: -1) .== r["codes"]!).asType(.float32).mean().item(Float.self)
    let image = pipeline.model.decode(codes: r["codes"]!, clipIds: r["clip_ids"]!)
    let error = abs(clip(image, min: 0, max: 1) - clip(r["image"]!, min: 0, max: 1)).mean().item(Float.self) * 255
    print("KL \(kl), same top code \(same), mean pixel difference \(error) of 255")
    #expect(kl < 0.02)
    #expect(same > 0.9)
    #expect(error < 1)
}
