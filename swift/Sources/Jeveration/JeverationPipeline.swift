import CoreGraphics
import Foundation
import MLX
import MLXNN
import MLXVLM
import Tokenizers

/// Text-to-image at 512 px from a folder written by convert_mlx.py (or downloaded: Jeveration-MLX-4bit, Jeveration-MLX-8bit).
public final class JeverationPipeline {
    let model: JeverationModel
    let tokenizer: any Tokenizer
    let clipTokenizer: ClipTokenizer
    private let head: [Int]
    private let tail: [Int]

    private struct FolderConfig: Decodable {
        struct Quantization: Decodable {
            let group_size: Int
            let bits: Int
            let int8: [String]
        }
        let text_config: Qwen35Configuration.TextConfiguration
        let quantization: Quantization?
    }

    public init(folder: URL) async throws {
        let config = try JSONDecoder().decode(
            FolderConfig.self, from: Data(contentsOf: folder.appending(path: "config.json")))
        model = JeverationModel(config.text_config)
        // the other tasks' networks are in the same file; arrays are read only when they are used
        let other = ["visual.", "source_decoder.", "dense_"]
        let weights = try loadArrays(url: folder.appending(path: "model.safetensors"))
            .filter { name, _ in !other.contains { name.hasPrefix($0) } }
        if let q = config.quantization {
            quantize(model: model) { path, _ in
                if weights["\(path).scales"] != nil {
                    return (q.group_size, q.int8.contains { path.hasPrefix($0) } ? 8 : q.bits, .affine)
                }
                // MLX cuts a Sequential off after its last replaced layer, so its other layers are "replaced" by themselves
                return path.split(separator: ".").dropLast().last == "layers" ? (0, 0, .affine) : nil
            } apply: { layer, groupSize, bits, mode in
                if bits == 0 { return layer }
                return quantizeSingle(layer: layer, groupSize: groupSize, bits: bits, mode: mode)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        model.train(false)
        eval(model)

        tokenizer = try await AutoTokenizer.from(modelFolder: folder)
        clipTokenizer = try ClipTokenizer()
        // Qwen's chat template around one user turn, without thinking
        head = tokenizer.encode(text: "<|im_start|>user\nGenerate an image: ", addSpecialTokens: false)
        tail = tokenizer.encode(
            text: "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", addSpecialTokens: false)
    }

    func promptIds(_ prompt: String) -> [Int32] {
        let ids = tokenizer.encode(text: prompt, addSpecialTokens: false).prefix(Config.maxPromptTokens)
        return (head + ids + tail).map(Int32.init)
    }

    /// A seed always gives the same image here, but not the image it gives in Python: the random generators differ.
    public func textToImage(_ prompt: String, seed: UInt64 = 0) -> CGImage {
        let (stateKey, codeKey) = MLXRandom.split(key: MLXRandom.key(seed))
        let (state, t) = model.randomState(key: stateKey)
        let logits = model.codeLogits(ids: MLXArray(promptIds(prompt))[.newAxis], state: state, t: t)
        let codes = MLXRandom.categorical(logits, key: codeKey)
        eval(codes)                                               // frees the backbone's working memory before the decoder runs
        let image = model.decode(codes: codes, clipIds: MLXArray(clipTokenizer.encode(prompt))[.newAxis])
        return Self.cgImage(image[0])
    }

    /// [H, W, 3] in [0, 1] -> sRGB image
    static func cgImage(_ image: MLXArray) -> CGImage {
        let (h, w) = (image.dim(0), image.dim(1))
        let pixels = (clip(image, min: 0, max: 1) * 255).round().asType(.uint8).asArray(UInt8.self)
        return CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 3 * w,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: CGDataProvider(data: Data(pixels) as CFData)!, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent)!
    }
}
