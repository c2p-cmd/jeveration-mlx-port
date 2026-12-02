// The text-to-image networks of jeveration/mlx_model.py. Property names are the parameter names convert_mlx.py writes.
import Foundation
import MLX
import MLXNN
import MLXVLM

enum Config {
    static let numCodes = 128
    static let codeDim = 64
    static let codebookSize = 8192
    static let maskProb: Float = 0.6
    static let stateNoise: Float = 0.1
    static let imageSize = 512
    static let headWidth = 2048
    static let headDepth = 8
    static let headHeads = 16
    static let condDim = 512
    static let timeDim = 256
    static let maxPromptTokens = 128
    static let clipLength = 77
}

/// [B, N, W] each -> [B, N, W]: multi-head attention
func attend(
    _ qkv: MLXArray, heads: Int, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
) -> MLXArray {
    let (b, n, w) = (qkv.dim(0), qkv.dim(1), qkv.dim(2) / 3)
    let t = split(qkv, parts: 3, axis: -1).map { $0.reshaped(b, n, heads, -1).transposed(0, 2, 1, 3) }
    return MLXFast.scaledDotProductAttention(
        queries: t[0], keys: t[1], values: t[2], scale: 1 / Float(w / heads).squareRoot(), mask: mask
    ).transposed(0, 2, 1, 3).reshaped(b, n, w)
}

// MARK: - Backbone

final class Backbone: Module {
    @ModuleInfo var embed_tokens: Embedding
    let layers: [Qwen35Language.DecoderLayer]
    let norm: RMSNorm

    init(_ c: Qwen35Configuration.TextConfiguration) {
        _embed_tokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        layers = (0 ..< c.hiddenLayers).map { Qwen35Language.DecoderLayer(c, layerIdx: $0) }
        norm = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    /// x [1, L, H]; the last `decisions` positions also see each other in the full-attention layers
    func callAsFunction(_ x: MLXArray, decisions: Int) -> MLXArray {
        let n = x.dim(1)
        let i = MLXArray(0 ..< n)
        let decision = i .>= (n - decisions)
        let see = (i[.newAxis] .<= i[0..., .newAxis]) .|| (decision[.newAxis] .&& decision[0..., .newAxis])
        var h = x
        for layer in layers {
            h = layer(h, attentionMask: see[.newAxis, .newAxis], ssmMask: nil, cache: nil, positionIds: nil)
        }
        return norm(h)
    }
}

// MARK: - Image head

func sinusoid(_ t: MLXArray, _ dim: Int) -> MLXArray {
    let half = dim / 2
    let ang = t[0..., .newAxis] * exp(-log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half))[.newAxis]
    return concatenated([sin(ang), cos(ang)], axis: 1)
}

/// PyTorch keeps these two-layer networks in an attribute called net
final class Net: Module {
    let net: Sequential

    init(_ a: Int, _ b: Int, _ c: Int) {
        net = Sequential(layers: Linear(a, b), SiLU(), Linear(b, c))
    }
}

final class HeadBlock: Module {
    let norm: LayerNorm
    @ModuleInfo var qkv: Linear
    @ModuleInfo var proj: Linear
    let mlp: Sequential
    @ModuleInfo var ada: Linear

    override init() {
        let w = Config.headWidth
        norm = LayerNorm(dimensions: w, eps: 1e-6, affine: false)
        _qkv.wrappedValue = Linear(w, 3 * w)
        _proj.wrappedValue = Linear(w, w)
        mlp = Sequential(layers: Linear(w, 4 * w), GELU(approximation: .tanh), Linear(4 * w, w))
        _ada.wrappedValue = Linear(Config.condDim, 6 * w)
    }

    func callAsFunction(_ x: MLXArray, _ c: MLXArray) -> MLXArray {
        let a = split(ada(silu(c))[0..., .newAxis], parts: 6, axis: -1)     // shift, scale, gate: attention, then MLP
        let h = x + a[2] * proj(attend(qkv(norm(x) * (1 + a[1]) + a[0]), heads: Config.headHeads))
        return h + a[5] * mlp(norm(h) * (1 + a[4]) + a[3])
    }
}

final class ImageHead: Module {
    @ModuleInfo var inp: Linear
    @ModuleInfo var zin: Linear
    let pos = MLXArray.zeros([Config.numCodes, Config.headWidth])
    let blocks: [HeadBlock]
    let nf: LayerNorm
    @ModuleInfo var ada_f: Linear
    @ModuleInfo var out: Linear

    init(_ hidden: Int) {
        let w = Config.headWidth
        _inp.wrappedValue = Linear(hidden, w)
        _zin.wrappedValue = Linear(Config.codeDim, w)
        blocks = (0 ..< Config.headDepth).map { _ in HeadBlock() }
        nf = LayerNorm(dimensions: w, eps: 1e-6, affine: false)
        _ada_f.wrappedValue = Linear(Config.condDim, 2 * w)
        _out.wrappedValue = Linear(w, Config.codeDim)
    }

    func callAsFunction(_ hq: MLXArray, _ state: MLXArray, _ c: MLXArray) -> (MLXArray, MLXArray) {
        var x = inp(hq) + zin(state) + pos
        for block in blocks { x = block(x, c) }
        let a = split(ada_f(silu(c))[0..., .newAxis], parts: 2, axis: -1)
        let u = nf(x) * (1 + a[1]) + a[0]
        return (out(u), u)
    }
}

// MARK: - CLIP text tower and decoder

/// pre-norm transformer block of CLIP and TA-TiTok
final class Block: Module {
    let heads: Int
    let act: (MLXArray) -> MLXArray
    let ln_1: LayerNorm
    let ln_2: LayerNorm
    @ModuleInfo var qkv: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo var c_fc: Linear
    @ModuleInfo var c_proj: Linear

    init(_ w: Int, heads: Int, act: @escaping (MLXArray) -> MLXArray) {
        self.heads = heads
        self.act = act
        ln_1 = LayerNorm(dimensions: w)
        ln_2 = LayerNorm(dimensions: w)
        _qkv.wrappedValue = Linear(w, 3 * w)
        _proj.wrappedValue = Linear(w, w)
        _c_fc.wrappedValue = Linear(w, 4 * w)
        _c_proj.wrappedValue = Linear(4 * w, w)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none) -> MLXArray {
        let h = x + proj(attend(qkv(ln_1(x)), heads: heads, mask: mask))
        return h + c_proj(act(c_fc(ln_2(h))))
    }
}

final class ClipText: Module {
    static let width = 768
    @ModuleInfo var token_embedding: Embedding
    let positional_embedding = MLXArray.zeros([Config.clipLength, width])
    let blocks: [Block]
    let ln_final: LayerNorm

    override init() {
        _token_embedding.wrappedValue = Embedding(embeddingCount: 49408, dimensions: Self.width)
        blocks = (0 ..< 12).map { _ in Block(Self.width, heads: 12, act: geluFastApproximate) }      // QuickGELU
        ln_final = LayerNorm(dimensions: Self.width)
    }

    func callAsFunction(_ ids: MLXArray) -> MLXArray {
        var x = token_embedding(ids) + positional_embedding
        for block in blocks { x = block(x, mask: .causal) }
        return ln_final(x)
    }
}

/// TA-TiTok's text-aware decoder
final class Decoder: Module {
    static let width = 1024
    static let patch = 16
    static let grid = Config.imageSize / patch
    @ModuleInfo var decoder_embed: Linear
    let class_embedding = MLXArray.zeros([1, width])
    let mask_token = MLXArray.zeros([1, 1, width])
    let positional_embedding = MLXArray.zeros([grid * grid + 1, width])
    let latent_token_positional_embedding = MLXArray.zeros([Config.numCodes, width])
    @ModuleInfo var text_guidance_proj: Linear
    let text_guidance_positional_embedding = MLXArray.zeros([Config.clipLength, width])
    let ln_pre: LayerNorm
    let ln_post: LayerNorm
    let transformer: [Block]
    @ModuleInfo var ffn: Linear
    let conv_out: Conv2d

    override init() {
        let w = Self.width
        _decoder_embed.wrappedValue = Linear(Config.codeDim, w)
        _text_guidance_proj.wrappedValue = Linear(ClipText.width, w)
        ln_pre = LayerNorm(dimensions: w)
        ln_post = LayerNorm(dimensions: w)
        transformer = (0 ..< 24).map { _ in Block(w, heads: 16, act: gelu) }
        _ffn.wrappedValue = Linear(w, Self.patch * Self.patch * 3)
        conv_out = Conv2d(inputChannels: 3, outputChannels: 3, kernelSize: 3, padding: 1)
    }

    /// z [1, N, C] code vectors, text [1, 77, 768] -> image [1, 512, 512, 3]
    func callAsFunction(_ z: MLXArray, text: MLXArray) -> MLXArray {
        let (g, p) = (Self.grid, Self.patch)
        let patches = broadcast(mask_token, to: [1, g * g, Self.width])
        var x = concatenated(
            [
                concatenated([class_embedding[.newAxis], patches], axis: 1) + positional_embedding,
                decoder_embed(z.asType(mask_token.dtype)) + latent_token_positional_embedding,
                text_guidance_proj(text) + text_guidance_positional_embedding,
            ], axis: 1)
        x = ln_pre(x)
        for block in transformer { x = block(x) }
        x = ffn(ln_post(x[0..., 1 ..< (1 + g * g)])).reshaped(1, g, g, p, p, 3)
        return conv_out(x.transposed(0, 1, 3, 2, 4, 5).reshaped(1, g * p, g * p, 3))
    }
}

// MARK: - Everything

final class JeverationModel: Module {
    let lm: Backbone
    @ModuleInfo var z_in: Linear
    let z_pos: MLXArray
    let mask_emb = MLXArray.zeros([Config.codeDim])
    let t_mlp: Net
    let h_mlp: Net
    let cond: Net
    let head: ImageHead
    @ModuleInfo var code_head: Linear
    @ModuleInfo var code_wide: Linear
    let codebook = MLXArray.zeros([Config.codebookSize, Config.codeDim])
    let codebook_std = MLXArray.zeros([Config.codebookSize, Config.codeDim])
    let clip: ClipText
    let decoder: Decoder

    init(_ c: Qwen35Configuration.TextConfiguration) {
        let hidden = c.hiddenSize
        lm = Backbone(c)
        _z_in.wrappedValue = Linear(Config.codeDim, hidden)
        z_pos = MLXArray.zeros([Config.numCodes, hidden])
        t_mlp = Net(Config.timeDim, hidden, hidden)
        h_mlp = Net(Config.timeDim, hidden, hidden)
        cond = Net(5 * Config.timeDim, Config.condDim, Config.condDim)
        head = ImageHead(hidden)
        _code_head.wrappedValue = Linear(Config.codeDim, Config.codebookSize)
        _code_wide.wrappedValue = Linear(Config.headWidth, Config.codebookSize)
        clip = ClipText()
        decoder = Decoder()
    }

    /// prompt ids [1, L], random state [1, N, C] and its masked share t [1] -> logits [1, N, K], float32
    func codeLogits(ids: MLXArray, state: MLXArray, t: MLXArray) -> MLXArray {
        let emb = lm.embed_tokens(ids)
        let (zero, one) = (zeros(like: t), ones(like: t))
        func f(_ v: MLXArray) -> MLXArray { sinusoid(v, Config.timeDim) }
        let tc = t_mlp.net(f(t).asType(emb.dtype)) + h_mlp.net(f(zero).asType(emb.dtype))
        let c = cond.net(concatenated([t, zero, zero, zero, one].map(f), axis: 1).asType(emb.dtype))
        let s = state.asType(emb.dtype)
        let x = concatenated([emb, z_in(s) + z_pos + tc[0..., .newAxis]], axis: 1)
        let h = lm(x, decisions: Config.numCodes)[0..., (-Config.numCodes)...]
        let (proj, u) = head(h, s, c)
        return code_head(proj).asType(.float32) + code_wide(u).asType(.float32)
    }

    /// one draw of the random state (jeveration/random_state.py) -> state [1, N, C], masked share [1]
    func randomState(key: MLXArray) -> (MLXArray, MLXArray) {
        let k = MLXRandom.split(key: key, into: 3)
        let n = Config.numCodes
        let masked = MLXRandom.uniform(0 ..< 1, [1, n], key: k[0]) .< Config.maskProb
        let codes = MLXRandom.randInt(0 ..< Int32(Config.codebookSize), [1, n], key: k[1])
        let clean = which(masked[.ellipsis, .newAxis], mask_emb.asType(.float32), codebook_std[codes])
        let noise = MLXRandom.normal([1, n, Config.codeDim], key: k[2])
        let sigma = Config.stateNoise
        return ((1 - sigma * sigma).squareRoot() * clean + sigma * noise, masked.asType(.float32).mean(axis: 1))
    }

    /// codes [1, N], CLIP token ids [1, 77] -> image [1, 512, 512, 3], float32, not clamped
    func decode(codes: MLXArray, clipIds: MLXArray) -> MLXArray {
        decoder(codebook[codes], text: clip(clipIds)).asType(.float32)
    }
}
