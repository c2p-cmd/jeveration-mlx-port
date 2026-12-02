import Foundation

/// CLIP's tokenizer, as in open_clip.
/// shortcut: of open_clip's text cleaning only curly quotes and Unicode composition are done, not ftfy's repairs of broken
/// encodings or HTML entities; port those if prompts come from scraped text.
struct ClipTokenizer {
    private let ids: [String: Int32]
    private let ranks: [String: Int]           // "left right" -> priority of the merge
    private let bytes: [String]                // the printable character that stands for each byte
    private let pattern = try! NSRegularExpression(
        pattern: #"<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+"#)

    init() throws {
        let url = Bundle.module.url(forResource: "clip_merges", withExtension: "txt")!
        let merges = try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map(String.init)
        let printable = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        let order = printable + (0 ..< 256).filter { !printable.contains($0) }
        var table = [String](repeating: "", count: 256)
        for (i, b) in order.enumerated() {
            table[b] = String(UnicodeScalar(UInt32(i < printable.count ? b : 256 + i - printable.count))!)
        }
        bytes = table
        let base = order.map { table[$0] }
        let vocab = base + base.map { $0 + "</w>" } + merges.map { $0.replacingOccurrences(of: " ", with: "") }
            + ["<start_of_text>", "<end_of_text>"]
        // a few merges spell the same token; the later id wins, as in open_clip
        ids = Dictionary(zip(vocab, (0 as Int32)...), uniquingKeysWith: { $1 })
        ranks = Dictionary(zip(merges, 0...), uniquingKeysWith: { $1 })
    }

    private func bpe(_ word: String) -> [String] {
        var parts = word.utf8.map { bytes[Int($0)] }
        parts[parts.count - 1] += "</w>"
        while parts.count > 1 {
            let pairs = zip(parts, parts.dropFirst()).map { ranks["\($0) \($1)"] ?? .max }
            let best = pairs.min()!
            if best == .max { break }
            var merged = [String]()
            var i = 0
            while i < parts.count {
                let join = i < pairs.count && pairs[i] == best
                merged.append(join ? parts[i] + parts[i + 1] : parts[i])
                i += join ? 2 : 1
            }
            parts = merged
        }
        return parts
    }

    /// start token, text, end token, then zeros: always 77 ids
    func encode(_ text: String) -> [Int32] {
        var s = text.precomposedStringWithCanonicalMapping.lowercased()
        for (curly, straight) in ["‘": "'", "’": "'", "“": "\"", "”": "\""] {
            s = s.replacingOccurrences(of: curly, with: straight)
        }
        let start = ids["<start_of_text>"]!, end = ids["<end_of_text>"]!
        var out = [start]
        for match in pattern.matches(in: s, range: NSRange(s.startIndex..., in: s)) {
            let word = String(s[Range(match.range, in: s)!])
            if word == "<start_of_text>" || word == "<end_of_text>" {
                out.append(ids[word]!)
            } else {
                out += bpe(word).map { ids[$0]! }
            }
        }
        out = out.prefix(Config.clipLength - 1) + [end]
        return out + [Int32](repeating: 0, count: Config.clipLength - out.count)
    }
}
