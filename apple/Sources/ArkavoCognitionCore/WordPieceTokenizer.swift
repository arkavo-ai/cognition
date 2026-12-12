import Foundation

/// Zero-dependency pure-Swift BERT WordPiece tokenizer reading standard `vocab.txt`.
///
/// Compatible with `microsoft/xtremedistil-l6-h256-uncased` and standard uncased BERT
/// vocabularies (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`).
public struct WordPieceTokenizer: Sendable {
    public let vocab: [String: Int32]
    public let padID: Int32
    public let unkID: Int32
    public let clsID: Int32
    public let sepID: Int32
    public let maxInputCharsPerWord: Int
    /// Longest vocabulary entry in scalars (without `##`), which bounds the longest-match search.
    private let maxPieceScalars: Int

    public init(vocabURL: URL, maxInputCharsPerWord: Int = 100) throws {
        let text = try String(contentsOf: vocabURL, encoding: .utf8)
        self.init(vocabText: text, maxInputCharsPerWord: maxInputCharsPerWord)
    }

    public init(vocabText: String, maxInputCharsPerWord: Int = 100) {
        var map: [String: Int32] = [:]
        var idx: Int32 = 0
        for line in vocabText.split(whereSeparator: \.isNewline) {
            map[String(line)] = idx
            idx += 1
        }
        self.init(vocab: map, maxInputCharsPerWord: maxInputCharsPerWord)
    }

    /// Builds a tokenizer from explicit token ids (used by fixtures that carry only part of a vocabulary).
    internal init(vocab map: [String: Int32], maxInputCharsPerWord: Int = 100) {
        self.vocab = map
        self.maxPieceScalars = map.keys.reduce(1) { best, token in
            let n = token.unicodeScalars.count
            return max(best, token.hasPrefix("##") ? n - 2 : n)
        }
        self.padID = map["[PAD]"] ?? 0
        self.unkID = map["[UNK]"] ?? 100
        self.clsID = map["[CLS]"] ?? 101
        self.sepID = map["[SEP]"] ?? 102
        self.maxInputCharsPerWord = maxInputCharsPerWord
    }

    /// Encodes a single string into WordPiece token IDs (without `[CLS]` / `[SEP]`).
    ///
    /// Matches the Hugging Face `BertWordPieceTokenizer` defaults used in training (clean text, split
    /// CJK, NFD accent stripping, per-scalar lowercasing, Unicode `P*` punctuation), with one deliberate
    /// difference: literal special tokens such as `[SEP]` inside `text` are encoded as ordinary
    /// characters, so untrusted text cannot inject control tokens.
    ///
    /// - Parameter limit: stop once this many tokens are produced. The result equals the first `limit`
    ///   tokens of the full encoding.
    public func encode(_ text: String, limit: Int = .max) -> [Int32] {
        guard limit > 0 else { return [] }
        var out: [Int32] = []
        var word: [Unicode.Scalar] = []

        func flush() {
            if !word.isEmpty {
                appendWordPieces(word, to: &out)
                word.removeAll(keepingCapacity: true)
            }
        }
        /// Pre-tokenizes one normalized scalar.
        func push(_ scalar: Unicode.Scalar) {
            if scalar.properties.isWhitespace {
                flush()
            } else if Self.isPunctuation(scalar) {
                flush()
                appendWordPieces([scalar], to: &out)
            } else {
                word.append(scalar)
            }
        }

        for scalar in text.unicodeScalars {
            if out.count >= limit { break }
            let v = scalar.value
            if v < 0x80 {
                switch v {
                case 0x61...0x7A, 0x30...0x39:
                    word.append(scalar)
                case 0x41...0x5A:
                    word.append(Unicode.Scalar(UInt8(v + 32)))
                case 0x09, 0x0A, 0x0D, 0x20:
                    flush()
                case 0x00...0x1F, 0x7F:
                    continue
                default:
                    push(scalar)
                }
                continue
            }
            if v == 0xFFFD || Self.isRemovedByCleaning(scalar) { continue }
            let isCJK = Self.isCJKIdeograph(v)
            if isCJK { flush() }
            for d in String(scalar).decomposedStringWithCanonicalMapping.unicodeScalars
            where d.properties.generalCategory != .nonspacingMark {
                for lower in d.properties.lowercaseMapping.unicodeScalars { push(lower) }
            }
            if isCJK { flush() }
        }
        flush()
        return out.count > limit ? Array(out.prefix(limit)) : out
    }

    /// Greedy longest-match-first WordPiece over one pre-tokenized word.
    private func appendWordPieces(_ word: [Unicode.Scalar], to out: inout [Int32]) {
        guard word.count <= maxInputCharsPerWord else {
            out.append(unkID)
            return
        }
        let mark = out.count
        var start = 0
        while start < word.count {
            var end = min(word.count, start + maxPieceScalars)
            var matched: Int32?
            while start < end {
                var piece = String.UnicodeScalarView()
                if start > 0 { piece.append(contentsOf: "##".unicodeScalars) }
                piece.append(contentsOf: word[start..<end])
                if let id = vocab[String(piece)] {
                    matched = id
                    break
                }
                end -= 1
            }
            guard let id = matched else {
                out.removeSubrange(mark...)
                out.append(unkID)
                return
            }
            out.append(id)
            start = end
        }
    }

    /// Encodes a `(premise, hypothesis)` pair into fixed-length `seqLen` BERT tensors:
    /// `[CLS] premise [SEP] hypothesis [SEP] [PAD]...`
    public func encodePair(
        premise: String,
        hypothesis: String,
        seqLen: Int = 256,
        maxHypTokens: Int = 96
    ) -> (inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float]) {
        encodePair(premiseTokens: encode(premise), hypothesis: hypothesis, seqLen: seqLen, maxHypTokens: maxHypTokens)
    }

    /// Pre-tokenized premise variant of ``encodePair(premise:hypothesis:seqLen:maxHypTokens:)`` for batch reuse.
    public func encodePair(
        premiseTokens: [Int32],
        hypothesis: String,
        seqLen: Int = 256,
        maxHypTokens: Int = 96
    ) -> (inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float]) {
        let hyp = Array(encode(hypothesis).prefix(maxHypTokens))
        return assemblePair(premiseTokens: premiseTokens, hypothesisTokens: hyp, seqLen: seqLen)
    }

    /// Encodes `(premise, question, option)` while always preserving the option/answer tokens
    /// within `maxHypTokens` (preventing long Noul/Choice questions from truncating `Yes`/`No`).
    public func encodePair(
        premise: String,
        question: String,
        option: String,
        seqLen: Int = 256,
        maxHypTokens: Int = 96
    ) -> (inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float]) {
        encodePair(
            premiseTokens: encode(premise),
            questionTokens: encode(question),
            option: option,
            seqLen: seqLen,
            maxHypTokens: maxHypTokens
        )
    }

    /// Pre-tokenized premise + question variant avoiding redundant tokenization across options in a bundle.
    public func encodePair(
        premiseTokens: [Int32],
        questionTokens: [Int32],
        option: String,
        seqLen: Int = 256,
        maxHypTokens: Int = 96
    ) -> (inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float]) {
        let optToks = Array(encode(option).prefix(maxHypTokens))
        let qBudget = max(0, maxHypTokens - optToks.count)
        let qToks = qBudget > 0 ? Array(questionTokens.prefix(qBudget)) : []
        return assemblePair(premiseTokens: premiseTokens, hypothesisTokens: qToks + optToks, seqLen: seqLen)
    }

    private func assemblePair(
        premiseTokens: [Int32],
        hypothesisTokens: [Int32],
        seqLen: Int
    ) -> (inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float]) {
        let maxPrem = max(1, seqLen - hypothesisTokens.count - 3)
        let prem = Array(premiseTokens.prefix(maxPrem))

        var ids = [Int32](repeating: padID, count: seqLen)
        var tt = [Int32](repeating: 0, count: seqLen)
        var mask = [Float](repeating: 0.0, count: seqLen)

        var pos = 0
        ids[pos] = clsID; tt[pos] = 0; mask[pos] = 1.0; pos += 1
        for t in prem where pos < seqLen - 2 {
            ids[pos] = t; tt[pos] = 0; mask[pos] = 1.0; pos += 1
        }
        ids[pos] = sepID; tt[pos] = 0; mask[pos] = 1.0; pos += 1
        for t in hypothesisTokens where pos < seqLen - 1 {
            ids[pos] = t; tt[pos] = 1; mask[pos] = 1.0; pos += 1
        }
        if pos < seqLen {
            ids[pos] = sepID; tt[pos] = 1; mask[pos] = 1.0
        }
        return (ids, tt, mask)
    }

    /// Unicode "other" categories that BERT text cleaning deletes (tab, LF and CR are handled as spaces).
    private static func isRemovedByCleaning(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .control, .format, .privateUse, .surrogate: return true
        default: return false
        }
    }

    private static func isCJKIdeograph(_ v: UInt32) -> Bool {
        switch v {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0x20000...0x2A6DF, 0x2A700...0x2B73F, 0x2B740...0x2B81F,
             0x2B920...0x2CEAF, 0xF900...0xFAFF, 0x2F800...0x2FA1F:
            return true
        default:
            return false
        }
    }

    /// ASCII punctuation (including `$+<=>^`|~`) or Unicode `P*`. Non-ASCII symbols such as `°` or `→` are not
    /// punctuation in BERT and stay attached to their word.
    private static func isPunctuation(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if v < 0x80 {
            return (v >= 33 && v <= 47) || (v >= 58 && v <= 64) || (v >= 91 && v <= 96) || (v >= 123 && v <= 126)
        }
        switch scalar.properties.generalCategory {
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
             .initialPunctuation, .finalPunctuation, .otherPunctuation:
            return true
        default:
            return false
        }
    }
}
