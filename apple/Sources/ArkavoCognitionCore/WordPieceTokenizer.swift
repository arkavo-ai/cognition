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
        self.vocab = map
        self.padID = map["[PAD]"] ?? 0
        self.unkID = map["[UNK]"] ?? 100
        self.clsID = map["[CLS]"] ?? 101
        self.sepID = map["[SEP]"] ?? 102
        self.maxInputCharsPerWord = maxInputCharsPerWord
    }

    /// Encodes a single string into WordPiece token IDs (without `[CLS]` / `[SEP]`).
    public func encode(_ text: String) -> [Int32] {
        let normalized = text
            .folding(options: [.diacriticInsensitive, .caseInsensitive], locale: Locale(identifier: "en_US_POSIX"))
            .lowercased()

        let basicTokens = splitBasicTokens(normalized)
        var out: [Int32] = []
        out.reserveCapacity(basicTokens.count * 2)

        for token in basicTokens {
            if token.count > maxInputCharsPerWord {
                out.append(unkID)
                continue
            }
            if let exact = vocab[token] {
                out.append(exact)
                continue
            }
            let chars = Array(token)
            var start = 0
            var subTokens: [Int32] = []
            var isBad = false
            while start < chars.count {
                var end = chars.count
                var matchedID: Int32?
                while start < end {
                    var substr = String(chars[start..<end])
                    if start > 0 { substr = "##" + substr }
                    if let id = vocab[substr] {
                        matchedID = id
                        break
                    }
                    end -= 1
                }
                if let id = matchedID {
                    subTokens.append(id)
                    start = end
                } else {
                    isBad = true
                    break
                }
            }
            if isBad {
                out.append(unkID)
            } else {
                out.append(contentsOf: subTokens)
            }
        }
        return out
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

    private func splitBasicTokens(_ text: String) -> [String] {
        var tokens: [String] = []
        var current = ""
        for scalar in text.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(scalar) {
                if !current.isEmpty {
                    tokens.append(current)
                    current.removeAll(keepingCapacity: true)
                }
            } else if isPunctuation(scalar) {
                if !current.isEmpty {
                    tokens.append(current)
                    current.removeAll(keepingCapacity: true)
                }
                tokens.append(String(scalar))
            } else {
                current.unicodeScalars.append(scalar)
            }
        }
        if !current.isEmpty {
            tokens.append(current)
        }
        return tokens
    }

    private func isPunctuation(_ scalar: UnicodeScalar) -> Bool {
        let v = scalar.value
        if (v >= 33 && v <= 47) || (v >= 58 && v <= 64) || (v >= 91 && v <= 96) || (v >= 123 && v <= 126) {
            return true
        }
        return CharacterSet.punctuationCharacters.contains(scalar) || CharacterSet.symbols.contains(scalar)
    }
}
