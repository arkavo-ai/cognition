import Foundation

/// One encoded single-pass question: `[CLS] question + options [SEP] situation [SEP]`, unpadded.
public struct SinglePassPrompt: Sendable, Equatable {
    public let inputIDs: [Int32]
    public let tokenTypeIDs: [Int32]
    /// Token range of each option, in option order.
    public let optionSpans: [Range<Int>]
}

/// Swift port of `system-one/train_single_pass.py:build_single_pass_prompt`.
///
/// Create one builder per situation. Slot, cue and focus-line work is shared across its questions.
public struct SinglePassPromptBuilder {
    public static let maxOptions = 12

    private let tokenizer: WordPieceTokenizer
    private let maxTokens: Int
    private let optionFocus: Bool
    private let cueTokens: [Int32]
    private let slotTokens: [Int32]
    private let focusCandidates: [SystemOnePremiseBuilder.FocusCandidate]

    public init(
        tokenizer: WordPieceTokenizer,
        observation: SystemOneObservation,
        maxTokens: Int,
        addCues: Bool = true,
        optionFocus: Bool = true
    ) {
        self.tokenizer = tokenizer
        self.maxTokens = maxTokens
        self.optionFocus = optionFocus

        let slots = SystemOnePremiseBuilder.canonicalSlots(from: observation)
        let cues = addCues ? SystemOnePremiseBuilder.formatNumericCues(from: observation) : []
        // Parts are joined by newlines, which always separate words, so encoding them apart is equivalent.
        self.cueTokens = cues.isEmpty
            ? [] : tokenizer.encode("Checks: " + cues.joined(separator: "; "), limit: maxTokens)
        var slotTokens: [Int32] = []
        for name in SystemOnePremiseBuilder.defaultSlotOrder where slotTokens.count < maxTokens {
            guard let text = slots[name] else { continue }
            let title = name.prefix(1).uppercased() + name.dropFirst()
            slotTokens += tokenizer.encode("\(title): \(text)", limit: maxTokens - slotTokens.count)
        }
        self.slotTokens = slotTokens
        self.focusCandidates = SystemOnePremiseBuilder.focusCandidates(
            slots: slots, slotNames: ["journey", "facts", "observation", "persona", "memory"])
    }

    /// Options as the model sees them: Noul is always `yes`/`no`.
    static func effectiveOptions(of question: SystemOneQuestion) throws -> [SystemOneOption] {
        if question.isNoul {
            if !question.options.isEmpty && Set(question.options.map(\.id)) != ["yes", "no"] {
                throw CoreMLSystemOneError.incompatibleNoulOptions(key: question.key)
            }
            return [SystemOneOption(id: "yes", text: "Yes"), SystemOneOption(id: "no", text: "No")]
        }
        // An option without text falls back to its id, as in `options_of` (evaluation/decision_eval/render.py).
        let options = question.options.map {
            $0.text.isEmpty ? SystemOneOption(id: $0.id, text: $0.id.replacingOccurrences(of: "_", with: " ")) : $0
        }
        guard !options.isEmpty else { throw CoreMLSystemOneError.emptyOptions(key: question.key) }
        guard options.count <= maxOptions else {
            throw CoreMLSystemOneError.tooManyOptions(key: question.key, count: options.count, limit: maxOptions)
        }
        var seen = Set<String>()
        for option in options where !seen.insert(option.id).inserted {
            throw CoreMLSystemOneError.duplicateOptionIDs(key: question.key, duplicateID: option.id)
        }
        return options
    }

    public func build(_ question: SystemOneQuestion) throws -> SinglePassPrompt {
        let options = try Self.effectiveOptions(of: question)
        let questionText = question.questionText.isEmpty
            ? question.key.replacingOccurrences(of: "_", with: " ") : question.questionText

        // At least half of the window (96...256 tokens) is reserved for the situation.
        let situationReserve = min(256, max(96, maxTokens / 2))
        let prefixCap = max(48, maxTokens - situationReserve - 2)
        let questionCap = min(80, max(24, prefixCap / 3))

        var ids: [Int32] = [tokenizer.clsID]
        ids.reserveCapacity(maxTokens)
        ids += tokenizer.encode("Question: \(questionText) Options:", limit: questionCap)

        let optionBudget = max(options.count * 2, prefixCap - (ids.count - 1))
        let perOption = max(2, optionBudget / options.count)
        var spans: [Range<Int>] = []
        spans.reserveCapacity(options.count)
        for option in options {
            let label = option.id.replacingOccurrences(of: "_", with: " ")
            let repeatsLabel = Self.normalized(option.text) == Self.normalized(label)
            let start = ids.count
            ids += tokenizer.encode(repeatsLabel ? "- \(option.text)" : "- \(label): \(option.text)", limit: perOption)
            spans.append(start..<ids.count)
        }
        ids.append(tokenizer.sepID)
        let segmentACount = ids.count

        let budget = maxTokens - segmentACount - 1
        guard budget >= 0 else {
            throw CoreMLSystemOneError.unsupportedPack(
                reason: "seq_len \(maxTokens) cannot hold question '\(question.key)' with \(options.count) options")
        }
        var situation = Array(cueTokens.prefix(budget))
        let focus = focusLines(for: question, options: options)
        if !focus.isEmpty {
            situation += tokenizer.encode("Focus:\n" + focus.joined(separator: "\n"), limit: budget - situation.count)
        }
        situation += slotTokens.prefix(budget - situation.count)
        ids += situation
        ids.append(tokenizer.sepID)

        let types = [Int32](repeating: 0, count: segmentACount)
            + [Int32](repeating: 1, count: ids.count - segmentACount)
        return SinglePassPrompt(inputIDs: ids, tokenTypeIDs: types, optionSpans: spans)
    }

    /// Focus retrieval that also matches option ids and texts (`extract_focus_lines_with_options`).
    private func focusLines(for question: SystemOneQuestion, options: [SystemOneOption]) -> [String] {
        var query = SystemOnePremiseBuilder.questionTokens(key: question.key, text: question.questionText)
        if optionFocus && !question.isNoul {
            for option in options {
                query.formUnion(SystemOnePremiseBuilder.identifierTokens(option.id))
                query.formUnion(SystemOnePremiseBuilder.tokenSet(option.text))
            }
        }
        return SystemOnePremiseBuilder.rankFocusLines(focusCandidates, queryTokens: query, maxLines: 2)
    }

    /// `text.strip().lower()`, compared by code point.
    private static func normalized(_ text: String) -> [UInt32] {
        SystemOnePremiseBuilder.stripPythonWhitespace(text).lowercased().unicodeScalars.map(\.value)
    }
}
