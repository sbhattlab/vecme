/*
 * maple.cpp
 *
 * .maple alignment input (MAPLE / CMAPLE): a reference sequence, then each sequence's differences from it.
 * The file is mapped into memory and its records found in parallel; the alignment is allocated once, and each
 * sequence is written by one thread into its own row: the reference, then its differences, a word at a time.
 */
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core.hpp"
#include "maple.hpp"
#include "text_file.hpp"

namespace vecme {

namespace {

// A duplicate name is found at its header, after an empty name would be.
constexpr int RANK_DUPLICATE = 1;

// Finds where a line's text ends: (text, line [at, eol)) -> eol without the trailing '\r', spaces and tabs.
int64_t trimmed_end(const char *text, int64_t at, int64_t eol) {
    while (eol > at && (text[eol - 1] == '\r' || text[eol - 1] == ' ' || text[eol - 1] == '\t'))
        --eol;
    return eol;
}

bool is_c_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

// Reads a whole number as strtol does, within [p, end): leading whitespace, a sign, decimal digits, clamped to the
// range of long: (p, end) -> (the number, where it stops); it stops at p itself when there are no digits.
long parse_long(const char *p, const char *end, const char **stop) {
    const char *q = p;
    while (q < end && is_c_space(*q))
        ++q;
    bool negative = false;
    if (q < end && (*q == '+' || *q == '-')) {
        negative = *q == '-';
        ++q;
    }
    const char *digits = q;
    const unsigned long limit = negative ? (unsigned long)std::numeric_limits<long>::max() + 1
                                         : (unsigned long)std::numeric_limits<long>::max();
    unsigned long value = 0;
    bool clamped = false;
    for (; q < end && *q >= '0' && *q <= '9'; ++q) {
        const unsigned long d = (unsigned long)(*q - '0');
        if (clamped || value > (limit - d) / 10)
            clamped = true;
        else
            value = value * 10 + d;
    }
    if (q == digits) {
        *stop = p;
        return 0;
    }
    *stop = q;
    if (clamped)
        return negative ? std::numeric_limits<long>::min() : std::numeric_limits<long>::max();
    if (negative)
        return value == limit ? std::numeric_limits<long>::min() : -(long)value;
    return (long)value;
}

// Sets sites [first, last) of a row to one base, or marks them missing (plane -1), a word at a time:
// (row, words per plane, first, last, plane) -> row updated.
void set_sites(uint64_t *row, int32_t n_words, int64_t first, int64_t last, int plane) {
    for (int64_t site = first; site < last;) {
        const int64_t w = site / WORD_BITS, word_end = std::min(last, (w + 1) * WORD_BITS);
        const int lo = (int)(site - w * WORD_BITS), hi = (int)(word_end - w * WORD_BITS);
        const uint64_t mask = (hi == WORD_BITS ? ~0ULL : (1ULL << hi) - 1) & ~((1ULL << lo) - 1);
        for (int b = 0; b < N_PLANES; ++b)
            row[(size_t)b * n_words + w] &= ~mask;
        if (plane >= 0) {
            row[(size_t)plane * n_words + w] |= mask;
            row[(size_t)VALID_PLANE * n_words + w] |= mask;
        }
        site = word_end;
    }
}

} // namespace

Alignment read_maple(const std::string &path, int threads) {
    const TextFile file(path);
    const char *text = file.data();
    const int64_t size = file.size();
    // Records: a '>' header at the start of a line, and the lines after it up to the next header
    const int max_threads = threads > 0 ? threads : omp_get_max_threads();
    const std::vector<int64_t> headers = find_headers(text, size, max_threads);
    const int64_t n_records = (int64_t)headers.size();
    const int64_t first = headers.empty() ? size : headers[0];
    auto record_end = [&](int64_t k) { return k + 1 < n_records ? headers[k + 1] : size; };

    // Before the reference: blank lines only
    const std::string no_reference = path + ": a .maple file starts with the reference sequence ('>' header)";
    for (int64_t at = 0; at < first;) {
        const int64_t eol = line_end(text, first, at);
        if (trimmed_end(text, at, eol) > at)
            throw std::runtime_error(no_reference);
        at = eol + 1;
    }
    if (n_records == 0)
        throw std::runtime_error(no_reference);

    // The reference: every line up to the next header
    std::string ref;
    for (int64_t at = std::min(line_end(text, record_end(0), headers[0]) + 1, record_end(0)); at < record_end(0);) {
        const int64_t eol = line_end(text, record_end(0), at), stop = trimmed_end(text, at, eol);
        for (int64_t p = at; p < stop; ++p)
            if (text[p] != ' ' && text[p] != '\t')
                ref.push_back(text[p]);
        at = eol + 1;
    }
    if (ref.empty())
        throw std::runtime_error(path + ": the reference sequence is empty");
    const int64_t n_taxa = n_records - 1;
    if (n_taxa == 0)
        throw std::runtime_error(path + ": no sequences after the reference");

    Alignment aln;
    aln.n_taxa = (int32_t)n_taxa;
    aln.n_sites = (int32_t)ref.size();
    aln.n_words = (aln.n_sites + WORD_BITS - 1) / WORD_BITS;
    const int32_t W = aln.n_words;
    const long L = aln.n_sites;
    const size_t row_words = (size_t)N_PLANES * W;
    std::vector<uint64_t> ref_row(row_words, 0);
    pack_sequence(ref, W, ref_row.data());
    aln.names.resize((size_t)n_taxa);
    aln.packed.resize((size_t)n_taxa * row_words);

    // Each sequence written by one thread into its own row; every thread keeps its first error
    InputError first_error;
    const int n_threads = (int)std::min<int64_t>(max_threads, n_taxa);
#pragma omp parallel num_threads(n_threads)
    {
        InputError mine;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n_taxa; ++i) {
            const int64_t at = headers[i + 1], end = record_end(i + 1), eol = line_end(text, end, at);
            std::string name = header_name(text, at, eol);
            if (name.empty()) {
                keep_first(mine, {at, 0, at, "empty sequence name"});
                continue;
            }
            uint64_t *row = aln.packed.data() + (size_t)i * row_words;
            std::memcpy(row, ref_row.data(), row_words * sizeof(uint64_t));
            // Differences: "<character> <position> [<length>]", positions from 1; A, C, G, T (or U) set the base,
            // anything else (n, -, ambiguity codes) marks the sites missing
            for (int64_t ls = std::min(eol + 1, end); ls < end;) {
                const int64_t le = line_end(text, end, ls), stop = trimmed_end(text, ls, le);
                const char *line = text + ls, *line_stop = text + stop;
                const int64_t n = stop - ls;
                ls = le + 1;
                if (n == 0)
                    continue;
                auto malformed = [&] {
                    return InputError{line - text, 0, line - text,
                                      "expected '<character> <position> [<length>]', got '" +
                                          std::string(line, (size_t)n) + "'"};
                };
                const char *endp = nullptr;
                const long pos = parse_long(line + 1, line_stop, &endp);
                if (endp == line + 1 || (n > 1 && line[1] != ' ' && line[1] != '\t')) {
                    keep_first(mine, malformed());
                    break;
                }
                long span = 1;
                const char *q = endp;
                while (q < line_stop && (*q == ' ' || *q == '\t'))
                    ++q;
                if (q < line_stop) {
                    span = parse_long(q, line_stop, &endp);
                    if (endp == q || endp != line_stop) {
                        keep_first(mine, malformed());
                        break;
                    }
                }
                if (pos < 1 || pos > L || span < 1 || span > L - pos + 1) { // (no overflow for huge lengths)
                    keep_first(mine, {line - text, 0, line - text,
                                      "position " + std::to_string(pos) + ", length " + std::to_string(span) +
                                          ": outside the reference (sites 1.." + std::to_string(L) + ")"});
                    break;
                }
                set_sites(row, W, pos - 1, pos - 1 + span, PLANE_OF[(unsigned char)line[0]]);
            }
            aln.names[(size_t)i] = std::move(name);
        }
#pragma omp critical(vecme_read_maple)
        keep_first(first_error, mine);
    }

    // Names: each once (the first repeat, in file order)
    std::unordered_map<std::string_view, int64_t> seen;
    seen.reserve((size_t)n_taxa);
    for (int64_t i = 0; i < n_taxa; ++i) {
        const std::string &name = aln.names[(size_t)i];
        if (!name.empty() && !seen.emplace(name, i).second) {
            keep_first(first_error, {headers[i + 1], RANK_DUPLICATE, -1, "duplicate name '" + name + "'"});
            break;
        }
    }
    if (first_error.found())
        throw_input_error(first_error, path, text);
    return aln;
}

} // namespace vecme
