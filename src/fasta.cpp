/*
 * fasta.cpp
 *
 * Aligned DNA FASTA input, packed as bitplanes.
 * The file is mapped into memory and its records found in parallel; the alignment is allocated once, and each record
 * is packed by one thread into its own row.
 */
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "fasta.hpp"
#include "text_file.hpp"

namespace vecme {

namespace {

// Errors found where a record ends (at the next header) come before that header's own: first the record's length,
// then its duplicate name.
constexpr int RANK_LENGTH = -2;
constexpr int RANK_DUPLICATE = -1;

// Writes word w of every plane into a row: (row, words per plane, w, the word's bits per plane) -> row written, bits
// cleared.
inline void flush_word(uint64_t *row, int32_t n_words, int64_t w, uint64_t *bits) {
    for (int plane = 0; plane < N_PLANES; ++plane) {
        row[(size_t)plane * n_words + w] = bits[plane];
        bits[plane] = 0;
    }
}

// Packs the sequence lines of one record into its row: (text, its lines [begin, end), sites, words per plane, row) ->
// the number of sites the record has.
// Every character but spaces and tabs is a site (the '\r' of a Windows line ending is not).
// A, C, G, T/U set their plane and valid; anything else (gaps, N, ambiguity codes) sets no bit.
// At most n_sites sites are written, a whole word at a time; with row null, the sites are only counted.
int64_t pack_record(const char *text, int64_t begin, int64_t end, int32_t n_sites, int32_t n_words, uint64_t *row) {
    uint64_t bits[N_PLANES] = {};
    int64_t site = 0;
    for (int64_t at = begin; at < end;) {
        const int64_t eol = line_end(text, end, at);
        int64_t stop = eol;
        while (stop > at && text[stop - 1] == '\r')
            --stop;
        for (int64_t p = at; p < stop; ++p) {
            const unsigned char c = (unsigned char)text[p];
            if (c == ' ' || c == '\t')
                continue;
            if (row && site < n_sites) {
                const int plane = PLANE_OF[c];
                if (plane >= 0) {
                    const uint64_t bit = 1ULL << (site % WORD_BITS);
                    bits[plane] |= bit;
                    bits[VALID_PLANE] |= bit;
                }
                if (site % WORD_BITS == WORD_BITS - 1)
                    flush_word(row, n_words, site / WORD_BITS, bits);
            }
            ++site;
        }
        at = eol + 1;
    }
    // The last, partial word
    if (row && site <= n_sites && site % WORD_BITS != 0)
        flush_word(row, n_words, site / WORD_BITS, bits);
    return site;
}

} // namespace

Alignment read_fasta(const std::string &path, int threads) {
    const TextFile file(path);
    const char *text = file.data();
    const int64_t size = file.size();
    // Records: a '>' header at the start of a line, and the lines after it up to the next header
    const int max_threads = threads > 0 ? threads : omp_get_max_threads();
    const std::vector<int64_t> headers = find_headers(text, size, max_threads);
    const int64_t n_records = (int64_t)headers.size();
    const int64_t first = headers.empty() ? size : headers[0];
    auto record_end = [&](int64_t k) { return k + 1 < n_records ? headers[k + 1] : size; };

    // Before the first record: blank lines only (spaces and tabs)
    for (int64_t at = 0; at < first;) {
        const int64_t eol = line_end(text, first, at);
        int64_t stop = eol;
        while (stop > at && text[stop - 1] == '\r')
            --stop;
        for (int64_t p = at; p < stop; ++p)
            if (text[p] != ' ' && text[p] != '\t')
                throw_input_error({at, 0, at, "sequence data before the first '>' header"}, path, text);
        at = eol + 1;
    }
    if (n_records == 0)
        throw std::runtime_error(path + ": no sequences");

    // The first record sets the number of sites
    const int64_t eol0 = line_end(text, record_end(0), headers[0]);
    const std::string name0 = header_name(text, headers[0], eol0);
    if (name0.empty())
        throw_input_error({headers[0], 0, headers[0], "empty sequence name"}, path, text);
    const int64_t n_sites = pack_record(text, std::min(eol0 + 1, record_end(0)), record_end(0), 0, 0, nullptr);
    if (n_sites == 0)
        throw std::runtime_error(path + ": first sequence '" + name0 + "' is empty");

    Alignment aln;
    aln.n_taxa = (int32_t)n_records;
    aln.n_sites = (int32_t)n_sites;
    aln.n_words = (aln.n_sites + WORD_BITS - 1) / WORD_BITS;
    aln.names.resize((size_t)n_records);
    aln.packed.assign((size_t)n_records * N_PLANES * aln.n_words, 0);

    // Each record packed by one thread into its own row; every thread keeps its first error
    InputError first_error;
    const int n_threads = (int)std::min<int64_t>(max_threads, n_records);
#pragma omp parallel num_threads(n_threads)
    {
        InputError mine;
#pragma omp for schedule(static)
        for (int64_t k = 0; k < n_records; ++k) {
            const int64_t at = headers[k], end = record_end(k), eol = line_end(text, end, at);
            std::string name = header_name(text, at, eol);
            if (name.empty()) {
                keep_first(mine, {at, 0, at, "empty sequence name"});
                continue;
            }
            uint64_t *row = aln.packed.data() + (size_t)k * N_PLANES * aln.n_words;
            const int64_t sites = pack_record(text, std::min(eol + 1, end), end, aln.n_sites, aln.n_words, row);
            if (sites != n_sites)
                keep_first(mine, {end, RANK_LENGTH, -1,
                                  "sequence '" + name + "' has " + std::to_string(sites) + " sites, the first has " +
                                      std::to_string(n_sites) + " (the alignment must be aligned)"});
            aln.names[(size_t)k] = std::move(name);
        }
#pragma omp critical(vecme_read_fasta)
        keep_first(first_error, mine);
    }

    // Names: each once (the first repeat, in file order)
    std::unordered_map<std::string_view, int64_t> seen;
    seen.reserve((size_t)n_records);
    for (int64_t k = 0; k < n_records; ++k) {
        const std::string &name = aln.names[(size_t)k];
        if (!name.empty() && !seen.emplace(name, k).second) {
            keep_first(first_error, {record_end(k), RANK_DUPLICATE, -1, "duplicate name '" + name + "'"});
            break;
        }
    }
    if (first_error.found())
        throw_input_error(first_error, path, text);
    return aln;
}

} // namespace vecme
