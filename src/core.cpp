/*
 * core.cpp
 *
 * The packing of one aligned sequence into its bitplanes (FASTA and .maple input).
 */
#include "core.hpp"

#include <cstdint>
#include <string>

namespace vecme {

void pack_sequence(const std::string &seq, int32_t n_words, uint64_t *out) {
    const char *s = seq.data();
    const size_t n = seq.size();
    uint64_t *valid = out + (size_t)VALID_PLANE * n_words;
    for (size_t i = 0; i < n; ++i) {
        const int plane = PLANE_OF[(unsigned char)s[i]];
        if (plane < 0)
            continue;
        const uint64_t bit = 1ULL << (i % WORD_BITS);
        out[(size_t)plane * n_words + i / WORD_BITS] |= bit;
        valid[i / WORD_BITS] |= bit;
    }
}

} // namespace vecme
