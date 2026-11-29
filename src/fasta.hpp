/*
 * fasta.hpp
 *
 * Aligned DNA FASTA input, packed as 5 bitplanes per sequence (A, C, G, T/U, valid).
 */
#ifndef VECME_FASTA_HPP
#define VECME_FASTA_HPP

#include <string>

#include "core.hpp"

namespace vecme {

// Reads an aligned DNA FASTA file: (path, threads) -> the alignment.
// All sequences must have the same length.
// threads read the records in parallel (0: OpenMP's default); the alignment does not depend on their number.
Alignment read_fasta(const std::string &path, int threads = 0);

} // namespace vecme

#endif // VECME_FASTA_HPP
