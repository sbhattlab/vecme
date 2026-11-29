/*
 * io.hpp
 *
 * Alignment input by file type (FASTA or .maple).
 */
#ifndef VECME_IO_HPP
#define VECME_IO_HPP

#include <string>

#include "core.hpp"

namespace vecme {

// read_maple for a path ending in .maple (any case), read_fasta otherwise (threads as read_fasta's).
Alignment read_alignment(const std::string &path, int threads = 0);

} // namespace vecme

#endif // VECME_IO_HPP
