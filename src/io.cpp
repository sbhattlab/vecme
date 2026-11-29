/*
 * io.cpp
 *
 * Alignment input by file type.
 */
#include <ctype.h>
#include <string>
#include <string_view>

#include "fasta.hpp"
#include "io.hpp"
#include "maple.hpp"

namespace vecme {

Alignment read_alignment(const std::string &path, int threads) {
    constexpr std::string_view MAPLE_EXTENSION = ".maple";
    std::string ext = path.size() >= MAPLE_EXTENSION.size() ? path.substr(path.size() - MAPLE_EXTENSION.size()) : "";
    for (char &c : ext)
        c = (char)tolower((unsigned char)c);
    return ext == MAPLE_EXTENSION ? read_maple(path, threads) : read_fasta(path, threads);
}

} // namespace vecme
