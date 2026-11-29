/*
 * text_file.cpp
 *
 * A text file in memory, and the scans the FASTA and .maple readers share.
 */
#include "text_file.hpp"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "threads.hpp"

namespace vecme {

TextFile::TextFile(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || S_ISDIR(st.st_mode)) {
        close(fd);
        throw std::runtime_error("cannot read " + path);
    }
    if (S_ISREG(st.st_mode)) {
        // A regular file: mapped, so that the threads read their pieces straight from the page cache.
        // An empty file has nothing to map.
        size_ = (int64_t)st.st_size;
        if (size_ > 0) {
            void *m = mmap(nullptr, (size_t)size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) {
                close(fd);
                throw std::runtime_error("cannot read " + path);
            }
            madvise(m, (size_t)size_, MADV_SEQUENTIAL);
            mapped_ = m;
            data_ = (const char *)m;
        }
        close(fd);
        return;
    }
    // Anything else (a pipe, a device): read to the end into a buffer.
    constexpr size_t READ_BYTES = 1 << 20;
    for (;;) {
        const size_t have = buffer_.size();
        buffer_.resize(have + READ_BYTES);
        const ssize_t got = read(fd, buffer_.data() + have, READ_BYTES);
        if (got < 0) {
            close(fd);
            throw std::runtime_error("cannot read " + path);
        }
        buffer_.resize(have + (size_t)got);
        if (got == 0)
            break;
    }
    close(fd);
    data_ = buffer_.data();
    size_ = (int64_t)buffer_.size();
}

TextFile::~TextFile() {
    if (mapped_)
        munmap(mapped_, (size_t)size_);
}

std::vector<int64_t> find_headers(const char *text, int64_t size, int threads, int64_t min_bytes) {
    const int n_threads =
        threads_for(threads > 0 ? threads : omp_get_max_threads(), size, std::max<int64_t>(1, min_bytes));
    std::vector<std::vector<int64_t>> pieces(n_threads);
    // Each '>' belongs to the piece it is in, so every header is found once.
#pragma omp parallel for schedule(static, 1) num_threads(n_threads)
    for (int t = 0; t < n_threads; ++t) {
        const int64_t begin = size * t / n_threads, end = size * (t + 1) / n_threads;
        for (int64_t at = begin; at < end;) {
            const void *hit = std::memchr(text + at, '>', (size_t)(end - at));
            if (!hit)
                break;
            const int64_t p = (const char *)hit - text;
            if (p == 0 || text[p - 1] == '\n')
                pieces[t].push_back(p);
            at = p + 1;
        }
    }
    std::vector<int64_t> headers;
    for (const auto &piece : pieces)
        headers.insert(headers.end(), piece.begin(), piece.end());
    return headers;
}

int64_t line_end(const char *text, int64_t end, int64_t at) {
    const void *nl = std::memchr(text + at, '\n', (size_t)(end - at));
    return nl ? (const char *)nl - text : end;
}

std::string header_name(const char *text, int64_t at, int64_t eol) {
    while (eol > at && text[eol - 1] == '\r')
        --eol;
    int64_t p = at + 1;
    while (p < eol && (text[p] == ' ' || text[p] == '\t'))
        ++p;
    int64_t q = p;
    while (q < eol && text[q] != ' ' && text[q] != '\t')
        ++q;
    return std::string(text + p, (size_t)(q - p));
}

int64_t line_number(const char *text, int64_t at) { return 1 + std::count(text, text + at, '\n'); }

void keep_first(InputError &first, const InputError &other) {
    if (other.before(first))
        first = other;
}

void throw_input_error(const InputError &error, const std::string &path, const char *text) {
    if (error.line_at < 0)
        throw std::runtime_error(path + ": " + error.text);
    throw std::runtime_error(path + ":" + std::to_string(line_number(text, error.line_at)) + ": " + error.text);
}

} // namespace vecme
