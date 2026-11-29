/*
 * text_file.hpp
 *
 * What the FASTA and .maple readers share: the file mapped into memory, its records (a '>' header at the start of a
 * line) found in parallel, its lines, and the first input error in file order.
 */
#ifndef VECME_TEXT_FILE_HPP
#define VECME_TEXT_FILE_HPP

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace vecme {

// Bytes of text each thread searches for headers, at least: a small file is searched by fewer threads.
constexpr int64_t HEADER_SCAN_MIN_BYTES = 1 << 20;

// A text file in memory, read-only: data()[0 .. size() - 1].
// A regular file is mapped; anything else (a pipe, a device) is read into a buffer.
class TextFile {
  public:
    // Opens and maps (or reads) a file: path -> the file; throws "cannot open <path>" or "cannot read <path>".
    explicit TextFile(const std::string &path);
    ~TextFile();
    TextFile(const TextFile &) = delete;
    TextFile &operator=(const TextFile &) = delete;

    const char *data() const { return data_; }
    int64_t size() const { return size_; }

  private:
    const char *data_ = nullptr;
    int64_t size_ = 0;
    void *mapped_ = nullptr; // the mapping, or null when the text is in buffer_
    std::string buffer_;
};

// Finds the records of a text: (text, size, threads) -> the offsets of every '>' that starts a line, in file order.
// The text is cut into one piece per thread (at most `threads`, 0: OpenMP's default; at least min_bytes each), and each
// thread searches its own piece.
std::vector<int64_t> find_headers(const char *text, int64_t size, int threads = 0,
                                  int64_t min_bytes = HEADER_SCAN_MIN_BYTES);

// Finds the end of the line that starts at `at`: (text, end of the search, at) -> the offset of its '\n', or end.
int64_t line_end(const char *text, int64_t end, int64_t at);

// Reads the name in a header line: (text, the '>' at `at`, the end of its line) -> the first word after '>' (spaces
// and tabs around it, and a '\r' at the end, left out); empty when there is none.
std::string header_name(const char *text, int64_t at, int64_t eol);

// Counts the line that holds an offset: (text, at) -> its 1-based line number.
int64_t line_number(const char *text, int64_t at);

// An input error and where it is.
// at orders errors in the file; rank orders errors found at the same offset (the lower first).
// line_at is the offset of the line the message names, or -1 for a message without a line number.
struct InputError {
    int64_t at = std::numeric_limits<int64_t>::max();
    int rank = 0;
    int64_t line_at = -1;
    std::string text;

    bool found() const { return at != std::numeric_limits<int64_t>::max(); }
    bool before(const InputError &other) const { return at != other.at ? at < other.at : rank < other.rank; }
};

// Keeps the earlier of two errors: (first so far, another) -> first so far, updated.
void keep_first(InputError &first, const InputError &other);

// Throws an error with the file's path and, if it names one, the line: "<path>:<line>: <text>" or "<path>: <text>".
[[noreturn]] void throw_input_error(const InputError &error, const std::string &path, const char *text);

} // namespace vecme

#endif // VECME_TEXT_FILE_HPP
